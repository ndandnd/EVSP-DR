"""Joint v7 costing of one common footprint/peak fleet-plan pool at 18 tariffs.

Only the new peak pipeline imports this driver. Existing collectors and workers
remain unchanged. Every candidate is evaluated at all three peak families;
family-specific pools and mixed-fleet envelopes are never inferred.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

import collect_plans_v7 as C
from cost_plan_v7 import atomic_text, source_snapshot, terminate_active_judges, cost_plan

LEVELS = (0, 10, 25, 50, 100, 200)
WINDOWS = {'pk08': (6, 11), 'pk12': (10, 15), 'pk18': (16, 21)}
STATIONS = {'2190L', '4808', '7880C', 'JON_A', '3127L', 'PARX'}
GRID_ID = 'peak_18'


def tariffs(path):
    result = {}
    with Path(path).open() as stream:
        for row in csv.DictReader(stream):
            key = row['station'], int(row['time_block'])
            value = float(row['cost'])
            if key in result or not math.isfinite(value) or value < 0:
                raise ValueError(f'invalid/duplicate price cell: {path}: {key}')
            result[key] = value
    if set(result) != {(s, h) for s in STATIONS for h in range(25)}:
        raise ValueError(f'incomplete price cells: {path}')
    return result


def peak_prices(wave, inst):
    """Freeze and validate the documented 5-hour, all-station peak design."""
    directory = Path(wave)/'root/prices'
    base_path = directory/f'fpC-{inst}_000.csv'
    base = tariffs(base_path)
    result = []
    for family, (start, end) in WINDOWS.items():
        expected_shape = {s: [float(start <= h < end) for h in range(25)] for s in STATIONS}
        for level in LEVELS:
            pid = f'{family}-{inst}_{level:03d}'
            path = directory/f'{pid}.csv'
            shape_path = path.with_suffix('.shape.json')
            shape = json.loads(shape_path.read_text())
            if (shape.get('family') != f'{family}-{inst}' or shape.get('theta') != level/100
                    or shape.get('shape') != expected_shape):
                raise ValueError(f'wrong peak shape/identity: {shape_path}')
            observed = tariffs(path)
            if any(not math.isclose(observed[s, h], value*(1+level/100*expected_shape[s][h]),
                                    abs_tol=1e-10, rel_tol=1e-10) for (s,h), value in base.items()):
                raise ValueError(f'peak tariff does not match flat base and shape: {path}')
            result.append(dict(id=pid, sha256=C.sha(path), family=family, surcharge_percent=level,
                               shape_sha256=C.sha(shape_path), flat_base_sha256=C.sha(base_path)))
    return result


def check_grid_files(wave, inst, grid):
    directory = Path(wave)/'root/prices'
    for price in grid:
        path = directory/(price['id']+'.csv')
        if (C.sha(path) != price['sha256'] or C.sha(path.with_suffix('.shape.json')) != price['shape_sha256']
                or C.sha(directory/f'fpC-{inst}_000.csv') != price['flat_base_sha256']):
            raise ValueError(f'evaluation grid input changed: {price["id"]}')


def common_sources(footprint, peak, wave, only_instances):
    """Use the existing authenticated latest-attempt reader, with pool labels."""
    groups = {'footprint': footprint, 'peak': peak}
    membership, registered = {}, {}
    for group, paths in groups.items():
        for path in paths:
            path = Path(path).resolve()
            if str(path) in membership:
                raise ValueError('manifest supplied in more than one build group')
            membership[str(path)] = group
            manifest = json.loads(path.read_text())
            for task in manifest['tasks']:
                if only_instances and task['inst'] not in only_instances:
                    continue
                family = task['price_id'].split('-', 1)[0]
                if family not in ({'fpC'} if group == 'footprint' else set(WINDOWS)):
                    raise ValueError(f'wrong build family in {group} manifest: {family}')
                if task.get('charge_curve', manifest.get('charge_curve')) != 'giro' or task['k'] != 5:
                    raise ValueError('peak common pool requires curve builds on the five-bus instances')
                if task['id'] in registered:
                    raise ValueError(f'duplicate task identity across source manifests: {task["id"]}')
                registered[task['id']] = (task['inst'], group, family)
    sources, instances, events = C.read_sources(list(footprint)+list(peak), wave, only_instances)
    for inst in instances:
        found = {(group, family) for key, (i,group,family) in registered.items() if i == inst}
        if not {('footprint','fpC'), *(('peak', f) for f in WINDOWS)} <= found:
            raise ValueError(f'instance lacks footprint or one peak-family build registration: {inst}')
    for source in sources:
        origin = source['origin']
        origin['candidate_group'] = membership[origin['source_manifest']]
        origin['build_family'] = origin['build_price'].split('-', 1)[0]
    return sources, instances, events


def joined_rows(outcomes, price_grids, pool_ready):
    accepted, exact = [], []
    for outcome in outcomes:
        result = outcome['costing']
        requested = {p['id']: p for p in price_grids[outcome['inst']]}
        ids = [c.get('price_id') for c in result.get('cells', [])]
        if len(ids) != len(set(ids)) or set(ids) - set(requested):
            raise ValueError('worker returned duplicate or unexpected tariff cells')
        complete = (set(ids) == set(requested) and len(ids) == 18
                    and result.get('complete_accepted') is True
                    and all(c.get('status') == 'accepted' and c.get('join_eligible') for c in result['cells'])
                    and not result.get('technical_failure'))
        outcome['complete_accepted_grid'] = bool(complete)
        outcome['comparison_ready'] = bool(complete and pool_ready)
        outcome['complete_optimal_grid'] = bool(complete and result.get('complete_optimal'))
        for cell in result.get('cells', []):
            if cell.get('status') != 'accepted' or not cell.get('join_eligible'):
                continue
            row = cell['accepted_row']
            price = requested[cell['price_id']]
            if row.get('accepted') is not True or row.get('price_id') != price['id'] or row.get('inst') != outcome['inst']:
                raise ValueError('accepted row identity differs from its cell')
            collection = dict(plan_id=outcome['plan_id'], fleet=outcome['fleet'], target_k=outcome['target_k'],
                fleet_scope=f'fleet_{outcome["fleet"]}', matches_target_fleet=outcome['fleet']==outcome['target_k'],
                within_target_fleet=outcome['fleet']<=outcome['target_k'], origins=outcome['origins'],
                evaluation_curve='giro', grid_id=GRID_ID, grid_cells=18, evaluation_family=price['family'],
                surcharge_percent=price['surcharge_percent'], complete_accepted_grid=bool(complete),
                complete_optimal_grid=outcome['complete_optimal_grid'], comparison_ready=outcome['comparison_ready'],
                candidate_pool_complete=pool_ready)
            joined = dict(row, collection=collection)
            accepted.append(joined)
            if cell.get('optimal') is True:
                exact.append(joined)
    return accepted, exact


def execute(a):
    out, wave = a.out, a.wave
    history = out/'history'/f'{time.time_ns()}_{os.getpid()}'
    for name in ('collection_receipt.json','build_inventory.json','repair_report.json','pool_snapshot.json',
                 'plan_outcomes.json','accepted_rows.jsonl','exact_cost_rows.jsonl'):
        if (out/name).exists():
            history.mkdir(parents=True, exist_ok=True); shutil.copy2(out/name, history/name)
    C.atomic_json(out/'collection_receipt.json', dict(status='running', collector_sha256=C.sha(__file__)))
    for name in ('accepted_rows.jsonl','exact_cost_rows.jsonl'):
        atomic_text(out/name, '')
    env = dict(os.environ, PR_ROOT=str(wave/'root'))
    if not all(env.get(k) for k in ('PR_DATA','PR_WCP')):
        raise ValueError('explicit PR_DATA and PR_WCP are required')
    os.environ.update(env)
    sources, instances, events = common_sources(a.footprint_manifest, a.peak_manifest, wave, set(a.inst))
    if set(instances) != set(a.inst):
        raise ValueError('requested instance lacks registered build tasks')
    C.atomic_json(out/'build_inventory.json', events)
    if any(e['state']=='not_ready' for e in events):
        C.atomic_json(out/'collection_receipt.json',dict(status='builds_not_terminal',builds=events))
        return 75
    failures = [e for e in events if e['state'] in {'authentication_failed','technical_build_failure'}]
    if failures:
        C.atomic_json(out/'collection_receipt.json',dict(status='build_authentication_failed',failures=failures))
        return 2
    for inst, case in instances.items():
        seed = wave/'root/seeds'/f'giro_{inst}.json'
        if not case.get('seeds_sha256') or C.sha(seed) != case['seeds_sha256']:
            raise ValueError(f'GIRO baseline differs from registered seed: {inst}')
        records = json.loads(seed.read_text())
        sources.append(dict(inst=inst, records=records, origin=dict(source_kind='giro_fixed_duties',
            candidate_group='giro_comparator', source_file=str(seed), source_sha256=C.sha(seed),
            original_fleet=len(records), build_curve=None, build_price=None, build_family=None, build_wait_limit=None)))
    plans, repairs = C.merge_variants(sources, instances, a.max_variants)
    C.atomic_json(out/'repair_report.json', repairs)
    repair_failures = [r for r in repairs if r.get('rejected')]
    if repair_failures:
        C.atomic_json(out/'collection_receipt.json',dict(status='repair_failed',failures=repair_failures))
        return 2
    grids = {inst:peak_prices(wave,inst) for inst in instances}
    judge_provenance = source_snapshot(a.judge,env,None)
    judge = C.load_judge(a.judge)
    prepared, materialization_failures = [], []
    for plan in plans:
        inst = plan['inst']
        try:
            ctx,_ = judge.context(inst,grids[inst][0]['id'],0,36,1,1,instances[inst]['max_trip2trip'])
            records = C.materialize_records(plan['sequences'],ctx,judge.ctp,judge.EB.DEPOT)
            path = out/'plans'/inst/(plan['plan_id']+'.json')
            if path.exists() and json.loads(path.read_text()) != records:
                raise ValueError('materialized plan changed at an existing sequence identity')
            if not path.exists(): C.atomic_json(path,records)
            plan.update(plan_file=str(path),plan_sha256=C.sha(path),evaluation_curve='giro',
                        evaluation_wait_limit=instances[inst]['max_trip2trip'])
            prepared.append(plan)
        except (ValueError,KeyError,TypeError) as exc:
            materialization_failures.append(dict(inst=inst,plan_id=plan['plan_id'],reason=str(exc)))
    # Bounded enumeration remains explicit; a truncated pool is not exhaustive.
    pool_ready = not materialization_failures
    C.atomic_json(out/'pool_snapshot.json',dict(plans=prepared,instances=instances,evaluation_prices=grids,
        grid_id=GRID_ID,levels=list(LEVELS),families=list(WINDOWS),evaluation_curve='giro',
        source_manifests=[dict(path=str(p),sha256=C.sha(p)) for p in a.footprint_manifest+a.peak_manifest],
        source_files={p.name:C.sha(p) for p in [Path(__file__),Path(C.__file__),Path(__file__).with_name('cost_plan_v7.py'),
                                             Path(__file__).with_name('repair_trip_sequences.py')]},
        ownership_enumeration_exhaustive=all(r.get('exhaustive') for r in repairs),
        materialization_failures=materialization_failures,candidate_pool_complete=pool_ready,
        meaning='Same unique whole-fleet plans from all footprint and peak builds, jointly costed at every peak tariff; group envelopes by active fleet.'))
    def evaluate(plan):
        check_grid_files(wave,plan['inst'],grids[plan['inst']])
        result = cost_plan(judge=a.judge,inst=plan['inst'],plan_path=plan['plan_file'],prices=grids[plan['inst']],
            out_dir=out/'costs'/plan['inst']/plan['plan_id'],env=env,charge_curve='giro',
            max_trip2trip=plan['evaluation_wait_limit'],seconds=a.seconds,threads=1,judge_provenance=judge_provenance)
        check_grid_files(wave,plan['inst'],grids[plan['inst']])
        return dict(inst=plan['inst'],plan_id=plan['plan_id'],fleet=plan['fleet'],target_k=plan['target_k'],
                    origins=plan['origins'],costing=result)
    outcomes = []
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for outcome in pool.map(evaluate,prepared):
            outcomes.append(outcome); C.atomic_json(out/'plan_outcomes.json',outcomes)
    accepted, exact = joined_rows(outcomes,grids,pool_ready)
    C.atomic_json(out/'plan_outcomes.json',outcomes)
    for name, rows in [('accepted_rows.jsonl',accepted),('exact_cost_rows.jsonl',exact)]:
        atomic_text(out/name,''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
    technical = [dict(inst=o['inst'],plan_id=o['plan_id']) for o in outcomes if o['costing'].get('technical_failure')]
    failed = bool(technical or materialization_failures or not prepared)
    receipt = dict(status='costing_finished_with_errors' if failed else 'costing_finished',ended_unix=time.time(),
        grid_id=GRID_ID,evaluation_curve='giro',families=list(WINDOWS),levels=list(LEVELS),cells_per_plan=18,
        plan_count=len(prepared),accepted_rows=len(accepted),exact_cost_rows=len(exact),
        complete_accepted_plans=sum(o['complete_accepted_grid'] for o in outcomes),
        complete_optimal_plans=sum(o['complete_optimal_grid'] for o in outcomes),
        technical_cost_failures=technical,materialization_failures=materialization_failures,
        ownership_enumeration_exhaustive=all(r.get('exhaustive') for r in repairs),
        no_global_optimality_claim=True,currency='USD',plan_outcomes=outcomes)
    C.atomic_json(out/'collection_receipt.json',receipt)
    return 2 if failed else 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--footprint-manifest',nargs='+',type=Path,required=True)
    p.add_argument('--peak-manifest',nargs='+',type=Path,required=True)
    for name in ('wave','judge','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--inst',nargs='+',required=True)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seconds',type=float,default=300)
    p.add_argument('--max-variants',type=int,default=64)
    a=p.parse_args(argv)
    if a.workers<1 or a.seconds<=0 or a.max_variants<2:p.error('invalid worker/budget/variant limits')
    a.wave,a.out,a.judge=a.wave.resolve(),a.out.resolve(),a.judge.resolve()
    a.footprint_manifest=[x.resolve() for x in a.footprint_manifest]
    a.peak_manifest=[x.resolve() for x in a.peak_manifest]
    a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.collection.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 73
        def interrupted(signum,_frame):
            terminate_active_judges()
            C.atomic_json(a.out/'collection_receipt.json',dict(status='interrupted',signal=signum,ended_unix=time.time()))
            raise SystemExit(128+signum)
        old={s:signal.signal(s,interrupted) for s in (signal.SIGTERM,signal.SIGINT)}
        try:return execute(a)
        except Exception:
            error=traceback.format_exc()
            C.atomic_json(a.out/'collection_receipt.json',dict(status='collector_failed',error=error,ended_unix=time.time()))
            print(error,file=sys.stderr);return 1
        finally:
            for s,handler in old.items():signal.signal(s,handler)


if __name__=='__main__':raise SystemExit(main())
