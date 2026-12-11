"""Collect authenticated fleet selections, remove repeated service, cost with v7.

This is a new pipeline; it never edits generation output or old costing folders.
An individual CG column is not a fleet plan. Both selected MIP/dive plans and the
GIRO duty baseline enter, with all origins retained after sequence deduplication.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import signal
import time
import shutil
import traceback

from repair_trip_sequences import enumerate_repairs, materialize_records
from cost_plan_v7 import cost_plan, source_snapshot, terminate_active_judges

LEVELS = (0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100, 150, 200)
TERMINAL = {'verified', 'selection_rejected', 'no_incumbent', 'solver_failed',
            'validator_failed', 'timeout'}
REPAIRABLE = {'verified', 'selection_rejected', 'no_incumbent'}
_LOCK = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    os.replace(tmp, path)


def inside(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError(f'expected relative campaign path: {relative}')
    path = root/rel
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'campaign path escapes root: {relative}')
    return path


def read_sources(manifest_paths, wave, only_instances=None):
    """Freeze latest attempts; never substitute an older successful attempt."""
    sources, events, instances, seen = [], [], {}, {}
    for mp in manifest_paths:
        mp = Path(mp).resolve()
        manifest_hash = sha(mp)
        manifest = json.loads(mp.read_text())
        for index, original in enumerate(manifest['tasks']):
            task = dict(original)
            if only_instances and task['inst'] not in only_instances:
                continue
            task['charge_curve'] = task.get('charge_curve', manifest.get('charge_curve'))
            ident = task['id']
            if ident in seen:
                if task != seen[ident]:
                    raise ValueError(f'conflicting task identity: {ident}')
                continue
            seen[ident] = task
            inst = task['inst']
            csv_path = inside(wave/'root/instances', inst+'.csv')
            if sha(csv_path) != task['csv_sha256']:
                raise ValueError(f'instance hash mismatch: {inst}')
            with csv_path.open() as stream:
                target = [int(row['count_trip_id']) for row in csv.DictReader(stream)]
            if len(target) != len(set(target)) or not target:
                raise ValueError(f'invalid target trip set: {inst}')
            case = dict(target_k=task['k'], target_trips=sorted(target), csv_sha256=sha(csv_path),
                        seeds_sha256=task.get('seeds_sha256'),
                        max_trip2trip=float(task.get('max_trip2trip',57)))
            if inst in instances and case != instances[inst]:
                raise ValueError(f'different instance or waiting assumptions in one collection: {inst}')
            instances[inst] = case
            folder = inside(wave, str(Path(task.get('runs_dir','runs_gen'))/ident))
            attempts = []
            for ap in folder.glob('attempt_*'):
                rp = ap/'receipt.json'
                try:
                    receipt = json.loads(rp.read_text())
                    stamp = float(receipt['started_unix'])
                except (OSError, ValueError, KeyError, TypeError):
                    receipt, stamp = None, ap.stat().st_mtime
                attempts.append((stamp, ap, receipt))
            event = dict(task_id=ident, manifest=str(mp), manifest_sha256=manifest_hash, index=index)
            if not attempts:
                events.append(dict(event, state='not_ready', reason='no attempt')); continue
            _, ap, receipt = max(attempts, key=lambda x:(x[0],str(x[1])))
            event.update(attempt=str(ap))
            if receipt is None or receipt.get('status') not in TERMINAL:
                events.append(dict(event,state='not_ready',reason='latest attempt is not terminal')); continue
            try:
                if receipt.get('manifest_sha256') != manifest_hash or receipt.get('task') != task:
                    raise ValueError('receipt does not match manifest and task')
                if receipt.get('solver_tree_sha256') != manifest['solver_tree_sha256']:
                    raise ValueError('execution source hash mismatch')
                if receipt.get('source') != manifest['runner_sha256']:
                    raise ValueError('runner hash mismatch')
                if receipt['status'] not in REPAIRABLE:
                    events.append(dict(event,state='technical_build_failure',status=receipt['status'])); continue
                summary_path = ap/'solve/summary.json'
                summary_hash = sha(summary_path)
                present = 0
                for kind, name in [('mip','selected_routes.json'),('dive','dive_selected_routes.json')]:
                    selected = ap/'solve'/name
                    if not selected.exists():
                        continue
                    v = receipt.get('validation',{}).get(kind)
                    if not isinstance(v,dict) or v.get('selection_sha256') != sha(selected):
                        raise ValueError(f'{kind}: missing/stale selection authentication')
                    vp = ap/f'validate_{kind}/verification.json'
                    if sha(vp) != v.get('verification_sha256'):
                        raise ValueError(f'{kind}: verification hash mismatch')
                    verification = json.loads(vp.read_text())
                    if verification.get('summary_sha256') != summary_hash:
                        raise ValueError(f'{kind}: summary hash mismatch')
                    recs = json.loads(selected.read_text())
                    sources.append(dict(inst=inst, records=recs, origin=dict(
                        source_kind=kind, source_file=str(selected), source_sha256=sha(selected),
                        task_id=ident, build_curve=task['charge_curve'], build_price=task['price_id'],
                        build_wait_limit=case['max_trip2trip'], original_fleet=len(recs),
                        initialization={k:task.get(k) for k in ('seed','seed_joint','giro_seconds')},
                        generation_budgets=task.get('limits'),
                        generation_status=receipt['status'], generation_validation=v.get('outcome'),
                        receipt_sha256=sha(ap/'receipt.json'), manifest_sha256=manifest_hash,
                        source_manifest=str(mp), attempt=str(ap))))
                    present += 1
                events.append(dict(event,state='collected' if present else 'no_selection', selections=present,
                                   generation_status=receipt['status']))
            except (OSError,ValueError,KeyError,TypeError) as exc:
                # Do not admit one half of an attempt whose other selection failed authentication.
                sources = [s for s in sources if s['origin'].get('task_id') != ident]
                events.append(dict(event,state='authentication_failed',reason=str(exc)))
    return sources, instances, events


def merge_variants(sources, instances, max_variants):
    plans, reports = {}, []
    for source in sources:
        inst = source['inst']
        try:
            result = enumerate_repairs(source['records'], instances[inst]['target_trips'],max_variants=max_variants)
            reports.append(dict(inst=inst,origin=source['origin'],**result['report']))
            for variant in result['variants']:
                key = (inst,variant['plan_id'])
                origin = dict(source['origin'], ownership=variant['ownership'],
                              empty_route_indices=variant['empty_route_indices'],
                              exhaustive=result['report']['exhaustive'])
                if key not in plans:
                    canonical = sorted(variant['sequences'],key=lambda x:json.dumps(x,separators=(',',':')))
                    plans[key] = dict(inst=inst,plan_id=variant['plan_id'],sequences=canonical,
                                      fleet=variant['fleet'],target_k=instances[inst]['target_k'],origins=[])
                plans[key]['origins'].append(origin)
        except (ValueError,KeyError,TypeError) as exc:
            reports.append(dict(inst=inst,origin=source['origin'],rejected=True,reason=str(exc)))
    return list(plans.values()), reports


def load_judge(path):
    path = Path(path).resolve()
    sys.path.insert(0,str(path.parent))
    spec = importlib.util.spec_from_file_location('collector_judge_v7',path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if module.VERSION != 7:
        raise ValueError('collector requires judge v7')
    return module


def main(argv=None):
    global _LOCK
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',nargs='+',required=True,type=Path)
    p.add_argument('--wave',type=Path,required=True)
    p.add_argument('--judge',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--family',default='fpC')
    p.add_argument('--inst',nargs='+',help='collect only these instances (independent Slurm array workers)')
    p.add_argument('--eval-curve',choices=['giro','none'],default='giro')
    p.add_argument('--max-variants',type=int,default=64)
    p.add_argument('--workers',type=int,default=4)
    p.add_argument('--seconds',type=float,default=300)
    a = p.parse_args(argv)
    if a.workers<1 or a.max_variants<2 or a.seconds<=0:
        p.error('positive workers/seconds and max-variants >=2 required')
    a.wave=a.wave.resolve();a.out=a.out.resolve();a.judge=a.judge.resolve()
    a.out.mkdir(parents=True,exist_ok=True)
    lock=(a.out/'.collection.lock').open('a+')
    try:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        print('Another collector owns this output directory',file=sys.stderr)
        return 73
    _LOCK=lock
    def interrupted(signum, _frame):
        terminate_active_judges()
        atomic_json(a.out/'collection_receipt.json',dict(status='interrupted',
            ended_unix=time.time(),signal=signum,collector_sha256=sha(__file__)))
        raise SystemExit(128+signum)
    for signum in (signal.SIGTERM,signal.SIGINT):
        signal.signal(signum,interrupted)
    history=a.out/'history'/f'{time.time_ns()}_{os.getpid()}'
    for name in ('collection_receipt.json','build_inventory.json','repair_report.json',
                 'pool_snapshot.json','plan_outcomes.json','accepted_rows.jsonl','exact_cost_rows.jsonl'):
        old=a.out/name
        if old.exists():
            history.mkdir(parents=True,exist_ok=True);shutil.copy2(old,history/name)
    atomic_json(a.out/'collection_receipt.json',dict(status='running',started_unix=time.time(),
                                                  collector_sha256=sha(__file__)))
    env=dict(os.environ,PR_ROOT=str(a.wave/'root'))
    os.environ.update(env)
    for key in ('PR_DATA','PR_WCP'):
        if not env.get(key):raise ValueError(f'{key} must name the frozen data/source directory')
    sources, instances, events = read_sources(a.manifest,a.wave,set(a.inst) if a.inst else None)
    if not instances or (a.inst and set(a.inst)!=set(instances)):
        raise ValueError('requested instance has no registered tasks')
    atomic_json(a.out/'build_inventory.json',events)
    if any(e['state']=='not_ready' for e in events):
        atomic_json(a.out/'collection_receipt.json',dict(status='builds_not_terminal',builds=events))
        return 75
    # GIRO is a separately labelled comparator, never evidence for a blind generator.
    for inst,case in instances.items():
        seed=a.wave/'root/seeds'/f'giro_{inst}.json'
        if seed.is_file():
            if case.get('seeds_sha256') and sha(seed)!=case['seeds_sha256']:
                raise ValueError(f'GIRO baseline differs from the registered seed: {inst}')
            recs=json.loads(seed.read_text())
            sources.append(dict(inst=inst,records=recs,origin=dict(source_kind='giro_fixed_duties',
                source_file=str(seed),source_sha256=sha(seed),original_fleet=len(recs),
                build_curve=None,build_price=None,build_wait_limit=None)))
        else:
            events.append(dict(inst=inst,state='baseline_missing',reason=str(seed)))
    plans,repair_reports=merge_variants(sources,instances,a.max_variants)
    atomic_json(a.out/'repair_report.json',repair_reports)
    J=load_judge(a.judge)
    judge_provenance=source_snapshot(a.judge,env,None)
    prices={}
    for inst in instances:
        prices[inst]=[]
        for level in LEVELS:
            pid=f'{a.family}-{inst}_{level:03d}'
            path=a.wave/'root/prices'/f'{pid}.csv'
            if not path.is_file():raise ValueError(f'missing evaluation price: {path}')
            prices[inst].append(dict(id=pid,sha256=sha(path),surcharge_percent=level))
    prepared=[];materialization_failures=[]
    for plan in plans:
        inst=plan['inst']
        try:
            ctx,_=J.context(inst,prices[inst][0]['id'],0,36,1,1,instances[inst]['max_trip2trip'])
            records=materialize_records(plan['sequences'],ctx,J.ctp,J.EB.DEPOT)
            path=a.out/'plans'/inst/(plan['plan_id']+'.json')
            if path.exists() and json.loads(path.read_text())!=records:
                raise ValueError('materialized candidate changed at an existing plan identity')
            if not path.exists():atomic_json(path,records)
            plan.update(plan_file=str(path),plan_sha256=sha(path),evaluation_curve=a.eval_curve,
                        evaluation_wait_limit=instances[inst]['max_trip2trip'])
            prepared.append(plan)
        except (ValueError,KeyError,TypeError) as exc:
            materialization_failures.append(dict(inst=inst,plan_id=plan['plan_id'],reason=str(exc)))
    atomic_json(a.out/'pool_snapshot.json',dict(plans=prepared,instances=instances,
        evaluation_prices=prices,levels=list(LEVELS),evaluation_curve=a.eval_curve,
        materialization_failures=materialization_failures,
        meaning='Whole-fleet trip sequences, not individual CG columns; every accepted cost uses joint charging.'))
    def evaluate(plan):
        result=cost_plan(judge=a.judge,inst=plan['inst'],plan_path=Path(plan['plan_file']),
            prices=prices[plan['inst']],out_dir=a.out/'costs'/plan['inst']/plan['plan_id'],env=env,
            charge_curve=a.eval_curve,max_trip2trip=plan['evaluation_wait_limit'],seconds=a.seconds,threads=1,
            judge_provenance=judge_provenance)
        return dict(inst=plan['inst'],plan_id=plan['plan_id'],fleet=plan['fleet'],
                    target_k=plan['target_k'],origins=plan['origins'],costing=result)
    outcomes=[]
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(evaluate,prepared):
            outcomes.append(result)
            atomic_json(a.out/'plan_outcomes.json',outcomes)
    accepted=[];exact=[]
    for outcome in outcomes:
        for cell in outcome['costing'].get('cells',[]):
            if not cell.get('join_eligible') or cell.get('status')!='accepted':
                continue
            row=cell['accepted_row']
            if row.get('accepted') is not True:
                raise ValueError('worker joined a row without acceptance')
            joined=dict(row,collection=dict(plan_id=outcome['plan_id'],fleet=outcome['fleet'],
                target_k=outcome['target_k'],matches_target_fleet=outcome['fleet']==outcome['target_k'],
                within_target_fleet=outcome['fleet']<=outcome['target_k'],
                origins=outcome['origins'],evaluation_curve=a.eval_curve,
                complete_accepted_grid=outcome['costing']['complete_accepted'],
                complete_optimal_grid=outcome['costing']['complete_optimal']))
            accepted.append(joined)
            if cell.get('optimal') is True:exact.append(joined)
    for name,rows in [('accepted_rows.jsonl',accepted),('exact_cost_rows.jsonl',exact)]:
        tmp=a.out/f'.{name}.{os.getpid()}.tmp'
        with tmp.open('w') as stream:
            for row in rows:stream.write(json.dumps(row,allow_nan=False)+'\n')
            stream.flush();os.fsync(stream.fileno())
        os.replace(tmp,a.out/name)
    technical_builds=[e for e in events if e['state'] in ('authentication_failed','technical_build_failure','baseline_missing')]
    technical_costs=[dict(inst=o['inst'],plan_id=o['plan_id'],reason=o['costing'].get('reason'))
                     for o in outcomes if o['costing'].get('technical_failure')]
    receipt=dict(status='costing_finished_with_errors' if technical_builds or technical_costs else 'costing_finished',
                 ended_unix=time.time(),source_manifests=[str(p.resolve()) for p in a.manifest],
                 build_count=len(events),plan_count=len(prepared),repair_reports=len(repair_reports),
                 technical_build_failures=technical_builds,materialization_failures=materialization_failures,
                 technical_cost_failures=technical_costs,accepted_rows=len(accepted),exact_cost_rows=len(exact),
                 complete_accepted_plans=sum(o['costing']['complete_accepted'] for o in outcomes),
                 complete_optimal_plans=sum(o['costing']['complete_optimal'] for o in outcomes),
                 evaluation_curve=a.eval_curve,price_levels=list(LEVELS),plan_outcomes=outcomes,
                 no_global_optimality_claim=True)
    atomic_json(a.out/'collection_receipt.json',receipt)
    print(json.dumps(dict(status=receipt['status'],plans=len(prepared),out=str(a.out))))
    return 0 if prepared and not technical_builds and not technical_costs else 2


if __name__=='__main__':
    try:
        exit_code=main()
    except Exception:
        error=traceback.format_exc()
        if _LOCK is not None and '--out' in sys.argv:
            output=Path(sys.argv[sys.argv.index('--out')+1])
            atomic_json(output/'collection_receipt.json',dict(status='collector_failed',
                ended_unix=time.time(),error=error,collector_sha256=sha(__file__)))
        print(error,file=sys.stderr)
        exit_code=1
    finally:
        if _LOCK is not None:_LOCK.close()
    raise SystemExit(exit_code)
