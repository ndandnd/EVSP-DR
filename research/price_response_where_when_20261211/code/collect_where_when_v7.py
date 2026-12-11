"""One authenticated union of fleet plans, jointly costed at the complete registered where/when tariff grid.

Imports frozen curve3/v7 helpers; never changes generation or previous collection
outputs. Same-output restarts reuse only the worker's authenticated complete cells.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import signal
import threading
import time
import traceback

import where_when_common as U

ARTIFACTS=('build_inventory.json','repair_report.json','pool_snapshot.json','plan_outcomes.json','accepted_rows.jsonl','exact_cost_rows.jsonl')

def own_output(a,C):
    owner=a.out/'.where_when_owner.json'
    expected=dict(schema='where-when-output-owner-v1',inst=a.inst,design_path=str(a.design))
    if owner.exists():U.require(json.loads(owner.read_text())==expected,'output belongs to another where/when collection')
    else:
        U.require(not any((a.out/n).exists() for n in ('collection_receipt.json',*ARTIFACTS)),'refusing to overwrite an existing foreign collection')
        C.atomic_json(owner,expected)

def joined_rows(outcomes,prices,pool_ready,pool_hash):
    requested={p['id']:p for p in prices};accepted=[];exact=[]
    for outcome in outcomes:
        result=outcome['costing'];cells=result.get('cells',[]);ids=[c.get('price_id') for c in cells]
        U.require(len(ids)==len(set(ids)) and not set(ids)-set(requested),'duplicate/unrequested worker cells')
        complete=set(ids)==set(requested) and all(c.get('status')=='accepted' and c.get('join_eligible') for c in cells)
        complete=bool(complete and result.get('complete_accepted') and not result.get('technical_failure'))
        optimal=complete and all(c.get('optimal') is True for c in cells)
        outcome.update(complete_accepted_grid=complete,complete_optimal_grid=optimal,
                       all_grid_infeasible=set(ids)==set(requested) and all(c.get('status')=='infeasible' for c in cells),
                       comparison_ready=bool(optimal and pool_ready))
        outcome['family_completeness']={f:dict(expected=len(ls),accepted=sum(c.get('status')=='accepted' and bool(c.get('join_eligible')) for c in cells if requested[c['price_id']]['family']==f),
            optimal=sum(c.get('status')=='accepted' and bool(c.get('join_eligible')) and c.get('optimal') is True for c in cells if requested[c['price_id']]['family']==f)) for f,ls in U.FAMILIES.items()}
        for cell in cells:
            if cell.get('status')!='accepted' or not cell.get('join_eligible'):continue
            row=cell['accepted_row'];price=requested[cell['price_id']]
            U.require(row.get('accepted') is True and row['inst']==outcome['inst'] and row['price_id']==price['id'],'joined row identity differs')
            meta=dict(plan_id=outcome['plan_id'],fleet=outcome['fleet'],target_k=5,fleet_scope=f'fleet_{outcome["fleet"]}',
                matches_target_fleet=outcome['fleet']==5,origins=outcome['origins'],evaluation_curve='giro',
                evaluation_family=price['family'],surcharge_percent=price['level_pct'],grid_id=f'where_when_{len(prices)}',grid_cells=len(prices),
                common_pool_sha256=pool_hash,candidate_pool_complete=pool_ready,complete_accepted_grid=complete,
                complete_optimal_grid=optimal,comparison_ready=outcome['comparison_ready'])
            joined=dict(row,collection=meta);accepted.append(joined)
            if cell.get('optimal') is True:exact.append(joined)
    return accepted,exact

def execute(a,C,W):
    out,wave=a.out,a.wave
    own_output(a,C)
    history=out/'history'/f'{time.time_ns()}_{os.getpid()}'
    for name in ('collection_receipt.json',*ARTIFACTS):
        if (out/name).exists():history.mkdir(parents=True,exist_ok=True);shutil.copy2(out/name,history/name)
    C.atomic_json(out/'collection_receipt.json',dict(status='running',started_unix=time.time()))
    for n in ('accepted_rows.jsonl','exact_cost_rows.jsonl'):W.atomic_text(out/n,'')
    d,case,prices=U.read_design(a.design,wave,a.inst)
    sources,instances,events,manifests=U.common_sources(C,d,wave,a.inst)
    source_digest=U.identity([sources,instances,events])
    C.atomic_json(out/'build_inventory.json',events)
    if any(e['state']=='not_ready' for e in events):
        C.atomic_json(out/'collection_receipt.json',dict(status='builds_not_terminal',builds=events));return 75
    failures=[e for e in events if e['state'] in {'authentication_failed','technical_build_failure'}]
    if failures:
        C.atomic_json(out/'collection_receipt.json',dict(status='build_authentication_failed',failures=failures));return 2
    seed=wave/'root/seeds'/f'giro_{a.inst}.json';records=json.loads(seed.read_text())
    sources.append(dict(inst=a.inst,records=records,origin=dict(source_kind='giro_fixed_duties',candidate_group='giro_comparator',
        source_file=str(seed),source_sha256=U.sha(seed),original_fleet=len(records),build_curve=None,build_price=None,build_family=None,build_wait_limit=None)))
    plans,repairs=C.merge_variants(sources,instances,a.max_variants);C.atomic_json(out/'repair_report.json',repairs)
    if any(r.get('rejected') for r in repairs):
        C.atomic_json(out/'collection_receipt.json',dict(status='repair_failed',failures=[r for r in repairs if r.get('rejected')]));return 2
    env=dict(os.environ,PR_ROOT=str(wave/'root'))
    U.require(all(env.get(k) for k in ('PR_DATA','PR_WCP')),'explicit PR_DATA/PR_WCP required')
    for name,h in U.DATA_SHA.items():U.require(U.sha(Path(env['PR_DATA'])/name)==h,'reference data differs from frozen native inputs')
    U.require(U.sha(a.judge)==U.JUDGE_SHA,'unreviewed judge')
    os.environ.update(env)
    provenance=W.source_snapshot(a.judge,env,None);expected=d['judge_provenance']
    U.require(provenance['judge_sha256']==expected['judge_sha256']==U.JUDGE_SHA,'judge provenance differs')
    U.require({k:v['sha256'] for k,v in provenance['helpers'].items()}=={k:v['sha256'] for k,v in expected['helpers'].items()},'judge helpers differ from native preflight')
    judge=C.load_judge(a.judge)
    prepared=[];materialization_failures=[]
    for plan in sorted(plans,key=lambda p:p['plan_id']):
        try:
            ctx,_=judge.context(a.inst,prices[0]['id'],0,36,1,1,57)
            records=C.materialize_records(plan['sequences'],ctx,judge.ctp,judge.EB.DEPOT)
            path=out/'plans'/a.inst/(plan['plan_id']+'.json')
            if path.exists():U.require(json.loads(path.read_text())==records,'existing plan identity changed')
            else:C.atomic_json(path,records)
            prepared.append(dict(plan,plan_file=str(path),plan_sha256=U.sha(path),evaluation_curve='giro',evaluation_wait_limit=57))
        except (ValueError,KeyError,TypeError) as exc:materialization_failures.append(dict(plan_id=plan['plan_id'],reason=str(exc)))
    pool_ready=not materialization_failures and bool(prepared)
    target_count=sum(p['fleet']==5 for p in prepared)
    pool_hash=U.identity([dict(plan_id=p['plan_id'],fleet=p['fleet'],sequences=p['sequences']) for p in prepared])
    source_files={str(p):U.sha(p) for p in [Path(__file__),Path(U.__file__),*[Path(a.frozen_release)/'code'/n for n in U.FROZEN]]}
    guard={str(a.design):U.sha(a.design),str(seed):U.sha(seed),str(wave/'root/instances'/f'{a.inst}.csv'):case['csv_sha256'],**source_files,
           **{m['path']:m['sha256'] for m in manifests},**{p[k]:p[h] for p in prices for k,h in [('path','sha256'),('shape_path','shape_sha256')]}}
    snapshot=dict(schema='where-when-pool-v1',inst=a.inst,plans=prepared,instances=instances,evaluation_prices=prices,
        families={f:list(v) for f,v in U.FAMILIES.items()},grid_id=f'where_when_{len(prices)}',evaluation_curve='giro',max_trip2trip=57,
        source_manifests=manifests,source_files=source_files,design_path=str(a.design),design_sha256=U.sha(a.design),
        judge_provenance=provenance,candidate_pool_complete=pool_ready,common_pool_sha256=pool_hash,
        ownership_enumeration_exhaustive=all(r.get('exhaustive') for r in repairs),materialization_failures=materialization_failures,
        expected_cells=len(prices)*target_count,cost_plan_count=target_count,workers=a.workers,seconds_per_solve=a.seconds,
        conservative_wall_seconds=math.ceil(target_count/a.workers)*len(prices)*(a.seconds+120),
        reuse_scope='Same-output complete cells only, using the frozen worker full input/source/physics/limits fingerprint. No cross-folder cache import.')
    C.atomic_json(out/'pool_snapshot.json',snapshot)
    stopped=threading.Event();timer=None
    def budget_stop():stopped.set();W.terminate_active_judges()
    if a.collection_seconds:
        timer=threading.Timer(a.collection_seconds,budget_stop);timer.daemon=True;timer.start()
    def evaluate(plan):
        if plan['fleet']!=5:
            result=dict(status='excluded_nonfive_fleet',cells=[],technical_failure=False,complete_accepted=False,complete_optimal=False,
                        reason='Five-bus comparison only; candidate identity and origins retained, no costing requested.')
        elif stopped.is_set():
            result=dict(status='not_run',cells=[],technical_failure=True,complete_accepted=False,complete_optimal=False,reason='collection checkpoint deadline')
        else:
            U.file_guard(guard)
            result=W.cost_plan(judge=a.judge,inst=a.inst,plan_path=plan['plan_file'],prices=prices,
                out_dir=out/'costs'/a.inst/plan['plan_id'],env=env,charge_curve='giro',max_trip2trip=57,
                seconds=a.seconds,threads=1,judge_provenance=provenance)
            U.file_guard(guard)
        return dict(inst=a.inst,plan_id=plan['plan_id'],fleet=plan['fleet'],target_k=5,origins=plan['origins'],costing=result)
    outcomes=[]
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as executor:
            for future in as_completed([executor.submit(evaluate,p) for p in prepared]):
                outcomes.append(future.result());C.atomic_json(out/'plan_outcomes.json',outcomes)
    finally:
        if timer:timer.cancel()
    U.file_guard(guard)
    now_sources,now_instances,now_events,_=U.common_sources(C,d,wave,a.inst)
    U.require(U.identity([now_sources,now_instances,now_events])==source_digest,'latest build inputs changed during collection')
    accepted,exact=joined_rows(outcomes,prices,pool_ready,pool_hash)
    C.atomic_json(out/'plan_outcomes.json',outcomes)
    for name,rows in [('accepted_rows.jsonl',accepted),('exact_cost_rows.jsonl',exact)]:
        W.atomic_text(out/name,''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))
    technical=[o['plan_id'] for o in outcomes if o['costing'].get('technical_failure')]
    resolved=all(o['complete_optimal_grid'] or o['all_grid_infeasible'] for o in outcomes if o['fleet']==5)
    ready=pool_ready and target_count>0 and not technical and resolved
    status='incomplete_budget' if stopped.is_set() else ('costing_finished' if ready else 'costing_incomplete')
    cells=[c for o in outcomes for c in o['costing'].get('cells',[])]
    receipt=dict(schema='where-when-collection-v1',status=status,ended_unix=time.time(),inst=a.inst,grid_id=f'where_when_{len(prices)}',
        evaluation_curve='giro',max_trip2trip=57,cells_per_plan=len(prices),plan_count=len(prepared),cost_plan_count=target_count,expected_cells=len(prices)*target_count,
        excluded_nonfive_plans=[p['plan_id'] for p in prepared if p['fleet']!=5],
        accepted_rows=len(accepted),exact_cost_rows=len(exact),candidate_pool_complete=pool_ready,common_pool_sha256=pool_hash,
        comparison_ready=ready,technical_cost_failures=technical,materialization_failures=materialization_failures,
        complete_accepted_plans=sum(o['complete_accepted_grid'] for o in outcomes),complete_optimal_plans=sum(o['complete_optimal_grid'] for o in outcomes),
        all_grid_infeasible_plans=sum(o['all_grid_infeasible'] for o in outcomes),reused_cells=sum(c.get('reused') is True for c in cells),
        new_cell_attempts=sum(c.get('reused') is False and bool(c.get('attempt')) for c in cells),
        missing_cells=len(prices)*target_count-len(cells),currency='USD',no_global_optimality_claim=True,
        design_path=str(a.design),design_sha256=U.sha(a.design),source_files=source_files,
        output_sha256={name:U.sha(out/name) for name in ARTIFACTS},
        proof_scope='Fixed-sequence charging optima only. The finite heuristic plan union and bounded ownership repair are not exhaustive routing proofs.')
    C.atomic_json(out/'collection_receipt.json',receipt)
    return 75 if stopped.is_set() else (0 if ready else 2)

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('design','wave','judge','frozen-release','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--inst',choices=U.INSTANCES,required=True);p.add_argument('--workers',type=int,default=4)
    p.add_argument('--max-variants',type=int,default=64);p.add_argument('--seconds',type=float,default=300)
    p.add_argument('--collection-seconds',type=float,default=None,help='Checkpoint deadline; returns75 with durable partial cells. Resume same output in a new process.')
    a=p.parse_args(argv)
    if a.workers<1 or a.max_variants<2 or a.seconds<=0 or (a.collection_seconds is not None and a.collection_seconds<=0):p.error('invalid worker/solve/checkpoint limits')
    for k in ('design','wave','judge','frozen_release','out'):setattr(a,k,getattr(a,k).resolve())
    C,W=U.frozen(a.frozen_release);a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.collection.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 73
        own_output(a,C)
        def interrupted(sig,_frame):
            W.terminate_active_judges();C.atomic_json(a.out/'collection_receipt.json',dict(status='interrupted',signal=sig,ended_unix=time.time()));raise SystemExit(128+sig)
        old={s:signal.signal(s,interrupted) for s in (signal.SIGTERM,signal.SIGINT)}
        try:return execute(a,C,W)
        except Exception:
            C.atomic_json(a.out/'collection_receipt.json',dict(status='collector_failed',error=traceback.format_exc(),ended_unix=time.time()));return 1
        finally:
            for s,h in old.items():signal.signal(s,h)

if __name__=='__main__':raise SystemExit(main())
