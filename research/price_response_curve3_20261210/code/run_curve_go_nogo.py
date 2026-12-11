"""Measure own-cell energy retention using the curve judge, before generation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import traceback
from concurrent.futures import ThreadPoolExecutor

from collect_plans_v7 import atomic_json,sha
from cost_plan_v7 import cost_plan,source_snapshot,terminate_active_judges


def run(design_path,inst,wave,judge,out,seconds=300):
    design=json.loads(Path(design_path).read_text());case=design['instances'][inst]
    expected=[f'{family}-{inst}_{level:03d}' for family in ('ofG7','ugG7') for level in (5,100)]
    if (len(case['diagnostic_prices'])!=4 or set(case['diagnostic_prices'])!=set(expected)):
        raise ValueError('go/no-go requires own and union prices at exactly +5% and +100%')
    env=dict(os.environ,PR_ROOT=str(wave/'root'))
    source=source_snapshot(judge,env,None)
    prices=[]
    for pid in expected:
        path=wave/'root/prices'/(pid+'.csv');shape=path.with_suffix('.shape.json')
        if sha(path)!=case['price_files'][path.name] or sha(shape)!=case['price_files'][shape.name]:
            raise ValueError('adaptive price inputs changed')
        prices.append(dict(id=pid,sha256=sha(path)))
    unique={}
    for label,plan in case['comparators'].items():
        if sha(plan['plan_path'])!=plan['plan_sha256']:raise ValueError('comparator changed')
        if plan['plan_id'] in unique and unique[plan['plan_id']]['plan_sha256']!=plan['plan_sha256']:
            raise ValueError('same plan identity has conflicting comparator contents')
        entry=unique.setdefault(plan['plan_id'],dict(plan,labels=[]));entry['labels'].append(label)
    def evaluate(plan):
        return plan,cost_plan(judge=judge,inst=inst,plan_path=plan['plan_path'],prices=prices,
            out_dir=out/'plans'/plan['plan_id'],env=env,charge_curve='giro',max_trip2trip=57,
            seconds=seconds,threads=1,judge_provenance=source)
    rows=[];outcomes=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for plan,result in pool.map(evaluate,unique.values()):
            outcomes.append(dict(plan_id=plan['plan_id'],labels=plan['labels'],costing=result))
            for cell in result.get('cells',[]):
                if not cell.get('join_eligible'):continue
                row=cell['accepted_row'];q=row['milp'].get('exposure')
                baseline=case['own_flat_charged_kwh']
                rows.append(dict(labels=plan['labels'],plan_id=plan['plan_id'],price_id=row['price_id'],
                    accepted=True,optimal=cell.get('optimal',False),day_cost=row['milp']['day_cost'],
                    energy_in_surcharged_cells_kwh=q,flat_best_charged_kwh=baseline,
                    fraction_of_flat_best_energy=(q/baseline if baseline>0 else None),
                    deadhead_km=row['milp']['deadhead_kwh']/2,receipt_path=cell['receipt_path']))
    verified=bool(outcomes) and all(o['costing'].get('complete_optimal') and not o['costing'].get('technical_failure') for o in outcomes)
    report=dict(schema='curve-own-go-no-go-v1',status='measured' if verified else 'incomplete',inst=inst,
        design_sha256=sha(design_path),rows=rows,outcomes=outcomes,
        decision='Review the +5% own-cell retained energy before generation; no arbitrary numeric threshold is imposed.',
        scope='Fixed trip sequences, any charger, joint plug-constrained v7 curve charging. Feasible costs and fixed-plan optima are distinct.')
    atomic_json(out/'go_nogo.json',report)
    return 0 if verified else 2


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('design','wave','judge','out'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--inst',required=True);p.add_argument('--seconds',type=float,default=300)
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 73
        def stop(sig,_):
            terminate_active_judges();atomic_json(a.out/'go_nogo.json',dict(status='interrupted',signal=sig))
            raise SystemExit(128+sig)
        for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,stop)
        atomic_json(a.out/'go_nogo.json',dict(status='running',inst=a.inst))
        try:return run(a.design,a.inst,a.wave.resolve(),a.judge.resolve(),a.out.resolve(),a.seconds)
        except Exception:
            atomic_json(a.out/'go_nogo.json',dict(status='failed',inst=a.inst,error=traceback.format_exc()))
            raise


if __name__=='__main__':raise SystemExit(main())
