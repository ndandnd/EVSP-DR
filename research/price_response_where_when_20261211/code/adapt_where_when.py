"""Authenticate one common plan pool and export eight separate legacy row layouts.

Publication requires every five-bus candidate to have a complete registered grid
of accepted native-optimal cells or native infeasibility proofs. Partial candidates
never silently vanish.
"""
import argparse
from collections import Counter
import csv
import fcntl
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import where_when_common as U
from collect_where_when_v7 import ARTIFACTS

SCHEMA='where-when-analysis-input-v1'

def lines(path):
    raw=Path(path).read_bytes();U.require(not raw or raw.endswith(b'\n'),'truncated JSONL')
    return [json.loads(x) for x in raw.splitlines()]

def audit_instance(C,W,design,wave,inst,folder):
    d,case,prices=U.read_design(design,wave,inst);requested={p['id']:p for p in prices}
    rp=folder/'collection_receipt.json';receipt=json.loads(rp.read_text())
    U.require(receipt.get('schema')=='where-when-collection-v1','collection lacks final authenticated receipt')
    U.require(receipt['inst']==inst and receipt['design_sha256']==U.sha(design),'collection design/instance mismatch')
    U.require(set(receipt['output_sha256'])==set(ARTIFACTS),'missing collection artifact hashes')
    hashes={str(rp):U.sha(rp),str(design):U.sha(design)}
    for name,h in receipt['output_sha256'].items():U.require(U.sha(folder/name)==h,'collection artifact changed');hashes[str(folder/name)]=h
    U.file_guard(receipt['source_files']);hashes.update(receipt['source_files'])
    sources,instances,events,_=U.common_sources(C,d,wave,inst)
    for source in sources:hashes[source['origin']['source_file']]=source['origin']['source_sha256']
    for item in d['manifests']:hashes[item['path']]=item['sha256']
    U.require(events==json.loads((folder/'build_inventory.json').read_text()),'latest build inventory changed')
    U.require(all(e['state'] in {'collected','no_selection'} for e in events),'build inventory incomplete or failed')
    snap=json.loads((folder/'pool_snapshot.json').read_text());outcomes=json.loads((folder/'plan_outcomes.json').read_text())
    U.require(snap['candidate_pool_complete'] is True and receipt['candidate_pool_complete'] is True,'materialized candidate pool incomplete')
    plans={p['plan_id']:p for p in snap['plans']}
    U.require(len(plans)==len(snap['plans']) and bool(plans),'duplicate/empty candidate pool')
    U.require(len(outcomes)==len(plans) and {o['plan_id'] for o in outcomes}==set(plans),'outcomes omit or duplicate candidates')
    expected_hash=U.identity([dict(plan_id=p['plan_id'],fleet=p['fleet'],sequences=p['sequences']) for p in snap['plans']])
    U.require(snap['common_pool_sha256']==receipt['common_pool_sha256']==expected_hash,'common pool identity mismatch')
    # Rebuild the bounded sequence union from the authenticated current sources.
    seed=wave/'root/seeds'/f'giro_{inst}.json';seed_records=json.loads(seed.read_text())
    sources.append(dict(inst=inst,records=seed_records,origin=dict(source_kind='giro_fixed_duties',candidate_group='giro_comparator',
        source_file=str(seed),source_sha256=U.sha(seed),original_fleet=len(seed_records),build_curve=None,build_price=None,build_family=None,build_wait_limit=None)))
    reports=json.loads((folder/'repair_report.json').read_text())
    limits={r['assignment_limit'] for r in reports};U.require(len(limits)==1,'mixed ownership enumeration limits')
    rebuilt,reports_now=C.merge_variants(sources,instances,limits.pop())
    U.require(reports_now==reports,'repair evidence changed')
    rebuilt={p['plan_id']:p for p in rebuilt};U.require(set(rebuilt)==set(plans),'candidate union omitted or added a plan')
    accepted={};exact={}
    for name,index in [('accepted_rows.jsonl',accepted),('exact_cost_rows.jsonl',exact)]:
        for row in lines(folder/name):
            key=(row['collection']['plan_id'],row['price_id']);U.require(key not in index,'duplicate joined row');index[key]=row
    seen=set();states=[];exports={};provenance=[];all_origins=[]
    for outcome in outcomes:
        pid=outcome['plan_id'];plan=plans[pid]
        U.require(U.identity([plan['sequences'],plan['origins']])==U.identity([rebuilt[pid]['sequences'],rebuilt[pid]['origins']]),'plan or origins differ from union')
        U.require(outcome['origins']==plan['origins'] and outcome['fleet']==plan['fleet'],'outcome provenance mismatch')
        U.require(U.sha(plan['plan_file'])==plan['plan_sha256'],'materialized plan changed')
        cells=outcome['costing']['cells'];ids=[c['price_id'] for c in cells]
        U.require(len(ids)==len(set(ids)) and not set(ids)-set(requested),'duplicate/unrequested cell')
        has_giro=any(o['source_kind']=='giro_fixed_duties' for o in plan['origins']);alias='giro' if has_giro else pid
        statuses=[];native_rows=[]
        for cell in cells:
            status=cell['status'];statuses.append(status)
            if status not in {'accepted','infeasible'}:continue
            native,fp=U.load_cell(W,cell);price=requested[cell['price_id']]
            U.require(fp['physics']==W.physics('giro',57),'native cell physics differs')
            U.require(fp['sources']['judge_sha256']==d['judge_provenance']['judge_sha256']==U.JUDGE_SHA,'native judge differs from design')
            hashes[fp['sources']['judge']]=fp['sources']['judge_sha256']
            U.require(fp['case']['inst']==inst and fp['case']['price_id']==price['id'] and fp['case']['price_sha256']==price['sha256'] and fp['case']['shape_sha256']==price['shape_sha256'],'native tariff/instance differs')
            U.require(fp['case']['plan_sha256']==plan['plan_sha256'] and Path(fp['case']['plan_path']).resolve()==Path(plan['plan_file']).resolve(),'native plan input differs')
            U.require(fp['case']['buses']==plan['fleet'] and sorted(tuple(s) for s in fp['case']['sequences'])==sorted(tuple(s) for s in plan['sequences']),'native fixed trip sequences differ')
            U.require(fp['limits']=={'seconds':float(snap['seconds_per_solve']),'threads':1,'wall_seconds':float(snap['seconds_per_solve']+120)},'native costing limits differ')
            U.require(fp['inputs']['instance']['sha256']==case['csv_sha256'] and fp['inputs']['reference']['sha256']==U.DATA_SHA['Ref_dict.csv'] and fp['inputs']['deadhead']['sha256']==U.DATA_SHA['par_ref_dhd.csv'],'native data differs')
            U.require({k:v['sha256'] for k,v in fp['sources']['helpers'].items()}=={k:v['sha256'] for k,v in d['judge_provenance']['helpers'].items()},'native helper provenance differs')
            for k in ('receipt_path','raw_path'):hashes[cell[k]]=U.sha(cell[k])
            for rec in fp['inputs'].values():hashes[rec['path']]=rec['sha256']
            for rec in fp['sources']['helpers'].values():hashes[rec['path']]=rec['sha256']
            key=(pid,price['id'])
            if status=='infeasible':U.require(key not in accepted and key not in exact,'infeasible row was joined');continue
            U.require(cell.get('join_eligible') is True and key in accepted,'accepted cell missing from join')
            row=accepted[key];seen.add(key)
            U.require({k:v for k,v in row.items() if k not in {'collection','costing_cell'}}==native,'joined row differs from native output')
            U.require(row['costing_cell']['fingerprint_sha256']==U.identity(fp),'joined fingerprint differs')
            meta=row['collection'];U.require(meta['origins']==plan['origins'] and meta['fleet']==plan['fleet'] and meta['common_pool_sha256']==expected_hash and meta['evaluation_family']==price['family'],'joined provenance differs')
            U.require((key in exact)==(native['milp']['optimal'] is True),'exact rows disagree with native proof')
            if key in exact:U.require(exact[key]==row,'exact row differs from accepted row')
            native_rows.append(row)
        complete=len(cells)==len(requested) and all(s=='accepted' for s in statuses)
        optimal=complete and all(r['milp']['optimal'] is True for r in native_rows)
        infeasible=len(cells)==len(requested) and all(s=='infeasible' for s in statuses)
        U.require(outcome['complete_accepted_grid']==complete and outcome['complete_optimal_grid']==optimal and outcome['all_grid_infeasible']==infeasible,'grid completion flags differ')
        status='excluded_nonfive_fleet' if plan['fleet']!=5 else 'proved_infeasible_grid' if infeasible else 'complete_optimal_grid' if optimal else 'partial_or_unproved_grid'
        states.append(dict(plan_id=pid,alias=alias,fleet=plan['fleet'],status=status,origins=plan['origins'],cell_status_counts=dict(Counter(statuses)),missing_cells=len(requested)-len(cells)))
        if plan['fleet']==5 and optimal:
            U.require(alias not in exports,'multiple distinct GIRO-labelled plans')
            exports[alias]=native_rows
            builds=[o['build_price'].rsplit('_',1)[1] for o in plan['origins'] if o.get('build_price')]
            provenance.append(dict(inst=inst,set=alias,build_pct='' if has_giro else min(map(int,builds)),source='GIRO' if has_giro else 'common_union',plan_id=pid,fleet=5,origin_count=len(plan['origins']),origins_json=json.dumps(plan['origins'],sort_keys=True)))
        all_origins.extend(dict(inst=inst,plan_id=pid,alias=alias,origin=o) for o in plan['origins'])
    U.require(seen==set(accepted),'unaccounted accepted row')
    issues=[dict(kind='partial_or_unproved_grid',inst=inst,plan_id=p['plan_id']) for p in states if p['status']=='partial_or_unproved_grid']
    if not exports:issues.append(dict(kind='no_complete_five_bus_plan',inst=inst))
    state=dict(eligible_plans=sorted(exports),plan_ids={p['alias']:p['plan_id'] for p in states if p['alias'] in exports},plans=states,
               common_pool_sha256=expected_hash,publication_ready=not issues,candidate_pool_count=len(plans),
               ownership_enumeration_exhaustive=snap['ownership_enumeration_exhaustive'],mask_metadata=case.get('masks'),
               station_ranking=case['station_ranking'],source_baseline_exposures=case.get('source_baseline_exposures'))
    state['builds']=[]
    for event in events:
        r=json.loads((Path(event['attempt'])/'receipt.json').read_text());task=r['task'];pids=sorted({p['plan_id'] for p in states if any(o.get('task_id')==task['id'] for o in p['origins'])})
        hashes[str(Path(event['attempt'])/'receipt.json')]=U.sha(Path(event['attempt'])/'receipt.json')
        state['builds'].append(dict(base=task['runs_dir'],inst=inst,family=task['price_id'].split('-',1)[0],level_pct=int(task['price_id'].rsplit('_',1)[1]),
            arm=task['arm'],finished=True,cg_stop=r.get('cg_stop',''),converged=r.get('cg_pricing_certified') is True,
            buses=r.get('fleet_stage',{}).get('buses',''),selection_state=r.get('selection_state',''),
            task_id=task['id'],attempt=event['attempt'],generation_status=r['status'],latest_attempt_authenticated=True,
            plan_ids=' '.join(pids),initialization_json=json.dumps({k:task.get(k) for k in ('seed','seed_joint','giro_seconds')}),
            generation_budgets_json=json.dumps(task['limits']),receipt_sha256=U.sha(Path(event['attempt'])/'receipt.json')))
    U.file_guard(hashes)
    return state,exports,provenance,all_origins,prices,hashes,issues

def adapt(a,C,W):
    manifest=dict(schema=SCHEMA,publication_ready=False,status='partial',instances={},families={f:list(v) for f,v in U.FAMILIES.items()},
        design_path=str(a.design),design_sha256=U.sha(a.design),
        evaluation_curve='giro',max_trip2trip=57,fleet=5,currency='USD',source_hashes={str(a.design):U.sha(a.design),str(Path(__file__)):U.sha(__file__),str(Path(U.__file__)):U.sha(U.__file__)},tariffs={},issues=[])
    exported={};provenance=[];origins=[]
    for inst in a.instances:
        try:
            state,rows,prov,ori,prices,hashes,issues=audit_instance(C,W,a.design,a.wave,inst,a.collections_root/inst)
            manifest['instances'][inst]=state;manifest['issues'].extend(issues);manifest['source_hashes'].update(hashes)
            exported[inst]=rows;provenance.extend(prov);origins.extend(ori)
            manifest['tariffs'][inst]={f:{str(p['level_pct']):dict(price_path=p['path'],price_sha256=p['sha256'],shape_path=p['shape_path'],shape_sha256=p['shape_sha256']) for p in prices if p['family']==f} for f in U.FAMILIES}
        except (OSError,ValueError,KeyError,TypeError) as exc:
            manifest['instances'][inst]=dict(publication_ready=False,eligible_plans=[],plan_ids={},plans=[])
            manifest['issues'].append(dict(kind='collection_audit_failed',inst=inst,reason=str(exc)))
    U.file_guard(manifest['source_hashes'])
    manifest['publication_ready']=not manifest['issues'] and set(a.instances)==set(U.INSTANCES)
    manifest['status']='verified' if manifest['publication_ready'] else 'partial'
    managed=[*('rows_'+f for f in U.FAMILIES),*('sweep_provenance_'+f+'.csv' for f in U.FAMILIES),*('runs_table_'+f+'.csv' for f in U.FAMILIES),'provenance_origins.jsonl','analysis_manifest.json']
    prior=a.out/'analysis_manifest.json'
    U.require(not any((a.out/n).exists() for n in managed) or (prior.exists() and json.loads(prior.read_text()).get('schema')==SCHEMA),'refusing to replace foreign adapter output')
    with tempfile.TemporaryDirectory(prefix='.where_when_',dir=a.out) as tmp:
        stage=Path(tmp)
        for f in U.FAMILIES:
            (stage/('rows_'+f)).mkdir()
            for inst,plans in exported.items():
                folder=stage/('rows_'+f)/inst;folder.mkdir()
                for alias,rows in plans.items():
                    selected=sorted((r for r in rows if r['collection']['evaluation_family']==f),key=lambda r:r['collection']['surcharge_percent'])
                    (folder/(alias+'.jsonl')).write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in selected))
            with (stage/('sweep_provenance_'+f+'.csv')).open('w') as stream:
                writer=csv.DictWriter(stream,fieldnames=['inst','set','build_pct','source','plan_id','fleet','origin_count','origins_json']);writer.writeheader();writer.writerows(provenance)
            builds=[dict(row,evaluation_family=f) for state in manifest['instances'].values() for row in state.get('builds',[])]
            with (stage/('runs_table_'+f+'.csv')).open('w') as stream:
                fields=['base','inst','family','level_pct','arm','finished','cg_stop','converged','buses','selection_state','task_id','attempt','generation_status','latest_attempt_authenticated','plan_ids','initialization_json','generation_budgets_json','receipt_sha256','evaluation_family']
                writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(builds)
        (stage/'provenance_origins.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in origins))
        manifest['output_sha256']={str(p.relative_to(stage)):U.sha(p) for p in stage.rglob('*') if p.is_file()}
        C.atomic_json(stage/'analysis_manifest.json',manifest)
        archive=a.out/'history'/str(time.time_ns())
        # Remove the old ready marker first; the new manifest is the commit point.
        for name in ['analysis_manifest.json',*managed[:-1]]:
            if (a.out/name).exists():archive.mkdir(parents=True,exist_ok=True);shutil.move(str(a.out/name),str(archive/name))
        for name in managed:os.replace(stage/name,a.out/name)
    return 0 if manifest['publication_ready'] else 2

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('design','wave','frozen-release','collections-root','out'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--instances',nargs='+',choices=U.INSTANCES,default=list(U.INSTANCES));a=p.parse_args(argv)
    for key in ('design','wave','frozen_release','collections_root','out'):setattr(a,key,getattr(a,key).resolve())
    U.require(len(a.instances)==len(set(a.instances)),'duplicate requested instance')
    C,W=U.frozen(a.frozen_release);a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/'.adapter.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return 73
        return adapt(a,C,W)

if __name__=='__main__':raise SystemExit(main())
