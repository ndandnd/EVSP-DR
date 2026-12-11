"""Opt-in per-plan weighted costing/admission bridge, not a campaign launcher."""
import importlib.util
from pathlib import Path
import sys

from neighbor_tariffs import LEVELS,authenticate_tariff,read,require,sha,write
from weighted_replay import audit_schedule

FROZEN={'curve_analysis_core.py':'67c43f348f239871995a0d8a7c7e9699f811c586e5ba9eae36e6fad0fdda0d89',
    'cost_plan_v7.py':'abab0d544407ed3037e7004e55d8d57b349e404fa741a33d16e927ae4e7d70bd',
    'run_gen_curve3.py':'a97085de8bcec86a6dece5875c55e9102baaac878b8b9b2ade4c1660e1576e3a',
    'repair_trip_sequences.py':'990ac8e17b24737ae039bfa43eb5ff9d0e3332128746409f46fd6d972a839d6b'}
JUDGE_SHA='94c392eef3bd2abfe1a8a0718e7fb03c7de2404735b6cc80341439a43451d6c4'
HELPERS=read(Path(__file__).with_name('reviewed_helpers.json'))

def authenticate_helpers(judge,env,provenance=None):
    """Bind helper bytes to the reviewed inventory before importing the judge."""
    expected={}
    for name,record in HELPERS.items():
        folder=Path(judge).parent if name.startswith('evaluate_blocks') else Path(env['PR_WCP'])
        path=(folder/record['file']).resolve()
        require(sha(path)==record['sha256'],'unreviewed native helper '+name)
        expected[name]={'path':str(path),'sha256':record['sha256']}
    if provenance is not None:
        require(provenance['helpers']==expected,'native helper inventory/origins differ')
    return expected

def authenticate_row_tariff(row,price):
    require(row.get('family')==price['id'].rsplit('_',1)[0] and type(row.get('theta')) in (int,float)
            and row['theta']==price['level_pct']/100,'native row family/theta differs from tariff')

def frozen(release):
    code=Path(release)/'code'
    for name,digest in FROZEN.items():require(sha(code/name)==digest,'unreviewed frozen helper '+name)
    result=[]
    for name in ('cost_plan_v7','curve_analysis_core','repair_trip_sequences'):
        spec=importlib.util.spec_from_file_location('neighbor_'+name,code/(name+'.py'));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);result.append(module)
    return result

def authenticate_grid(prices,root,inst):
    require(len(prices)==len({p['id'] for p in prices})==15,'one complete15-cell arm required')
    require({p['level_pct'] for p in prices}==set(LEVELS),'registered15-level grid differs')
    require(len({(p['family'],p['target'],p['neighbor'],p['alpha']) for p in prices})==1,'mixed neighbor arms')
    for p in prices:
        require(p['inst']==inst and p['id']==f"{p['family']}-{inst}_{p['level_pct']:03d}",'native tariff identity differs')
        authenticate_tariff(p,root)

def authenticate_cell(cell,price,root,W,expected_plan_id,repair):
    """Read original durable evidence; never relabel an old row to a new tariff."""
    weights=authenticate_tariff(price,root)
    rp=Path(cell['receipt_path']);raw=Path(cell['raw_path']);rec=read(rp)
    require(sha(rp)==cell['receipt_sha256'] and sha(raw)==cell['raw_sha256']==rec['raw_sha256'],'native receipt/raw changed')
    require(raw.resolve()==rp.parent.resolve()/'raw_rows.jsonl','native raw path differs from attempt')
    require(read(rp.parent/'complete.json')['receipt_sha256']==sha(rp),'native completion marker differs')
    fp=rec['fingerprint'];require(W.identity(fp)==rec['fingerprint_sha256'],'native fingerprint changed')
    require(fp['worker_sha256']==FROZEN['cost_plan_v7.py'] and fp['sources']['judge_sha256']==JUDGE_SHA,'native judge/worker source differs')
    authenticate_helpers(fp['sources']['judge'],fp['sources']['env'],fp['sources'])
    W.authenticate_sources(fp['sources'],Path(fp['sources']['judge']).resolve(),fp['sources']['env'])
    for source in fp['inputs'].values():require(sha(source['path'])==source['sha256'],'native input changed')
    require(fp['physics']==W.physics('giro',57),'native curve/wait physics differs')
    case=fp['case'];require(case['price_id']==price['id'] and case['inst']==price['inst'] and case['buses']==5,'native case differs')
    require(case['price_sha256']==price['sha256'] and case['shape_sha256']==price['shape_sha256'],'native weighted tariff hash differs')
    require((Path(fp['sources']['env']['PR_ROOT'])/'prices'/(price['id']+'.csv')).resolve()==(Path(root)/(price['id']+'.csv')).resolve(),'native tariff location differs')
    require(repair.canonical_plan_id(case['sequences'])==expected_plan_id,'native fixed trip sequences differ')
    require(Path(fp['inputs']['plan']['path']).resolve()==Path(case['plan_path']).resolve()
            and fp['inputs']['plan']['sha256']==case['plan_sha256'],'native plan input binding differs')
    require(sorted(tuple(r['trips']) for r in read(case['plan_path']))==[tuple(s) for s in case['sequences']],'native plan sequences differ')
    row=W.load_one_row(raw);authenticate_row_tariff(row,price);status,proof=W.validate_row(row,fp)
    require(status==cell['status']==rec['status'] and proof==rec['solution_class'] and rec['returncode']==0,'native scientific verdict differs')
    return row,status,proof,weights

def admit_grid(summary,prices,root,inst,expected_plan_id,problem,arcs,W,core,repair):
    """Per-plan gate only. Caller must authenticate graph inputs before this API."""
    authenticate_grid(prices,root,inst);by={p['id']:p for p in prices};cells=summary['cells']
    require(len(cells)==len({c['price_id'] for c in cells}),'duplicate native worker cells')
    require({c['price_id'] for c in cells}<=set(by),'foreign native worker cell')
    report=dict(schema='weighted-neighbor-grid-v1',status='incomplete',complete_accepted=False,complete_optimal=False,
        publication_ready=False,plan_id=expected_plan_id,inst=inst,missing_cells=sorted(set(by)-{c['price_id'] for c in cells}),cells=[])
    accepted=[];exact=[]
    for cell in cells:
        record=dict(price_id=cell['price_id'],status=cell['status'],native_attempt=cell.get('attempt'))
        if cell['status'] not in ('accepted','infeasible'):
            report['cells'].append(record);continue
        try:
            p=by[cell['price_id']];row,status,proof,weights=authenticate_cell(cell,p,root,W,expected_plan_id,repair)
            record['proof_class']=proof
            if status=='accepted':
                metrics=audit_schedule(row,problem,arcs,weights,core,p['target'],p['neighbor'])
                record.update(physical_recount='verified',optimal=row['milp']['optimal'])
                joined=dict(row,neighbor_accounting={k:v for k,v in metrics.items() if k!='hourly'},
                    neighbor_provenance=dict(target=p['target'],neighbor=p['neighbor'],alpha=p['alpha'],plan_id=expected_plan_id,
                        receipt_sha256=cell['receipt_sha256'],raw_sha256=cell['raw_sha256'],shape_sha256=p['shape_sha256']))
                accepted.append(joined)
                if row['milp']['optimal']:exact.append(joined)
        except (ValueError,OSError,KeyError,TypeError) as exc:record.update(status='weighted_admission_failed',reason=str(exc))
        report['cells'].append(record)
    statuses={c['status'] for c in report['cells']}
    if 'accepted' in statuses and 'infeasible' in statuses or summary.get('consistency_failure'):
        accepted=[];exact=[];report['status']='objective_only_feasibility_contradiction'
    else:
        report['complete_accepted']=len(accepted)==15;report['complete_optimal']=len(exact)==15
        report['status']='complete_optimal' if len(exact)==15 else 'complete_accepted_unproved' if len(accepted)==15 else 'incomplete'
        if len(cells)==15 and statuses=={'infeasible'}:report['status']='proved_infeasible_grid'
    report['proof_scope']='Only this fixed five-bus plan and weighted price grid; campaign common pool/baseline not certified'
    authenticate_grid(prices,root,inst)
    return dict(report=report,accepted_rows=accepted,exact_cost_rows=exact)

def cost_neighbor_grid(*,release,judge,inst,plan_path,prices,out_dir,env,problem,arcs,graph_source_hashes,seconds=300):
    """Explicit opt-in solve API; never called by tariff preparation or tests by default.

    This preserves the frozen worker's durable attempts and cache identity. It
    does not freeze/expand campaign pools or select a new baseline.
    """
    W,core,repair=frozen(release);require(sha(judge)==JUDGE_SHA,'unreviewed judge')
    authenticate_helpers(judge,env)
    provenance=W.source_snapshot(judge,env,None);authenticate_helpers(judge,env,provenance)
    root=Path(env['PR_ROOT'])/'prices';authenticate_grid(prices,root,inst)
    for p,h in graph_source_hashes.items():require(sha(p)==h,'graph source changed')
    required={str((Path(env['PR_ROOT'])/'instances'/(inst+'.csv')).resolve()),str((Path(env['PR_DATA'])/'Ref_dict.csv').resolve()),str((Path(env['PR_DATA'])/'par_ref_dhd.csv').resolve())}
    require(required<=set(map(lambda p:str(Path(p).resolve()),graph_source_hashes)),'graph-input provenance incomplete')
    records=read(plan_path);require(len(records)==5,'fixed-five input required');pid=repair.canonical_plan_id([r['trips'] for r in records])
    summary=W.cost_plan(judge=judge,inst=inst,plan_path=plan_path,prices=prices,out_dir=out_dir,env=env,charge_curve='giro',max_trip2trip=57,seconds=seconds,threads=1,judge_provenance=provenance)
    result=admit_grid(summary,prices,root,inst,pid,problem,arcs,W,core,repair)
    for p,h in graph_source_hashes.items():require(sha(p)==h,'graph source changed during costing')
    authenticate_helpers(judge,env,provenance)
    for name,rows in [('weighted_accepted_rows.jsonl',result['accepted_rows']),('weighted_exact_cost_rows.jsonl',result['exact_cost_rows'])]:
        W.atomic_text(Path(out_dir)/name,''.join(__import__('json').dumps(row,allow_nan=False)+'\n' for row in rows))
    write(Path(out_dir)/'weighted_grid_report.json',result['report']);return result
