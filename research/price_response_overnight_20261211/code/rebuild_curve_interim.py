#!/usr/bin/env python3
"""Interim Figure15 from whole, audited instances of the frozen 15-level campaign.

No solves, native mutations, full-campaign promotion, or incomplete-plan filtering.
The paired historical comparison is produced by summarize_curve_vs_constant.py.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

SCHEMA='curve-interim-pipeline-v1'
FROZEN={
 'adapt_curve_collection.py':'6bd2fe06831c5c6c7f9bfb477d2a8e25e6ab676a5fe7117e5f8af877f619e8a9',
 'curve_analysis_core.py':'67c43f348f239871995a0d8a7c7e9699f811c586e5ba9eae36e6fad0fdda0d89',
 'rebuild_curve_analysis.py':'36beee3991dc9c64ea7bb5fbbe7ffb46fcd8acb3dc5e36f28bbe998c7a1f6ef0',
 'compare_charging_physics.py':'e5ea865c68b1249454e340d02403e95b071b23bbff78d2354c13bef96958ecc9',
 'cost_plan_v7.py':'abab0d544407ed3037e7004e55d8d57b349e404fa741a33d16e927ae4e7d70bd',
 'repair_trip_sequences.py':'990ac8e17b24737ae039bfa43eb5ff9d0e3332128746409f46fd6d972a839d6b',
 'run_gen_curve3.py':'a97085de8bcec86a6dece5875c55e9102baaac878b8b9b2ade4c1660e1576e3a'}
LEGACY={
 'paperfig_style.py':'aa70cb418b8e075ee4bcc3c75553efef830a0459c56c466810c0f06a6883ec5a',
 'sweep_analysis.py':'ad2c06929e60e82c829e1dca4197f3ae6a2efeb7ceb28d4c9c70629fd397494e',
 'sweep_recount.py':'03e473a7d271047b3a8100acc64b47a29adb3b6c82bdc76a8adc88e8d5665b9f',
 'fig_fig15_response_curve.py':'8c5cfbf9acf42a0cd322f64f4bdb3b84903303deae6180fc66c0454975516f20',
 'recount_fig15.py':'e043bb3cb984cfef04f26eb27d9daf658b6d1eeb861fac0e76c3f9d44e60ef06',
 'pooling_effect.py':'ce4e499c12a348e4c01a01611a33047bb63100d0daff5f09ea026c34dc6af712',
 'switch_robustness.py':'c0435cedcff7031f9c928dcba1ca43ce68926915c9d4cc2da18f543ab398d8c9'}

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(ok,reason):
    if not ok:raise ValueError(reason)
def frozen(release):
    code=Path(release).resolve()/'code'
    for name,digest in FROZEN.items():require(sha(code/name)==digest,'frozen source differs: '+name)
    sys.path.insert(0,str(code))
    mods=[importlib.import_module(n) for n in ('adapt_curve_collection','curve_analysis_core','rebuild_curve_analysis')]
    for module in mods:require(Path(module.__file__).resolve().parent==code,'imported another frozen release')
    return mods

def authenticate_subset(C,root,instances):
    """Accept the adapter's explicit scope proof without altering its report."""
    root=Path(root);r=C.json_read(root/'adapter_report.json');instances=list(instances)
    require(r.get('schema')=='curve-collection-adapter-v1' and r.get('scope_ready') is True and not r.get('issues'),'subset adapter is not scope_ready')
    require(r.get('requested_instances')==instances and r.get('price_levels')==list(C.LEVELS),'subset/grid differs')
    require(r.get('evaluation_curve')=='giro' and r.get('fixed_fleet')==5 and r.get('family')=='fpC' and r.get('evaluation_max_trip2trip')==57.,'subset physics differs')
    require(set(r['instances'])==set(instances) and all(s['publication_ready'] for s in r['instances'].values()),'instance readiness differs')
    expected=r.get('output_sha256') or {};actual={str(p.relative_to(root)) for p in (root/'rows_sweep_curve').glob('*/*.jsonl')}
    require(actual and actual=={p for p in expected if p.startswith('rows_sweep_curve/') and p.endswith('.jsonl')},'subset row inventory differs')
    require({'sweep_provenance_curve.csv','runs_table_curve.csv','provenance_origins_curve.jsonl'}<=set(expected),'subset provenance missing')
    for relative,h in expected.items():
        p=Path(relative);require(not p.is_absolute() and '..' not in p.parts and sha(root/p)==h,'subset export changed: '+relative)
    pools,diag=C.load_pools(root/'rows_sweep_curve',curve=True,instances=instances,strict=True)
    require(diag['ready'],'independent complete accepted/native-optimal grid check failed')
    for inst,pool in pools.items():
        require(set(pool)==set(r['instances'][inst]['eligible_plans']),'complete-plan union differs from adapter')
        require(all(p['status'] in {'complete_optimal_grid','proved_infeasible_grid','excluded_nonfive_fleet'} for p in r['instances'][inst]['plans']),'partial candidate cannot be dropped')
    require(r['accepted_rows_exported']==diag['complete_cells'],'adapter row count differs from complete plan union')
    return r,pools,diag

def choose_instances(a,A,C,private):
    if a.instances:
        require(len(a.instances)==len(set(a.instances)) and set(a.instances)<=set(C.INSTANCES),'invalid or duplicate requested instances')
        return [i for i in C.INSTANCES if i in a.instances],[]
    chosen=[];omitted=[]
    for inst in C.INSTANCES:
        target=private/'probes'/inst
        report=A.adapt(a.collections_root,target,a.manifest,a.wave,[inst])
        try:
            authenticate_subset(C,target,[inst]);chosen.append(inst)
        except (ValueError,OSError,KeyError,TypeError) as exc:
            omitted.append(dict(inst=inst,reason=str(exc),adapter_report=str(target/'adapter_report.json'),issues=report['issues']))
    require(chosen,'No complete costed instance; no interim figure can be produced')
    return chosen,omitted

def isolation(a,R):
    for source in (a.wave,a.historical_root,a.collections_root,a.frozen_release):
        require(not R.within(a.out,source) and not R.within(source,a.out),'interim output must be outside source/full-result trees')
        require(not R.within(a.private_dir,source) and not R.within(source,a.private_dir),'private stage must be outside source trees')
    require(not R.within(a.out,a.private_dir) and not R.within(a.private_dir,a.out),'private stage and output must be separate')
    require(Path(a.out).name not in {'figs_curve_20261210','figs_paper_20261209'},'reserved historical/full-curve output name')

def rebuild(a,A,C,R):
    isolation(a,R);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);receipt=out/'pipeline_receipt.json'
    previous=list(out.iterdir())
    if previous:
        require(receipt.is_file() and C.json_read(receipt).get('schema')==SCHEMA,'refusing to overwrite foreign/full-curve output')
        archive=out/'history'/str(time.time_ns());archive.mkdir(parents=True)
        for path in previous:
            if path.name!='history':shutil.move(str(path),str(archive/path.name))
    report=dict(schema=SCHEMA,status='running',interim=True,full_campaign_publication_ready=False,started_unix=time.time(),
        instances=[],n_instances=0,campaign_instances=9,levels=list(C.LEVELS),reasons=[],stages=[],source_hashes={},output_sha256={},
        selection_method='explicit_subset' if a.instances else 'complete_instance_discovery',
        proof_scope='Accepted native-optimal fixed-sequence cells on the complete recorded candidate union; heuristic routing pool, not global optimality.',
        deferred=['full nine-instance rebuild','deepdives','own-plan masks','new simulations'])
    C.json_write(receipt,report)
    try:
        labels=C.json_read(a.comparison_metadata)
        for mode in ('historical','curve'):
            require(all(isinstance(labels[mode].get(k),str) and labels[mode][k].strip() for k in ('solver_version','initialization','convergence')),'comparison labels incomplete')
        report['comparison']=dict(labels=labels,metadata_path=str(a.comparison_metadata),metadata_sha256=sha(a.comparison_metadata))
        report['source_hashes'][str(a.comparison_metadata)]=sha(a.comparison_metadata)
        for name,digest in LEGACY.items():
            path=Path(a.historical_root)/'code'/name;require(sha(path)==digest,'legacy source differs: '+name);report['source_hashes'][str(path)]=digest
        for name,digest in FROZEN.items():report['source_hashes'][str(Path(a.frozen_release)/'code'/name)]=digest
        report['source_hashes'][str(Path(__file__).resolve())]=sha(__file__)
        Path(a.private_dir).mkdir(parents=True,exist_ok=True)
        private=Path(tempfile.mkdtemp(prefix='curve-interim-',dir=a.private_dir));report['private_root']=str(private)
        instances,omitted=choose_instances(a,A,C,private)
        report.update(instances=instances,n_instances=len(instances),omitted_instances=omitted,
            not_in_subset=[i for i in C.INSTANCES if i not in instances],label=f'Interim, {len(instances)} of 9 instances')
        adapter=private/'adapter';A.adapt(a.collections_root,adapter,a.manifest,a.wave,instances)
        ar,pools,diag=authenticate_subset(C,adapter,instances)
        report.update(adapter_root=str(adapter),adapter_report_path=str(adapter/'adapter_report.json'),adapter_report_sha256=sha(adapter/'adapter_report.json'),
            adapter_scope_ready=ar['scope_ready'],adapter_publication_ready=ar['publication_ready'],independent_grid_audit=diag,
            common_proof_counts=dict(instances=len(instances),price_levels=15,five_bus_plans=sum(map(len,pools.values())),accepted_and_optimal_cells=diag['complete_cells'],incomplete_or_timed_cells=0))
        R.merge_hashes(report['source_hashes'],ar['source_hashes']);R.merge_hashes(report['source_hashes'],diag['source_hashes'])
        report['source_hashes'][str(adapter/'adapter_report.json')]=report['adapter_report_sha256']
        for rel,h in ar['output_sha256'].items():report['source_hashes'][str(adapter/rel)]=h
        stage,patches=R.private_stage(Path(a.historical_root),adapter,private/'analysis')
        figure=stage/'code/fig_fig15_response_curve.py';text=figure.read_text();needle='fig.tight_layout(w_pad=2.0)'
        require(text.count(needle)==1,'interim title patch target changed')
        text=text.replace(needle,needle+f"\nfig.suptitle({report['label']!r}, y=1.14, fontsize=10)")
        figure.write_text(text);report['private_stage']=str(stage)
        report['compatibility_patches']=patches+['Interim n/9 title added only to private Figure15 copy. No mathematical changes.']
        report['private_code_hashes']={str(p):sha(p) for p in (stage/'code').glob('*.py')}
        R.merge_hashes(report['source_hashes'],report['private_code_hashes'])
        args=['--rows',stage/'rows_sweep_giro','--provenance',stage/'sweep_provenance.csv','--runs-table',stage/'runs_table.csv']
        for script,arguments,sentinel in [('sweep_analysis.py',args,None),('sweep_recount.py',[*args,'--tables',stage],'RECOUNT OK'),
             ('fig_fig15_response_curve.py',[],None),('recount_fig15.py',[*args,'--tables',stage],'RECOUNT15 OK')]:
            report['stages'].append(R.execute(stage,a.python,script,arguments,sentinel))
        report['independent_selection_recount']=C.verify_selection_tables(pools,C.provenance(stage/'sweep_provenance.csv'),stage)
        for name in ('sweep_table.csv','sweep_switch.csv','response_curve_table.csv','sweep_checks.txt'):shutil.copy2(stage/name,out/name)
        for name in ('sweep_provenance_curve.csv','runs_table_curve.csv'):shutil.copy2(adapter/name,out/name)
        figs=stage/'figs_curve_20261210'
        for suffix in ('.pdf','.png','_data.csv','_caption.md'):shutil.copy2(figs/('fig15_response_curve'+suffix),out/('fig15_response_curve'+suffix))
        caption=out/'fig15_response_curve_caption.md'
        plain=caption.read_text().replace('solver tolerance','reporting materiality tolerance').replace('every plan costed exactly at every level','every plan costed to a native fixed-sequence optimum within solver tolerances at every level')
        caption.write_text(report['label']+'. Only complete costed instances are included: '+', '.join(instances)+'.\n\n'+plain+
            '\nNative fixed-sequence optima and physical acceptance are required for every retained plan at all15 levels. This interim subset is availability-selected and is not a representative nine-instance estimate. Physics, solver version, initialization and convergence differ from the historical240kW campaign. Distance and energy responses are not bounds on the globally optimal response.\n')
        report['pdf_render']=R.render_pdf(out/'fig15_response_curve.pdf',private/'pdf_preview')
        # Re-read latest build inventory at the end; a new attempt invalidates this snapshot.
        final=private/'final_audit';A.adapt(a.collections_root,final,a.manifest,a.wave,instances)
        final_report,final_pools,_=authenticate_subset(C,final,instances)
        require(final_report['source_hashes']==ar['source_hashes'] and final_report['output_sha256']==ar['output_sha256'],'native inputs changed during interim analysis')
        require({i:set(p) for i,p in final_pools.items()}=={i:set(p) for i,p in pools.items()},'completed plan union changed')
        for path,h in report['source_hashes'].items():require(sha(path)==h,'source changed during interim rebuild: '+path)
        report.update(status='verified',finished_unix=time.time(),max_panels_per_figure=2,external_publication_ready=False)
    except (ValueError,OSError,KeyError,TypeError,ImportError,subprocess.SubprocessError) as exc:
        report.update(status='blocked',finished_unix=time.time());report['reasons'].append(str(exc))
    report['output_sha256']={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!=receipt.name}
    C.json_write(receipt,report);return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('collections-root','wave','historical-root','frozen-release','private-dir','out','comparison-metadata'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--manifest',type=Path,nargs='+',required=True)
    group=p.add_mutually_exclusive_group(required=True);group.add_argument('--instances',nargs='+');group.add_argument('--discover-complete',action='store_true')
    p.add_argument('--python',default=sys.executable);a=p.parse_args(argv)
    for key in ('collections_root','wave','historical_root','frozen_release','private_dir','out','comparison_metadata'):setattr(a,key,getattr(a,key).resolve())
    a.manifest=[p.resolve() for p in a.manifest];A,C,R=frozen(a.frozen_release)
    report=rebuild(a,A,C,R);print(json.dumps(dict(status=report['status'],instances=report['instances'],reasons=report['reasons'])))
    return 0 if report['status']=='verified' else 2

if __name__=='__main__':raise SystemExit(main())
