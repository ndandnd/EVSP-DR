"""Solver-free, paired Figure 15 summary from a verified full or interim rebuild."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import time

P0=.0992
REPORT_LEVELS=(10,25,50,100,200)
CORE_SHA='67c43f348f239871995a0d8a7c7e9699f811c586e5ba9eae36e6fad0fdda0d89'
ADAPTER_SHA='6bd2fe06831c5c6c7f9bfb477d2a8e25e6ab676a5fe7117e5f8af877f619e8a9'
AUDIT_HELPERS={'cost_plan_v7.py':'abab0d544407ed3037e7004e55d8d57b349e404fa741a33d16e927ae4e7d70bd',
    'run_gen_curve3.py':'a97085de8bcec86a6dece5875c55e9102baaac878b8b9b2ade4c1660e1576e3a',
    'repair_trip_sequences.py':'990ac8e17b24737ae039bfa43eb5ff9d0e3332128746409f46fd6d972a839d6b'}


class Blocked(ValueError):pass
def need(ok,message):
    if not ok:raise Blocked(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def dump(p,value):Path(p).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
def csv_read(p):
    with Path(p).open() as f:return list(csv.DictReader(f))
def csv_write(p,rows):
    with Path(p).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def ratio(n,d):return n/d if abs(d)>1e-10 else None
def near(a,b):need(abs(a-b)<=.001+1e-7*max(abs(a),abs(b)),f'recount mismatch: {a} != {b}')
def median(values):return statistics.median(values) if values else None
def true(x):return str(x).lower() in ('1','true')
def merge_hashes(target,records):
    for path,digest in records.items():
        key=str(Path(path).resolve());need(key not in target or target[key]==digest,'conflicting source hash: '+key);target[key]=digest


def import_core(path):
    need(sha(path)==CORE_SHA,'unreviewed frozen analysis core')
    spec=importlib.util.spec_from_file_location('overnight_curve_core',path)
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core);return core


def fresh_native_audit(ar,adapter,core_path):
    """Re-enumerate latest attempts, including new files absent from old hashes."""
    path=Path(core_path).with_name('adapt_curve_collection.py');need(sha(path)==ADAPTER_SHA,'unreviewed frozen adapter')
    for name,digest in AUDIT_HELPERS.items():
        need(sha(path.with_name(name))==digest,'unreviewed frozen audit helper: '+name)
        loaded=sys.modules.get(Path(name).stem)
        if loaded is not None:need(Path(loaded.__file__).resolve()==path.with_name(name).resolve(),'another audit helper already imported')
    sys.path.insert(0,str(path.parent))
    spec=importlib.util.spec_from_file_location('overnight_native_adapter',path);A=importlib.util.module_from_spec(spec);spec.loader.exec_module(A)
    needed=list(dict.fromkeys(r['manifest_sha256'] for r in csv_read(adapter/'runs_table_curve.csv')))
    manifests=[]
    for digest in needed:
        candidates=[Path(p) for p,h in ar['source_hashes'].items() if h==digest]
        need(len(candidates)==1,'manifest path identity is missing or ambiguous')
        manifest=read(candidates[0]);need(isinstance(manifest.get('tasks'),list),'manifest identity is not a task manifest');manifests.append(candidates[0])
    waves={Path(s['env']['PR_ROOT']).parent for s in ar['judge_sources']}
    need(len(waves)==1,'native wave root is missing or ambiguous')
    with tempfile.TemporaryDirectory(prefix='curve_summary_native_audit_') as tmp:
        current=A.adapt(Path(ar['collection_root']),Path(tmp)/'adapter',manifests,next(iter(waves)),ar['requested_instances'])
        need(current.get('scope_ready') is True,'latest native attempts/collection are no longer ready')
        need(current['source_hashes']==ar['source_hashes'] and current['output_sha256']==ar['output_sha256'],'native candidate snapshot changed since verified rebuild')
    return dict(status='verified',registered_manifests=len(manifests),latest_attempts_reenumerated=True)


def authenticate(adapter,analysis,core):
    """The adapter and prior independent rebuild are both mandatory commit points."""
    ar=read(adapter/'adapter_report.json');pr=read(analysis/'pipeline_receipt.json')
    need(pr.get('status')=='verified','analysis pipeline is not verified')
    interim=pr.get('schema')=='curve-interim-pipeline-v1'
    need(interim or pr.get('schema')=='curve-analysis-pipeline-v1','unrecognized pipeline schema')
    instances=pr.get('instances') if interim else list(core.INSTANCES)
    need(isinstance(instances,list) and instances and len(instances)==len(set(instances))
         and set(instances)<=set(core.INSTANCES),'invalid paired instance scope')
    need(not interim or pr.get('interim') is True,'interim label missing')
    need(pr.get('adapter_report_sha256')==sha(adapter/'adapter_report.json'),'analysis used a different adapter snapshot')
    need(ar.get('schema')=='curve-collection-adapter-v1' and ar.get('evaluation_curve')=='giro'
         and ar.get('family')=='fpC' and ar.get('fixed_fleet')==5 and ar.get('evaluation_max_trip2trip')==57
         and ar.get('price_levels')==list(core.LEVELS),'adapter science contract differs')
    need(set(ar.get('requested_instances',[]))==set(instances),'adapter/rebuild scope differs')
    need(ar.get('scope_ready') is True and all(ar['instances'][i].get('publication_ready') is True for i in instances),'selected cases are not complete and proved')
    if not interim:need(ar.get('publication_ready') is True,'full campaign is not publication-ready')
    sources={str(adapter/'adapter_report.json'):sha(adapter/'adapter_report.json'),str(analysis/'pipeline_receipt.json'):sha(analysis/'pipeline_receipt.json')}
    for root,hashes in [(adapter,ar.get('output_sha256',{})),(analysis,pr.get('output_sha256',pr.get('output_hashes',{})))]:
        need(bool(hashes),'missing authenticated export hashes')
        for name,digest in hashes.items():
            p=Path(name);need(not p.is_absolute() and '..' not in p.parts,'unsafe export path')
            need(sha(root/p)==digest,'changed authenticated output: '+name);merge_hashes(sources,{str(root/p):digest})
    expected={p for p in ar['output_sha256'] if p.startswith('rows_sweep_curve/') and p.endswith('.jsonl')}
    actual={str(p.relative_to(adapter)) for p in (adapter/'rows_sweep_curve').glob('*/*.jsonl')}
    need(actual==expected and actual,'curve row inventory differs')
    output_hashes=pr.get('output_sha256',pr.get('output_hashes',{}))
    need({'sweep_table.csv','sweep_switch.csv','response_curve_table.csv'}<=set(output_hashes),'rebuild tables not authenticated')
    for record in (ar,pr):
        for name,digest in record.get('source_hashes',{}).items():
            need(sha(name)==digest,'native input or prior analysis source changed');merge_hashes(sources,{name:digest})
    return ar,pr,instances,interim,sources


def derive(pools,provenances,core,instances):
    points=[];intervals=[];switches=[]
    for mode in ('historical','curve'):
        for inst in instances:
            pool=pools[mode][inst];base,selected=core.select_pool(pool,inst,provenances[mode]);zero=pool[base][0]
            d0=zero['milp']['deadhead_kwh']/2;retention_base=pool[base][2]['milp']['exposure'];group=[]
            for level in core.LEVELS:
                name=selected[level];r=pool[name][level];q=r['milp']['exposure'];total=r['charged_kwh'];d=r['milp']['deadhead_kwh']/2
                need(total>0,'literal charging share has zero denominator')
                point=dict(physics=mode,inst=inst,level_pct=level,plan=name,baseline_plan=base,baseline_empty_km=d0,empty_km=d,
                    extra_empty_km=d-d0,surcharge_kwh=q,total_charged_kwh=total,literal_share_pct=100*q/total,
                    retention_baseline_plus2_kwh=retention_base,retention_pct=100*q/retention_base if level and retention_base>=1 else None,
                    baseline_to_theta_average=ratio(d-d0,d0*level/100) if level else None,bill_usd=r['milp']['day_cost'],
                    fixed_bill_usd=pool[base][level]['milp']['day_cost'],native_wait_min=(r.get('physics') or {}).get('max_trip2trip'))
                group.append(point)
            points+=group
            first=next(((a,b) for a,b in zip(group,group[1:]) if a['plan']!=b['plan']),None)
            positive=next(((a,b) for a,b in zip(group,group[1:]) if b['extra_empty_km']>1e-6),None)
            event=dict(physics=mode,inst=inst,first_observed_plan_switch=first is not None,plan_left_pct=first[0]['level_pct'] if first else None,
                plan_right_pct=first[1]['level_pct'] if first else None,plan_delta_empty_km=first[1]['empty_km']-first[0]['empty_km'] if first else None,
                first_positive_extra_distance_left_pct=positive[0]['level_pct'] if positive else None,
                first_positive_extra_distance_right_pct=positive[1]['level_pct'] if positive else None,
                meaning='observed grid interval; finite pool and schedule ties; not a global continuous-price threshold')
            switches.append(event)
            for a,b in zip(group,group[1:]):
                dd=b['empty_km']-a['empty_km'];dt=(b['level_pct']-a['level_pct'])/100
                intervals.append(dict(physics=mode,inst=inst,left_pct=a['level_pct'],right_pct=b['level_pct'],delta_empty_km=dd,delta_theta=dt,
                    adjacent_slope_km_per_usd_per_kwh=dd/(P0*dt),baseline_normalized_interval_sensitivity=ratio(dd,d0*dt),
                    midpoint_arc_elasticity=ratio(dd/((a['empty_km']+b['empty_km'])/2),dt/(1+(a['level_pct']+b['level_pct'])/200)) if a['empty_km']+b['empty_km'] else None))
    indexed={(r['physics'],r['inst'],r['level_pct']):r for r in points}
    retained_cases=[i for i in instances if all(indexed[m,i,2]['retention_baseline_plus2_kwh']>=1 for m in ('historical','curve'))]
    medians=[];slopes=[]
    for level in core.LEVELS:
        rec=dict(level_pct=level,n_cases=len(instances),retention_paired_n=len(retained_cases))
        for mode in ('historical','curve'):
            group=[indexed[mode,i,level] for i in instances]
            rec[mode+'_median_extra_empty_km']=median([r['extra_empty_km'] for r in group])
            rec[mode+'_median_literal_share_pct']=median([r['literal_share_pct'] for r in group])
            rec[mode+'_median_retention_pct']=median([indexed[mode,i,level]['retention_pct'] for i in retained_cases]) if level and retained_cases else None
            rec[mode+'_median_cumulative_normalized_average']=median([r['baseline_to_theta_average'] for r in group if r['baseline_to_theta_average'] is not None])
        medians.append(rec)
        if level:
            rec=dict(left_pct=core.LEVELS[list(core.LEVELS).index(level)-1],right_pct=level,n_cases=len(instances))
            for mode in ('historical','curve'):
                group=[r for r in intervals if r['physics']==mode and r['right_pct']==level]
                for field in ('adjacent_slope_km_per_usd_per_kwh','baseline_normalized_interval_sensitivity','midpoint_arc_elasticity'):
                    values=[r[field] for r in group if r[field] is not None]
                    for name,fn in [('median',statistics.median),('min',min),('max',max)]:rec[mode+'_'+field+'_'+name]=fn(values) if values else None
                    rec[mode+'_'+field+'_n']=len(values)
            slopes.append(rec)
    return dict(points=points,intervals=intervals,switches=switches,medians=medians,slopes=slopes,retained_cases=retained_cases)


def verify_tables(tables,root,mode,instances):
    rows=[r for r in csv_read(root/'sweep_table.csv') if r['inst'] in instances]
    index={(r['inst'],int(r['level_pct'])):r for r in rows}
    points=[r for r in tables['points'] if r['physics']==mode]
    need(len(rows)==len(index)==len(points),'paired sweep grid differs')
    for r in points:
        old=index[r['inst'],r['level_pct']]
        need(old['sel_plan']==r['plan'] and old['fixed_plan']==r['baseline_plan'],'independent selection differs from rebuilt table')
        for key,field in [('sel_empty_km','empty_km'),('sel_extra_empty_km','extra_empty_km'),('sel_surcharged_kwh','surcharge_kwh'),('sel_bill','bill_usd')]:near(float(old[key]),r[field])


def metadata(labels,runs,instances):
    result={}
    for mode in ('historical','curve'):
        label=labels.get(mode,{})
        for field in ('solver_version','initialization','convergence'):need(isinstance(label.get(field),str) and label[field].strip(),'missing comparison metadata '+mode+'.'+field)
        rows=[r for r in runs[mode] if r.get('inst') in instances and r.get('family')=='fpC' and r.get('arm')=='simple'
              and (mode!='historical' or r.get('base') in ('runs_fp','runs_fpdose'))]
        need(bool(rows),'empty generation provenance for '+mode)
        result[mode]=dict(**label,recorded_builds=len(rows),finished_builds=sum(true(r.get('finished')) for r in rows),
            pricing_certified_builds=sum(true(r.get('converged')) for r in rows))
    return result


def fmt(x):return '—' if x is None else f'{x:.2f}'
def bracket(row):return f"({row['plan_left_pct']}, {row['plan_right_pct']}]%" if row['first_observed_plan_switch'] else 'none through +200%'


def render_summary(out,tables,instances,interim,labels,fixture=False):
    scope='SYNTHETIC SOFTWARE TEST - NOT RESEARCH RESULTS' if fixture else f'Interim, {len(instances)} of 9 instances' if interim else 'All nine selected instances'
    lines=[f'# Figure 15: GIRO curve versus constant power — {scope}','',
        'The comparisons below use exactly the same case IDs in both archives. These are different finite routing pools, so the comparison does not isolate charging physics. Historical terminals use 240 kW; new terminals use the GIRO SOC curve. PARX is 60 kW in both.','',
        '| Surcharge | Extra km: 240 | Extra km: curve | Retained %: 240 | Retained %: curve |',
        '|---:|---:|---:|---:|---:|']
    for r in tables['medians']:
        if r['level_pct'] in REPORT_LEVELS:lines.append(f"| +{r['level_pct']}% | {fmt(r['historical_median_extra_empty_km'])} | {fmt(r['curve_median_extra_empty_km'])} | {fmt(r['historical_median_retention_pct'])} | {fmt(r['curve_median_retention_pct'])} |")
    lines+=['',f"Medians of case-level quantities. Retained exposure uses each physics model's flat-best plan recharged at +2% as denominator, on the same {len(tables['retained_cases'])} cases with at least 1 kWh in both denominators. It is not the share of all charged energy; that literal share is exported separately. Extra km uses each model's own flat baseline.",'',
        '| Adjacent interval | km/(USD/kWh): 240 | Curve | Baseline-normalized: 240 | Curve | Midpoint arc: 240 | Curve |','|---:|---:|---:|---:|---:|---:|---:|']
    for r in tables['slopes']:
        if r['right_pct'] in REPORT_LEVELS:
            keys=[m+'_'+f+'_median' for f in ('adjacent_slope_km_per_usd_per_kwh','baseline_normalized_interval_sensitivity','midpoint_arc_elasticity') for m in ('historical','curve')]
            lines.append('| '+f"{r['left_pct']}–{r['right_pct']}%"+' | '+' | '.join(fmt(r[k]) for k in keys)+' |')
    lines+=['','Adjacent slopes divide delta km by 0.0992 × delta surcharge-fraction. Normalized interval sensitivity divides delta km by flat empty km × delta surcharge-fraction. Midpoint arc elasticity divides the distance change relative to midpoint distance by the price change relative to midpoint total targeted price. These differ from the earlier cumulative flat-to-price averages; no single slope is fitted.','',
        '| Case | First observed plan-switch interval: 240 | Curve |','|---|---|---|']
    switches={(r['physics'],r['inst']):r for r in tables['switches']}
    for i in instances:lines.append(f"| {i} | {bracket(switches['historical',i])} | {bracket(switches['curve',i])} |")
    lines+=['','Switches can move when plans are added or reverse between grid points. Intervals are observed finite-pool brackets, not global thresholds. Case spread is descriptive, not a confidence interval.']
    for mode in ('historical','curve'):
        m=labels[mode];wait=sorted({r['native_wait_min'] for r in tables['points'] if r['physics']==mode and r['native_wait_min'] is not None})
        lines+=['',f"{mode.capitalize()}: {m['solver_version']}; {m['initialization']}; native row waiting limit {wait or 'not recorded'} min; {m['pricing_certified_builds']}/{m['recorded_builds']} recorded builds have pricing certificates. {m['convergence']}"]
    lines+=['','All admitted curve cells passed native acceptance and fixed-sequence optimality gates; these do not certify globally optimal routing. Observed distance or energy response is not generally a bound on the true response. Scheduler completion, pricing convergence, finite-pool selection and physical acceptance remain separate.']
    (out/'summary.md').write_text('\n'.join(lines)+'\n')


def render_figure(out,tables,instances,interim,fixture=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(8,3.1),constrained_layout=True)
    for mode,label,color in [('historical','Historical terminal 240 kW','#777777'),('curve','GIRO terminal curve','#0072B2')]:
        rows=tables['medians'];x=[r['level_pct'] for r in rows]
        axes[0].plot(x,[r[mode+'_median_extra_empty_km'] for r in rows],'.-',color=color,label=label,lw=1.2)
        axes[1].plot(x,[r[mode+'_median_retention_pct'] for r in rows],'.-',color=color,lw=1.2)
    axes[0].set_ylabel('Median extra empty distance (km)');axes[1].set_ylabel('Median retained exposure (%)')
    for ax in axes:ax.set_xlabel('Surcharge (%)');ax.spines[['top','right']].set_visible(False);ax.grid(alpha=.15)
    axes[0].legend(fontsize=7)
    scope='SYNTHETIC SOFTWARE TEST - NOT RESEARCH RESULTS' if fixture else f'Interim, {len(instances)} of 9 instances' if interim else 'Same nine cases in both archives'
    fig.suptitle(scope+'; separate finite routing pools',fontsize=10)
    for ext in ('png','pdf'):fig.savefig(out/('curve_vs_constant_paired.'+ext),dpi=180)
    plt.close(fig)
    (out/'curve_vs_constant_paired_caption.md').write_text(scope+'. Paired case IDs; each physics model has its own flat-best baseline. Left: median extra empty km. Right: median exposure divided by the corresponding flat-best plan\'s +2% exposure, with at least 1 kWh in both archives; '+str(len(tables['retained_cases']))+' paired eligible cases. This retained-exposure ratio is not a literal share of total energy. PARX remains 60 kW. Physics, source code, seeding, waiting assumptions and convergence can differ; this is not an isolated physics effect. Fixed-sequence proof does not certify global routing. Descriptive spread, no confidence interval; no bound on true distance/energy response.\n')


def render_pdf(out,tables,instances,interim,labels,fixture=False):
    """One letter-sized page, with explicit rejection of vertical overflow."""
    from html import escape
    from reportlab.pdfgen import canvas
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph,Table,TableStyle
    from reportlab.lib.enums import TA_LEFT
    path=out/'summary.pdf';c=canvas.Canvas(str(path),pagesize=(612,792));width=532;y=752
    style=ParagraphStyle('body',fontName='Helvetica',fontSize=8.5,leading=11,alignment=TA_LEFT,textColor=colors.HexColor('#253041'))
    def para(text,size=8.5,leading=11,bold=False,space=5):
        nonlocal y
        st=ParagraphStyle('line',parent=style,fontSize=size,leading=leading,fontName='Helvetica-Bold' if bold else 'Helvetica')
        p=Paragraph(escape(text),st);_,h=p.wrap(width,730);p.drawOn(c,40,y-h);y-=h+space
    def table(rows,widths):
        nonlocal y
        cells=[[Paragraph(escape(str(v)),style) for v in r] for r in rows]
        t=Table(cells,colWidths=widths,hAlign='LEFT');t.setStyle(TableStyle([
            ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#eaf0f6')),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
            ('LINEBELOW',(0,0),(-1,0),.5,colors.HexColor('#8797aa')),('LINEBELOW',(0,1),(-1,-1),.25,colors.HexColor('#dce3eb')),
            ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),3),('BOTTOMPADDING',(0,0),(-1,-1),3)]))
        _,h=t.wrap(width,730);need(y-h>=40,'one-page PDF overflow');t.drawOn(c,40,y-h);y-=h+8
    scope='SYNTHETIC SOFTWARE TEST - NOT RESEARCH RESULTS' if fixture else f'Interim, {len(instances)} of 9 instances' if interim else 'All nine selected instances'
    para('Figure 15: GIRO curve versus constant power',15,18,True,3);para(scope,10,13,True,7)
    para('Exactly paired case IDs; separate finite routing pools. Historical terminals: 240 kW. New terminals: GIRO SOC curve. PARX: 60 kW in both.',space=7)
    rows=[['Surcharge','Extra km: 240','Extra km: curve','Retained %: 240','Retained %: curve']]
    for r in tables['medians']:
        if r['level_pct'] in REPORT_LEVELS:rows.append(['+'+str(r['level_pct'])+'%',*[fmt(r[k]) for k in ['historical_median_extra_empty_km','curve_median_extra_empty_km','historical_median_retention_pct','curve_median_retention_pct']]])
    table(rows,[64,112,112,122,122])
    para(f"Case medians. Retention uses each model's flat-best +2% exposure, on the same {len(tables['retained_cases'])} cases with denominator >=1 kWh in both archives. It is not share of all charged energy. Each model uses its own flat distance baseline.",8,10,space=7)
    para('Adjacent interval medians: dimensional slope, normalized sensitivity, midpoint arc',9,11,True,4)
    rows=[['Interval','Slope 240 / curve','Normalized 240 / curve','Midpoint arc 240 / curve']]
    for r in tables['slopes']:
        if r['right_pct'] in REPORT_LEVELS:
            values=[' / '.join(fmt(r[m+'_'+f+'_median']) for m in ('historical','curve')) for f in ('adjacent_slope_km_per_usd_per_kwh','baseline_normalized_interval_sensitivity','midpoint_arc_elasticity')]
            rows.append([f"{r['left_pct']}-{r['right_pct']}%",*values])
    table(rows,[64,151,158,159])
    para('Slope = delta km / (0.0992 x delta surcharge fraction), in km/(USD/kWh). Normalized = delta km / (flat km x delta fraction). Midpoint arc = (delta km / midpoint km) / (delta price / midpoint total targeted price). These are not cumulative flat-to-price averages.',8,10,space=7)
    para('First-observed plan-switch intervals',9,11,True,4)
    switches={(r['physics'],r['inst']):r for r in tables['switches']}
    table([['Case','Historical 240 kW','GIRO curve']]+[[i,bracket(switches['historical',i]),bracket(switches['curve',i])] for i in instances],[132,200,200])
    notes=[]
    for mode in ('historical','curve'):
        r=labels[mode];wait=sorted({p['native_wait_min'] for p in tables['points'] if p['physics']==mode and p['native_wait_min'] is not None})
        notes.append(f"{mode}: pricing certificates {r['pricing_certified_builds']}/{r['recorded_builds']}; native wait {wait or 'not recorded'} min")
    para('; '.join(notes)+'. Different code, seeding, waiting assumptions and convergence can confound the physics comparison. Full provenance is in summary.md and the receipt.',8,10,space=5)
    para('Grid switches can move or reverse as plans are added. Fixed-sequence proof is not global routing proof. Observed finite-pool distance/energy response does not generally bound true response. Spread is descriptive, not a confidence interval.',8,10,space=0)
    need(y>=35,'one-page PDF footer overflow');c.save();return dict(pages=1,minimum_content_y=y)


def summarize(a):
    out=Path(a.out).resolve();adapter=Path(a.adapter_root).resolve();analysis=Path(a.analysis_root).resolve();historical=Path(a.historical_root).resolve()
    for p in (adapter,analysis,historical):need(not out.is_relative_to(p) and not p.is_relative_to(out),'summary output must be separate from every input root')
    out.mkdir(parents=True,exist_ok=True);receipt=out/'summary_receipt.json'
    prior=[p for p in out.iterdir() if p.name!='history']
    if prior:
        need(receipt.exists() and read(receipt).get('schema')=='curve-overnight-summary-v1','unowned output folder')
        archive=out/'history'/str(time.time_ns());archive.mkdir(parents=True)
        for p in prior:shutil.move(str(p),str(archive/p.name))
    report=dict(schema='curve-overnight-summary-v1',status='blocked',reasons=[],external_publication_ready=False,source_hashes={})
    dump(receipt,report)
    try:
        core=import_core(a.frozen_core);ar,pr,instances,interim,sources=authenticate(adapter,analysis,core)
        merge_hashes(sources,{str(Path(a.frozen_core).resolve()):sha(a.frozen_core),str(Path(__file__).resolve()):sha(__file__)})
        report['native_audit_before']=fresh_native_audit(ar,adapter,a.frozen_core)
        labels=pr.get('comparison',{}).get('labels') or pr.get('comparison_labels') or pr.get('labels')
        if a.comparison_metadata:
            labels=read(a.comparison_metadata);merge_hashes(sources,{str(Path(a.comparison_metadata).resolve()):sha(a.comparison_metadata)})
        need(isinstance(labels,dict),'comparison metadata is required')
        pools={};prov={};runs={};diagnostics={}
        for mode,root,folder,pfile,rfile in [('historical',historical,'rows_sweep_giro','sweep_provenance.csv','runs_table.csv'),('curve',adapter,'rows_sweep_curve','sweep_provenance_curve.csv','runs_table_curve.csv')]:
            pools[mode],diag=core.load_pools(root/folder,curve=mode=='curve',strict=mode=='curve',instances=instances)
            need(diag['ready'],'incomplete or unproved '+mode+' pool');merge_hashes(sources,diag['source_hashes']);diagnostics[mode]=diag
            prov[mode]=core.provenance(root/pfile);runs[mode]=csv_read(root/rfile)
            for path in (root/pfile,root/rfile):merge_hashes(sources,{str(path):sha(path)})
        for inst in instances:need(set(pools['curve'][inst])==set(ar['instances'][inst]['eligible_plans']),'curve complete-pool membership differs')
        tables=derive(pools,prov,core,instances);verify_tables(tables,analysis,'curve',instances);verify_tables(tables,historical,'historical',instances)
        for root in (analysis,historical):merge_hashes(sources,{str(root/'sweep_table.csv'):sha(root/'sweep_table.csv')})
        checked=metadata(labels,runs,instances)
        for name in ('points','intervals','switches','medians','slopes'):csv_write(out/(name+'.csv'),tables[name])
        fixture=getattr(a,'synthetic_fixture',False) or pr.get('synthetic_fixture') is True
        render_summary(out,tables,instances,interim,checked,fixture)
        if not getattr(a,'no_render',False):
            render_figure(out,tables,instances,interim,fixture)
            report['summary_pdf']=render_pdf(out,tables,instances,interim,checked,fixture)
        for path,digest in sources.items():need(sha(path)==digest,'input changed during summary')
        report['native_audit_after']=fresh_native_audit(ar,adapter,a.frozen_core)
        report.update(status='verified_fixture' if fixture else 'verified',synthetic_fixture=fixture,interim=interim,instances=instances,n_cases=len(instances),retention_paired_cases=tables['retained_cases'],
            source_hashes=sources,adapter_report_sha256=sha(adapter/'adapter_report.json'),pipeline_receipt_sha256=sha(analysis/'pipeline_receipt.json'),
            diagnostics=diagnostics,labels=checked,solver_calls=0,publication_ready=not interim and not fixture,scope_ready=not fixture,
            proof_scope='Native accepted/proved fixed-sequence costs; observed finite-pool physical response, not a bound on global response')
        (out/'summary_recount.log').write_text('PAIRED SUMMARY RECOUNT OK\n')
    except (OSError,ValueError,KeyError,TypeError,ImportError) as exc:report['reasons'].append(str(exc))
    report['output_sha256']={p.name:sha(p) for p in out.iterdir() if p.is_file() and p!=receipt}
    dump(receipt,report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('adapter-root','analysis-root','historical-root','frozen-core','out'):p.add_argument('--'+name,required=True)
    p.add_argument('--comparison-metadata');p.add_argument('--no-render',action='store_true')
    p.add_argument('--synthetic-fixture',action='store_true',help='Watermark software fixtures and forbid research readiness')
    a=p.parse_args();r=summarize(a);print(r['status'],r['reasons']);sys.exit(0 if r['status'] in ('verified','verified_fixture') else 2)
