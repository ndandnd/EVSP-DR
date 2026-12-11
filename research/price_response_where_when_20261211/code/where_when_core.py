"""Solver-free definitions and stringent common-pool gate."""
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

P0=.0992
LEVELS=[0,2,5,10,15,20,25,30,35,40,50,75,100,150,200]
GRIDS={f:LEVELS for f in ('fpC','fpS','fpH','pS1','pS2')}
GRIDS.update({f:[0,10,25,50,100,200] for f in ('pk08','pk12','pk18')})
MAIN_FAMILIES=('fpC','fpH','pS1','pS2','pk08','pk12','pk18')
INSTANCES=('C_c2_k05','C_c4_k05','C_c5_k05','C_c6_k05','E_a5_k05','E_a7_k05','E_b2_k05','E_b4_k05','E_b7_k05')
STATIONS=('2190L','4808','7880C','JON_A','3127L','PARX')
KW=[371.5,357.,342.5,328.,313.5,299.,284.5,270.,150.,120.]
KW3127=KW[:7]+[271.]+KW[8:]

class Blocked(ValueError):pass

def require(ok,message):
    if not ok:raise Blocked(message)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read_json(path):
    def bad(x):raise Blocked('nonfinite JSON')
    return json.loads(Path(path).read_text(),parse_constant=bad)

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def read_csv(path):
    with Path(path).open() as f:return list(csv.DictReader(f))

def write_csv(path,rows):
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def finite(x):return type(x) in (int,float) and math.isfinite(x)

def close(a,b,atol=1e-4,rtol=1e-7):
    require(finite(a) and finite(b) and abs(a-b)<=atol+rtol*max(abs(a),abs(b)),f'numeric mismatch {a} != {b}')

def tolerance(a,b):return 1e-4*(abs(a)+abs(b))

def canonical(sequences):
    encode=lambda x:json.dumps(x,separators=(',',':'),ensure_ascii=False)
    return hashlib.sha256(encode(sorted([list(s) for s in sequences if s],key=encode)).encode()).hexdigest()

def validate_row(r,inst,family,level,plan_id):
    m=r.get('milp') or {};p=r.get('physics') or {};sched=r.get('schedule') or []
    require(r.get('inst')==inst and r.get('price_id')==f'{family}-{inst}_{level:03d}','row identity')
    require(r.get('accepted') is True and m.get('optimal') is True and m.get('status')==2 and m.get('sol_count',0)>0,'unaccepted/unproved row')
    require(all(r.get(k) is True for k in ('replay_valid','exact_once','service_exact_once','day_matches_model')),'native acceptance gate')
    require(r.get('plug_overload_minutes')==0 and r.get('acceptance_failures')==[],'native physical failures')
    require(r.get('buses')==len(sched)==5 and r.get('v')==7,'fixed-five native-v7 gate')
    require(r.get('fee')==0 and r.get('reserve')==36 and r.get('night')=='none' and r.get('choice')=='all'
            and r.get('dh_scale')==r.get('trip_scale')==1,'objective/scaling mismatch')
    require(p.get('charge_curve')=='giro' and p.get('battery_kwh')==240 and p.get('depot_kw')==60
            and p.get('max_trip2trip')==57 and p.get('start_full') is True
            and p.get('curve_kw')==KW and p.get('curve_kw_3127L')==KW3127,'curve physics mismatch')
    seq=[b['trips'] for b in sched];trips=[t for s in seq for t in s]
    require(trips and all(seq) and len(trips)==len(set(trips)) and all([n for n in b['route_nodes'] if type(n) is int]==b['trips'] for b in sched),'service mismatch')
    require(canonical(seq)==plan_id==r.get('collection',{}).get('plan_id'),'canonical plan identity')
    for k in ('day_cost','bound','mip_gap','exposure','deadhead_kwh'):require(finite(m.get(k)),'nonfinite MILP value')
    require(0<=m['mip_gap']<=1.0001e-6 and m['bound']<=m['day_cost']+1e-3,'native proof gap')
    close(r['theta'],level/100,atol=1e-12)
    for k in ('charged_kwh','terminal_kwh','consumption_kwh'):require(finite(r.get(k)),'missing energy accounting')
    close(m['day_cost'],P0*(r['charged_kwh']+level/100*m['exposure']),atol=1e-3)
    close(r['total_cost'],m['day_cost'],atol=1e-3)
    close(1200+r['charged_kwh']-r['consumption_kwh'],r['terminal_kwh'],atol=1e-3)

def load_inputs(root):
    root=Path(root);report=read_json(root/'analysis_manifest.json')
    require(report.get('schema')=='where-when-analysis-input-v1' and report.get('publication_ready') is True,'common collection not publication-ready')
    require(report.get('evaluation_curve')=='giro' and report.get('fleet')==5
            and report.get('max_trip2trip')==57,'wrong manifest physics')
    require(report.get('families')==GRIDS and set(report.get('instances',{}))==set(INSTANCES),'not the full nine-case eight-shape93-cell design')
    hashes=report.get('output_sha256',{})
    actual={str(p.relative_to(root)) for f in GRIDS for p in (root/('rows_'+f)).glob('*/*.jsonl')}
    require(actual=={p for p in hashes if p.startswith('rows_') and p.endswith('.jsonl')} and actual,'row inventory mismatch')
    sources={str((root/'analysis_manifest.json').resolve()):sha(root/'analysis_manifest.json')}
    for name,digest in report.get('source_hashes',{}).items():
        require(sha(name)==digest,'changed native adapter source');sources[str(Path(name).resolve())]=digest
    for name,digest in hashes.items():
        p=Path(name);require(not p.is_absolute() and '..' not in p.parts,'unsafe export path')
        require(sha(root/p)==digest,'changed adapter output');sources[str((root/p).resolve())]=digest
    pools,masks={},{}
    for inst in INSTANCES:
        meta=report['instances'][inst];eligible=set(meta['eligible_plans'])
        require(bool(eligible),'no complete feasible five-bus comparator');pools[inst]={};masks[inst]={}
        for family,grid in GRIDS.items():
            paths=list((root/('rows_'+family)/inst).glob('*.jsonl'))
            require({p.stem for p in paths}==eligible,'families do not share the same complete pool')
            pool=pools[inst][family]={}
            for path in paths:
                rows={};pid=meta['plan_ids'][path.stem]
                for line in path.read_text().splitlines():
                    r=json.loads(line);level=int(r['price_id'].rsplit('_',1)[1]);require(level in grid and level not in rows,'duplicate/unexpected cell')
                    validate_row(r,inst,family,level,pid);rows[level]=r
                require(set(rows)==set(grid),'missing plan-price cell');pool[path.stem]=rows
            shapes=[]
            for level in grid:
                t=report['tariffs'][inst][family][str(level)]
                for pk,hk in (('price_path','price_sha256'),('shape_path','shape_sha256')):
                    require(sha(t[pk])==t[hk],'tariff source changed');sources[str(Path(t[pk]).resolve())]=t[hk]
                d=read_json(t['shape_path']);shape=d['shape']
                require(d['family']==f'{family}-{inst}' and d['theta']==level/100,'shape identity')
                require(set(shape)==set(STATIONS) and all(len(v)==25 and all(x in (0,1) for x in v) for v in shape.values()),'not a binary complete mask')
                prices=read_csv(t['price_path']);cells={(r['station'],int(r['time_block'])):float(r['cost']) for r in prices}
                require(len(prices)==len(cells)==150 and set(cells)=={(s,h) for s in STATIONS for h in range(25)},'tariff cells')
                for (s,h),cost in cells.items():close(cost,P0*(1+level/100*shape[s][h]),atol=1e-10)
                require(all(r[level]['prices_sha256']==t['price_sha256'] for r in pool.values()),'native tariff mismatch');shapes.append(shape)
            require(all(s==shapes[0] for s in shapes),'shape changes with surcharge level');masks[inst][family]=shapes[0]
        fp=masks[inst]['fpC']
        require(masks[inst]['fpS']=={s:[int(any(fp[s]))]*25 for s in STATIONS},'place-only projection mismatch')
        require(masks[inst]['fpH']=={s:[int(any(fp[t][h] for t in STATIONS)) for h in range(25)] for s in STATIONS},'time-only projection mismatch')
        selected_sites={}
        for f,n in [('pS1',1),('pS2',2)]:
            shape=masks[inst][f];selected_sites[f]={s for s,v in shape.items() if any(v)}
            require(len(selected_sites[f])==n and 'PARX' not in selected_sites[f]
                    and all(len(set(v))==1 for v in shape.values()),'ranked terminal mask mismatch')
        require(selected_sites['pS1']<selected_sites['pS2'],'top-one mask is not nested in top-two')
        rank=meta['station_ranking'];ordered=rank['ranked_terminals']
        require(len(ordered)==5 and {x['station'] for x in ordered}==set(STATIONS)-{'PARX'},'terminal rank inventory')
        require(all(finite(x['recorded_kwh']) and x['recorded_kwh']>=0 for x in ordered),'invalid recorded rank energy')
        require(ordered==sorted(ordered,key=lambda x:(-x['recorded_kwh'],x['station'])),'rank order/tie-break differs')
        for f,n in [('pS1',1),('pS2',2)]:
            require(rank['selected'][f]==[x['station'] for x in ordered[:n]] and set(rank['selected'][f])==selected_sites[f],'ranked mask does not match recorded-energy rank')
        source=rank['source'];require(sha(source['path'])==source['sha256'],'rank source changed')
        sources[str(Path(source['path']).resolve())]=source['sha256']
        for f,(a,b) in {'pk08':(6,11),'pk12':(10,15),'pk18':(16,21)}.items():
            require(masks[inst][f]=={s:[int(a<=h<b) for h in range(25)] for s in STATIONS},'peak mask mismatch')
        for alias in eligible:
            base=pools[inst]['fpC'][alias][0]
            for f in GRIDS:
                r=pools[inst][f][alias][0]
                require(abs(bill(r)-bill(base))<=tolerance(bill(r),bill(base))+1e-5,'flat cost inconsistency across identical tariffs')
    return report,pools,masks,sources

def bill(row):return row['milp']['day_cost']
def distance(row):return row['milp']['deadhead_kwh']/2

def rank(pool,alias):
    row=pool[alias][0];levels=[]
    for o in row.get('collection',{}).get('origins',[]):
        try:levels.append(int(o['build_price'].rsplit('_',1)[1]))
        except (KeyError,TypeError,ValueError):pass
    return (0,0,'giro') if alias=='giro' else (1,min(levels,default=10**9),row['collection']['plan_id'])

def neutral_baseline(pool):
    low=min(bill(p[0]) for p in pool.values());tied=[p for p in pool if bill(pool[p][0])-low<=tolerance(bill(pool[p][0]),low)]
    return min(tied,key=lambda p:pool[p][0]['collection']['plan_id'])

def old_baseline(pool,grid):
    low=min(bill(p[0]) for p in pool.values());tied=[p for p in pool if bill(pool[p][0])-low<=tolerance(bill(pool[p][0]),low)]
    probe=grid[1];best=min(bill(pool[p][probe]) for p in tied)
    return min((p for p in tied if bill(pool[p][probe])<=best+1e-6),key=lambda p:rank(pool,p))

def selection(pool,grid,baseline):
    selected={};current=baseline
    for level in grid:
        low=min(bill(p[level]) for p in pool.values())
        if level and bill(pool[current][level])-low>tolerance(bill(pool[current][level]),low):
            current=min((p for p in pool if bill(pool[p][level])<=low+1e-6),key=lambda p:rank(pool,p))
        selected[level]=current
    return selected

def ratio(num,den):return num/den if abs(den)>1e-10 else None

def first_observed_switch(rows):
    """Observed grid event, not a continuous-price breakpoint or geographic label."""
    base=rows[0];out=dict(inst=base['inst'],family=base['family'],baseline_plan=base['common_baseline'])
    tests=[('plan',lambda a,b:a['selected']!=b['selected']),('distance',lambda a,b:abs(a['empty_km']-b['empty_km'])>1e-6),
        ('positive_extra_distance',lambda a,b:b['extra_empty_km']>1e-6),
        ('exposure_reduction_without_extra_distance',lambda a,b:b['extra_empty_km']<=1e-6 and b['exposure_kwh']<base['exposure_kwh']-1e-6)]
    for kind,test in tests:
        pair=next(((a,b) for a,b in zip(rows,rows[1:]) if test(a,b)),None)
        out[kind+'_switch_observed']=pair is not None
        for key in ('left_pct','right_pct','delta_empty_km','delta_exposure_kwh','right_fixed_bill_shock_usd','target_energy_reduction_from_flat_kwh'):out[kind+'_'+key]=None
        if pair:
            a,b=pair;out.update({kind+'_left_pct':a['level_pct'],kind+'_right_pct':b['level_pct'],
                kind+'_delta_empty_km':b['empty_km']-a['empty_km'],kind+'_delta_exposure_kwh':b['exposure_kwh']-a['exposure_kwh'],
                kind+'_right_fixed_bill_shock_usd':b['fixed_bill_shock_usd'],kind+'_target_energy_reduction_from_flat_kwh':base['exposure_kwh']-b['exposure_kwh']})
    out['interpretation']='first-observed grid interval only; switches may reverse; no near/far inference'
    return out

def interval_rows(rows):
    out=[]
    for a,b in zip(rows,rows[1:]):
        d=b['extra_empty_km']-a['extra_empty_km'];dt=(b['level_pct']-a['level_pct'])/100
        dv=b['fixed_bill_shock_usd']-a['fixed_bill_shock_usd'];d0=a['baseline_empty_km']
        midpoint_d=(a['empty_km']+b['empty_km'])/2;midpoint_p=P0*(1+(a['level_pct']+b['level_pct'])/200)
        out.append(dict(inst=a['inst'],family=a['family'],left_pct=a['level_pct'],right_pct=b['level_pct'],delta_empty_km=d,
            delta_theta=dt,delta_target_price_usd_per_kwh=P0*dt,delta_fixed_bill_usd=dv,arc_slope_km_per_usd_per_kwh=d/(P0*dt),
            baseline_normalized_interval_sensitivity=ratio(d,d0*dt),midpoint_arc_elasticity=ratio(d/midpoint_d,P0*dt/midpoint_p) if midpoint_d else None,
            km_per_fixed_bill_usd=ratio(d,dv),bill_denominator_status='zero' if abs(dv)<=1e-10 else 'negative' if dv<0 else 'positive',
            uniform_price_negative_control=a['uniform_price_negative_control']))
    return out

def classify(profile,shape):
    by={s:[0.,0.] for s in STATIONS}
    for p in profile:by[p['station']][int(shape[p['station']][p['hour']])]+=p['kwh']
    return by

def allocation(base_profile,new_profile,shape):
    """Legacy priority bookkeeping with both residuals; not causal transport."""
    g=classify(base_profile,shape);r=classify(new_profile,shape)
    a={s:min(g[s][1],r[s][1]) for s in STATIONS};left={s:g[s][1]-a[s] for s in STATIONS}
    b={s:min(left[s],max(0.,r[s][0]-g[s][0])) for s in STATIONS};remaining=sum(left[s]-b[s] for s in STATIONS)
    d=min(remaining,sum(max(0.,r[s][1]-g[s][1]) for s in STATIONS));remaining-=d
    c=min(remaining,sum(max(0.,r[s][0]-g[s][0]-b[s]) for s in STATIONS));remaining-=c
    total0=sum(sum(v) for v in g.values());total1=sum(sum(v) for v in r.values());q0=sum(v[1] for v in g.values());assigned=sum(a.values())+sum(b.values())+c+d
    out=dict(baseline_target_kwh=q0,retained_same_charger_kwh=sum(a.values()),same_charger_offmask_kwh=sum(b.values()),
        other_charger_offmask_kwh=c,retained_other_charger_kwh=d,unmatched_baseline_target_kwh=remaining,
        selected_unallocated_kwh=total1-assigned,baseline_untargeted_kwh=total0-q0,
        baseline_total_kwh=total0,selected_total_kwh=total1,net_charged_change_kwh=total1-total0)
    close(assigned+remaining,q0,atol=1e-7);close(assigned+out['selected_unallocated_kwh'],total1,atol=1e-7)
    close(out['selected_unallocated_kwh']-out['baseline_untargeted_kwh']-remaining,total1-total0,atol=1e-7)
    return out

def summarise(rows,keys,fields):
    out=[]
    for key in sorted({tuple(r[k] for k in keys) for r in rows}):
        group=[r for r in rows if tuple(r[k] for k in keys)==key];rec=dict(zip(keys,key));rec['cases']=len(group)
        for f in fields:
            values=[r[f] for r in group if r[f] is not None];rec[f+'_n']=len(values)
            for name,fn in (('median',statistics.median),('min',min),('max',max)):rec[f+'_'+name]=fn(values) if values else None
        out.append(rec)
    return out
