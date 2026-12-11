"""Isolated weighted-neighbor tariffs. No solver, job or existing-file mutations."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

P0=.0992
STATIONS=('2190L','4808','7880C','JON_A','3127L','PARX')
LEVELS=(0,2,5,10,15,20,25,30,35,40,50,75,100,150,200)

def require(ok,reason):
    if not ok:raise ValueError(reason)
def finite(x):return type(x) in (int,float) and math.isfinite(x)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,value):Path(p).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
def validate_weights(weights):
    require(set(weights)==set(STATIONS),'station inventory differs')
    require(all(isinstance(v,list) and len(v)==25 and all(finite(x) and x in (0,.5,1) for x in v) for v in weights.values()),'weights must be finite 0, 0.5 or 1 at all25hours')
    return weights
def neighbor_weights(target,neighbor,alpha):
    require(target in STATIONS[:-1] and neighbor in STATIONS[:-1] and target!=neighbor,'distinct terminal target and neighbor required; PARX excluded')
    require(finite(alpha) and alpha in (0,.5,1),'unregistered neighbor weight')
    return {s:[1. if s==target else float(alpha) if s==neighbor else 0.]*25 for s in STATIONS}

def authenticate_tariff(price,root):
    root=Path(root);pid=price['id'];require(Path(pid).name==pid and '/' not in pid and '\\' not in pid,'invalid price ID')
    p=root/(pid+'.csv');s=p.with_suffix('.shape.json')
    require(sha(p)==price['sha256'] and sha(s)==price['shape_sha256'],'tariff or expected shape sidecar changed')
    d=read(s);weights=validate_weights(d['shape']);theta=price['level_pct']/100
    require(d['family']==pid.rsplit('_',1)[0] and d['theta']==theta,'shape identity differs')
    require(weights==neighbor_weights(price['target'],price['neighbor'],price['alpha']),'registered neighbor rule differs')
    with p.open() as f:rows=list(csv.DictReader(f))
    cells={(r['station'],int(r['time_block'])):float(r['cost']) for r in rows}
    require(len(rows)==len(cells)==150 and set(cells)=={(station,h) for station in STATIONS for h in range(25)},'price grid missing or duplicated')
    for (station,h),value in cells.items():
        require(math.isfinite(value) and abs(value-P0*(1+theta*weights[station][h]))<=1e-10,'weighted CSV pricing rule differs')
    return weights

def prepare(prereg_path,rank_design_path,context_path,out):
    prereg_path,rank_design_path,context_path,out=map(Path,(prereg_path,rank_design_path,context_path,out))
    p=read(prereg_path);rank=read(rank_design_path);context=read(context_path)
    require(p['schema']=='overnight-priority2-preregistration-v1','wrong preregistration')
    require(p['spillover']['evaluation_levels_pct']==list(LEVELS) and p['spillover']['new_builds_max']==3,'registered grid/build limit differs')
    for file in (rank_design_path,context_path):
        require(p['source_sha256'].get(str(file.resolve()))==sha(file),'registered stable source changed')
    require(context['status']=='OK','station context not audited')
    require(not out.exists(),'refuse to overwrite an existing preparation')
    registered=[];comparisons=[]
    for case in p['spillover']['cases']:
        inst=case['inst'];target=case['target'];neighbor=case['neighbor_terminal']
        require(Path(inst).name==inst,'invalid instance identifier')
        selected=rank['instances'][inst]['station_ranking']['selected']
        require(selected['pS1']==[target],'target differs from authenticated recorded-energy rank')
        rows=[r for r in context['instances'] if r['inst']==inst and r['family']=='pS1']
        require(len(rows)==1,'missing or ambiguous direct-neighbor context')
        alternative=rows[0]['nearest_unsurcharged_terminal']
        require(alternative['from_station']==target and alternative['to_station']==neighbor,'nearest terminal differs')
        for k in ('direct_time_min','direct_energy_kwh'):require(alternative[k]==case[k],'registered direct travel context differs')
        equal_reuse=set(selected['pS2'])=={target,neighbor}
        require(equal_reuse==case['same_surcharge_equals_existing_pS2'],'pS2 reuse claim differs')
        require(case['new_build_arms']==([.5] if equal_reuse else [.5,1.]) and case['build_level_pct']==100,'registered new arm set differs')
        comparisons.extend([dict(inst=inst,alpha=0,family='pS1',reuse_existing=True),dict(inst=inst,alpha=1,family='pS2' if equal_reuse else 'nbE',reuse_existing=equal_reuse),dict(inst=inst,alpha=.5,family='nbH',reuse_existing=False)])
        for alpha in case['new_build_arms']:registered.append(dict(inst=inst,target=target,neighbor=neighbor,alpha=alpha,family='nbH' if alpha==.5 else 'nbE'))
    require(len(registered)==3,'expected exactly three registered new arms')
    out.mkdir(parents=True);folder=out/'prices';folder.mkdir();prices=[]
    for arm in registered:
        for level in LEVELS:
            pid=f"{arm['family']}-{arm['inst']}_{level:03d}";path=folder/(pid+'.csv');weights=neighbor_weights(arm['target'],arm['neighbor'],arm['alpha'])
            with path.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['time_block','station','cost']);w.writeheader()
                w.writerows(dict(time_block=h,station=s,cost=P0*(1+level/100*weights[s][h])) for s in STATIONS for h in range(25))
            write(path.with_suffix('.shape.json'),dict(family=f"{arm['family']}-{arm['inst']}",theta=level/100,shape=weights))
            rec=dict(arm,id=pid,level_pct=level,sha256=sha(path),shape_sha256=sha(path.with_suffix('.shape.json')))
            authenticate_tariff(rec,folder);prices.append(rec)
    report=dict(schema='weighted-neighbor-preparation-v1',status='prepared_not_campaign_ready',submission_authorized=False,
        source_sha256={str(f.resolve()):sha(f) for f in (prereg_path,rank_design_path,context_path)},
        physics=p['physics'],generator=p['generator'],source_frozen=p['source_frozen'],gate=p['gate'],
        prices=prices,comparison_arms=comparisons,new_build_requests=[r for r in prices if r['level_pct']==100],
        exposure='weighted kWh=sum(weight*energy); literal targeted-support kWh separately recorded; never a binary share',
        outputs_sha256={str(f.relative_to(out)):sha(f) for f in folder.iterdir()},
        remaining=['verified P1/wherewhen/peak receipt gates','freeze common neutral baseline and old+expanded candidate union','matched generator job manifests','complete joint-native cost grids and independent selection recounts'])
    write(out/'preparation.json',report);return report

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('preregistration','rank-design','station-context','out'):ap.add_argument('--'+name,required=True)
    a=ap.parse_args();r=prepare(a.preregistration,a.rank_design,a.station_context,a.out);print(r['status'],len(r['prices']),len(r['new_build_requests']))
