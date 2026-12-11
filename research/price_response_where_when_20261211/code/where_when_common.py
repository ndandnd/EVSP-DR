"""Authenticated inputs shared by the new where/when collector and adapter."""
import csv
from decimal import Decimal
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys

LEVELS = (0,2,5,10,15,20,25,30,35,40,50,75,100,150,200)
PEAK_LEVELS = (0,10,25,50,100,200)
FAMILIES = {f: LEVELS for f in ('fpC','fpS','fpH','pS1','pS2')} | {f: PEAK_LEVELS for f in ('pk08','pk12','pk18')}
BUILD_LEVELS = {'fpC':(0,5,10,15,20,25,35,50,75,100,200),'fpS':(10,25,50,100,200),'fpH':(10,25,50,100,200),
                'pS1':(25,50,100,200),'pS2':(25,50,100,200),
                'pk08':(100,),'pk12':(100,),'pk18':(100,)}
INSTANCES = ('C_c2_k05','C_c4_k05','C_c5_k05','C_c6_k05','E_a5_k05','E_a7_k05','E_b2_k05','E_b4_k05','E_b7_k05')
STATIONS = ('2190L','4808','7880C','JON_A','3127L','PARX')
FROZEN = {
    'collect_plans_v7.py':'1d859efed0c5276625b5355ac103741774629a9e9819a85404017e81de544891',
    'cost_plan_v7.py':'abab0d544407ed3037e7004e55d8d57b349e404fa741a33d16e927ae4e7d70bd',
    'repair_trip_sequences.py':'990ac8e17b24737ae039bfa43eb5ff9d0e3332128746409f46fd6d972a839d6b',
    'run_gen_curve3.py':'a97085de8bcec86a6dece5875c55e9102baaac878b8b9b2ade4c1660e1576e3a'}
JUDGE_SHA = '94c392eef3bd2abfe1a8a0718e7fb03c7de2404735b6cc80341439a43451d6c4'
DATA_SHA = {'par_ref_dhd.csv':'5993e922c671f053611635578b32a1be13bab87b3b5fd8c02b699b81fe0eb66c',
            'Ref_dict.csv':'7bda0e1f439dc8bf5081499566eb2c6a0314190ef27294707f1403fd2c13e3a0'}

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def identity(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def require(ok,reason):
    if not ok: raise ValueError(reason)

def build_levels(inst):
    """The eight uniform fpS masks are evaluation controls, not build jobs."""
    return {f:(() if f=='fpS' and inst!='E_a7_k05' else levels) for f,levels in BUILD_LEVELS.items()}

def authenticate_ranking(case,seed,masks):
    records=json.loads(seed.read_text(),parse_float=Decimal);totals={s:Decimal(0) for s in STATIONS}
    for record in records:
        stops=record.get('charging_stops',{});stations=stops.get('stations',[]);energy=stops.get('kwh',[])
        require(len(stations)==len(energy),'GIRO station/energy lengths differ')
        for station,kwh in zip(stations,energy):
            station=str(station)
            if station not in totals:
                parts=station.rsplit('_',1)
                require(len(parts)==2 and parts[1].isdigit(),'unknown GIRO charger identity')
                station=parts[0]
            require(station in totals and isinstance(kwh,(Decimal,int)) and not isinstance(kwh,bool) and math.isfinite(kwh) and kwh>=0,'invalid GIRO recorded energy')
            totals[station]+=kwh
    terminals=sorted((s for s in STATIONS if s!='PARX'),key=lambda s:(-totals[s],s))
    terminal_total=sum(totals[s] for s in terminals);all_total=sum(totals.values())
    require(terminal_total>0 and all_total>0,'no recorded terminal charging for station ranking')
    ranking=case['station_ranking'];source=ranking['source']
    require(Path(source['path']).resolve()==seed.resolve() and source['sha256']==sha(seed),'station ranking source differs')
    require(source['fields']==['charging_stops.stations','charging_stops.kwh'] and source['method']=='sum_recorded_kwh' and source['tie_break']=='ascending_station_id','station ranking method differs')
    require([r['station'] for r in ranking['ranked_terminals']]==terminals,'station ranking differs from recorded GIRO energy')
    def near(a,b):return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-8)
    require(near(ranking['terminal_recorded_kwh'],terminal_total) and near(ranking['total_recorded_kwh'],all_total),'station ranking totals differ')
    for row in ranking['ranked_terminals']:
        s=row['station'];require(near(row['recorded_kwh'],totals[s]) and near(row['terminal_share'],totals[s]/terminal_total) and near(row['all_charging_share'],totals[s]/all_total),'station ranking energy/shares differ')
    for f,n in [('pS1',1),('pS2',2)]:
        selected=terminals[:n]
        require(ranking['selected'][f]==selected and case['masks'][f]['stations']==selected,'selected ranked stations differ')
        require(masks[f]=={s:[float(s in selected)]*25 for s in STATIONS},'ranked station tariff mask differs')

def frozen(release):
    code=Path(release).resolve()/'code'
    for name,h in FROZEN.items(): require(sha(code/name)==h,f'frozen helper differs: {name}')
    sys.path.insert(0,str(code))
    C=importlib.import_module('collect_plans_v7');W=importlib.import_module('cost_plan_v7')
    for m in (C,W): require(Path(m.__file__).resolve().parent==code,'helper imported from another release')
    return C,W

def read_design(path,wave,inst):
    path=Path(path).resolve();wave=Path(wave).resolve();d=json.loads(path.read_text())
    require(d.get('schema')=='where-when-design-v2','wrong design schema')
    require(d['frozen_sources']['runner_sha256']==FROZEN['run_gen_curve3.py'] and d['frozen_sources']['judge_sha256']==JUDGE_SHA,'design names unreviewed runner/judge')
    require(inst in INSTANCES and inst in d['instances'],'unregistered five-bus instance')
    require({k:tuple(v) for k,v in d['evaluation_levels'].items()}==FAMILIES,'design evaluation grids differ')
    case=d['instances'][inst]
    require({f:tuple(levels) for f,levels in d['required_build_levels'][inst].items()}==build_levels(inst),'design build registration differs from authorized scope')
    require(case['k']==5 and case['max_trip2trip']==57 and case['physics_label']=='giro','wrong design physics/fleet')
    require(sha(wave/'root/instances'/f'{inst}.csv')==case['csv_sha256'],'instance hash differs')
    require(sha(wave/'root/seeds'/f'giro_{inst}.json')==case['seeds_sha256'],'GIRO hash differs')
    expected={(f,l) for f,ls in FAMILIES.items() for l in ls};seen=set();prices=[]
    for p in case['prices']:
        f,l=p['family'],p['level_pct'];require((f,l) in expected and (f,l) not in seen,'unexpected/duplicate design tariff')
        seen.add((f,l));pid=f'{f}-{inst}_{l:03d}';require(p['id']==pid,'wrong tariff ID')
        csv_path=wave/'root/prices'/(pid+'.csv');shape_path=csv_path.with_suffix('.shape.json')
        require(Path(p['path']).resolve()==csv_path.resolve() and Path(p['shape_path']).resolve()==shape_path.resolve(),'tariff path outside registered wave')
        require(sha(csv_path)==p['sha256'] and sha(shape_path)==p['shape_sha256'],'tariff hash differs from design')
        shape=json.loads(shape_path.read_text())
        require(shape['family']==f'{f}-{inst}' and shape['theta']==l/100,'shape identity differs')
        require(set(shape['shape'])==set(STATIONS) and all(len(v)==25 and all(x in (0.,1.) for x in v) for v in shape['shape'].values()),'invalid binary tariff mask')
        with csv_path.open() as stream:rows=list(csv.DictReader(stream))
        cells={}
        for r in rows:
            key=(r['station'],int(r['time_block']));value=float(r['cost'])
            require(key not in cells and math.isfinite(value),'invalid/duplicate tariff cell');cells[key]=value
        require(set(cells)=={(s,h) for s in STATIONS for h in range(25)},'incomplete tariff grid')
        require(all(math.isclose(cells[s,h],.0992*(1+l/100*shape['shape'][s][h]),abs_tol=1e-12) for s,h in cells),'price/shape mismatch')
        prices.append(dict(id=pid,sha256=p['sha256'],shape_sha256=p['shape_sha256'],family=f,level_pct=l,
                           path=str(csv_path),shape_path=str(shape_path)))
    require(seen==expected,'missing design evaluation tariffs')
    prices.sort(key=lambda p:(list(FAMILIES).index(p['family']),p['level_pct']))
    masks={f:json.loads(Path(next(p['shape_path'] for p in prices if p['family']==f)).read_text())['shape'] for f in FAMILIES}
    fp=masks['fpC'];places={s for s in STATIONS if any(fp[s])};hours={h for h in range(25) if any(fp[s][h] for s in STATIONS)}
    require(masks['fpS']=={s:[float(s in places)]*25 for s in STATIONS},'place-only mask is not footprint projection')
    require(masks['fpH']=={s:[float(h in hours) for h in range(25)] for s in STATIONS},'time-only mask is not footprint projection')
    for f,(lo,hi) in {'pk08':(6,11),'pk12':(10,15),'pk18':(16,21)}.items():
        require(masks[f]=={s:[float(lo<=h<hi) for h in range(25)] for s in STATIONS},'peak window differs')
    for p in prices:
        require(json.loads(Path(p['shape_path']).read_text())['shape']==masks[p['family']],'mask changes across surcharge levels')
    authenticate_ranking(case,wave/'root/seeds'/f'giro_{inst}.json',masks)
    return d,case,prices

def common_sources(C,d,wave,inst):
    paths=[];membership={};registrations={};manifests=[]
    groups={'footprint':{'fpC'},'place_time':{'fpS','fpH'},'peak':{'pk08','pk12','pk18'},'ranked_station':{'pS1','pS2'}}
    expected=build_levels(inst)
    prices={p['id']:p['sha256'] for p in d['instances'][inst]['prices']}
    require({f:tuple(levels) for f,levels in d['required_build_levels'][inst].items()}==expected,'design build registration differs from authorized scope')
    for item in d['manifests']:
        p=Path(item['path']).resolve();require(str(p) not in membership,'duplicate manifest')
        require(item['group'] in groups and sha(p)==item['sha256'],'manifest group/hash differs')
        membership[str(p)]=item['group'];paths.append(p);m=json.loads(p.read_text())
        manifests.append(dict(path=str(p),sha256=sha(p),group=item['group']))
        require(m['runner_sha256']==FROZEN['run_gen_curve3.py'],'unreviewed generation runner')
        require(m['solver_tree_sha256']==d['frozen_sources']['solver_tree_sha256'],'generation solver differs from design')
        for task in m['tasks']:
            if task['inst']!=inst:continue
            f=task['price_id'].split('-',1)[0];level=int(task['price_id'].rsplit('_',1)[1])
            require(f in groups[item['group']] and level in expected[f],'wrong build family/level or held uniform fpS build')
            require(task['price_id']==f'{f}-{inst}_{level:03d}' and task['prices_sha256']==prices[task['price_id']],'build tariff differs from design')
            require(task['id'] not in registrations,'duplicate task ID')
            require(task.get('charge_curve',m.get('charge_curve'))=='giro' and task['k']==5 and task['fleet_cap']==7,'wrong build physics/fleet')
            require(task.get('seed') is True and task.get('seed_joint') is True and task.get('giro_seconds')==0,'unmatched initialization')
            require(task.get('max_trip2trip')==57 and task.get('master')=='cover' and task.get('arm')=='simple','unmatched model')
            require(task.get('limits')=={'cg':10800,'dive':5400,'mip':1800},'unmatched generation budgets')
            require(task.get('plugs') is None or task['plugs']=={'2190L':1,'4808':1,'7880C':1,'JON_A':1,'3127L':2,'PARX':None},'unmatched plug treatment')
            require(task['csv_sha256']==d['instances'][inst]['csv_sha256'] and task.get('seeds_sha256')==d['instances'][inst]['seeds_sha256'],'build input mismatch')
            registrations[task['id']]=(f,level)
    require(CounterPairs(registrations.values())==CounterPairs((f,l) for f,ls in expected.items() for l in ls),'missing/duplicated registered build cells')
    sources,instances,events=C.read_sources(paths,wave,{inst})
    require(set(instances)=={inst},'requested instance missing from source manifests')
    for source in sources:
        origin=source['origin'];origin['candidate_group']=membership[origin['source_manifest']]
        origin['build_family']=registrations[origin['task_id']][0]
    return sources,instances,events,manifests

def CounterPairs(values):
    from collections import Counter
    return Counter(values)

def file_guard(records):
    for p,h in records.items():require(sha(p)==h,f'input/source changed: {p}')

def load_cell(W,cell):
    """Authenticate the original durable worker evidence, never line counts."""
    rp=Path(cell['receipt_path']);receipt=json.loads(rp.read_text());raw=Path(cell['raw_path'])
    require(sha(rp)==cell['receipt_sha256'] and sha(raw)==cell['raw_sha256'],'cell receipt/raw hash differs')
    complete=json.loads((rp.parent/'complete.json').read_text())
    require(complete['receipt_sha256']==sha(rp),'cell completeness receipt differs')
    fp=receipt['fingerprint'];require(identity(fp)==receipt['fingerprint_sha256'],'cell fingerprint changed')
    require(receipt['returncode']==0 and receipt['status'] in {'accepted','infeasible'},'cell is not authentic complete evidence')
    W.authenticate_sources(fp['sources'],Path(fp['sources']['judge']),fp['sources']['env'])
    require(fp['worker_sha256']==FROZEN['cost_plan_v7.py'],'worker source differs')
    for record in fp['inputs'].values():require(sha(record['path'])==record['sha256'],'cell input changed')
    case=fp['case'];tariff=Path(fp['sources']['env']['PR_ROOT'])/'prices'/(case['price_id']+'.csv')
    require(sha(tariff)==case['price_sha256'] and sha(tariff.with_suffix('.shape.json'))==case['shape_sha256'],'cell tariff changed')
    row=W.load_one_row(raw);status,proof=W.validate_row(row,fp)
    require(status==receipt['status']==cell['status'] and proof==receipt.get('solution_class'),'cell verdict differs')
    return row,fp
