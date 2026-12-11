"""Independent arithmetic/selection recount; does not import the analysis driver."""
from collections import defaultdict
import math
from where_when_core import GRIDS,STATIONS,P0,Blocked


def check(ok,message):
    if not ok:raise Blocked('RECOUNT FAILED: '+message)

def equal(a,b,tol=1e-6):
    if a is None or b is None:check(a is b,'undefined ratio changed');return
    check(math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tol+1e-8*max(abs(a),abs(b)),f'{a} != {b}')

def divided(n,d):return n/d if abs(d)>1e-10 else None

def priority(pool,name):
    if name=='giro':return (0,0,name)
    levels=[]
    for origin in pool[name][0]['collection'].get('origins',[]):
        try:levels.append(int(origin['build_price'].split('_')[-1]))
        except (KeyError,TypeError,ValueError):pass
    return (1,min(levels,default=10**9),pool[name][0]['collection']['plan_id'])

def recount(pools,masks,tables):
    curves={(r['inst'],r['family'],r['level_pct']):r for r in tables['curves']}
    expected={(i,f,l) for i in pools for f,g in GRIDS.items() for l in g}
    check(set(curves)==expected and len(tables['curves'])==len(expected),'curve grid')
    old={(r['inst'],r['family'],r['level_pct']):r for r in tables['old_rule']}
    check(set(old)==expected and len(old)==len(tables['old_rule']),'old-rule sensitivity grid')
    for inst,families in pools.items():
        flat=families['fpC'];low=min(x[0]['milp']['day_cost'] for x in flat.values())
        tied=[p for p,x in flat.items() if x[0]['milp']['day_cost']-low<=.0001*(abs(x[0]['milp']['day_cost'])+abs(low))]
        neutral=min(tied,key=lambda p:flat[p][0]['collection']['plan_id']);base=flat[neutral][0]
        d0=base['milp']['deadhead_kwh']/2;v0=base['milp']['day_cost']
        for family,grid in GRIDS.items():
            pool=families[family];current=neutral
            low=min(x[0]['milp']['day_cost'] for x in pool.values())
            candidates=[p for p,x in pool.items() if x[0]['milp']['day_cost']-low<=.0001*(abs(x[0]['milp']['day_cost'])+abs(low))]
            probe=min(pool[p][grid[1]]['milp']['day_cost'] for p in candidates)
            oldbase=min((p for p in candidates if pool[p][grid[1]]['milp']['day_cost']<=probe+1e-6),key=lambda p:priority(pool,p));oldcurrent=oldbase
            for l in grid:
                low=min(x[l]['milp']['day_cost'] for x in pool.values())
                for which in ('common','old'):
                    name=current if which=='common' else oldcurrent;value=pool[name][l]['milp']['day_cost']
                    if l and value-low>.0001*(abs(value)+abs(low)):
                        name=min((p for p in pool if pool[p][l]['milp']['day_cost']<=low+1e-6),key=lambda p:priority(pool,p))
                    if which=='common':current=name
                    else:oldcurrent=name
                r=curves[inst,family,l];raw=base if l==0 else pool[current][l];fixed=base if l==0 else pool[neutral][l]
                check(r['selected']==current and r['common_baseline']==neutral,'selection/common baseline')
                equal(r['empty_km'],raw['milp']['deadhead_kwh']/2);equal(r['extra_empty_km'],raw['milp']['deadhead_kwh']/2-d0)
                equal(r['selected_bill_usd'],raw['milp']['day_cost']);equal(r['fixed_bill_shock_usd'],fixed['milp']['day_cost']-v0)
                equal(r['fixed_bill_usd'],fixed['milp']['day_cost']);equal(r['baseline_empty_km'],d0);equal(r['baseline_flat_bill_usd'],v0)
                equal(r['selected_charged_kwh'],raw['charged_kwh']);equal(r['selected_terminal_kwh'],raw['terminal_kwh'])
                check(r['plan_id']==raw['collection']['plan_id'],'selected plan identity')
                equal(r['baseline_to_theta_average'],divided(r['extra_empty_km'],d0*l/100))
                if l:equal(r['exposure_kwh'],raw['milp']['exposure'],.001)
                o=old[inst,family,l];check(o['old_baseline']==oldbase and o['old_selected']==oldcurrent,'old-rule selection')
                equal(o['old_extra_empty_km'],(pool[oldcurrent][l]['milp']['deadhead_kwh']-pool[oldbase][0]['milp']['deadhead_kwh'])/2)
    intervals={(r['inst'],r['family'],r['left_pct'],r['right_pct']):r for r in tables['intervals']}
    expected_intervals={(i,f,a,b) for i in pools for f,g in GRIDS.items() for a,b in zip(g,g[1:])}
    check(set(intervals)==expected_intervals and len(intervals)==len(tables['intervals']),'interval grid')
    for (i,f,a,b),r in intervals.items():
        left,right=curves[i,f,a],curves[i,f,b];change=right['empty_km']-left['empty_km'];theta=(b-a)/100
        billchange=right['fixed_bill_shock_usd']-left['fixed_bill_shock_usd']
        for field,value in [('delta_empty_km',change),('delta_theta',theta),('delta_target_price_usd_per_kwh',P0*theta),('delta_fixed_bill_usd',billchange)]:equal(r[field],value)
        equal(r['arc_slope_km_per_usd_per_kwh'],change/(P0*theta))
        equal(r['baseline_normalized_interval_sensitivity'],divided(change,left['baseline_empty_km']*theta))
        midpoint=(left['empty_km']+right['empty_km'])/2
        equal(r['midpoint_arc_elasticity'],divided(change/midpoint,theta/(1+(a+b)/200)) if midpoint else None)
        equal(r['km_per_fixed_bill_usd'],divided(change,billchange))
        check(r['bill_denominator_status']==('zero' if abs(billchange)<=1e-10 else 'negative' if billchange<0 else 'positive'),'bill denominator sign')
    supports={r['inst']:r for r in tables['common_shock_support']}
    check(set(supports)==set(pools),'support cases')
    for i in pools:
        high=max(0.,min(max(curves[i,f,l]['fixed_bill_shock_usd'] for l in grid) for f,grid in GRIDS.items()))
        equal(high,supports[i]['common_shock_high_usd'])
        for f,grid in GRIDS.items():
            for l in grid:check(curves[i,f,l]['within_common_bill_shock_support']==(-1e-8<=curves[i,f,l]['fixed_bill_shock_usd']<=high+1e-8),'unsupported point included')
    switches={(r['inst'],r['family']):r for r in tables['first_observed_switches']}
    check(set(switches)=={(i,f) for i in pools for f in GRIDS} and len(switches)==len(tables['first_observed_switches']),'switch case coverage')
    for (i,f),rec in switches.items():
        rows=[curves[i,f,l] for l in GRIDS[f]];base=rows[0]
        tests={'plan':lambda a,b:a['selected']!=b['selected'],'distance':lambda a,b:abs(a['empty_km']-b['empty_km'])>1e-6,
            'positive_extra_distance':lambda a,b:b['extra_empty_km']>1e-6,
            'exposure_reduction_without_extra_distance':lambda a,b:b['extra_empty_km']<=1e-6 and b['exposure_kwh']<base['exposure_kwh']-1e-6}
        for name,test in tests.items():
            pairs=[(a,b) for a,b in zip(rows,rows[1:]) if test(a,b)];pair=pairs[0] if pairs else None
            check(rec[name+'_switch_observed']==bool(pair),'observed event flag')
            fields={'left_pct':None,'right_pct':None,'delta_empty_km':None,'delta_exposure_kwh':None,'right_fixed_bill_shock_usd':None,'target_energy_reduction_from_flat_kwh':None}
            if pair:
                a,b=pair;fields.update(left_pct=a['level_pct'],right_pct=b['level_pct'],delta_empty_km=b['empty_km']-a['empty_km'],
                    delta_exposure_kwh=b['exposure_kwh']-a['exposure_kwh'],right_fixed_bill_shock_usd=b['fixed_bill_shock_usd'],
                    target_energy_reduction_from_flat_kwh=base['exposure_kwh']-b['exposure_kwh'])
            for key,value in fields.items():equal(rec[name+'_'+key],value)
    cells=defaultdict(list)
    for r in tables['station_hour_deltas']:cells[r['inst'],r['family'],r['role']].append(r)
    expected_alloc={(i,f,role) for i in pools for f in GRIDS for role in ('selected','fixed_control')}
    allocations={(r['inst'],r['family'],r['role']):r for r in tables['allocation']}
    check(set(allocations)==set(cells)==expected_alloc,'allocation coverage')
    for key,rows in cells.items():
        check(len(rows)==150 and len({(r['station'],r['hour']) for r in rows})==150,'raw station-hour coverage')
        g={s:[0.,0.] for s in STATIONS};n={s:[0.,0.] for s in STATIONS}
        for r in rows:
            k=int(r['targeted']);g[r['station']][k]+=r['baseline_kwh'];n[r['station']][k]+=r['selected_kwh']
            equal(r['signed_delta_kwh'],r['selected_kwh']-r['baseline_kwh']);equal(r['gross_decrease_kwh'],max(0,-r['signed_delta_kwh']));equal(r['gross_increase_kwh'],max(0,r['signed_delta_kwh']))
        retained=sum(min(g[s][1],n[s][1]) for s in STATIONS)
        same={s:min(max(g[s][1]-n[s][1],0),max(n[s][0]-g[s][0],0)) for s in STATIONS}
        q=sum(v[1] for v in g.values());left=q-retained-sum(same.values())
        other_on=min(left,sum(max(n[s][1]-g[s][1],0) for s in STATIONS));left-=other_on
        other_off=min(left,sum(max(n[s][0]-g[s][0]-same[s],0) for s in STATIONS));left-=other_off
        r=allocations[key]
        i,f,role=key;common=curves[i,f,0]['common_baseline'];base=pools[i]['fpC'][common][0]
        chosen=curves[i,f,100]['selected'] if role=='selected' else common;native=pools[i][f][chosen][100]
        equal(q,curves[i,f,0]['exposure_kwh'],.001)
        equal(sum(v[1] for v in n.values()),native['milp']['exposure'],.001)
        equal(sum(sum(v) for v in g.values()),base['charged_kwh'],.001);equal(sum(sum(v) for v in n.values()),native['charged_kwh'],.001)
        equal(r['delta_deadhead_energy_kwh'],native['milp']['deadhead_kwh']-base['milp']['deadhead_kwh'],.001)
        equal(r['delta_terminal_soc_kwh'],native['terminal_kwh']-base['terminal_kwh'],.001)
        for field,value in [('baseline_target_kwh',q),('retained_same_charger_kwh',retained),('same_charger_offmask_kwh',sum(same.values())),
                            ('retained_other_charger_kwh',other_on),('other_charger_offmask_kwh',other_off),('unmatched_baseline_target_kwh',left)]:equal(r[field],value)
        newtotal=sum(sum(v) for v in n.values());oldtotal=sum(sum(v) for v in g.values())
        equal(r['selected_unallocated_kwh'],newtotal-(q-left));equal(r['net_charged_change_kwh'],newtotal-oldtotal)
        equal(r['net_charged_change_kwh'],r['delta_deadhead_energy_kwh']+r['delta_terminal_soc_kwh']+r['delta_passenger_energy_kwh'],.001)
        equal(r['delta_passenger_energy_kwh'],0,.001)
        if all(all(v) for v in masks[key[0]][key[1]].values()):
            equal(r['same_charger_offmask_kwh'],0);equal(r['other_charger_offmask_kwh'],0)
    return {name:dict(status='OK',message=name.upper()+' RECOUNT OK',checks=count) for name,count in
            [('selection',len(curves)),('intervals',len(intervals)),('bill_support',len(supports)),('first_observed_switches',len(switches)),('allocation',len(allocations)),('station_hour',len(tables['station_hour_deltas']))]}
