"""Independent weighted accounting; the existing binary replay is untouched."""
from collections import Counter,defaultdict
from neighbor_tariffs import P0,STATIONS,validate_weights,require,finite

def integrate_sessions(sessions,weights,physics,core,target=None,neighbor=None):
    validate_weights(weights);hourly=[]
    for session in sessions:
        s=session['station'];require(s in STATIONS,'unknown charging station')
        for a,b,h,q in core.session_segments(session['arrival_soc_kwh'],session['kwh'],session['start_min'],s,physics):
            hourly.append(dict(station=s,hour=h,start_min=a,end_min=b,kwh=q,weight=weights[s][h],weighted_kwh=q*weights[s][h],literal_support_kwh=q if weights[s][h]>0 else 0.))
    totals=dict(charged_kwh=sum(r['kwh'] for r in hourly),weighted_exposure_kwh=sum(r['weighted_kwh'] for r in hourly),
        literal_support_kwh=sum(r['literal_support_kwh'] for r in hourly),
        target_kwh=sum(r['kwh'] for r in hourly if r['station']==target),neighbor_kwh=sum(r['kwh'] for r in hourly if r['station']==neighbor))
    totals['off_support_kwh']=totals['charged_kwh']-totals['literal_support_kwh'];totals['hourly']=hourly
    return totals

def audit_schedule(row,problem,arcs,weights,core,target=None,neighbor=None):
    """Recount an accepted schedule, including timed incumbents without promoting proof."""
    validate_weights(weights);m=row['milp'];phys=row['physics'];schedule=row['schedule']
    require(row.get('v')==7 and row.get('buses')==len(schedule)==5,'five-bus native-v7 schedule required')
    require(all(row.get(k) is True for k in ('accepted','replay_valid','exact_once','service_exact_once','day_matches_model')),'native acceptance gates required')
    require(row.get('acceptance_failures')==[] and row.get('plug_overload_minutes')==0,'native physical failures')
    require(phys.get('charge_curve')=='giro' and phys.get('battery_kwh')==240 and phys.get('depot_kw')==60 and phys.get('start_full') is True
            and phys.get('max_trip2trip')==57 and tuple(phys['curve_kw'])==core.KW and tuple(phys['curve_kw_3127L'])==core.KW_3127,'curve physics differs')
    require(row['reserve']==36 and row['fee']==0 and row['dh_scale']==row['trip_scale']==1 and row['night']=='none','objective or reserve differs')
    require(finite(row['theta']) and 0<=row['theta']<=2,'unregistered surcharge domain')
    all_trips=[];sessions=[];events=defaultdict(list);dh=consumption=terminal=charged=0.
    for bus in schedule:
        nodes=bus['route_nodes'];stops=bus['charging_stops'];arrays=[stops[k] for k in ('stations','cst','cet','kwh')]
        require(nodes[0]==nodes[-1]=='PARX_0' and [n for n in nodes if type(n) is int]==bus['trips'] and bus['trips'],'route/service metadata differs')
        require(not bus.get('deadhead_trips'),'repaired dispatch must remove duplicate passenger nodes')
        require(len({len(a) for a in arrays})==1,'ragged charging arrays')
        cs=list(zip(*arrays));si=0;soc=240.;now=None
        for pos,(u,v) in enumerate(zip(nodes,nodes[1:]),1):
            travel,energy=(0.,0.) if u==v and isinstance(u,str) else arcs[u,v]
            require(finite(travel) and finite(energy) and travel>=0 and energy>=0,'invalid physical arc')
            dh+=energy;consumption+=energy;soc-=energy;require(soc>=36-1e-5,'SOC below reserve on arrival')
            if type(v) is int:
                require(v in problem.trip_energy,'foreign passenger node')
                require(now is None or now+travel<=problem.start_min[v]+1e-5,'missed trip start')
                all_trips.append(v);soc-=problem.trip_energy[v];consumption+=problem.trip_energy[v]
                require(soc>=36-1e-5,'SOC below reserve after trip');now=problem.end_min[v]
            elif pos<len(nodes)-1 and si<len(cs) and cs[si][0]==v:
                _,start,end,q=cs[si];si+=1
                require(all(finite(x) for x in (start,end,q)) and q>=0 and 0<=start<=end<=1560,'invalid charging interval')
                require(now is None or now+travel<=start+1e-5,'charging before arrival');station=v.rsplit('_',1)[0]
                pieces=core.session_segments(soc,q,start,station,phys);actual_end=pieces[-1][1] if pieces else start
                core.close(actual_end,end,'curve end time',atol=1e-4)
                sessions.append(dict(station=station,start_min=start,arrival_soc_kwh=soc,kwh=q))
                if q>0 and end>start:events[station]+=[(start,1),(end,-1)]
                soc+=q;charged+=q;now=end
            elif now is not None:now+=travel
        require(si==len(cs) and (now is None or now<=1560+1e-5),'unconsumed charging or horizon overflow');terminal+=soc
    require(Counter(all_trips)==Counter({t:1 for t in problem.trip_energy}),'not exactly once over the source instance')
    for station,events_at in events.items():
        cap=core.PLUGS[station]
        if cap is None:continue
        count=0;previous=None;overlap=0.
        for t,delta in sorted(events_at):
            if previous is not None and count>cap:overlap+=t-previous
            count+=delta;previous=t
        require(overlap<=1e-5,'joint plug overload')
    result=integrate_sessions(sessions,weights,phys,core,target,neighbor)
    bill=P0*(charged+row['theta']*result['weighted_exposure_kwh'])
    for field,actual,expected in [('charged',charged,row['charged_kwh']),('terminal',terminal,row['terminal_kwh']),('consumption',consumption,row['consumption_kwh']),
        ('weighted exposure',result['weighted_exposure_kwh'],m['exposure']),('bill',bill,m['day_cost']),('reported bill',bill,row['total_cost']),
        ('native curve replay exposure',result['weighted_exposure_kwh'],row['curve_replay']['exposure']),
        ('deadhead',dh,m['deadhead_kwh']),('energy closure',1200+charged-consumption,terminal)]:core.close(actual,expected,field,atol=.001)
    for station in STATIONS:core.close(sum(r['kwh'] for r in result['hourly'] if r['station']==station),row['station_kwh'].get(station,0),'station energy',atol=.001)
    result.update(status='physically_recounted',bill_usd=bill,terminal_kwh=terminal,deadhead_kwh=dh,
        energy_balance_residual_kwh=1200+charged-consumption-terminal,exposure_semantics='native milp.exposure is weighted kWh, not literal support energy')
    return result
