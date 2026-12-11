"""Read-only recount of historical table definitions; no curve result or solver."""
import argparse
from pathlib import Path
import statistics

import where_when_core as C


def audit(wave,out):
    wave=Path(wave);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    sources=[wave/'sweep_table.csv',wave/'deepdive_sweep_table.csv']
    hashes={str(p.resolve()):C.sha(p) for p in sources}
    rows=C.read_csv(sources[0]);indexed={(r['inst'],int(r['level_pct'])):r for r in rows}
    C.require(len(rows)==len(indexed)==135 and set(indexed)=={(i,l) for i in C.INSTANCES for l in C.LEVELS},'historical grid mismatch')
    individual=[]
    for inst in C.INSTANCES:
        base=indexed[inst,0];d0=float(base['sel_empty_km']);C.require(d0>0,'zero historical baseline')
        for left,right in zip(C.LEVELS,C.LEVELS[1:]):
            a,b=indexed[inst,left],indexed[inst,right];extra=float(b['sel_extra_empty_km'])
            C.close(float(b['sel_empty_km'])-d0,extra,atol=1e-5)
            dd=float(b['sel_empty_km'])-float(a['sel_empty_km']);dt=(right-left)/100
            individual.append(dict(inst=inst,left_pct=left,right_pct=right,baseline_empty_km=d0,
                baseline_to_theta_average=extra/(d0*right/100),baseline_normalized_interval_sensitivity=dd/(d0*dt),
                adjacent_slope_km_per_usd_per_kwh=dd/(C.P0*dt)))
    summary=[]
    for level,quoted in [(10,0.),(25,.15),(50,.49),(100,.43),(200,.25)]:
        group=[r for r in individual if r['right_pct']==level]
        average=statistics.median(r['baseline_to_theta_average'] for r in group)
        interval=statistics.median(r['baseline_normalized_interval_sensitivity'] for r in group)
        C.require(abs(average-quoted)<.005000001,'quoted cumulative number not reproduced')
        summary.append(dict(level_pct=level,left_pct=group[0]['left_pct'],quoted_rounded_value=quoted,
            baseline_to_theta_average_median=average,baseline_normalized_interval_sensitivity_median=interval))
    # Historical published cells are rounded to 0.1 kWh; this audits their
    # bookkeeping definition with a conservative accumulated-rounding tolerance.
    deep=C.read_csv(sources[1]);decomposition=[]
    for inst in sorted({r['inst'] for r in deep}):
        group=[r for r in deep if r['inst']==inst];g=next(r for r in group if r['plan']=='giro_chains')
        def profile(row):
            result=[]
            for s in C.STATIONS:
                total=float(row[f'kwh_{s}_100']);on=float(row[f'kwh_{s}_surch_100'])
                result.extend([dict(station=s,hour=0,kwh=on),dict(station=s,hour=1,kwh=total-on)])
            return result
        shape={s:[1]+[0]*24 for s in C.STATIONS}
        fields={'dec_giro_surch':'baseline_target_kwh','dec_i_same_charger_other_hour':'same_charger_offmask_kwh',
            'dec_ii_other_charger':'other_charger_offmask_kwh','dec_iii_still_surch_same_charger':'retained_same_charger_kwh',
            'dec_iii_still_surch_other_charger':'retained_other_charger_kwh','dec_residual_not_rebought':'unmatched_baseline_target_kwh'}
        for r in group:
            if not r['dec_giro_surch']:continue
            rec=C.allocation(profile(g),profile(r),shape)
            error=max(abs(float(r[k])-rec[v]) for k,v in fields.items())
            C.require(error<=.7,'historical rounded decomposition does not match its definition')
            decomposition.append(dict(inst=inst,plan_role=r['plan'],reference='GIRO trip chains reoptimized at +100; not the flat baseline',
                largest_rounding_difference_kwh=error,rounding_tolerance_kwh=.7,interpretation='priority bookkeeping, schedule/tie dependent, not identified causal transport'))
    for p,h in hashes.items():C.require(C.sha(p)==h,'historical input changed')
    C.write_csv(out/'historical_definition_instances.csv',individual)
    C.write_csv(out/'historical_definition_summary.csv',summary)
    C.write_csv(out/'historical_decomposition_audit.csv',decomposition)
    report=dict(status='verified_historical_definitions',curve_results=False,solver_calls=0,source_hashes=hashes,
        interval_cells=len(individual),decomposition_rows=len(decomposition),
        caveat='Historical constant 240 kW terminal / 60 kW PARX. Quoted table is baseline-to-theta average, not adjacent sensitivity. Rounded published decomposition only; no independent native physical replay claimed.',
        output_sha256={p.name:C.sha(p) for p in out.glob('*.csv')})
    C.write_json(out/'historical_definition_receipt.json',report)
    (out/'historical_definition_recount.log').write_text('HISTORICAL DEFINITION RECOUNT OK\n')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--wave',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();print(audit(a.wave,a.out)['status'])
