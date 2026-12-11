"""Build two where/when figures only after common-grid and independent recount gates."""
import argparse
from collections import defaultdict
import importlib.util
import importlib
from pathlib import Path
import shutil
import sys
import time

import where_when_core as C


class CurveProfiles:
    """Use the independently implemented curve/hour replay, never 240×duration."""
    def __init__(self,core_path,pr_root,data,wcp,authenticated):
        self.sources={};self.problems={};self.cache={};self.pr_root=Path(pr_root);self.data=Path(data)
        def auth(path):
            path=Path(path);h=C.sha(path)
            C.require(h in {v for p,v in authenticated.items() if Path(p).name==path.name},'unauthenticated graph/input: '+path.name)
            self.sources[str(path.resolve())]=h
        self.auth=auth
        for name in ('Ref_dict.csv','par_ref_dhd.csv'):auth(self.data/name)
        wcp=Path(wcp).resolve()
        for name in ('audit_giro_known_columns.py','expanded_path_realization.py'):auth(wcp/name)
        sys.path.insert(0,str(wcp));self.ag=importlib.import_module('audit_giro_known_columns');self.ep=importlib.import_module('expanded_path_realization')
        for mod in list(sys.modules.values()):
            p=getattr(mod,'__file__',None)
            if p and str(p).endswith('.py') and Path(p).resolve().is_relative_to(wcp):auth(p)
        C.require(Path(self.ag.__file__).resolve().is_relative_to(wcp) and Path(self.ep.__file__).resolve().is_relative_to(wcp),'wrong graph modules')
        spec=importlib.util.spec_from_file_location('where_when_curve_recount',core_path);self.core=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.core)
        self.sources[str(Path(core_path).resolve())]=C.sha(core_path)

    def __call__(self,row,shape):
        import json
        key=json.dumps([row,shape],sort_keys=True)
        if key in self.cache:return self.cache[key]
        inst=row['inst']
        if inst not in self.problems:
            path=self.pr_root/'instances'/(inst+'.csv');self.auth(path)
            p=self.ag.build_problem(self.data,str(path),max_trip2trip_min=57.,max_station_to_trip_wait_min=1560.)
            self.problems[inst]=(p,self.ep._arc_map(p))
        p,arcs=self.problems[inst];result=self.core.audit_schedule(row,p,arcs,shape)
        self.cache[key]=result['hourly'];return self.cache[key]


def derive(pools,masks,profile):
    curves,intervals,old_rows,allocations,deltas,baseline_rows,switches=[],[],[],[],[],[],[]
    for inst,families in pools.items():
        neutral=C.neutral_baseline(families['fpC']);zero=families['fpC'][neutral][0]
        base_profile=profile(zero,masks[inst]['fpC']);d0=C.distance(zero);v0=C.bill(zero)
        baseline_rows.append(dict(inst=inst,common_baseline=neutral,plan_id=zero['collection']['plan_id'],
            canonical_zero_family='fpC',flat_bill_usd=v0,flat_empty_km=d0,flat_charged_kwh=zero['charged_kwh'],
            flat_terminal_kwh=zero['terminal_kwh'],rule='flat materiality set; canonical full plan ID; one fpC theta0 schedule'))
        for family,grid in C.GRIDS.items():
            pool=families[family];mask=masks[inst][family];uniform=all(all(v) for v in mask.values())
            selected=C.selection(pool,grid,neutral);old=C.old_baseline(pool,grid);old_selected=C.selection(pool,grid,old)
            section=[]
            for level in grid:
                chosen=zero if level==0 else pool[selected[level]][level]
                fixed=zero if level==0 else pool[neutral][level]
                chosen_profile=base_profile if level==0 else profile(chosen,mask)
                fixed_profile=base_profile if level==0 else profile(fixed,mask)
                exposure=sum(p['kwh']*mask[p['station']][p['hour']] for p in chosen_profile)
                shock=C.bill(fixed)-v0;extra=C.distance(chosen)-d0
                row=dict(inst=inst,family=family,level_pct=level,selected=selected[level],common_baseline=neutral,
                    plan_id=chosen['collection']['plan_id'],empty_km=C.distance(chosen),extra_empty_km=extra,
                    baseline_empty_km=d0,selected_bill_usd=C.bill(chosen),fixed_bill_usd=C.bill(fixed),
                    fixed_bill_shock_usd=shock,baseline_flat_bill_usd=v0,exposure_kwh=exposure,
                    baseline_to_theta_average=C.ratio(extra,d0*level/100),uniform_price_negative_control=uniform,
                    analysis_role='uniform-price negative control' if uniform else 'fpS proper-mask case; do not pool with uniform controls' if family=='fpS' else 'main comparison',
                    selected_charged_kwh=chosen['charged_kwh'],selected_terminal_kwh=chosen['terminal_kwh'])
                section.append(row)
                old_row=pool[old_selected[level]][level];old0=pool[old][0]
                old_rows.append(dict(inst=inst,family=family,level_pct=level,old_probe_pct=grid[1],
                    old_baseline=old,common_baseline=neutral,baseline_differs=old!=neutral,old_selected=old_selected[level],
                    old_extra_empty_km=C.distance(old_row)-C.distance(old0),common_extra_empty_km=extra,
                    native_flat_bill_difference_usd=C.bill(pool[neutral][0])-v0,
                    native_flat_distance_difference_km=C.distance(pool[neutral][0])-d0,
                    meaning='shape-specific old rule sensitivity; flat native schedule differences are ties/numerics'))
                if uniform:
                    # Uniform multiplication leaves every fixed-plan feasible-set optimum unchanged.
                    for p in pool:
                        a=C.bill(pool[p][level])/(1+level/100);b=C.bill(pool[p][0])
                        C.require(abs(a-b)<=max(.001,C.tolerance(a,b)),'uniform-price optimum scaling failure')
                if level==100:
                    for role,native,new_profile in (('selected',chosen,chosen_profile),('fixed_control',fixed,fixed_profile)):
                        allocation=C.allocation(base_profile,new_profile,mask)
                        dq=native['charged_kwh']-zero['charged_kwh'];dd=native['milp']['deadhead_kwh']-zero['milp']['deadhead_kwh']
                        dt=native['terminal_kwh']-zero['terminal_kwh']
                        passenger=native['consumption_kwh']-zero['consumption_kwh']-dd
                        C.close(passenger,0,atol=.001);C.close(dq,dd+dt+passenger,atol=.001)
                        allocation.update(inst=inst,family=family,role=role,reference='common canonical fpC theta0 schedule',
                            comparison_level_pct=100,delta_deadhead_energy_kwh=dd,delta_terminal_soc_kwh=dt,
                            delta_passenger_energy_kwh=passenger,energy_identity_residual_kwh=dq-dd-dt-passenger,
                            uniform_price_negative_control=uniform)
                        allocations.append(allocation)
                        before=defaultdict(float);after=defaultdict(float)
                        for p in base_profile:before[p['station'],p['hour']]+=p['kwh']
                        for p in new_profile:after[p['station'],p['hour']]+=p['kwh']
                        for station in C.STATIONS:
                            for hour in range(25):
                                a=before[station,hour];b=after[station,hour]
                                deltas.append(dict(inst=inst,family=family,role=role,station=station,hour=hour,
                                    targeted=mask[station][hour],baseline_kwh=a,selected_kwh=b,
                                    signed_delta_kwh=b-a,gross_decrease_kwh=max(0,a-b),gross_increase_kwh=max(0,b-a)))
            curves+=section;intervals+=C.interval_rows(section);switches.append(C.first_observed_switch(section))
    support=[]
    for inst in pools:
        maxima={f:max(r['fixed_bill_shock_usd'] for r in curves if r['inst']==inst and r['family']==f) for f in C.GRIDS}
        common=max(0.,min(maxima.values()))
        support.append(dict(inst=inst,common_shock_low_usd=0.,common_shock_high_usd=common,
            positive_common_support=common>1e-8,interpretation='range overlap only; no intermediate optimum or matching-point interpolation'))
        for r in curves:
            if r['inst']==inst:r['within_common_bill_shock_support']= -1e-8<=r['fixed_bill_shock_usd']<=common+1e-8
    return dict(curves=curves,intervals=intervals,old_rule=old_rows,allocation=allocations,
                station_hour_deltas=deltas,baselines=baseline_rows,common_shock_support=support,first_observed_switches=switches,
                fpS_controls=[r for r in curves if r['family']=='fpS'])


def render_figures(out,tables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import statistics
    colors=dict(zip(C.MAIN_FAMILIES,['#0072B2','#009E73','#D55E00','#56B4E9','#CC79A7','#E69F00','#444444']))
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),constrained_layout=True)
    rows=tables['curves']
    for family in C.MAIN_FAMILIES:
        grid=C.GRIDS[family]
        y=[statistics.median(r['extra_empty_km'] for r in rows if r['family']==family and r['level_pct']==l) for l in grid]
        controls=len({r['inst'] for r in rows if r['family']==family and r['uniform_price_negative_control']})
        label=family+(f' ({controls} uniform controls)' if controls else '')
        axes[0].plot(grid,y,marker='.',color=colors[family],label=label)
        supported=[r for r in rows if r['family']==family and r['within_common_bill_shock_support']]
        outside=[r for r in rows if r['family']==family and not r['within_common_bill_shock_support']]
        axes[1].scatter([r['fixed_bill_shock_usd'] for r in outside],[r['extra_empty_km'] for r in outside],s=7,c='#cccccc',alpha=.3)
        axes[1].scatter([r['fixed_bill_shock_usd'] for r in supported],[r['extra_empty_km'] for r in supported],s=10,color=colors[family],alpha=.6)
    axes[0].set(xlabel='Surcharge (%)',ylabel='Median extra empty distance (km)')
    axes[1].set(xlabel='Fixed-plan bill increase (USD)',ylabel='Extra empty distance (km)',title='Actual points; gray outside common range')
    for ax in axes:ax.spines[['right','top']].set_visible(False);ax.grid(alpha=.15)
    axes[0].legend(fontsize=6)
    for ext in ('png','pdf'):fig.savefig(out/f'where_when_response.{ext}',dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),constrained_layout=True)
    components=[('retained_same_charger_kwh','Still targeted','#777777'),('same_charger_offmask_kwh','Same charger, other hours','#E69F00'),
                ('other_charger_offmask_kwh','Other charger, possibly other hours','#0072B2'),('unmatched_baseline_target_kwh','Unmatched baseline mass','#dddddd')]
    allocation=[r for r in tables['allocation'] if r['role']=='selected']
    for i,family in enumerate(C.MAIN_FAMILIES):
        eligible=[r for r in allocation if r['family']==family and r['baseline_target_kwh']>1e-8];bottom=0.
        for key,label,color in components:
            values=[100*(r[key]+(r['retained_other_charger_kwh'] if key=='retained_same_charger_kwh' else 0))/r['baseline_target_kwh'] for r in eligible]
            mean=statistics.mean(values) if values else 0
            axes[0].bar(i,mean,bottom=bottom,color=color,label=label if i==0 else None);bottom+=mean
        axes[0].text(i,102,f'n={len(eligible)}',ha='center',fontsize=6)
        group=[r for r in allocation if r['family']==family];a=statistics.mean(r['delta_deadhead_energy_kwh'] for r in group);b=statistics.mean(r['delta_terminal_soc_kwh'] for r in group)
        axes[1].bar(i-.16,a,width=.3,color='#D55E00',label='Deadhead-energy change' if i==0 else None)
        axes[1].bar(i+.16,b,width=.3,color='#009E73',label='Terminal-SOC change' if i==0 else None)
        axes[1].plot(i,statistics.mean(r['net_charged_change_kwh'] for r in group),'ko',label='Total charged-energy change' if i==0 else None)
    axes[0].set(ylabel='Mean allocation of baseline targeted energy (%)',ylim=(0,110))
    axes[1].set(ylabel='Mean signed energy change (kWh)');axes[1].axhline(0,color='gray',lw=.5)
    for ax in axes:ax.set_xticks(range(len(C.MAIN_FAMILIES)),C.MAIN_FAMILIES);ax.spines[['right','top']].set_visible(False);ax.legend(fontsize=5.5,loc='best')
    for ext in ('png','pdf'):fig.savefig(out/f'where_when_allocation.{ext}',dpi=180)
    plt.close(fig)
    (out/'where_when_response_caption.md').write_text('One neutral flat trip plan and one canonical flat schedule per case are shared across all shapes. Left: median observed finite-pool extra distance; segments join tested levels only. pS1/pS2 price the top one/two terminals ranked by GIRO recorded kWh, excluding PARX. Right: real case-price points against the reoptimized fixed-plan bill increase; gray points lie outside that case\'s shared eight-shape bill-shock range. Range overlap does not establish equal-shock optima between tested points. fpS is omitted from these pooled plots and exported separately: eight cases are uniform-price negative controls and one is a proper station mask. Uniform scaling preserves the optimum set; apparent physical changes are ties or numerical artifacts, not spatial substitution. Spread is descriptive, not a confidence interval. Costs use native fixed-sequence proof tolerances; no global physical-response bound is claimed.\n')
    (out/'where_when_allocation_caption.md').write_text('At +100%, compare each selected schedule with the SAME neutral canonical flat schedule. Left: mean per-case fractions of baseline targeted kWh allocated by a declared priority rule; zero-exposure references are excluded and counts shown. Still-targeted overlap is matched first, then same-charger off-mask increases, then other-charger increases. Other-charger avoidance may also change time. This is tie-dependent bookkeeping, not an identified transport or causal decomposition. Unmatched baseline and selected mass are retained in CSV. Right: signed changes in charged energy, deadhead energy and terminal SOC, with passenger-energy equality checked; no deadhead-only electricity identity is assumed. Fixed-plan +100 controls and raw station-hour deltas are exported.\n')


def rebuild(args,physical_provider=None):
    out=Path(args.out).resolve();root=Path(args.input_root).resolve()
    C.require(not out.is_relative_to(root) and not root.is_relative_to(out),'outputs must be separate from adapter inputs')
    out.mkdir(parents=True,exist_ok=True);receipt=out/'analysis_receipt.json'
    previous=[p for p in out.iterdir() if p.name!='history']
    if previous:
        C.require(receipt.exists() and C.read_json(receipt).get('schema')=='where-when-analysis-v1','unowned output directory')
        archive=out/'history'/str(time.time_ns());archive.mkdir(parents=True)
        for p in previous:shutil.move(str(p),str(archive/p.name))
    report=dict(schema='where-when-analysis-v1',status='running',publication_ready=False,reasons=[],recounts={},source_hashes={},
        implementation_sha256={name:C.sha(Path(__file__).with_name(name)) for name in ('analyze_where_when.py','where_when_core.py','recount_where_when.py')})
    C.write_json(receipt,report)
    try:
        manifest,pools,masks,sources=C.load_inputs(root);report['source_hashes']=sources
        report['analysis_manifest_sha256']=C.sha(root/'analysis_manifest.json')
        fixture=physical_provider is not None or manifest.get('synthetic_fixture') is True
        if physical_provider is None:
            physical_provider=CurveProfiles(args.curve_core,args.pr_root,args.data,args.wcp_src,manifest.get('source_hashes',{}))
        tables=derive(pools,masks,physical_provider)
        from recount_where_when import recount
        report['recounts']=recount(pools,masks,tables)
        C.require(all(r['status']=='OK' for r in report['recounts'].values()),'recount did not finish OK')
        for name,rows in tables.items():C.write_csv(out/(name+'.csv'),rows)
        for name,r in report['recounts'].items():(out/('recount_'+name+'.log')).write_text(r['message']+'\n')
        med=C.summarise([r for r in tables['curves'] if r['family']!='fpS'],['family','level_pct'],['extra_empty_km','baseline_to_theta_average','fixed_bill_shock_usd'])
        C.write_csv(out/'curve_summary.csv',med)
        C.write_csv(out/'interval_summary.csv',C.summarise([r for r in tables['intervals'] if r['family']!='fpS'],['family','left_pct','right_pct'],
            ['arc_slope_km_per_usd_per_kwh','baseline_normalized_interval_sensitivity','midpoint_arc_elasticity','km_per_fixed_bill_usd']))
        if hasattr(physical_provider,'sources'):
            for p,h in physical_provider.sources.items():
                C.require(p not in sources or sources[p]==h,'source identity conflict');sources[p]=h
        for p,h in sources.items():C.require(C.sha(p)==h,'input changed during analysis')
        report.update(status='verified_fixture' if fixture else 'verified',publication_ready=not fixture,
            external_publication_ready=False,synthetic_fixture=fixture,common_cases=len(pools),observed_price_cells=len(tables['curves']),
            uniform_price_controls={f:sum(all(all(v) for v in masks[i][f].values()) for i in pools) for f in C.GRIDS},
            positive_common_bill_shock_cases=sum(r['positive_common_support'] for r in tables['common_shock_support']))
        # No fake curve figures: fixtures may verify tables, never enable result rendering.
        if not fixture:render_figures(out,tables)
        for p,h in sources.items():C.require(C.sha(p)==h,'input changed during rendering')
    except (OSError,ValueError,KeyError,TypeError,ImportError,RuntimeError) as exc:
        report.update(status='blocked',publication_ready=False);report['reasons'].append(str(exc))
    report['output_sha256']={p.name:C.sha(p) for p in out.iterdir() if p.is_file() and p!=receipt}
    C.write_json(receipt,report);return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('input-root','out','pr-root','data','wcp-src','curve-core'):ap.add_argument('--'+name,required=True)
    a=ap.parse_args();r=rebuild(a);print(r['status'],r['reasons']);sys.exit(0 if r['status']=='verified' else 2)
