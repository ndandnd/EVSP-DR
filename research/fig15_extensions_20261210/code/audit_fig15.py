"""Solver-free sensitivity audit of historical Figure 15; writes new files only.

All deletion cases are deterministic finite-pool perturbations, not repeated
experiments, confidence intervals, or evidence of global optimality.
"""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as S

LEVELS = (0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100, 150, 200)
BUILDS = (0, 5, 10, 15, 20, 25, 35, 50, 75, 100, 200)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_csv(p):
    with Path(p).open() as f:
        return list(csv.DictReader(f))


def write_csv(p, rows):
    with Path(p).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)


def close(a, b, tol=1e-4):
    if not math.isfinite(a) or not math.isfinite(b) or abs(a-b) > tol:
        raise ValueError(f'recount mismatch: {a} != {b}')


def load(wave, instances):
    """Use full15 valid native grids; choose cheapest duplicate as old reader did."""
    pools, hashes, duplicates = {}, {}, []
    for inst in instances:
        pools[inst] = {}
        for path in sorted((wave/'rows_sweep_giro'/inst).glob('*.jsonl')):
            hashes[str(path.resolve())] = digest(path)
            cells = {}
            for n,line in enumerate(path.read_text().splitlines(),1):
                r = json.loads(line); m = r.get('milp') or {}; sched = r.get('schedule') or []
                if not r.get('price_id','').startswith(f'fpC-{inst}_'):
                    continue
                level = int(r['price_id'].rsplit('_',1)[1])
                trips = [t for b in sched for t in b.get('trips',[])]
                if not (m.get('optimal') is True and r.get('replay_valid') is True and r.get('exact_once') is True
                        and r.get('buses') == len(sched) == 5 and trips and len(trips) == len(set(trips))):
                    raise ValueError(f'invalid historical cell {path}:{n}')
                if any([v for v in b['route_nodes'] if type(v) is int] != b['trips'] for b in sched):
                    raise ValueError('physical service differs from listed trips')
                if level not in LEVELS:
                    raise ValueError('unexpected grid cell')
                record = dict(bill=float(m['day_cost']), exposure=float(m['exposure']),
                              dh_km=float(m['deadhead_kwh'])/2, charged=float(r['charged_kwh']),
                              sequences=tuple(sorted(tuple(b['trips']) for b in sched)), key=r['sequences_key'])
                close(record['bill'], .0992*(record['charged']+level/100*record['exposure']),1e-3)
                if level in cells:
                    duplicates.append(dict(inst=inst,plan=path.stem,level=level,line=n))
                if level not in cells or record['bill'] < cells[level]['bill']:
                    cells[level] = record
            if set(cells) != set(LEVELS):
                raise ValueError(f'incomplete historical pool: {path}')
            if len({(v['sequences'],v['key']) for v in cells.values()}) != 1:
                raise ValueError('trip plan changes across prices')
            pools[inst][path.stem] = cells
        if 'giro' not in pools[inst]:
            raise ValueError('missing GIRO')
    names = ('sweep_provenance.csv','runs_table.csv','sweep_table.csv','sweep_switch.csv',
             'response_curve_table.csv','switch_robustness.csv','figs_paper_20261209/fig15_response_curve_caption.md')
    for name in names:
        hashes[str((wave/name).resolve())] = digest(wave/name)
    return pools, hashes, duplicates


def origins_for(pools, wave):
    runs = [r for r in read_csv(wave/'runs_table.csv') if r['inst'] in pools and r['family']=='fpC'
            and r['arm']=='simple' and r['base'] in ('runs_fp','runs_fpdose')]
    origins = {i:{p:set() for p in pool if p!='giro'} for i,pool in pools.items()}
    for r in runs:
        for p in r['plan_ids'].split():
            if p in origins[r['inst']]:
                origins[r['inst']][p].add(int(r['level_pct']))
    for i,p in origins.items():
        if any(not levels for levels in p.values()):
            raise ValueError('unmapped plan provenance; ablation would be ambiguous')
        if {int(r['level_pct']) for r in runs if r['inst']==i} != set(BUILDS):
            raise ValueError('registered build-level inventory changed')
    display = {(r['inst'],r['set']):int(r['build_pct']) for r in read_csv(wave/'sweep_provenance.csv')}
    for i,plans in origins.items():
        for p,levels in plans.items():
            if display[(i,p)] not in levels:
                raise ValueError('provenance display level absent from recorded build origins')
    return origins, runs, display


def tolerance(a,b):
    return 1e-4*(abs(a)+abs(b))


def choose(pool, build_levels, *, pointwise=False):
    """Published baseline; incumbent policy or stored-cost pointwise minimum."""
    def rank(p):
        return (0,0,p) if p=='giro' else (1,min(build_levels[p]),p)
    def bill(p,l):
        return pool[p][l]['bill']
    min0 = min(bill(p,0) for p in pool)
    flat = [p for p in pool if bill(p,0)-min0 <= tolerance(bill(p,0),min0)]
    low2 = min(bill(p,2) for p in flat)
    baseline = min((p for p in flat if bill(p,2)<=low2+1e-6),key=rank)
    chosen, current = {}, baseline
    for l in LEVELS:
        best = min(bill(p,l) for p in pool)
        if l and pointwise:
            current = min(pool,key=lambda p:(bill(p,l),rank(p)))
        elif l and bill(current,l)-best > tolerance(bill(current,l),best):
            current = min((p for p in pool if bill(p,l)<=best+1e-6),key=rank)
        chosen[l]=current
    switch = None
    for j,l in enumerate(LEVELS[1:],1):
        p=chosen[l]
        if p!=baseline and bill(baseline,l)-bill(p,l)>tolerance(bill(baseline,l),bill(p,l)):
            switch=(LEVELS[j-1],l);break
    return baseline,chosen,switch


def omit_level(pool,origins,level):
    kept={'giro':pool['giro']};remaining={}
    for p,levels in origins.items():
        other=levels-{level}
        if other:
            kept[p]=pool[p];remaining[p]=other
    return kept,remaining


def metrics(pool,baseline,selected,anchor_pool,anchor,inst,case,removed):
    out=[]
    for l,p in selected.items():
        r=pool[p][l];fixed=pool[baseline][l];a=anchor_pool[anchor]
        best=min(v[l]['bill'] for v in pool.values())
        fullbest=min(v[l]['bill'] for v in anchor_pool.values())
        out.append(dict(inst=inst,case=case,removed_build=removed,level_pct=l,pool_size=len(pool),
            baseline=baseline,selected=p,baseline_changed=int(baseline!=anchor),
            bill=r['bill'],pointwise_best_bill=best,full_best_bill=fullbest,
            policy_regret_usd=r['bill']-best,removed_pool_regret_usd=best-fullbest,
            removed_pool_regret_pct=100*(best/fullbest-1),
            exposure_kwh=r['exposure'],extra_empty_km=r['dh_km']-pool[baseline][0]['dh_km'],
            baseline_exposure_at2_kwh=pool[baseline][2]['exposure'],
            anchored_extra_empty_km=r['dh_km']-a[0]['dh_km'],
            retention_pct=100*r['exposure']/pool[baseline][2]['exposure'] if l and pool[baseline][2]['exposure']>=1 else '',
            anchored_retention_pct=100*r['exposure']/a[2]['exposure'] if l and a[2]['exposure']>=1 else '',
            fixed_retention_pct=100*fixed['exposure']/pool[baseline][2]['exposure'] if l and pool[baseline][2]['exposure']>=1 else '',
            fixed_extra_empty_km=fixed['dh_km']-pool[baseline][0]['dh_km'],
            material_response=int(p!=baseline and fixed['bill']-r['bill']>tolerance(fixed['bill'],r['bill']))))
    return out


def aggregate(rows):
    result=[]
    keys=sorted({(r['case'],r['removed_build'],r['level_pct']) for r in rows},key=str)
    quantities=('extra_empty_km','anchored_extra_empty_km','retention_pct','anchored_retention_pct',
                'fixed_retention_pct','fixed_extra_empty_km','removed_pool_regret_pct','policy_regret_usd')
    for case,removed,l in keys:
        group=[r for r in rows if (r['case'],r['removed_build'],r['level_pct'])==(case,removed,l)]
        rec=dict(case=case,removed_build=removed,level_pct=l,instances=len(group),
                 retention_instances=sum(r['retention_pct']!='' for r in group),
                 material_response_count=sum(r['material_response'] for r in group),
                 baseline_changed_count=sum(r['baseline_changed'] for r in group),
                 energy_weighted_retention_pct=100*sum(r['exposure_kwh'] for r in group)/sum(r['baseline_exposure_at2_kwh'] for r in group) if l else '')
        for field in quantities:
            values=[r[field] for r in group if r[field]!='']
            rec['median_'+field]=S.median(values) if values else ''
            rec['min_'+field]=min(values) if values else ''
            rec['max_'+field]=max(values) if values else ''
        result.append(rec)
    return result


def audit(wave,out,render=True):
    wave,out=Path(wave).resolve(),Path(out).resolve()
    if out==wave or wave in out.parents:
        raise ValueError('new audit outputs must be outside historical root')
    out.mkdir(parents=True,exist_ok=True)
    instances=tuple(sorted({r['inst'] for r in read_csv(wave/'sweep_switch.csv')}))
    if len(instances)!=9:
        raise ValueError('Expected the nine selected historical cases')
    aliases={inst:f'Case {n:02d}' for n,inst in enumerate(instances,1)}
    pools,hashes,duplicates=load(wave,instances)
    origins,runs,display=origins_for(pools,wave)
    all_rows, switches, origin_rows=[],[],[]
    native={(r['inst'],int(r['level_pct'])):r for r in read_csv(wave/'sweep_table.csv')}
    native_switch={r['inst']:r for r in read_csv(wave/'sweep_switch.csv')}
    for inst,pool in pools.items():
        # The full policy must reproduce the historical tables before perturbing.
        b,sel,sw=choose(pool,origins[inst])
        if b!=native_switch[inst]['flat_best_plan']:
            raise ValueError('native baseline mismatch')
        expected_sw=tuple(int(native_switch[inst][k]) for k in ('switch_last_best_pct','switch_beaten_pct'))
        if sw!=expected_sw:raise ValueError('native switch mismatch')
        for l,p in sel.items():
            n=native[inst,l]
            if p!=n['sel_plan']:raise ValueError('native selected plan mismatch')
            close(pool[p][l]['bill'],float(n['sel_bill']),1e-5)
            close(pool[p][l]['dh_km']-pool[b][0]['dh_km'],float(n['sel_extra_empty_km']),1e-4)
            close(pool[p][l]['exposure'],float(n['sel_surcharged_kwh']),.001)
        all_rows+=metrics(pool,b,sel,pool,b,inst,'full','')
        bp,sp,swp=choose(pool,origins[inst],pointwise=True)
        all_rows+=metrics(pool,bp,sp,pool,b,inst,'pointwise','')
        for p,levels in origins[inst].items():
            origin_rows.append(dict(inst=inst,plan=p,build_levels=' '.join(map(str,sorted(levels))),
                                    display_build=display[inst,p],n_origins=len(levels)))
        for omitted in BUILDS:
            reduced,remaining=omit_level(pool,origins[inst],omitted)
            rb,rs,rsw=choose(reduced,remaining)
            all_rows+=metrics(reduced,rb,rs,pool,b,inst,'leave_one_build_level_out',omitted)
            switches.append(dict(inst=inst,omitted_build=omitted,full_pool=len(pool),remaining_pool=len(reduced),
                removed_plans=' '.join(sorted(set(pool)-set(reduced))),full_baseline=b,remaining_baseline=rb,
                removed_full_selected_plans=' '.join(sorted((set(pool)-set(reduced)) & set(sel.values()))),
                baseline_changed=int(rb!=b),full_switch_lo=sw[0],full_switch_hi=sw[1],
                reduced_switch_lo=rsw[0] if rsw else '',reduced_switch_hi=rsw[1] if rsw else '',
                switch_unchanged=int(rsw==sw)))
    medians=aggregate(all_rows)
    original={int(r['level_pct']):r for r in read_csv(wave/'response_curve_table.csv')}
    for r in medians:
        if r['case']!='full':continue
        old=original[r['level_pct']]
        close(round(r['median_extra_empty_km'],1),float(old['median_extra_empty_km_trips_reassigned']))
        if r['level_pct']:
            close(round(r['median_retention_pct'],1),float(old['median_share_still_surcharged_trips_reassigned_pct']))
    write_csv(out/'median_sensitivity.csv',medians)
    full={(r['inst'],r['level_pct']):r for r in all_rows if r['case']=='full'}
    point=[r for r in all_rows if r['case']=='pointwise']
    changed=[r for r in point if r['selected']!=full[r['inst'],r['level_pct']]['selected']]
    deletion=[r for r in all_rows if r['case']=='leave_one_build_level_out']
    key_levels=[]
    for level in (25,50,100,200):
        original=next(r for r in medians if r['case']=='full' and r['level_pct']==level)
        variants=[r for r in medians if r['case']=='leave_one_build_level_out' and r['level_pct']==level]
        key=dict(level_pct=level,energy_weighted_retention_pct=original['energy_weighted_retention_pct'],
                 deletion_retention_instances=sorted({r['retention_instances'] for r in variants}))
        for field in ('retention_pct','extra_empty_km','anchored_retention_pct','anchored_extra_empty_km'):
            key[field]=dict(full_median=original['median_'+field],
                instance_min=original['min_'+field],instance_max=original['max_'+field],
                deletion_median_min=min(r['median_'+field] for r in variants),
                deletion_median_max=max(r['median_'+field] for r in variants))
        key_levels.append(key)
    stability=[]
    for inst in instances:
        cases=[r for r in switches if r['inst']==inst]
        at100=[r for r in deletion if r['inst']==inst and r['level_pct']==100]
        stability.append(dict(inst=inst,full_switch_lo=cases[0]['full_switch_lo'],full_switch_hi=cases[0]['full_switch_hi'],
            unchanged_switch_deletions=sum(r['switch_unchanged'] for r in cases),total_deletions=len(cases),
            full_retention100_pct=full[inst,100]['retention_pct'],
            min_retention100_pct=min(r['retention_pct'] for r in at100 if r['retention_pct']!=''),
            max_retention100_pct=max(r['retention_pct'] for r in at100 if r['retention_pct']!=''),
            full_extra_km100=full[inst,100]['extra_empty_km'],
            min_extra_km100=min(r['extra_empty_km'] for r in at100),max_extra_km100=max(r['extra_empty_km'] for r in at100),
            max_bill_regret100_pct=max(r['removed_pool_regret_pct'] for r in at100)))
    public_stability=[dict(case=aliases[r['inst']], **{k:v for k,v in r.items() if k!='inst'}) for r in stability]
    write_csv(out/'case_stability_summary.csv',public_stability)
    public_switches=[dict(case=aliases[r['inst']], omitted_build=r['omitted_build'],
        removed_candidates=len(r['removed_plans'].split()), removed_selected_candidates=len(r['removed_full_selected_plans'].split()),
        full_switch_lo=r['full_switch_lo'],full_switch_hi=r['full_switch_hi'],
        reduced_switch_lo=r['reduced_switch_lo'],reduced_switch_hi=r['reduced_switch_hi'],
        baseline_changed=r['baseline_changed'],switch_unchanged=r['switch_unchanged']) for r in switches]
    write_csv(out/'case_switch_sensitivity.csv',public_switches)
    summary=dict(schema='figure15-local-sensitivity-v1',status='verified',instances=list(aliases.values()),levels=list(LEVELS),
        build_levels=list(BUILDS),complete_plans=sum(map(len,pools.values())),complete_cells=sum(map(len,pools.values()))*15,
        recorded_build_runs=len(runs),multi_origin_plans=[r for r in origin_rows if r['n_origins']>1],duplicate_native_cells=duplicates,
        pointwise_policy_changed_cells=len(changed),pointwise_policy_changes=changed,
        max_pointwise_exposure_change_kwh=max(abs(r['exposure_kwh']-full[r['inst'],r['level_pct']]['exposure_kwh']) for r in point),
        max_pointwise_extra_distance_change_km=max(abs(r['extra_empty_km']-full[r['inst'],r['level_pct']]['extra_empty_km']) for r in point),
        key_levels=key_levels,instance_stability=public_stability,
        max_full_policy_regret_usd=max(r['policy_regret_usd'] for r in full.values()),
        deletions=99,deletions_same_switch=sum(r['switch_unchanged'] for r in switches),
        nontrivial_deletions=sum(bool(r['removed_plans']) for r in switches),
        nontrivial_deletions_same_switch=sum(r['switch_unchanged'] for r in switches if r['removed_plans']),
        selected_plan_deletions=sum(bool(r['removed_full_selected_plans']) for r in switches),
        selected_plan_deletions_same_switch=sum(r['switch_unchanged'] for r in switches if r['removed_full_selected_plans']),
        deletions_changed_baseline=sum(r['baseline_changed'] for r in switches),
        changed_switches=[r for r in switches if not r['switch_unchanged']],
        max_deletion_bill_regret_pct=max(r['removed_pool_regret_pct'] for r in deletion),
        max_deletion_bill_regret_cell=max(deletion,key=lambda r:r['removed_pool_regret_pct']),
        method='Delete one recorded generation price level; retain multiply sourced plans and GIRO; recompute flat baseline and incumbent policy. Anchored metrics additionally retain the full-pool baseline denominator. Pointwise selection uses lowest stored bill at positive prices, not a claim of exact global or tie-free optimality.',
        limitations=['One run per generation level; deletions are not independent repeats or confidence intervals.',
                    'No new routing or charging solve, no global optimality or infeasibility certificate.',
                    'Native schedules at tied/near-tied charging costs are not uniquely identified.',
                    'Historical constant-terminal240/PARX60 experiment; these are not new curve results.'],
        source_hashes=hashes,source_code_sha256=digest(__file__))
    # Export only aggregates and aliases: native identifiers/hashes remain in memory.
    summary['multi_origin_plan_count']=len(summary.pop('multi_origin_plans'))
    summary['duplicate_native_cell_count']=len(summary.pop('duplicate_native_cells'))
    summary.pop('pointwise_policy_changes')
    summary['changed_switches']=[r for r in public_switches if not r['switch_unchanged']]
    worst=summary.pop('max_deletion_bill_regret_cell')
    summary['max_deletion_bill_regret_case']={k:worst[k] for k in ('removed_build','level_pct','removed_pool_regret_pct','removed_pool_regret_usd')}
    summary['max_deletion_bill_regret_case']['case']=aliases[worst['inst']]
    summary.pop('source_hashes')
    if render:
        render_figure(out,medians)
    for path,expected in hashes.items():
        if digest(path)!=expected:raise ValueError('historical input changed during audit')
    summary['output_sha256']={p.name:digest(p) for p in out.iterdir() if p.is_file() and p.suffix in ('.csv','.png','.pdf')}
    (out/'audit_summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True,allow_nan=False)+'\n')
    return summary


def render_figure(out,medians):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    full={r['level_pct']:r for r in medians if r['case']=='full'}
    fig,axes=plt.subplots(1,2,figsize=(7.3,2.8),constrained_layout=True)
    for ax,field,ylabel in zip(axes,('retention_pct','extra_empty_km'),('Retained surcharge exposure (%)','Extra empty distance (km)')):
        ls=LEVELS[1:] if field=='retention_pct' else LEVELS
        x=list(range(len(ls)))
        for prefix,color,alpha,label in (('', '#aaaaaa',.25,'Deletion range, baseline reselected'),
                                          ('anchored_', '#56B4E9',.4,'Deletion range, original baseline')):
            lo=[];hi=[]
            for l in ls:
                values=[r['median_'+prefix+field] for r in medians if r['case']=='leave_one_build_level_out' and r['level_pct']==l]
                lo.append(min(values));hi.append(max(values))
            ax.fill_between(x,lo,hi,color=color,alpha=alpha,label=label)
        ax.plot(x,[full[l]['median_'+field] for l in ls],color='#0072B2',lw=1.8,marker='.',label='Full pool, published policy')
        ax.set_xticks(x,[str(l) if l in (0,2,5,10,25,50,100,200) else '' for l in ls],fontsize=7)
        ax.set_xlabel('Surcharge (%) — grid positions equally spaced',fontsize=8)
        ax.set_ylabel(ylabel,fontsize=9);ax.grid(axis='y',alpha=.2);ax.spines[['right','top']].set_visible(False)
    axes[0].set_ylim(0,105)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside upper center',ncol=1,fontsize=7)
    fig.savefig(out/'fig15_build_level_sensitivity.pdf')
    fig.savefig(out/'fig15_build_level_sensitivity.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wave',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--no-figure',action='store_true');a=p.parse_args()
    r=audit(a.wave,a.out,not a.no_figure)
    print(json.dumps({k:r[k] for k in ('status','complete_plans','complete_cells','pointwise_policy_changed_cells','max_full_policy_regret_usd','deletions_same_switch','deletions_changed_baseline','max_deletion_bill_regret_pct')},indent=2))
