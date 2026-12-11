#!/usr/bin/env python3
"""Read-only historical finite-pool cost-value companion; no solver imports.

All output is confined to --out. Physical differences describe the particular
saved schedules. No identity between deadhead and total charged energy is used.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

LEVELS = (0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100, 150, 200)
P0 = .0992
ROUND_OFF_GUARD_USD = 1e-6  # outward guard; native solver tolerances still apply


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def metric(row, name):
    return float(row['milp'][name])


def calculate(root, out):
    root, out = root.resolve(), out.resolve()
    if out == root or root in out.parents:
        raise ValueError('Outputs must be separate from historical inputs')
    out.mkdir(parents=True, exist_ok=True)
    switches = {r['inst']: r for r in read_csv(root / 'sweep_switch.csv')}
    instances=tuple(sorted(switches))
    if len(instances)!=9:
        raise ValueError('Expected the nine selected historical cases')
    legacy = {(r['inst'], int(r['level_pct'])): r for r in read_csv(root / 'sweep_table.csv')}
    sources = {str(root / n): sha(root / n) for n in ('sweep_switch.csv', 'sweep_table.csv', 'runs_table.csv')}
    sources[str(Path(__file__).resolve())] = sha(__file__)
    pools, duplicates, rows_read = {}, 0, 0
    for inst in instances:
        plans = {}
        for path in sorted((root / 'rows_sweep_giro' / inst).glob('*.jsonl')):
            sources[str(path)] = sha(path)
            cells = {}
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                if not row.get('price_id', '').startswith('fpC-' + inst + '_'):
                    continue
                level = int(row['price_id'].rsplit('_', 1)[1])
                if level not in LEVELS:
                    raise ValueError('Unexpected level')
                rows_read += 1
                m = row['milp']
                required = ('day_cost', 'deadhead_kwh', 'exposure', 'bound')
                if (m.get('optimal') is not True or row.get('replay_valid') is not True
                    or row.get('exact_once') is not True or row.get('buses') != 5
                    or len(row.get('schedule', [])) != 5 or row.get('day_matches_model') is not True
                    or row.get('plug_overload_minutes') != 0 or any(not math.isfinite(m[k]) for k in required)):
                    raise ValueError('Unproved or physically invalid historical row: ' + str(path))
                if row['fee'] != 0 or row['dh_scale'] != 1 or row['trip_scale'] != 1 or row['night'] != 'none':
                    raise ValueError('Historical objective/scaling differs')
                trips = [t for b in row['schedule'] for t in b['trips']]
                if len(trips) != len(set(trips)) or any([t for t in b['route_nodes'] if type(t) is int] != b['trips'] for b in row['schedule']):
                    raise ValueError('Trip service/physical metadata differs')
                if abs(row['theta'] - level / 100) > 1e-10 or m['bound'] > m['day_cost'] + 1e-7:
                    raise ValueError('Price/bound mismatch')
                if abs(P0 * (row['charged_kwh'] + row['theta'] * m['exposure']) - m['day_cost']) > 1e-4:
                    raise ValueError('Bill identity failed; no distance identity was used')
                if level in cells:
                    duplicates += 1
                if level not in cells or m['day_cost'] < cells[level]['milp']['day_cost']:
                    cells[level] = row
            if set(cells) != set(LEVELS):
                raise ValueError('Incomplete plan: ' + str(path))
            sequences = {tuple(sorted(tuple(b['trips']) for b in row['schedule'])) for row in cells.values()}
            if len(sequences) != 1:
                raise ValueError('Trip plan changes across evaluation prices')
            plans[path.stem] = cells
        if 'giro' not in plans:
            raise ValueError('Missing GIRO comparator')
        pools[inst] = plans
    if sum(map(len, pools.values())) != 251:
        raise ValueError('Historical snapshot differs from the independently recounted 251-plan pool')
    result, max_check = [], 0.
    for inst, plans in pools.items():
        baseline = switches[inst]['flat_best_plan']
        d0 = metric(plans[baseline][0], 'deadhead_kwh') / 2.
        for level in LEVELS:
            fixed = plans[baseline][level]
            f = metric(fixed, 'day_cost')
            # Exact pointwise minimum of recorded primal bills; no incumbent
            # retention tolerance and no tie-break perturbation of the value.
            pmin = min(plans, key=lambda p: (metric(plans[p][level], 'day_cost'), p))
            best = plans[pmin][level]
            u = metric(best, 'day_cost')
            lower = min(metric(p[level], 'bound') for p in plans.values()) - ROUND_OFF_GUARD_USD
            delta = f - u
            # Independent arithmetic: maximum saving over every available plan.
            check = max(f - metric(p[level], 'day_cost') for p in plans.values())
            if abs(delta - check) > 1e-10 or delta < -1e-10:
                raise ValueError('Independent min/max-saving arithmetic failed')
            old = legacy[inst, level]
            selected = plans[old['sel_plan']][level]
            s = metric(selected, 'day_cost')
            for field, actual in [('fixed_bill', f), ('pool_min_bill', u), ('sel_bill', s)]:
                error = abs(float(old[field]) - actual)
                max_check = max(max_check, error)
                if error > 1.1e-6:
                    raise ValueError(f'Independent archived table check failed: {inst}/{level}/{field}')
            ds = (metric(selected, 'deadhead_kwh') - metric(fixed, 'deadhead_kwh')) / 2.
            selected_advantage = f - s
            if ds > 1e-6:
                classification = 'positive_extra_km' if selected_advantage > 1e-6 else 'positive_extra_km_no_bill_advantage'
                threshold = selected_advantage / ds if selected_advantage > 1e-6 else None
            elif ds < -1e-6:
                classification, threshold = 'less_deadhead', None
            else:
                classification, threshold = 'no_extra_deadhead', None
            if s - u < -1e-7 or s - u > 1e-4 * (abs(s) + abs(u)) + 1e-6:
                raise ValueError('Legacy stable selection exceeds its declared materiality tolerance')
            result.append(dict(inst=inst, level_pct=level, baseline_plan=baseline, pointwise_min_plan=pmin,
                fixed_bill_usd=f, pointwise_pool_bill_usd=u, delta_v_usd=delta, delta_v_pct_fixed=100 * delta / f,
                pool_bill_lower_bound_usd=lower,
                delta_v_lower_usd=max(0., metric(fixed, 'bound') - u - 2 * ROUND_OFF_GUARD_USD),
                delta_v_upper_usd=f + ROUND_OFF_GUARD_USD - lower,
                stable_selected_plan=old['sel_plan'], stable_selected_bill_usd=s,
                stable_selected_advantage_usd=selected_advantage, stable_selection_regret_usd=s - u,
                observed_q_avoided_kwh_vs_fixed=metric(fixed, 'exposure') - metric(best, 'exposure'),
                observed_extra_deadhead_km_vs_fixed=(metric(best, 'deadhead_kwh') - metric(fixed, 'deadhead_kwh')) / 2.,
                observed_extra_deadhead_km_vs_baseline_flat=metric(best, 'deadhead_kwh') / 2. - d0,
                stable_selected_observed_q_avoided_kwh_vs_fixed=metric(fixed, 'exposure') - metric(selected, 'exposure'),
                stable_selected_observed_extra_deadhead_km_vs_fixed=ds,
                stable_selected_distance_case=classification,
                stable_selected_break_even_non_electric_usd_per_extra_km=threshold))
    summary = []
    for level in LEVELS:
        group = [r for r in result if r['level_pct'] == level]
        thresholds = [r['stable_selected_break_even_non_electric_usd_per_extra_km'] for r in group
                      if r['stable_selected_break_even_non_electric_usd_per_extra_km'] is not None]
        summary.append(dict(level_pct=level, instances=len(group), median_delta_v_usd=statistics.median(r['delta_v_usd'] for r in group),
            median_delta_v_pct_fixed=statistics.median(r['delta_v_pct_fixed'] for r in group),
            median_observed_q_avoided_kwh=statistics.median(r['observed_q_avoided_kwh_vs_fixed'] for r in group),
            median_observed_extra_deadhead_km_vs_fixed=statistics.median(r['observed_extra_deadhead_km_vs_fixed'] for r in group),
            selected_pair_positive_extra_km_and_bill_advantage=len(thresholds),
            median_selected_pair_non_electric_break_even_usd_per_km=statistics.median(thresholds) if thresholds else None,
            selected_pair_no_extra_deadhead=sum(r['stable_selected_distance_case'] == 'no_extra_deadhead' for r in group),
            selected_pair_less_deadhead=sum(r['stable_selected_distance_case'] == 'less_deadhead' for r in group)))
    # Solver-free midpoint envelope demonstration. Endpoint dual bounds define
    # chords; every accepted saved schedule supplies a feasible affine upper line.
    intervals = []
    for inst, plans in pools.items():
        baseline = switches[inst]['flat_best_plan']
        for a, b in zip(LEVELS, LEVELS[1:]):
            mid = (a + b) / 200.
            bounds = {}
            for label, subset in [('fixed', {baseline: plans[baseline]}), ('pool', plans)]:
                la = min(metric(p[a], 'bound') for p in subset.values())
                lb = min(metric(p[b], 'bound') for p in subset.values())
                low = .5 * (la + lb) - ROUND_OFF_GUARD_USD
                upper = min(P0 * (r['charged_kwh'] + mid * metric(r, 'exposure'))
                            for p in subset.values() for r in p.values()) + ROUND_OFF_GUARD_USD
                if low > upper + 1e-4:
                    raise ValueError('Concavity lower/feasible-schedule upper envelope contradiction')
                bounds[label] = dict(lower_usd=low, upper_usd=upper, width_usd=max(0., upper-low))
            intervals.append(dict(inst=inst, left_pct=a, right_pct=b, midpoint_pct=mid*100, **bounds,
                delta_v_lower_usd=max(0., bounds['fixed']['lower_usd'] - bounds['pool']['upper_usd']),
                delta_v_upper_usd=bounds['fixed']['upper_usd'] - bounds['pool']['lower_usd']))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42})
    fig, axes = plt.subplots(1, 2, figsize=(8, 3), constrained_layout=True)
    for ax, field, median, ylabel in zip(axes, ['delta_v_usd', 'delta_v_pct_fixed'],
            ['median_delta_v_usd', 'median_delta_v_pct_fixed'], ['Electricity bill advantage (USD)', 'Advantage / fixed-plan bill (%)']):
        for inst in instances:
            group = [r for r in result if r['inst'] == inst]
            ax.plot(LEVELS, [r[field] for r in group], color='#93afc5', lw=.8, alpha=.8)
        ax.plot(LEVELS, [r[median] for r in summary], color='#005b8f', marker='.', lw=2, label='Median of nine instances')
        ax.set_xlabel('Surcharge (%)'); ax.set_ylabel(ylabel); ax.set_ylim(bottom=0)
        ax.spines[['top','right']].set_visible(False); ax.grid(alpha=.18)
    axes[0].legend(fontsize=8)
    fig.savefig(out/'value_flexibility_historical.pdf')
    fig.savefig(out/'value_flexibility_historical.png',dpi=200)
    plt.close(fig)
    caption = ('Historical 240-kW terminals and 60-kW depot, nine five-bus instances. The USD value is the frozen '
        'baseline trip plan\'s optimal charging bill minus the pointwise minimum bill of its common saved trip-plan pool '
        'at the same price. Both permit charging-time and charger-choice changes. Thin lines are instances; the thick '
        'line is their median. Right divides each instance\'s advantage by its own fixed-plan bill before taking the '
        'median. Native MILP tolerances are retained; finite-pool value is not a global routing optimum. These lines '
        'are descriptive comparisons, not statistical confidence intervals. New GIRO-curve outcomes remain pending.')
    (out/'value_flexibility_historical_caption.md').write_text(caption+'\n')
    write_json(out/'value_flexibility_summary.json',summary)
    midpoint_summary=[]
    for a,b in zip(LEVELS,LEVELS[1:]):
        group=[r for r in intervals if (r['left_pct'],r['right_pct'])==(a,b)]
        midpoint_summary.append(dict(left_pct=a,right_pct=b,midpoint_pct=(a+b)/2,
            cases=len(group),median_value_bound_width_usd=statistics.median(r['delta_v_upper_usd']-r['delta_v_lower_usd'] for r in group),
            max_value_bound_width_usd=max(r['delta_v_upper_usd']-r['delta_v_lower_usd'] for r in group)))
    write_json(out/'interpolation_midpoint_summary.json',midpoint_summary)
    for path,digest in sources.items():
        if sha(path)!=digest:raise ValueError('Historical input changed while computing: '+path)
    report=dict(status='verified_historical_no_solver',complete_plans=251,complete_cells=3765,computed_instance_levels=len(result),
        source_rows_read=rows_read,duplicate_valid_cells=duplicates,archived_table_arithmetic_checks=len(result)*3,
        max_archived_table_rounding_error_usd=max_check,independent_max_saving_identity_checks=len(result),
        midpoint_envelope_checks=len(intervals)*2,source_code_sha256=sha(__file__),
        max_value_bound_width_usd=max(r['delta_v_upper_usd']-r['delta_v_lower_usd'] for r in result),
        max_stable_selection_regret_usd=max(r['stable_selection_regret_usd'] for r in result),
        bound_roundoff_guard_usd=ROUND_OFF_GUARD_USD,
        scientific_scope='historical finite-pool cost value; physical deltas describe saved schedules, not all optimal ties',
        no_deadhead_to_charged_energy_identity_used=True,solver_calls=0)
    report['outputs_sha256']={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name.startswith(('value_flexibility_','interpolation_midpoint_')) and p.name!='value_flexibility_receipt.json'}
    write_json(out/'value_flexibility_receipt.json',report)
    return report,summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--wave','--historical-root',dest='historical_root',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();report,summary=calculate(a.historical_root,a.out)
    print(json.dumps({k:v for k,v in report.items() if k not in ('source_sha256','outputs_sha256')},indent=2))
    print(json.dumps([r for r in summary if r['level_pct'] in (25,100)],indent=2))


if __name__=='__main__':main()
