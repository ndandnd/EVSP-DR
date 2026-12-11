#!/usr/bin/env python3
"""Matched nine-instance, 15-level historical/curve comparison; never launch solves.

The figure's share is surcharge kWh / *all kWh charged in that selected day's
schedule*. The separate Figure 15 retention metric divides by the flat-plan
exposure at +2%; it is exported alongside, but is not called a literal share.
"""
import argparse
from pathlib import Path
import statistics
import sys

from curve_analysis_core import (Blocked, LEVELS, INSTANCES, KWH_PER_KM, authenticate_adapter_exports, csv_read,
    csv_write, json_read, json_write, load_pools, provenance, select_pool, sha,
    verify_selection_tables)


def labels_checked(labels):
    for mode in ('historical', 'curve'):
        for field in ('solver_version', 'initialization', 'convergence'):
            if not isinstance(labels.get(mode, {}).get(field), str) or not labels[mode][field].strip():
                raise Blocked(f'Comparison metadata missing {mode}.{field}')
    return labels


def run_counts(path, historical=False):
    rows = [r for r in csv_read(path) if r.get('inst') in INSTANCES and r.get('family') == 'fpC'
            and r.get('arm') == 'simple' and (not historical or r.get('base') in ('runs_fp', 'runs_fpdose'))]
    # Count recorded source runs, not unique price cells or fractional columns.
    return dict(recorded_runs=len(rows), finished=sum(r.get('finished') == '1' for r in rows),
                pricing_certified=sum(r.get('converged') == '1' for r in rows),
                unfinished=sum(r.get('finished') != '1' for r in rows))


def compare(historical, curve, out, labels, *, render=True):
    historical, curve, out = Path(historical), Path(curve), Path(out)
    if out.resolve() == historical.resolve() or historical.resolve() in out.resolve().parents:
        raise Blocked('Comparison outputs must be outside historical inputs')
    out.mkdir(parents=True, exist_ok=True)
    report = dict(schema='physics-comparison-v1', status='blocked', instances=list(INSTANCES),
                  levels=list(LEVELS), reasons=[], diagnostics={}, source_hashes={},
                  share_denominator='total kWh charged in the selected schedule at that price',
                  retention_denominator='exposure of the baseline trip plan charged at +2%',
                  inferential_scope='Descriptive finite-pool comparison; physics, code, initialization and convergence differ.')
    try:
        labels_checked(labels)
        adapter = authenticate_adapter_exports(curve)
        report['adapter_report_sha256'] = sha(curve / 'adapter_report.json')
        report['source_hashes'][str((curve / 'adapter_report.json').resolve())] = report['adapter_report_sha256']
        for relative, expected in adapter['output_sha256'].items():
            report['source_hashes'][str((curve / relative).resolve())] = expected
        recorded_runs_hash = labels['historical'].get('source_hashes', {}).get('runs_table.csv')
        if recorded_runs_hash and sha(historical / 'runs_table.csv') != recorded_runs_hash:
            raise Blocked('Historical run table differs from comparison metadata')
        rows = []
        for mode, root, folder, prov_file, runs_file in (
                ('historical', historical, 'rows_sweep_giro', 'sweep_provenance.csv', 'runs_table.csv'),
                ('curve', curve, 'rows_sweep_curve', 'sweep_provenance_curve.csv', 'runs_table_curve.csv')):
            pools, diag = load_pools(root / folder, curve=mode == 'curve', strict=mode == 'curve')
            report['diagnostics'][mode] = diag
            report['source_hashes'].update(diag['source_hashes'])
            for file in (prov_file, runs_file, 'sweep_table.csv', 'sweep_switch.csv'):
                report['source_hashes'][str((root / file).resolve())] = sha(root / file)
            if not diag['ready']:
                raise Blocked(f'{mode}: missing/rejected/unproven cells or missing GIRO comparator; see diagnostics')
            prov = provenance(root / prov_file)
            report['diagnostics'][mode]['selection_recount'] = verify_selection_tables(pools, prov, root)
            report['diagnostics'][mode]['build_counts'] = run_counts(root / runs_file, mode == 'historical')
            if report['diagnostics'][mode]['build_counts']['recorded_runs'] == 0:
                raise Blocked(mode + ': empty generation run table')
            for inst, pool in pools.items():
                baseline, selected = select_pool(pool, inst, prov)
                baseline_dh = pool[baseline][0]['milp']['deadhead_kwh'] / KWH_PER_KM
                retention_base = pool[baseline][2]['milp']['exposure']
                for level in LEVELS:
                    plan, fixed = selected[level], pool[baseline][level]
                    row = pool[plan][level]
                    q, total = row['milp']['exposure'], row['charged_kwh']
                    rows.append(dict(physics=mode, inst=inst, level_pct=level, plan=plan, baseline_plan=baseline,
                        extra_empty_km=row['milp']['deadhead_kwh'] / KWH_PER_KM - baseline_dh,
                        surcharge_kwh=q, total_charged_kwh=total, literal_share_pct=100 * q / total,
                        fixed_literal_share_pct=100 * fixed['milp']['exposure'] / fixed['charged_kwh'],
                        fig15_retention_pct=100 * q / retention_base if level and retention_base >= 1 else '',
                        fig15_fixed_retention_pct=100 * fixed['milp']['exposure'] / retention_base if level and retention_base >= 1 else '',
                        fig15_retention_baseline_kwh=retention_base, fixed_sequence_optimal=True,
                        bill_usd=row['milp']['day_cost']))
        expected = {(m, i, l) for m in ('historical', 'curve') for i in INSTANCES for l in LEVELS}
        if {(r['physics'], r['inst'], r['level_pct']) for r in rows} != expected or len(rows) != len(expected):
            raise Blocked('Comparison does not contain the exact matched nine × fifteen × two grid')
        medians = []
        for mode in ('historical', 'curve'):
            for level in LEVELS:
                group = [r for r in rows if r['physics'] == mode and r['level_pct'] == level]
                retained = [r['fig15_retention_pct'] for r in group if r['fig15_retention_pct'] != '']
                medians.append(dict(physics=mode, level_pct=level, n_instances=len(group),
                    median_extra_empty_km=statistics.median(r['extra_empty_km'] for r in group),
                    median_literal_share_pct=statistics.median(r['literal_share_pct'] for r in group),
                    median_fig15_retention_pct=statistics.median(retained) if retained else '',
                    fig15_retention_n=len(retained)))
        csv_write(out / 'physics_comparison_instances.csv', rows)
        csv_write(out / 'physics_comparison_medians.csv', medians)
        differences = ' '.join(f"{name}: solver {labels[name]['solver_version']}; initialization {labels[name]['initialization']}; "
                               f"convergence {labels[name]['convergence']} "
                               f"Recorded pricing certificates: {report['diagnostics'][name]['build_counts']['pricing_certified']}"
                               f"/{report['diagnostics'][name]['build_counts']['recorded_runs']} source runs."
                               for name in ('historical', 'curve'))
        caption = ('Median across the same nine five-bus instances at every price level. Left: extra empty km relative to '
                   'each physics model\'s own flat-price baseline. Right: energy bought in surcharged charger-hours divided '
                   'by all energy charged in that selected schedule. Terminals use 240 kW in the historical runs and '
                   'the GIRO SOC curve in the new runs; the depot is 60 kW in both. All plotted fixed-sequence costs '
                   'are proved within native MILP tolerances. At 0%, charging times and exposure may vary across equally '
                   'optimal schedules. These are different finite routing pools, not a controlled '
                   'estimate of the effect of charging physics alone. ' + differences)
        (out / 'physics_comparison_caption.md').write_text(caption + '\n')
        if render:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(8, 3), constrained_layout=True)
            for mode, name, color in [('historical', 'Historical: terminal 240 kW', '#777777'),
                                      ('curve', 'GIRO charging curve', '#0072B2')]:
                group = [r for r in medians if r['physics'] == mode]
                axes[0].plot(LEVELS, [r['median_extra_empty_km'] for r in group], label=name, color=color, marker='.', lw=1.4)
                axes[1].plot(LEVELS, [r['median_literal_share_pct'] for r in group], label=name, color=color, marker='.', lw=1.4)
            axes[0].set_ylabel('Median extra empty km')
            axes[1].set_ylabel('Median share of total charged energy (%)')
            for ax in axes:
                ax.set_xlabel('Surcharge (%)')
                ax.grid(alpha=.2)
                ax.spines[['right', 'top']].set_visible(False)
            axes[0].legend(fontsize=7)
            fig.savefig(out / 'physics_comparison.pdf')
            fig.savefig(out / 'physics_comparison.png', dpi=180)
            plt.close(fig)
        for path, expected in report['source_hashes'].items():
            if sha(path) != expected:
                raise Blocked('Comparison source changed during read: ' + path)
        report.update(status='verified', rows=len(rows), median_rows=len(medians), labels=labels,
                      figures_panels=2, output_hashes={p.name: sha(p) for p in out.glob('physics_comparison*') if p.is_file()})
    except (Blocked, OSError, KeyError, ValueError) as exc:
        report['reasons'].append(str(exc))
    json_write(out / 'comparison_receipt.json', report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--historical-root', required=True)
    ap.add_argument('--curve-root', required=True, help='adapter products plus recounted sweep tables')
    ap.add_argument('--out', required=True)
    ap.add_argument('--metadata', required=True, help='explicit historical/curve solver, initialization, convergence labels')
    a = ap.parse_args(argv)
    report = compare(a.historical_root, a.curve_root, a.out, json_read(a.metadata))
    print(report['status'], '; '.join(report['reasons']))
    return 0 if report['status'] == 'verified' else 2


if __name__ == '__main__':
    sys.exit(main())
