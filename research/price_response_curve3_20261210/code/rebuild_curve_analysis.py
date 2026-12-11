#!/usr/bin/env python3
"""Fail-closed rebuild of the footprint analysis, without solving or publishing.

Historical scripts are snapshotted ONLY into a required private work directory.
Raw data and private scripts are never copied into the public output directory.
The old all-instance 18-panel chart and constant-power Fig9 are not published.
Their replacements are individual two-panel charts and an independent SOC/hour
recount. Own-plan/whack-a-mole are explicitly deferred to their new campaigns.
"""
import argparse
from collections import defaultdict
import html
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from curve_analysis_core import (Blocked, DHD_SHA, INSTANCES, LEVELS, PLUGS, audit_schedule, authenticate_adapter_exports,
    close, csv_read, csv_write, json_read, json_write, load_pools, provenance, select_pool,
    sha, verify_selection_tables)
from compare_charging_physics import compare

LEGACY_RUN = ('paperfig_style.py', 'sweep_analysis.py', 'sweep_recount.py',
              'fig_fig15_response_curve.py', 'recount_fig15.py', 'pooling_effect.py', 'switch_robustness.py')
LEGACY_REVIEWED = LEGACY_RUN + ('fig_fig9_sweep.py', 'fig_instance_deepdive.py',
                              'runs_table.py', 'build_sweep_page.py', 'final_rerun.sh', 'recount_own_round2.py')


def within(path, root):
    path, root = Path(path).resolve(), Path(root).resolve()
    return path == root or root in path.parents


def require_adapter(root):
    return authenticate_adapter_exports(root)


def merge_hashes(target, source):
    for path, digest in source.items():
        if path in target and target[path] != digest:
            raise Blocked('Source changed between authenticated stages: ' + path)
        target[path] = digest


def native_input_hash(path, authenticated):
    """Support a local mirror only when the exact filename AND digest match."""
    digest = sha(path)
    recorded = {h for p, h in authenticated.items() if Path(p).name == Path(path).name}
    if not recorded or digest not in recorded:
        raise Blocked('Deepdive input/source differs from authenticated native inputs: ' + str(path))
    return digest


def private_stage(historical, adapter, parent):
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='curve-analysis-', dir=parent))
    code = stage / 'code'
    code.mkdir()
    patches = []
    for name in LEGACY_RUN:
        source = historical / 'code' / name
        text = source.read_text()
        text = text.replace('figs_paper_20261209', 'figs_curve_20261210')
        if name == 'sweep_analysis.py':
            replacements = {
                "converged=r.get('cg_stop') == 'pricing_certified'": "converged=r.get('converged') == '1'",
                "return list(run['in_pool']) + (['giro'] if run['returned_giro'] else [])":
                    "return sorted(set(run['in_pool']) | ({'giro'} if run['returned_giro'] else set()))",
                "run['finished'] and run['buses'] == 5 and bool(run_plans(run))":
                    "run['finished'] and bool(run_plans(run))",
                "if run['buses'] != 5:": "if run['buses'] != 5 and not run_plans(run):",
            }
            for old, new in replacements.items():
                if text.count(old) != 1:
                    raise Blocked('Historical analysis compatibility target changed: ' + old)
                text = text.replace(old, new)
            patches += ['analysis: convergence uses native proof flag; usable means a proved repaired five-bus pool plan, while source buses remain unchanged',
                        'analysis: deduplicate GIRO origin aliases in run-plan lists']
        if name == 'sweep_recount.py':
            replacements = {"x['cg_stop'] == 'pricing_certified'": "x['converged'] == '1'",
                            "usable = [x for x in five if": "usable = [x for x in fin if",
                            "'switch_text': f'{sw[0]}-{sw[1]} %' if sw else f'none up to {r[\"top\"]} %'":
                                "'switch_text': f'{sw[0]}-{sw[1]} %' if sw else f'no switch up to {r[\"top\"]} %'",
                            "'old_material_switch': f'{ro[\"msw\"][0]}-{ro[\"msw\"][1]} %' if ro['msw'] else f'none up to {ro[\"top\"]} %'":
                                "'old_material_switch': f'{ro[\"msw\"][0]}-{ro[\"msw\"][1]} %' if ro['msw'] else ''"}
            for old, new in replacements.items():
                if text.count(old) != 1:
                    raise Blocked('Historical recount compatibility target changed: ' + old)
                text = text.replace(old, new)
            patches.append('independent recount: convergence proof flag and repaired five-bus plan availability')
            patches.append('independent recount: correct two no-switch serialization strings; mathematical switch calculation unchanged')
        if name == 'pooling_effect.py':
            needle = " or r['base'] not in ('runs_fpdose', 'runs_fp')"
            if text.count(needle) != 1:
                raise Blocked('Historical pooling script changed; review the compatibility patch')
            text = text.replace(needle, '')
            needle = "        row = dict(inst=inst, build_level=L,"
            if text.count(needle) != 1:
                raise Blocked('Historical pooling row target changed')
            text = text.replace(needle, "        ids = sorted(set(ids))\n" + needle)
            patches.append('pooling_effect: include authenticated curve run base names; retain fpC/simple filters')
        (code / name).write_text(text)
    shutil.copytree(adapter / 'rows_sweep_curve', stage / 'rows_sweep_giro')
    # Explicit aliases are private; public artifacts retain their curve names.
    for src, dest in [('sweep_provenance_curve.csv', 'sweep_provenance.csv'), ('runs_table_curve.csv', 'runs_table.csv')]:
        shutil.copy2(adapter / src, stage / dest)
    return stage, patches


def execute(stage, python, script, args=(), sentinel=None):
    argv = [str(python), '-B', str(stage / 'code' / script), *map(str, args)]
    log = stage / (script + '.log')
    start = time.monotonic()
    with log.open('w') as stream:
        proc = subprocess.run(argv, cwd=stage, stdout=stream, stderr=subprocess.STDOUT,
                              env={**os.environ, 'PYTHONDONTWRITEBYTECODE': '1', 'MPLCONFIGDIR': str(stage / 'mpl')},
                              timeout=600)
    text = log.read_text()
    rec = dict(script=script, argv=argv, exit_code=proc.returncode, wall_seconds=time.monotonic() - start,
               log=str(log), log_sha256=sha(log), sentinel=sentinel)
    if proc.returncode or (sentinel and sentinel not in text) or 'SELF-CHECK MISMATCH' in text:
        raise Blocked(f'{script} failed or missing positive recount marker; private log: {log}\n' + text[-1500:])
    return rec


def audit_runs_pooling(stage, pools):
    """Independent native run/provenance integrity and per-run pooling arithmetic."""
    runs = csv_read(stage / 'runs_table.csv')
    relevant = [r for r in runs if r.get('inst') in pools and r.get('family') == 'fpC' and r.get('arm') == 'simple']
    if not relevant:
        raise Blocked('No authenticated footprint runs in the run table')
    keys = [(r.get('task_id') or r.get('task'), r['inst'], r['level_pct'], r['base'], r['arm']) for r in relevant]
    if len(keys) != len(set(keys)):
        raise Blocked('Duplicate native task/run rows')
    for r in relevant:
        certificate = r['cg_stop'] == 'pricing_certified' and r.get('cg_pricing_certified', '1') == '1'
        if r['converged'] not in ('0', '1') or (r['converged'] == '1') != certificate:
            raise Blocked('Convergence flag must mean recorded pricing certificate')
        if r['finished'] != '1':
            raise Blocked('Run table includes an unfinished footprint generation run')
        unknown = set(r['in_pool'].split()) - set(pools[r['inst']])
        if unknown:
            raise Blocked('Run table points at absent/incomplete plans: ' + str(sorted(unknown)))
    table = {(r['inst'], int(r['level_pct'])): r for r in csv_read(stage / 'sweep_table.csv')}
    expected = []
    for r in relevant:
        inst, level = r['inst'], int(r['level_pct'])
        ids = [p for p in r['in_pool'].split() if p in pools[inst]]
        if r['returned_giro'] == '1':
            ids.append('giro')
        ids = sorted(set(ids))
        item = dict(inst=inst, build_level=level, own_plans=len(ids), finished=r['finished'],
                    converged=r['converged'], buses=r['buses'])
        if ids:
            own = min(pools[inst][p][level]['milp']['day_cost'] for p in ids)
            selected = float(table[inst, level]['sel_bill'])
            item.update(own_bill=round(own, 4), pool_bill=round(selected, 4),
                        gap_pct=round(100 * (own - selected) / selected, 3),
                        own_is_cheapest=int(own - selected <= 1e-4 * (own + selected)))
        expected.append(item)
    actual = csv_read(stage / 'pooling_effect.csv')
    if len(actual) != len(expected):
        raise Blocked('Pooling recount row count differs')
    # The old script loops instances sorted then source runs in CSV order.
    expected.sort(key=lambda r: r['inst'])
    for e, a in zip(expected, actual):
        for k, v in e.items():
            if isinstance(v, (int, float)):
                close(float(a[k]), v, 'pooling ' + k, atol=.00001)
            elif a[k] != v:
                raise Blocked('Pooling metadata mismatch: ' + k)
        if 'own_bill' not in e and any(a.get(k) for k in ('own_bill', 'pool_bill', 'gap_pct')):
            raise Blocked('Pooling row fabricates a missing own-plan bill')
    return dict(status='verified', source_runs=len(relevant), pooled_comparisons=sum('own_bill' in r for r in expected),
                pricing_certified_runs=sum(r['converged'] == '1' for r in relevant),
                completed_without_pricing_certificate=sum(r['converged'] != '1' for r in relevant),
                provenance='Native adapter receipts; historical runs_table.py is intentionally not executed')


def deepdives(pools, prov, pr_root, data, wcp, stage, out, authenticated):
    """Replace the old constant-rate multi-panel figure with audited two-panel views."""
    if sha(data / 'par_ref_dhd.csv') != DHD_SHA:
        raise Blocked('Deepdive reference deadhead data hash differs from native judges')
    source_hashes = {str((data / name).resolve()): native_input_hash(data / name, authenticated)
                     for name in ('par_ref_dhd.csv', 'Ref_dict.csv')}
    for name in ('audit_giro_known_columns.py', 'expanded_path_realization.py'):
        source_hashes[str((wcp / name).resolve())] = native_input_hash(wcp / name, authenticated)
    sys.path.insert(0, str(wcp))
    ag = importlib.import_module('audit_giro_known_columns')
    ep = importlib.import_module('expanded_path_realization')
    if not within(ag.__file__, wcp) or not within(ep.__file__, wcp):
        raise Blocked('Graph rebuild imported a different WCP tree')
    records, hour_rows, diagnostics = [], [], []
    for module in list(sys.modules.values()):
        path = getattr(module, '__file__', None)
        if path and str(path).endswith('.py') and within(path, wcp):
            source_hashes[str(Path(path).resolve())] = native_input_hash(path, authenticated)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for inst in INSTANCES:
        baseline, selected = select_pool(pools[inst], inst, prov)
        picks = [('GIRO trips', 'giro'), ('Flat-best trips', baseline), ('Selected at +100%', selected[100])]
        instance = pr_root / 'instances' / (inst + '.csv')
        shape_path = pr_root / 'prices' / f'fpC-{inst}_100.shape.json'
        shape = json_read(shape_path)['shape']
        source_hashes[str(instance.resolve())] = native_input_hash(instance, authenticated)
        source_hashes[str(shape_path.resolve())] = native_input_hash(shape_path, authenticated)
        waits = {float(pools[inst][p][level]['physics']['max_trip2trip']) for _, p in picks for level in (0, 100)}
        if len(waits) != 1:
            raise Blocked('Mixed graph waiting limits in deepdive')
        problem = ag.build_problem(data, str(instance), max_trip2trip_min=waits.pop(), max_station_to_trip_wait_min=1560.)
        arcs = ep._arc_map(problem)
        by_label = {}
        for label, plan in picks:
            for level in (0, 100):
                row = pools[inst][plan][level]
                price_path = pr_root / 'prices' / (row['price_id'] + '.csv')
                source_hashes[str(price_path.resolve())] = native_input_hash(price_path, authenticated)
                if sha(price_path) != row['prices_sha256']:
                    raise Blocked('Deepdive native price file hash mismatch')
                result = audit_schedule(row, problem, arcs, shape)
                diagnostics.append(dict(inst=inst, plan=plan, role=label, level_pct=level, **result))
                records.append(dict(inst=inst, role=label, plan=plan, level_pct=level,
                                    **{k: result[k] for k in ('bill_usd', 'surcharge_kwh', 'charged_kwh', 'deadhead_km',
                                                            'terminal_kwh', 'energy_balance_residual_kwh', 'max_identity_residual')}))
                aggregate = defaultdict(lambda: [0., 0.])
                for part in result['hourly']:
                    v = aggregate[part['station'], part['hour']]
                    v[0] += part['kwh']; v[1] += part['surcharge_kwh']
                hour_rows.extend(dict(inst=inst, role=label, level_pct=level, station=s, hour=h,
                                      charged_kwh=v[0], surcharge_kwh=v[1]) for (s, h), v in sorted(aggregate.items()))
                if level == 100:
                    by_label[label] = aggregate
        fig, axes = plt.subplots(1, 2, figsize=(8, 3), constrained_layout=True)
        stations, colors = list(PLUGS), ['#777777', '#E69F00', '#0072B2']
        for j, ((label, _), color) in enumerate(zip(picks, colors)):
            agg = by_label[label]
            axes[0].bar([i + (j - 1) * .25 for i in range(len(stations))],
                        [sum(v[1] for (s, h), v in agg.items() if s == station) for station in stations],
                        width=.24, color=color, label=label)
            axes[1].plot(range(25), [sum(v[1] for (s, hh), v in agg.items() if hh == h) for h in range(25)],
                         color=color, label=label, lw=1.4)
        axes[0].set_xticks(range(len(stations)), stations, rotation=35)
        axes[0].set_ylabel('Energy in surcharged hours (kWh)')
        axes[1].set_xlabel('Clock hour')
        axes[1].set_ylabel('Energy in surcharged cells (kWh)')
        axes[1].legend(fontsize=7)
        for ax in axes:
            ax.spines[['right', 'top']].set_visible(False)
            ax.grid(axis='y', alpha=.2)
        name = 'deepdive_curve_' + inst
        fig.savefig(out / (name + '.pdf'))
        fig.savefig(out / (name + '.png'), dpi=180)
        plt.close(fig)
        cap = (f'{inst}, +100% footprint surcharge. The same three trip plans are charged under the GIRO curve: '
               'GIRO trips, the flat-best plan with trips fixed, and the selected plan at +100%. Left shows energy '
               'bought in surcharged hours by charger; right shows it by hour. Energy is integrated through SOC-band '
               'and hour boundaries from replayed arrival SOC. Bills in the accompanying table are USD. '
               'The differences describe these schedules; they are not a causal retiming/site/reassignment decomposition.')
        (out / (name + '_caption.md')).write_text(cap + '\n')
    # Detailed bus/session records stay private; only derived hourly totals are exported.
    json_write(stage / 'deepdive_independent_recount.json', diagnostics)
    csv_write(out / 'deepdive_curve_table.csv', records)
    csv_write(out / 'deepdive_curve_hourly.csv', hour_rows)
    return dict(status='verified', rows=len(records), source_hashes=source_hashes,
                private_audit=str(stage / 'deepdive_independent_recount.json'),
                private_audit_sha256=sha(stage / 'deepdive_independent_recount.json'),
                replaced='fig_fig9_sweep.py constant-power allocation and multi-panel rendering')


def build_page(out, figures, counts):
    caption = ('Five buses, GIRO charging curve, PARX 60 kW. Each displayed fixed-sequence cost is proved within '
               'native MILP tolerances and physically accepted; routing choices come from a finite saved pool. '
               'The selection materiality threshold is 1e-4 times the sum of bills, separate from the MILP gap. '
               'All money is USD. Own-plan and whack-a-mole results await the new campaigns and are not included.')
    blocks, appendix = [], []
    for name, plain in figures:
        dest = blocks if name in ('fig15_response_curve', 'physics_comparison', 'fig4s_switch_summary') else appendix
        dest.append(f'<figure><img src="{html.escape(name)}.png" alt="{html.escape(plain)}"><figcaption>{html.escape(plain)}</figcaption></figure>')
    head = ('<!doctype html><html lang="en"><meta charset="utf-8"><title>Footprint price response under the GIRO curve</title>'
            '<style>body{max-width:1000px;margin:2rem auto;font:16px/1.5 system-ui;color:#222}img{width:100%;height:auto}'
            'figure{margin:2rem 0;break-inside:avoid}figcaption{margin:.5rem 0}h1{font-size:25px}</style>')
    page = (head +
            '<h1>Footprint price response under the GIRO curve</h1><p>' + html.escape(caption) + '</p><p>'
            + html.escape(f"{counts['source_runs']} completed source runs; {counts['pricing_certified_runs']} recorded pricing certificates. "
                          'A fixed-sequence MILP proof and a pricing certificate are different claims.') + '</p>' + ''.join(blocks)
            + '<p><a href="sweep_results_curve_appendix.html">All nine instance charts and charging details</a></p></html>')
    (out / 'sweep_results_curve.html').write_text(page)
    (out / 'sweep_results_curve_appendix.html').write_text(head + '<h1>All nine instances</h1>' + ''.join(appendix) + '</html>')
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak
    styles = getSampleStyleSheet()
    story = [Paragraph('Footprint price response under the GIRO curve', styles['Title']),
             Paragraph(html.escape(caption), styles['BodyText']), Spacer(1, 12)]
    for name, plain in figures:
        from PIL import Image as PILImage
        with PILImage.open(out / (name + '.png')) as im:
            w, h = im.size
        width = 490
        height = min(400, width * h / w)
        width = height * w / h
        story += [Image(str(out / (name + '.png')), width=width, height=height),
                  Paragraph(html.escape(plain), styles['BodyText']), PageBreak()]
    SimpleDocTemplate(str(out / 'sweep_results_curve.pdf'), pagesize=A4, leftMargin=40, rightMargin=40,
                      topMargin=35, bottomMargin=35).build(story)


def render_pdf(pdf, preview):
    """Rasterize every PDF page, using Poppler or PyMuPDF; reject blank pages."""
    preview.mkdir(parents=True, exist_ok=True)
    renderer = shutil.which('pdftoppm')
    if renderer:
        subprocess.run([renderer, '-r', '65', '-png', str(pdf), str(preview / 'page')], check=True, timeout=180)
        engine = 'pdftoppm'
    else:
        try:
            try:
                import pymupdf as fitz
            except ImportError:
                import fitz
        except ImportError as exc:
            raise Blocked('PDF render verification needs pdftoppm or PyMuPDF') from exc
        with fitz.open(pdf) as document:
            for index, page in enumerate(document):
                page.get_pixmap(dpi=65).save(preview / f'page-{index + 1:03d}.png')
        engine = 'PyMuPDF'
    previews = sorted(preview.glob('page-*.png'))
    if not previews:
        raise Blocked('PDF rendering produced no pages')
    from PIL import Image, ImageChops
    for path in previews:
        with Image.open(path) as source:
            rgb = source.convert('RGB')
            if ImageChops.difference(rgb, Image.new('RGB', rgb.size, 'white')).getbbox() is None:
                raise Blocked('PDF rendering has a blank page: ' + path.name)
    return dict(status='rendered', renderer=engine, pages=len(previews), private_previews=str(preview),
                visual_review='Pending human/assistant inspection of rendered pages before external publication')


def rebuild(a):
    out, adapter, historical = Path(a.out), Path(a.adapter_root), Path(a.historical_root)
    private = Path(a.private_dir)
    if within(out, adapter) or within(adapter, out):
        raise Blocked('Output directory must be separate from adapter inputs')
    if within(historical, out) or within(out, historical):
        raise Blocked('New outputs must be outside the historical root')
    if within(private, out) or within(out, private):
        raise Blocked('Private staging must be separate from public outputs')
    out.mkdir(parents=True, exist_ok=True)
    report = dict(schema='curve-analysis-pipeline-v1', status='running', started_unix=time.time(),
                  reasons=[], stages=[], source_hashes={}, output_hashes={},
                  deferred=['new own-plan campaign', 'new whack-a-mole rounds', 'larger/from-scratch cases'],
                  scope='nine five-bus footprint instances, all 15 levels; no solves performed')
    receipt = out / 'pipeline_receipt.json'
    existing = [p for p in out.iterdir() if p.name != 'rebuild_history']
    archive = None
    if existing:
        if not receipt.exists() or json_read(receipt).get('schema') != report['schema']:
            raise Blocked('Refusing to overwrite an output folder not owned by this rebuild')
        archive = out / 'rebuild_history' / str(time.time_ns())
        archive.mkdir(parents=True)
        shutil.copy2(receipt, archive / receipt.name)
    # Revoke the previous readiness claim before replacing any output.
    json_write(receipt, report)
    if archive:
        for path in existing:
            if path != receipt:
                shutil.move(str(path), str(archive / path.name))
    try:
        adapter_report = require_adapter(adapter)
        report['adapter_report_sha256'] = sha(adapter / 'adapter_report.json')
        report['adapter_report_path'] = str((adapter / 'adapter_report.json').resolve())
        pools, diag = load_pools(adapter / 'rows_sweep_curve', curve=True, strict=True)
        report['independent_grid_audit'] = diag
        if not diag['ready']:
            raise Blocked('Independent accepted/proven five-bus grid audit failed')
        merge_hashes(report['source_hashes'], diag['source_hashes'])
        merge_hashes(report['source_hashes'], adapter_report.get('source_hashes', {}))
        for name in ('rebuild_curve_analysis.py', 'curve_analysis_core.py', 'compare_charging_physics.py'):
            path = Path(__file__).resolve().parent / name
            report['source_hashes'][str(path)] = sha(path)
        exported_count = sum(len(p) * len(LEVELS) for p in pools.values())
        if adapter_report.get('accepted_rows_exported') != exported_count:
            raise Blocked('Independent accepted/proven row count differs from adapter report')
        for inst, plans in pools.items():
            eligible = adapter_report.get('instances', {}).get(inst, {}).get('eligible_plans', [])
            if set(eligible) != set(plans):
                raise Blocked('Independent complete-plan inventory differs from adapter: ' + inst)
        report['common_proof_counts'] = dict(instances=len(pools), price_levels=len(LEVELS),
            five_bus_plans=sum(map(len, pools.values())), accepted_and_optimal_cells=exported_count,
            incomplete_or_timed_cells=0, proof_scope='fixed-sequence finite-pool costing only')
        for name in ('sweep_provenance_curve.csv', 'runs_table_curve.csv', 'adapter_report.json'):
            report['source_hashes'][str((adapter / name).resolve())] = sha(adapter / name)
        for name in LEGACY_REVIEWED:
            report['source_hashes'][str((historical / 'code' / name).resolve())] = sha(historical / 'code' / name)
        stage, patches = private_stage(historical, adapter, private)
        report['private_stage'] = str(stage)
        report['compatibility_patches'] = patches + ['figure folder changed inside private copies only']
        report['private_code_hashes'] = {p.name: sha(p) for p in (stage / 'code').glob('*')}
        base_args = ['--rows', stage / 'rows_sweep_giro', '--provenance', stage / 'sweep_provenance.csv',
                     '--runs-table', stage / 'runs_table.csv']
        report['stages'].append(execute(stage, a.python, 'sweep_analysis.py', base_args))
        report['stages'].append(execute(stage, a.python, 'sweep_recount.py', [*base_args, '--tables', stage], 'RECOUNT OK'))
        report['stages'].append(execute(stage, a.python, 'fig_fig15_response_curve.py'))
        report['stages'].append(execute(stage, a.python, 'recount_fig15.py', [*base_args, '--tables', stage], 'RECOUNT15 OK'))
        report['stages'].append(execute(stage, a.python, 'pooling_effect.py'))
        report['stages'].append(execute(stage, a.python, 'switch_robustness.py', sentinel='SELF-CHECK OK'))
        prov = provenance(stage / 'sweep_provenance.csv')
        report['independent_selection_recount'] = verify_selection_tables(pools, prov, stage)
        report['runs_and_pooling_recount'] = audit_runs_pooling(stage, pools)
        report['deepdive'] = deepdives(pools, prov, Path(a.pr_root), Path(a.data), Path(a.wcp_src), stage, out,
                                     adapter_report.get('source_hashes', {}))
        merge_hashes(report['source_hashes'], report['deepdive']['source_hashes'])
        for name in ('sweep_table.csv', 'sweep_switch.csv', 'response_curve_table.csv', 'sweep_checks.txt',
                     'pooling_effect.csv', 'pooling_effect.txt', 'switch_robustness.csv'):
            shutil.copy2(stage / name, out / name)
        for name in ('sweep_provenance_curve.csv', 'runs_table_curve.csv'):
            shutil.copy2(adapter / name, out / name)
        # Comparison uses adapter inputs with the new recounted tables in a private view.
        comparison_root = stage / 'comparison_input'
        comparison_root.mkdir()
        (comparison_root / 'rows_sweep_curve').symlink_to((adapter / 'rows_sweep_curve').resolve(), target_is_directory=True)
        for name in ('sweep_provenance_curve.csv', 'runs_table_curve.csv', 'provenance_origins_curve.jsonl', 'adapter_report.json'):
            shutil.copy2(adapter / name, comparison_root / name)
        for name in ('sweep_table.csv', 'sweep_switch.csv'):
            shutil.copy2(stage / name, comparison_root / name)
        report['comparison'] = compare(historical, comparison_root, out, json_read(a.comparison_metadata))
        report['source_hashes'][str(Path(a.comparison_metadata).resolve())] = sha(a.comparison_metadata)
        if report['comparison']['status'] != 'verified':
            raise Blocked('Matched physics comparison blocked: ' + '; '.join(report['comparison']['reasons']))
        figs = stage / 'figs_curve_20261210'
        figures = []
        for name in ['fig15_response_curve', 'fig4s_switch_summary'] + ['fig4s_sweep_' + i for i in INSTANCES]:
            if not (figs / (name + '.png')).exists():
                raise Blocked('Missing expected figure ' + name)
            for suffix in ('.png', '.pdf', '_data.csv'):
                if (figs / (name + suffix)).exists():
                    shutil.copy2(figs / (name + suffix), out / (name + suffix))
            if name == 'fig15_response_curve':
                plain = ('Retained exposure and extra empty km across the 15 surcharge levels. The exposure denominator is '
                         'the flat-best trip plan charged at +2%, for instances with at least 1 kWh there. '
                         'This is the original Figure 15 ratio, not a share of total charged energy. '
                         'Orange keeps that trip plan; blue selects from the complete proven pool. Grid points are equally spaced.')
            elif name == 'fig4s_switch_summary':
                plain = ('First tested surcharge interval where another plan materially beats the flat-price baseline. '
                         'Coarse grid brackets and finite routing pools do not establish a global switching threshold.')
            else:
                plain = (name.removeprefix('fig4s_sweep_') + ': energy bought in surcharged cells and extra empty km relative '
                         'to its flat-price baseline. Charging is reoptimized at each level; the blue series may change trip assignments.')
            (out / (name + '_caption.md')).write_text(plain + '\n')
            figures.append((name, plain))
        figures.insert(1, ('physics_comparison', (out / 'physics_comparison_caption.md').read_text().strip()))
        for inst in INSTANCES:
            name = 'deepdive_curve_' + inst
            figures.append((name, (out / (name + '_caption.md')).read_text().strip()))
        build_page(out, figures, report['runs_and_pooling_recount'])
        preview = stage / 'pdf_preview'
        report['pdf_render'] = render_pdf(out / 'sweep_results_curve.pdf', preview)
        # No implicit publication. The scientific readiness gate can be consumed by
        # later mask construction; external publication still needs visual review.
        # Reject inputs modified while analysis was running, including the
        # adapter commit point. A receipt never authenticates a mixed snapshot.
        for path, expected in report['source_hashes'].items():
            if sha(path) != expected:
                raise Blocked('Analysis input changed during rebuild: ' + path)
        report.update(status='verified', finished_unix=time.time(), figures=len(figures), max_panels_per_figure=2,
                      adapter_publication_ready=adapter_report['publication_ready'],
                      external_publication_ready=False)
    except (Blocked, OSError, ValueError, KeyError, ImportError, subprocess.SubprocessError) as exc:
        report.update(status='blocked', finished_unix=time.time())
        report['reasons'].append(str(exc))
        if 'deepdive' not in report:
            report['deepdive'] = dict(status='blocked', reason='Pipeline prerequisites incomplete or exact curve audit unavailable')
    report['output_hashes'] = {p.name: sha(p) for p in out.iterdir() if p.is_file() and p.name != receipt.name}
    json_write(receipt, report)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('adapter-root', 'historical-root', 'private-dir', 'out', 'pr-root', 'data', 'wcp-src', 'comparison-metadata'):
        ap.add_argument('--' + name, required=True)
    ap.add_argument('--python', default=sys.executable)
    a = ap.parse_args(argv)
    try:
        report = rebuild(a)
    except Blocked as exc:
        print('blocked:', exc)
        return 2
    print(report['status'], '; '.join(report['reasons']))
    return 0 if report['status'] == 'verified' else 2


if __name__ == '__main__':
    sys.exit(main())
