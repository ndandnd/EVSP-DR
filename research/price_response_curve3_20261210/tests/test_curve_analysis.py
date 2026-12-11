"""Analytic, failure-gate and selection tests; no optimizer or private data needed."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import curve_analysis_core as C
import compare_charging_physics as compare
import rebuild_curve_analysis as rebuild


def toy_row(level=100, *, plan='giro'):
    # Each bus consumes 204 kWh on one served trip, then charges 10 kWh
    # entirely in the 10–20% SOC band at 357 kW. Ten-minute spacing leaves
    # ample room on the single 2190L plug. End SOC 46 kWh is deliberate.
    phys = dict(battery_kwh=240., depot_kw=60., start_full=True, charge_curve='giro',
                curve_kw=list(C.KW), curve_kw_3127L=list(C.KW_3127), max_trip2trip=57.)
    schedule = []
    for i in range(5):
        st = 60. + 10 * i
        schedule.append(dict(trips=[i], route_nodes=['PARX_0', i, '2190L_0', 'PARX_0'],
            charging_stops=dict(stations=['2190L_0'], cst=[st], cet=[st + 600 / 357], kwh=[10.])))
    theta = level / 100
    return dict(v=7, inst='C_c2_k05', buses=5, accepted=True, price_id=f'fpC-C_c2_k05_{level:03d}',
        theta=theta, fee=0., dh_scale=1., trip_scale=1., night='none', reserve=36.,
        replay_valid=True, exact_once=True, day_matches_model=True, plug_overload_minutes=0.,
        charged_kwh=50., terminal_kwh=230., consumption_kwh=1020., station_kwh={'2190L': 50.},
        total_cost=C.BASE_USD * (50 + theta * 50), physics=phys, schedule=schedule,
        milp=dict(optimal=True, day_cost=C.BASE_USD * (50 + theta * 50), exposure=50., deadhead_kwh=0.))


def toy_graph():
    p = SimpleNamespace(trip_energy={i: 204. for i in range(5)},
                        start_min={i: 0. for i in range(5)}, end_min={i: 50. for i in range(5)})
    arcs = {('PARX_0', i): (0., 0.) for i in range(5)}
    arcs.update({(i, '2190L_0'): (0., 0.) for i in range(5)})
    arcs['2190L_0', 'PARX_0'] = (0., 0.)
    shape = {s: [0.] * 25 for s in C.PLUGS}
    shape['2190L'][1] = 1.
    return p, arcs, shape


class CurveAccountingTests(unittest.TestCase):
    def test_soc_band_and_clock_hour_manual_integral(self):
        p = toy_row()['physics']
        parts = C.session_segments(180., 60., 55., '2190L', p)
        # 180->192 at270,192->216 at150,216->240 at120.
        self.assertAlmostEqual(parts[-1][1], 55 + 12 / 4.5 + 24 / 2.5 + 24 / 2)
        before = sum(q for a, b, h, q in parts if h == 0)
        self.assertAlmostEqual(before, 12 + (5 - 12 / 4.5) * 2.5)
        self.assertAlmostEqual(sum(x[3] for x in parts), 60.)
        self.assertNotAlmostEqual(before, 5 * 240 / 60)

    def test_3127_separate_band_and_depot60(self):
        p = toy_row()['physics']
        self.assertAlmostEqual(C.session_segments(180., 12., 0., '3127L', p)[-1][1], 720 / 271)
        parts = C.session_segments(180., 60., 55., 'PARX', p)
        self.assertAlmostEqual(parts[-1][1], 115.)
        self.assertAlmostEqual(sum(q for a, b, h, q in parts if h == 0), 5.)

    def test_positive_independent_five_bus_energy_bill(self):
        row = toy_row()
        result = C.audit_schedule(row, *toy_graph())
        self.assertEqual(result['status'], 'verified')
        self.assertAlmostEqual(result['charged_kwh'], 50.)
        self.assertAlmostEqual(result['bill_usd'], 9.92)
        self.assertAlmostEqual(result['terminal_kwh'], 230.)
        self.assertAlmostEqual(result['energy_balance_residual_kwh'], 0.)

    def test_joint_capacity_violation_rejected(self):
        row = toy_row()
        row['schedule'][1]['charging_stops'] = deepcopy(row['schedule'][0]['charging_stops'])
        with self.assertRaisesRegex(C.Blocked, 'plug-overload'):
            C.audit_schedule(row, *toy_graph())

    def test_constant240_duration_cannot_pass_curve_recount(self):
        row = toy_row()
        row['schedule'][0]['charging_stops']['cet'][0] = 62.5
        with self.assertRaisesRegex(C.Blocked, 'curve session end'):
            C.audit_schedule(row, *toy_graph())

    def test_wrong_terminal_energy_rejected(self):
        row = toy_row()
        row['terminal_kwh'] += 1
        with self.assertRaisesRegex(C.Blocked, 'terminal_kwh'):
            C.audit_schedule(row, *toy_graph())

    def test_metadata_trip_divergence_rejected(self):
        row = toy_row()
        row['schedule'][0]['trips'] = [90]
        with self.assertRaisesRegex(C.Blocked, 'metadata differs'):
            C.valid_row(row, row['inst'], curve=True)


class PoolGateTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def write_pool(self, levels=C.LEVELS):
        path = self.root / 'rows' / 'C_c2_k05' / 'giro.jsonl'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(toy_row(l)) + '\n' for l in levels))
        return path

    def test_full_grid_positive(self):
        self.write_pool()
        pools, diag = C.load_pools(self.root / 'rows', curve=True, instances=['C_c2_k05'], strict=True)
        self.assertTrue(diag['ready'])
        self.assertEqual(diag['complete_cells'], 15)

    def test_missing_timed_cell_cannot_shrink_grid(self):
        self.write_pool(C.LEVELS[:-1])
        _, diag = C.load_pools(self.root / 'rows', curve=True, instances=['C_c2_k05'], strict=True)
        self.assertFalse(diag['ready'])
        self.assertIn(200, diag['issues'][0]['missing_levels'])

    def test_incumbent_is_not_proven(self):
        path = self.write_pool()
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        rows[-1]['milp']['optimal'] = False
        path.write_text(''.join(json.dumps(x) + '\n' for x in rows))
        _, diag = C.load_pools(self.root / 'rows', curve=True, instances=['C_c2_k05'], strict=True)
        self.assertFalse(diag['ready'])

    def test_baseline_tie_and_stable_selection(self):
        pool = {p: {l: toy_row(l) for l in C.LEVELS} for p in ('giro', 'other')}
        # Generic selection values intentionally independent from physical fixture.
        for l in C.LEVELS:
            pool['giro'][l]['milp']['day_cost'] = 100 + l
            pool['other'][l]['milp']['day_cost'] = 100.01 + .1 * l
        baseline, selected = C.select_pool(pool, 'C_c2_k05', {('C_c2_k05', 'other'): '100'})
        self.assertEqual(baseline, 'other')  # flat-tied, then cheaper at +2%.
        self.assertEqual(set(selected.values()), {'other'})
        for l in C.LEVELS:
            pool['other'][l]['milp']['day_cost'] = pool['giro'][l]['milp']['day_cost'] - .001
        baseline, selected = C.select_pool(pool, 'C_c2_k05', {})
        self.assertEqual(baseline, 'other')

    def test_adapter_not_ready_creates_blocked_receipt(self):
        adapter = self.root / 'adapter'; adapter.mkdir()
        C.json_write(adapter / 'adapter_report.json', {'publication_ready': False})
        args = argparse.Namespace(out=self.root / 'out', adapter_root=adapter, historical_root=self.root / 'old',
            private_dir=self.root / 'private', pr_root=self.root / 'pr', data=self.root / 'data',
            wcp_src=self.root / 'src', comparison_metadata=self.root / 'meta.json', python=sys.executable)
        report = rebuild.rebuild(args)
        self.assertEqual(report['status'], 'blocked')
        self.assertFalse((args.out / 'sweep_results_curve.html').exists())
        self.assertEqual(C.json_read(args.out / 'pipeline_receipt.json')['status'], 'blocked')

    def test_historical_output_is_protected(self):
        args = argparse.Namespace(out=self.root / 'old' / 'figs', adapter_root=self.root / 'adapter',
                                  historical_root=self.root / 'old', private_dir=self.root / 'private')
        with self.assertRaisesRegex(C.Blocked, 'outside the historical'):
            rebuild.rebuild(args)

    def test_comparison_requires_solver_init_convergence_labels(self):
        with self.assertRaises(C.Blocked):
            compare.labels_checked({'historical': {}, 'curve': {}})

    def test_standalone_comparison_rejects_unready_adapter(self):
        curve = self.root / 'curve'; curve.mkdir()
        C.json_write(curve / 'adapter_report.json', {'publication_ready': False})
        labels = {name: dict(solver_version='fixture', initialization='fixture', convergence='fixture')
                  for name in ('historical', 'curve')}
        report = compare.compare(self.root / 'old', curve, self.root / 'out', labels, render=False)
        self.assertEqual(report['status'], 'blocked')
        self.assertIn('not publication_ready', report['reasons'][0])
        self.assertFalse((self.root / 'out' / 'physics_comparison_instances.csv').exists())

    def test_deepdive_native_input_mismatch_and_hash_overwrite_rejected(self):
        path = self.root / 'Ref_dict.csv'
        path.write_text('changed')
        with self.assertRaisesRegex(C.Blocked, 'authenticated native'):
            rebuild.native_input_hash(path, {'/native/Ref_dict.csv': '0' * 64})
        self.assertEqual(rebuild.native_input_hash(path, {'/native/Ref_dict.csv': C.sha(path)}), C.sha(path))
        with self.assertRaisesRegex(C.Blocked, 'changed between'):
            rebuild.merge_hashes({'/native/ref': 'a'}, {'/native/ref': 'b'})

    def test_explicit_rejected_cell_cannot_be_plotted(self):
        path = self.write_pool()
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        rows[-1]['accepted'] = False
        path.write_text(''.join(json.dumps(x) + '\n' for x in rows))
        _, diag = C.load_pools(self.root / 'rows', curve=True, instances=['C_c2_k05'], strict=True)
        self.assertFalse(diag['ready'])

    @unittest.skipUnless(os.environ.get('LEGACY_ANALYSIS_ROOT'), 'Set LEGACY_ANALYSIS_ROOT for private legacy compatibility integration')
    def test_full_nine_giro_only_null_result_legacy_chain(self):
        """A genuine null result is not treated as incomplete coverage."""
        adapter = self.root / 'adapter'
        run_rows, prov_rows = [], []
        for inst in C.INSTANCES:
            path = adapter / 'rows_sweep_curve' / inst / 'giro.jsonl'
            path.parent.mkdir(parents=True)
            rows = []
            for level in C.LEVELS:
                row = toy_row(level)
                row.update(inst=inst, price_id=f'fpC-{inst}_{level:03d}', sequences_key='fixture', source='synthetic fixture',
                           blocks='giro')
                row['milp']['charged_kwh_model'] = row['charged_kwh']
                rows.append(row)
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            prov_rows.append(dict(inst=inst, set='giro', build_pct='', source='GIRO'))
            run_rows.append(dict(base='runs_curve_fixture', inst=inst, family='fpC', level_pct=0, arm='simple',
                finished=1, cg_stop='pricing_certified', converged=1, cg_pricing_certified=1, buses=6,
                selection_state='repaired_to_five', plan_ids='giro', in_pool='giro', returned_giro=1, task_id=inst))
        C.csv_write(adapter / 'sweep_provenance_curve.csv', prov_rows)
        C.csv_write(adapter / 'runs_table_curve.csv', run_rows)
        stage, patches = rebuild.private_stage(Path(os.environ['LEGACY_ANALYSIS_ROOT']), adapter, self.root / 'private')
        args = ['--rows', stage / 'rows_sweep_giro', '--provenance', stage / 'sweep_provenance.csv', '--runs-table', stage / 'runs_table.csv']
        rebuild.execute(stage, sys.executable, 'sweep_analysis.py', args)
        rebuild.execute(stage, sys.executable, 'sweep_recount.py', [*args, '--tables', stage], 'RECOUNT OK')
        rebuild.execute(stage, sys.executable, 'fig_fig15_response_curve.py')
        rebuild.execute(stage, sys.executable, 'recount_fig15.py', [*args, '--tables', stage], 'RECOUNT15 OK')
        rebuild.execute(stage, sys.executable, 'pooling_effect.py')
        rebuild.execute(stage, sys.executable, 'switch_robustness.py', sentinel='SELF-CHECK OK')
        pools, diag = C.load_pools(adapter / 'rows_sweep_curve', curve=True, strict=True)
        self.assertTrue(diag['ready'])
        C.verify_selection_tables(pools, C.provenance(adapter / 'sweep_provenance_curve.csv'), stage)
        counts = rebuild.audit_runs_pooling(stage, pools)
        self.assertEqual(counts['pooled_comparisons'], 9)
        self.assertTrue(all(not r['switch_beaten_pct'] for r in C.csv_read(stage / 'sweep_switch.csv')))
        self.assertTrue((stage / 'figs_curve_20261210' / 'fig15_response_curve.pdf').exists())


if __name__ == '__main__':
    unittest.main()
