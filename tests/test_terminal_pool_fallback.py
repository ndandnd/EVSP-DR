import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import run_terminal_pool_fallback as fb
from run_terminal_energy_cg import resolve_inputs, sha
from config import BUS_COST_KX


def col(trips, energy, charging_cost):
    return {'trips': list(trips), 'terminal_energy_kwh': energy, 'cost': BUS_COST_KX + charging_cost,
            'continuous_realized_cost': BUS_COST_KX + charging_cost}


class SyntheticPoolTests(unittest.TestCase):
    """Fresh pool integer infeasible at the fleet cap; the union is feasible."""
    trips = [0, 1, 2]
    target, cap = 20.0, 2
    fresh = [col([0, 1], 5, 1), col([2], 5, 1), col([0], 15, 1), col([1], 15, 1), col([2], 14, 3)]
    fixed = [col([0, 1], 12, 4), col([0, 1], 8, 2), col([2], 10, 2), col([2], 5, 1)]  # last == fresh[1]
    giro = {'duties': [dict(duty_id='A', trips=[0, 1]), dict(duty_id='B', trips=[2])]}

    def mip(self, records, d):
        return fb.two_stage_mip(records, self.trips, target=self.target, fleet_cap=self.cap,
                                mip_seconds=20, out=d, threads=1)

    def test_fresh_alone_infeasible_union_feasible(self):
        with tempfile.TemporaryDirectory() as d:
            fresh = [dict(r, pool_origin=fb.FRESH) for r in self.fresh]
            fleet, charging, selected = self.mip(fresh, d)
            self.assertEqual(fleet['status'], 3)
            self.assertIsNone(fleet['buses'])
            self.assertIsNone(charging)
            self.assertFalse(selected)
            records, index, stats = fb.union_pool(self.fresh, self.fixed, self.trips)
            fleet, charging, selected = self.mip(records, d)
        self.assertEqual(fleet['status'], 2)
        self.assertEqual(fleet['buses'], 2)
        self.assertEqual(charging['status'], 2)
        # cheapest feasible pair: fixed {0,1} 8 kWh (2) + fresh {2} 14 kWh (3) = 5 < fixed-only 6
        self.assertAlmostEqual(charging['cost'], 5)
        self.assertLessEqual(charging['cost'], 4 + 2)
        report = fb.origin_report(selected, fb.giro_sequences(self.giro))
        self.assertEqual(report['selected_origin_counts'],
                         {fb.FRESH: 1, fb.FIXED: 1, fb.BOTH: 0})
        self.assertEqual(report['n_selected_matching_giro_duty'], 2)  # fresh {2} is GIRO duty B
        self.assertTrue(report['all_selected_are_giro_sequences'])
        by_origin = {r['pool_origin']: r['giro_duty_id'] for r in report['selected_route_origins']}
        self.assertEqual(by_origin, {fb.FRESH: 'B', fb.FIXED: 'A'})

    def test_dedup_and_origin_tags(self):
        records, index, stats = fb.union_pool(self.fresh, self.fixed, self.trips)
        self.assertEqual(len(records), len(self.fresh) + len(self.fixed) - 1)
        self.assertEqual(stats['in_both'], 1)
        self.assertEqual(stats['only_fixed_duty_frontier'], 3)
        self.assertEqual(stats['only_fresh_cg'], 4)
        self.assertEqual(records[1]['pool_origin'], fb.BOTH)
        self.assertNotIn('pool_origin', self.fresh[1])  # inputs are not mutated
        # same trips and energy but a different cost is a different column (as in run().add)
        other = fb.union_pool([col([2], 5, 1)], [col([2], 5, 1.5)], self.trips)[0]
        self.assertEqual([r['pool_origin'] for r in other], [fb.FRESH, fb.FIXED])

    def test_rerouted_selection_is_reported(self):
        report = fb.origin_report([dict(col([0, 2], 1, 1), pool_origin=fb.FRESH),
                                   dict(col([1], 1, 1), pool_origin=fb.FRESH)],
                                  fb.giro_sequences(self.giro))
        self.assertEqual(report['n_selected_matching_giro_duty'], 0)
        self.assertFalse(report['all_selected_are_giro_sequences'])

    def test_rejects_bad_columns(self):
        with self.assertRaises(ValueError):
            fb.union_pool([col([0, 0], 1, 1)], [], self.trips)
        with self.assertRaises(ValueError):
            fb.union_pool([], [col([7], 1, 1)], self.trips)


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value))


class EndToEndSchemaTests(unittest.TestCase):
    """main() on a two-trip cell; its output feeds terminal_duplicate_cleanup.main()."""

    def setUp(self):
        from test_terminal_full_cg import network, enumerate_routes
        from test_event_pricer_network import two_trip_problem, prices
        from terminal_duplicate_cleanup import frontier
        self.problem, self.prices = two_trip_problem, prices
        net = network()
        self.phys = dict(battery_kwh=240, initial_kwh=240, charge_kw=240, reserve_kwh=0,
                         soc_step=30, time_step=30, shared_capacity=False, charge_start_fee=0,
                         coverage='cover')
        self.fixed = frontier(net, (0, 1))
        for r in self.fixed:
            r['duty_id'] = 'G1'
        self.target = max(r['terminal_energy_kwh'] for r in self.fixed)
        # fresh pool: every route of the graph except the high-energy {0,1} ones, so a
        # one-bus cover exists but misses the energy target (fleet stage infeasible)
        self.fresh = [r for r in enumerate_routes(net)
                      if len(r['trips']) == 1 or r['terminal_energy_kwh'] < self.target]
        self.assertTrue(any(len(r['trips']) == 2 for r in self.fresh))
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        data = root / 'data'
        data.mkdir()
        instance, tariff = data / 'inst.csv', root / 'tariff.csv'
        instance.write_text('synthetic\n')
        tariff.write_text('synthetic tariff\n')
        hashes = {str(p): sha(p) for p in (instance, tariff)}
        inputs = dict(data_dir=str(data), instance=str(instance), tariff=str(tariff))
        self.cg = root / 'results/cell/fresh_cg/job1_r0'
        (self.cg / 'out').mkdir(parents=True)
        (self.cg / 'out/columns.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.fresh))
        self.cg_summary = dict(cg_stop='pricing_certified', cg_pricing_certified=True,
                               terminal_target_kwh=self.target, fleet_cap=1, columns=len(self.fresh),
                               columns_sha256=sha(self.cg / 'out/columns.jsonl'),
                               weighted_full_graph_lp_lower_bound=BUS_COST_KX,
                               fleet_stage=dict(status=3, seconds=0.1, bound=None, buses=None),
                               input_hashes=hashes, inputs=inputs, physics=self.phys)
        write(self.cg / 'out/summary.json', self.cg_summary)
        write(self.cg / 'attempt.json', dict(state='finished', returncode=0, stage='fresh_cg',
                                             slurm_job_id='1', argv=['--mip-seconds', '20']))
        self.fx = root / 'results/cell/fixed_duty/job2_r0'
        chosen = [max(self.fixed, key=lambda r: r['terminal_energy_kwh'])]
        write(self.fx / 'out/frontier_routes.json', self.fixed)
        write(self.fx / 'out/selected_routes.json', chosen)
        write(self.fx / 'out/summary.json', dict(
            inputs=inputs, input_hashes=hashes, terminal_target_kwh=self.target, fleet_cap=1,
            charging_cost=chosen[0]['cost'] - BUS_COST_KX,
            duties=[dict(duty_id='G1', trips=[0, 1])]))
        write(self.fx / 'attempt.json', dict(
            state='finished', stage='fixed_duty', slurm_job_id='2',
            output_hashes={n: sha(self.fx / 'out' / n) for n in
                           ('frontier_routes.json', 'selected_routes.json', 'summary.json')}))
        self.root = root

    def tearDown(self):
        self.tmp.cleanup()

    def run_fallback(self, out):
        with mock.patch.object(fb, 'load_cell', lambda *a: (self.problem(), self.prices())):
            return fb.main(['--cg-attempt', str(self.cg), '--fixed-attempt', str(self.fx),
                            '--out', str(out), '--threads', '1'])

    def test_fallback_output_feeds_cleanup(self):
        out = self.root / 'results/cell/fresh_cg/job3_r0/out'
        self.assertEqual(self.run_fallback(out), 0)
        summary = json.loads((out / 'summary.json').read_text())
        selected = json.loads((out / 'selected_routes.json').read_text())
        self.assertTrue(summary['fallback'])
        self.assertEqual(summary['selection_state'], 'selected')
        self.assertEqual(summary['fleet_stage']['status'], 2)
        self.assertEqual(summary['selected_origin_counts'], {fb.FRESH: 0, fb.FIXED: 1, fb.BOTH: 0})
        self.assertEqual(summary['selected_giro_duty_ids'], ['G1'])
        self.assertTrue(summary['fixed_duty_solution_in_union'])
        self.assertEqual(summary['source_fresh_cg']['fleet_stage']['status'], 3)
        keys = {fb.column_key(r) for r in self.fresh + self.fixed}
        self.assertEqual(summary['pool']['union_after_dedup'], len(keys))
        self.assertGreater(summary['pool']['in_both'], 0)
        self.assertEqual(summary['columns_sha256'], sha(out / 'columns.jsonl'))
        self.assertEqual(summary['mip_seconds'], 20)
        self.assertEqual([r['pool_origin'] for r in selected], [fb.FIXED])
        # fields the fresh_cg-schema readers use
        for key in ('cg_stop', 'cg_pricing_certified', 'weighted_full_graph_lp_lower_bound',
                    'charging_stage', 'selected_terminal_kwh', 'selected_continuous_charging_cost'):
            self.assertIn(key, summary)
        self.assertEqual(resolve_inputs(summary), resolve_inputs(self.cg_summary))
        # the unchanged cleanup stage consumes the fallback output
        import terminal_duplicate_cleanup as cleanup
        from terminal_energy_pricer import TerminalEnergyNetwork

        def small_network(problem, prices, **kw):
            kw.update(soc_step=30, block_min=30, charge_kw=240)
            return TerminalEnergyNetwork(problem, prices, **{k: v for k, v in kw.items()
                                                             if k != 'strict_tariff_coverage'})
        clean_out = self.root / 'results/cell/cleanup/job4_r0/out'
        argv = ['x', '--source', str(out / 'summary.json'), '--source-sha256', sha(out / 'summary.json'),
                '--out', str(clean_out), '--seconds', '20', '--threads', '1']
        with mock.patch.object(cleanup, 'build_problem', lambda *a, **k: self.problem()), \
                mock.patch.object(cleanup, 'load_station_hourly_prices', lambda *a: self.prices()), \
                mock.patch.object(cleanup, 'TerminalEnergyNetwork', small_network), \
                mock.patch.object(sys, 'argv', argv):
            cleanup.main()
        cleaned = json.loads((clean_out / 'summary.json').read_text())
        self.assertTrue(cleaned['exact_once_verified'])
        self.assertEqual(cleaned['fleet'], 1)
        self.assertEqual(cleaned['duplicate_trip_count'], 0)

    def test_check_only_writes_nothing(self):
        out = self.root / 'check'
        with mock.patch.object(fb, 'load_cell', lambda *a: (self.problem(), self.prices())):
            code = fb.main(['--cg-attempt', str(self.cg), '--fixed-attempt', str(self.fx),
                            '--out', str(out), '--check-only'])
        self.assertEqual(code, 0)
        self.assertFalse(out.exists())

    def test_refuses_attempt_with_selection(self):
        write(self.cg / 'out/selected_routes.json', [])
        with self.assertRaises(ValueError):
            self.run_fallback(self.root / 'o')

    def test_accepts_explicit_no_selection_exit(self):
        write(self.cg / 'attempt.json', dict(state='failed', returncode=fb.NO_SELECTION_EXIT,
                                             stage='fresh_cg', argv=[]))
        write(self.cg / 'out/summary.json', dict(self.cg_summary, selection_state='no_selection'))
        meta, path, summary = fb.no_selection_source(self.cg)
        self.assertEqual(summary['selection_state'], 'no_selection')
        write(self.cg / 'attempt.json', dict(state='failed', returncode=1, stage='fresh_cg'))
        with self.assertRaises(ValueError):
            fb.no_selection_source(self.cg)

    def test_rejects_mismatched_fixed_duty_tariff(self):
        s = json.loads((self.fx / 'out/summary.json').read_text())
        s['inputs']['tariff'] = '/elsewhere.csv'
        write(self.fx / 'out/summary.json', s)
        meta = json.loads((self.fx / 'attempt.json').read_text())
        meta['output_hashes']['summary.json'] = sha(self.fx / 'out/summary.json')
        write(self.fx / 'attempt.json', meta)
        with self.assertRaises(RuntimeError):
            self.run_fallback(self.root / 'o')


class FreshCgExitTests(unittest.TestCase):
    """run_terminal_energy_cg.main exits NO_SELECTION_EXIT after saving the full summary."""

    def run_main(self, root, selected):
        import master_lp_gurobi
        import run_terminal_energy_cg as cg
        data = root / 'data'
        data.mkdir()
        for name in ('inst.csv', 'Ref_dict.csv', 'par_ref_dhd.csv'):
            (data / name).write_text(name)
        (root / 'tariff.csv').write_text('t')
        out = root / 'out'

        def fake_run(net, out_dir, **kw):
            Path(out_dir).mkdir(parents=True)
            if selected:
                (Path(out_dir) / 'selected_routes.json').write_text('[]')
            return dict(fleet_stage=dict(status=2 if selected else 3))
        argv = ['x', '--data-dir', str(data), '--csv', 'inst.csv', '--prices', str(root / 'tariff.csv'),
                '--out', str(out)]
        with mock.patch.object(master_lp_gurobi, 'gurobi_preflight', lambda: None), \
                mock.patch.object(cg, 'build_problem', lambda *a, **k: None), \
                mock.patch.object(cg, 'load_station_hourly_prices', lambda *a: None), \
                mock.patch.object(cg, 'TerminalEnergyNetwork', lambda *a, **k: None), \
                mock.patch.object(cg, 'run', fake_run), mock.patch.object(sys, 'argv', argv):
            cg.main()
        return json.loads((out / 'summary.json').read_text())

    def test_no_selection_exits_nonzero_with_full_summary(self):
        import run_terminal_energy_cg as cg
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit) as raised:
                self.run_main(Path(d), selected=False)
            self.assertEqual(raised.exception.code, cg.NO_SELECTION_EXIT)
            summary = json.loads((Path(d) / 'out/summary.json').read_text())
        self.assertEqual(summary['selection_state'], 'no_selection')
        for key in ('input_hashes', 'inputs', 'physics'):
            self.assertIn(key, summary)

    def test_selection_exits_zero(self):
        with tempfile.TemporaryDirectory() as d:
            summary = self.run_main(Path(d), selected=True)
        self.assertEqual(summary['selection_state'], 'selected')


if __name__ == '__main__':
    unittest.main()
