"""Deterministic ownership tests plus real gap-option/v7 integration when PR_WCP is set.

Run: PR_WCP=/path/to/cover-partition/src python3 -B tests/test_repair_trip_sequences.py
Uses this release's local curve3 solver and v7 judge; one tiny local charging MILP.
"""
import copy
import importlib.util
import os
import sys
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from repair_trip_sequences import canonical_plan_id, enumerate_repairs, materialize_records


class OwnershipTests(unittest.TestCase):
    def test_exhaustive_choices_and_order(self):
        source = [dict(trips=[1, 2, 3]), dict(trips=[2, 3, 4])]
        result = enumerate_repairs(source, [1, 2, 3, 4])
        self.assertTrue(result['report']['exhaustive'])
        self.assertEqual(result['report']['assignment_product'], 4)
        self.assertEqual(len(result['variants']), 4)
        self.assertEqual({tuple(tuple(s) for s in v['sequences']) for v in result['variants']},
                         {((1, 2, 3), (4,)), ((1, 2), (3, 4)), ((1, 3), (2, 4)), ((1,), (2, 3, 4))})
        for variant in result['variants']:
            self.assertEqual(Counter(t for s in variant['sequences'] for t in s), Counter([1, 2, 3, 4]))
            self.assertEqual(len(variant['plan_id']), 64)
            for trip, owner in variant['ownership'].items():
                self.assertIn(trip, source[owner]['trips'])

    def test_source_unmutated_and_no_stale_charging_copied(self):
        source = [dict(trips=[1, 2], charging_stops={'kwh': [999]}, route_nodes=['D', 1, 2, 'D']),
                  dict(trips=[2, 3], cost=123, terminal_energy_kwh=240)]
        before = copy.deepcopy(source)
        result = enumerate_repairs(source, [1, 2, 3])
        self.assertEqual(source, before)
        self.assertNotIn('charging_stops', result['variants'][0])
        result['variants'][0]['sequences'][0].append(999)
        self.assertEqual(source, before)

    def test_deadhead_occurrences_removed_not_eligible(self):
        result = enumerate_repairs([dict(trips=[1, 2], deadhead_trips=[2]), dict(trips=[2, 3])], [1, 2, 3])
        self.assertEqual(result['variants'][0]['sequences'], [[1], [2, 3]])
        self.assertEqual(result['variants'][0]['ownership'][2], 1)
        self.assertEqual(result['report']['existing_deadhead_removed'], [[2], []])
        self.assertEqual(result['report']['existing_deadhead_occurrences_removed'], 1)
        with self.assertRaisesRegex(ValueError, 'missing passenger service'):
            enumerate_repairs([dict(trips=[1, 2], deadhead_trips=[2])], [1, 2])

    def test_empty_buses_dropped_and_equivalent_plans_deduplicated(self):
        result = enumerate_repairs([dict(trips=[1]), dict(trips=[1]), dict(trips=[])], [1])
        self.assertEqual(len(result['variants']), 1)
        variant = result['variants'][0]
        self.assertEqual(variant['fleet'], 1)
        self.assertEqual(variant['empty_route_indices'], [1, 2])
        self.assertEqual(variant['source_route_indices'], [0])
        self.assertEqual(variant['equivalent_assignments'], 2)
        self.assertEqual(result['report']['input_fleet'], 3)

    def test_canonical_id_ignores_bus_labels_but_keeps_trip_order_and_type(self):
        self.assertEqual(canonical_plan_id([[1, 2], [3]]), canonical_plan_id([[3], [], [1, 2]]))
        self.assertNotEqual(canonical_plan_id([[1, 2], [3]]), canonical_plan_id([[2, 1], [3]]))
        self.assertNotEqual(canonical_plan_id([[1]]), canonical_plan_id([['1']]))
        a = [dict(trips=[1, 2]), dict(trips=[2, 3])]
        self.assertEqual({v['plan_id'] for v in enumerate_repairs(a, [1, 2, 3])['variants']},
                         {v['plan_id'] for v in enumerate_repairs(list(reversed(a)), [3, 2, 1])['variants']})

    def test_bounded_search_is_deterministic_and_never_an_infeasibility_proof(self):
        source = [dict(trips=list(range(12))), dict(trips=list(range(12)))]
        a = enumerate_repairs(source, list(range(12)), max_variants=8)
        b = enumerate_repairs(source, set(range(12)), max_variants=8)
        self.assertEqual(a, b)
        report = a['report']
        self.assertEqual(report['assignment_product'], 4096)
        self.assertEqual(report['assignments_evaluated'], 8)
        self.assertLessEqual(len(a['variants']), 8)
        self.assertFalse(report['exhaustive'])
        self.assertFalse(report['infeasibility_proven'])
        self.assertFalse(report['energy_feasibility_checked'])
        self.assertFalse(report['dispatch_validated'])
        self.assertEqual(report['search_mode'], 'bounded_ownership_heuristics')
        self.assertTrue({'first_owner', 'last_owner', 'balanced_load'} <= set(report['strategies']))
        for variant in a['variants']:
            self.assertEqual(Counter(t for s in variant['sequences'] for t in s), Counter(range(12)))
            self.assertLessEqual(variant['fleet'], len(source))
        self.assertEqual(enumerate_repairs(source, list(range(12)), 1)['report']['assignments_evaluated'], 1)

    def test_exact_threshold_enumerates_all_assignments(self):
        source = [dict(trips=[1, 2]), dict(trips=[2, 3])]
        self.assertTrue(enumerate_repairs(source, [1, 2, 3], 2)['report']['exhaustive'])
        self.assertFalse(enumerate_repairs(source, [1, 2, 3], 1)['report']['exhaustive'])

    def test_missing_foreign_and_repeated_input_rejected(self):
        bad = [([dict(trips=[1])], [1, 2]), ([dict(trips=[1, 99])], [1]),
               ([dict(trips=[1, 1])], [1]), ([dict(trips=[1], deadhead_trips=[2])], [1]),
               ([dict(trips=[1], deadhead_trips=[1, 1])], [1]), ([dict(trips=[True])], [1]),
               ([dict(trips=[1])], [1, 1]), ([dict(trips={1, 2})], [1, 2])]
        for records, target in bad:
            with self.subTest(records=records, target=target), self.assertRaises(ValueError):
                enumerate_repairs(records, target)
        for limit in [0, -1, True, 2.5]:
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                enumerate_repairs([dict(trips=[1])], [1], limit)

    def test_zero_passengers_has_zero_fleet_without_artificial_bus(self):
        result = enumerate_repairs([dict(trips=[])], [])
        self.assertEqual(result['variants'][0]['sequences'], [])
        self.assertEqual(result['variants'][0]['fleet'], 0)
        self.assertEqual(result['variants'][0]['empty_route_indices'], [0])


@unittest.skipUnless(os.environ.get('PR_WCP'), 'set PR_WCP for actual gap-option and v7 integration')
class RealJudgeIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / 'solver_src_curve3_20261210'))
        sys.path.insert(0, os.environ['PR_WCP'])
        sys.path.insert(0, str(ROOT / 'code_judge'))
        spec = importlib.util.spec_from_file_location('repair_judge_under_test', ROOT / 'code_judge/evaluate_blocks_v7.py')
        cls.judge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.judge)
        cls.ctp = cls.judge.ctp
        cls.depot = cls.judge.EB.DEPOT

    def context(self, direct=False):
        dep, station, second = self.depot, '2190L_0', '3127L_0'
        arc = {(dep, 1): (0, 0), (2, dep): (0, 0),
               (1, station): (0, 0), (station, 2): (0, 0),
               (1, second): (0, 0), (second, 2): (0, 0)}
        if direct:
            arc[(1, 2)] = (5, 1)
        shape = {s: [0.] * 25 for s in self.ctp.DEFAULT_PLUGS}
        ctx = SimpleNamespace(g=240., reserve=36., fee=0., target=0., horizon=200., fleet_cap=None,
            plugs=dict(self.ctp.DEFAULT_PLUGS), arc=arc,
            prices={s: {h: self.judge.BASE for h in range(25)} for s in self.ctp.DEFAULT_PLUGS},
            power=self.judge.StationPower.from_mapping({'charge_kw': 240, 'station_kw': {'PARX': 60}}),
            problem=SimpleNamespace(trips=[1, 2], start_min={1: 0., 2: 80.}, end_min={1: 10., 2: 90.},
                                    trip_energy={1: 200., 2: 40.}))
        ctx.capacitated = lambda s: ctx.plugs.get(self.judge.base_station_name(s)) is not None
        return ctx, shape

    def test_direct_preferred_and_sequence_input_unmutated(self):
        ctx, _ = self.context(direct=True)
        seq = [[1, 2]]
        before = copy.deepcopy(seq)
        records = materialize_records(seq, ctx, self.ctp, self.depot)
        self.assertEqual(records[0]['route_nodes'], [self.depot, 1, 2, self.depot])
        self.assertEqual(records[0]['repair_materialization']['station_placeholder_count'], 0)
        self.assertEqual(seq, before)

    def test_time_gap_needs_station_with_zero_sessions_and_consistent_gap_count(self):
        ctx, _ = self.context()
        record = materialize_records([[1, 2]], ctx, self.ctp, self.depot)[0]
        self.assertEqual(record['route_nodes'], [self.depot, 1, '2190L_0', 2, self.depot])
        self.assertEqual(self.ctp.gaps_of(record), [(None, None), ('2190L_0', None), (None, None)])
        self.assertEqual(record['charging_stops'], self.ctp.stops_dict([]))
        self.assertEqual(record['expanded_grid_charging_stops'], self.ctp.stops_dict([]))
        self.assertEqual(record['deadhead_trips'], [])
        self.assertNotIn('cost', record)
        self.assertNotIn('terminal_energy_kwh', record)
        self.assertNotIn('capacity_occupancy', record)

    def test_physical_duplicate_and_old_deadhead_nodes_do_not_reappear(self):
        ctx, _ = self.context()
        ctx.arc.update({(1, self.depot): (0, 0), (self.depot, 2): (0, 0)})
        source = [dict(trips=[1, 2], deadhead_trips=[2]), dict(trips=[2])]
        variant = enumerate_repairs(source, [1, 2])['variants'][0]
        records = materialize_records(variant['sequences'], ctx, self.ctp, self.depot)
        self.assertEqual([r['route_nodes'] for r in records], [[self.depot, 1, self.depot], [self.depot, 2, self.depot]])
        self.assertEqual(Counter(t for r in records for t in r['route_nodes'] if self.ctp.is_trip(t)), Counter([1, 2]))

    def test_candidate_with_no_time_gap_is_not_an_infeasibility_proof(self):
        ctx, _ = self.context()
        ctx.arc = {(self.depot, 1): (0, 0), (2, self.depot): (0, 0)}
        with self.assertRaisesRegex(ValueError, 'candidate rejected, not a global infeasibility proof'):
            materialize_records([[1, 2]], ctx, self.ctp, self.depot)

    def test_depot_departure_time_checked(self):
        ctx, _ = self.context()
        ctx.arc[(self.depot, 1)] = (1, 0)
        with self.assertRaisesRegex(ValueError, 'gap 0'):
            materialize_records([[1, 2]], ctx, self.ctp, self.depot)

    def test_materialization_defers_energy_feasibility_to_judge(self):
        ctx, _ = self.context()
        ctx.problem.trip_energy[2] = 1000.
        record = materialize_records([[1, 2]], ctx, self.ctp, self.depot)[0]
        self.assertTrue(record['repair_materialization']['time_feasible'])
        self.assertFalse(record['repair_materialization']['energy_feasibility_checked'])

    def test_v7_any_site_accepts_fresh_placeholder_and_independently_optimizes_charge(self):
        ctx, shape = self.context()
        records = materialize_records([[1, 2]], ctx, self.ctp, self.depot)
        curves = self.judge.curves_for('giro', 240)
        with self.ctp.start_fee(0):
            rows, info = self.judge.reopt(ctx, records, choice='all', shape=shape, theta=0, tie=False,
                                         seconds=10, threads=1, curves=curves)
            self.assertTrue(rows and info['optimal'], info)
            rep = self.judge.replay_schedule(ctx, curves, rows, shape)
        self.assertTrue(rep['valid'], rep)
        self.assertTrue(rep['exact_once'])
        self.assertTrue(self.judge.acceptance(rep, info, abs(rep['continuous_cost'] - info['day_cost']) < 1e-6)['accepted'])
        self.assertGreater(sum(rows[0]['charging_stops']['kwh']), 0)
        self.assertEqual(records[0]['charging_stops']['kwh'], [])

    def test_materializer_rejects_missing_duplicate_empty_or_foreign_sequence(self):
        ctx, _ = self.context()
        ctx.arc.update({(1, self.depot): (0, 0), (self.depot, 2): (0, 0)})
        for sequences in [[[1]], [[1], [1, 2]], [[], [1, 2]], [[1, 99]]]:
            with self.subTest(sequences=sequences), self.assertRaises(ValueError):
                materialize_records(sequences, ctx, self.ctp, self.depot)


if __name__ == '__main__':
    unittest.main(verbosity=2)
