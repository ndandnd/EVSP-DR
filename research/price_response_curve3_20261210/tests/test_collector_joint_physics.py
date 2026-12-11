"""Real repair -> v7 integration: empty charging hints, shared plugs and curve-priced energy.

Requires PR_WCP and a usable local Gurobi license. Uses only six tiny synthetic
MILPs; no campaign inputs, subprocess mocks, cluster operations or remote writes.
"""
import copy
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from repair_trip_sequences import enumerate_repairs, materialize_records


def duration(soc, energy):
    # Independent integration of the documented 24-kWh STEP bands.
    powers = [371.5, 357, 342.5, 328, 313.5, 299, 284.5, 270, 150, 120]
    return sum(max(0., min(soc + energy, (i + 1) * 24.) - max(soc, i * 24.)) * 60. / p
               for i, p in enumerate(powers))


class JointPhysicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not os.environ.get('PR_WCP'):
            raise RuntimeError('PR_WCP is required: this deployment gate must exercise the real judge')
        sys.path.insert(0, str(ROOT / 'code_judge'))
        spec = importlib.util.spec_from_file_location('collector_joint_judge', ROOT / 'code_judge/evaluate_blocks_v7.py')
        cls.J = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.J)
        cls.C = cls.J.ctp
        cls.dep = cls.J.EB.DEPOT
        cls.station = '2190L_0'

    def fixture(self, *, pairs=((1, 2), (3, 4)), tight=False, plugs=1):
        start = 58.3
        end = start + (duration(40., 36.) + 0.1 if tight else 14.)
        starts, ends, energy, arcs, source = {}, {}, {}, {}, []
        for first, second in pairs:
            starts.update({first: 0., second: end})
            ends.update({first: start, second: end + 2.})
            energy.update({first: 200., second: 40.})
            arcs.update({(self.dep, first): (0., 0.), (first, self.station): (0., 0.),
                         (self.station, second): (0., 0.), (second, self.dep): (0., 0.)})
            # Old charging fields must not survive repair or act as feasible seeds.
            source.append(dict(trips=[first, second], charging_stops={'kwh': [999.]}))
        shape = {s: [0.] * 25 for s in self.C.DEFAULT_PLUGS}
        for values in shape.values():
            values[1] = 1.  # +100% during [60,120), positive prices everywhere
        ctx = SimpleNamespace(g=240., reserve=36., fee=0., target=0., horizon=180., fleet_cap=None,
            plugs=dict(self.C.DEFAULT_PLUGS), arc=arcs,
            prices={s: {h: self.J.BASE * (1. + shape[s][h]) for h in range(25)} for s in shape},
            power=self.J.StationPower.from_mapping({'charge_kw': 240., 'station_kw': {'PARX': 60.}}),
            problem=SimpleNamespace(trips=list(energy), start_min=starts, end_min=ends, trip_energy=energy))
        ctx.plugs['2190L'] = plugs
        ctx.capacitated = lambda s: ctx.plugs.get(self.J.base_station_name(s)) is not None
        repaired = enumerate_repairs(source, ctx.problem.trips)
        self.assertEqual(len(repaired['variants']), 1)
        records = materialize_records(repaired['variants'][0]['sequences'], ctx, self.C, self.dep)
        for record in records:
            self.assertEqual(record['charging_stops'], self.C.stops_dict([]))
            self.assertEqual(record['route_nodes'][2], self.station)
            self.assertFalse(record['repair_materialization']['energy_feasibility_checked'])
        return ctx, shape, records

    def solve(self, ctx, shape, records):
        original = copy.deepcopy(records)
        curves = self.J.curves_for('giro', 240.)
        with self.C.start_fee(0.):
            rows, info = self.J.reopt(ctx, records, choice='all', shape=shape, theta=1., tie=False,
                                     seconds=10, threads=1, curves=curves)
            rep = self.J.replay_schedule(ctx, curves, rows, shape) if rows else None
        self.assertEqual(records, original)
        if rows:
            self.assertTrue(info['optimal'], info)
            self.assertTrue(rep['valid'], rep)
            self.assertTrue(rep['exact_once'])
            self.assertEqual(rep['plug_overload_minutes'], 0)
            gate = self.J.acceptance(rep, info, abs(rep['continuous_cost'] - info['day_cost']) < 1e-6)
            self.assertTrue(gate['accepted'], gate)
            self.assertEqual(sorted(t for r in rows for t in r['trips']), sorted(ctx.problem.trips))
            self.assertAlmostEqual(ctx.g * len(rows) + rep['charged_kwh'] - rep['terminal_kwh'],
                                   sum(ctx.problem.trip_energy.values()), places=7)
            self.assertAlmostEqual(rep['charged_kwh'], 36. * len(rows), places=7)
            self.assertAlmostEqual(rep['terminal_kwh'], 36. * len(rows), places=7)
            for row in rows:
                stops = self.C.stop_list(row)
                self.assertEqual(len(stops), 1)
                self.assertAlmostEqual(stops[0][2] - stops[0][1], duration(40., stops[0][3]), places=7)
        return rows, info, rep

    def test_individually_feasible_empty_hints_are_jointly_infeasible_at_one_plug(self):
        for pair in ((1, 2), (3, 4)):
            rows, _, _ = self.solve(*self.fixture(pairs=(pair,), tight=True))
            self.assertTrue(rows)
        rows, info, _ = self.solve(*self.fixture(tight=True))
        self.assertIsNone(rows)
        self.assertEqual(info['status'], 3)  # proven infeasible, not a missing time-limited incumbent

    def test_joint_retiming_capacity_and_independent_hour_bill(self):
        # Earliest session crosses the 48-kWh power breakpoint before minute 60.
        cheap_kwh = 8. + (1.7 - 8. * 60. / 357.) * 342.5 / 60.
        rows1, _, rep1 = self.solve(*self.fixture(plugs=1))
        rows2, _, rep2 = self.solve(*self.fixture(plugs=2))
        self.assertAlmostEqual(rep1['continuous_cost'], self.J.BASE * (144. - cheap_kwh), places=7)
        self.assertAlmostEqual(rep2['continuous_cost'], self.J.BASE * (144. - 2. * cheap_kwh), places=7)
        self.assertGreater(rep1['continuous_cost'], rep2['continuous_cost'])
        # With one plug both full-power sessions cannot occupy the same minute.
        occupancy = [set(self.C.plug_occupancy(self.fixture()[0], r)) for r in rows1]
        self.assertFalse(occupancy[0] & occupancy[1])
        self.assertEqual(len(rows1), len(rows2))

    def test_two_plugs_restore_feasibility_in_the_tight_window(self):
        rows, _, _ = self.solve(*self.fixture(tight=True, plugs=2))
        self.assertEqual(len(rows), 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
