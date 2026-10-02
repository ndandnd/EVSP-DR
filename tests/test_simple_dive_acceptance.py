"""Acceptance regressions: real tiny LPs, no large event graphs or cached audit outputs."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

import gurobipy as gp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import run_terminal_energy_cg  # fee-zero initialization consistent with the fixtures
from dive_strategies import DiveContext, simple_dive


class SimpleDiveAcceptanceTests(unittest.TestCase):
    def context(self, folder, values=(1.0,), *, conflict=False, partition=False, target=0.0, same_trip=False):
        model = gp.Model()
        self.addCleanup(model.dispose)
        model.Params.OutputFlag = 0
        variables = [model.addVar() for _ in values]
        for v, x in zip(variables, values):
            model.addConstr(v == x)
        model.optimize()
        stops = {'stations': ['2190L'], 'cst': [10.0], 'cet': [40.0], 'kwh': [120.0]}
        empty = {'stations': [], 'cst': [], 'cet': [], 'kwh': []}
        # Deliberately empty cached capacity coefficients: acceptance must inspect serialized windows.
        records = [dict(trips=[0 if same_trip else i], terminal_energy_kwh=240.0, cost=100012.0,
                        capacity_occupancy=[], expanded_grid_charging_stops=stops if conflict else empty)
                   for i in range(len(values))]
        ctx = DiveContext(m=model, variables=variables, records=records, artificial=[], plugs={'2190L': 1},
                          fleet_row=None, fleet_cap=len(values) + 1, trip_rows={t: None for r in records for t in r['trips']},
                          target=target, cg_loop=lambda *_: ('not_used', False), history=[], out=Path(folder),
                          started=time.monotonic(), save=lambda p, x: Path(p).write_text(json.dumps(x)),
                          partition=partition)
        return ctx

    def dive(self, ctx):
        summary = {}
        selected = simple_dive(ctx, summary, seconds=0.5, theta=0.7)
        return selected, summary['dive']

    def assert_rejected(self, ctx, state):
        selected, info = self.dive(ctx)
        self.assertIsNone(selected, info)
        self.assertEqual(info['state'], state)
        self.assertFalse((ctx.out / 'dive_selected_routes.json').exists(), info)
        return info

    def test_x_1p25_cannot_become_one_binary_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self.context(tmp, (1.25,), target=300.0)
            self.assert_rejected(ctx, 'nonbinary_domain')

    def test_pending_lazy_row_cannot_reuse_old_optimal_primal(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self.context(tmp, (1.0, 1.0))
            self.assertEqual(ctx.m.Status, gp.GRB.OPTIMAL)
            ctx.m.addConstr(sum(ctx.variables) <= 1)  # pending; old status/primal still exposed
            self.assert_rejected(ctx, 'lp_not_optimal')

    def test_absent_lazy_rows_and_wrong_cache_do_not_hide_all_minute_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self.context(tmp, (1.0, 1.0), conflict=True, target=480.0)
            info = self.assert_rejected(ctx, 'selection_audit_failed')
            self.assertTrue(any('plug violations' in p for p in info['audit']))

    def test_partition_rejects_overcoverage_but_cover_accepts(self):
        for partition in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                ctx = self.context(tmp, (1.0, 1.0), same_trip=True, partition=partition)
                if partition:
                    info = self.assert_rejected(ctx, 'selection_audit_failed')
                    self.assertTrue(any('more than once' in p for p in info['audit']))
                else:
                    selected, info = self.dive(ctx)
                    self.assertEqual(selected, {0, 1})
                    self.assertEqual(info['state'], 'integral')

    def test_serialized_target_not_fractional_weight_is_checked(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self.context(tmp, (1.0,), target=300.0)
            self.assert_rejected(ctx, 'selection_audit_failed')

    def test_accepted_binary_selection_includes_all_routes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self.context(tmp, (1.0, 0.0, 1.0), target=480.0)
            ctx.trip_rows = {0: None, 2: None}
            selected, info = self.dive(ctx)
            self.assertEqual(selected, {0, 2})
            self.assertEqual(info['state'], 'integral')
            saved = json.loads((ctx.out / 'dive_selected_routes.json').read_text())
            self.assertEqual([r['trips'] for r in saved], [[0], [2]])

    def test_fixed_route_weight_above_one_is_rejected_after_cg(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self.context(tmp, (0.5,))
            # Replace the artificial fixture equality by a covering row: root x=.5, then
            # emulate residual-CG energy pressure x>=1.25 on the already fixed route.
            ctx.m.remove(ctx.m.getConstrs())
            ctx.m.addConstr(ctx.variables[0] >= 0.5)
            ctx.variables[0].Obj = 1
            ctx.m.optimize()
            def cg(*_):
                ctx.m.addConstr(ctx.variables[0] >= 1.25)
                ctx.m.optimize()
                return 'iteration_limit', False
            ctx.cg_loop = cg
            self.assert_rejected(ctx, 'nonbinary_domain')
            self.assertEqual(ctx.variables[0].LB, 0.0)  # fixing released for the pool MIP

    def test_missing_trip_and_excess_fleet_are_rejected(self):
        for failure in ('coverage', 'fleet'):
            with tempfile.TemporaryDirectory() as tmp:
                ctx = self.context(tmp)
                if failure == 'coverage':
                    ctx.trip_rows[1] = None
                else:
                    ctx.fleet_cap = 0
                self.assert_rejected(ctx, 'selection_audit_failed')

    def test_station_omitted_from_plug_map_remains_unlimited(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self.context(tmp, (1.0, 1.0), conflict=True)
            ctx.plugs = {}  # network semantics: absent/None station capacity is unlimited
            selected, info = self.dive(ctx)
            self.assertEqual(selected, {0, 1})
            self.assertEqual(info['state'], 'integral')
