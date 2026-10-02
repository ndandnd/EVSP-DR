"""Tests for src/dive_strategies.py (--dive-mode simple|lds|strong|ricard).

* 'simple' is bit-identical to the inline dive of 40c531a1 (golden file captured from that commit with
  Gurobi 12.0.1, Method=1, Threads=1 on macOS arm64; another Gurobi build may pick another LP vertex --
  regenerate from 40c531a1 with GOLDEN_CASES/_strip/_sha before reading a mismatch as a code change).
* every mode returns an integral, plug-feasible selection on contested_problem;
* on multi_problem(4, 56, a_only=(0, 2)) with theta=0.5 the simple dive fixes three columns at 0.5
  and ends with big-M artificials; LDS backtracks and finds the optimum, as do strong and ricard;
* strong diving scored by a short CG per candidate, and strong diving to depth 1 only, reach it too;
* the CG certificate (returned and on-disk summary, columns_sha256 prefix) is identical whatever the
  mode, and the CG rows a non-simple dive appends to iterations.json are tagged in_dive;
* a fixed-pool synthetic master (no pricing) pins down backtracking, exact state restoration (also
  when the budget runs out inside a node), the Ricard fleet-count branch, strong-diving ranking,
  restarts and the Charnes perturbation.
"""
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_terminal_energy_cg  # noqa: F401,E402  (zero start fee like the campaign)
from audit_giro_known_columns import DEPOT  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork  # noqa: E402
from config import BUS_COST_KX  # noqa: E402
import dive_strategies as ds  # noqa: E402
from test_capacity_event_pricer import A, B, KW, PLUGS, contested_problem, flat_prices  # noqa: E402

GOLDEN = Path(__file__).resolve().parent / 'data' / 'dive_simple_golden_40c531a1.json'


def multi_problem(n, gap=30.0, a_only=()):
    """n buses: first trip (0..10) -> charge at A or B -> second trip (10+gap..20+gap).
    Buses whose first trip is in a_only can only charge at the single-plug station A."""
    firsts = [2 * i for i in range(n)]
    seconds = [2 * i + 1 for i in range(n)]
    adj = {DEPOT: [(t, 0.0, 0.0, 'depot_trip') for t in firsts]}
    for t in firsts:
        sts = (A,) if t in a_only else (A, B)
        adj[t] = [(s, 0.0, 0.0, 'trip_station') for s in sts] + [(DEPOT, 0.0, 0.0, 'trip_depot')]
    for t in seconds:
        adj[t] = [(DEPOT, 0.0, 0.0, 'trip_depot')]
    for s in (A, B):
        adj[s] = [(t, 0.0, 0.0, 'station_trip') for t in seconds] + [(DEPOT, 0.0, 0.0, 'station_depot')]
    trips = tuple(range(2 * n))
    return SimpleNamespace(trips=trips, start_min={t: (0.0 if t % 2 == 0 else 10.0 + gap) for t in trips},
                           end_min={t: (10.0 if t % 2 == 0 else 20.0 + gap) for t in trips},
                           trip_energy={t: (190.0 if t % 2 == 0 else 100.0) for t in trips}, adjacency=adj)


GOLDEN_CASES = [('contested_cap2', contested_problem, dict(fleet_cap=2)),
                ('multi4_gap50_a02', lambda: multi_problem(4, 50.0, (0, 2)), dict(fleet_cap=4)),
                ('multi3_gap56_a0', lambda: multi_problem(3, 56.0, (0,)), dict(fleet_cap=3)),
                ('multi4_gap56_a02_theta05', lambda: multi_problem(4, 56.0, (0, 2)),
                 dict(fleet_cap=4, dive_theta=0.5))]


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items()
                if not ('second' in k or k.endswith('_s') or 'time' in k.lower() and k != 'cg_time_limit')}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _sha(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True).encode()).hexdigest()


def run_case(prob, tmp, **kw):
    from run_capacity_terminal_cg import run
    net = CapacityTerminalNetwork(prob(), flat_prices(), plugs=PLUGS, **KW)
    out = Path(tmp) / 'run'
    res = run(net, out, target=0.0, cg_seconds=120, mip_seconds=20, dive_seconds=60, **kw)
    read = (lambda name: json.loads((out / name).read_text()) if (out / name).exists() else None)
    return res, out, read


def check_selection(test, routes, trips, fleet_cap):
    covered = {t for r in routes for t in r['trips']}
    test.assertEqual(covered, set(trips))
    test.assertLessEqual(len(routes), fleet_cap)
    load = {}
    for r in routes:
        for s_, m_, c in r['capacity_occupancy']:
            load[(s_, m_)] = load.get((s_, m_), 0) + c
    test.assertTrue(all(v <= PLUGS[s_] for (s_, _m), v in load.items() if PLUGS.get(s_) is not None), load)


class SimpleDiveRegressionTests(unittest.TestCase):
    def test_simple_mode_bit_identical_to_40c531a1(self):
        golden = json.loads(GOLDEN.read_text())
        for name, prob, kw in GOLDEN_CASES:
            with tempfile.TemporaryDirectory() as tmp:
                for explicit in ({}, dict(dive_mode='simple')):
                    res, out, read = run_case(prob, Path(tmp) / str(len(explicit)), **kw, **explicit)
                    got = dict(summary=_strip(res), dive=_strip(read('dive.json')))
                    cols = [json.loads(line) for line in (out / 'columns.jsonl').read_text().splitlines()]
                    for key, value in (('columns', cols), ('dive_selected', read('dive_selected_routes.json')),
                                       ('selected', read('selected_routes.json'))):
                        got[key + '_sha256'] = _sha(value)
                        got[key + '_count'] = None if value is None else len(value)
                    self.assertEqual(json.dumps(got, sort_keys=True), json.dumps(golden[name], sort_keys=True),
                                     f'{name} {explicit}')


class DiveModesEndToEndTests(unittest.TestCase):
    def test_every_mode_integral_and_plug_feasible_on_contested(self):
        for mode in ds.MODES:
            with tempfile.TemporaryDirectory() as tmp:
                res, out, read = run_case(contested_problem, tmp, fleet_cap=2, dive_mode=mode)
                sel = read('dive_selected_routes.json')
            self.assertEqual(res['dive']['state'], 'integral', (mode, res['dive']))
            check_selection(self, sel, (0, 1, 2, 3), 2)
            self.assertEqual(res['selected_plug_violations'], {})
            self.assertGreaterEqual(res['dive']['charging_cost'] + 1e-6, res['charging_stage']['cost'])
            if mode != 'simple':
                self.assertEqual(res['dive']['audit'], [])
                self.assertTrue(res['dive']['heuristic'])

    def test_lds_strong_ricard_recover_where_simple_dives_into_infeasibility(self):
        trips = tuple(range(8))
        runs = [('simple', 'simple', {}), ('lds', 'lds', {}), ('strong', 'strong', {}), ('ricard', 'ricard', {}),
                # strong scored by a short CG per candidate, and strong only at depth 1 (theta rule below)
                ('strong_cg', 'strong', dict(strong_cg_seconds=30.0)), ('strong_d1', 'strong', dict(strong_depth=1))]
        outcome = {}
        for label, mode, opts in runs:
            with tempfile.TemporaryDirectory() as tmp:
                res, out, read = run_case(lambda: multi_problem(4, 56.0, (0, 2)), tmp, fleet_cap=4,
                                          dive_theta=0.5, dive_mode=mode, dive_options=opts)
                outcome[label] = (res, read('dive_selected_routes.json'), read('dive.json'), read('summary.json'),
                                  read('iterations.json'))
        simple = outcome['simple'][0]['dive']
        self.assertEqual(simple['state'], 'infeasible_artificials', simple)
        lds_res, lds_sel, lds_log = outcome['lds'][:3]
        self.assertEqual(lds_res['dive']['state'], 'integral', lds_res['dive'])
        self.assertGreaterEqual(lds_res['dive']['backtracks'], 1)
        self.assertTrue(any(e['kind'] == 'backtrack' for e in lds_log))
        for label in ('lds', 'strong', 'ricard', 'strong_cg', 'strong_d1'):
            res, sel = outcome[label][:2]
            self.assertEqual(res['dive']['state'], 'integral', (label, res['dive']))
            check_selection(self, sel, trips, 4)
            # LP value of the cell is 4 buses + 27; the dive leaf must reach it here
            self.assertAlmostEqual(res['dive']['charging_cost'], 27.0, places=6)
            self.assertAlmostEqual(res['dive']['rmp_objective'], 4 * BUS_COST_KX + 27.0, places=4)
            self.assertEqual(res['dive']['audit'], [])
            self.assertEqual(res['selected_plug_violations'], {})
        self.assertGreater(outcome['strong'][0]['dive']['strong_evaluations'], 0)
        strong_lp = [e for e in outcome['strong'][2] if e['kind'] == 'strong_eval']
        self.assertTrue(strong_lp and all(e['node_stop'] == 'lp_only' for e in strong_lp))
        # --dive-strong-cg-seconds > 0: every candidate is scored after a CG, not a bare LP re-solve
        strong_cg = [e for e in outcome['strong_cg'][2] if e['kind'] == 'strong_eval']
        self.assertTrue(strong_cg and all(e['node_stop'] != 'lp_only' for e in strong_cg))
        self.assertTrue(any(e['node_stop'] == 'pricing_certified' for e in strong_cg))
        # --dive-strong-depth 1: strong evaluations at the root only, theta rule (with backtracking) below
        d1 = outcome['strong_d1'][2]
        self.assertEqual({e['depth'] for e in d1 if e['kind'] == 'strong_eval'}, {1})
        self.assertEqual(outcome['strong_d1'][0]['dive']['strong_evaluations'], 3)
        self.assertTrue(any(e['kind'] == 'node' and e['depth'] >= 3 for e in d1))
        # node statistics are recorded
        node = next(e for e in lds_log if e['kind'] == 'node')
        for key in ('depth', 'cg_iterations', 'seconds', 'node_stop', 'fixed', 'blocked_minutes'):
            self.assertIn(key, node)

    def test_certificate_identical_across_modes_and_dive_rows_tagged(self):
        """The exactness claim as a test: whatever the dive does, the CG certificate written to the
        returned and on-disk summaries is the same for every mode, and the CG rows a non-simple dive
        appends to iterations.json are tagged in_dive (their lagrangian_bound is a node value)."""
        cert_keys = ('cg_stop', 'cg_pricing_certified', 'weighted_full_graph_capacity_lp_lower_bound',
                     'certificate_tolerance', 'columns', 'columns_sha256', 'plug_rows_generated', 'last_iteration')
        runs = [('simple', {}), ('lds', dict(explore=True, restarts=2)), ('strong', {}), ('ricard', dict(perturb=1e-4))]
        seen = {}
        for mode, opts in runs:
            with tempfile.TemporaryDirectory() as tmp:
                res, out, read = run_case(lambda: multi_problem(4, 56.0, (0, 2)), tmp, fleet_cap=4,
                                          dive_theta=0.5, dive_mode=mode, dive_options=opts)
                disk, iters = read('summary.json'), read('iterations.json')
                cols = (out / 'columns.jsonl').read_text().splitlines()
            cert = {k: _strip(res.get(k)) for k in cert_keys}
            self.assertEqual({k: _strip(disk.get(k)) for k in cert_keys}, cert, mode)
            # columns_sha256 is the hash of the certified prefix of columns.jsonl (the dive appends more)
            prefix = ''.join(line + '\n' for line in cols[:res['columns']]).encode()
            self.assertEqual(hashlib.sha256(prefix).hexdigest(), res['columns_sha256'], mode)
            seen[mode] = cert
            tags = [bool(h.get('in_dive')) for h in iters]
            if mode == 'simple':
                self.assertFalse(any(tags))  # bit-identical to 40c531a1: untouched
                continue
            first = tags.index(True)
            self.assertTrue(all(tags[first:]), mode)
            pre = [h for h in iters[:first] if 'min_reduced_cost' in h]
            self.assertEqual(_strip(pre[-1]), cert['last_iteration'], mode)
        self.assertTrue(seen['simple']['cg_pricing_certified'])
        for mode in seen:
            self.assertEqual(seen[mode], seen['simple'], mode)


# ---------------------------------------------------------------------------------------------
# fixed-pool synthetic master: same row structure as run_capacity_terminal_cg, no pricing
BIG_M = 1e8


def synthetic_ctx(tmp, columns, fleet_cap, trips, plugs):
    import gurobipy as gp
    m = gp.Model('synthetic')
    m.Params.OutputFlag = 0
    m.Params.Threads = 1
    m.Params.Method = 1
    rows = {t: m.addConstr(gp.LinExpr() >= 1, name=f'trip_{t}') for t in trips}
    fleet_row = m.addConstr(gp.LinExpr() <= fleet_cap, name='fleet_cap')
    artificial = [m.addVar(obj=BIG_M, ub=0.0, column=gp.Column([1], [r])) for r in rows.values()]
    keys = sorted({(s_, mm) for c in columns for s_, mm, _ in c['capacity_occupancy']})
    cap_rows = {k: m.addConstr(gp.LinExpr() <= plugs[k[0]], name=f'plug_{k[0]}_{k[1]}') for k in keys}
    variables, records = [], []
    for c in columns:
        rec = dict(c, terminal_energy_kwh=0.0)
        coefs = [1.0] * len(rec['trips']) + [1.0] + [float(cnt) for _s, _m, cnt in rec['capacity_occupancy']]
        cons = [rows[t] for t in rec['trips']] + [fleet_row] + [cap_rows[(s_, mm)]
                                                                for s_, mm, _ in rec['capacity_occupancy']]
        variables.append(m.addVar(obj=rec['cost'], column=gp.Column(coefs, cons)))
        records.append(rec)
    history = []

    def cg_loop(deadline, blocked, smoothing):
        m.optimize()
        if m.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD):
            for v in artificial:
                v.UB = gp.GRB.INFINITY
            m.optimize()
        elif (m.Status == gp.GRB.OPTIMAL and any(v.UB > 0 for v in artificial)
              and all(v.X <= 1e-9 for v in artificial)):
            for v in artificial:
                v.UB = 0.0
            m.optimize()
        history.append(dict(min_reduced_cost=0.0))
        if m.Status != gp.GRB.OPTIMAL:
            return 'restricted_lp_not_optimal', False
        if sum(v.X for v in artificial) > 1e-7:
            return 'capacity_infeasible_artificials_remain', False
        return 'pricing_certified', True

    out = Path(tmp)
    ctx = ds.DiveContext(m=m, variables=variables, records=records, artificial=artificial, plugs=plugs,
                         fleet_row=fleet_row, fleet_cap=fleet_cap, trip_rows=rows, target=0.0, cg_loop=cg_loop,
                         history=history, out=out, started=0.0,
                         save=lambda path, obj: Path(path).write_text(json.dumps(obj, default=str)))
    cg_loop(math.inf, {}, 0.0)
    return ctx


def plug_trap_pool():
    """Station 'A' has one plug.  r1 (cheap, middle window 17..31) is in NO integer solution: it leaves
    the A-only pair (2,3) no 15-minute window.  The LP puts 0.5 on r1, r3, r4, r5 and r1 has the
    largest index, so the theta rule fixes r1 first."""
    occ = (lambda lo, hi: [['A', mm, 1] for mm in range(lo, hi + 1)])
    return [dict(name='r2', trips=[0, 1], cost=BUS_COST_KX + 10, capacity_occupancy=occ(10, 24)),
            dict(name='r3', trips=[2, 3], cost=BUS_COST_KX + 10, capacity_occupancy=occ(25, 39)),
            dict(name='r4', trips=[2, 3], cost=BUS_COST_KX + 10, capacity_occupancy=occ(10, 24)),
            dict(name='r5', trips=[0, 1], cost=BUS_COST_KX + 12, capacity_occupancy=[]),
            dict(name='r1', trips=[0, 1], cost=BUS_COST_KX + 1, capacity_occupancy=occ(17, 31))]


SYN_PLUGS = {'A': 1}


def model_state(ctx):
    return dict(lb=[v.LB for v in ctx.variables], ub=[v.UB for v in ctx.variables],
                art_ub=[v.UB for v in ctx.artificial], fleet=(ctx.fleet_row.Sense, ctx.fleet_row.RHS),
                trip_rhs=[r.RHS for r in ctx.trip_rows.values()], constrs=ctx.m.NumConstrs)


class SyntheticDiveTests(unittest.TestCase):
    def test_root_lp_is_the_trap(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = synthetic_ctx(tmp, plug_trap_pool(), 2, (0, 1, 2, 3), SYN_PLUGS)
            xs = [v.X for v in ctx.variables]
            self.assertAlmostEqual(ctx.m.ObjVal, 2 * BUS_COST_KX + 16.5, places=6)
            self.assertEqual([round(x, 6) for x in xs], [0.0, 0.5, 0.5, 0.5, 0.5])

    def test_simple_fails_and_lds_recovers_on_fixed_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = synthetic_ctx(tmp, plug_trap_pool(), 2, (0, 1, 2, 3), SYN_PLUGS)
            summary = {}
            self.assertIsNone(ds.run_dive(ctx, summary, mode='simple', seconds=30, theta=0.7))
            self.assertIn(summary['dive']['state'], ('infeasible_artificials', 'no_fixable_column'))
            ctx.m.update()  # the simple dive leaves the bound reset pending, as at 40c531a1
            self.assertTrue(all(v.LB == 0.0 for v in ctx.variables))
        with tempfile.TemporaryDirectory() as tmp:
            ctx = synthetic_ctx(tmp, plug_trap_pool(), 2, (0, 1, 2, 3), SYN_PLUGS)
            before = model_state(ctx)
            summary = {}
            sel = ds.run_dive(ctx, summary, mode='lds', seconds=30, theta=0.7, options=dict(max_discrepancy=1))
            self.assertEqual(summary['dive']['state'], 'integral', summary['dive'])
            self.assertEqual(summary['dive']['backtracks'], 1)
            names = sorted(ctx.records[i]['name'] for i in sel)
            self.assertIn(names, (['r3', 'r5'], ['r4', 'r5']))
            self.assertEqual(ds.audit_selection(ctx, sel), [])
            self.assertEqual(model_state(ctx), before)  # every dive modification undone
            # with no discrepancy allowed LDS degenerates to the failing pure dive
        with tempfile.TemporaryDirectory() as tmp:
            ctx = synthetic_ctx(tmp, plug_trap_pool(), 2, (0, 1, 2, 3), SYN_PLUGS)
            summary = {}
            self.assertIsNone(ds.run_dive(ctx, summary, mode='lds', seconds=30, theta=0.7,
                                          options=dict(max_discrepancy=0)))
            self.assertEqual(summary['dive']['backtracks'], 0)

    def test_backtrack_restores_state_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = synthetic_ctx(tmp, plug_trap_pool(), 2, (0, 1, 2, 3), SYN_PLUGS)
            diver = ds.Diver(ctx, mode='ricard', seconds=30, theta=0.7, **ds.DEFAULT_OPTIONS)
            before, obj = model_state(ctx), ctx.m.ObjVal
            snap = diver.snapshot()
            diver.apply(('fleet', 2))
            diver.apply(('fix', (4,)))  # r1: infeasible child, big-M artificials re-admitted by cg_loop
            stop, _ = ctx.cg_loop(math.inf, diver.blocked, 0.0)
            self.assertEqual(stop, 'capacity_infeasible_artificials_remain')
            self.assertNotEqual(model_state(ctx), before)
            self.assertTrue(diver.blocked)
            diver.restore(snap)
            self.assertEqual(model_state(ctx), before)
            self.assertEqual((diver.fixed, diver.blocked, diver.fleet_fixed), (set(), {}, None))
            ctx.m.optimize()
            self.assertAlmostEqual(ctx.m.ObjVal, obj, places=9)

    def test_ricard_fixes_fractional_fleet_first(self):
        # odd cycle: pairs {0,1},{1,2},{0,2} at 0.5 each -> fleet weight 1.5
        pool = [dict(name='p01', trips=[0, 1], cost=BUS_COST_KX + 1, capacity_occupancy=[]),
                dict(name='p12', trips=[1, 2], cost=BUS_COST_KX + 1, capacity_occupancy=[]),
                dict(name='p02', trips=[0, 2], cost=BUS_COST_KX + 1, capacity_occupancy=[]),
                dict(name='s0', trips=[0], cost=BUS_COST_KX, capacity_occupancy=[]),
                dict(name='s1', trips=[1], cost=BUS_COST_KX, capacity_occupancy=[]),
                dict(name='s2', trips=[2], cost=BUS_COST_KX, capacity_occupancy=[])]
        with tempfile.TemporaryDirectory() as tmp:
            ctx = synthetic_ctx(tmp, pool, 3, (0, 1, 2), {})
            self.assertAlmostEqual(sum(v.X for v in ctx.variables), 1.5, places=6)
            before = model_state(ctx)
            summary = {}
            sel = ds.run_dive(ctx, summary, mode='ricard', seconds=30, theta=0.7)
            log = json.loads((Path(tmp) / 'dive.json').read_text())
            self.assertEqual(log[0]['decision'], ['fleet', 2])
            self.assertEqual(summary['dive']['state'], 'integral')
            self.assertEqual(summary['dive']['buses'], 2)
            self.assertAlmostEqual(summary['dive']['charging_cost'], 1.0)
            self.assertEqual(ds.audit_selection(ctx, sel), [])
            self.assertEqual(model_state(ctx), before)

    def test_strong_diving_picks_smallest_lp_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = synthetic_ctx(tmp, plug_trap_pool(), 2, (0, 1, 2, 3), SYN_PLUGS)
            summary = {}
            sel = ds.run_dive(ctx, summary, mode='strong', seconds=30, theta=0.7,
                              options=dict(candidates=4, max_discrepancy=0))
            # r1 makes the child infeasible (score inf), so strong diving never fixes it: no backtrack
            self.assertEqual(summary['dive']['state'], 'integral', summary['dive'])
            self.assertEqual(summary['dive']['backtracks'], 0)
            self.assertGreaterEqual(summary['dive']['strong_evaluations'], 2)
            log = json.loads((Path(tmp) / 'dive.json').read_text())
            evals = [e for e in log if e['kind'] == 'strong_eval' and e['depth'] == 1]
            r1 = next(e for e in evals if e['decision'][1] == [4])
            self.assertIsNone(r1['rmp_objective'])
            first_fix = next(e for e in log if e['kind'] == 'node')['decision'][1][0]
            best = min((e['rmp_objective'], -e['x']) for e in evals if e['rmp_objective'] is not None)
            chosen = next(e for e in evals if e['decision'][1] == [first_fix])
            self.assertEqual((chosen['rmp_objective'], -chosen['x']), best)
            self.assertEqual(ds.audit_selection(ctx, sel), [])

    def test_restarts_and_perturbation_restore_and_stay_feasible(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = synthetic_ctx(tmp, plug_trap_pool(), 2, (0, 1, 2, 3), SYN_PLUGS)
            before = model_state(ctx)
            summary = {}
            sel = ds.run_dive(ctx, summary, mode='lds', seconds=30, theta=0.7,
                              options=dict(restarts=2, fix_ratio=0.5, perturb=1e-4, seed=3, explore=True))
            self.assertEqual(summary['dive']['state'], 'integral')
            self.assertEqual(summary['dive']['restarts'], 2)
            self.assertEqual(ds.audit_selection(ctx, sel), [])
            # explore + restarts reach the integer optimum of the pool (r2 + r3 = 20)
            self.assertAlmostEqual(summary['dive']['charging_cost'], 20.0)
            self.assertEqual(model_state(ctx), before)

    def test_deadline_inside_a_node_restores_root_state(self):
        # two disjoint odd cycles: fixing a pair settles one cycle and leaves the other at 0.5, so the
        # child node is fractional and the expired budget raises _Stop while the fixing is applied
        pool = []
        for a, b, c in ((0, 1, 2), (3, 4, 5)):
            pool += [dict(name=f'p{u}{v}', trips=[u, v], cost=BUS_COST_KX + 1, capacity_occupancy=[])
                     for u, v in ((a, b), (b, c), (a, c))]
            pool += [dict(name=f's{t}', trips=[t], cost=BUS_COST_KX, capacity_occupancy=[]) for t in (a, b, c)]
        with tempfile.TemporaryDirectory() as tmp:
            ctx = synthetic_ctx(tmp, pool, 4, tuple(range(6)), {})
            self.assertAlmostEqual(sum(v.X for v in ctx.variables), 3.0, places=6)
            before = model_state(ctx)
            diver = ds.Diver(ctx, mode='lds', seconds=30, theta=0.7, **dict(ds.DEFAULT_OPTIONS, perturb=1e-4))
            inner = ctx.cg_loop
            calls = []

            def expiring(deadline, blocked, smoothing):
                result = inner(deadline, blocked, smoothing)
                calls.append(len(diver.fixed))
                if len(calls) == 2:  # call 1 = perturbed root, call 2 = first child: budget runs out
                    diver.deadline = 0.0
                return result

            ctx.cg_loop = expiring
            summary = {}
            self.assertIsNone(diver.run(summary))
            self.assertEqual(calls, [0, 1])
            self.assertEqual(summary['dive']['state'], 'time_limit', summary['dive'])
            self.assertEqual((summary['dive']['nodes'], summary['dive']['backtracks']), (2, 0))
            self.assertEqual(model_state(ctx), before)  # LB of the fixed pair and the perturbed rhs undone
            self.assertEqual((diver.fixed, diver.blocked, diver.fleet_fixed), (set(), {}, None))

    def test_unknown_mode_or_option_rejected(self):
        with self.assertRaises(ValueError):
            ds.run_dive(None, {}, mode='nope', seconds=1)
        with self.assertRaises(ValueError):
            ds.run_dive(None, {}, mode='lds', seconds=1, options=dict(bogus=1))


if __name__ == '__main__':
    unittest.main()
