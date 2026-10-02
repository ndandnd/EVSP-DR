"""Integer-aware column generation (src/integer_pricing.py, --integer-pricing-seconds)."""
import copy
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_terminal_energy_cg  # noqa: F401,E402  (zero start fee like the campaign)
from audit_giro_known_columns import DEPOT  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork, record_occupancy  # noqa: E402
from config import BUS_COST_KX  # noqa: E402
from integer_pricing import feasible_partial, selection_status  # noqa: E402
from run_terminal_energy_cg import audit_energy  # noqa: E402
from terminal_energy_pricer import TerminalEnergyNetwork  # noqa: E402
from test_capacity_event_pricer import A, B, BA, KW, PLUGS, contested_problem, flat_prices  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = '40c531a1'
CERTIFICATE_KEYS = ('cg_stop', 'cg_pricing_certified', 'columns', 'plug_rows_generated', 'columns_sha256',
                    'weighted_full_graph_capacity_lp_lower_bound', 'certificate_tolerance', 'proof_scope')


def seed_route(trips, station, cst, energy=20.0):
    """One contested_problem route charging at `station` from minute `cst` (explicit window)."""
    prob = contested_problem()
    for t in (0, 2):
        prob.adjacency[t] = [a for a in prob.adjacency[t] if a[0] in (station, DEPOT)]
    net = TerminalEnergyNetwork(prob, flat_prices(), arc_mode='explicit', **KW)

    def visit(node, actions):
        for _cost, e, terminal in net.terminal_options.get(node, []):
            acts = actions + [terminal]
            got = ([a['trip'] for a in acts if a['kind'] == 'source']
                   + [a['next_trip'] for a in acts if a.get('next_trip') is not None])
            if got == list(trips) and e == energy and terminal['kind'] == 'direct':
                acts = copy.deepcopy(acts)
                for a in acts:
                    if a['kind'] == 'charge':
                        a['cst'], a['cet'] = cst, cst + a['kwh'] * 60.0 / net.charge_kw
                rec = net._record(acts)
                rec['terminal_energy_kwh'] = e
                rec = audit_energy(net, rec)
                rec['capacity_occupancy'] = sorted([s, m, c] for (s, m), c in record_occupancy(rec).items())
                return rec
        for target, _c, _d, action in net.out[node]:
            if target != net.SINK:
                found = visit(target, actions + [action])
                if found:
                    return found
        return None
    return visit(0, [])


def infeasible_pool_seeds():
    """Certified-LP pool with no plug-feasible 2-bus selection.

    Each 2-trip route must charge 90 kWh (22.5 min at 240 kW) inside [10, 40); two such windows at
    one single-plug station always overlap, so an integer solution needs one bus at A and one at B.
    The seeds pair the routes the other way: (0,1)@A, (2,3)@A, (0,3)@B, (2,1)@B. x = 1/2 on all four
    covers every trip, loads every plug minute to exactly 1 and costs 2*BUS + 13.5 = the full
    capacity-LP optimum, so CG certifies without generating a cross-station pair, while every
    2-route cover in the pool puts both buses on the same plug.
    """
    return [seed_route((0, 1), A, 10.0), seed_route((2, 3), A, 17.5),
            seed_route((0, 3), B, 10.0), seed_route((2, 1), B, 17.5)]


def run_fixture(tmp, name, *, seeds=(), runner=None, **kwargs):
    if runner is None:
        from run_capacity_terminal_cg import run as runner
    net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
    res = runner(net, Path(tmp) / name, target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=20,
                 seeds=list(seeds), **kwargs)
    selected = Path(tmp) / name / 'selected_routes.json'
    return res, (json.loads(selected.read_text()) if selected.exists() else [])


def plug_load(routes):
    load = {}
    for r in routes:
        for s, m, c in r['capacity_occupancy']:
            load[(s, m)] = load.get((s, m), 0) + c
    return load


def assert_certificate_equal(test, a, b):
    for key in CERTIFICATE_KEYS:
        test.assertEqual(a.get(key), b.get(key), key)
    for key in ('rmp_objective', 'min_reduced_cost', 'columns', 'plug_rows'):
        test.assertEqual(a['last_iteration'][key], b['last_iteration'][key], key)


class SelectionStatusTests(unittest.TestCase):
    def test_violation_vector(self):
        seeds = infeasible_pool_seeds()
        st = selection_status(seeds, [0, 1], plugs=PLUGS, trips=(0, 1, 2, 3), target=0.0, fleet_cap=2, g=240)
        self.assertFalse(st['feasible'])
        self.assertEqual(st['uncovered'], [])
        self.assertTrue(st['overbooked'])
        self.assertTrue(all(k[0] == BA for k in st['overbooked']))
        st = selection_status(seeds, [0], plugs=PLUGS, trips=(0, 1, 2, 3), target=0.0, fleet_cap=2, g=240)
        self.assertEqual(st['uncovered'], [2, 3])
        self.assertEqual(st['violation'], 2)
        st = selection_status(seeds, [0, 3], plugs=PLUGS, trips=(0, 1, 2, 3), target=500.0, fleet_cap=2, g=240)
        self.assertAlmostEqual(st['energy_short_kwh'], 460.0)

    def test_feasible_partial_removes_overbooking_route(self):
        seeds = infeasible_pool_seeds()
        destroy = feasible_partial(seeds, PLUGS, [0, 1], [])  # (0,1)@A and (2,3)@A collide on A
        self.assertEqual(len(destroy), 1)
        self.assertIn(destroy[0], (0, 1))
        self.assertEqual(feasible_partial(seeds, PLUGS, [0, 3], []), [])
        self.assertEqual(feasible_partial(seeds, PLUGS, [0, 1], [1]), [1])


class OffFlagRegressionTests(unittest.TestCase):
    def test_flag_off_is_bit_identical_to_base_commit(self):
        try:
            source = subprocess.run(['git', '-C', str(ROOT), 'show', f'{BASE_COMMIT}:src/run_capacity_terminal_cg.py'],
                                    check=True, capture_output=True, text=True).stdout
        except (OSError, subprocess.CalledProcessError):
            self.skipTest('base commit not available')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'base_run_capacity_terminal_cg.py'
            path.write_text(source)
            spec = importlib.util.spec_from_file_location('base_run_capacity_terminal_cg', path)
            base = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(base)
            from run_capacity_terminal_cg import run
            for seeds in ((), infeasible_pool_seeds()):
                ref, ref_sel = run_fixture(tmp, f'base{len(seeds)}', seeds=seeds, runner=base.run)
                new, new_sel = run_fixture(tmp, f'new{len(seeds)}', seeds=seeds, runner=run)
                off, off_sel = run_fixture(tmp, f'off{len(seeds)}', seeds=seeds, runner=run,
                                           integer_pricing_seconds=0.0)
                for res, sel, name in ((new, new_sel, 'new'), (off, off_sel, 'off')):
                    self.assertEqual((Path(tmp) / f'base{len(seeds)}' / 'columns.jsonl').read_bytes(),
                                     (Path(tmp) / f'{name}{len(seeds)}' / 'columns.jsonl').read_bytes())
                    assert_certificate_equal(self, ref, res)
                    self.assertEqual(sel, ref_sel)
                    self.assertNotIn('integer_pricing', res)
                    for key in ('plug_rows_in_mip', 'selected_plug_violations', 'selected_terminal_kwh'):
                        self.assertEqual(ref.get(key), res.get(key), key)
                    self.assertEqual(ref['fleet_stage']['status'], res['fleet_stage']['status'])
                    self.assertEqual(ref['fleet_stage']['buses'], res['fleet_stage']['buses'])
                    self.assertEqual(ref.get('charging_stage'), res.get('charging_stage'))


class IntegerInfeasiblePoolTests(unittest.TestCase):
    def test_repairs_certified_pool_with_no_plug_feasible_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            off, off_sel = run_fixture(tmp, 'off', seeds=infeasible_pool_seeds())
            self.assertTrue(off['cg_pricing_certified'], off['cg_stop'])
            self.assertAlmostEqual(off['last_iteration']['rmp_objective'], 2 * BUS_COST_KX + 13.5, places=6)
            self.assertEqual(off['fleet_stage']['status'], 3, 'fixture must make the pool MIP infeasible')
            self.assertEqual(off_sel, [])
            on, on_sel = run_fixture(tmp, 'on', seeds=infeasible_pool_seeds(), integer_pricing_seconds=30)
            log = json.loads((Path(tmp) / 'on' / 'integer_pricing_log.json').read_text())
            routes = json.loads((Path(tmp) / 'on' / 'integer_pricing_routes.json').read_text())
            lines = (Path(tmp) / 'on' / 'columns.jsonl').read_bytes().splitlines(keepends=True)
        # columns.jsonl is append-only: its first `columns` lines are still the certified pool
        self.assertEqual(hashlib.sha256(b''.join(lines[:on['columns']])).hexdigest(), on['columns_sha256'])
        self.assertGreater(len(lines), on['columns'])
        assert_certificate_equal(self, off, on)  # the heuristic never touches the LP certificate
        ip = on['integer_pricing']
        self.assertNotIn('error', ip)
        self.assertTrue(ip['label'].startswith('HEURISTIC'))
        self.assertFalse(ip['initial']['feasible'])
        self.assertTrue(ip['final']['feasible'])
        self.assertNotEqual(ip['columns_sha256_after'], on['columns_sha256'])
        for sel in (on_sel, routes):
            self.assertEqual({t for r in sel for t in r['trips']}, {0, 1, 2, 3})
            self.assertLessEqual(len(sel), 2)
            self.assertTrue(all(v <= PLUGS[s] for (s, _m), v in plug_load(sel).items()))
        self.assertEqual(on['selected_plug_violations'], {})
        # the LP bound is attained: the repaired schedule is optimal (one bus at A, one at B)
        self.assertAlmostEqual(on['charging_stage']['cost'], 13.5, places=6)
        self.assertAlmostEqual(ip['final']['cost'], 2 * BUS_COST_KX + 13.5, places=6)
        # route replacement: with Ĵ = {(0,1)@A} the repair column covers {2, 3} and avoids A's busy minutes
        steps = [h for h in log if h['partial'] == [0] and h['uncovered'] == [2, 3]]
        self.assertTrue(steps)
        self.assertTrue(any(r['trips'] == [2, 3] for h in steps for r in h['rounds']))
        self.assertTrue(any(h.get('accepted') for h in log))

    def test_paper_repair_only_rep_also_repairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            on, on_sel = run_fixture(tmp, 'on', seeds=infeasible_pool_seeds(), integer_pricing_seconds=30,
                                     integer_pricing_options=dict(rep_columns='repair'))
        self.assertNotIn('error', on['integer_pricing'])
        self.assertTrue(on['integer_pricing']['final']['feasible'])
        self.assertEqual({t for r in on_sel for t in r['trips']}, {0, 1, 2, 3})
        self.assertEqual(on['selected_plug_violations'], {})

    def test_heuristic_failure_is_contained(self):
        import integer_pricing as ip_module
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
                ip_module.IntegerPricer, 'repair_pricing', side_effect=RuntimeError('probe failure')):
            on, on_sel = run_fixture(tmp, 'on', seeds=infeasible_pool_seeds(), integer_pricing_seconds=30)
            saved = json.loads((Path(tmp) / 'on' / 'integer_pricing.json').read_text())
        ip = on['integer_pricing']
        self.assertIn('probe failure', ip['error'])
        self.assertEqual(saved['error'], ip['error'])
        self.assertFalse(ip['initial']['feasible'])  # best-so-far kept; it is infeasible, so no MIP start
        self.assertEqual(on['fleet_stage']['status'], 3)  # the driver's pool MIP still ran
        self.assertEqual(on_sel, [])
        self.assertTrue(on['cg_pricing_certified'])


class ContestedProblemTests(unittest.TestCase):
    def test_contested_problem_incumbent_is_plug_feasible_and_not_worse(self):
        with tempfile.TemporaryDirectory() as tmp:
            off, off_sel = run_fixture(tmp, 'off')
            on, on_sel = run_fixture(tmp, 'on', integer_pricing_seconds=30)
            routes = json.loads((Path(tmp) / 'on' / 'integer_pricing_routes.json').read_text())
        assert_certificate_equal(self, off, on)
        ip = on['integer_pricing']
        self.assertNotIn('error', ip)
        self.assertTrue(ip['initial']['feasible'])
        self.assertTrue(ip['final']['feasible'])
        self.assertEqual({t for r in routes for t in r['trips']}, {0, 1, 2, 3})
        self.assertTrue(all(v <= PLUGS[s] for (s, _m), v in plug_load(routes).items()))
        self.assertLessEqual(len(on_sel), len(off_sel))
        self.assertLessEqual(on['charging_stage']['cost'], off['charging_stage']['cost'] + 1e-6)
        self.assertLessEqual(on['charging_stage']['cost'], ip['final']['charging_cost'] + 1e-6)
        self.assertGreaterEqual(on['charging_stage']['cost'] + 2 * BUS_COST_KX + 1e-6,
                                on['last_iteration']['rmp_objective'])
        self.assertEqual(on['selected_plug_violations'], {})

    def test_dive_start_and_energy_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            on, on_sel = run_fixture(tmp, 'dive', dive_seconds=30, integer_pricing_seconds=30)
            self.assertEqual(on['dive']['state'], 'integral')
            self.assertNotIn('error', on['integer_pricing'])
            self.assertEqual(on['integer_pricing']['initial']['origin'], 'dive')
            self.assertLessEqual(on['integer_pricing']['final']['cost'],
                                 2 * BUS_COST_KX + on['dive']['charging_cost'] + 1e-6)
            net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
            from run_capacity_terminal_cg import run
            res = run(net, Path(tmp) / 'energy', target=60.0, fleet_cap=2, cg_seconds=120, mip_seconds=20,
                      seeds=infeasible_pool_seeds(), integer_pricing_seconds=30)
            sel = json.loads((Path(tmp) / 'energy' / 'selected_routes.json').read_text())
        self.assertNotIn('error', res['integer_pricing'])
        self.assertTrue(res['integer_pricing']['final']['feasible'])
        self.assertGreaterEqual(sum(r['terminal_energy_kwh'] for r in sel), 60.0 - 1e-9)
        self.assertEqual({t for r in sel for t in r['trips']}, {0, 1, 2, 3})
        self.assertEqual(res['selected_plug_violations'], {})


class RepairPricingDualsTests(unittest.TestCase):
    """White-box checks of [REP-CG_ql] (M&R l.1193) through the driver hook on the infeasible-pool fixture.

    The hook is replaced by a probe that builds IntegerPricer on the real ctx, records every pricer
    call and RMP re-solve, and runs repair_pricing for chosen partial solutions. A sign error in
    γ·ū vs β, an inverted α update, a missing Theorem-1 surcharge or a broken β cap fails here.
    """

    GAMMA, BETA0 = 0.9, 0.5

    def probe(self, partials, *, beta0=None):
        import integer_pricing as ip_module
        found = {}

        def fake(ctx, seconds, *, start=None, **_options):
            pricer = ip_module.IntegerPricer(
                ctx, gamma=self.GAMMA, beta0=self.BETA0 if beta0 is None else beta0, rounds=3, batch_size=10,
                rep_seconds=5.0, rep_columns='pool', max_per_size=10, seed=0, threads=1)
            calls, resolves = [], []
            batch, resolve = ctx.net.capacity_terminal_batch, pricer.resolve_lp

            def recording_batch(trip_duals, cap_duals, **kw):
                calls.append(dict(trip=dict(trip_duals), cap=dict(cap_duals), terminal=kw['terminal_dual'],
                                  route=kw['route_dual'], resolve=len(resolves) - 1))
                return batch(trip_duals, cap_duals, **kw)

            def recording_resolve():
                duals = resolve()
                resolves.append(duals)
                return duals

            ctx.net.capacity_terminal_batch = recording_batch
            pricer.resolve_lp = recording_resolve
            try:
                runs = []
                for partial in partials:
                    log, first_call, first_resolve = {}, len(calls), len(resolves)
                    generated = pricer.repair_pricing(partial, time.monotonic() + 60, log)
                    runs.append(dict(partial=partial, log=log, generated=generated,
                                     calls=calls[first_call:], s_duals=resolves[first_resolve]))
                    pricer.pool.sync()  # grow the [REP] model incrementally, as the LNS does
                fresh = ip_module.PoolMIP(ctx, 1)
                found.update(runs=runs, resolves=resolves, records=list(ctx.records), plugs=dict(ctx.plugs),
                             pool=pool_rows(pricer.pool), fresh=pool_rows(fresh))
                fresh.dispose()
            finally:
                del ctx.net.capacity_terminal_batch  # back to the class method
                pricer.pool.dispose()
            return dict(summary=dict(label='HEURISTIC probe'), incumbent=None, history=[])

        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(ip_module, 'integer_pricing', fake):
            net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
            from run_capacity_terminal_cg import run
            run(net, Path(tmp) / 'probe', target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=20,
                seeds=infeasible_pool_seeds(), integer_pricing_seconds=30)
        self.net_g, self.charge_kw = net.g, net.charge_kw
        self.price_max = max(float(p) for curve in net.prices.values() for p in curve.values())
        return found

    @staticmethod
    def s_trip(duals):
        positive = [v for v in duals['trip'].values() if v > 1e-9]
        return max(1.0, sum(positive) / len(positive))

    def s_plug(self, duals):
        return max([1e-3, self.charge_kw / 60.0 * self.price_max] + list(duals['plug'].values()))

    def test_modified_duals_theorem1_and_alpha_update(self):
        from integer_pricing import M_SATURATED
        found = self.probe([[0], []])
        records, g = found['records'], self.GAMMA
        self.assertEqual(records[0]['trips'], [0, 1])  # seed (0,1)@A
        # --- Ĵ = {(0,1)@A}: S = 1, trips 2, 3 uncovered, A's charging minutes saturated
        run = found['runs'][0]
        call, duals = run['calls'][0], run['s_duals']
        saturated = {(s, m) for s, m, _c in records[0]['capacity_occupancy']}
        self.assertTrue(saturated)
        self.assertEqual(run['log']['uncovered'], [2, 3])
        self.assertEqual(run['log']['saturated_minutes'], len(saturated))
        for k in saturated:  # Theorem 1 static penalty on Î_p1
            self.assertEqual(call['cap'][k], M_SATURATED)
        for k, lam in duals['plug'].items():  # Î_p0, round 0: γ·λ̄ only (lazy β)
            if k not in saturated:
                self.assertAlmostEqual(call['cap'].get(k, 0.0), g * lam, places=9)
        beta = self.BETA0 * self.s_trip(duals)
        for t in (0, 1):  # Î_c1: γ·ū, no penalty (Theorem 1 needs no restriction on covered rows)
            self.assertAlmostEqual(call['trip'][t], g * duals['trip'][t], places=6)
        for t in (2, 3):  # Î_c0: γ·ū + β0
            self.assertAlmostEqual(call['trip'][t], g * duals['trip'][t] + beta, places=6)
        self.assertAlmostEqual(call['terminal'], g * duals['energy'], places=9)  # target 0: no β_E
        self.assertAlmostEqual(call['route'], g * duals['fleet'], places=9)
        self.assertTrue(run['generated'])
        for i in run['generated']:  # every kept repair column respects Theorem 1
            self.assertFalse(saturated & {(s, m) for s, m, _c in records[i]['capacity_occupancy']}, i)
        self.assertIn([2, 3], [records[i]['trips'] for i in run['generated']])
        # --- Ĵ = ∅: S = 2. Round 0's column covers N/S = 1/2 of what it should, so after the round
        # β·3 on the trips it misses and on its plug minutes (use 1 > residual·N/S = 1/2), β/3 on the
        # trips it covers (§4.2 l.1466-1474).
        run = found['runs'][1]
        self.assertEqual(run['log']['slots'], 2)
        self.assertGreaterEqual(len(run['calls']), 2)
        first = records[run['log']['rounds'][0]['column']]
        duals0, duals1 = run['s_duals'], found['resolves'][run['calls'][1]['resolve']]
        beta = self.BETA0 * self.s_trip(duals0)
        second = run['calls'][1]
        for t in (0, 1, 2, 3):
            expected = beta / 3 if t in first['trips'] else beta * 3
            self.assertAlmostEqual(second['trip'][t] - g * duals1['trip'].get(t, 0.0), expected, places=6)
        beta_plug = self.BETA0 * self.s_plug(duals0)
        for s, m, _c in first['capacity_occupancy']:
            self.assertAlmostEqual(second['cap'][(s, m)] - g * duals1['plug'].get((s, m), 0.0),
                                   3 * beta_plug, places=6)
        # --- the incremental [REP] model equals one built from scratch on the grown pool
        self.assertGreater(len(records), 20)
        self.assertEqual(found['pool'], found['fresh'])

    def test_dynamic_penalties_never_outbid_the_static_one(self):
        from integer_pricing import BETA_SHARE, M_SATURATED
        found = self.probe([[0], [], [2]], beta0=1e5)  # β0·s_trip ≈ 1e9 per trip without the cap
        records = found['records']
        for run in found['runs']:
            saturated = {(s, m) for i in run['partial'] for s, m, _c in records[i]['capacity_occupancy']}
            uncovered = run['log']['uncovered']
            terms = len(uncovered) + (1 if run['log']['energy_gap_kwh'] > 1e-6 else 0)
            for call in run['calls']:
                duals = found['resolves'][call['resolve']]
                incentive = sum(call['trip'][t] - self.GAMMA * duals['trip'].get(t, 0.0) for t in uncovered)
                incentive += (call['terminal'] - self.GAMMA * duals['energy']) * self.net_g
                if saturated:  # a route can never collect enough β to pay for one saturated minute
                    self.assertLessEqual(incentive, BETA_SHARE * M_SATURATED * (1 + 1e-9))
                    self.assertLessEqual(max(call['trip'][t] - self.GAMMA * duals['trip'].get(t, 0.0)
                                             for t in uncovered), BETA_SHARE * M_SATURATED / terms * (1 + 1e-9))
                for k, v in call['cap'].items():
                    if k in saturated:
                        self.assertEqual(v, M_SATURATED)
                    else:
                        self.assertLessEqual(v - self.GAMMA * duals['plug'].get(k, 0.0),
                                             BETA_SHARE * M_SATURATED * (1 + 1e-9))
            if saturated:
                self.assertNotEqual(run['log']['stop'], 'no_admissible_column')


def pool_rows(pool):
    """Sorted (name, sense, rhs, [(column index, coefficient)]) rows of a PoolMIP (slacks dropped), objective."""
    pool.m.update()
    index = {v.index: i for i, v in enumerate(pool.x)}
    rows = []
    for c in pool.m.getConstrs():
        expr = pool.m.getRow(c)
        rows.append((c.ConstrName, c.Sense, c.RHS, sorted(
            (index[expr.getVar(j).index], expr.getCoeff(j)) for j in range(expr.size())
            if expr.getVar(j).index in index)))
    return dict(rows=sorted(rows), obj=[v.Obj for v in pool.x])


if __name__ == '__main__':
    unittest.main()
