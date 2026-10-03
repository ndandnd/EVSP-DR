"""Tests for src/stabilization.py (automatic Wentges / directional smoothing, partial pricing)."""
import json
import math
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_terminal_energy_cg  # noqa: F401,E402  (sets zero start fee like the campaign)
from audit_giro_known_columns import DEPOT, STATIONS  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork  # noqa: E402
from utils_v2 import base_station_name  # noqa: E402
import stabilization as stab  # noqa: E402
from stabilization import (  # noqa: E402
    Stabilizer, add_columns, alpha_update, f_decr, f_incr, misprice_alpha, parse_smoothing,
    resolve_partial_pricing)
from test_capacity_event_pricer import (  # noqa: E402
    A, B, BA, KW, PLUGS, contested_problem, flat_prices, prices, problem)

C = STATIONS[3]
BC = base_station_name(C)
STAGGER_PLUGS = {**PLUGS, BC: 2}
TIMING = {'elapsed_s', 'lp_seconds', 'pricing_seconds', 'pricing_call_seconds', 'cg_seconds', 'seconds'}


def staggered_problem(n=4, gap=10):
    """n buses (out trip 190 kWh, back trip 100 kWh) with overlapping 30-minute charging windows and
    three stations: cheap single-plug A, single-plug B, two-plug C.  Plug rows bind and CG needs
    10-30 iterations, so smoothing / alpha updates / mis-pricings actually occur."""
    adj = {DEPOT: []}
    trips, st, en, energy = [], {}, {}, {}
    for i in range(n):
        o, r = 2 * i, 2 * i + 1
        trips += [o, r]
        st[o], en[o], energy[o] = gap * i, gap * i + 10, 190.0
        st[r], en[r], energy[r] = gap * i + 40, gap * i + 50, 100.0
        adj[DEPOT].append((o, 0.0, 0.0, 'depot_trip'))
        adj[o] = [(s, 0.0, 0.0, 'trip_station') for s in (A, B, C)] + [(DEPOT, 0.0, 0.0, 'trip_depot')]
        adj[r] = [(DEPOT, 0.0, 0.0, 'trip_depot')]
    for s in (A, B, C):
        adj[s] = [(2 * i + 1, 0.0, 0.0, 'station_trip') for i in range(n)] + [(DEPOT, 0.0, 0.0, 'station_depot')]
    return SimpleNamespace(trips=tuple(trips), start_min=st, end_min=en, trip_energy=energy, adjacency=adj)


def staggered_prices():
    vals = {A: 0.05, B: 0.10, C: 0.15}
    return {s.rsplit('_', 1)[0]: {h: vals.get(s, 0.2) + 0.01 * (h % 3) for h in range(27)} for s in STATIONS}


# (name, problem factory, prices factory, plugs, target, fleet cap)
CASES = {
    'contested': (contested_problem, flat_prices, PLUGS, 0.0, 2),
    'problem_t0': (problem, prices, PLUGS, 0.0, 2),
    'problem_t150': (problem, prices, PLUGS, 150.0, 2),
    'staggered4': (lambda: staggered_problem(4, 10), staggered_prices, STAGGER_PLUGS, 0.0, 4),
}


def run_case(name, tmp, tag, runner=None, **kwargs):
    if runner is None:
        from run_capacity_terminal_cg import run as runner
    factory, price_factory, plugs, target, cap = CASES[name]
    net = CapacityTerminalNetwork(factory(), price_factory(), plugs=plugs, **KW)
    out = Path(tmp) / tag
    res = runner(net, out, target=target, fleet_cap=cap, cg_seconds=120, mip_seconds=20, **kwargs)
    return res, out


def strip(obj):
    if isinstance(obj, dict):
        return {k: strip(v) for k, v in obj.items() if k not in TIMING}
    if isinstance(obj, list):
        return [strip(v) for v in obj]
    return obj


def record(trips, energy, stops=()):
    return {'trips': list(trips), 'terminal_energy_kwh': energy, 'cost': 0.0,
            'expanded_grid_charging_stops': {'stations': [s for s, _a, _b in stops],
                                             'cst': [a for _s, a, _b in stops], 'cet': [b for _s, _a, b in stops]}}


class AlphaRuleTests(unittest.TestCase):
    """Hand-computed checks of the Pessoa et al. (2018) alpha schedule and the subgradient."""

    def setUp(self):
        # K = 2, trips {0, 1}, E = 100, station A has 1 plug, generated plug rows A:10, A:11, A:12
        self.s = Stabilizer(trips=(0, 1), target=100.0, fleet_cap=2, plugs={BA: 1, 'PARX': None})
        self.keys = [(BA, 10), (BA, 11), (BA, 12)]
        # column z: covers trip 0 only, returns 50 kWh, charges at A over [10, 12) -> occupies minutes 10, 11
        self.z = record([0], 50.0, [(A, 10.0, 12.0)])

    def test_subgradient_hand_computed(self):
        g = self.s.subgradient(self.z, self.keys)
        # g_t = 1 - K[t in z]; g_beta = E - K e_z; g_gamma = 0; g_k = K occ_k - P_k
        self.assertEqual(g[0], {0: -1.0, 1: 1.0})
        self.assertEqual(g[1], 0.0)
        self.assertEqual(g[2], 0.0)
        self.assertEqual(g[3], {(BA, 10): 1.0, (BA, 11): 1.0, (BA, 12): -1.0})
        g0 = self.s.subgradient(None, self.keys)  # min rc >= 0: x = 0, g = b
        self.assertEqual(g0, ({0: 1.0, 1: 1.0}, 100.0, 2.0, {k: -1.0 for k in self.keys}))

    def test_alpha_update_hand_computed(self):
        g = self.s.subgradient(self.z, self.keys)
        pi_in = ({0: 10.0, 1: 20.0}, 0.0, 0.0, {})
        # d = pi_out - pi_in = ({0: 2, 1: -1}, 0.5, -1, {A10: 3, A12: 1});
        # g.d = (-1)(2) + (1)(-1) + 0(0.5) + 0(-1) + (1)(3) + (-1)(1) = -1  -> angle > 90 deg -> increase
        pi_out = ({0: 12.0, 1: 19.0}, 0.5, -1.0, {(BA, 10): 3.0, (BA, 12): 1.0})
        alpha, inner = alpha_update(0.5, g, pi_in, pi_out)
        self.assertAlmostEqual(inner, -1.0)
        self.assertAlmostEqual(alpha, 0.55)            # f_incr: 0.5 + 0.1 * (1 - 0.5)
        # lambda_A10 = 5 -> g.d = -2 - 1 + 5 - 1 = +1 -> angle < 90 deg -> decrease by 0.1
        pi_out2 = ({0: 12.0, 1: 19.0}, 0.5, -1.0, {(BA, 10): 5.0, (BA, 12): 1.0})
        alpha, inner = alpha_update(0.5, g, pi_in, pi_out2)
        self.assertAlmostEqual(inner, 1.0)
        self.assertAlmostEqual(alpha, 0.4)
        # x = 0 at the sep point: g = b = (1, 1, 100, 2, -1, -1, -1); g.d = 2 - 1 + 50 - 2 - 3 - 1 = 45
        alpha, inner = alpha_update(0.5, self.s.subgradient(None, self.keys), pi_in, pi_out)
        self.assertAlmostEqual(inner, 45.0)
        self.assertAlmostEqual(alpha, 0.4)
        # no direction -> unchanged
        self.assertEqual(alpha_update(0.3, g, pi_in, pi_in), (0.3, 0.0))
        self.assertAlmostEqual(f_incr(0.9), 0.91)
        self.assertEqual(f_decr(0.05), 0.0)

    def test_mispricing_schedule(self):
        self.assertEqual([round(misprice_alpha(0.8, k), 12) for k in range(1, 7)], [0.8, 0.6, 0.4, 0.2, 0.0, 0.0])
        self.assertEqual(misprice_alpha(0.5, 2), 0.0)
        # through the stabilizer: a pricer that never finds a column outside the true point
        s = Stabilizer(trips=(0, 1), target=0.0, fleet_cap=2, plugs={BA: 1})
        pi_in = ({0: 0.0, 1: 0.0}, 0.0, 0.0, {})
        true = ({0: 10.0, 1: 10.0}, 1.0, 0.0, {(BA, 3): 2.0})
        s.center, s.best_bound, s.alpha = pi_in, -1e9, 0.8
        seen = []

        def price_at(point):
            seen.append(point)
            return []
        batch, info, exact = s.price(true, price_at, 'auto', 1e-6, plug_keys=[(BA, 3)])
        self.assertTrue(exact)
        self.assertIs(seen[-1], true)
        self.assertEqual(info['smoothing_passes'], 5)
        self.assertTrue(info['smoothing_mispriced'])
        for point, a in zip(seen[:-1], (0.8, 0.6, 0.4, 0.2)):
            self.assertAlmostEqual(point[0][0], (1 - a) * 10.0)
            self.assertAlmostEqual(point[1], 1 - a)
            self.assertAlmostEqual(point[3][(BA, 3)], (1 - a) * 2.0)

    def test_smoothed_success_is_not_reported_exact(self):
        """A smoothed pass that finds a truly negative column ends the iteration WITHOUT an exact
        pass: the flag must say so (the driver's duplicate rule and certificate rely on it) and the
        batch must carry the TRUE reduced cost, not the smoothed one."""
        s = Stabilizer(trips=(0, 1), target=0.0, fleet_cap=2, plugs={BA: 1})
        true = ({0: 10.0, 1: 10.0}, 1.0, 0.0, {(BA, 3): 2.0})
        seen = []

        def price_at(point):
            seen.append(point)
            return [{'rc': -1.0, 'record': record([0], 0.0)}]   # true rc = 0 - 10 - 1 * 0 - 0 = -10
        s.center, s.best_bound, s.alpha = ({0: 0.0, 1: 0.0}, 0.0, 0.0, {}), -1e9, 0.8
        batch, info, exact = s.price(true, price_at, 'auto', 1e-6, plug_keys=[(BA, 3)])
        self.assertFalse(exact)
        self.assertFalse(info['smoothing_exact_pass'])
        self.assertEqual(len(seen), 1)
        self.assertIsNot(seen[0], true)
        self.assertEqual(info['smoothing_passes'], 1)
        self.assertAlmostEqual(batch[0]['rc'], -10.0)
        # the legacy fixed-alpha path reports the same
        s2 = Stabilizer(trips=(0, 1), target=0.0, fleet_cap=2, plugs={BA: 1})
        s2.center, s2.best_bound = ({0: 0.0, 1: 0.0}, 0.0, 0.0, {}), -1e9
        batch, _info, exact = s2.price(true, price_at, 0.5, 1e-6)
        self.assertFalse(exact)
        self.assertAlmostEqual(batch[0]['rc'], -10.0)

    def test_deadline_ends_mispricing_sequence_on_true_duals(self):
        """Past the CG deadline the alpha~ walk (here ceil(1/0.05) = 20 calls) is cut short: the
        next call prices the true duals, so the iteration still ends on an exact pass."""
        s = Stabilizer(trips=(0, 1), target=0.0, fleet_cap=2, plugs={BA: 1})
        true = ({0: 10.0, 1: 10.0}, 1.0, 0.0, {(BA, 3): 2.0})
        seen = []

        def price_at(point):
            seen.append(point)
            return []
        s.center, s.best_bound, s.alpha = ({0: 0.0, 1: 0.0}, 0.0, 0.0, {}), -1e9, 0.95
        batch, info, exact = s.price(true, price_at, 'auto', 1e-6, plug_keys=[(BA, 3)],
                                     deadline=time.monotonic() - 1.0)
        self.assertTrue(exact)
        self.assertEqual(len(seen), 2)               # the alpha_t pass, then the true-dual pass
        self.assertIs(seen[-1], true)
        self.assertTrue(info['smoothing_deadline_exact'])
        self.assertEqual(info['smoothing_passes'], 2)
        # without a deadline the same state walks the full schedule
        seen.clear()
        s.center, s.best_bound, s.alpha = ({0: 0.0, 1: 0.0}, 0.0, 0.0, {}), -1e9, 0.95
        _batch, info, exact = s.price(true, price_at, 'auto', 1e-6, plug_keys=[(BA, 3)])
        self.assertTrue(exact)
        self.assertEqual(len(seen), 20)
        self.assertNotIn('smoothing_deadline_exact', info)

    def test_cli_parsers_and_partial_add(self):
        self.assertEqual(parse_smoothing('auto'), 'auto')
        self.assertEqual(parse_smoothing('0.5'), 0.5)
        self.assertRaises(ValueError, parse_smoothing, '1.0')
        plugs = {'2190L': 1, '3127L': 2, 'PARX': None}
        self.assertEqual(resolve_partial_pricing('auto', plugs), 1)
        self.assertEqual(resolve_partial_pricing('3', plugs), 3)
        self.assertIsNone(resolve_partial_pricing('0', plugs))
        self.assertIsNone(resolve_partial_pricing(None, plugs))
        batch = [{'rc': -3, 'record': 'a'}, {'rc': -2, 'record': 'dup'}, {'rc': -1, 'record': 'b'},
                 {'rc': -0.5, 'record': 'c'}]
        added = []

        def add(r):
            if r == 'dup':
                return False
            added.append(r)
            return True
        self.assertEqual(add_columns(batch, add, 1e-6, 2), 2)   # duplicates do not count
        self.assertEqual(added, ['a', 'b'])
        added.clear()
        self.assertEqual(add_columns(batch, add, 1e-6, None), 3)
        self.assertEqual(added, ['a', 'b', 'c'])


class DirectionalSmoothingTests(unittest.TestCase):
    """Pessoa et al. Table 2 (l.678-686) computed by hand: K = 1, E = 0, trips {0, 1}, one plug row A:10."""

    def setUp(self):
        self.s = Stabilizer(trips=(0, 1), target=0.0, fleet_cap=1, plugs={BA: 1}, directional=True)
        self.keys = [(BA, 10)]
        self.pi_in = ({0: 0.0, 1: 0.0}, 0.0, 0.0, {})

    def assertPoint(self, got, expected):
        self.assertEqual(set(got[0]), set(expected[0]))
        for t in expected[0]:
            self.assertAlmostEqual(got[0][t], expected[0][t])
        self.assertAlmostEqual(got[1], expected[1])
        self.assertAlmostEqual(got[2], expected[2])
        self.assertEqual(set(got[3]), set(expected[3]))

    def test_rotation_step_length_and_projection(self):
        # centre column covers trip 0, returns 0 kWh, no plug: g_in = (0, 1 | 0 | 0 | A10: -1), |g_in| = sqrt 2
        self.s.center_column = record([0], 0.0)
        pi_out = ({0: 2.0, 1: 2.0}, 0.0, 0.0, {})      # d = (2, 2, 0, 0, 0), |d| = 2 sqrt 2, g.d = 2
        point, beta = self.s.directional_point(self.pi_in, pi_out, 0.5, self.keys)
        self.assertAlmostEqual(beta, 0.5)               # cos gamma = 2 / (sqrt 2 * 2 sqrt 2)
        # pi_g = pi_in + g |d|/|g| = (0, 2 | 0 | 0 | -2); rho = (pi_g + pi_out)/2 = (1, 2 | 0 | 0 | -1)
        # |pi~ - pi_in| = |(1, 1)| = sqrt 2; |rho - pi_in| = sqrt 6 -> step 1/sqrt 3; lambda < 0 projected away
        r3 = 1 / math.sqrt(3)
        self.assertPoint(point, ({0: r3, 1: 2 * r3}, 0.0, 0.0, {}))

    def test_projection_clips_positive_fleet_dual(self):
        # no centre column (min rc >= 0): g_in = b = (1, 1 | E=0 | K=1 | -P=-1), |g_in| = 2
        self.s.center_column = None
        pi_out = ({0: 4.0, 1: 3.0}, 0.0, 0.0, {})      # d = (4, 3, ...), |d| = 5, g.d = 7 -> beta = 7/10
        point, beta = self.s.directional_point(self.pi_in, pi_out, 0.5, self.keys)
        self.assertAlmostEqual(beta, 0.7)
        # pi_g = pi_in + g * 5/2 = (2.5, 2.5 | 0 | 2.5 | -2.5)
        # rho = 0.7 pi_g + 0.3 pi_out = (2.95, 2.65 | 0 | 1.75 | -1.75)   (beta weights pi_g, not pi_out)
        # step = |pi~ - pi_in| / |rho - pi_in| = 2.5 / sqrt(21.85); gamma = 1.75 step > 0 is clipped to 0
        # (fleet row is <=) and the negative plug dual is dropped
        step = 2.5 / math.sqrt(2.95 ** 2 + 2.65 ** 2 + 2 * 1.75 ** 2)
        self.assertPoint(point, ({0: 2.95 * step, 1: 2.65 * step}, 0.0, 0.0, {}))

    def test_obtuse_angle_falls_back_to_wentges(self):
        self.s.center_column = record([0], 0.0)        # g_in = (0, 1 | 0 | 0 | -1)
        pi_out = ({0: 2.0, 1: 0.0}, 0.0, 0.0, {})      # g.d = 0 -> beta = cos 90 deg = 0
        point, beta = self.s.directional_point(self.pi_in, pi_out, 0.5, self.keys)
        self.assertEqual(beta, 0.0)
        self.assertPoint(point, self.s.mix(self.pi_in, pi_out, 0.5))
        self.assertPoint(point, ({0: 1.0, 1: 0.0}, 0.0, 0.0, {}))

    def test_run_rejects_directional_without_auto(self):
        from run_capacity_terminal_cg import run
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run(None, Path(tmp) / 'x', target=0.0, fleet_cap=1, cg_seconds=1, mip_seconds=1,
                    smoothing=0.5, directional=True)


class SupergradientTests(unittest.TestCase):
    def test_subgradient_is_supergradient_of_exact_lagrangian(self):
        """L(pi') <= L(pi) + g(pi) . (pi' - pi) with L evaluated by the exact capacity pricer."""
        for name in ('problem_t150', 'contested'):
            factory, price_factory, plugs, _target, cap = CASES[name]
            target = 120.0
            net = CapacityTerminalNetwork(factory(), price_factory(), plugs=plugs, **KW)
            s = Stabilizer(trips=net.problem.trips, target=target, fleet_cap=cap, plugs=plugs)
            rng = random.Random(3)
            keys = [(BA, m) for m in range(0, 60, 3)] + [(base_station_name(B), m) for m in range(0, 60, 4)]

            def point():
                return ({t: rng.uniform(5e4, 1.6e5) for t in net.problem.trips}, rng.choice([0.0, 0.1, 0.4]),
                        rng.choice([0.0, -50.0]), {k: rng.choice([0.5, 5.0, 40.0]) for k in rng.sample(keys, 8)})

            def evaluate(p):
                batch = net.capacity_terminal_batch(p[0], p[3], terminal_dual=p[1], route_dual=p[2], limit=1)
                rc = batch[0]['rc'] if batch else 0.0
                return s.lagrangian(p, rc), (batch[0]['record'] if batch and rc < 0 else None)
            negative = 0
            for _ in range(12):
                p = point()
                value, column = evaluate(p)
                negative += column is not None
                g = s.subgradient(column, keys)
                for _ in range(3):
                    q = point()
                    q_value, _ = evaluate(q)
                    self.assertLessEqual(q_value, value + stab.dot(g, stab.diff(q, p)) + 1e-5 * max(1, abs(value)))
            self.assertGreater(negative, 0, name)


# fixtures whose phase-I columns legitimately change under zero-real-cost phase-I pricing (09495a53)
PHASE_ONE_CHANGED = {'problem_t150'}


class LegacyBitIdentityTests(unittest.TestCase):
    """smoothing off (0) and fixed alpha must reproduce the pre-refactor driver (frozen copy) exactly."""

    def test_off_and_fixed_alpha_bit_identical_to_40c531a1(self):
        import legacy_capacity_cg_40c531a1 as legacy
        for name in ('contested', 'problem_t150', 'staggered4'):
            for alpha in (0.0, 0.5):
                with tempfile.TemporaryDirectory() as tmp:
                    kw = dict(smoothing=alpha, dive_seconds=30 if name == 'contested' else 0.0)
                    old, old_out = run_case(name, tmp, 'old', runner=legacy.run, **kw)
                    new, new_out = run_case(name, tmp, 'new', **kw)
                    msg = f'{name} alpha={alpha}'
                    if name in PHASE_ONE_CHANGED:
                        # 09495a53 prices phase I with zero real cost, so phase-I columns may take a
                        # different (equally feasible) charging window. Phase II reprices from the true
                        # costs: certificate, LP bound and final MIP must still match the legacy driver.
                        self.assertTrue(old['cg_pricing_certified'] and new['cg_pricing_certified'], msg)
                        self.assertAlmostEqual(old['weighted_full_graph_capacity_lp_lower_bound'],
                                               new['weighted_full_graph_capacity_lp_lower_bound'], places=6, msg=msg)
                        self.assertAlmostEqual(old['charging_stage']['cost'], new['charging_stage']['cost'],
                                               places=6, msg=msg)
                        self.assertEqual(old['fleet_stage']['buses'], new['fleet_stage']['buses'], msg)
                        continue
                    self.assertEqual((old_out / 'columns.jsonl').read_bytes(), (new_out / 'columns.jsonl').read_bytes(), msg)
                    for f in ('iterations.json', 'summary.json', 'dive.json', 'selected_routes.json'):
                        if (old_out / f).exists() or (new_out / f).exists():
                            self.assertEqual(strip(json.loads((old_out / f).read_text())),
                                             strip(json.loads((new_out / f).read_text())), f'{msg} {f}')
                    self.assertEqual(strip(old), strip(new), msg)


class AutoSmoothingCGTests(unittest.TestCase):
    def test_auto_smoothing_reaches_same_certified_lp(self):
        for name in CASES:
            with tempfile.TemporaryDirectory() as tmp:
                ref, _ = run_case(name, tmp, 'off')
                self.assertTrue(ref['cg_pricing_certified'], (name, ref['cg_stop']))
                variants = {'auto': dict(smoothing='auto'),
                            'auto_directional': dict(smoothing='auto', directional=True),
                            'partial_min_plugs': dict(partial_pricing=resolve_partial_pricing('auto', CASES[name][2])),
                            'auto_partial': dict(smoothing='auto', partial_pricing=2)}
                for tag, kw in variants.items():
                    res, out = run_case(name, tmp, tag, **kw)
                    msg = f'{name} {tag}'
                    self.assertTrue(res['cg_pricing_certified'], (msg, res['cg_stop']))
                    self.assertAlmostEqual(res['last_iteration']['rmp_objective'],
                                           ref['last_iteration']['rmp_objective'], places=5, msg=msg)
                    self.assertAlmostEqual(res['weighted_full_graph_capacity_lp_lower_bound'],
                                           ref['weighted_full_graph_capacity_lp_lower_bound'], places=5, msg=msg)
                    self.assertEqual(res['selected_plug_violations'], {}, msg)
                    hist = json.loads((out / 'iterations.json').read_text())
                    # every Lagrangian bound recorded (smoothed, directional or exact points) is a
                    # valid lower bound on the certified LP and the incumbent never decreases
                    lp = ref['last_iteration']['rmp_objective']
                    bounds = [h['lagrangian_bound'] for h in hist if h.get('lagrangian_bound') is not None]
                    self.assertTrue(bounds, msg)
                    for b in bounds:
                        self.assertLessEqual(b, lp + 1e-6 * max(1.0, abs(lp)), msg)
                    self.assertTrue(all(b2 >= b1 for b1, b2 in zip(bounds, bounds[1:])), msg)
                    last = [h for h in hist if 'min_reduced_cost' in h][-1]
                    if kw.get('smoothing') == 'auto' and last['phase'] == 'combined-cost':
                        # the certificate was issued on a true-dual pricing pass
                        self.assertTrue(last['smoothing_exact_pass'], msg)
                    if kw.get('partial_pricing'):
                        self.assertTrue(all(h['columns_added'] <= kw['partial_pricing']
                                            for h in hist if 'columns_added' in h), msg)

    def test_auto_smoothing_adapts_alpha_on_contested_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            res, out = run_case('staggered4', tmp, 'auto', smoothing='auto')
            hist = [h for h in json.loads((out / 'iterations.json').read_text()) if 'smoothing_alpha' in h]
        alphas = {round(h['smoothing_alpha'], 9) for h in hist}
        self.assertGreater(len(alphas), 2, 'alpha must move away from alpha_0 = 0.5')
        self.assertTrue(any(h['smoothing_passes'] > 1 for h in hist), 'expected at least one mis-pricing sequence')
        for h in hist:
            if h['smoothing_mispriced'] and not h.get('smoothing_first_point_exact'):
                # mis-pricing => g_sep . (pi_out - pi_in) >= 0 => alpha decreases (Pessoa et al. Sec. 4)
                self.assertGreaterEqual(h['smoothing_subgradient_inner'], -1e-6 * max(1.0, abs(h['lagrangian_bound'])))
                self.assertLess(h['smoothing_alpha_next'], h['smoothing_alpha'] + 1e-12)
        self.assertTrue(res['cg_pricing_certified'])

    def test_duplicate_only_smoothed_pass_forces_exact_pass(self):
        """A smoothed pass whose negative columns all exist already is no proof: the driver must
        re-price at the true duals before certifying."""
        original = Stabilizer.price
        state = {'calls': 0, 'record': None, 'injected': False}

        def patched(self, true, price_at, mode, rc_eps, plug_keys=(), deadline=None):
            batch, info, exact = original(self, true, price_at, mode, rc_eps, plug_keys, deadline)
            state['calls'] += 1
            if state['record'] is None and batch:
                state['record'] = batch[0]['record']
            elif state['calls'] >= 3 and not state['injected'] and state['record'] is not None:
                state['injected'] = True
                return [{'rc': -1e-3, 'record': state['record']}], info, False
            return batch, info, exact
        with tempfile.TemporaryDirectory() as tmp:
            ref, _ = run_case('contested', tmp, 'off')
            Stabilizer.price = patched
            try:
                res, out = run_case('contested', tmp, 'patched', smoothing='auto')
            finally:
                Stabilizer.price = original
            hist = json.loads((out / 'iterations.json').read_text())
        self.assertTrue(state['injected'])
        self.assertTrue(any(h.get('forced_exact_pass') for h in hist))
        self.assertTrue(res['cg_pricing_certified'], res['cg_stop'])
        self.assertAlmostEqual(res['last_iteration']['rmp_objective'], ref['last_iteration']['rmp_objective'], places=5)


if __name__ == '__main__':
    unittest.main()
