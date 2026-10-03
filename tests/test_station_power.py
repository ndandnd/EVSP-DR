"""Station-specific charging power (PARX60): brute-force pricing, aliases, replay rejection, metadata."""
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import run_terminal_energy_cg  # noqa: F401,E402  (zero start fee, as the campaign)
from audit_giro_known_columns import DEPOT, STATIONS  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork, occupied_range  # noqa: E402
from config import BUS_COST_KX, CHARGE_START_COST  # noqa: E402
from event_pricer_network import _window_cost  # noqa: E402
from expanded_path_realization import blocks_from_continuous_stops  # noqa: E402
from run_exact_pool_mip import validate_injected_route  # noqa: E402
from station_power import StationPower, parse_station_kw, rate  # noqa: E402
from terminal_energy_pricer import TerminalEnergyNetwork  # noqa: E402
from utils_v2 import base_station_name  # noqa: E402

A, B = STATIONS[0], STATIONS[1]            # 2190L_0, 4808_0
PARX = next(s for s in STATIONS if base_station_name(s) == 'PARX')   # PARX_1 (depot charger alias)
BA, BB = base_station_name(A), base_station_name(B)
KW = dict(soc_step=30, block_min=30, g_kwh=240, charge_kw=240, reserve_kwh=0)
PLUGS = {BA: 1, BB: 1, 'PARX': None}


def problem(stations=(A, B), gap=170.0):
    """Trip 0 (190 kWh) -> station -> trip 1 (100 kWh); 'gap' minutes between the trips."""
    adj = {DEPOT: [(0, 0.0, 0.0, 'depot_trip')],
           0: [(s, 3.0, 1.0, 'trip_station') for s in stations] + [(DEPOT, 0.0, 0.0, 'trip_depot')],
           1: [(DEPOT, 0.0, 0.0, 'trip_depot')]}
    for s in stations:
        adj[s] = [(1, 2.0, 1.0, 'station_trip'), (DEPOT, 0.0, 0.0, 'station_depot')]
    return SimpleNamespace(trips=(0, 1), start_min={0: 0.0, 1: 10.0 + gap}, end_min={0: 10.0, 1: 20.0 + gap},
                           trip_energy={0: 190.0, 1: 100.0}, adjacency=adj)


def prices():
    curve = {h: 0.05 + 0.03 * ((h * 7) % 5) for h in range(27)}
    other = {h: 0.06 + 0.02 * ((h * 3) % 4) for h in range(27)}
    return {s.rsplit('_', 1)[0]: (curve if s == A else other) for s in STATIONS}


def brute_rc(stations, overrides, cap_duals, alpha, beta, gamma, gap=170.0, step=0.25):
    """Independent enumeration: every route, every window start on a fine grid, per-station power."""
    power = StationPower(KW['charge_kw'], overrides)
    best = math.inf
    for single in stations:
        net = TerminalEnergyNetwork(problem((single,), gap), prices(), arc_mode='explicit',
                                    station_kw=overrides, **KW)

        def visit(node, actions, out):
            for _cost, energy, terminal in net.terminal_options.get(node, []):
                out.append((actions + [terminal], energy))
            for target, _cost, _dual, action in net.out[node]:
                if target != net.SINK:
                    visit(target, actions + [action], out)
        routes = []
        visit(0, [], routes)
        for actions, energy in routes:
            total = 0.0
            for a in actions:
                if a['kind'] != 'charge':
                    continue
                kw = power.kw(a['station'])
                duration = a['kwh'] * 60.0 / kw
                hi = a['deadline_min'] - duration
                starts = {a['arrival_min'], hi}
                t = a['arrival_min']
                while t <= hi + 1e-9:
                    starts.add(t)
                    t += step
                for m in range(int(a['arrival_min']) - 2, int(a['deadline_min']) + 2):
                    starts.update({m + 1.0, m - duration})
                for h in range(27):
                    starts.update({60.0 * h, 60.0 * h - duration})
                vals = []
                for s in starts:
                    if a['arrival_min'] - 1e-9 <= s <= hi + 1e-9:
                        c = _window_cost(a['station'], s, duration, a['kwh'], net.prices, kw)
                        first, last = occupied_range(s, s + duration)
                        c += sum(cap_duals.get((base_station_name(a['station']), m), 0.0)
                                 for m in range(first, last + 1))
                        vals.append(c + CHARGE_START_COST)
                if not vals:
                    total = None
                    break
                total += min(vals)
            if total is None:
                continue
            trips = [a['trip'] for a in actions if a['kind'] == 'source'] + \
                    [a['next_trip'] for a in actions if a.get('next_trip') is not None]
            best = min(best, BUS_COST_KX + total - sum(alpha[t] for t in trips) - beta * energy - gamma)
    return best


class StationPowerUnitTests(unittest.TestCase):
    def test_aliases_record_and_scalar_refusal(self):
        p = StationPower(240, {'PARX_0': 60})
        self.assertEqual(p.kw('PARX_1'), 60.0)
        self.assertEqual(p.kw('PARX'), 60.0)
        self.assertEqual(p.kw('2190L_0'), 240.0)
        self.assertEqual(p.record(), {'charge_kw': 240.0, 'station_kw': {'PARX': 60.0}})
        with self.assertRaises(TypeError):
            float(p)                      # no silent fallback to one global rate
        self.assertEqual(StationPower.from_mapping(p.record()), p)
        self.assertEqual(rate(p.record(), 'PARX_1'), 60.0)
        self.assertEqual(rate(350.0, 'PARX_1'), 350.0)

    def test_uniform_map_is_scalar_and_records_like_legacy(self):
        for overrides in (None, {}, {'PARX': 240}):
            p = StationPower(240, overrides)
            self.assertTrue(p.uniform)
            self.assertEqual(float(p), 240.0)
            self.assertEqual(p.record(), {'charge_kw': 240.0})

    def test_parse_and_validation(self):
        self.assertEqual(parse_station_kw('PARX=60'), {'PARX': 60.0})
        self.assertEqual(parse_station_kw('PARX=60, JON_A=150'), {'PARX': 60.0, 'JON_A': 150.0})
        self.assertEqual(parse_station_kw('{"PARX": 60}'), {'PARX': 60.0})
        self.assertEqual(parse_station_kw(None), {})
        with self.assertRaises(ValueError):
            parse_station_kw('PARX')
        with self.assertRaises(ValueError):
            StationPower(240, {'PARX': 0})


class MixedRatePricingTests(unittest.TestCase):
    def test_uniform_override_equals_legacy_network(self):
        alpha = {0: 100030.0, 1: 100020.0}
        legacy = CapacityTerminalNetwork(problem(), prices(), plugs=PLUGS, **KW)
        same = CapacityTerminalNetwork(problem(), prices(), plugs=PLUGS, station_kw={'PARX': 240}, **KW)
        for duals in ({}, {(BA, 30): 5.0, (BB, 40): 2.0}):
            a = legacy.capacity_terminal_batch(alpha, duals, terminal_dual=0.1)
            b = same.capacity_terminal_batch(alpha, duals, terminal_dual=0.1)
            self.assertEqual([round(x['rc'], 9) for x in a], [round(x['rc'], 9) for x in b])

    def test_random_duals_against_bruteforce_with_slow_station(self):
        overrides = {BA: 60}          # A charges at 60 kW, B at the 240 kW default
        net = CapacityTerminalNetwork(problem(), prices(), plugs=PLUGS, station_kw=overrides, **KW)
        rng = random.Random(3)
        alpha = {0: 100030.0, 1: 100020.0}
        for trial in range(20):
            duals = {}
            for station in (BA, BB):
                for _ in range(rng.randint(0, 25)):
                    m = rng.randint(5, 200)
                    duals[(station, m)] = duals.get((station, m), 0.0) + rng.choice([0.5, 2.0, 7.0, 25.0])
            beta, gamma = rng.choice([0.0, 0.05, 0.3]), rng.choice([0.0, -2.0])
            got = net.capacity_terminal_batch(alpha, duals, terminal_dual=beta, route_dual=gamma)
            want = brute_rc((A, B), overrides, duals, alpha, beta, gamma)
            self.assertTrue(got, f'trial {trial}: no route')
            self.assertAlmostEqual(got[0]['rc'], want, places=5, msg=f'trial {trial}')
            rec = got[0]['record']
            for st, cst, cet, kwh in zip(*(rec['expanded_grid_charging_stops'][k]
                                           for k in ('stations', 'cst', 'cet', 'kwh'))):
                self.assertAlmostEqual(cet - cst, kwh * 60.0 / net.power.kw(st), places=6)

    def test_slow_station_cannot_fit_and_optimal_station_flips(self):
        # 40-minute gap: trip 1 needs >= 100 kWh at departure; after trip 0 the bus holds 50 kWh,
        # so it must charge >= 60 kWh. At 240 kW that takes 15 min at either station; at 60 kW it
        # takes 60 min, which the 40-minute gap cannot hold.
        base = CapacityTerminalNetwork(problem(gap=40.0), prices(), plugs=PLUGS, **KW)
        slow = CapacityTerminalNetwork(problem(gap=40.0), prices(), plugs=PLUGS, station_kw={BA: 60}, **KW)
        alpha = {0: 100030.0, 1: 100020.0}
        both = {r['record']['charging_stops']['stations'][0]
                for r in base.capacity_terminal_batch(alpha, {}, limit=50)
                if len(r['record']['trips']) == 2 and r['record']['charging_stops']['stations']}
        only = {r['record']['charging_stops']['stations'][0]
                for r in slow.capacity_terminal_batch(alpha, {}, limit=50)
                if len(r['record']['trips']) == 2 and r['record']['charging_stops']['stations']}
        self.assertIn(A, both)
        self.assertNotIn(A, only)
        self.assertEqual(only, {B})
        for overrides in ({}, {BA: 60}):
            net = slow if overrides else base
            got = net.capacity_terminal_batch(alpha, {}, terminal_dual=0.05)
            self.assertAlmostEqual(got[0]['rc'], brute_rc((A, B), overrides, {}, alpha, 0.05, 0.0, gap=40.0),
                                   places=5)

    def test_parx_alias_override_sets_depot_session_length(self):
        net = CapacityTerminalNetwork(problem((PARX, B)), prices(), plugs=PLUGS, station_kw={'PARX': 60}, **KW)
        alpha = {0: 100030.0, 1: 100020.0}
        sessions = []
        for r in net.capacity_terminal_batch(alpha, {}, limit=50):
            stops = r['record']['expanded_grid_charging_stops']
            sessions += list(zip(stops['stations'], stops['cst'], stops['cet'], stops['kwh']))
        parx = [s for s in sessions if base_station_name(s[0]) == 'PARX']
        self.assertTrue(parx, 'fixture should produce PARX sessions')
        for _st, cst, cet, kwh in parx:
            self.assertAlmostEqual(cet - cst, kwh, places=6)       # 60 kW: one minute per kWh
        fast = [s for s in sessions if s[0] == B]
        for _st, cst, cet, kwh in fast:
            self.assertAlmostEqual(cet - cst, kwh / 4.0, places=6)  # 240 kW


class ReplayRejectsStaleDepotWindowsTests(unittest.TestCase):
    """GPT's no-solver audit: C2 k8 saved one PARX session of 220.316 kWh in 58.75 min (240 kW)."""

    def stale_record(self):
        return {'trips': [0], 'route_nodes': [DEPOT, 0, PARX, DEPOT],
                'charging_stops': {'stations': [PARX], 'cst': [600.0], 'cet': [658.75], 'kwh': [220.31599836]}}

    def test_validator_accepts_at_240_and_rejects_at_parx60(self):
        prob = SimpleNamespace(trips=(0,), start_min={0: 0.0}, end_min={0: 500.0}, trip_energy={0: 230.0},
                               adjacency={DEPOT: [(0, 0.0, 0.0, 'depot_trip')],
                                          0: [(PARX, 0.0, 0.0, 'trip_station')],
                                          PARX: [(DEPOT, 0.0, 0.0, 'station_depot')]})
        rec = self.stale_record()
        self.assertIsNone(validate_injected_route(prob, rec, 240.0, 240.0, 0.0, 1560.0, arrival_grace_min=0.0))
        reason = validate_injected_route(prob, rec, 240.0, StationPower(240, {'PARX': 60}), 0.0, 1560.0,
                                         arrival_grace_min=0.0)
        self.assertIsNotNone(reason)
        self.assertIn('60 kW', reason)

    def test_block_schedule_rejects_at_parx60(self):
        rec = self.stale_record()
        flat = {s.rsplit('_', 1)[0]: {h: 0.1 for h in range(27)} for s in STATIONS}
        from expanded_path_realization import normalize_event_station_prices
        curves = normalize_event_station_prices(flat, horizon_min=1560.0, strict_tariff_coverage=False)
        blocks_from_continuous_stops(rec, station_prices=curves, charge_kw=240.0)
        with self.assertRaises(ValueError):
            blocks_from_continuous_stops(rec, station_prices=curves, charge_kw=StationPower(240, {'PARX': 60}))


class DriverMetadataTests(unittest.TestCase):
    def test_seed_routes_refused_under_station_power(self):
        from run_capacity_terminal_cg import run
        net = CapacityTerminalNetwork(problem(), prices(), plugs=PLUGS, station_kw={BA: 60}, **KW)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=30, mip_seconds=5,
                    seeds=[{'trips': [0]}])

    def test_capacity_cg_certifies_under_mixed_power_and_selection_replays(self):
        from run_capacity_terminal_cg import run
        net = CapacityTerminalNetwork(problem(), prices(), plugs=PLUGS, station_kw={BA: 60}, **KW)
        with tempfile.TemporaryDirectory() as tmp:
            res = run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=60, mip_seconds=10)
            self.assertTrue(res['cg_pricing_certified'], res['cg_stop'])
            routes = json.loads((Path(tmp) / 'run' / 'selected_routes.json').read_text())
        for rec in routes:
            self.assertIsNone(validate_injected_route(net.problem, rec, net.g, net.power, net.reserve, 1560.0,
                                                      arrival_grace_min=0.0))


class OptimisticMixedPowerTests(unittest.TestCase):
    def test_optimistic_bound_below_conservative_lp_and_physics_compatible(self):
        from optimistic_event_pricer import OptimisticCapacityNetwork
        from run_capacity_terminal_cg import run
        from run_optimistic_bound import _check_compatible
        lbs = {}
        for name, cls in (('conservative', CapacityTerminalNetwork), ('optimistic', OptimisticCapacityNetwork)):
            net = cls(problem(), prices(), plugs=PLUGS, station_kw={BA: 60}, **KW)
            with tempfile.TemporaryDirectory() as tmp:
                res = run(net, Path(tmp) / name, target=0.0, fleet_cap=2, cg_seconds=60,
                          mip_seconds=10 if name == 'conservative' else None)
            self.assertTrue(res['cg_pricing_certified'], (name, res['cg_stop']))
            lbs[name] = res['weighted_full_graph_capacity_lp_lower_bound']
            if name == 'optimistic':
                self.assertEqual(net.power.kw(A), 60.0)
        self.assertLessEqual(lbs['optimistic'], lbs['conservative'] + 1e-6)
        physics = dict(battery_kwh=240, initial_kwh=240, **StationPower(240, {BA: 60}).record(), reserve_kwh=0,
                       soc_step=30, time_step=5, charge_start_fee=0.0, non_strict_tariff=False, coverage='cover',
                       shared_capacity=True, bus_cost_kx=BUS_COST_KX)
        other = dict(physics, station_kw={BA: 120.0})
        base = dict(terminal_target_kwh=0.0, fleet_cap=2, plugs=PLUGS)
        self.assertNotIn('physics.station_kw', _check_compatible(dict(base, physics=physics),
                                                                 dict(base, physics=dict(physics)), True))
        self.assertIn('physics.station_kw', _check_compatible(dict(base, physics=physics),
                                                              dict(base, physics=other), True))
        uniform = {k: v for k, v in physics.items() if k != 'station_kw'}
        self.assertIn('physics.station_kw', _check_compatible(dict(base, physics=physics),
                                                              dict(base, physics=uniform), True))


if __name__ == '__main__':
    unittest.main()
