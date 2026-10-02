import itertools
import math
import random
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import run_terminal_energy_cg  # noqa: F401,E402  (sets zero start fee like the campaign)
from audit_giro_known_columns import DEPOT, STATIONS  # noqa: E402
from capacity_event_pricer import (  # noqa: E402
    CapacityTerminalNetwork, occupied_range, record_occupancy)
from config import BUS_COST_KX, CHARGE_START_COST  # noqa: E402
from event_pricer_network import _window_cost  # noqa: E402
from run_terminal_energy_cg import audit_energy  # noqa: E402
from terminal_energy_pricer import TerminalEnergyNetwork  # noqa: E402
from utils_v2 import base_station_name  # noqa: E402

A, B = STATIONS[0], STATIONS[1]
BA, BB = base_station_name(A), base_station_name(B)
PLUGS = {BA: 1, BB: 1, 'PARX': None}


def problem(stations=(A, B)):
    adj = {DEPOT: [(0, 0.0, 0.0, 'depot_trip')],
           0: [(s, 3.0, 1.0, 'trip_station') for s in stations] + [(DEPOT, 0.0, 0.0, 'trip_depot')],
           1: [(DEPOT, 0.0, 0.0, 'trip_depot')]}
    for s in stations:
        adj[s] = [(1, 2.0, 1.0, 'station_trip'), (DEPOT, 0.0, 0.0, 'station_depot')]
    return SimpleNamespace(trips=(0, 1), start_min={0: 0.0, 1: 180.0}, end_min={0: 10.0, 1: 190.0},
                           trip_energy={0: 190.0, 1: 100.0}, adjacency=adj)


def prices():
    curve = {h: 0.05 + 0.03 * ((h * 7) % 5) for h in range(27)}
    other = {h: 0.06 + 0.02 * ((h * 3) % 4) for h in range(27)}
    return {s.rsplit('_', 1)[0]: (curve if s == A else other) for s in STATIONS}


KW = dict(soc_step=30, block_min=30, g_kwh=240, charge_kw=240, reserve_kwh=0)


def cap_net(stations=(A, B)):
    return CapacityTerminalNetwork(problem(stations), prices(), plugs=PLUGS, **KW)


def brute_routes():
    """All routes of the fixture, one network per single station so no alternative is merged."""
    routes = []
    for stations in [(A,), (B,)]:
        net = TerminalEnergyNetwork(problem(stations), prices(), arc_mode='explicit', **KW)

        def visit(node, actions):
            for cost, energy, terminal in net.terminal_options.get(node, []):
                routes.append((net, actions + [terminal], energy))
            for target, cost, _dual, action in net.out[node]:
                if target != net.SINK:
                    visit(target, actions + [action])
        visit(0, [])
    return routes


def brute_rc(cap_duals, alpha, beta, gamma, objective='combined-cost', step=0.25):
    best = math.inf
    for net, actions, energy in brute_routes():
        base_cost = BUS_COST_KX if objective == 'combined-cost' else 0.0
        options = []
        for a in actions:
            if a['kind'] != 'charge':
                continue
            duration = a['kwh'] * 60.0 / net.charge_kw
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
                    c = _window_cost(a['station'], s, duration, a['kwh'], net.prices, net.charge_kw)
                    first, last = occupied_range(s, s + duration)
                    c += sum(cap_duals.get((base_station_name(a['station']), m), 0.0) for m in range(first, last + 1))
                    vals.append(c + CHARGE_START_COST)
            if not vals:
                options = None
                break
            options.append(min(vals))
        if options is None:
            continue
        trips = [a['trip'] for a in actions if a['kind'] == 'source'] + \
                [a['next_trip'] for a in actions if a.get('next_trip') is not None]
        rc = base_cost + sum(options) - sum(alpha[t] for t in trips) - beta * energy - gamma
        best = min(best, rc)
    return best


class CapacityPricerTests(unittest.TestCase):
    def test_occupied_range_rule(self):
        self.assertEqual(occupied_range(600.0, 601.0), (600, 600))
        self.assertEqual(occupied_range(600.5, 600.7), (600, 600))
        self.assertEqual(occupied_range(600.0, 602.0), (600, 601))
        first, last = occupied_range(600.0, 600.0)
        self.assertLess(last, first)

    def test_energy_integral_matches_window_cost(self):
        net = cap_net()
        rng = random.Random(0)
        for _ in range(200):
            station = rng.choice([A, B])
            start, duration = rng.uniform(0, 1400), rng.uniform(0.5, 90)
            energy = duration * net.charge_kw / 60.0
            self.assertAlmostEqual(net.energy_cost(base_station_name(station), start, duration),
                                   _window_cost(station, start, duration, energy, net.prices, net.charge_kw),
                                   places=8)

    def test_vectorised_window_search_matches_scalar(self):
        net = cap_net()
        rng = random.Random(7)
        for trial in range(20):
            duals = {}
            for _ in range(rng.randint(1, 30)):
                duals[(BA, rng.randint(0, 220))] = rng.choice([0.3, 3.0, 40.0])
            index = net._dual_index(duals)
            ids = net.keys_by_station[BA]
            cost, start = net._window_search(BA, ids, index)
            for j, kid in enumerate(ids.tolist()):
                ref = net.best_window(BA, float(net.key_arrival[kid]), float(net.key_latest[kid]),
                                      float(net.key_energy[kid]), index)
                if ref is None:
                    self.assertTrue(math.isinf(cost[j]))
                else:
                    self.assertAlmostEqual(cost[j], ref[0], places=8, msg=f'trial {trial} key {kid}')

    def test_zero_duals_equal_terminal_batch(self):
        net = cap_net()
        base = TerminalEnergyNetwork(problem(), prices(), arc_mode='lazy', **KW)
        for alpha, beta, gamma in [({0: 100001, 1: 99999}, 0.0, 0.0), ({0: 100050, 1: 100010}, 0.2, -3.0)]:
            got = net.capacity_terminal_batch(alpha, {}, terminal_dual=beta, route_dual=gamma)
            ref = base.terminal_batch(alpha, terminal_dual=beta, route_dual=gamma)
            self.assertAlmostEqual(got[0]['rc'], ref[0]['rc'], places=6)

    def test_random_duals_against_bruteforce(self):
        net = cap_net()
        rng = random.Random(1)
        alpha = {0: 100030.0, 1: 100020.0}
        for trial in range(25):
            duals = {}
            for station in (BA, BB):
                for _ in range(rng.randint(0, 25)):
                    m = rng.randint(5, 200)
                    duals[(station, m)] = duals.get((station, m), 0.0) + rng.choice([0.5, 2.0, 7.0, 25.0])
            beta, gamma = rng.choice([0.0, 0.05, 0.3]), rng.choice([0.0, -2.0])
            got = net.capacity_terminal_batch(alpha, duals, terminal_dual=beta, route_dual=gamma)
            want = brute_rc(duals, alpha, beta, gamma)
            self.assertTrue(got, f'trial {trial}: no route')
            self.assertAlmostEqual(got[0]['rc'], want, places=5, msg=f'trial {trial}')
            rec = got[0]['record']
            audit_energy(net, dict(rec))
            occ = record_occupancy(rec)
            self.assertEqual(sorted([s, m, k] for (s, m), k in occ.items()), rec['capacity_occupancy'])

    def test_capacity_free_alternative_wins_when_station_blocked(self):
        net = cap_net()
        alpha = {0: 100030.0, 1: 100020.0}
        blocked = {(s, m): 1000.0 for s in (BA, BB) for m in range(0, 1562)}
        got = net.capacity_terminal_batch(alpha, blocked)
        self.assertAlmostEqual(got[0]['rc'], brute_rc(blocked, alpha, 0.0, 0.0), places=5)
        for item in got:  # every charging minute at a blocked station carries its surcharge
            occupied = sum(k for _s, _m, k in item['record']['capacity_occupancy'])
            charging = item['record']['cost'] - BUS_COST_KX
            self.assertAlmostEqual(item['rc'], item['record']['cost'] + 1000.0 * occupied
                                   - sum(alpha[t] for t in item['record']['trips']), places=5)
            self.assertGreaterEqual(charging, -1e-9)
        # with the trip duals of a single trip only, charging at a blocked station never pays
        small = net.capacity_terminal_batch({0: 100030.0, 1: 0.0}, blocked)
        for item in small:
            if item['rc'] < 0:
                self.assertEqual(item['record']['capacity_occupancy'], [])


if __name__ == '__main__':
    unittest.main()


def contested_problem():
    """Two buses both want the single-plug cheap station A in the same 30-minute window."""
    adj = {DEPOT: [(0, 0.0, 0.0, 'depot_trip'), (2, 0.0, 0.0, 'depot_trip')]}
    for t in (0, 2):
        adj[t] = [(A, 0.0, 0.0, 'trip_station'), (B, 0.0, 0.0, 'trip_station'), (DEPOT, 0.0, 0.0, 'trip_depot')]
    for t in (1, 3):
        adj[t] = [(DEPOT, 0.0, 0.0, 'trip_depot')]
    for s in (A, B):
        adj[s] = [(1, 0.0, 0.0, 'station_trip'), (3, 0.0, 0.0, 'station_trip'), (DEPOT, 0.0, 0.0, 'station_depot')]
    return SimpleNamespace(trips=(0, 1, 2, 3),
                           start_min={0: 0.0, 1: 40.0, 2: 0.0, 3: 40.0},
                           end_min={0: 10.0, 1: 50.0, 2: 10.0, 3: 50.0},
                           trip_energy={0: 190.0, 1: 100.0, 2: 190.0, 3: 100.0}, adjacency=adj)


def flat_prices():
    return {s.rsplit('_', 1)[0]: {h: (0.05 if s == A else 0.10 if s == B else 0.2) for h in range(27)}
            for s in STATIONS}


def enumerate_capacity_columns(stations_sets=((A,), (B,))):
    """Every route x every distinct-occupancy window (exact candidate starts), with costs."""
    import copy
    from run_terminal_energy_cg import audit_energy
    cols = []
    for stations in stations_sets:
        prob = contested_problem()
        for t in (0, 2):
            prob.adjacency[t] = [a for a in prob.adjacency[t] if a[0] in stations or a[0] == DEPOT]
        net = TerminalEnergyNetwork(prob, flat_prices(), arc_mode='explicit', **KW)

        def visit(node, actions):
            for _cost, energy, terminal in net.terminal_options.get(node, []):
                expand(net, actions + [terminal], energy)
            for target, _cost, _dual, action in net.out[node]:
                if target != net.SINK:
                    visit(target, actions + [action])

        def expand(net, actions, energy):
            charge_idx = [i for i, a in enumerate(actions) if a['kind'] == 'charge']
            choices = []
            for i in charge_idx:
                a = actions[i]
                dur = a['kwh'] * 60.0 / net.charge_kw
                hi = a['deadline_min'] - dur
                starts = {a['arrival_min'], hi}
                for mm in range(int(a['arrival_min']) - 2, int(a['deadline_min']) + 3):
                    starts.update({float(mm), mm - dur, mm + 1.0})
                choices.append(sorted(s for s in starts if a['arrival_min'] - 1e-9 <= s <= hi + 1e-9))
            for combo in itertools.product(*choices) if choices else [()]:
                acts = copy.deepcopy(actions)
                for i, s in zip(charge_idx, combo):
                    dur = acts[i]['kwh'] * 60.0 / net.charge_kw
                    acts[i]['cst'], acts[i]['cet'] = s, s + dur
                rec = net._record(acts)
                rec['terminal_energy_kwh'] = energy
                rec = audit_energy(net, rec)
                cols.append(rec)
        visit(0, [])
    return cols


class CapacityCGTests(unittest.TestCase):
    def test_capacity_cg_matches_enumerated_capacity_lp(self):
        import tempfile
        import numpy as np
        from scipy.optimize import linprog
        from run_capacity_terminal_cg import run
        target, fleet_cap = 0.0, 2
        cols = enumerate_capacity_columns()
        keys = sorted({k for c in cols for k in record_occupancy(c)})
        trips = (0, 1, 2, 3)
        A_ub, b_ub = [], []
        for t in trips:
            A_ub.append([-int(t in c['trips']) for c in cols]); b_ub.append(-1)
        A_ub.append([-c['terminal_energy_kwh'] for c in cols]); b_ub.append(-target)
        A_ub.append([1] * len(cols)); b_ub.append(fleet_cap)
        occs = [record_occupancy(c) for c in cols]
        for k in keys:
            if PLUGS.get(k[0]) is not None:
                A_ub.append([o.get(k, 0) for o in occs]); b_ub.append(PLUGS[k[0]])
        full = linprog([c['cost'] for c in cols], A_ub=np.array(A_ub), b_ub=b_ub, bounds=(0, None), method='highs')
        self.assertTrue(full.success)
        free = linprog([c['cost'] for c in cols], A_ub=np.array(A_ub[:len(trips) + 2]), b_ub=b_ub[:len(trips) + 2],
                       bounds=(0, None), method='highs')
        self.assertGreater(full.fun, free.fun + 1e-6, 'fixture must make the plug limit bind')
        net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
        with tempfile.TemporaryDirectory() as tmp:
            res = run(net, Path(tmp) / 'run', target=target, fleet_cap=fleet_cap, cg_seconds=120, mip_seconds=20)
        self.assertTrue(res['cg_pricing_certified'], res['cg_stop'])
        self.assertGreater(res['plug_rows_generated'], 0)
        self.assertAlmostEqual(res['last_iteration']['rmp_objective'], full.fun, places=5)
        self.assertEqual(res['selected_plug_violations'], {})


class CapacitySmoothingTests(unittest.TestCase):
    def test_smoothed_cg_reaches_same_certified_lp(self):
        import tempfile
        from run_capacity_terminal_cg import run
        values = []
        for alpha in (0.0, 0.5, 0.8):
            net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
            with tempfile.TemporaryDirectory() as tmp:
                res = run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=20,
                          smoothing=alpha)
            self.assertTrue(res['cg_pricing_certified'], (alpha, res['cg_stop']))
            values.append(res['last_iteration']['rmp_objective'])
        self.assertAlmostEqual(values[0], values[1], places=5)
        self.assertAlmostEqual(values[0], values[2], places=5)


class CapacityDiveTests(unittest.TestCase):
    def test_dive_reaches_integral_plug_feasible_solution(self):
        import json as _json
        import tempfile
        from run_capacity_terminal_cg import run
        net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
        with tempfile.TemporaryDirectory() as tmp:
            res = run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=20,
                      dive_seconds=60)
            sel = _json.loads((Path(tmp) / 'run' / 'dive_selected_routes.json').read_text()) \
                if (Path(tmp) / 'run' / 'dive_selected_routes.json').exists() else []
        self.assertEqual(res['dive']['state'], 'integral', res['dive'])
        self.assertLessEqual(res['dive']['buses'], 2)
        covered = {t for r in sel for t in r['trips']}
        self.assertEqual(covered, {0, 1, 2, 3})
        load = {}
        for r in sel:
            for s_, m_, c in r['capacity_occupancy']:
                load[(s_, m_)] = load.get((s_, m_), 0) + c
        self.assertTrue(all(v <= PLUGS[s_] for (s_, _m), v in load.items()))
        self.assertGreaterEqual(res['dive']['charging_cost'] + 1e-6, res['charging_stage']['cost'])
        self.assertEqual(res['selected_plug_violations'], {})


class CapacityTieTests(unittest.TestCase):
    """Regression: capacitated and capacity-free stations with EXACTLY equal charging costs."""

    def test_tied_capacity_free_alternative_does_not_hide_capacitated_winner(self):
        tie_prices = {s.rsplit('_', 1)[0]: {h: 0.05 + 0.01 * (h % 3) for h in range(27)} for s in STATIONS}
        for plugs in ({BA: 1, BB: None, 'PARX': None}, {BA: None, BB: 1, 'PARX': None}):
            net = CapacityTerminalNetwork(problem(), tie_prices, plugs=plugs, **KW)
            capped = BA if plugs[BA] == 1 else BB
            rng = random.Random(3)
            alpha = {0: 100030.0, 1: 100020.0}
            for trial in range(15):
                duals = {(capped, rng.randint(5, 200)): rng.choice([5.0, 50.0, 5000.0]) for _ in range(rng.randint(1, 30))}
                got = net.capacity_terminal_batch(alpha, duals)  # raises on any pricing/record mismatch
                self.assertTrue(got)
                # brute force: the uncapacitated station is charged no surcharge
                want = brute_rc_with_plugs(duals, alpha, tie_prices)
                self.assertAlmostEqual(got[0]['rc'], want, places=5, msg=f'{plugs} trial {trial}')


def brute_rc_with_plugs(cap_duals, alpha, price_map, step=0.25):
    best = math.inf
    for stations in [(A,), (B,)]:
        net = TerminalEnergyNetwork(problem(stations), price_map, arc_mode='explicit', **KW)
        routes = []

        def visit(node, actions):
            for _c, energy, terminal in net.terminal_options.get(node, []):
                routes.append((actions + [terminal], energy))
            for target, _cost, _dual, action in net.out[node]:
                if target != net.SINK:
                    visit(target, actions + [action])
        visit(0, [])
        for actions, energy in routes:
            total = BUS_COST_KX
            ok = True
            for a in actions:
                if a['kind'] != 'charge':
                    continue
                dur = a['kwh'] * 60.0 / net.charge_kw
                hi = a['deadline_min'] - dur
                starts = {a['arrival_min'], hi}
                for mm in range(int(a['arrival_min']) - 2, int(a['deadline_min']) + 3):
                    starts.update({float(mm), mm + 1.0, mm - dur})
                for h in range(27):
                    starts.update({60.0 * h, 60.0 * h - dur})
                vals = []
                for st in starts:
                    if a['arrival_min'] - 1e-9 <= st <= hi + 1e-9:
                        c = _window_cost(a['station'], st, dur, a['kwh'], net.prices, net.charge_kw)
                        f, l = occupied_range(st, st + dur)
                        c += sum(cap_duals.get((base_station_name(a['station']), m), 0.0) for m in range(f, l + 1))
                        vals.append(c + CHARGE_START_COST)
                if not vals:
                    ok = False
                    break
                total += min(vals)
            if not ok:
                continue
            trips = [a['trip'] for a in actions if a['kind'] == 'source'] + \
                    [a['next_trip'] for a in actions if a.get('next_trip') is not None]
            best = min(best, total - sum(alpha[t] for t in trips))
    return best


class CapacityPartitionTests(unittest.TestCase):
    def test_partition_cg_matches_enumerated_partition_lp_and_serves_each_trip_once(self):
        import json as _json
        import tempfile
        import numpy as np
        from scipy.optimize import linprog
        from run_capacity_terminal_cg import run
        cols = enumerate_capacity_columns()
        keys = sorted({k for c in cols for k in record_occupancy(c)})
        occs = [record_occupancy(c) for c in cols]
        trips = (0, 1, 2, 3)
        A_eq = [[int(t in c['trips']) for c in cols] for t in trips]
        A_ub = [[1] * len(cols)] + [[o.get(k, 0) for o in occs] for k in keys if PLUGS.get(k[0]) is not None]
        b_ub = [2] + [PLUGS[k[0]] for k in keys if PLUGS.get(k[0]) is not None]
        full = linprog([c['cost'] for c in cols], A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq),
                       b_eq=[1] * len(trips), bounds=(0, None), method='highs')
        self.assertTrue(full.success)
        net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
        with tempfile.TemporaryDirectory() as tmp:
            res = run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=20,
                      dive_seconds=60, partition=True)
            sel = _json.loads((Path(tmp) / 'run' / 'selected_routes.json').read_text())
        self.assertTrue(res['cg_pricing_certified'], res['cg_stop'])
        self.assertEqual(res['master_trip_rows'], 'partition (= 1)')
        self.assertAlmostEqual(res['last_iteration']['rmp_objective'], full.fun, places=5)
        visits = sorted(t for r in sel for t in r['trips'])
        self.assertEqual(visits, [0, 1, 2, 3])  # exactly once
        self.assertEqual(res['selected_plug_violations'], {})
        if res.get('dive', {}).get('state') == 'integral':
            self.assertNotIn('problems', res['dive'].get('audit', {}) or {})


class CapacityTimeLimitTests(unittest.TestCase):
    def test_dive_survives_time_limit_right_after_column_additions(self):
        """Smoke test for the time-limit path (fix: cg_loop re-solves before returning on a deadline).
        The cluster crash ('Index out of range for attribute X' after a deadline right after column
        additions) does not reproduce on this small fixture: its dives finish before any deadline."""
        import tempfile
        from run_capacity_terminal_cg import run
        for dive_seconds in (0.001, 0.05, 0.3):
            net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
            with tempfile.TemporaryDirectory() as tmp:
                res = run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=10,
                          dive_seconds=dive_seconds)
            self.assertIn('dive', res)
        for cg_seconds in (0.2, 0.5, 1.0):
            net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
            with tempfile.TemporaryDirectory() as tmp:
                run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=cg_seconds, mip_seconds=10,
                    dive_seconds=0.5)

    def test_dive_survives_deadline_right_after_column_additions(self):
        """Deterministic reproduction of the cluster crash on the deadline path: a fake clock jumps past
        the CG deadline during pricing call k (k = 1, 2 end in phase II right after add_columns). Fails
        with 'Index out of range for attribute X' on 67455b19; fixed by the re-solve in 473c5fdc."""
        import tempfile
        import time as real_time
        from unittest import mock
        import run_capacity_terminal_cg as driver
        for k in (1, 2):
            for mode in ('simple', 'strong'):
                clock = dict(offset=0.0, calls=0)
                fake = SimpleNamespace(monotonic=lambda: real_time.monotonic() + clock['offset'], time=real_time.time)
                net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
                price = net.capacity_terminal_batch

                def jumping(*args, **kwargs):
                    # Capacity pricing also runs in phase I now. This regression
                    # specifically expires after phase-II column additions.
                    if kwargs.get('objective') != 'artificial-elimination':
                        clock['calls'] += 1
                        if clock['calls'] == k:
                            clock['offset'] += 1e6
                    return price(*args, **kwargs)
                net.capacity_terminal_batch = jumping
                with tempfile.TemporaryDirectory() as tmp, mock.patch.object(driver, 'time', fake):
                    res = driver.run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=120,
                                     mip_seconds=10, dive_seconds=5, dive_mode=mode)
                self.assertEqual(res['cg_stop'], 'cg_time_limit')
                self.assertIn('dive', res, f'k={k} mode={mode}')

    def test_dive_survives_iteration_limit_right_after_column_additions(self):
        """Deterministic reproduction of the cluster crash ('Index out of range for attribute X').
        On this fixture max_iters 5-6 end cg_loop in phase II right after add_columns; without the
        re-solve on that exit the dive reads .X on columns the LP has not seen (fails on 1818ce06)."""
        import tempfile
        from run_capacity_terminal_cg import run
        for max_iters in (5, 6):
            for mode in ('simple', 'strong', 'lds', 'ricard'):
                net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
                with tempfile.TemporaryDirectory() as tmp:
                    res = run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=10,
                              max_iters=max_iters, dive_seconds=5, dive_mode=mode)
                self.assertEqual(res['cg_stop'], 'iteration_limit')
                self.assertEqual(res['last_iteration']['phase'], 'combined-cost')
                self.assertIn('dive', res, f'max_iters={max_iters} mode={mode}')
