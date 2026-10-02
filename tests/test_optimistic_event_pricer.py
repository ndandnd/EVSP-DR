"""Optimistic (de Vos 'dual network') lower bound: exactness of its pricing and bound validity.

The continuous reference model is enumerated here INDEPENDENTLY of the event graph: continuous SOC,
any charged energy, any window start, true per-instant plug counts.  Any finite enumeration is a
subset of the continuous model, so its LP value is >= the continuous LP value >= the optimistic LP.
"""
import importlib.util
import json
import math
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))

import run_terminal_energy_cg  # noqa: F401,E402  (zero start fee like the campaign)
from audit_giro_known_columns import DEPOT, HORIZON_MIN, STATIONS  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork  # noqa: E402
from config import BUS_COST_KX, CHARGE_START_COST  # noqa: E402
from optimistic_event_pricer import (  # noqa: E402
    OptimisticCapacityNetwork, OptimisticTerminalNetwork, ceil_level, floor_index,
    optimistic_occupied_range, optimistic_record_occupancy)
from test_capacity_event_pricer import (  # noqa: E402
    A, B, BA, BB, KW, PLUGS, contested_problem, flat_prices, prices, problem)
from utils_v2 import base_station_name  # noqa: E402

BASE_COMMIT = '40c531a1'
TOL = 1e-9


# ---------------------------------------------------------------------------------------------
# independent continuous-model enumeration
# ---------------------------------------------------------------------------------------------
def price_integral(curve, start, end):
    total, t = 0.0, float(start)
    while t < end - 1e-12:
        hour = int(math.floor(t / 60.0 + 1e-12))
        nxt = min(float(end), 60.0 * (hour + 1))
        total += curve.get(hour, curve[max(curve)]) * (nxt - t)
        t = nxt
    return total


def continuous_columns(prob, curves, *, g, kw, reserve, e_step, t_step, span=60.0, extra_instants=(),
                       cap_duals=None, max_visits=None):
    """Feasible continuous-time / continuous-SOC columns on a finite energy x start grid.

    Each column: dict(trips, cost, energy, windows=[(base_station, start, end)]).  Energies include
    0, the exact minimum needed, full, and multiples of e_step; starts include the dwell ends, the
    tariff-hour breakpoints, a t_step grid over the first ``span`` minutes, and points just past /
    just before each extra instant (so instant-surcharges can be dodged as closely as possible).
    With ``cap_duals`` (pricing mode) each (visit, energy) keeps only its cheapest start under the
    true per-instant surcharge -- exact for the min reduced cost, which is additive over windows once
    the energies (hence the SOC trajectory) are fixed.  ``max_visits`` caps station visits per route.
    """
    tt, ts, st, dt, td, sd = {}, {}, {}, {}, {}, {}
    for source, arcs in prob.adjacency.items():
        for succ, travel, energy, kind in arcs:
            value = (float(travel), float(energy))
            if kind == 'trip_trip':
                tt.setdefault(source, {})[succ] = value
            elif kind == 'trip_station':
                ts.setdefault(source, {})[succ] = value
            elif kind == 'station_trip':
                st.setdefault(source, {})[succ] = value
            elif kind == 'depot_trip':
                dt[succ] = value
            elif kind == 'trip_depot':
                td[source] = value
            elif kind == 'station_depot':
                sd[source] = value
    e, start, end = prob.trip_energy, prob.start_min, prob.end_min
    cols = []

    def energies(a, need):
        vals = {0.0, max(0.0, need - a), g - a}
        vals |= {k * e_step for k in range(int((g - a) / e_step) + 1)}
        return sorted(E for E in vals if E >= 0 and a + E <= g + 1e-9 and a + E >= need - 1e-9)

    def starts(arrival, latest, d):
        hi = latest - d
        if hi < arrival - 1e-9:
            return []
        S = {arrival, hi}
        S |= {arrival + k * t_step for k in range(int(min(hi - arrival, span) / t_step) + 1)}
        for h in range(28):
            S |= {60.0 * h, 60.0 * h - d}
        for x in extra_instants:
            S |= {x + 1e-7, x - d}
        return sorted({min(max(s, arrival), hi) for s in S if arrival - 1e-9 <= s <= hi + 1e-9})

    memo = {}

    def visit(station, arrival, latest, a, need):
        key = (station, round(arrival, 9), round(latest, 9), round(a, 9), round(need, 9))
        if key not in memo:
            memo[key] = list(_visit(station, arrival, latest, a, need))
        return memo[key]

    def _visit(station, arrival, latest, a, need):
        base = base_station_name(station)
        for E in energies(a, need):
            if E <= 1e-12:
                if latest >= arrival - 1e-9:
                    yield 0.0, 0.0, None
                continue
            d = E * 60.0 / kw
            options = [(CHARGE_START_COST + kw / 60.0 * price_integral(curves[base], s, s + d), (base, s, s + d))
                       for s in starts(arrival, latest, d)]
            if cap_duals is not None and options:
                options = [min(options, key=lambda o: o[0] + instant_surcharge(dict(windows=[o[1]]), cap_duals))]
            for cost, window in options:
                yield E, cost, window

    def emit(trips, cost, energy, windows):
        cols.append(dict(trips=list(trips), cost=cost, energy=energy, windows=list(windows)))

    def dfs(trip, soc, trips, cost, windows, visits=0):
        soc -= e[trip]
        if trip in td:
            travel, dh = td[trip]
            if end[trip] + travel <= HORIZON_MIN + TOL and soc - dh >= reserve - TOL:
                emit(trips, cost, soc - dh, windows)
        for j, (travel, dh) in sorted(tt.get(trip, {}).items()):
            if j not in trips and end[trip] + travel <= start[j] + TOL and soc - dh >= e[j] + reserve - TOL:
                dfs(j, soc - dh, trips + [j], cost, windows, visits)
        for station, (in_min, in_kwh) in sorted(ts.get(trip, {}).items()):
            if max_visits is not None and visits >= max_visits:
                break
            a = soc - in_kwh
            if a < reserve - TOL:
                continue
            arrival = end[trip] + in_min
            for j, (out_min, out_kwh) in sorted(st.get(station, {}).items()):
                if j in trips:
                    continue
                for E, c, w in visit(station, arrival, start[j] - out_min, a, e[j] + reserve + out_kwh):
                    dfs(j, a + E - out_kwh, trips + [j], cost + c, windows + ([w] if w else []), visits + 1)
            if station in sd:
                out_min, out_kwh = sd[station]
                for E, c, w in visit(station, arrival, HORIZON_MIN - out_min, a, reserve + out_kwh):
                    emit(trips, cost + c, a + E - out_kwh, windows + ([w] if w else []))

    for j, (travel, dh) in sorted(dt.items()):
        if travel <= start[j] + TOL and g - dh >= e[j] + reserve - TOL:
            dfs(j, g - dh, [j], float(BUS_COST_KX), [])
    return cols


def instant_surcharge(col, cap_duals):
    """True per-instant surcharge: row (s, m) is instant m + 0.5, occupied iff start <= t < end."""
    total = 0.0
    for base, s, e in col['windows']:
        for m in range(int(math.floor(s - 1)), int(math.ceil(e)) + 1):
            if s <= m + 0.5 < e:
                total += cap_duals.get((base, m), 0.0)
    return total


def dense_window_min(net, base, arrival, latest, dur, duals, step=0.05, span=400.0):
    """Min over a dense start grid (plus every candidate breakpoint) of energy cost + strict-midpoint
    surcharge; vectorised.  Used to check that the candidate set of the window search is complete."""
    import numpy as np
    hi = latest - dur
    if hi < arrival - 1e-9:
        return math.inf
    mids = np.arange(400) + 0.5
    hours = 60.0 * np.arange(28)
    S = np.concatenate([[arrival, hi], np.arange(arrival, min(hi, arrival + span) + 1e-9, step),
                        mids, mids - dur, hours, hours - dur])
    S = S[(S >= arrival - 1e-9) & (S <= hi + 1e-9)]
    S = np.minimum(np.maximum(S, arrival), hi)
    cost = (net.charge_kw / 60.0) * (net._F(base, S + dur) - net._F(base, S))
    lam = np.zeros(2000)
    for (station, m), value in duals.items():
        if station == base:
            lam[m] += value
    prefix = np.concatenate([[0.0], np.cumsum(lam)])
    first = np.clip(np.floor(S - 0.5 + TOL).astype(int) + 1, 0, 1999)
    last = np.clip(np.ceil(S + dur - 0.5 - TOL).astype(int) - 1, -1, 1999)
    sur = np.where(last >= first, prefix[np.maximum(last, 0) + 1] - prefix[first], 0.0)
    return float(np.min(cost + sur))


def continuous_min_rc(cols, alpha, beta, gamma, cap_duals):
    return min(c['cost'] - sum(alpha.get(t, 0.0) for t in c['trips']) - beta * c['energy'] - gamma
               + instant_surcharge(c, cap_duals) for c in cols)


def continuous_lp(cols, trips, plugs, *, target, fleet_cap):
    """LP over the enumerated continuous columns with EXACT per-instant plug rows.

    Occupancy is piecewise constant between window endpoints, so one row per open interval between
    consecutive distinct endpoints (evaluated at its midpoint) is the full semi-infinite constraint.
    """
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    data, rr, cc, b = [], [], [], []
    row = 0
    for t in trips:
        for j, c in enumerate(cols):
            if t in c['trips']:
                data.append(-1.0); rr.append(row); cc.append(j)
        b.append(-1.0); row += 1
    for j, c in enumerate(cols):
        data.append(-c['energy']); rr.append(row); cc.append(j)
    b.append(-target); row += 1
    for j in range(len(cols)):
        data.append(1.0); rr.append(row); cc.append(j)
    b.append(fleet_cap); row += 1
    for station, cap in sorted((s, p) for s, p in plugs.items() if p is not None):
        windows = [(j, s, e) for j, c in enumerate(cols) for base, s, e in c['windows'] if base == station]
        points = sorted({round(x, 9) for _j, s, e in windows for x in (s, e)})
        samples = np.array([(points[i] + points[i + 1]) / 2 for i in range(len(points) - 1)
                            if points[i + 1] - points[i] > 1e-9])
        if not len(samples):
            continue
        for j, s, e in windows:
            lo, hi = np.searchsorted(samples, s, 'left'), np.searchsorted(samples, e, 'left')
            for k in range(lo, hi):
                data.append(1.0); rr.append(row + k); cc.append(j)
        b.extend([float(cap)] * len(samples))
        row += len(samples)
    A = coo_matrix((data, (rr, cc)), shape=(row, len(cols))).tocsr()
    res = linprog([c['cost'] for c in cols], A_ub=A, b_ub=b, bounds=(0, None), method='highs')
    return res


def curves_of(price_map):
    return {base_station_name(k): v for k, v in price_map.items()}


def run_cg(net, *, target, fleet_cap, mip_seconds=None, smoothing=0.0, dive_seconds=0.0):
    from run_capacity_terminal_cg import run
    with tempfile.TemporaryDirectory() as tmp:
        res = run(net, Path(tmp) / 'run', target=target, fleet_cap=fleet_cap, cg_seconds=300,
                  mip_seconds=mip_seconds, smoothing=smoothing, dive_seconds=dive_seconds)
    return res


def random_problem(rng):
    """3-4 trips, stations A/B, random times/energies; trips sorted by start."""
    n = rng.randint(3, 4)
    trips = tuple(range(n))
    start, end, energy = {}, {}, {}
    t = 5.0
    for i in trips:
        start[i] = t + rng.choice([0.0, 5.0, 20.0])
        end[i] = start[i] + rng.choice([10.0, 20.0, 30.0])
        energy[i] = float(rng.choice([60, 90, 110, 150, 190]))
        t = end[i] + rng.choice([10.0, 25.0, 40.0])
    stations = (A, B) if rng.random() < 0.6 else (A,)
    adj = {DEPOT: [(i, rng.choice([0.0, 2.0]), rng.choice([0.0, 5.0]), 'depot_trip') for i in trips]}
    for i in trips:
        arcs = [(DEPOT, 0.0, rng.choice([0.0, 4.0]), 'trip_depot')]
        for j in trips:
            if j > i and rng.random() < 0.7:
                arcs.append((j, rng.choice([0.0, 3.0]), rng.choice([0.0, 3.0, 7.0]), 'trip_trip'))
        for s in stations:
            arcs.append((s, rng.choice([0.0, 2.0]), rng.choice([0.0, 2.0, 5.0]), 'trip_station'))
        adj[i] = arcs
    for s in stations:
        adj[s] = [(j, rng.choice([0.0, 2.0]), rng.choice([0.0, 3.0]), 'station_trip') for j in trips]
        adj[s].append((DEPOT, 0.0, rng.choice([0.0, 4.0]), 'station_depot'))
    prob = SimpleNamespace(trips=trips, start_min=start, end_min=end, trip_energy=energy, adjacency=adj)
    pa = {h: rng.choice([0.04, 0.08, 0.15, 0.3]) for h in range(27)}
    pb = {h: rng.choice([0.05, 0.1, 0.2]) for h in range(27)}
    price_map = {s.rsplit('_', 1)[0]: (pa if s == A else pb) for s in STATIONS}
    return prob, price_map


def tight_random_problem(rng, step):
    """Like random_problem, but trip energies sit on, just above or just below a grid point and
    deadheads are 0, one grid step or 0.001 kWh, so the optimistic slack is often exactly zero."""
    trips = tuple(range(rng.randint(2, 4)))
    start, end, energy = {}, {}, {}
    t = 5.0
    for i in trips:
        start[i] = t + rng.choice([0.0, 0.5, 5.0])
        end[i] = start[i] + rng.choice([10.0, 20.0])
        energy[i] = step * rng.randint(1, 5) + rng.choice([0.0, 0.001, step - 0.001])
        t = end[i] + rng.choice([8.0, 12.5, 25.0, 40.0])
    stations = (A, B) if rng.random() < 0.5 else (A,)

    def dh():
        return rng.choice([0.0, 0.0, step, 0.001])
    adj = {DEPOT: [(i, 0.0, dh(), 'depot_trip') for i in trips]}
    for i in trips:
        adj[i] = [(DEPOT, 0.0, dh(), 'trip_depot')]
        adj[i] += [(j, 0.0, dh(), 'trip_trip') for j in trips if j > i and rng.random() < 0.6]
        adj[i] += [(s, rng.choice([0.0, 1.0]), dh(), 'trip_station') for s in stations]
    for s in stations:
        adj[s] = [(j, rng.choice([0.0, 1.0]), dh(), 'station_trip') for j in trips]
        adj[s].append((DEPOT, 0.0, dh(), 'station_depot'))
    prob = SimpleNamespace(trips=trips, start_min=start, end_min=end, trip_energy=energy, adjacency=adj)
    pa = {h: rng.choice([0.05, 0.1, 0.3]) for h in range(27)}
    pb = {h: rng.choice([0.05, 0.1, 0.2]) for h in range(27)}
    return prob, {s.rsplit('_', 1)[0]: (pa if s == A else pb) for s in STATIONS}


class OverstatedLanding(OptimisticCapacityNetwork):
    """Mutant for discrimination tests: every positive optimistic charge buys 0.01 kWh too much."""

    def _opt_energy(self, a_hat, level, outbound_kwh, terminal):
        energy = super()._opt_energy(a_hat, level, outbound_kwh, terminal)
        return energy + 0.01 if energy > 0 else energy


# ---------------------------------------------------------------------------------------------
class HelperTests(unittest.TestCase):
    def test_level_maps(self):
        grid = [0.0, 30.0, 60.0, 90.0]
        self.assertEqual(ceil_level(grid, 30.0), 1)
        self.assertEqual(ceil_level(grid, 30.0 + 1e-6), 2)
        self.assertEqual(ceil_level(grid, -5.0), 0)
        self.assertEqual(ceil_level(grid, 90.0), 3)
        self.assertEqual(floor_index(grid, 59.9999), 1)
        self.assertEqual(floor_index(grid, 60.0), 2)
        self.assertEqual(floor_index(grid, -1.0), -1)
        self.assertEqual(floor_index(grid, 500.0), 3)

    def test_strict_midpoint_rule_is_subset_of_instants(self):
        self.assertEqual(optimistic_occupied_range(10.0, 11.0), (10, 10))
        first, last = optimistic_occupied_range(10.5, 11.5)
        self.assertLess(last, first)  # both instants 10.5 and 11.5 sit on the boundary
        self.assertEqual(optimistic_occupied_range(10.4, 11.6), (10, 11))
        rng = random.Random(3)
        for _ in range(2000):
            s = rng.uniform(0, 100) if rng.random() < .7 else rng.randint(0, 100) + rng.choice([0, .5])
            e = s + (rng.uniform(0, 5) if rng.random() < .7 else rng.choice([0.5, 1.0, 2.0]))
            first, last = optimistic_occupied_range(s, e)
            self.assertEqual(set(range(first, last + 1)),
                             {m for m in range(-2, 110) if s < m + 0.5 - TOL and e > m + 0.5 + TOL})
            for m in range(first, last + 1):
                self.assertTrue(s <= m + 0.5 < e)  # each optimistic row is a true instant
            # and every fully covered minute is an optimistic row (full-cover is dominated)
            for m in range(int(s) - 1, int(e) + 2):
                if s <= m and m + 1 <= e:
                    self.assertTrue(first <= m <= last, (s, e, m))

    def test_negative_tariff_rejected(self):
        bad = prices()
        bad[BA] = dict(bad[BA]); bad[BA][3] = -0.01
        with self.assertRaises(ValueError):
            OptimisticCapacityNetwork(problem(), bad, plugs=PLUGS, **KW)

    def test_battery_not_on_the_grid_rejected(self):
        # 240 kWh on a 70 kWh grid tops out at 210: the full start-of-day SOC would not be representable
        with self.assertRaises(ValueError):
            OptimisticCapacityNetwork(problem(), prices(), plugs=PLUGS, **dict(KW, soc_step=70))


class OptimisticPricingExactnessTests(unittest.TestCase):
    """Pricing must be exact on the optimistic graph: an under-search would overstate the bound."""

    def test_vectorised_window_search_matches_scalar_and_dense_grid(self):
        net = OptimisticCapacityNetwork(problem(), prices(), plugs=PLUGS, **KW)
        rng = random.Random(11)
        for trial in range(15):
            duals = {}
            for _ in range(rng.randint(1, 30)):
                duals[(BA, rng.randint(0, 220))] = rng.choice([0.3, 3.0, 40.0])
            index = net._dual_index(duals)
            ids = net.keys_by_station[BA]
            cost, _start = net._window_search(BA, ids, index)
            prefix = index[BA][0]
            for j, kid in enumerate(ids.tolist()):
                arr, lat, en = (float(net.key_arrival[kid]), float(net.key_latest[kid]),
                                float(net.key_energy[kid]))
                ref = net.best_window(BA, arr, lat, en, index)
                if ref is None:
                    self.assertTrue(math.isinf(cost[j]))
                    continue
                self.assertAlmostEqual(cost[j], ref[0], places=8, msg=f'trial {trial} key {kid}')
                dense = dense_window_min(net, BA, arr, lat, en * 60.0 / net.charge_kw, duals)
                self.assertLessEqual(cost[j], dense + 1e-7, msg=f'trial {trial} key {kid}')
                self.assertGreaterEqual(cost[j], dense - 1e-3, msg=f'trial {trial} key {kid}')

    def test_capacity_pricing_matches_bruteforce_on_optimistic_graph(self):
        net = OptimisticCapacityNetwork(problem(), prices(), plugs=PLUGS, **KW)
        routes = []
        for stations in [(A,), (B,)]:
            explicit = OptimisticTerminalNetwork(problem(stations), prices(), arc_mode='explicit', **KW)

            def visit(node, actions):
                for _cost, energy, terminal in explicit.terminal_options.get(node, []):
                    routes.append((explicit, actions + [terminal], energy))
                for target, _cost, _dual, action in explicit.out[node]:
                    if target != explicit.SINK:
                        visit(target, actions + [action])
            visit(0, [])
        rng = random.Random(5)
        alpha = {0: 100030.0, 1: 100020.0}
        for trial in range(20):
            duals = {}
            for station in (BA, BB):
                for _ in range(rng.randint(0, 25)):
                    m = rng.randint(5, 200)
                    duals[(station, m)] = duals.get((station, m), 0.0) + rng.choice([0.5, 2.0, 7.0, 25.0])
            beta, gamma = rng.choice([0.0, 0.05, 0.3]), rng.choice([0.0, -2.0])
            got = net.capacity_terminal_batch(alpha, duals, terminal_dual=beta, route_dual=gamma)
            best = math.inf
            for explicit, actions, energy in routes:
                total = BUS_COST_KX
                for a in actions:
                    if a['kind'] != 'charge' or a['kwh'] <= 1e-9:
                        continue
                    total += CHARGE_START_COST + dense_window_min(
                        net, base_station_name(a['station']), a['arrival_min'], a['deadline_min'],
                        a['kwh'] * 60.0 / explicit.charge_kw, duals)
                trips = [a['trip'] for a in actions if a['kind'] == 'source'] + \
                        [a['next_trip'] for a in actions if a.get('next_trip') is not None]
                best = min(best, total - sum(alpha[t] for t in trips) - beta * energy - gamma)
            self.assertAlmostEqual(got[0]['rc'], best, places=5, msg=f'trial {trial}')
            rec = got[0]['record']
            self.assertTrue(rec['optimistic_relaxation'])
            self.assertEqual(sorted([s, m, k] for (s, m), k in optimistic_record_occupancy(rec).items()),
                             rec['capacity_occupancy'])



P_FREE = 'PARX_1'  # uncapacitated station (PLUGS['PARX'] is None)


def tie_problem():
    """Capacitated A and uncapacitated PARX_1 at identical tariffs: their charge arcs tie in cost and
    the packed arc keeps A (action-JSON tie-break '2190L_0' < 'PARX_1')."""
    adj = {DEPOT: [(0, 0.0, 0.0, 'depot_trip')],
           0: [(A, 0.0, 0.0, 'trip_station'), (P_FREE, 0.0, 0.0, 'trip_station'), (DEPOT, 0.0, 0.0, 'trip_depot')],
           1: [(DEPOT, 0.0, 0.0, 'trip_depot')]}
    for s in (A, P_FREE):
        adj[s] = [(1, 0.0, 0.0, 'station_trip'), (DEPOT, 0.0, 0.0, 'station_depot')]
    return SimpleNamespace(trips=(0, 1), start_min={0: 0.0, 1: 60.0}, end_min={0: 10.0, 1: 70.0},
                           trip_energy={0: 190.0, 1: 100.0}, adjacency=adj)


def same_prices():
    return {s.rsplit('_', 1)[0]: {h: 0.1 for h in range(27)} for s in STATIONS}


class CostTieTests(unittest.TestCase):
    """A capacitated alternative that ties the capacity-free floor must stay re-costable."""

    ALPHA = {0: 100030.0, 1: 100020.0}
    DUALS = {(BA, m): 1.0 for m in range(5, 70)}

    def test_optimistic_tie_reconstructs_capacity_free_action(self):
        net = OptimisticCapacityNetwork(tie_problem(), same_prices(), plugs=PLUGS, **KW)
        got = net.capacity_terminal_batch(self.ALPHA, self.DUALS)
        self.assertEqual(got[0]['record']['charging_stops']['stations'], [P_FREE])
        # E_opt = grid[3] - a_hat = 90 - 50 = 40 kWh at 0.1, no surcharge at PARX
        self.assertAlmostEqual(got[0]['rc'], BUS_COST_KX + 4.0 - sum(self.ALPHA.values()), places=6)
        free = net.capacity_terminal_batch(self.ALPHA, {})  # without duals the tie may keep A
        self.assertAlmostEqual(free[0]['rc'], got[0]['rc'], places=6)

    def test_base_conservative_pricer_tie_regression(self):
        """Regression for the base tie bug fixed in 2e827c7b (CapacityTerminalNetwork._finalize_source
        used to keep capacitated alternatives only if c < floor): on a tie the packed arc stored the
        capacitated action, was never re-costed, and capacity_terminal_batch raised 'capacity pricing
        cost mismatch'.  Ties are now kept, so pricing must succeed and match the optimistic network."""
        net = CapacityTerminalNetwork(tie_problem(), same_prices(), plugs=PLUGS, **KW)
        got = net.capacity_terminal_batch(self.ALPHA, self.DUALS)  # raises on a pricing/record mismatch
        self.assertTrue(got)


class OptimisticRelaxationTests(unittest.TestCase):
    """Column-wise relaxation lemma: min optimistic rc <= min continuous rc for any sign-feasible duals."""

    def _check(self, prob, price_map, plugs, kw, rng, trials, e_step=5.0, t_step=1.0, label='', max_visits=None):
        self._check_with(OptimisticCapacityNetwork, prob, price_map, plugs, kw, rng, trials, e_step, t_step,
                         label, max_visits)

    def _check_with(self, cls, prob, price_map, plugs, kw, rng, trials, e_step, t_step, label, max_visits):
        net = cls(prob, price_map, plugs=plugs, **kw)
        cap_stations = sorted(s for s, p in net.plugs.items() if p is not None)
        for trial in range(trials):
            duals = {}
            for station in cap_stations:
                for _ in range(rng.randint(0, 20)):
                    m = rng.randint(0, 260)
                    duals[(station, m)] = duals.get((station, m), 0.0) + rng.choice([0.2, 1.0, 5.0, 30.0])
            instants = sorted({m + 0.5 for (_s, m) in duals})
            cols = continuous_columns(prob, curves_of(price_map), g=kw['g_kwh'], kw=kw['charge_kw'],
                                      reserve=kw['reserve_kwh'], e_step=e_step, t_step=t_step,
                                      extra_instants=instants, cap_duals=duals, max_visits=max_visits)
            alpha = {t: BUS_COST_KX / 2 + rng.uniform(-5, 40) for t in prob.trips}
            beta, gamma = rng.choice([0.0, 0.02, 0.2]), rng.choice([0.0, -3.0])
            got = net.capacity_terminal_batch(alpha, duals, terminal_dual=beta, route_dual=gamma)
            want = continuous_min_rc(cols, alpha, beta, gamma, duals)
            self.assertTrue(got, f'{label} trial {trial}: optimistic graph has no route')
            self.assertLessEqual(got[0]['rc'], want + 1e-6, f'{label} trial {trial}')

    def test_fixture_problem(self):
        self._check(problem(), prices(), PLUGS, KW, random.Random(21), 6, label='problem')

    def test_contested_problem(self):
        self._check(contested_problem(), flat_prices(), PLUGS, KW, random.Random(22), 6, label='contested')

    def test_fixture_problem_fine_grid(self):
        # campaign SOC grid (2.5 kWh): the relaxation is tight to within cents here
        self._check(problem(), prices(), PLUGS, dict(KW, soc_step=2.5), random.Random(23), 3,
                    e_step=2.5, t_step=0.5, label='problem-2.5')

    def test_check_discriminates_conservative_network(self):
        """The same check must FAIL for the conservative graph (floors SOC, 1-minute occupancy),
        otherwise it could not detect an overstated optimistic graph either."""
        with self.assertRaises(AssertionError):
            self._check_with(CapacityTerminalNetwork, contested_problem(), flat_prices(), PLUGS, KW,
                             random.Random(22), 3, 5.0, 1.0, 'conservative', None)

    def test_randomized_small_instances(self):
        rng = random.Random(2026)
        for case in range(5):
            prob, price_map = random_problem(rng)
            kw = dict(KW, soc_step=rng.choice([20, 30, 40]))
            self._check(prob, price_map, PLUGS, kw, rng, 2, e_step=10.0, t_step=2.0, label=f'random {case}',
                        max_visits=2)

    def _tight_violations(self, cls, seed, cases):
        """Pricing-level Lemma 1 on tight_random_problem; returns the number of violated trials."""
        violations = 0
        for case in range(cases):
            rng = random.Random(seed * 7919 + case)
            step = rng.choice([30.0, 40.0, 60.0])
            prob, price_map = tight_random_problem(rng, step)
            kw = dict(KW, soc_step=step, charge_kw=rng.choice([120.0, 240.0]))
            net = cls(prob, price_map, plugs=PLUGS, **kw)
            for _trial in range(2):
                duals = {}
                for station in (BA, BB):
                    for _ in range(rng.randint(0, 20)):
                        m = rng.randint(0, 200)
                        duals[(station, m)] = duals.get((station, m), 0.0) + rng.choice([0.2, 1.0, 5.0, 30.0])
                cols = continuous_columns(prob, curves_of(price_map), g=kw['g_kwh'], kw=kw['charge_kw'], reserve=0,
                                          e_step=step, t_step=0.5, extra_instants=sorted({m + .5 for _s, m in duals}),
                                          cap_duals=duals, max_visits=2)
                if not cols:
                    continue
                alpha = {t: BUS_COST_KX / 2 + rng.uniform(-5, 40) for t in prob.trips}
                beta, gamma = rng.choice([0.0, 0.02, 0.2, 1.0]), rng.choice([0.0, -3.0])
                got = net.capacity_terminal_batch(alpha, duals, terminal_dual=beta, route_dual=gamma)
                want = continuous_min_rc(cols, alpha, beta, gamma, duals)
                violations += (not got) or got[0]['rc'] > want + 1e-6
        return violations

    def test_tight_randomized_instances_and_mutant(self):
        """Grid-aligned energies leave (often exactly) zero slack, so this check is sharp: the real graph
        never violates it, the 0.01 kWh OverstatedLanding mutant does (found at seed 3 in review;
        about 1,200 further seeded trials of the real graph were clean)."""
        self.assertEqual(self._tight_violations(OptimisticCapacityNetwork, 3, 50), 0)
        self.assertGreater(self._tight_violations(OverstatedLanding, 3, 50), 0)


def tight_problem():
    """One duty depot -> 0 -> A -> 1 -> depot, zero deadheads, flat 0.1 tariff, 30 kWh grid.  The bus
    reaches A with exactly a = a_hat = 50 kWh and needs 90.001 kWh for trip 1: the continuous optimum
    charges 40.001 kWh, the optimistic landing energy is E_opt(4) = grid[3] - a_hat = 40 kWh, so the
    bound is tight to 1e-4 and an overstated optimistic graph shows up immediately."""
    adj = {DEPOT: [(0, 0.0, 0.0, 'depot_trip')],
           0: [(A, 0.0, 0.0, 'trip_station'), (DEPOT, 0.0, 0.0, 'trip_depot')],
           1: [(DEPOT, 0.0, 0.0, 'trip_depot')],
           A: [(1, 0.0, 0.0, 'station_trip'), (DEPOT, 0.0, 0.0, 'station_depot')]}
    return SimpleNamespace(trips=(0, 1), start_min={0: 0.0, 1: 21.0}, end_min={0: 10.0, 1: 30.0},
                           trip_energy={0: 190.0, 1: 90.001}, adjacency=adj)


class OptimisticBoundTests(unittest.TestCase):
    def _tight_gap(self, cls):
        cols = continuous_columns(tight_problem(), curves_of(same_prices()), g=240, kw=240, reserve=0,
                                  e_step=5.0, t_step=1.0)
        ref = continuous_lp(cols, (0, 1), PLUGS, target=0.0, fleet_cap=1)
        opt = run_cg(cls(tight_problem(), same_prices(), plugs=PLUGS, **KW), target=0.0, fleet_cap=1)
        self.assertTrue(ref.success)
        self.assertTrue(opt['cg_pricing_certified'], opt['cg_stop'])
        return ref.fun - opt['weighted_full_graph_capacity_lp_lower_bound']

    def test_bound_is_tight_and_catches_an_overstated_landing_energy(self):
        """The other validity tests leave 0.1-0.7 cost units of slack per route, which would hide a
        slightly overstated graph.  Here the continuous LP (100004.0001) exceeds the bound (100004.0)
        by 1e-4 only; overstating E_opt by 0.01 kWh (cost 1e-3) must break LB <= continuous LP."""
        gap = self._tight_gap(OptimisticCapacityNetwork)
        self.assertGreaterEqual(gap, -1e-6)
        self.assertLessEqual(gap, 2e-4)
        self.assertLess(self._tight_gap(OverstatedLanding), -1e-6)

    def test_optimistic_lp_below_conservative_lp(self):
        for name, prob, price_map, target, cap in [
                ('problem', problem, prices, 0.0, 2), ('contested', contested_problem, flat_prices, 0.0, 2),
                ('contested-energy', contested_problem, flat_prices, 80.0, 2)]:
            cons = run_cg(CapacityTerminalNetwork(prob(), price_map(), plugs=PLUGS, **KW), target=target,
                          fleet_cap=cap, mip_seconds=20)
            opt = run_cg(OptimisticCapacityNetwork(prob(), price_map(), plugs=PLUGS, **KW), target=target,
                         fleet_cap=cap)
            self.assertTrue(cons['cg_pricing_certified'], (name, cons['cg_stop']))
            self.assertTrue(opt['cg_pricing_certified'], (name, opt['cg_stop']))
            self.assertEqual(opt['mip'], 'skipped')
            self.assertLessEqual(opt['weighted_full_graph_capacity_lp_lower_bound'],
                                 cons['last_iteration']['rmp_objective'] + 1e-6, name)
            if name.startswith('contested'):  # coarse 30 kWh grid: the discretization gap is real
                self.assertLess(opt['last_iteration']['rmp_objective'],
                                cons['last_iteration']['rmp_objective'] - 1.0, name)

    def test_optimistic_lp_below_continuous_bruteforce_lp(self):
        # (the continuous reference is a finite SUBSET of model C, so its LP is >= the C-LP; random
        #  instances allow one station visit per route to keep the enumeration small)
        cases = [('contested', contested_problem(), flat_prices(), KW, 0.0, 2, 5.0, 0.5, None),
                 ('contested-energy', contested_problem(), flat_prices(), KW, 80.0, 2, 5.0, 0.5, None),
                 ('problem', problem(), prices(), KW, 0.0, 2, 5.0, 1.0, None)]
        rng = random.Random(77)
        for case in range(4):
            prob, price_map = random_problem(rng)
            cases.append((f'random {case}', prob, price_map, dict(KW, soc_step=rng.choice([20, 30])),
                          rng.choice([0.0, 60.0]), len(prob.trips), 10.0, 2.0, 1))
        for name, prob, price_map, kw, target, cap, e_step, t_step, max_visits in cases:
            cols = continuous_columns(prob, curves_of(price_map), g=kw['g_kwh'], kw=kw['charge_kw'],
                                      reserve=kw['reserve_kwh'], e_step=e_step, t_step=t_step,
                                      max_visits=max_visits)
            ref = continuous_lp(cols, prob.trips, PLUGS, target=target, fleet_cap=cap)
            opt = run_cg(OptimisticCapacityNetwork(prob, price_map, plugs=PLUGS, **kw), target=target,
                         fleet_cap=cap)
            if not ref.success:  # the enumerated continuous subset may be infeasible; nothing to compare
                continue
            self.assertTrue(opt['cg_pricing_certified'], (name, opt['cg_stop']))  # C feasible => relaxation feasible
            self.assertLessEqual(opt['weighted_full_graph_capacity_lp_lower_bound'], ref.fun + 1e-6, name)
            self.assertLessEqual(opt['last_iteration']['rmp_objective'], ref.fun + 1e-6, name)

    def test_contested_continuous_schedule_is_cheaper_than_conservative(self):
        """Sanity of the fixture: in continuous time both buses share plug A (2 x 12.5 min <= 30 min),
        which the coarse conservative grid cannot express; the optimistic LP must see it."""
        cols = continuous_columns(contested_problem(), curves_of(flat_prices()), g=240, kw=240, reserve=0,
                                  e_step=5.0, t_step=0.5)
        ref = continuous_lp(cols, (0, 1, 2, 3), PLUGS, target=0.0, fleet_cap=2)
        cons = run_cg(CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW),
                      target=0.0, fleet_cap=2, mip_seconds=20)
        opt = run_cg(OptimisticCapacityNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW),
                     target=0.0, fleet_cap=2)
        self.assertTrue(ref.success)
        self.assertLess(ref.fun, cons['last_iteration']['rmp_objective'] - 1.0)
        self.assertLessEqual(opt['last_iteration']['rmp_objective'], ref.fun + 1e-6)


class BoundReportTests(unittest.TestCase):
    def test_report_splits_gap_like_de_vos_table_10(self):
        from run_optimistic_bound import bound_report
        with tempfile.TemporaryDirectory() as tmp:
            from run_capacity_terminal_cg import run
            cons = run(CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW),
                       Path(tmp) / 'cons', target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=20)
            opt = run(OptimisticCapacityNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW),
                      Path(tmp) / 'opt', target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=None)
            iters = json.loads((Path(tmp) / 'opt' / 'iterations.json').read_text())
            from test_optimistic_bound_reporter import metadata
            paths = {role: Path(tmp) / name for role, name in (
                ('instance', 'instance.csv'), ('tariff', 'tariff.csv'),
                ('reference', 'Ref_dict.csv'), ('deadhead', 'par_ref_dhd.csv'))}
            for role, path in paths.items():
                path.write_text(role)
            identity = metadata(paths=paths, physics=dict(soc_step=KW['soc_step'], time_step=KW['block_min']))
            identity['plugs'] = PLUGS
            cons.update(identity)
            opt.update(identity)
            rep = bound_report(cons, opt, iters, selection_dir=Path(tmp) / 'cons',
                               problem=contested_problem(), prices=flat_prices(), input_paths=paths)
        self.assertEqual(rep['optimistic_lower_bound']['source'], 'certified_weighted_lp_bound')
        lb, lp, ub = rep['optimistic_lower_bound']['value'], rep['conservative_lp']['value'], rep['upper_bound']['value']
        self.assertLessEqual(lb, lp + 1e-6)
        self.assertLessEqual(lp, ub + 1e-6)
        split = rep['gap_split']
        self.assertAlmostEqual(split['discretization_part'], lp - lb, places=6)
        self.assertAlmostEqual(split['integer_part'], ub - lp, places=6)
        self.assertAlmostEqual(split['total'], ub - lb, places=6)
        self.assertGreater(split['discretization_part'], 1.0)  # coarse grid: discretization dominates

    def test_compatibility_check(self):
        from run_optimistic_bound import _check_compatible
        from copy import deepcopy
        from test_optimistic_bound_reporter import metadata
        cons = metadata()
        same = deepcopy(cons)
        self.assertEqual(_check_compatible(cons, same, False), [])
        other = deepcopy(same)
        other['fleet_cap'] = 4
        other['input_hashes']['/data/instance.csv'] = 'a' * 64
        other['physics']['charge_kw'] = 150.0
        self.assertEqual(_check_compatible(cons, other, True),
                         ['fleet_cap', 'input_hashes.instance', 'physics.charge_kw'])
        with self.assertRaises(SystemExit):
            _check_compatible(cons, other, False)

    def test_uncertified_report_uses_best_lagrangian_bound(self):
        from run_optimistic_bound import bound_report
        opt = dict(cg_pricing_certified=False, last_iteration=dict(rmp_objective=10.0))
        iters = [dict(phase='combined-cost', lagrangian_bound=3.0), dict(phase='combined-cost', lagrangian_bound=5.0),
                 dict(phase='artificial-elimination')]
        cons = dict(cg_pricing_certified=True, cg_stop='pricing_certified',
                    last_iteration=dict(rmp_objective=8.0, min_reduced_cost=0.0),
                    weighted_full_graph_capacity_lp_lower_bound=8.0,
                    charging_stage=dict(cost=1.0, fleet=1), selected_plug_violations={})
        from test_optimistic_bound_reporter import metadata
        cons.update(metadata()); opt.update(metadata())
        rep = bound_report(cons, opt, iters)
        self.assertEqual(rep['optimistic_lower_bound']['source'], 'best_lagrangian_bound_uncertified_cg')
        self.assertEqual(rep['optimistic_lower_bound']['value'], 5.0)
        self.assertIsNone(rep['upper_bound']['value'])  # summary labels lack a saved-selection audit
        self.assertEqual(rep['conservative_lp']['value'], 8.0)

    def test_tolerance_stop_at_smoothed_duals_is_not_a_certificate(self):
        """cg_loop may stop 'pricing_certified_within_tolerance' after pricing only the SMOOTHED point
        (every smoothed column with true rc < -rc_eps already in the RMP): its min_reduced_cost is then
        not the global minimum, so the weighted bound must not be reported (best Lagrangian instead)."""
        from run_optimistic_bound import bound_report
        last = dict(rmp_objective=10.0, min_reduced_cost=-2e-6, smoothing_mispriced=False, route_weight=1.0)
        opt = dict(cg_pricing_certified=True, cg_stop='pricing_certified_within_tolerance', smoothing=0.5,
                   weighted_full_graph_capacity_lp_lower_bound=10.0, last_iteration=last)
        cons = dict(opt, last_iteration=dict(last, rmp_objective=12.0), charging_stage=dict(cost=1.0, fleet=1),
                    selected_plug_violations={})
        from test_optimistic_bound_reporter import metadata
        cons.update(metadata()); opt.update(metadata())
        iters = [dict(phase='combined-cost', lagrangian_bound=7.0)]
        rep = bound_report(cons, opt, iters)
        self.assertEqual(rep['optimistic_lower_bound']['source'],
                         'best_lagrangian_bound_tolerance_stop_at_smoothed_duals')
        self.assertEqual(rep['optimistic_lower_bound']['value'], 7.0)
        self.assertIsNone(rep['conservative_lp']['value'])
        self.assertEqual(rep['conservative_lp']['rmp_objective_unverified'], 12.0)
        self.assertIsNone(rep['gap_split']['discretization_part'])
        # the same stop after EXACT pricing (no smoothing, or the mispricing fallback) is a certificate
        for change in (dict(smoothing=0.0), dict(last_iteration=dict(last, smoothing_mispriced=True))):
            rep = bound_report(dict(cons, **change), dict(opt, **change), iters)
            self.assertEqual(rep['optimistic_lower_bound']['source'], 'certified_weighted_lp_bound')
            self.assertEqual(rep['conservative_lp']['source'], 'certified_conservative_lp')
        # plain 'pricing_certified' always follows exact pricing, smoothing or not
        exact = dict(cg_stop='pricing_certified')
        rep = bound_report(dict(cons, **exact), dict(opt, **exact), iters)
        self.assertEqual(rep['optimistic_lower_bound']['value'], 10.0)


class ConservativeBitIdentityTests(unittest.TestCase):
    """The hooks must leave the conservative runner and pricer bit-identical to the base commit."""

    @staticmethod
    def _base_module(name, relpath):
        proc = subprocess.run(['git', '-C', str(ROOT), 'show', f'{BASE_COMMIT}:{relpath}'],
                              capture_output=True, text=True)
        if proc.returncode:
            raise unittest.SkipTest(f'base commit {BASE_COMMIT} not available')
        spec = importlib.util.spec_from_loader(name, loader=None)
        module = importlib.util.module_from_spec(spec)
        exec(compile(proc.stdout, f'{BASE_COMMIT}:{relpath}', 'exec'), module.__dict__)
        return module

    def test_conservative_run_identical_to_base_commit(self):
        import run_capacity_terminal_cg as current_runner
        base_pricer = self._base_module('base_capacity_event_pricer', 'src/capacity_event_pricer.py')
        base_runner = self._base_module('base_run_capacity_terminal_cg', 'src/run_capacity_terminal_cg.py')
        volatile = {'elapsed_s', 'lp_seconds', 'pricing_seconds', 'pricing_call_seconds', 'cg_seconds', 'seconds'}

        def strip(value):
            if isinstance(value, dict):
                return {k: strip(v) for k, v in value.items() if k not in volatile}
            if isinstance(value, list):
                return [strip(v) for v in value]
            return value

        outputs = []
        with tempfile.TemporaryDirectory() as tmp:
            for tag, runner, cls in [('base', base_runner, base_pricer.CapacityTerminalNetwork),
                                     ('current', current_runner, CapacityTerminalNetwork)]:
                net = cls(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
                out = Path(tmp) / tag
                summary = runner.run(net, out, target=60.0, fleet_cap=2, cg_seconds=120, mip_seconds=20,
                                     smoothing=0.5, dive_seconds=30)
                outputs.append(dict(
                    summary=strip(summary),
                    columns=(out / 'columns.jsonl').read_bytes(),
                    iterations=strip(json.loads((out / 'iterations.json').read_text())),
                    dive=strip(json.loads((out / 'dive.json').read_text())) if (out / 'dive.json').exists() else None,
                    selected=(out / 'selected_routes.json').read_bytes()
                    if (out / 'selected_routes.json').exists() else None))
        base, current = outputs
        self.assertIsNotNone(current['dive'])      # the comparison exercised dive, MIP and smoothing
        self.assertIsNotNone(current['selected'])
        self.assertEqual(base['columns'], current['columns'])
        self.assertEqual(base['iterations'], current['iterations'])
        self.assertEqual(base['dive'], current['dive'])
        self.assertEqual(base['selected'], current['selected'])
        self.assertEqual(base['summary'], current['summary'])
        self.assertTrue(current['summary']['cg_pricing_certified'])


if __name__ == '__main__':
    unittest.main()
