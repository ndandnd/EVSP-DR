"""Network-free unit tests of the SOC charging curve (solver_src_curve_20261210, 10 Dec 2026).

Run from the solver directory:  python -B tests_curve/test_charge_curve.py
No instance graph is built and no solver is called: pure functions, a hand-built two-trip route on a fake
problem (a dict adjacency), and the capacity pricer's window search on hand-set key arrays.
"""
import math
import os
import random
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

import config  # noqa: E402
from audit_giro_known_columns import HORIZON_MIN  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork, H  # noqa: E402
from event_pricer_network import _best_charge_window, _profile_window_cost  # noqa: E402
from expanded_path_realization import (normalize_event_station_prices, realize_expanded_path,  # noqa: E402
                                       realized_costs, validate_continuous_charging_blocks)
from run_exact_pool_mip import validate_injected_route  # noqa: E402
from station_power import StationPower, giro_terminal_curve, rate  # noqa: E402

FAILS = []


def check(name, condition, detail=''):
    print(('PASS ' if condition else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))
    if not condition:
        FAILS.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:  # noqa: BLE001
        return False
    return False


KW = (371.5, 357.0, 342.5, 328.0, 313.5, 299.0, 284.5, 270.0, 150.0, 120.0)


# ------------------------------------------------------------------ 1. curve arithmetic
def test_curve():
    c236 = giro_terminal_curve(236.44)
    s0, s1 = 59.4882317 / 100 * 236.44, 79.0798492 / 100 * 236.44  # GIRO 13406 2190L 10:49-10:59
    t = c236.minutes('2190L', s0, s1)
    hand = ((60 - 59.4882317) / 100 * 236.44 * 60 / 299.0 + 23.644 * 60 / 284.5
            + (79.0798492 - 70) / 100 * 236.44 * 60 / 270.0)
    check('GIRO session 59.49 -> 79.08 % (236.44 kWh) = hand integral', abs(t - hand) < 1e-9, f'{t:.6f} min')
    check('... equals the recorded 10 min (2190L residual 0)', abs(t - 10.0) < 0.005, f'{t:.6f} min')
    check('... is NOT about 9.5 min (task text figure)', abs(t - 9.5) > 0.4, f'{t:.4f}')
    c = giro_terminal_curve(240.0)
    check('band 1 0 -> 24 kWh at 371.5 kW', abs(c.minutes('4808_0', 0, 24) - 24 * 60 / 371.5) < 1e-12)
    check('3127L band 8 at 271 kW', abs(c.minutes('3127L_0', 168, 192) - 24 * 60 / 271.0) < 1e-12)
    check('other stations band 8 at 270 kW', abs(c.minutes('JON_A_0', 168, 192) - 24 * 60 / 270.0) < 1e-12)
    check('full charge 0 -> 240 kWh', abs(c.minutes('2190L', 0, 240) - sum(24 * 60 / k for k in KW)) < 1e-9)
    rng = random.Random(7)
    mono = addit = inv = prof = True
    for _ in range(4000):
        a, b, d = sorted(rng.uniform(0, 240) for _ in range(3))
        st = rng.choice(['2190L', '4808_0', '3127L', '7880C', 'JON_A_0'])
        tab, tbd, tad = c.minutes(st, a, b), c.minutes(st, b, d), c.minutes(st, a, d)
        mono &= tab <= tad + 1e-12 and c.minutes(st, b, d) <= c.minutes(st, a, d) + 1e-12
        addit &= abs(tab + tbd - tad) < 1e-9
        inv &= abs(c.energy_in(st, a, tab) - (b - a)) < 1e-9
        p = c.profile(st, a, d)
        prof &= (abs((p[-1][1] if p else 0.0) - tad) < 1e-9
                 and all(abs(x[0] - y[1]) < 1e-12 for x, y in zip(p[1:], p))
                 and abs(sum((q[1] - q[0]) * q[2] / 60 for q in p) - (d - a)) < 1e-9)
    check('monotone in s1 and s0', mono)
    check('additive over bands (t(a,d) = t(a,b) + t(b,d))', addit)
    check('energy_in inverts minutes', inv)
    check('profile pieces contiguous, sum = minutes, kWh = s1 - s0', prof)
    check('energy_in stops at the full battery', abs(c.energy_in('2190L', 230, 1e6) - 10.0) < 1e-12)
    check('SOC above the battery is refused', raises(lambda: c.minutes('2190L', 0, 241), ValueError))
    check('step boundary: 24 kWh exactly starts band 2', abs(c.minutes('2190L', 24, 25) - 60 / 357.0) < 1e-12)


# ------------------------------------------------------------------ 2. StationPower
def test_station_power():
    old = StationPower(240, {'PARX': 60})
    check('no-curve record unchanged', old.record() == {'charge_kw': 240.0, 'station_kw': {'PARX': 60.0}})
    check('no-curve kw unchanged', old.kw('2190L_0') == 240 and old.kw('PARX_1') == 60 and rate(old, 'PARX_0') == 60)
    check('no-curve equal override still dropped', StationPower(240, {'PARX': 240}).uniform)
    check('no-curve from_mapping round trip', StationPower.from_mapping(old.record()) == old)
    p = StationPower(240, {'PARX': 60}, curve=giro_terminal_curve(240))
    check('curve power not uniform', not p.uniform)
    check('PARX constant 60 kW under the curve', p.kw('PARX_1') == 60 and not p.curved('PARX_0')
          and abs(p.minutes('PARX_1', 100, 160) - 60.0) < 1e-12 and abs(p.energy_in('PARX', 0, 30) - 30.0) < 1e-12)
    check('terminal kw() raises (no silent constant power)', raises(lambda: p.kw('2190L_0'), TypeError)
          and raises(lambda: rate(p, '4808_0'), TypeError))
    check('float() refuses a curve', raises(lambda: float(p), TypeError))
    rec = p.record()
    check('record carries the curve', rec.get('charge_curve', {}).get('name') == 'giro'
          and rec['charge_curve']['semantics'] == 'step' and rec['charge_curve']['battery_kwh'] == 240.0)
    back = StationPower.from_mapping(rec)
    check('curve record round trip (equality and physics)', back == p
          and abs(back.minutes('3127L', 160, 200) - p.minutes('3127L', 160, 200)) < 1e-15)
    check('curve != no curve', p != old)
    kept = StationPower(240, {'PARX': 240}, curve=giro_terminal_curve(240))
    check('with a curve an override equal to the default is kept', not kept.curved('PARX_1') and kept.kw('PARX') == 240)
    check('max_kw', p.max_kw('2190L') == 371.5 and p.max_kw('PARX') == 60)


# ------------------------------------------------------------------ 3. window search (event graph helper)
def tou_prices():
    raw = {s: {h: 1.0 + 0.37 * ((h * 7 + i) % 5) for h in range(27)}
           for i, s in enumerate(['2190L', '4808', 'PARX', '3127L', '7880C', 'JON_A'])}
    return normalize_event_station_prices(raw, horizon_min=HORIZON_MIN, strict_tariff_coverage=False)


def test_best_window():
    prices = tou_prices()
    power = StationPower(240, {'PARX': 60}, curve=giro_terminal_curve(240))
    events = {'2190L_0': tuple(float(60 * h) for h in range(27))}
    rng = random.Random(3)
    ok = exact = True
    for _ in range(60):
        s0 = 2.5 * rng.randint(0, 60)
        s1 = min(240.0, s0 + 7.5 * rng.randint(1, 20))
        prof = power.profile('2190L_0', s0, s1)
        dur = prof[-1][1]
        arrival = rng.uniform(300, 1100)
        latest = arrival + dur + rng.uniform(0, 140)
        sel = _best_charge_window('2190L_0', arrival, latest, s1 - s0, event_times=events, station_prices=prices,
                                  charge_kw=None, profile=prof)
        brute = min(_profile_window_cost('2190L_0', arrival + x * (latest - dur - arrival) / 2000, prof, prices)
                    for x in range(2001))
        ok &= sel is not None and abs(sel[2] - sel[1] - dur) < 1e-9 and sel[1] >= arrival - 1e-9 and sel[2] <= latest + 1e-9
        ok &= abs(_profile_window_cost('2190L_0', sel[1], prof, prices) - sel[0]) < 1e-9
        exact &= sel[0] <= brute + 1e-9
    check('curve window: duration = curve minutes, inside [arrival, latest], cost consistent', ok)
    check('curve window: cost <= brute-force minimum over 2001 starts (exact candidates)', exact)
    flat = normalize_event_station_prices({s: {h: 2.0 for h in range(27)} for s in prices},
                                          horizon_min=HORIZON_MIN)
    prof = power.profile('2190L_0', 50, 170)
    sel = _best_charge_window('2190L_0', 400.0, 470.0, 120.0, event_times=events, station_prices=flat,
                              charge_kw=None, profile=prof)
    check('flat tariff: start at arrival, cost = kWh * price', sel == (240.0, 400.0, 400.0 + prof[-1][1]))
    check('too short a dwell -> None', _best_charge_window('2190L_0', 400.0, 400.0 + prof[-1][1] - 0.01, 120.0,
                                                          event_times=events, station_prices=prices,
                                                          charge_kw=None, profile=prof) is None)


# ------------------------------------------------------------------ 4. capacity pricer: vectorised vs scalar
def test_capacity_window_search():
    prices = tou_prices()
    net = CapacityTerminalNetwork.__new__(CapacityTerminalNetwork)
    net.power = StationPower(240, {'PARX': 60}, curve=giro_terminal_curve(240))
    net.prices = prices
    net.soc_step = 2.5
    net.grid = [round(i * 2.5, 9) for i in range(97)]
    net._build_price_integrals()
    rng = random.Random(11)
    n = 300
    entry = np.array([rng.randint(0, 80) for _ in range(n)], dtype=np.int32)
    exit_ = np.array([min(96, e + 3 * rng.randint(1, 12)) for e in entry], dtype=np.int32)
    dur = np.array([net.power.minutes('2190L', net.grid[a], net.grid[b]) for a, b in zip(entry, exit_)])
    arrival = np.array([rng.uniform(200, 1200) for _ in range(n)])
    net.key_arrival = arrival
    net.key_latest = arrival + dur + np.array([rng.uniform(-3, 90) for _ in range(n)])
    net.key_energy = np.array([net.grid[b] - net.grid[a] for a, b in zip(entry, exit_)])
    net.key_entry, net.key_exit = entry, exit_
    duals = {('2190L', m): rng.uniform(0, 4) for m in rng.sample(range(200, 1350), 120)}
    index = net._dual_index(duals)
    agree = True
    cost, start = net._window_search('2190L', np.arange(n), index, real_cost=True)
    for k in range(n):
        prof = net._curve_profile('2190L_0', int(entry[k]), int(exit_[k]))
        ref = net.best_window('2190L', float(arrival[k]), float(net.key_latest[k]), float(net.key_energy[k]),
                              index, profile=prof)
        if ref is None:
            agree &= not np.isfinite(cost[k])
        else:
            agree &= abs(cost[k] - ref[0]) < 1e-7
    phase1, _s = net._window_search('2190L', np.arange(n), index, real_cost=False)
    agree &= bool(np.all(np.isfinite(phase1) == np.isfinite(cost))) and bool(np.all(phase1[np.isfinite(cost)] <= cost[np.isfinite(cost)] + 1e-9))
    check('vectorised curve window search = scalar reference (300 keys, 120 dual minutes)', agree)
    _cost, start = net._window_search('2190L', np.arange(n), {}, real_cost=True)
    same = True
    events = {'2190L_0': tuple(float(60 * h) for h in range(27))}
    for k in range(n):
        prof = net._curve_profile('2190L_0', int(entry[k]), int(exit_[k]))
        sel = _best_charge_window('2190L_0', float(arrival[k]), float(net.key_latest[k]), float(net.key_energy[k]),
                                  event_times=events, station_prices=prices, charge_kw=None, profile=prof)
        if sel is None:
            same &= not np.isfinite(_cost[k])
        else:
            same &= abs(_cost[k] - sel[0]) < 1e-7
    check('capacity search without duals = graph-build window cost', same)


# ------------------------------------------------------------------ 5. hand-built route: realize -> cost -> replay
DEPOT, ST = 'PARX_0', '2190L_0'


def fake_problem(end0=395.0, start1=450.0):
    adjacency = {DEPOT: [(0, 10.0, 5.0, 'depot_trip')],
                 0: [(ST, 5.0, 2.0, 'trip_station')],
                 ST: [(1, 5.0, 2.0, 'station_trip')],
                 1: [(DEPOT, 10.0, 5.0, 'trip_depot')]}
    return SimpleNamespace(trips=(0, 1), adjacency=adjacency, start_min={0: 300.0, 1: start1},
                           end_min={0: end0, 1: start1 + 60.0}, trip_energy={0: 150.0, 1: 100.0})


def test_route_chain():
    prices = tou_prices()
    power = StationPower(240, {'PARX': 60}, curve=giro_terminal_curve(240))
    problem = fake_problem()
    grid_entry, target = 82.5, 202.5          # continuous 83.0 at the station; grid floor 82.5
    prof = power.profile(ST, grid_entry, target)
    events = {ST: tuple(float(60 * h) for h in range(27))}
    arrival, latest = 400.0, 445.0
    sel = _best_charge_window(ST, arrival, latest, target - grid_entry, event_times=events, station_prices=prices,
                              charge_kw=None, profile=prof)
    stops = dict(stations=[ST], cst=[sel[1]], cet=[sel[2]], kwh=[target - grid_entry])
    record = dict(trips=[0, 1], route_nodes=[DEPOT, 0, ST, 1, DEPOT], charging_stops=dict(stops),
                  expanded_grid_charging_stops=dict(stops), cost=0.0)
    realized, detail = realize_expanded_path(problem, record, g_kwh=240, charge_kw=power, reserve_kwh=36,
                                             soc_step=2.5, block_min=5, time_model='event')
    check('curve route realizes', realized is not None, str(detail.get('reason')))
    if realized is None:
        return
    check('realized kWh = target - continuous SOC', abs(realized['charging_stops']['kwh'][0] - (target - 83.0)) < 1e-9)
    check('mapping records the curve', detail['mapping'].get('charge_curve', {}).get('name') == 'giro')
    costs = realized_costs(realized, detail['mapping'], station_prices=prices)
    import expanded_path_realization as epr  # the fee the block cost uses (captured at import)
    fixed = config.BUS_COST_KX + epr.CHARGE_START_COST
    check('block grid cost = window (pricing) cost', abs(costs['recomputed_expanded_grid_cost'] - fixed - sel[0]) < 1e-9,
          f"{costs['recomputed_expanded_grid_cost'] - fixed:.9f} vs {sel[0]:.9f}")
    blocks = costs['continuous_realized_charging_blocks']
    check('blocks split at the tariff hour and carry start SOCs',
          len(blocks) >= 2 and all('expanded_grid_soc_before_kwh' in b for b in blocks)
          and abs(blocks[0]['expanded_grid_soc_before_kwh'] - grid_entry) < 1e-12
          and abs(blocks[0]['continuous_soc_before_kwh'] - 83.0) < 1e-12, f'{len(blocks)} blocks')
    check('realized cost <= grid cost', costs['continuous_realized_cost'] <= costs['recomputed_expanded_grid_cost'] + 1e-9)
    stored = dict(realized, cost=costs['recomputed_expanded_grid_cost'], continuous_realized_charging_blocks=blocks)
    check('stored blocks validate exactly', raises(lambda: validate_continuous_charging_blocks(
        stored, blocks, station_prices=prices, charge_kw=power), Exception) is False)
    bad = [dict(b) for b in blocks]
    bad[-1]['expanded_grid_soc_before_kwh'] -= 1.0
    check('tampered block SOC is rejected', raises(lambda: validate_continuous_charging_blocks(
        stored, bad, station_prices=prices, charge_kw=power), ValueError))
    bad = [dict(b) for b in blocks]
    for b in bad:
        b.pop('continuous_soc_before_kwh')
    check('curve block without SOC is rejected', raises(lambda: validate_continuous_charging_blocks(
        stored, bad, station_prices=prices, charge_kw=power), ValueError))
    check('replay accepts the realized route', validate_injected_route(problem, realized, 240, power, 36, HORIZON_MIN,
                                                                      arrival_grace_min=0.0) is None)
    check('replay accepts it with the saved physics mapping', validate_injected_route(
        problem, realized, 240, power.record(), 36, HORIZON_MIN, arrival_grace_min=0.0) is None)
    # constant 240 kW could not deliver 120 kWh in the curve's duration: the curve is really in force
    check('curve duration < constant-240 duration here', prof[-1][1] < 120.0 * 60 / 240)
    const = StationPower(240, {'PARX': 60})
    check('same window rejected at constant 240 kW', realize_expanded_path(
        problem, record, g_kwh=240, charge_kw=const, reserve_kwh=36, soc_step=2.5, block_min=5,
        time_model='event')[0] is None)
    short = dict(record, charging_stops=dict(stops, cet=[sel[2] - 0.2]),
                 expanded_grid_charging_stops=dict(stops, cet=[sel[2] - 0.2]))
    r2, d2 = realize_expanded_path(problem, short, g_kwh=240, charge_kw=power, reserve_kwh=36, soc_step=2.5,
                                   block_min=5, time_model='event')
    check('window 0.2 min short of the curve time: grid charge rejected', r2 is None and 'curve' in d2['reason'],
          d2.get('reason'))
    tight = dict(realized, charging_stops=dict(realized['charging_stops'],
                                               cet=[sel[1] + power.minutes(ST, 83.0, target) - 0.01]))
    check('replay rejects a window shorter than the realized curve time',
          validate_injected_route(problem, tight, 240, power, 36, HORIZON_MIN, arrival_grace_min=0.0) is not None)
    fits = dict(realized, charging_stops=dict(realized['charging_stops'],
                                              cet=[sel[1] + power.minutes(ST, 83.0, target) + 0.001]))
    check('replay accepts the realized curve time (shorter than the grid one)',
          validate_injected_route(problem, fits, 240, power, 36, HORIZON_MIN, arrival_grace_min=0.0) is None)


# ------------------------------------------------------------------ 6. the selection validator's per-route sequence
def test_validator_path():
    """validate_selection_curve.py per route, on a JSON round-tripped record with a curve stop AND a PARX stop."""
    import json
    prices = tou_prices()
    power = StationPower(240, {'PARX': 60}, curve=giro_terminal_curve(240.0))
    PX = 'PARX_1'
    problem = SimpleNamespace(
        trips=(0, 1, 2), start_min={0: 300.0, 1: 450.0, 2: 620.0}, end_min={0: 395.0, 1: 510.0, 2: 680.0},
        trip_energy={0: 150.0, 1: 60.0, 2: 60.0},
        adjacency={DEPOT: [(0, 10.0, 5.0, 'depot_trip')], 0: [(ST, 5.0, 2.0, 'trip_station')],
                   ST: [(1, 5.0, 2.0, 'station_trip')], 1: [(PX, 15.0, 4.0, 'trip_station')],
                   PX: [(2, 15.0, 4.0, 'station_trip')], 2: [(DEPOT, 10.0, 5.0, 'trip_depot')]})
    events = {ST: tuple(float(60 * h) for h in range(27)), PX: tuple(float(60 * h) for h in range(27))}
    w1 = _best_charge_window(ST, 400.0, 445.0, 120.0, event_times=events, station_prices=prices, charge_kw=None,
                             profile=power.profile(ST, 82.5, 202.5))
    w2 = _best_charge_window(PX, 525.0, 605.0, 30.0, event_times=events, station_prices=prices, charge_kw=60.0)
    stops = dict(stations=[ST, PX], cst=[w1[1], w2[1]], cet=[w1[2], w2[2]], kwh=[120.0, 30.0])
    record = dict(trips=[0, 1, 2], route_nodes=[DEPOT, 0, ST, 1, PX, 2, DEPOT], charging_stops=dict(stops),
                  expanded_grid_charging_stops=dict(stops), cost=0.0)
    realized, detail = realize_expanded_path(problem, record, g_kwh=240, charge_kw=power, reserve_kwh=36,
                                             soc_step=2.5, block_min=5, time_model='event')
    check('mixed curve + PARX route realizes', realized is not None, str(detail.get('reason')))
    if realized is None:
        return
    costs = realized_costs(realized, detail['mapping'], station_prices=prices)
    blocks = costs['continuous_realized_charging_blocks']
    import expanded_path_realization as epr  # the fee the block cost uses (captured at import)
    fixed = config.BUS_COST_KX + 2 * epr.CHARGE_START_COST
    check('grid cost = curve window + PARX window costs',
          abs(costs['recomputed_expanded_grid_cost'] - fixed - w1[0] - w2[0]) < 1e-9)
    check('PARX blocks keep the historical fields (no SOC keys)',
          any(b['station'] == PX for b in blocks)
          and all(('expanded_grid_soc_before_kwh' in b) == (b['station'] == ST) for b in blocks))
    # stored route exactly as EventExpandedNetwork._record stores it, then a JSON round trip (columns.jsonl)
    route = dict(realized, cost=costs['recomputed_expanded_grid_cost'],
                 expanded_grid_cost=costs['recomputed_expanded_grid_cost'],
                 continuous_realized_cost=costs['continuous_realized_cost'],
                 continuous_realized_charging_blocks=blocks, terminal_energy_kwh=detail['mapping'][
                     'expanded_grid_terminal_soc_kwh'])
    route = json.loads(json.dumps(route))
    # the validator's sequence (validate_selection_curve.validate, per route)
    r2, d2 = realize_expanded_path(problem, route, g_kwh=240, charge_kw=power, reserve_kwh=36, soc_step=2.5,
                                   block_min=5, time_model='event')
    check('validator: stored route replays', r2 is not None, str(d2.get('reason')))
    check('validator: continuous replay of the saved schedule', validate_injected_route(
        problem, route, 240, power, 36, HORIZON_MIN, arrival_grace_min=0) is None)
    recomputed = realized_costs(r2, d2['mapping'], station_prices=prices)
    stored = validate_continuous_charging_blocks(route, route['continuous_realized_charging_blocks'],
                                                station_prices=prices, charge_kw=power)
    check('validator: saved blocks sha = replayed blocks sha',
          stored['block_schedule_sha256'] == recomputed['continuous_realized_charging_blocks_sha256'])
    close = lambda a, b: math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-12)  # noqa: E731
    check('validator: stored costs = independently repriced', close(route['cost'], recomputed['recomputed_expanded_grid_cost'])
          and close(route['continuous_realized_cost'], recomputed['continuous_realized_cost']))
    check('validator: terminal energy', close(d2['mapping']['expanded_grid_terminal_soc_kwh'], route['terminal_energy_kwh']))
    # physics dict as run_capacity_terminal_cg.main writes it, JSON round-tripped, against the validator's requires
    physics = json.loads(json.dumps(dict(battery_kwh=240.0, initial_kwh=240.0, **power.record(), reserve_kwh=36.0,
                                         max_trip2trip_min=90.0)))
    ref = StationPower(240, {'PARX': 60}, curve=giro_terminal_curve(240.0))
    check('validator: physics charge_curve record equal after JSON', physics.get('charge_curve') == ref.record()['charge_curve'])
    check('validator: StationPower.from_mapping(physics) == replay power', StationPower.from_mapping(physics) == ref)
    check('validator: charge_kw / station_kw requires unchanged', physics['charge_kw'] == 240
          and physics['station_kw'] == {'PARX': 60})


# ------------------------------------------------------------------ 7. dense plug surcharges (seed_joint giro_windows)
def test_dense_surcharge():
    import time
    prices = tou_prices()
    net = CapacityTerminalNetwork.__new__(CapacityTerminalNetwork)
    net.power = StationPower(240, {'PARX': 60}, curve=giro_terminal_curve(240))
    net.prices = prices
    net.soc_step = 2.5
    net.grid = [round(i * 2.5, 9) for i in range(97)]
    net._build_price_integrals()
    rng = random.Random(13)
    n = 200
    entry = np.array([rng.randint(0, 80) for _ in range(n)], dtype=np.int32)
    exit_ = np.array([min(96, e + 3 * rng.randint(1, 8)) for e in entry], dtype=np.int32)
    dur = np.array([net.power.minutes('2190L', net.grid[a], net.grid[b]) for a, b in zip(entry, exit_)])
    net.key_arrival = np.array([rng.uniform(300, 1100) for _ in range(n)])
    net.key_latest = net.key_arrival + dur + np.array([rng.uniform(0, 120) for _ in range(n)])
    net.key_energy = np.array([net.grid[b] - net.grid[a] for a, b in zip(entry, exit_)])
    net.key_entry, net.key_exit = entry, exit_
    gaps = set()
    for _ in range(25):  # a few free stretches, as GIRO's own minutes in the giro_windows method
        a = rng.randint(300, 1200)
        gaps.update(range(a, a + rng.randint(5, 40)))
    duals = {('2190L', m): 1e5 for m in range(H) if m not in gaps}
    index = net._dual_index(duals)
    tick = time.perf_counter()
    cost, _start = net._window_search('2190L', np.arange(n), index, real_cost=True)
    per_key = (time.perf_counter() - tick) / n
    agree = True
    for k in range(n):
        prof = net._curve_profile('2190L_0', int(entry[k]), int(exit_[k]))
        ref = net.best_window('2190L', float(net.key_arrival[k]), float(net.key_latest[k]), float(net.key_energy[k]),
                              index, profile=prof)
        agree &= (not np.isfinite(cost[k])) if ref is None else math.isclose(cost[k], ref[0], rel_tol=1e-9, abs_tol=1e-7)
    check('dense 1e5 surcharges: vectorised = scalar (200 keys)', agree, f'{per_key * 1e3:.3f} ms per key')


if __name__ == '__main__':
    test_curve()
    test_station_power()
    test_best_window()
    test_capacity_window_search()
    test_route_chain()
    test_validator_path()
    test_dense_surcharge()
    print(f'\n{len(FAILS)} failure(s)' + (f': {FAILS}' if FAILS else ''))
    sys.exit(1 if FAILS else 0)
