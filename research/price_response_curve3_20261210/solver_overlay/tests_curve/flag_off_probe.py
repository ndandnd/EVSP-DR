"""Flag-off differential probe (curve copy, 10 Dec 2026).

Prints one canonical JSON document of constant-power results from the solver directory on PYTHONPATH.  Run it
once with the girowin source and once with the curve source and compare the bytes (test_flag_off_identity.sh):
without --charge-curve every function must give byte-identical output.  Network-free: pure window functions,
a hand-built route on a fake problem, StationPower records, and the capacity window search on hand-set keys.
"""
import json
import random
import sys
from types import SimpleNamespace

import numpy as np

import config
from audit_giro_known_columns import HORIZON_MIN
from capacity_event_pricer import CapacityTerminalNetwork, record_occupancy
from event_pricer_network import _best_charge_window
from expanded_path_realization import (normalize_event_station_prices, realize_expanded_path, realized_costs,
                                       validate_continuous_charging_blocks)
from run_exact_pool_mip import validate_injected_route
from station_power import StationPower, parse_station_kw, rate

out = {}
prices = normalize_event_station_prices(
    {s: {h: 1.0 + 0.37 * ((h * 7 + i) % 5) for h in range(27)}
     for i, s in enumerate(['2190L', '4808', 'PARX', '3127L', '7880C', 'JON_A'])},
    horizon_min=HORIZON_MIN, strict_tariff_coverage=False)
events = {st: tuple(float(60 * h) for h in range(27)) for st in ('2190L_0', 'PARX_1')}

# StationPower
for args in ((240,), (240, {'PARX': 60}), (240, {'PARX': 240}), (350, {'PARX_1': 60, 'JON_A': 150})):
    p = StationPower(*args)
    out.setdefault('power', []).append([p.record(), p.uniform, p.min_kw, repr(p), p.kw('PARX_1'), p.kw('2190L_0'),
                                        rate(p, 'JON_A_0'), StationPower.from_mapping(p.record()) == p, hash(p) == hash(
                                            StationPower.from_mapping(p.record()))])
out['parse'] = [parse_station_kw('PARX=60,JON_A=150'), parse_station_kw('{"PARX": 60}'), parse_station_kw(None)]

# windows at constant power
rng = random.Random(5)
for _ in range(80):
    st = rng.choice(['2190L_0', 'PARX_1'])
    kw = 60.0 if st == 'PARX_1' else 240.0
    energy = 2.5 * rng.randint(1, 60)
    arrival = rng.uniform(200, 1300)
    latest = arrival + rng.uniform(0, 200)
    out.setdefault('windows', []).append(_best_charge_window(st, arrival, latest, energy, event_times=events,
                                                             station_prices=prices, charge_kw=kw))

# hand-built route
DEPOT, ST = 'PARX_0', '2190L_0'
problem = SimpleNamespace(trips=(0, 1), start_min={0: 300.0, 1: 450.0}, end_min={0: 395.0, 1: 510.0},
                          trip_energy={0: 150.0, 1: 100.0},
                          adjacency={DEPOT: [(0, 10.0, 5.0, 'depot_trip')], 0: [(ST, 5.0, 2.0, 'trip_station')],
                                     ST: [(1, 5.0, 2.0, 'station_trip')], 1: [(DEPOT, 10.0, 5.0, 'trip_depot')]})
power = StationPower(240, {'PARX': 60})
for energy, slack in ((120.0, 0.0), (120.0, -0.5), (60.0, 3.0), (157.5, 0.0)):
    sel = _best_charge_window(ST, 400.0, 445.0, energy, event_times=events, station_prices=prices, charge_kw=240.0)
    if sel is None:
        out.setdefault('route', []).append(None)
        continue
    stops = dict(stations=[ST], cst=[sel[1]], cet=[sel[2] + slack], kwh=[energy])
    record = dict(trips=[0, 1], route_nodes=[DEPOT, 0, ST, 1, DEPOT], charging_stops=dict(stops),
                  expanded_grid_charging_stops=dict(stops), cost=0.0)
    realized, detail = realize_expanded_path(problem, record, g_kwh=240, charge_kw=power, reserve_kwh=36,
                                             soc_step=2.5, block_min=5, time_model='event')
    entry = dict(window=sel, detail_reason=detail.get('reason'))
    if realized is not None:
        costs = realized_costs(realized, detail['mapping'], station_prices=prices)
        entry.update(realized=realized, mapping=detail['mapping'], costs=costs,
                     replay=validate_injected_route(problem, realized, 240, power, 36, HORIZON_MIN, arrival_grace_min=0.0),
                     replay_map=validate_injected_route(problem, realized, 240, power.record(), 36, HORIZON_MIN),
                     replay_scalar=validate_injected_route(problem, realized, 240, 240.0, 36, HORIZON_MIN),
                     blocks=validate_continuous_charging_blocks(realized, costs['continuous_realized_charging_blocks'],
                                                                station_prices=prices, charge_kw=power),
                     occupancy=sorted(record_occupancy(realized).items()))
    out.setdefault('route', []).append(entry)

# capacity pricer window search at constant power
net = CapacityTerminalNetwork.__new__(CapacityTerminalNetwork)
net.power = StationPower(240, {'PARX': 60})
net.prices = prices
net._build_price_integrals()
n = 200
net.key_arrival = np.array([rng.uniform(200, 1200) for _ in range(n)])
net.key_energy = np.array([2.5 * rng.randint(1, 60) for _ in range(n)])
net.key_latest = net.key_arrival + net.key_energy * 60 / 240 + np.array([rng.uniform(-3, 90) for _ in range(n)])
duals = {('2190L', m): rng.uniform(0, 4) for m in rng.sample(range(200, 1350), 120)}
index = net._dual_index(duals)
for real in (True, False):
    c, s = net._window_search('2190L', np.arange(n), index, real_cost=real)
    out.setdefault('search', []).append([np.where(np.isfinite(c), c, -1.0).tolist(), np.nan_to_num(s, nan=-1.0).tolist()])
out['best_window'] = [net.best_window('2190L', float(net.key_arrival[k]), float(net.key_latest[k]),
                                      float(net.key_energy[k]), index) for k in range(40)]
out['energy_cost'] = [net.energy_cost('2190L', 400.0 + k, 17.5) for k in range(10)]
out['start_fee'] = config.CHARGE_START_COST
sys.stdout.write(json.dumps(out, sort_keys=True, default=repr) + '\n')
