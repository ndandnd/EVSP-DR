"""Toy-graph test of the curve copy (4 synthetic trips, hand-written adjacency, no instance data; < 1 s).

  python -B tests_curve/test_toy_graph.py          curve checks (needs the curve source on sys.path)
  python -B tests_curve/test_toy_graph.py probe    flag-off JSON (run under the girowin AND the curve source and
                                                   compare bytes: the flag-off graph and pricing are unchanged)
"""
import json
import math
import os
import random
import sys
from types import SimpleNamespace

if len(sys.argv) < 2:  # probe mode takes the solver source from PYTHONPATH (girowin or curve)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from audit_giro_known_columns import HORIZON_MIN  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork, record_occupancy  # noqa: E402
from expanded_path_realization import normalize_event_station_prices  # noqa: E402
from run_terminal_energy_cg import audit_energy  # noqa: E402

DEPOT, ST, PX = 'PARX_0', '2190L_0', 'PARX_1'
PLUGS = {'2190L': 1, '4808': 1, '7880C': 1, 'JON_A': 1, '3127L': 2, 'PARX': None}


def toy_problem():
    times = {0: (300.0, 360.0), 1: (420.0, 480.0), 2: (600.0, 660.0), 3: (700.0, 760.0)}
    adjacency = {DEPOT: [(t, 10.0, 3.0, 'depot_trip') for t in times]}
    for t in times:
        adjacency[t] = [(DEPOT, 10.0, 3.0, 'trip_depot'), (ST, 5.0, 1.0, 'trip_station'),
                        (PX, 15.0, 4.0, 'trip_station')]
    adjacency[0].append((1, 5.0, 1.0, 'trip_trip'))
    adjacency[2].append((3, 5.0, 1.0, 'trip_trip'))
    adjacency[ST] = [(t, 5.0, 1.0, 'station_trip') for t in times] + [(DEPOT, 10.0, 3.0, 'station_depot')]
    adjacency[PX] = [(t, 15.0, 4.0, 'station_trip') for t in times] + [(DEPOT, 1.0, 0.0, 'station_depot')]
    return SimpleNamespace(trips=tuple(times), adjacency=adjacency, start_min={t: a for t, (a, b) in times.items()},
                           end_min={t: b for t, (a, b) in times.items()}, trip_energy={t: 70.0 for t in times})


def prices():
    raw = {s: {h: 1.0 + 0.37 * ((h * 7 + i) % 5) for h in range(27)}
           for i, s in enumerate(['2190L', '4808', 'PARX', '3127L', '7880C', 'JON_A'])}
    return normalize_event_station_prices(raw, horizon_min=HORIZON_MIN, strict_tariff_coverage=False)


def build(curve=None):
    kwargs = dict(plugs=PLUGS, soc_step=7.5, soc_node_step=2.5, block_min=5, g_kwh=240, charge_kw=240,
                  reserve_kwh=36, strict_tariff_coverage=False, station_kw={'PARX': 60})
    if curve is not None:
        kwargs['charge_curve'] = curve
    return CapacityTerminalNetwork(toy_problem(), prices(), **kwargs)


def batches(net):
    rng = random.Random(2)
    out = []
    for round_ in range(6):
        duals = {t: rng.uniform(5e4, 1.5e5) for t in net.problem.trips}
        cap = {} if round_ == 0 else {('2190L', m): rng.uniform(0, 30) for m in rng.sample(range(330, 760), 90)}
        for objective in ('combined-cost', 'artificial-elimination'):
            out.append(net.capacity_terminal_batch(duals, cap, terminal_dual=rng.uniform(0, 3), route_dual=0.0,
                                                   objective=objective, limit=12))
    return out


def probe():
    net = build()
    result = dict(nodes=len(net.node_meta), arcs=int(net.n_arcs), alts=net.n_alternatives, keys=int(len(net.key_arrival)),
                  batches=[[dict(rc=i['rc'], record=i['record']) for i in b] for b in batches(net)],
                  fixed=net.fixed_sequence_record((0, 1, 2, 3)))
    sys.stdout.write(json.dumps(result, sort_keys=True, default=repr) + '\n')


def main():
    from station_power import giro_terminal_curve
    from seed_realization import capacitated_terminal_index, sequence_frontier
    fails = []

    def check(name, ok, detail=''):
        print(('PASS ' if ok else 'FAIL ') + name + (f'  [{detail}]' if detail else ''))
        if not ok:
            fails.append(name)

    curve = giro_terminal_curve(240)
    net = build(curve)
    flat = build()
    check('curve graph builds; key arrays carry entry levels', len(net.key_entry) == len(net.key_arrival)
          and bool(np.any(net.key_entry >= 0)), f'nodes {len(net.node_meta)} arcs {net.n_arcs} keys {len(net.key_arrival)}')
    check('PARX keys stay constant-power keys', all(
        (net.station_names[int(net.key_station[k])] == 'PARX') == (int(net.key_entry[k]) < 0)
        for k in range(len(net.key_arrival))))
    records, durations_ok, audit_ok, parx_ok = 0, True, True, True
    for batch in batches(net):
        for item in batch:
            record = item['record']
            records += 1
            stops = record['expanded_grid_charging_stops']
            # walk the grid trajectory to get each stop's grid entry / target
            for station, cst, cet, kwh in zip(stops['stations'], stops['cst'], stops['cet'], stops['kwh']):
                dur = cet - cst
                if station == PX:
                    parx_ok &= abs(dur - kwh * 60 / 60.0) < 1e-9
                else:
                    durations_ok &= any(abs(dur - net.power.minutes(ST, net.grid[a], net.grid[a] + kwh)) < 1e-7
                                        for a in range(len(net.grid)) if net.grid[a] + kwh <= 240 + 1e-9)
            try:
                again = audit_energy(net, {k: v for k, v in record.items() if k != 'capacity_occupancy'})
                audit_ok &= math.isclose(again['terminal_energy_kwh'], record['terminal_energy_kwh'], abs_tol=1e-9)
            except Exception as error:  # noqa: BLE001
                audit_ok = False
                print('audit error', error)
    check('capacity batches return records (rc re-check inside the batch passed)', records > 0, f'{records} records')
    check('terminal charge durations = curve minutes from a grid level', durations_ok)
    check('PARX durations = kWh at 60 kW', parx_ok)
    check('every priced record passes audit_energy (realize + replay)', audit_ok)
    # exact durations from the realization trace (grid entry SOC per stop)
    rec = net.fixed_sequence_record((0, 1, 2, 3))
    check('fixed sequence (all four trips) realizable on the curve', rec is not None)
    if rec is not None:
        from expanded_path_realization import realize_expanded_path
        realized, detail = realize_expanded_path(net.problem, rec, g_kwh=240, charge_kw=net.power, reserve_kwh=36,
                                                 soc_step=net.soc_step, block_min=5, time_model='event')
        runs = [e for e in detail['mapping']['trace'] if e['event'] == 'charge_run']
        exact = all(abs((e['cet'] - e['cst']) - (net.power.minutes(e['station'], e['expanded_grid_soc_entry'],
                                                                   e['expanded_grid_soc_entry'] + e['recorded_grid_kwh'])))
                    < 1e-9 for e in runs)
        check('fixed-sequence windows = curve minutes from the grid entry SOC', exact and bool(runs),
              f'{len(runs)} stops')
        check('record cost = sum of tariff blocks', math.isclose(rec['cost'], rec['expanded_grid_cost']))
    net.set_fixed_sequence_index(True)
    found, failures = sequence_frontier(net, (0, 1, 2, 3), cap_terminals=capacitated_terminal_index(net), mode='frontier')
    check('seed realization frontier on the curve graph', bool(found) and not failures,
          f'{len(found)} records, failures {dict(failures)}')
    f_found, _ = sequence_frontier(flat, (0, 1, 2, 3), cap_terminals=capacitated_terminal_index(flat), mode='cheapest')
    check('curve and constant-240 graphs differ (curve is in force)', bool(found) and bool(f_found) and
          found[0]['charging_stops'] != f_found[0]['charging_stops'])
    print(f'\n{len(fails)} failure(s)' + (f': {fails}' if fails else ''))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'probe':
        probe()
    else:
        main()
