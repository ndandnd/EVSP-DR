"""Fixed-duty arm: GIRO trip sequences fixed, charging times AND stations free.

Same event graph, physics, zero start fee and aggregate return-energy row as
run_terminal_energy_cg.py. Each GIRO duty gets its exact fixed-sequence
cost/return-energy Pareto frontier (terminal_duplicate_cleanup.frontier, which
walks every charge arc, i.e. every reachable station), then one exact-once MIP
(validate_terminal_pool_partition.solve) picks one frontier point per duty.
Proof scope: optimal over the enumerated frontiers of the fixed GIRO sequences
on the declared event graph; not a continuous-time or routing claim.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import time

# Import first: sets config.CHARGE_START_COST = 0 before cost users import it.
from run_terminal_energy_cg import save, sha
import config
from audit_giro_known_columns import build_problem, reconstruct_historical_duties, HORIZON_MIN
from config import BUS_COST_KX, CHARGING_STATIONS
from terminal_duplicate_cleanup import frontier
from terminal_energy_pricer import TerminalEnergyNetwork
from utils_v2 import base_station_name, load_station_hourly_prices
from validate_terminal_pool_partition import solve


def station_kwh(routes, key='charging_stops'):
    """kWh and sessions by physical station; key selects continuous or grid stops."""
    energy, sessions = defaultdict(float), Counter()
    for route in routes:
        stops = route.get(key) or {}
        for station, kwh in zip(stops.get('stations', []), stops.get('kwh', [])):
            energy[base_station_name(station)] += float(kwh)
            sessions[base_station_name(station)] += 1
    return dict(energy), dict(sessions)


def giro_sequences(data, csv, problem):
    duties = []
    for duty in reconstruct_historical_duties(data, csv):
        trips = [int(node) for node in duty['route']
                 if not isinstance(node, str)]
        duties.append(dict(duty_id=str(duty['bus']), trips=trips,
                           giro_charging_stops=duty['charging_stops']))
    covered = Counter(t for d in duties for t in d['trips'])
    if covered != Counter({t: 1 for t in problem.trips}):
        raise ValueError('GIRO duties do not partition the instance trips')
    for d in duties:
        starts = [problem.start_min[t] for t in d['trips']]
        if starts != sorted(starts):
            raise ValueError(f"duty {d['duty_id']} is not time ordered")
    return duties


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--csv', required=True)
    p.add_argument('--prices', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--target', type=float, default=280.7833253)
    p.add_argument('--mip-seconds', type=float, default=3600)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('--skip-mip', action='store_true',
                   help='frontiers only (no Gurobi); for local checks')
    args = p.parse_args()
    if config.CHARGE_START_COST != 0:
        raise RuntimeError('zero start fee was not applied before imports')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    data = Path(args.data_dir)
    problem = build_problem(data, args.csv, max_station_to_trip_wait_min=HORIZON_MIN)
    duties = giro_sequences(data, args.csv, problem)
    prices = load_station_hourly_prices(Path(args.prices), CHARGING_STATIONS)
    tick = time.monotonic()
    net = TerminalEnergyNetwork(problem, prices, soc_step=2.5, block_min=5,
                                g_kwh=240, charge_kw=350, reserve_kwh=0,
                                strict_tariff_coverage=True, fixed_sequence_index=True)
    graph_seconds = time.monotonic() - tick
    routes, per_duty = [], []
    for duty in duties:
        options = frontier(net, duty['trips'])
        if not options:
            raise RuntimeError(f"duty {duty['duty_id']} has no feasible charging plan")
        for route in options:
            route['duty_id'] = duty['duty_id']
        routes.extend(options)
        giro_kwh, giro_sessions = station_kwh([dict(charging_stops=duty['giro_charging_stops'])])
        per_duty.append(dict(duty_id=duty['duty_id'], trips=duty['trips'],
                             frontier_points=len(options),
                             frontier=[dict(cost=r['cost'] - BUS_COST_KX,
                                            terminal_energy_kwh=r['terminal_energy_kwh'])
                                       for r in options],
                             giro_station_kwh=giro_kwh, giro_station_sessions=giro_sessions))
    save(out / 'frontier_routes.json', routes)
    summary = dict(
        schema='evsp-dr-fixed-duty-terminal-v1', arm='fixed_duty',
        treatment='GIRO trip sequences fixed; charging times and stations re-optimised',
        charge_start_fee=float(config.CHARGE_START_COST), graph_seconds=graph_seconds,
        terminal_target_kwh=args.target, fleet_cap=len(duties), duties=per_duty,
        inputs=dict(data_dir=str(data), instance=str(data / args.csv), tariff=str(Path(args.prices))),
        input_hashes={str(path): sha(path) for path in
                      [data / args.csv, Path(args.prices), data / 'Ref_dict.csv',
                       data / 'par_ref_dhd.csv', data / 'Par_VehicleDetails_Updated.csv']},
        physics=dict(battery_kwh=240, initial_kwh=240, charge_kw=350, reserve_kwh=0,
                     soc_step=2.5, time_step=5, shared_capacity=False,
                     charge_start_fee=0, coverage='exact_once_fixed_duties'),
        proof_scope='exact over fixed-sequence event-graph frontiers of the GIRO duties')
    if args.skip_mip:
        save(out / 'summary.json', summary)
        return
    from master_lp_gurobi import gurobi_preflight
    gurobi_preflight()
    result, chosen = solve(routes, problem.trips, target=args.target, cap=len(duties),
                           seconds=args.mip_seconds, log_dir=out, threads=args.threads)
    if chosen and sorted(r['duty_id'] for r in chosen) != sorted(d['duty_id'] for d in duties):
        raise RuntimeError('fixed-duty master did not select one route per duty')
    summary.update(result)
    if chosen:
        energy, sessions = station_kwh(chosen)
        summary.update(
            expanded_grid_charging_cost=sum(r['cost'] - BUS_COST_KX for r in chosen),
            continuous_charging_cost=sum(r['continuous_realized_cost'] - BUS_COST_KX for r in chosen),
            terminal_kwh=sum(r['terminal_energy_kwh'] for r in chosen),
            station_kwh=energy, station_sessions=sessions,
            station_kwh_expanded_grid=station_kwh(chosen, 'expanded_grid_charging_stops')[0])
    save(out / 'selected_routes.json', chosen)
    save(out / 'summary.json', summary)


if __name__ == '__main__':
    main()
