# curve3 copy (10 Dec 2026, wave2_20261207/code/validate_selection_curve3.py) of validate_selection_curve.py (unchanged
# original; running jobs use it). Fixes of the outside review (code_review_20261210/REVIEW_GPT.md), FIXES_curve3.diff:
#  * R2: --selection-kind {mip, dive} (required).  The selection's fleet and grid cost are compared with ITS summary
#    block: 'mip' with summary['charging_stage'] (fleet, cost), 'dive' with summary['dive'] (buses, charging_cost).
#    A summary without that incumbent (cost None, absent block or keys, non-integral dive) is an explicit rejection
#    reason, not a KeyError.  Physical validity (inputs, physics, per-route replay, schedule correspondence, cover,
#    exactly-once service, plugs, terminal energy, fleet cap) is established first and recorded as
#    receipt['physical_valid'] whatever the identity comparison then finds (receipt['selection_identity']).
#  * R6 (curve3 replay): before any replay every route must carry ONE canonical charging schedule: the occupancy copy
#    expanded_grid_charging_stops must have exactly the stations / cst / cet of charging_stops (kWh legitimately
#    differ: grid vs realized), and a stored capacity_occupancy (what the pool MIP's plug rows used) must equal the
#    occupancy recomputed from that schedule with the solver's rule (capacity_event_pricer.record_occupancy).  Plug
#    occupancy below is computed from charging_stops (the canonical copy).  Service (trips minus deadhead_trips) and
#    physical traversal are counted separately; exactly-once SERVICE is part of physical_valid.
#  * Exit codes: 0 validated; 3 rejected (receipt outcome 'rejected': a physical, correspondence or identity check
#    failed); 4 validator error (receipt outcome 'error': missing/unreadable input or an unexpected exception, with a
#    traceback).  Before curve3 every failure was exit 3.  Schema 'partille-selection-replay-curve3-v1'.
# curve copy (10 Dec 2026, wave2_20261207/code/validate_selection_curve.py) of k5gen2_20261206/code/validate_selection_pr.py
# (unchanged original). Differences, all for solver_src_curve_20261210 runs with --charge-curve giro:
#  * physics: terminal chargers on GIRO's SOC curve (station_power.giro_terminal_curve(240), step semantics), PARX
#    60 kW constant; the summary's physics must carry exactly that curve record and the replay uses that power;
#  * the trip-to-trip waiting limit is --max-trip2trip-min (default 57), required equal to the summary's physics and
#    passed to build_problem, so a 90-minute run is replayed on its own graph (the original always rebuilt at 57);
#  * schema 'partille-selection-replay-curve-v1'.  Everything else is the original logic.
# Run with PYTHONPATH = /home/nc437/ladder-lite/price_response_20261201/solver_src_curve_20261210.
# price_response_20261201 copy of chance_20261129 validate_selection_chance.py: start fee (PR_START_FEE) and coverage (PR_COVERAGE) from env; --start-fee 0 allowed.
"""Replay a matched v15 schedule from the source data; emit a fail-closed publication receipt.

SOC-grid campaign variant: identical to plug_diagnostic_20261102/validate_selection.py
(sha256 5a72fb54...) except that the SOC grid step is an explicit --soc-step argument.

Two-grid variant (two_grid_20261104): identical to soc_grid_20261103/code/validate_selection.py except
for --soc-node-step. The summary must record soc_step (charge targets) and soc_node_step (nodes and
floors), and every route is replayed on the node grid, at which every charge target is a grid level.
Without --soc-node-step the replay is the single-grid one (node step = --soc-step).
"""
import argparse
import hashlib
import json
import math
import os
import traceback
from collections import Counter
from pathlib import Path

from run_capacity_terminal_cg import DEFAULT_PLUGS, problem_kwargs
from audit_giro_known_columns import HORIZON_MIN, build_problem
from capacity_event_pricer import record_occupancy
from config import BUS_COST_KX, CHARGING_STATIONS
from expanded_path_realization import (normalize_event_station_prices, realize_expanded_path, realized_costs,
                                       validate_continuous_charging_blocks)
from run_exact_pool_mip import validate_injected_route
from run_fixed_duty_terminal import giro_sequences
from run_terminal_energy_cg import sha
from station_power import StationPower, giro_terminal_curve
from utils_v2 import base_station_name, load_station_hourly_prices

REQUIRED_PHYSICS = dict(battery_kwh=240, initial_kwh=240, charge_kw=240, station_kw={'PARX': 60},
                        time_step=5, shared_capacity=True, charge_start_fee=float(os.environ.get('PR_START_FEE', '5')),
                        coverage=os.environ.get('PR_COVERAGE', 'cover'), non_strict_tariff=True, bus_cost_kx=100000,
                        max_station_to_trip_wait_min=1560)
# 30 Nov: solar runs use station-hour effective price files; CHANCE_PRICES_SHA256 pins the manifest hash instead
COMMON_HASHES = {'hourly_prices_flat.csv': os.environ.get('CHANCE_PRICES_SHA256', '1f51f2e1f6ca303838ebaaf6272a28ff2d6bbee97146cb04d330e10f191f8200'),
                 'Ref_dict.csv': '7bda0e1f439dc8bf5081499566eb2c6a0314190ef27294707f1403fd2c13e3a0',
                 'par_ref_dhd.csv': os.environ.get('CHANCE_DHD_SHA256', '5993e922c671f053611635578b32a1be13bab87b3b5fd8c02b699b81fe0eb66c')}


class Rejected(ValueError):
    """curve3: the selection failed a check (exit 3); any other exception is a validator error (exit 4)."""


def require(condition, message):
    if not condition:
        raise Rejected(message)


def finite_number(value, label):
    require(isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value), f'{label} must be a finite number')
    return value


def power_for_mode(mode):
    """The requested treatment, constructed independently of the run being checked."""
    require(mode in ('none', 'giro'), 'explicit --charge-curve none or giro is required')
    return StationPower(240, {'PARX': 60},
                        curve=giro_terminal_curve(240.0) if mode == 'giro' else None)


def expected_plug_map(plugs):
    """Authenticate a complete explicit infrastructure treatment, including closed chargers."""
    plugs = dict(DEFAULT_PLUGS) if plugs is None else plugs
    require(isinstance(plugs, dict) and set(plugs) == set(DEFAULT_PLUGS),
            'plugs must map every configured station exactly once')
    require(all(value is None or (isinstance(value, int) and not isinstance(value, bool) and value >= 0)
                for value in plugs.values()), 'plug counts must be nonnegative integers or null')
    return dict(plugs)


def json_safe(value):
    """An invalid nonfinite input must not prevent writing its rejection receipt."""
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def checked(what, fn, *args, **kwargs):
    """curve3: a ValueError raised by a schedule check of the selection's content is a rejection."""
    try:
        return fn(*args, **kwargs)
    except Rejected:
        raise
    except ValueError as exc:
        raise Rejected(f'{what}: {exc}') from exc


STOP_KEYS = ('stations', 'cst', 'cet', 'kwh')


def canonical_stops(route, plugs):
    """curve3 (R6): the route's one canonical charging schedule (charging_stops) after asserting that the occupancy
    copy and the stored MIP occupancy correspond to it exactly.  Returns the canonical stops dict."""
    stops = route.get('charging_stops')
    require(isinstance(stops, dict), 'route has no charging_stops')
    require(all(isinstance(stops.get(k), list) for k in STOP_KEYS),
            'charging_stops must contain list fields stations, cst, cet and kwh')
    lengths = {len(stops[k]) for k in STOP_KEYS}
    require(len(lengths) == 1, 'charging_stops fields have different lengths')
    for station, start, end, energy in zip(*(stops[k] for k in STOP_KEYS)):
        require(isinstance(station, str) and base_station_name(station) in plugs, 'unexpected station')
        finite_number(start, 'charging start'); finite_number(end, 'charging end')
        finite_number(energy, 'charging energy')
        require(0 <= start <= end <= HORIZON_MIN and energy >= 0,
                'invalid charging interval or energy')
        require(end > start or energy == 0, 'positive energy in a zero-duration session')
    expanded = route.get('expanded_grid_charging_stops')
    require(isinstance(expanded, dict), 'route has no expanded_grid_charging_stops (occupancy copy)')
    require(all(isinstance(expanded.get(k), list) for k in STOP_KEYS),
            'occupancy copy must contain list fields stations, cst, cet and kwh')
    for key in ('stations', 'cst', 'cet'):
        require(list(expanded.get(key, [])) == list(stops.get(key, [])),
                f'occupancy copy expanded_grid_charging_stops differs from charging_stops in {key}')
    require(len(list(expanded.get('kwh', []))) == len(list(stops['stations'])), 'occupancy copy kwh length differs')
    for energy in expanded['kwh']:
        require(finite_number(energy, 'occupancy-copy energy') >= 0, 'negative occupancy-copy energy')
    if 'capacity_occupancy' in route:
        require(isinstance(route['capacity_occupancy'], list)
                and all(isinstance(row, (list, tuple)) and len(row) == 3 for row in route['capacity_occupancy']),
                'malformed stored capacity_occupancy')
        canon = record_occupancy(dict(route, expanded_grid_charging_stops=stops))
        recomputed = sorted([s, m, c] for (s, m), c in canon.items() if plugs.get(s) is not None)
        require(sorted(list(x) for x in route['capacity_occupancy']) == recomputed,
                'stored capacity_occupancy differs from the occupancy of charging_stops')
    return stops


def close(a, b):
    return math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-12)


def audit_treatment_pool(summary_path, summary, selected, receipt):
    """Verify the exact LP prefix and that selected routes belong to the authenticated blind pool."""
    ip = summary['integer_pricing']
    receipt['integer_pricing'] = {k: ip.get(k) for k in
        ('seconds','budget_seconds','pricing_calls','columns_new','neighbourhoods','rep_solves','error')}
    # The owner writes each unmodified record with json.dumps followed by a newline.
    selected_lines = {(json.dumps(r) + chr(10)).encode(): None for r in selected}
    require(len(selected_lines) == len(selected), 'duplicate selected record')
    root = hashlib.sha256()
    full = hashlib.sha256()
    count = 0
    with (summary_path.parent / 'columns.jsonl').open('rb') as stream:
        for count, line in enumerate(stream, start=1):
            full.update(line)
            if count <= summary['columns']:
                root.update(line)
            if line in selected_lines:
                selected_lines[line] = count
    require(root.hexdigest() == summary['columns_sha256'], 'root LP prefix hash differs')
    require(full.hexdigest() == ip['columns_sha256_after'] and count == ip['columns_after'],
            'post-pricing pool hash or size differs')
    require(all(i is not None for i in selected_lines.values()), 'selected columns absent from final blind pool')
    receipt.update(root_columns=summary['columns'], root_sha256=root.hexdigest(), final_columns=count,
                   final_pool_sha256=full.hexdigest(),
                   selected_new_columns=sum(i > summary['columns'] for i in selected_lines.values()),
                   pricing_executed=not ip.get('error') and ip.get('pricing_calls', 0) > 0)


SUMMARY_BLOCK = dict(mip=('charging_stage', 'fleet', 'cost'), dive=('dive', 'buses', 'charging_cost'))


def selection_identity(summary, kind, fleet, grid_cost, receipt):
    """curve3 (R2): compare the selection with the summary block of the algorithm that produced it."""
    block_name, fleet_key, cost_key = SUMMARY_BLOCK[kind]
    block = summary.get(block_name)
    ident = dict(kind=kind, summary_block=block_name, selection_fleet=fleet, selection_cost=grid_cost, matches=False)
    receipt['selection_identity'] = ident
    require(isinstance(block, dict), f'summary has no {block_name} block: no {kind} incumbent to compare with')
    ident.update(summary_fleet=json_safe(block.get(fleet_key)), summary_cost=json_safe(block.get(cost_key)))
    require(block.get(fleet_key) is not None and block.get(cost_key) is not None,
            f'summary {block_name} has no incumbent ({fleet_key}={block.get(fleet_key)!r}, '
            f'{cost_key}={block.get(cost_key)!r})')
    if kind == 'dive':
        require(block.get('state') == 'integral', 'summary dive has no incumbent with integral state')
    finite_number(block[fleet_key], f'summary {block_name}.{fleet_key}')
    finite_number(block[cost_key], f'summary {block_name}.{cost_key}')
    require(block[fleet_key] > 0 and block[fleet_key] == int(block[fleet_key]),
            f'summary {block_name} has an invalid incumbent fleet')
    require(block[fleet_key] == fleet and close(block[cost_key], grid_cost),
            f'selection differs from the {kind} result in summary[{block_name!r}]')
    ident['matches'] = True


def validate(summary_path, selected_path, arm, receipt, soc_step, node_step=None, reserve_kwh=0.0,
             max_trip2trip_min=57.0, selection_kind=None, charge_curve=None, start_fee=None, plugs=None):
    receipt.update(validated=False, physical_valid=False, publication_eligible=False)
    if arm in ('blind', 'baseline', 'augmented'):
        require(selection_kind in SUMMARY_BLOCK, f'arm {arm} needs --selection-kind mip or dive')
    receipt['selection_kind'] = selection_kind
    power = power_for_mode(charge_curve)
    plugs = expected_plug_map(plugs)
    receipt['charge_curve_mode'] = charge_curve
    summary, selected = (json.loads(path.read_text()) for path in (summary_path, selected_path))
    require(isinstance(summary, dict) and isinstance(summary.get('physics'), dict), 'summary has no physics mapping')
    require(isinstance(selected, list) and selected, 'selection is empty')
    receipt.update(selected_sha256=sha(selected_path), summary_sha256=sha(summary_path))
    expected_physics = dict(REQUIRED_PHYSICS)
    if start_fee is not None:
        expected_physics['charge_start_fee'] = finite_number(start_fee, 'start fee')
    for key, value in expected_physics.items():
        require(summary['physics'].get(key) == value, f'wrong physics for {key}')
    require(summary['physics'].get('charge_curve') == power.record().get('charge_curve'),
            f'wrong physics for charge_curve: requested {charge_curve}')
    require(checked('summary power', StationPower.from_mapping, summary['physics']) == power,
            'summary power differs from the requested replay power')
    require(summary['physics'].get('max_trip2trip_min') == max_trip2trip_min, 'wrong physics for max_trip2trip_min')
    receipt.update(charge_curve=power.record().get('charge_curve'), max_trip2trip_min=max_trip2trip_min)
    require(summary['physics'].get('reserve_kwh') == reserve_kwh, 'wrong physics for reserve_kwh')
    require(summary['physics'].get('soc_step') == soc_step, 'wrong physics for soc_step')
    require(summary['physics'].get('soc_node_step') == node_step, 'wrong physics for soc_node_step')
    replay_step = soc_step if node_step is None else node_step
    receipt.update(soc_step=soc_step, soc_node_step=node_step, replay_soc_step=replay_step, reserve_kwh=reserve_kwh)
    require(expected_plug_map(summary.get('plugs')) == plugs and summary.get('plugs') == plugs,
            'summary plugs differ from the explicitly requested infrastructure')
    require(summary.get('terminal_target_kwh') == 0, 'wrong terminal target')
    fleet_cap = finite_number(summary.get('fleet_cap'), 'fleet cap')
    require(fleet_cap > 0 and fleet_cap == int(fleet_cap), 'fleet cap must be a positive integer')
    if arm == 'blind':
        require(summary['seed_routes'] == [] and summary['integer_pricing_settings']['seconds'] == 5400 and
                summary['dive_settings']['seconds'] == 0, 'unexpected treatment')
    info = summary['inputs']
    data = Path(info['data_dir'])
    tariff, instance = Path(info['tariff']), Path(info['instance'])
    for path in (tariff, instance, data / 'Ref_dict.csv', data / 'par_ref_dhd.csv'):
        digest = sha(path)
        require(summary['input_hashes'][str(path)] == digest and
                COMMON_HASHES.get(path.name, digest) == digest, f'input hash mismatch for {path.name}')
    receipt.update(instance_sha256=sha(instance), inputs_sha256=summary['input_hashes'])
    problem = build_problem(data, str(instance), **problem_kwargs(max_trip2trip_min))
    prices = normalize_event_station_prices(load_station_hourly_prices(tariff, CHARGING_STATIONS),
                                             horizon_min=HORIZON_MIN, strict_tariff_coverage=False)
    occupancy, coverage, physical = Counter(), Counter(), Counter()
    grid_cost = actual_cost = terminal = 0
    for route in selected:
        require(isinstance(route, dict), 'selected route is not a mapping')
        require(isinstance(route.get('trips'), list) and route['trips'], 'route has no trip list')
        require(all(t in problem.trips for t in route['trips']), 'unknown trip in selected route')
        require(len(set(route['trips'])) == len(route['trips']), 'repeated trip inside a route')
        require(isinstance(route.get('deadhead_trips', []), list), 'deadhead_trips must be a list')
        deadhead = set(route.get('deadhead_trips') or [])
        require(deadhead <= set(route['trips']), 'deadhead trip absent from the route path')
        for key in ('cost', 'continuous_realized_cost', 'terminal_energy_kwh'):
            finite_number(route.get(key), f'route {key}')
        require(0 <= route['terminal_energy_kwh'] <= 240 + 1e-6, 'route terminal energy outside battery capacity')
        stops = canonical_stops(route, plugs)  # curve3 (R6): one schedule, checked before any replay
        realized, detail = checked('route replay', realize_expanded_path, problem, route, g_kwh=240, charge_kw=power, reserve_kwh=reserve_kwh,
                                                 soc_step=replay_step, block_min=5, time_model='event')
        require(realized is not None, f"route replay failed: {detail.get('reason')}")
        # Validate the saved schedule itself as well as the independently regenerated realization.
        reason = checked('continuous replay', validate_injected_route, problem, route, 240, power,
                         reserve_kwh, HORIZON_MIN, arrival_grace_min=0)
        require(reason is None, f'continuous replay failed: {reason}')
        recomputed = checked('replay repricing', realized_costs, realized, detail['mapping'], station_prices=prices)
        stored = checked('saved charge blocks', validate_continuous_charging_blocks, route,
                         route['continuous_realized_charging_blocks'], station_prices=prices, charge_kw=power)
        require(stored['block_schedule_sha256'] == recomputed['continuous_realized_charging_blocks_sha256'],
                'saved charge blocks differ from replay')
        require(close(route['cost'], recomputed['recomputed_expanded_grid_cost'])
                and close(route['continuous_realized_cost'], recomputed['continuous_realized_cost']),
                'stored route cost differs from independently repriced schedule')
        end = detail['mapping']['expanded_grid_terminal_soc_kwh']
        require(close(end, route['terminal_energy_kwh']), 'terminal energy mismatch')
        terminal += end
        grid_cost += recomputed['recomputed_expanded_grid_cost'] - BUS_COST_KX
        actual_cost += recomputed['continuous_realized_cost'] - BUS_COST_KX
        coverage.update(t for t in route['trips'] if t not in deadhead)  # curve3: service, not traversal
        physical.update(route['trips'])
        for s, a, b in zip(stops['stations'], stops['cst'], stops['cet']):  # curve3: canonical charging_stops
            station = base_station_name(s)
            require(station in plugs, 'unexpected station')
            for minute in range(math.floor(a+1e-9), math.ceil(b-1e-9)):
                occupancy[station, minute] += 1
    violations = sum(plugs[s] is not None and n > plugs[s] for (s, _), n in occupancy.items())
    exact_once = coverage == Counter({t: 1 for t in problem.trips})
    cover_valid = set(physical) == set(problem.trips)
    service_cover_valid = set(coverage) == set(problem.trips)
    cover_feasible = service_cover_valid and not violations and terminal >= -1e-6 and len(selected) <= fleet_cap
    demand = Counter()
    for t in problem.trips:
        demand[problem.start_min[t]] += 1
        demand[problem.end_min[t]] -= 1
    peak = active = 0
    for _, delta in sorted(demand.items()):
        active += delta
        peak = max(peak, active)
    receipt.update(fleet=len(selected), trip_count=len(problem.trips), exact_once=exact_once,
                   cover_valid=cover_valid, service_cover_valid=service_cover_valid, cover_feasible=cover_feasible,
                   route_replay_valid=True, duplicate_service=sum(max(0,n-1) for n in coverage.values()),
                   unserved=sorted(set(problem.trips) - set(coverage), key=str),
                   occupancy_source='charging_stops (canonical; expanded copy and capacity_occupancy asserted equal)',
                   peak_simultaneous_trips=peak, shared_fleet_cap=summary['fleet_cap'],
                   grid_plug_overload_minutes=violations, objective_nonfleet=grid_cost,
                   continuous_nonfleet=actual_cost, grid_terminal_kwh=terminal,
                   physics=summary['physics'], plugs=plugs)
    require(cover_feasible,
            'failed fleet, cover, terminal-energy or shared-minute-occupancy constraints')
    if arm == 'fixed_giro_diagnostic':
        duties = giro_sequences(data, str(instance), problem)
        require(Counter(tuple(r['trips']) for r in selected) == Counter(tuple(d['trips']) for d in duties),
                'selected routes differ from independently reconstructed historical duty sequences')
        receipt['duty_source_sha256'] = sha(data / 'Par_VehicleDetails_Updated.csv')
    require(exact_once, 'cover is feasible but passenger service is not exactly once')
    receipt['physical_valid'] = True  # curve3 (R2): independent of which algorithm produced the selection
    if arm in ('blind','baseline','augmented'):
        selection_identity(summary, selection_kind, len(selected), grid_cost, receipt)
    if arm == 'blind':
        audit_treatment_pool(summary_path, summary, selected, receipt)
    receipt['validated'] = True
    receipt['publication_eligible'] = True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary', type=Path, required=True)
    p.add_argument('--selected', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--arm', required=True, choices=['fixed_giro_diagnostic','blind','augmented','baseline'])
    p.add_argument('--selection-kind', required=True, choices=['mip', 'dive'],
                   help="curve3: which algorithm produced --selected; compared with summary['charging_stage'] (mip) "
                        "or summary['dive'] (dive)")
    p.add_argument('--charge-curve', required=True, choices=['none', 'giro'],
                   help='explicit treatment, independently constructed and required to match summary physics')
    p.add_argument('--plugs', type=json.loads, default=None,
                   help='complete station-to-plug-count JSON; 0 closes a station, null is unlimited (default: standard plugs)')
    p.add_argument('--start-fee', type=float, choices=[0, 5], required=True)
    p.add_argument('--soc-step', type=float, choices=[2.5, 5.0, 7.5], required=True)
    p.add_argument('--soc-node-step', type=float, choices=[2.5, 5.0, 7.5], default=None,
                   help='two-grid node/floor step; replay uses it (default: single grid at --soc-step)')
    p.add_argument('--reserve-kwh', type=float, default=0.0, help='minimum SOC enforced in the replay (kWh)')
    p.add_argument('--max-trip2trip-min', type=float, default=57.0,
                   help='trip-to-trip waiting limit of the run (must equal the summary physics; default 57)')
    a=p.parse_args()
    receipt = dict(validated=False, physical_valid=False, arm=a.arm, selection_kind=a.selection_kind,
                   schema='partille-selection-replay-curve3-v1')
    try:
        validate(a.summary, a.selected, a.arm, receipt, a.soc_step, a.soc_node_step, a.reserve_kwh,
                 a.max_trip2trip_min, a.selection_kind, a.charge_curve, a.start_fee, a.plugs)
        receipt['outcome'] = 'validated'
    except Rejected as exc:
        receipt.update(outcome='rejected', reason=str(exc))
    except Exception as exc:  # noqa: BLE001 - a validator error is not a verdict on the selection
        receipt.update(outcome='error', reason=f'{type(exc).__name__}: {exc}', traceback=traceback.format_exc()[-3000:])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(f'.{os.getpid()}.tmp')
    receipt = json_safe(receipt)
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    os.replace(tmp,a.out)
    print(json.dumps(receipt, sort_keys=True))
    raise SystemExit({'validated': 0, 'rejected': 3}.get(receipt['outcome'], 4))


if __name__ == '__main__':
    main()
