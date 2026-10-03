"""de Vos-style discretization-independent lower bound for the plug-capacity EVSP and the two-part gap.

Runs column generation on the OPTIMISTIC event graph (optimistic_event_pricer) with the same master
as run_capacity_terminal_cg.run (trip cover >= 1, aggregate return energy >= target, fleet <= cap,
lazily generated plug rows, here read as instants m + 0.5 with strict containment) and reports

    optimistic LB  <=  continuous-model optimum  <=  audited conservative saved-selection UB,

together with a de Vos-style (TS 2024, Table 10 discussion) two-part gap:

    relaxation/grid part = conservative LP - optimistic LB
    integrality/pool-search part = audited UB - conservative LP.

The conservative numbers come either from a finished run_capacity_terminal_cg.py summary
(--conservative-summary, recommended: two 8.7M-arc graphs in one process is wasteful) or from a
conservative run in this process (--run-conservative, before the optimistic graph is built).

Exit status 0 when a report was written (even if the CG did not certify: the report then uses the
best Lagrangian bound and says so).
"""
import argparse
import gc
import hashlib
import json
import math
import time
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path

# Importing the conservative runner first applies --start-fee to config before any pricer module.
from run_capacity_terminal_cg import DEFAULT_PLUGS, run  # noqa: E402
import config  # noqa: E402
from audit_giro_known_columns import build_problem, HORIZON_MIN  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork  # noqa: E402
from config import BUS_COST_KX, CHARGING_STATIONS  # noqa: E402
from optimistic_event_pricer import OCCUPANCY_RULE, OptimisticCapacityNetwork  # noqa: E402
from run_terminal_energy_cg import audit_energy, save, sha  # noqa: E402
from utils_v2 import load_station_hourly_prices  # noqa: E402

PROOF_SCOPE = (
    'optimistic LB valid for the continuous model: continuous SOC, continuous charge start/end, one '
    'contiguous linear (charge_kw) window per station visit, same adjacency/times/energies/tariffs '
    '(nonnegative, hourly piecewise constant), cover >= 1, aggregate return energy >= target, '
    'fleet <= cap, plug limit at every instant; LP solved to certification (or Lagrangian bound)')


def _best_lagrangian(iterations):
    values = [h['lagrangian_bound'] for h in iterations or []
              if h.get('phase') == 'combined-cost' and h.get('lagrangian_bound') is not None
              and math.isfinite(h['lagrangian_bound'])]
    return max(values) if values else None


REQUIRED_PHYSICS = ('battery_kwh', 'initial_kwh', 'charge_kw', 'reserve_kwh', 'soc_step',
                    'time_step', 'charge_start_fee', 'non_strict_tariff', 'coverage', 'shared_capacity', 'bus_cost_kx',
                    'max_trip2trip_min', 'max_station_to_trip_wait_min')
INPUT_ROLES = ('instance', 'tariff', 'reference', 'deadhead')


def _physics_problems(physics):
    problems = [k for k in REQUIRED_PHYSICS if k not in physics or physics[k] is None]
    for key in ('battery_kwh', 'initial_kwh', 'charge_kw', 'reserve_kwh', 'soc_step',
                'time_step', 'charge_start_fee', 'bus_cost_kx',
                'max_trip2trip_min', 'max_station_to_trip_wait_min'):
        if key in physics:
            value = physics[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0
                    or (key in ('battery_kwh', 'initial_kwh', 'charge_kw', 'soc_step', 'time_step', 'bus_cost_kx') and value == 0)):
                problems.append(key)
    if not problems:
        if physics['reserve_kwh'] > physics['battery_kwh']:
            problems.append('reserve_kwh')
        if physics['initial_kwh'] > physics['battery_kwh']:
            problems.append('initial_kwh')
        if int(physics['time_step']) != physics['time_step']:
            problems.append('time_step')
    if 'non_strict_tariff' in physics and not isinstance(physics['non_strict_tariff'], bool):
        problems.append('non_strict_tariff')
    if 'shared_capacity' in physics and physics['shared_capacity'] is not True:
        problems.append('shared_capacity')
    if 'coverage' in physics and physics['coverage'] not in ('cover', 'partition'):
        problems.append('coverage')
    return sorted(set(problems))


def _normalized_plugs(plugs):
    from utils_v2 import base_station_name
    if not isinstance(plugs, dict):
        raise ValueError('missing plug limits')
    normalized = {}
    for station, count in plugs.items():
        if count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 0):
            raise ValueError('invalid plug limits')
        base = base_station_name(station)
        if base in normalized and normalized[base] != count:
            raise ValueError(f'conflicting plug aliases for {base}')
        normalized[base] = count
    return normalized


def _finite_value(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, OverflowError):
        return None


def _input_roles(summary):
    """Authenticate complete roles; legacy four-file insertion order is explicit, never a subset."""
    hashes = summary.get('input_hashes')
    if not isinstance(hashes, dict) or len(hashes) != 4:
        raise ValueError('input_hashes requires exactly four model inputs')
    paths = list(hashes)
    if len({Path(p).name for p in paths}) != len(paths):
        raise ValueError('duplicate input basenames are ambiguous')
    if any(not isinstance(h, str) or len(h) != 64 or any(c not in '0123456789abcdef' for c in h)
           for h in hashes.values()):
        raise ValueError('missing/invalid SHA256 input hash')
    references = {Path(p).name: p for p in paths if Path(p).name in ('Ref_dict.csv', 'par_ref_dhd.csv')}
    if set(references) != {'Ref_dict.csv', 'par_ref_dhd.csv'}:
        raise ValueError('missing reference/deadhead input roles')
    other = [p for p in paths if p not in references.values()]
    inputs = summary.get('inputs')
    if inputs is None:
        # Historical runners serialize instance, tariff, Ref_dict, par_ref_dhd in this order.
        if paths[2:] != [references['Ref_dict.csv'], references['par_ref_dhd.csv']]:
            raise ValueError('ambiguous legacy input role order')
        instance, tariff = other
        policy = 'legacy_four_input_insertion_order'
    else:
        if not isinstance(inputs, dict):
            raise ValueError('inputs must declare instance/tariff roles')
        instance, tariff = inputs.get('instance'), inputs.get('tariff')
        if instance == tariff or {instance, tariff} != set(other):
            raise ValueError('declared instance/tariff roles are not hash-authenticated')
        policy = 'explicit_inputs'
    role_paths = dict(zip(INPUT_ROLES, (instance, tariff, references['Ref_dict.csv'], references['par_ref_dhd.csv'])))
    return {role: hashes[path] for role, path in role_paths.items()}, role_paths, policy


def _upper_bound(cons, *, selection_dir=None, problem=None, prices=None, input_paths=None):
    """Re-audit actual saved binary selections in the frozen model; summary labels are not proof."""
    from capacity_event_pricer import record_occupancy
    from dive_strategies import audit_selection
    from expanded_path_realization import realize_expanded_path, realized_costs, normalize_event_station_prices
    from run_exact_pool_mip import validate_injected_route
    candidates, audits = [], []
    try:
        physics = cons.get('physics') or {}
        missing = _physics_problems(physics)
        if missing:
            raise ValueError(f'missing physics metadata {missing}')
        if not isinstance(physics['non_strict_tariff'], bool) or physics['shared_capacity'] is not True:
            raise ValueError('invalid tariff/capacity semantics')
        if physics['coverage'] not in ('cover', 'partition'):
            raise ValueError('unknown coverage sense')
        if physics['initial_kwh'] != physics['battery_kwh']:
            raise ValueError('replay supports only recorded full-battery initial energy')
        import expanded_path_realization
        if (BUS_COST_KX != physics['bus_cost_kx']
                or expanded_path_realization.BUS_COST_KX != physics['bus_cost_kx']):
            raise ValueError('frozen bus coefficient differs from loaded cost model')
        if (config.CHARGE_START_COST != physics['charge_start_fee']
                or expanded_path_realization.CHARGE_START_COST != physics['charge_start_fee']):
            raise ValueError('frozen start fee differs from loaded cost model')
        expected_hashes, _, policy = _input_roles(cons)
        if selection_dir is None or problem is None or prices is None or input_paths is None:
            raise ValueError('saved selection/frozen problem/prices/authenticated input paths unavailable')
        if set(input_paths) != set(INPUT_ROLES):
            raise ValueError('incomplete frozen input roles')
        observed_hashes = {role: sha(path) for role, path in input_paths.items()}
        if observed_hashes != expected_hashes:
            raise ValueError('frozen input hashes differ from conservative summary')
        if any(not isinstance(cons[k], (int, float)) or isinstance(cons[k], bool)
               or not math.isfinite(cons[k]) or cons[k] < 0 for k in ('terminal_target_kwh', 'fleet_cap')):
            raise ValueError('invalid master target/fleet cap')
        plugs = _normalized_plugs(cons.get('plugs'))
        from station_power import StationPower
        stub = SimpleNamespace(problem=problem, g=physics['battery_kwh'], charge_kw=StationPower.from_mapping(physics),
                               reserve=physics['reserve_kwh'], soc_step=physics['soc_step'],
                               block_min=physics['time_step'])
        curves = normalize_event_station_prices(prices, horizon_min=HORIZON_MIN,
                                                strict_tariff_coverage=not physics['non_strict_tariff'])
    except (KeyError, TypeError, ValueError, OSError) as exc:
        return dict(source=None, value=None, note='no audited conservative integer upper bound',
                    audit_problems=[str(exc)])
    for source, filename in (('conservative_pool_mip', 'selected_routes.json'),
                             ('conservative_dive', 'dive_selected_routes.json')):
        path = Path(selection_dir) / filename
        audit = dict(source=source, selection_path=str(path), accepted=False, problems=[])
        audits.append(audit)
        try:
            raw = path.read_bytes()
            audit['selection_sha256'] = hashlib.sha256(raw).hexdigest()
            records = json.loads(raw)
            if not isinstance(records, list) or not records:
                raise ValueError('saved selection is not a nonempty route list')
            seen, grid_cost, continuous_cost, checked = set(), 0.0, 0.0, []
            for ordinal, original in enumerate(records):
                if not isinstance(original, dict):
                    raise ValueError(f'route {ordinal}: record is not an object')
                record = deepcopy(original)
                if not record.get('trips') or len(set(record['trips'])) != len(record['trips']):
                    raise ValueError(f'route {ordinal}: empty/repeated trips')
                record = audit_energy(stub, record)
                realized, detail = realize_expanded_path(problem, record, g_kwh=stub.g,
                    charge_kw=stub.charge_kw, reserve_kwh=stub.reserve, soc_step=stub.soc_step,
                    block_min=stub.block_min, time_model='event')
                if realized is None:
                    raise ValueError(f'route {ordinal}: {detail}')
                reason = validate_injected_route(problem, realized, stub.g, stub.charge_kw,
                                                  stub.reserve, HORIZON_MIN, arrival_grace_min=0.0)
                if reason:
                    raise ValueError(f'route {ordinal}: {reason}')
                costs = realized_costs(realized, detail['mapping'], station_prices=curves)
                cost = costs['recomputed_expanded_grid_cost']
                realized_cost = costs['continuous_realized_cost']
                if not math.isfinite(realized_cost) or cost < realized_cost - 1e-6:
                    raise ValueError(f'route {ordinal}: nonfinite/inconsistent grid and realized costs')
                if any(record.get(k, 1) != 1 for k in ('weight', 'route_weight', 'multiplicity')):
                    raise ValueError(f'route {ordinal}: nonbinary serialized multiplicity')
                if not math.isfinite(cost) or not math.isclose(cost, float(record['cost']), rel_tol=0, abs_tol=1e-6):
                    raise ValueError(f'route {ordinal}: stored/recomputed cost mismatch')
                occ = {k: v for k, v in record_occupancy(record).items() if plugs.get(k[0]) is not None}
                key = (frozenset(record['trips']), record['terminal_energy_kwh'], cost, tuple(sorted(occ.items())))
                if key in seen:
                    raise ValueError('duplicate binary master column in saved selection')
                seen.add(key)
                grid_cost += cost
                continuous_cost += costs['continuous_realized_cost']
                checked.append(record)
            if not math.isfinite(grid_cost) or not math.isfinite(continuous_cost):
                raise ValueError('nonfinite selection objective')
            ctx = SimpleNamespace(records=checked, trip_rows=problem.trips, plugs=plugs,
                                  partition=physics['coverage'] == 'partition',
                                  target=cons['terminal_target_kwh'], fleet_cap=cons['fleet_cap'])
            problems = audit_selection(ctx, list(range(len(checked))))
            if problems:
                raise ValueError('; '.join(problems))
            audit.update(accepted=True, input_role_policy=policy, input_role_hashes=observed_hashes,
                         fleet=len(checked), recomputed_grid_objective=grid_cost,
                         recomputed_continuous_objective=continuous_cost,
                         scope='configured frozen adjacency/event physics and serialized master; raw GIRO transfers unaudited')
            candidates.append(dict(source=source, fleet=len(checked), charging_cost=grid_cost-len(checked)*BUS_COST_KX,
                                   value=grid_cost, audit=audit))
        except (KeyError, TypeError, ValueError, RuntimeError, OSError, IndexError) as exc:
            audit['problems'].append(str(exc))
    if not candidates:
        return dict(source=None, value=None, note='no audited conservative integer upper bound', selection_audits=audits)
    best = min(candidates, key=lambda c: c['value'])
    best['selection_audits'] = audits
    return best


def _exact_certificate(summary):
    """True when the CG certificate rests on EXACT pricing at the final true duals.

    run_capacity_terminal_cg.cg_loop can stop 'pricing_certified_within_tolerance' after pricing only
    at the Wentges-SMOOTHED point: if every smoothed column with true rc < -rc_eps is already in the
    RMP, the stop fires although the true duals were never priced, and last_iteration.min_reduced_cost
    is then not the global minimum (base 40c531a1, lines 194-247).  Plain 'pricing_certified' always
    follows exact pricing (a non-empty smoothed batch has rc < -rc_eps), as does any stop without
    smoothing or after a mispricing fallback.  Unknown smoothing counts as smoothing (conservative).
    """
    if not summary.get('cg_pricing_certified'):
        return False
    if summary.get('cg_stop') == 'pricing_certified':
        return True
    smoothing = summary.get('smoothing')
    return smoothing == 0 or bool((summary.get('last_iteration') or {}).get('smoothing_mispriced'))


def bound_report(conservative, optimistic, optimistic_iterations=None, **audit_context):
    """Optimistic LB vs conservative LP vs UB and the de Vos two-part gap split (combined objective)."""
    if _exact_certificate(optimistic):
        lb = dict(source='certified_weighted_lp_bound',
                  value=_finite_value(optimistic.get('weighted_full_graph_capacity_lp_lower_bound')),
                  rmp_objective=_finite_value((optimistic.get('last_iteration') or {}).get('rmp_objective')),
                  route_weight=(optimistic.get('last_iteration') or {}).get('route_weight'))
    else:
        best = _best_lagrangian(optimistic_iterations)
        lb = dict(source=None if best is None else
                  'best_lagrangian_bound_tolerance_stop_at_smoothed_duals' if optimistic.get('cg_pricing_certified')
                  else 'best_lagrangian_bound_uncertified_cg', value=best, cg_stop=optimistic.get('cg_stop'))
    if _exact_certificate(conservative):
        last = conservative.get('last_iteration') or {}
        lp = dict(source='certified_conservative_lp', value=_finite_value(last.get('rmp_objective')),
                  weighted_lower_bound=_finite_value(conservative.get('weighted_full_graph_capacity_lp_lower_bound')),
                  route_weight=last.get('route_weight'))
    else:
        lp = dict(source=None, value=None, cg_stop=conservative.get('cg_stop'),
                  rmp_objective_unverified=_finite_value((conservative.get('last_iteration') or {}).get('rmp_objective')),
                  note='conservative LP not certified (or tolerance stop at smoothed duals): split unavailable')
    for endpoint in (lb, lp):
        if endpoint['value'] is None and endpoint['source'] is not None:
            endpoint.update(source=None, note='missing/nonfinite bound endpoint; no certificate reported')
    ub = _upper_bound(conservative, **audit_context)
    mismatches = _check_compatible(conservative, optimistic, True)
    diagnostics = None
    if mismatches:
        diagnostics = dict(optimistic_lower_bound=deepcopy(lb), conservative_lp=deepcopy(lp), upper_bound=deepcopy(ub))
        for bound in (lb, lp, ub):
            bound.update(source=None, value=None, note="incompatible frozen models: combined bounds suppressed")
    split = dict(discretization_part=None, integer_part=None, total=None,
                 labels=dict(discretization_part='optimistic relaxation to conservative LP difference; includes relaxation slack',
                             integer_part='conservative LP to audited finite-pool incumbent difference; includes integrality and pool/search slack'))
    if lb['value'] is not None and lp['value'] is not None:
        split['discretization_part'] = lp['value'] - lb['value']
    if lp['value'] is not None and ub['value'] is not None:
        split['integer_part'] = ub['value'] - lp['value']
    if lb['value'] is not None and ub['value'] is not None:
        split['total'] = ub['value'] - lb['value']
        if ub['value'] > 0:
            split['total_pct_of_ub'] = 100.0 * split['total'] / ub['value']
        charging = ub['charging_cost']
        if charging > 0:
            # BUS_COST_KX = 1e5 per bus swamps the objective: also express the gap in charging-cost terms
            # (meaningful when the bounds' route weights equal the UB fleet; see route_weight fields).
            split['total_pct_of_ub_charging_cost'] = 100.0 * split['total'] / charging
        if split['discretization_part'] is not None and split['total'] > 0:
            split['discretization_share'] = split['discretization_part'] / split['total']
            split['integer_share'] = split['integer_part'] / split['total']
    if lb['value'] is not None and lp['value'] is not None and lb['value'] > lp['value'] + 1e-6:
        split['warning'] = 'optimistic LB above conservative LP: inputs/physics mismatch or a bug'
    return dict(optimistic_lower_bound=lb, conservative_lp=lp, upper_bound=ub, gap_split=split,
                common_model_valid=not mismatches, compatibility_problems=mismatches, mismatched_model_diagnostics=diagnostics,
                occupancy_rule=OCCUPANCY_RULE, proof_scope=PROOF_SCOPE if not mismatches else
                'No common-model bound claim: frozen input/physics compatibility failed.',
                literature='de Vos, van Lieshout, Dollevoet (TS 2024) Section 4.2.3 dual network; '
                           'Table 10 gap split')


COMPAT_KEYS = ('terminal_target_kwh', 'fleet_cap', 'plugs')


def _check_compatible(conservative, optimistic, allow):
    problems = []
    for key in COMPAT_KEYS:
        if key not in conservative or key not in optimistic or conservative[key] != optimistic[key]:
            problems.append(key)
    roles = []
    for label, summary in (('conservative', conservative), ('optimistic', optimistic)):
        for key in ('terminal_target_kwh', 'fleet_cap'):
            value = summary.get(key)
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                problems.append(f'{label}.{key}: missing/invalid')
        try:
            _normalized_plugs(summary.get('plugs'))
        except (TypeError, ValueError) as exc:
            problems.append(f'{label}.plugs: {exc}')
        try:
            hashes, _, _ = _input_roles(summary)
            roles.append(hashes)
        except (TypeError, ValueError) as exc:
            problems.append(f'{label}.input_hashes: {exc}')
            roles.append(None)
    if all(role is not None for role in roles):
        problems.extend(f'input_hashes.{role}' for role in INPUT_ROLES if roles[0][role] != roles[1][role])
    cp, op = conservative.get('physics') or {}, optimistic.get('physics') or {}
    if not isinstance(cp, dict):
        problems.append('conservative.physics: not an object'); cp = {}
    if not isinstance(op, dict):
        problems.append('optimistic.physics: not an object'); op = {}
    for label, physics in (('conservative', cp), ('optimistic', op)):
        problems.extend(f'{label}.physics.{key}: missing/invalid' for key in _physics_problems(physics))
    optional = (set(cp) | set(op)) - {'plug_rows', 'occupancy_rule'}
    for key in sorted(set(REQUIRED_PHYSICS) | optional):
        if key not in cp or key not in op or cp[key] is None or op[key] is None or cp[key] != op[key]:
            problems.append(f'physics.{key}')
    for key in ('master_sense', 'master_senses', 'coverage', 'max_trip2trip_min', 'connection_limits', 'beta'):
        if key in conservative or key in optimistic:
            if key not in conservative or key not in optimistic or conservative[key] != optimistic[key]:
                problems.append(key)
    if problems and not allow:
        raise SystemExit(f'conservative summary does not match this run: {problems} (use --allow-mismatch for diagnostics only)')
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--csv', required=True)
    p.add_argument('--prices', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--target', type=float, default=280.7833253)
    p.add_argument('--fleet-cap', type=int, default=5)
    p.add_argument('--plugs', default=json.dumps(DEFAULT_PLUGS))
    p.add_argument('--soc-step', type=float, default=2.5, help='SOC grid step in kWh (both graphs)')
    p.add_argument('--charge-kw', type=float, default=350.0, help='default charging power (kW)')
    p.add_argument('--station-kw', default=None,
                   help="per-station overrides, e.g. 'PARX=60' (GIRO depot); same map on both graphs")
    p.add_argument('--battery-kwh', type=float, default=240.0)
    p.add_argument('--start-fee', type=float, default=0.0, help='per-charge start fee (chains used 5)')
    p.add_argument('--non-strict-tariff', action='store_true')
    p.add_argument('--optimistic-cg-seconds', type=float, default=14400)
    p.add_argument('--smoothing', type=float, default=0.0, help='Wentges alpha for the optimistic CG (0 = off)')
    p.add_argument('--batch-size', type=int, default=30)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--conservative-summary', help='summary.json of a finished run_capacity_terminal_cg.py run')
    src.add_argument('--run-conservative', action='store_true', help='run the conservative CG+MIP here first')
    p.add_argument('--cg-seconds', type=float, default=14400, help='conservative CG budget (--run-conservative)')
    p.add_argument('--mip-seconds', type=float, default=3600, help='conservative MIP budget (--run-conservative)')
    p.add_argument('--dive-seconds', type=float, default=0.0, help='conservative dive budget (--run-conservative)')
    p.add_argument('--dive-theta', type=float, default=0.7)
    p.add_argument('--conservative-smoothing', type=float, default=0.0)
    p.add_argument('--allow-mismatch', action='store_true')
    args = p.parse_args()
    if config.CHARGE_START_COST != args.start_fee:
        raise RuntimeError('start fee was not applied before imports')
    from master_lp_gurobi import gurobi_preflight
    gurobi_preflight()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    data = Path(args.data_dir)
    problem = build_problem(data, args.csv, max_station_to_trip_wait_min=HORIZON_MIN)
    prices = load_station_hourly_prices(Path(args.prices), CHARGING_STATIONS)
    plugs = json.loads(args.plugs)
    from station_power import StationPower, parse_station_kw
    power = StationPower(args.charge_kw, parse_station_kw(args.station_kw))
    graph_kw = dict(plugs=plugs, soc_step=args.soc_step, block_min=5, g_kwh=args.battery_kwh, charge_kw=args.charge_kw,
                    reserve_kwh=0, strict_tariff_coverage=not args.non_strict_tariff, station_kw=power.overrides)
    # station_kw is recorded only when it differs from uniform power (legacy summaries stay identical)
    physics = dict(battery_kwh=args.battery_kwh, initial_kwh=args.battery_kwh, **power.record(),
                   reserve_kwh=0, soc_step=args.soc_step, time_step=5, charge_start_fee=args.start_fee,
                   non_strict_tariff=bool(args.non_strict_tariff), coverage='cover', shared_capacity=True,
                   bus_cost_kx=BUS_COST_KX,
                   max_trip2trip_min=57.0, max_station_to_trip_wait_min=HORIZON_MIN)
    input_paths = dict(zip(INPUT_ROLES, (data / args.csv, Path(args.prices), data / 'Ref_dict.csv', data / 'par_ref_dhd.csv')))
    inputs = dict(data_dir=str(data), instance=str(data / args.csv), tariff=str(Path(args.prices)))
    hashes = {str(path): sha(path) for path in
              [data / args.csv, Path(args.prices), data / 'Ref_dict.csv', data / 'par_ref_dhd.csv']}

    if args.run_conservative:
        tick = time.monotonic()
        net = CapacityTerminalNetwork(problem, prices, **graph_kw)
        graph_seconds = time.monotonic() - tick
        conservative = run(net, out / 'conservative', target=args.target, fleet_cap=args.fleet_cap,
                           cg_seconds=args.cg_seconds, mip_seconds=args.mip_seconds,
                           batch_size=args.batch_size, smoothing=args.conservative_smoothing,
                           dive_seconds=args.dive_seconds, dive_theta=args.dive_theta)
        conservative.update(graph_seconds=graph_seconds, plugs=plugs, physics=physics, input_hashes=hashes, inputs=inputs,
                            packed_arcs=int(net.n_arcs), smoothing=args.conservative_smoothing)
        save(out / 'conservative' / 'summary.json', conservative)
        del net
        gc.collect()
        conservative_path = out / 'conservative' / 'summary.json'
    else:
        conservative_path = Path(args.conservative_summary)
        conservative = json.loads(conservative_path.read_text())
        # fail fast, before the optimistic CG, if the conservative run is for another cell
        _check_compatible(conservative, dict(terminal_target_kwh=args.target, fleet_cap=args.fleet_cap, plugs=plugs,
                                             input_hashes=hashes, inputs=inputs, physics=physics), args.allow_mismatch)

    tick = time.monotonic()
    net = OptimisticCapacityNetwork(problem, prices, **graph_kw)
    graph_seconds = time.monotonic() - tick
    optimistic = run(net, out / 'optimistic', target=args.target, fleet_cap=args.fleet_cap,
                     cg_seconds=args.optimistic_cg_seconds, mip_seconds=None, batch_size=args.batch_size,
                     smoothing=args.smoothing)
    optimistic.update(graph_seconds=graph_seconds, plugs=plugs, physics=physics, input_hashes=hashes, inputs=inputs,
                      packed_arcs=int(net.n_arcs), smoothing=args.smoothing, capacity_alternatives=net.n_alternatives,
                      capacity_window_keys=int(len(net.key_arrival)),
                      occupancy_rule=OCCUPANCY_RULE, proof_scope=PROOF_SCOPE,
                      graph='optimistic (de Vos dual network): ceil SOC, minimum landing energy, '
                            'strict-midpoint plug rows')
    save(out / 'optimistic' / 'summary.json', optimistic)
    mismatches = _check_compatible(conservative, optimistic, args.allow_mismatch)
    iterations = json.loads((out / 'optimistic' / 'iterations.json').read_text()) \
        if (out / 'optimistic' / 'iterations.json').exists() else []
    report = bound_report(conservative, optimistic, iterations, selection_dir=conservative_path.parent,
                          problem=problem, prices=prices, input_paths=input_paths)
    report.update(conservative_summary=str(conservative_path), optimistic_dir=str(out / 'optimistic'),
                  mismatches_allowed=mismatches, inputs=dict(data_dir=str(data), instance=args.csv,
                                                             tariff=args.prices),
                  physics=physics, plugs=plugs, target=args.target, fleet_cap=args.fleet_cap)
    save(out / 'bound_report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
