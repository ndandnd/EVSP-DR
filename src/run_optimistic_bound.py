"""de Vos-style discretization-independent lower bound for the plug-capacity EVSP and the two-part gap.

Runs column generation on the OPTIMISTIC event graph (optimistic_event_pricer) with the same master
as run_capacity_terminal_cg.run (trip cover >= 1, aggregate return energy >= target, fleet <= cap,
lazily generated plug rows, here read as instants m + 0.5 with strict containment) and reports

    optimistic LB  <=  continuous-model optimum  <=  conservative pool-MIP / dive UB,

together with the de Vos et al. (TS 2024, Table 10 discussion) split of the optimality gap:

    discretization part = conservative LP - optimistic LB
    integer part        = UB - conservative LP.

The conservative numbers come either from a finished run_capacity_terminal_cg.py summary
(--conservative-summary, recommended: two 8.7M-arc graphs in one process is wasteful) or from a
conservative run in this process (--run-conservative, before the optimistic graph is built).

Exit status 0 when a report was written (even if the CG did not certify: the report then uses the
best Lagrangian bound and says so).
"""
import argparse
import gc
import json
import math
import time
from pathlib import Path

# Importing the conservative runner first applies --start-fee to config before any pricer module.
from run_capacity_terminal_cg import DEFAULT_PLUGS, run  # noqa: E402
import config  # noqa: E402
from audit_giro_known_columns import build_problem, HORIZON_MIN  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork  # noqa: E402
from config import BUS_COST_KX, CHARGING_STATIONS  # noqa: E402
from optimistic_event_pricer import OCCUPANCY_RULE, OptimisticCapacityNetwork  # noqa: E402
from run_terminal_energy_cg import save, sha  # noqa: E402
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


def _upper_bound(cons):
    """Best plug-feasible integer solution of the conservative run (pool MIP or integral dive)."""
    candidates = []
    stage = cons.get('charging_stage') or {}
    if stage.get('cost') is not None and stage.get('fleet') and cons.get('selected_plug_violations') == {}:
        candidates.append(dict(source='conservative_pool_mip', fleet=int(stage['fleet']),
                               charging_cost=float(stage['cost']),
                               value=int(stage['fleet']) * BUS_COST_KX + float(stage['cost'])))
    dive = cons.get('dive') or {}
    if dive.get('state') == 'integral' and dive.get('buses') is not None:
        candidates.append(dict(source='conservative_dive', fleet=int(dive['buses']),
                               charging_cost=float(dive['charging_cost']),
                               value=int(dive['buses']) * BUS_COST_KX + float(dive['charging_cost'])))
    if not candidates:
        return dict(source=None, value=None, note='no plug-feasible integer solution in the conservative run')
    return min(candidates, key=lambda c: c['value'])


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


def bound_report(conservative, optimistic, optimistic_iterations=None):
    """Optimistic LB vs conservative LP vs UB and the de Vos two-part gap split (combined objective)."""
    if _exact_certificate(optimistic):
        lb = dict(source='certified_weighted_lp_bound',
                  value=float(optimistic['weighted_full_graph_capacity_lp_lower_bound']),
                  rmp_objective=float(optimistic['last_iteration']['rmp_objective']),
                  route_weight=optimistic['last_iteration'].get('route_weight'))
    else:
        best = _best_lagrangian(optimistic_iterations)
        lb = dict(source=None if best is None else
                  'best_lagrangian_bound_tolerance_stop_at_smoothed_duals' if optimistic.get('cg_pricing_certified')
                  else 'best_lagrangian_bound_uncertified_cg', value=best, cg_stop=optimistic.get('cg_stop'))
    if _exact_certificate(conservative):
        last = conservative['last_iteration']
        lp = dict(source='certified_conservative_lp', value=float(last['rmp_objective']),
                  weighted_lower_bound=conservative.get('weighted_full_graph_capacity_lp_lower_bound'),
                  route_weight=last.get('route_weight'))
    else:
        lp = dict(source=None, value=None, cg_stop=conservative.get('cg_stop'),
                  rmp_objective_unverified=(conservative.get('last_iteration') or {}).get('rmp_objective'),
                  note='conservative LP not certified (or tolerance stop at smoothed duals): split unavailable')
    ub = _upper_bound(conservative)
    split = dict(discretization_part=None, integer_part=None, total=None)
    if lb['value'] is not None and lp['value'] is not None:
        split['discretization_part'] = lp['value'] - lb['value']
    if lp['value'] is not None and ub['value'] is not None:
        split['integer_part'] = ub['value'] - lp['value']
    if lb['value'] is not None and ub['value'] is not None:
        split['total'] = ub['value'] - lb['value']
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
                occupancy_rule=OCCUPANCY_RULE, proof_scope=PROOF_SCOPE,
                literature='de Vos, van Lieshout, Dollevoet (TS 2024) Section 4.2.3 dual network; '
                           'Table 10 gap split')


COMPAT_KEYS = ('terminal_target_kwh', 'fleet_cap')


def _check_compatible(conservative, optimistic, allow):
    problems = [k for k in COMPAT_KEYS if conservative.get(k) != optimistic.get(k)]
    if 'plugs' in conservative and 'plugs' in optimistic and conservative['plugs'] != optimistic['plugs']:
        problems.append('plugs')
    if 'input_hashes' in conservative and 'input_hashes' in optimistic:
        # compare by file name: the two runs may spell the data directory differently
        ch = {Path(k).name: v for k, v in conservative['input_hashes'].items()}
        oh = {Path(k).name: v for k, v in optimistic['input_hashes'].items()}
        problems += [f'input_hashes.{name}' for name in sorted(set(ch) & set(oh)) if ch[name] != oh[name]]
    cp, op = conservative.get('physics') or {}, optimistic.get('physics') or {}
    for key in ('battery_kwh', 'charge_kw', 'reserve_kwh', 'soc_step', 'charge_start_fee', 'non_strict_tariff'):
        if key in cp and key in op and cp[key] != op[key]:
            problems.append(f'physics.{key}')
    if problems and not allow:
        raise SystemExit(f'conservative summary does not match this run: {problems} (use --allow-mismatch)')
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
    p.add_argument('--charge-kw', type=float, default=350.0)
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
    graph_kw = dict(plugs=plugs, soc_step=args.soc_step, block_min=5, g_kwh=args.battery_kwh, charge_kw=args.charge_kw,
                    reserve_kwh=0, strict_tariff_coverage=not args.non_strict_tariff)
    physics = dict(battery_kwh=args.battery_kwh, initial_kwh=args.battery_kwh, charge_kw=args.charge_kw,
                   reserve_kwh=0, soc_step=args.soc_step, time_step=5, charge_start_fee=args.start_fee,
                   non_strict_tariff=bool(args.non_strict_tariff), coverage='cover')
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
        conservative.update(graph_seconds=graph_seconds, plugs=plugs, physics=physics, input_hashes=hashes,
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
                                             input_hashes=hashes, physics=physics), args.allow_mismatch)

    tick = time.monotonic()
    net = OptimisticCapacityNetwork(problem, prices, **graph_kw)
    graph_seconds = time.monotonic() - tick
    optimistic = run(net, out / 'optimistic', target=args.target, fleet_cap=args.fleet_cap,
                     cg_seconds=args.optimistic_cg_seconds, mip_seconds=None, batch_size=args.batch_size,
                     smoothing=args.smoothing)
    optimistic.update(graph_seconds=graph_seconds, plugs=plugs, physics=physics, input_hashes=hashes,
                      packed_arcs=int(net.n_arcs), smoothing=args.smoothing, capacity_alternatives=net.n_alternatives,
                      capacity_window_keys=int(len(net.key_arrival)),
                      occupancy_rule=OCCUPANCY_RULE, proof_scope=PROOF_SCOPE,
                      graph='optimistic (de Vos dual network): ceil SOC, minimum landing energy, '
                            'strict-midpoint plug rows')
    save(out / 'optimistic' / 'summary.json', optimistic)
    mismatches = _check_compatible(conservative, optimistic, args.allow_mismatch)
    iterations = json.loads((out / 'optimistic' / 'iterations.json').read_text()) \
        if (out / 'optimistic' / 'iterations.json').exists() else []
    report = bound_report(conservative, optimistic, iterations)
    report.update(conservative_summary=str(conservative_path), optimistic_dir=str(out / 'optimistic'),
                  mismatches_allowed=mismatches, inputs=dict(data_dir=str(data), instance=args.csv,
                                                             tariff=args.prices),
                  physics=physics, plugs=plugs, target=args.target, fleet_cap=args.fleet_cap)
    save(out / 'bound_report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
