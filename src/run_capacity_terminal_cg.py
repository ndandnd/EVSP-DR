"""Terminal-energy CG with charger-plug capacity: lazy plug rows + exact packed capacity pricing.

Same master as run_terminal_energy_cg.run (trip covering >= 1, aggregate return energy >= target,
fleet <= cap) plus plug rows  sum_r occ_r(s, m) x_r <= plugs[s]  for (station s, minute m), with
occ from the conservative 1-minute rule of capacity_event_pricer.  Plug rows are generated lazily:
after each restricted-LP solve, rows violated by the current solution are added and the LP is
re-solved before pricing.  Pricing is exact for all generated rows (capacity_terminal_batch with
lambda = -dual); rows not yet generated have dual 0.  The CG stops certified when no row is
violated and no column prices out, so the final LP value is the full capacity-LP value on the
event grid.  Before the MIP every plug row touched by any column whose total occupancy could
exceed the plug count is added, so the integer selection is plug-feasible at minute resolution.
"""
import argparse
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import config
# Start fee must be set before pricing/replay modules import it (campaign default 0; chains used 5).
config.CHARGE_START_COST = (float(sys.argv[sys.argv.index('--start-fee') + 1])
                            if '--start-fee' in sys.argv else 0.0)

from audit_giro_known_columns import build_problem, HORIZON_MIN  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork, record_occupancy  # noqa: E402
from config import BUS_COST_KX, CHARGING_STATIONS  # noqa: E402
from run_terminal_energy_cg import audit_energy, save, sha, NO_SELECTION_EXIT  # noqa: E402
from utils_v2 import load_station_hourly_prices  # noqa: E402

BIG_M = 1e8  # artificial cost in phase II; must exceed any route cost
DEFAULT_PLUGS = {'2190L': 1, '4808': 1, '7880C': 1, 'JON_A': 1, '3127L': 2, 'PARX': None}


def run(net, out, *, target, fleet_cap, cg_seconds, mip_seconds, batch_size=30, seeds=(),
        max_iters=100000, rc_eps=1e-6, viol_tol=1e-6, smoothing=0.0, dive_seconds=0.0, dive_theta=0.7,
        integer_pricing_seconds=0.0, integer_pricing_options=None):
    import gurobipy as gp
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    plugs = net.plugs
    started = time.monotonic()
    m = gp.Model('capacity_terminal_cg')
    m.Params.Threads = 1
    m.Params.Method = 1
    m.Params.LogFile = str(out / 'cg.gurobi.log')
    rows = {t: m.addConstr(gp.LinExpr() >= 1, name=f'trip_{t}') for t in net.problem.trips}
    energy_row = m.addConstr(gp.LinExpr() >= target, name='aggregate_return_energy_kwh')
    fleet_row = m.addConstr(gp.LinExpr() <= fleet_cap, name='fleet_cap')
    artificial = [m.addVar(obj=1, column=gp.Column([1], [row])) for row in rows.values()]
    artificial.append(m.addVar(obj=1 / net.g, column=gp.Column([1], [energy_row])))
    cap_rows = {}
    incidence = defaultdict(list)  # (station, minute) -> [(var, count)]
    records, variables, seen = [], [], set()
    phase = 'artificial-elimination'
    history = []
    certified = False
    stop = 'iteration_limit'
    pricing_s = lp_s = 0.0
    rows_added_total = 0
    center, best_bound = None, -math.inf  # Wentges stability center (trip, beta, gamma, plug duals)

    def mix(a, b, alpha):
        trips = {t: alpha * a[0].get(t, 0.0) + (1 - alpha) * b[0].get(t, 0.0) for t in rows}
        plugsd = {k: alpha * a[3].get(k, 0.0) + (1 - alpha) * b[3].get(k, 0.0) for k in set(a[3]) | set(b[3])}
        return (trips, alpha * a[1] + (1 - alpha) * b[1], alpha * a[2] + (1 - alpha) * b[2],
                {k: v for k, v in plugsd.items() if v > 1e-12})

    def lagrangian(point, min_rc):
        # dual objective of the current master (rows not yet generated have dual 0) + K * min rc
        value = (sum(point[0].values()) + point[1] * target + point[2] * fleet_cap
                 - sum(lam * plugs[k[0]] for k, lam in point[3].items()))
        return value + fleet_cap * min(0.0, min_rc)

    def true_rc(record, point):
        occ = record_occupancy(record)
        return (record['cost'] - sum(point[0].get(t, 0.0) for t in record['trips'])
                - point[1] * record['terminal_energy_kwh'] - point[2]
                + sum(point[3].get(k, 0.0) * c for k, c in occ.items()))

    def add(record):
        record = audit_energy(net, dict(record))
        if not record['trips'] or len(set(record['trips'])) != len(record['trips']):
            raise RuntimeError('Empty or repeated-trip route')
        occ = {k: v for k, v in record_occupancy(record).items() if plugs.get(k[0]) is not None}
        key = (frozenset(record['trips']), record['terminal_energy_kwh'], record['cost'],
               tuple(sorted(occ.items())))
        if key in seen:
            return False
        seen.add(key)
        coefficients = [1.0] * len(record['trips']) + [record['terminal_energy_kwh'], 1.0]
        constraints = [rows[t] for t in record['trips']] + [energy_row, fleet_row]
        for k, count in occ.items():
            if k in cap_rows:
                coefficients.append(float(count))
                constraints.append(cap_rows[k])
        var = m.addVar(obj=0 if phase == 'artificial-elimination' else record['cost'],
                       column=gp.Column(coefficients, constraints))
        for k, count in occ.items():
            incidence[k].append((var, count))
        record['capacity_occupancy'] = sorted([s, mm, c] for (s, mm), c in occ.items())
        variables.append(var)
        records.append(record)
        with (out / 'columns.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return True

    def add_rows(keys):
        for k in keys:
            if k in cap_rows:
                continue
            expr = gp.LinExpr([float(c) for _v, c in incidence[k]], [v for v, _c in incidence[k]])
            cap_rows[k] = m.addConstr(expr <= plugs[k[0]], name=f'plug_{k[0]}_{k[1]}')
        return len(keys)

    def violated():
        out_keys = []
        for k, items in incidence.items():
            if k in cap_rows:
                continue
            load = sum(v.X * c for v, c in items)
            if load > plugs[k[0]] + viol_tol:
                out_keys.append(k)
        return out_keys

    for record in seeds:
        add(record)
    if not seeds:
        for node, cost, trip, source_action in net._source_candidates():
            for sink_cost, energy, action in net.terminal_options.get(node, []):
                if action['kind'] == 'direct':
                    record = net._record([source_action, action])
                    record['terminal_energy_kwh'] = energy
                    add(record)
    def cg_loop(deadline, blocked, smoothing):
        nonlocal phase, center, best_bound, pricing_s, lp_s, rows_added_total
        stop, certified = 'iteration_limit', False
        for iteration in range(max_iters):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stop = 'cg_time_limit'
                break
            m.Params.TimeLimit = remaining
            tick = time.monotonic()
            m.optimize()
            if phase == 'combined-cost' and m.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD):
                # new plug rows cut off every current column combination: re-admit the big-M slacks
                for v in artificial:
                    v.UB = gp.GRB.INFINITY
                m.optimize()
            elif (phase == 'combined-cost' and m.Status == gp.GRB.OPTIMAL
                  and any(v.UB > 0 for v in artificial) and all(v.X <= 1e-9 for v in artificial)):
                # slacks at zero but basic pin huge degenerate duals (~BIG_M): switch them off again
                for v in artificial:
                    v.UB = 0.0
                m.optimize()
            lp_s += time.monotonic() - tick
            if m.Status != gp.GRB.OPTIMAL:
                stop = 'restricted_lp_not_optimal'
                break
            if phase == 'artificial-elimination' and m.ObjVal <= 1e-8:
                # Big-M phase II: plug rows added later can cut off every current column, so the
                # artificials stay available at a prohibitive cost instead of being removed.
                for v in artificial[:-1]:
                    v.Obj = BIG_M
                    v.UB = 0.0
                artificial[-1].Obj = BIG_M / net.g
                artificial[-1].UB = 0.0
                phase = 'combined-cost'
                for v, record in zip(variables, records):
                    v.Obj = record['cost']
                continue
            new_rows = []
            if phase == 'combined-cost':
                new_rows = violated()
                if new_rows:
                    rows_added_total += add_rows(new_rows)
                    history.append(dict(iteration=iteration, phase=phase, event='plug_rows_added',
                                        rows_added=len(new_rows), plug_rows=len(cap_rows),
                                        rmp_objective=m.ObjVal, elapsed_s=time.monotonic() - started))
                    continue
            tick = time.monotonic()
            duals = {t: r.Pi for t, r in rows.items()}
            if phase == 'combined-cost':
                cap_duals = {k: -row.Pi for k, row in cap_rows.items() if row.Pi < -1e-12}
                true = (duals, energy_row.Pi, fleet_row.Pi, cap_duals)
                mispriced = False
                if smoothing > 0 and center is not None:
                    point = mix(center, true, smoothing)
                    batch = net.capacity_terminal_batch(point[0], {**point[3], **blocked}, terminal_dual=point[1],
                                                        route_dual=point[2], objective=phase, limit=batch_size)
                    bound = lagrangian(point, batch[0]['rc'] if batch else 0.0)
                    if bound > best_bound:
                        best_bound, center = bound, point
                    for item in batch:
                        item['rc'] = true_rc(item['record'], true)
                    batch = sorted((item for item in batch if item['rc'] < -rc_eps), key=lambda x: x['rc'])
                    mispriced = not batch
                if smoothing == 0 or center is None or mispriced:
                    batch = net.capacity_terminal_batch(duals, {**cap_duals, **blocked}, terminal_dual=energy_row.Pi,
                                                        route_dual=fleet_row.Pi, objective=phase, limit=batch_size)
                    bound = lagrangian(true, batch[0]['rc'] if batch else 0.0)
                    if bound > best_bound or center is None:
                        best_bound, center = max(bound, best_bound), true
                pricing_stats = dict(net.last_stats, smoothing_mispriced=mispriced, lagrangian_bound=best_bound)
            else:
                cap_duals = {}
                pricing_stats = {}
                batch = net.terminal_batch(duals, terminal_dual=energy_row.Pi, route_dual=fleet_row.Pi,
                                           objective=phase, limit=batch_size)
            pricing_s += time.monotonic() - tick
            min_rc = batch[0]['rc'] if batch else None
            history.append(dict(iteration=iteration, phase=phase, elapsed_s=time.monotonic() - started,
                                rmp_objective=m.ObjVal, route_weight=sum(v.X for v in variables),
                                terminal_dual=energy_row.Pi, fleet_dual=fleet_row.Pi,
                                min_reduced_cost=min_rc, columns=len(records), plug_rows=len(cap_rows),
                                active_plug_duals=len(cap_duals), lp_seconds=lp_s, pricing_seconds=pricing_s,
                                pricing_call_seconds=time.monotonic() - tick, **pricing_stats))
            save(out / 'iterations.json', history)
            if min_rc is None or min_rc >= -rc_eps:
                artificial_left = sum(v.X for v in artificial)
                certified = bool(batch) and phase == 'combined-cost' and artificial_left <= 1e-7
                stop = ('pricing_certified' if certified else
                        'capacity_infeasible_artificials_remain' if batch and phase == 'combined-cost' else
                        'phase_one_infeasible' if batch else 'no_route')
                break
            added = sum(add(item['record']) for item in batch if item['rc'] < -rc_eps)
            if not added:
                # every negative column already exists: its LP reduced cost is >= -tolerance, so the
                # negativity is numerical noise at the threshold. Accept as tolerance convergence when
                # small relative to the dual scale; otherwise stop for audit.
                scale = max([1.0, abs(energy_row.Pi), abs(fleet_row.Pi)] + [abs(r.Pi) for r in rows.values()])
                artificial_left = sum(v.X for v in artificial)
                if (phase == 'combined-cost' and min_rc >= -max(1e-4, 1e-12 * scale)
                        and artificial_left <= 1e-7):
                    certified = True
                    stop = 'pricing_certified_within_tolerance'
                    history[-1]['tolerance_certificate'] = dict(min_rc=min_rc, dual_scale=scale)
                else:
                    stop = 'negative_reduced_cost_duplicate_requires_audit'
                break
        return stop, certified

    stop, certified = cg_loop(started + cg_seconds, {}, smoothing)
    last = next((h for h in reversed(history) if 'min_reduced_cost' in h), None)
    summary = dict(cg_stop=stop, cg_pricing_certified=certified, cg_seconds=time.monotonic() - started,
                   terminal_target_kwh=target, fleet_cap=fleet_cap, columns=len(records),
                   plug_rows_generated=len(cap_rows), last_iteration=last,
                   proof_scope='expanded_event_graph_capacity_LP_if_certified (1-minute conservative plug rows); '
                               'MIP_finite_pool_only',
                   lp_seconds=lp_s, pricing_seconds=pricing_s,
                   columns_sha256=sha(out / 'columns.jsonl') if records else None)
    if certified:
        summary['weighted_full_graph_capacity_lp_lower_bound'] = (
            last['rmp_objective'] + fleet_cap * min(0.0, last['min_reduced_cost']))
        summary['certificate_tolerance'] = rc_eps
    save(out / 'summary.json', summary)
    dive_start = None
    if dive_seconds > 0 and phase == 'combined-cost':
        # GERAD / de Vos dive: fix the columns the LP is (nearly) sure about, keep pricing around
        # them, block plug minutes the fixed columns saturate, repeat until the LP is integral.
        dive_deadline = time.monotonic() + dive_seconds
        fixed, blocked, dive_log = set(), {}, []
        dive_state = 'time_limit'
        while time.monotonic() < dive_deadline:
            if m.Status != gp.GRB.OPTIMAL:
                dive_state = 'lp_not_optimal'
                break
            xs = [v.X for v in variables]
            art = sum(v.X for v in artificial)
            frac = sorted(((x, i) for i, x in enumerate(xs) if i not in fixed and 1e-6 < x < 1 - 1e-6),
                          reverse=True)
            if not frac:
                dive_state = 'integral' if art <= 1e-7 else 'infeasible_artificials'
                break
            load = defaultdict(int)
            for i in fixed:
                for st, mm, c in records[i]['capacity_occupancy']:
                    load[(st, mm)] += c
            chosen = []
            for x, i in frac:
                if chosen and x < dive_theta:
                    break
                if len(fixed) + len(chosen) + 1 > fleet_cap:
                    break
                occ = records[i]['capacity_occupancy']
                if any(load[(st, mm)] + c > plugs[st] for st, mm, c in occ):
                    continue
                chosen.append(i)
                for st, mm, c in occ:
                    load[(st, mm)] += c
            if not chosen:
                dive_state = 'no_fixable_column'
                break
            for i in chosen:
                variables[i].LB = 1.0
                fixed.add(i)
            blocked = {k: 1e7 for k, v in load.items() if v >= plugs[k[0]]}
            node_stop, _ = cg_loop(dive_deadline, blocked, 0.0)
            dive_log.append(dict(fixed=len(fixed), newly_fixed=[float(xs[i]) for i in chosen],
                                 blocked_minutes=len(blocked), node_stop=node_stop,
                                 rmp_objective=m.ObjVal if m.Status == gp.GRB.OPTIMAL else None,
                                 columns=len(records), elapsed_s=time.monotonic() - started))
            save(out / 'dive.json', dive_log)
        dive_selected = [i for i, v in enumerate(variables) if m.Status == gp.GRB.OPTIMAL and v.X > 1 - 1e-6]
        summary['dive'] = dict(state=dive_state, steps=len(dive_log), fixed=len(fixed),
                               rmp_objective=m.ObjVal if m.Status == gp.GRB.OPTIMAL else None,
                               columns_after_dive=len(records), theta=dive_theta)
        if dive_state == 'integral':
            sel = [records[i] for i in dive_selected]
            summary['dive'].update(buses=len(sel), charging_cost=sum(r['cost'] - BUS_COST_KX for r in sel))
            dive_start = set(dive_selected)
            save(out / 'dive_selected_routes.json', sel)
        for i in fixed:
            variables[i].LB = 0.0
        save(out / 'summary.json', summary)
    if integer_pricing_seconds > 0 and phase == 'combined-cost':
        # HEURISTIC integer-aware CG (IPColGen adaptation, src/integer_pricing.py): adds repair
        # columns to the pool and returns a plug-feasible selection used only as a MIP start.
        # The LP certificate fields above are final and are not touched.
        from types import SimpleNamespace
        from integer_pricing import integer_pricing
        ctx = SimpleNamespace(m=m, net=net, records=records, variables=variables, add=add, add_rows=add_rows,
                              violated=violated, rows=rows, energy_row=energy_row, fleet_row=fleet_row,
                              cap_rows=cap_rows, artificial=artificial, plugs=plugs, target=target,
                              fleet_cap=fleet_cap, out=out)
        ip = integer_pricing(ctx, integer_pricing_seconds, start=sorted(dive_start) if dive_start else None,
                             **(integer_pricing_options or {}))
        summary['integer_pricing'] = dict(ip['summary'], columns_sha256_after=sha(out / 'columns.jsonl'))
        if ip['incumbent'] is not None:
            dive_start = set(ip['incumbent'])
        save(out / 'summary.json', summary)
    # MIP: every plug row whose column total could exceed its plug count.
    add_rows([k for k, items in incidence.items()
              if k not in cap_rows and sum(c for _v, c in items) > plugs[k[0]]])
    summary['plug_rows_in_mip'] = len(cap_rows)
    for v in artificial:
        v.UB = 0
    for v in variables:
        v.VType = gp.GRB.BINARY
        v.Obj = 1
    m.Params.Threads = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    m.Params.MIPGap = 0
    m.Params.TimeLimit = mip_seconds / 2
    m.Params.LogFile = str(out / 'fleet.gurobi.log')
    if dive_start is not None:
        for i, v in enumerate(variables):
            v.Start = 1.0 if i in dive_start else 0.0
    tick = time.monotonic()
    m.optimize()
    summary['fleet_stage'] = dict(status=m.Status, seconds=time.monotonic() - tick,
                                  bound=m.ObjBound if m.Status != gp.GRB.INFEASIBLE else None,
                                  buses=round(m.ObjVal) if m.SolCount else None)
    if m.SolCount:
        cap = round(m.ObjVal)
        starts = [v.X for v in variables]
        m.addConstr(gp.quicksum(variables) <= cap, name='stage_one_incumbent_fleet_cap')
        for v, record, start in zip(variables, records, starts):
            v.Obj = record['cost'] - BUS_COST_KX
            v.Start = start
        m.Params.TimeLimit = max(1, mip_seconds - (time.monotonic() - tick))
        m.Params.LogFile = str(out / 'charging.gurobi.log')
        m.optimize()
        selected = [r for r, v in zip(records, variables) if m.SolCount and v.X > .5]
        summary['charging_stage'] = dict(status=m.Status, cost=m.ObjVal if m.SolCount else None,
                                         bound=m.ObjBound, fleet=len(selected) if selected else None)
        if selected:
            load = defaultdict(int)
            for r in selected:
                for s, mm, c in r['capacity_occupancy']:
                    load[(s, mm)] += c
            over = {f'{s}:{mm}': v for (s, mm), v in load.items() if v > plugs[s]}
            summary['selected_plug_violations'] = over
            summary['selected_terminal_kwh'] = sum(r['terminal_energy_kwh'] for r in selected)
            summary['selected_continuous_charging_cost'] = sum(
                r['continuous_realized_cost'] - BUS_COST_KX for r in selected)
            save(out / 'selected_routes.json', selected)
    save(out / 'summary.json', summary)
    m.dispose()
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-dir', required=True)
    p.add_argument('--csv', required=True)
    p.add_argument('--prices', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--cg-seconds', type=float, default=14400)
    p.add_argument('--mip-seconds', type=float, default=3600)
    p.add_argument('--target', type=float, default=280.7833253)
    p.add_argument('--fleet-cap', type=int, default=5)
    p.add_argument('--plugs', default=json.dumps(DEFAULT_PLUGS))
    p.add_argument('--smoothing', type=float, default=0.0, help='Wentges dual smoothing alpha (0 = off)')
    p.add_argument('--dive-seconds', type=float, default=0.0, help='GERAD/de Vos dive budget after CG (0 = off)')
    p.add_argument('--dive-theta', type=float, default=0.7, help='fix all columns with LP value >= theta per step')
    p.add_argument('--integer-pricing-seconds', type=float, default=0.0,
                   help='HEURISTIC IPColGen-style repair/improvement LNS before the pool MIP (0 = off)')
    p.add_argument('--integer-pricing-gamma', type=float, default=0.9, help='complementarity weight on LP duals')
    p.add_argument('--integer-pricing-beta0', type=float, default=0.5,
                   help='initial dynamic penalty, relative to the mean trip dual / plug-minute price scale')
    p.add_argument('--integer-pricing-rep-seconds', type=float, default=10.0, help='time cap per [REP] MIP')
    p.add_argument('--integer-pricing-rep-columns', choices=['pool', 'repair'], default='pool',
                   help='[REP] over Theorem-1-admissible pool columns (default) or repair columns only (paper)')
    p.add_argument('--charge-kw', type=float, default=350.0)
    p.add_argument('--battery-kwh', type=float, default=240.0)
    p.add_argument('--start-fee', type=float, default=0.0, help='per-charge start fee (chains used 5)')
    p.add_argument('--non-strict-tariff', action='store_true',
                   help='extend the last tariff hour to the horizon (24-hour tariffs used by the chains)')
    p.add_argument('--seed-routes', action='append', default=[],
                   help='route JSON list (e.g. a fixed_duty frontier_routes.json) added as initial columns')
    args = p.parse_args()
    from master_lp_gurobi import gurobi_preflight
    gurobi_preflight()
    data = Path(args.data_dir)
    problem = build_problem(data, args.csv, max_station_to_trip_wait_min=HORIZON_MIN)
    prices = load_station_hourly_prices(Path(args.prices), CHARGING_STATIONS)
    plugs = json.loads(args.plugs)
    tick = time.monotonic()
    if config.CHARGE_START_COST != args.start_fee:
        raise RuntimeError('start fee was not applied before imports')
    net = CapacityTerminalNetwork(problem, prices, plugs=plugs, soc_step=2.5, block_min=5,
                                  g_kwh=args.battery_kwh, charge_kw=args.charge_kw, reserve_kwh=0,
                                  strict_tariff_coverage=not args.non_strict_tariff)
    graph_seconds = time.monotonic() - tick
    seeds = []
    for path in args.seed_routes:
        seeds.extend(json.loads(Path(path).read_text()))
    result = run(net, args.out, target=args.target, fleet_cap=args.fleet_cap,
                 cg_seconds=args.cg_seconds, mip_seconds=args.mip_seconds, seeds=seeds,
                 smoothing=args.smoothing, dive_seconds=args.dive_seconds, dive_theta=args.dive_theta,
                 integer_pricing_seconds=args.integer_pricing_seconds,
                 integer_pricing_options=dict(gamma=args.integer_pricing_gamma, beta0=args.integer_pricing_beta0,
                                              rep_seconds=args.integer_pricing_rep_seconds,
                                              rep_columns=args.integer_pricing_rep_columns))
    result.update(graph_seconds=graph_seconds, plugs=plugs, smoothing=args.smoothing, seed_routes=args.seed_routes,
                  capacity_alternatives=net.n_alternatives, capacity_window_keys=int(len(net.key_arrival)),
                  capacity_terminal_alternatives=int(len(net.t_src)), packed_arcs=int(net.n_arcs))
    result['input_hashes'] = {str(path): sha(path) for path in
                              [data / args.csv, Path(args.prices), data / 'Ref_dict.csv', data / 'par_ref_dhd.csv']}
    result['inputs'] = dict(data_dir=str(data), instance=str(data / args.csv), tariff=str(Path(args.prices)))
    result['physics'] = dict(battery_kwh=args.battery_kwh, initial_kwh=args.battery_kwh, charge_kw=args.charge_kw,
                             reserve_kwh=0, soc_step=2.5, time_step=5, shared_capacity=True,
                             plug_rows='1-minute conservative, lazy', charge_start_fee=args.start_fee,
                             coverage='cover')
    result['dive_settings'] = dict(seconds=args.dive_seconds, theta=args.dive_theta)
    if args.integer_pricing_seconds > 0:
        result['integer_pricing_settings'] = dict(
            seconds=args.integer_pricing_seconds, gamma=args.integer_pricing_gamma, beta0=args.integer_pricing_beta0,
            rep_seconds=args.integer_pricing_rep_seconds, rep_columns=args.integer_pricing_rep_columns)
    selected = (Path(args.out) / 'selected_routes.json').is_file()
    result['selection_state'] = 'selected' if selected else 'no_selection'
    save(Path(args.out) / 'summary.json', result)
    if not selected:
        sys.exit(NO_SELECTION_EXIT)


if __name__ == '__main__':
    main()
