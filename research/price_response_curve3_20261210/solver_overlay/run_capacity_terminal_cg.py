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

curve copy (solver_src_curve_20261210, 10 Dec 2026): --charge-curve giro charges every station WITHOUT a
--station-kw override (the terminal chargers) on GIRO's state-of-charge curve (station_power.giro_terminal_curve,
step semantics, battery = --battery-kwh); overridden stations (PARX=60, required) keep constant power.  Pricing,
record building, realization, block costs and replay audits all use StationPower.minutes / energy_in.  Without
the flag (default 'none') every code path is the historical one.

curve2 copy (solver_src_curve2_20261210, 10 Dec 2026), --seed-joint-start only: every GIRO-timed copy placed by the
giro_windows method is admitted as an ordinary column even when other GIRO routes cannot be placed
(seed_joint_start.admit_giro_copies); giro_windows is tried before the matched-seeds early return and has its own
budget --seed-giro-seconds (default 600) next to --seed-joint-seconds (sequential search).  The complete GIRO-timed
set, when it passes the joint check, is the fleet-MIP start as before.  Without --seed-joint-start nothing changes.
"""
import argparse
import json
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
from dive_strategies import MODES as DIVE_MODES, DiveContext, run_dive  # noqa: E402
from run_terminal_energy_cg import audit_energy, save, sha, NO_SELECTION_EXIT  # noqa: E402
from stabilization import Stabilizer, add_columns, parse_smoothing, resolve_partial_pricing  # noqa: E402
from station_power import CHARGE_CURVES, StationPower, parse_station_kw  # noqa: E402
from utils_v2 import load_station_hourly_prices  # noqa: E402
import capacity_event_pricer  # noqa: E402
import event_pricer_network  # noqa: E402
import expanded_path_realization  # noqa: E402

# run_terminal_energy_cg resets config.CHARGE_START_COST to 0 when imported; restore the requested fee.
config.CHARGE_START_COST = (float(sys.argv[sys.argv.index('--start-fee') + 1])
                            if '--start-fee' in sys.argv else 0.0)

BIG_M = 1e8  # artificial cost in phase II; must exceed any route cost
DEFAULT_PLUGS = {'2190L': 1, '4808': 1, '7880C': 1, 'JON_A': 1, '3127L': 2, 'PARX': None}


def run(net, out, *, target, fleet_cap, cg_seconds, mip_seconds, batch_size=30, seeds=(),
        max_iters=100000, rc_eps=1e-6, viol_tol=1e-6, smoothing=0.0, dive_seconds=0.0, dive_theta=0.7,
        partial_pricing=None, directional=False, dive_mode='simple', dive_options=None,
        integer_pricing_seconds=0.0, integer_pricing_options=None, partition=False, seed_realization=None,
        dive_stop_iters=0, dive_stop_rel=0.0, dive_resume=None, resume_records=None, resume_info=None,
        seed_joint=None):
    # seed_joint: None = historical path, unchanged. A dict (keyword options of seed_joint_start.joint_seed_start,
    # e.g. {'seconds': 900}) = --seed-joint-start: after the seeds are admitted, search one record per seed sequence
    # that is JOINTLY plug-feasible, admit it through add() and start the fleet MIP from it (see below).
    # resume_records: columns saved by a preempted attempt of the SAME task (same instance, physics and graph;
    # checked by the caller). Admitted before any seed, each through add(), i.e. the same physical replay
    # audit as a priced column, so no stale-physics seed can enter. None = historical path, unchanged.
    # seed_realization: None = seeds are admitted as given (historical path). A dict {'mode':
    # 'matched'|'frontier'|'cheapest', 'provenance': {...}} keeps only each seed's trip sequence (current
    # solver trip ids) and re-realizes its charging on ``net`` (seed_realization.realize_seeds).
    # partition: trip rows '= 1' (every trip served exactly once, as in GERAD's MDEVSP) instead of
    # covering '>= 1'. Trip duals are then free in sign; the DAG pricing handles any sign.
    if partition and integer_pricing_seconds > 0:
        raise ValueError('integer pricing (IPColGen adaptation) assumes covering rows; not with partition')
    # smoothing: 0 = off, alpha in (0, 1) = fixed Wentges, 'auto' = Pessoa et al. self-adjusting (stabilization.py)
    # partial_pricing: None = add every negative column of the batch, N = stop after N new columns
    if directional and smoothing != 'auto':
        raise ValueError('directional smoothing requires smoothing="auto"')
    import gurobipy as gp
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    plugs = net.plugs
    started = time.monotonic()
    m = gp.Model('capacity_terminal_cg')
    m.Params.Threads = 1
    m.Params.Method = 1
    m.Params.LogFile = str(out / 'cg.gurobi.log')
    rows = {t: (m.addConstr(gp.LinExpr() == 1, name=f'trip_{t}') if partition
                else m.addConstr(gp.LinExpr() >= 1, name=f'trip_{t}')) for t in net.problem.trips}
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
    # Relaxed-network hooks (optimistic_event_pricer); absent on the conservative network.
    occupancy = getattr(net, 'column_occupancy', record_occupancy)
    audit = getattr(net, 'audit_column', None) or (lambda record: audit_energy(net, record))
    # Wentges stability center / best Lagrangian bound / alpha schedule (trip, beta, gamma, plug duals)
    stabilizer = Stabilizer(trips=rows, target=target, fleet_cap=fleet_cap, plugs=plugs, directional=directional,
                            occupancy=occupancy)

    def add(record):
        record = audit(dict(record))
        if not record['trips'] or len(set(record['trips'])) != len(record['trips']):
            raise RuntimeError('Empty or repeated-trip route')
        occ = {k: v for k, v in occupancy(record).items() if plugs.get(k[0]) is not None}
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
        values = None
        for k, items in incidence.items():
            if k in cap_rows:
                continue
            if values is None:
                # Fresh after each solve; preserve the original per-row summation order.
                values = {id(v): x for v, x in zip(variables, m.getAttr('X', variables))}
            load = sum(values[id(v)] * c for v, c in items)
            if load > plugs[k[0]] + viol_tol:
                out_keys.append(k)
        return out_keys

    power = getattr(net, 'power', None)
    seed_report = None
    giro_windows = giro_windows_error = None
    if seed_joint is not None and seed_realization is not None:
        # girowin (10 Dec 2026): before realize_seeds drops them, keep each seed route's OWN charging sessions
        # (GIRO's, carried by map_routes(keep_charging=True) only under --seed-joint-start) as per-sequence plug
        # windows for the joint start's 'giro_windows' method. Bookkeeping only; a failure just skips that method.
        try:
            from seed_joint_start import source_windows
            giro_windows = source_windows(seeds, plugs)
        except Exception:  # noqa: BLE001 - the option must never stop the run
            import traceback
            giro_windows, giro_windows_error = None, traceback.format_exc()
    if seed_realization is not None:
        # Keep only trip sequences; charging, cost and return energy come from the current physics.
        from seed_realization import realize_seeds
        tick = time.monotonic()
        seeds, seed_report = realize_seeds(net, seeds, mode=seed_realization.get('mode', 'matched'))
        seed_report.update(seed_realization.get('provenance') or {})
        seed_report['realization_seconds'] = time.monotonic() - tick
    elif seeds and power is not None and not power.uniform:
        # Inherited routes carry charging windows/costs from their source physics; under a station-specific
        # map they need re-realization and repricing first (AGENTS.md). Refuse rather than admit stale seeds.
        raise ValueError('--seed-routes is not supported with station-specific charging power '
                         f'{power.record()}; re-realize the seeds under the new physics first (--seed-realize)')
    resumed = sum(1 for record in (resume_records or ()) if add(record))
    if resume_info is not None:
        resume_info.update(admitted_columns=resumed, duplicates=len(resume_records or ()) - resumed)
    admitted = sum(1 for record in seeds if add(record))
    if seed_report is not None:
        seed_report.update(admitted_columns=admitted, realized_duplicates_in_master=len(seeds) - admitted,
                           initial_columns='realized_seeds' if admitted else 'default_direct_singletons')
    # historical rule: default columns only without seeds; realized seeds may all be rejected
    if (not admitted) if seed_report is not None else (not seeds):
        for node, cost, trip, source_action in net._source_candidates():
            for sink_cost, energy, action in net.terminal_options.get(node, []):
                if action['kind'] == 'direct':
                    record = net._record([source_action, action])
                    record['terminal_energy_kwh'] = energy
                    add(record)
    joint_start = joint_report = None
    if seed_joint is not None:
        # --seed-joint-start (seed_joint_start.py). The realized seeds are each the cheapest plan for one bus alone
        # and may clash on plugs; look for one record per seed sequence that respects every plug row TOGETHER.
        # Its records enter through add() (same physical replay audit, cost under the current tariff, duplicates
        # of existing columns map to them). Any failure leaves the run as without the option (reported).
        from types import SimpleNamespace
        from dive_strategies import audit_selection, route_key
        from seed_joint_start import admit_giro_copies, joint_seed_start
        giro_placed = []  # curve2: (index, record) of every placed GIRO-timed copy, complete set or not
        try:
            found, joint_report = joint_seed_start(net, seeds, occupancy=occupancy, audit=audit, plugs=plugs,
                                                   trips=list(rows), partition=partition, target=target,
                                                   fleet_cap=fleet_cap, giro_windows=giro_windows,
                                                   giro_placed=giro_placed, **seed_joint)
            if giro_windows_error is not None:
                joint_report['giro_windows_source_error'] = giro_windows_error
            if giro_placed:
                # curve2: the unmoved GIRO-timed copies enter the pool as ordinary columns even when other GIRO
                # routes could not be placed (never raises; per-route 'admitted' and counts in the report)
                admit_giro_copies(giro_placed, add, joint_report)
            if found:
                before = len(records)
                for record in found:
                    add(record)
                # curve2: a giro_windows start was admitted just above, so its records are already in the pool
                joint_report['start_records_already_in_pool'] = len(found) - (len(records) - before)
                index = {}
                for i, r in enumerate(records):
                    index.setdefault(route_key(r), i)
                chosen = [index.get(route_key(dict(r, capacity_occupancy=sorted(
                    [s, mm, c] for (s, mm), c in occupancy(r).items() if plugs.get(s) is not None))))
                    for r in found]
                joint_report.update(admitted_new_columns=len(records) - before, pool_indices=chosen)
                problems = (['joint record not found in the pool'] if None in chosen else
                            audit_selection(SimpleNamespace(records=records, trip_rows=rows, plugs=plugs,
                                                            partition=partition, fleet_cap=fleet_cap,
                                                            target=target), chosen))
                joint_report['selection_audit'] = problems
                if problems:
                    joint_report['found'] = False
                else:
                    joint_start = set(chosen)
        except Exception:  # noqa: BLE001 - the option must never stop the run
            import traceback
            joint_report = dict(joint_report or {}, found=False, error=traceback.format_exc())
            giro_state = joint_report.get('giro_windows')
            if giro_placed and not (isinstance(giro_state, dict) and 'admission' in giro_state):
                admit_giro_copies(giro_placed, add, joint_report)  # curve2: placed copies still enter
        joint_report['dive_incumbent'] = 'not injected (MIP start only)'
        save(out / 'seed_joint_start.json', joint_report)  # early copy; summary.json follows after the CG

    def cg_loop(deadline, blocked, smoothing, early=None):
        # early = (I, Z): de Vos et al. early phase termination, used only inside dives: after at least
        # I pricing iterations, stop once the restricted LP value improved by less than Z percent of its
        # value I iterations earlier. The LP is optimal at that point, so callers can read .X.
        nonlocal phase, pricing_s, lp_s, rows_added_total
        stop, certified = 'iteration_limit', False
        values = []
        for iteration in range(max_iters):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                stop = 'cg_time_limit'
                # Columns/rows added after the last solve leave .X undefined for callers (dive,
                # integer pricing, MIP warm start): re-solve the LP once, with the same slack rules.
                # (A warm re-solve of an unchanged model returns the same solution immediately.)
                m.Params.TimeLimit = 300
                m.optimize()
                if phase == 'combined-cost' and m.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD):
                    for v in artificial:
                        v.UB = gp.GRB.INFINITY
                    m.optimize()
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
            if early is not None and phase == 'combined-cost' and sum(v.X for v in artificial) <= 1e-7:
                # (never stop early while big-M artificials still carry a covering or energy shortfall)
                values.append(m.ObjVal)
                if len(values) > early[0] and (values[-1 - early[0]] - values[-1]
                                               < early[1] / 100 * abs(values[-1 - early[0]])):
                    stop = 'early_stop'
                    history.append(dict(iteration=iteration, phase=phase, event='dive_early_stop',
                                        rmp_objective=m.ObjVal, elapsed_s=time.monotonic() - started))
                    break
            tick = time.monotonic()
            duals = {t: r.Pi for t, r in rows.items()}
            exact_pass = True
            if phase == 'combined-cost':
                cap_duals = {k: -row.Pi for k, row in cap_rows.items() if row.Pi < -1e-12}
                true = (duals, energy_row.Pi, fleet_row.Pi, cap_duals)

                def price_at(point):
                    return net.capacity_terminal_batch(point[0], {**point[3], **blocked}, terminal_dual=point[1],
                                                       route_dual=point[2], objective=phase, limit=batch_size)
                batch, info, exact_pass = stabilizer.price(true, price_at, smoothing, rc_eps,
                                                           plug_keys=cap_rows.keys() if smoothing == 'auto' else (),
                                                           deadline=deadline)
                pricing_stats = dict(net.last_stats, **info)
            else:
                cap_duals = {k: -row.Pi for k, row in cap_rows.items() if row.Pi < -1e-12}
                batch = net.capacity_terminal_batch(duals, {**cap_duals, **blocked},
                                                    terminal_dual=energy_row.Pi, route_dual=fleet_row.Pi,
                                                    objective=phase, limit=batch_size)
                pricing_stats = dict(net.last_stats) if cap_duals or blocked else {}
                # Match the historical phase-I record serialization: add() audits
                # physical provenance before appending recomputed plug occupancy.
                for item in batch:
                    item['record'].pop('capacity_occupancy', None)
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
                certified = bool(batch) and phase == 'combined-cost' and artificial_left <= 1e-7 and exact_pass
                stop = ('pricing_certified' if certified else
                        'capacity_infeasible_artificials_remain' if batch and phase == 'combined-cost' else
                        'phase_one_infeasible' if batch else 'no_route')
                break
            added = add_columns(batch, add, rc_eps, partial_pricing)
            if partial_pricing is not None:
                history[-1]['columns_added'] = added
            if not added and not exact_pass:
                # only already-known columns came back from a SMOOTHED pass: that is no proof; force a
                # true-dual pricing pass on the next iteration (certificates need an exact pass).
                stabilizer.force_exact = True
                history[-1]['forced_exact_pass'] = True
                continue
            if not added:
                # every negative column already exists: its LP reduced cost is >= -tolerance, so the
                # negativity is numerical noise at the threshold. Accept as tolerance convergence when
                # small relative to the dual scale; otherwise stop for audit.
                scale = max([1.0, abs(energy_row.Pi), abs(fleet_row.Pi)] + [abs(r.Pi) for r in rows.values()])
                artificial_left = sum(v.X for v in artificial)
                effective = max(1e-4, 1e-12 * scale)
                # reached only after an exact (raw-dual) pass: smoothed passes without new columns
                # force an exact pass above
                if (phase == 'combined-cost' and exact_pass and min_rc >= -effective
                        and artificial_left <= 1e-7):
                    certified = True
                    stop = 'pricing_certified_within_tolerance'
                    history[-1]['tolerance_certificate'] = dict(min_rc=min_rc, dual_scale=scale,
                                                                effective_tolerance=effective)
                else:
                    stop = 'negative_reduced_cost_duplicate_requires_audit'
                break
        else:
            # max_iters ran out right after adding columns or plug rows: same re-solve as the deadline exit
            m.Params.TimeLimit = 300
            m.optimize()
            if phase == 'combined-cost' and m.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD):
                for v in artificial:
                    v.UB = gp.GRB.INFINITY
                m.optimize()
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
    if partition:  # covering summaries stay byte-identical to earlier runs
        summary['master_trip_rows'] = 'partition (= 1)'
    if seed_report is not None:  # absent on the historical path (byte-identical summaries)
        summary['seed_realization'] = seed_report
    if resume_info is not None:  # absent without --resume-columns
        summary['resume'] = resume_info
    if joint_report is not None:  # absent without --seed-joint-start
        summary['seed_joint_start'] = joint_report
    if certified:
        summary['weighted_full_graph_capacity_lp_lower_bound'] = (
            last['rmp_objective'] + fleet_cap * min(0.0, last['min_reduced_cost']))
        # the bound above uses the actual min reduced cost; record the tolerance actually applied
        summary['certificate_tolerance'] = (last.get('tolerance_certificate') or {}).get('effective_tolerance', rc_eps)
    save(out / 'summary.json', summary)
    dive_start = None
    if dive_seconds > 0 and phase == 'combined-cost':
        # primal dive after the certified LP (heuristic; never affects the certificate above)
        ctx = DiveContext(m=m, variables=variables, records=records, artificial=artificial, plugs=plugs,
                          fleet_row=fleet_row, fleet_cap=fleet_cap, trip_rows=rows, target=target,
                          cg_loop=((lambda d, b, s: cg_loop(d, b, s, early=(dive_stop_iters, dive_stop_rel)))
                                   if dive_stop_iters > 0 else cg_loop),
                          history=history, out=out, started=started, save=save,
                          partition=partition)
        dive_start = run_dive(ctx, summary, mode=dive_mode, seconds=dive_seconds, theta=dive_theta,
                              options=dive_options, resume=dive_resume)
    if integer_pricing_seconds > 0 and phase == 'combined-cost':
        # HEURISTIC integer-aware CG (IPColGen adaptation, src/integer_pricing.py): adds repair
        # columns to the pool and returns a plug-feasible selection used only as a MIP start.
        # The LP certificate fields above are final and are not touched.
        from types import SimpleNamespace
        from integer_pricing import integer_pricing
        ctx = SimpleNamespace(m=m, net=net, records=records, add=add, add_rows=add_rows, violated=violated,
                              rows=rows, energy_row=energy_row, fleet_row=fleet_row, cap_rows=cap_rows,
                              artificial=artificial, plugs=plugs, target=target, fleet_cap=fleet_cap, out=out)
        ip = integer_pricing(ctx, integer_pricing_seconds, start=sorted(dive_start) if dive_start else None,
                             **(integer_pricing_options or {}))
        summary['integer_pricing'] = dict(ip['summary'], columns_sha256_after=sha(out / 'columns.jsonl'))
        if ip['incumbent'] is not None:
            dive_start = set(ip['incumbent'])
        save(out / 'summary.json', summary)
    if mip_seconds is None:  # bound-only runs (run_optimistic_bound): no pool MIP
        summary['mip'] = 'skipped'
        save(out / 'summary.json', summary)
        m.dispose()
        return summary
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
    if joint_report is not None:
        # --seed-joint-start: the joint seed set is the fleet-MIP start when the dive (or integer pricing) gave no
        # start or one with more buses; the fleet stage then has an incumbent of at most the seeds' bus count.
        use_joint = joint_start is not None and (dive_start is None or len(dive_start) > len(joint_start))
        joint_report['fleet_mip_start'] = ('seed_joint' if use_joint else
                                           'dive_start' if dive_start is not None else 'none')
        joint_report['fleet_mip_start_buses'] = (len(joint_start) if use_joint else
                                                 len(dive_start) if dive_start is not None else None)
        if use_joint:
            dive_start = set(joint_start)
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


def problem_kwargs(max_trip2trip_min=None):
    """build_problem keyword arguments; without --max-trip2trip-min exactly the historical call."""
    kwargs = dict(max_station_to_trip_wait_min=HORIZON_MIN)
    if max_trip2trip_min is not None:
        kwargs['max_trip2trip_min'] = float(max_trip2trip_min)
    return kwargs


def realization_seeds(args, instance):
    """Seed routes in current solver trip ids plus the provenance of every source."""
    from seed_realization import instance_trip_map, load_run_seeds, map_routes
    seeds, sources = [], []
    for path in args.seed_routes:
        routes = json.loads(Path(path).read_text())
        source = dict(kind='route_file', path=str(path), sha256=sha(path))
        if args.seed_routes_instance:
            mapping, conflicts, identity = instance_trip_map(args.seed_routes_instance, instance)
            source.update(source_instance=str(args.seed_routes_instance),
                          source_instance_sha256=sha(args.seed_routes_instance), trip_identity=identity)
        else:
            mapping, conflicts = None, ()
            source['trip_identity'] = dict(identity='current_instance_solver_index')
        # girowin: under --seed-joint-start keep the route file's own charging_stops (GIRO windows); else historical
        mapped, source['mapping'] = (map_routes(routes, mapping, conflicts, keep_charging=True)
                                     if getattr(args, 'seed_joint_start', False) else
                                     map_routes(routes, mapping, conflicts))
        seeds.extend(mapped)
        sources.append(source)
    for i, run_dir in enumerate(args.seed_from_run):
        override = args.seed_source_csv[i] if args.seed_source_csv else None
        routes, source_csv, source = load_run_seeds(run_dir, args.seed_scope, override)
        mapping, conflicts, source['trip_identity'] = instance_trip_map(source_csv, instance)
        mapped, source['mapping'] = map_routes(routes, mapping, conflicts)
        seeds.extend(mapped)
        sources.append(source)
    return seeds, dict(mode=args.seed_realize, provenance=dict(sources=sources))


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
    p.add_argument('--smoothing', type=parse_smoothing, default=0.0,
                   help='Wentges dual smoothing: alpha in [0,1) fixed (0 = off) or "auto" (Pessoa et al. 2018 '
                        'self-adjusting alpha, mis-pricing schedule); see docs/capacity_rebuild/stabilization.md')
    p.add_argument('--directional-smoothing', action='store_true',
                   help='with --smoothing auto: Pessoa et al. directional smoothing (beta = cos gamma)')
    p.add_argument('--partial-pricing', nargs='?', const='auto', default=None,
                   help='add at most N NEW negative columns per CG iteration (bare flag or "auto" = minimum '
                        'finite plug count; 0/absent = add the whole batch)')
    p.add_argument('--dive-seconds', type=float, default=0.0, help='GERAD/de Vos dive budget after CG (0 = off)')
    p.add_argument('--dive-theta', type=float, default=0.7, help='fix all columns with LP value >= theta per step')
    p.add_argument('--dive-mode', choices=DIVE_MODES, default='simple',
                   help='simple = de Vos theta dive (unchanged); lds = Sadykov limited discrepancy search; '
                        'strong = Sadykov strong diving; ricard = GERAD fleet-count then >=0.99 rounding')
    p.add_argument('--dive-max-discrepancy', type=int, default=2, help='LDS backtracks per root-leaf path')
    p.add_argument('--dive-max-depth', type=int, default=0, help='LDS: backtrack only at depth <= this (0 = any)')
    p.add_argument('--dive-candidates', type=int, default=3, help='strong diving: candidates per node')
    p.add_argument('--dive-strong-cg-seconds', type=float, default=0.0,
                   help='strong diving: CG seconds per candidate evaluation (0 = restricted LP re-solve only)')
    p.add_argument('--dive-strong-depth', type=int, default=0,
                   help='strong diving only at depth <= this, theta rule below (0 = every node)')
    p.add_argument('--dive-restarts', type=int, default=0, help='Sadykov diving with restarts: iterations')
    p.add_argument('--dive-fix-ratio', type=float, default=0.5, help='restarts: share of incumbent re-fixed')
    p.add_argument('--dive-perturb', type=float, default=0.0,
                   help='Charnes covering-rhs perturbation epsilon during the dive (0 = off)')
    p.add_argument('--dive-explore', action='store_true',
                   help='LDS: keep exploring after the first integer leaf (prune by incumbent)')
    p.add_argument('--dive-seed', type=int, default=0, help='seed for restarts / perturbation')
    p.add_argument('--dive-stop-iters', type=int, default=0,
                   help='de Vos early phase stop inside the dive: iterations I (0 = off, CG to certificate)')
    p.add_argument('--dive-stop-rel', type=float, default=0.0,
                   help='early phase stop: improvement threshold Z in PERCENT of the LP value I iterations earlier')
    p.add_argument('--resume-columns', default=None,
                   help='columns.jsonl lines saved by a preempted attempt of the same task (same instance, physics, '
                        'graph); admitted first through the normal column audit. Complete JSON lines only')
    p.add_argument('--dive-resume-fixed', default=None,
                   help='simple dive: dive_fixed.json of a preempted attempt; its routes are re-fixed first '
                        '(they must also be in the seeds, e.g. via --seed-routes of that attempt\'s columns)')
    p.add_argument('--integer-pricing-seconds', type=float, default=0.0,
                   help='HEURISTIC IPColGen-style repair/improvement LNS before the pool MIP (0 = off)')
    p.add_argument('--integer-pricing-gamma', type=float, default=0.9, help='complementarity weight on LP duals')
    p.add_argument('--integer-pricing-beta0', type=float, default=0.5,
                   help='initial dynamic penalty, relative to the mean trip dual / plug-minute price scale')
    p.add_argument('--integer-pricing-rep-seconds', type=float, default=10.0, help='time cap per [REP] MIP')
    p.add_argument('--integer-pricing-rep-columns', choices=['pool', 'repair'], default='pool',
                   help='[REP] over Theorem-1-admissible pool columns (default) or repair columns only (paper)')
    p.add_argument('--partition', action='store_true',
                   help="trip rows '= 1' (exactly-once service, GERAD MDEVSP rule) instead of covering '>= 1'")
    p.add_argument('--soc-step', type=float, default=2.5, help='SOC grid step in kWh (event graph discretization)')
    p.add_argument('--soc-node-step', type=float, default=None,
                   help='two-grid option: node SOC grid step (delta) in kWh, used for node levels and every '
                        'downward floor; --soc-step (Delta, an integer multiple) then only sets the charge '
                        'targets (plus charge-to-full). Default: single grid at --soc-step')
    p.add_argument('--charge-kw', type=float, default=350.0, help='default charging power (kW)')
    p.add_argument('--station-kw', default=None,
                   help="per-station power overrides, e.g. 'PARX=60' (GIRO depot); others keep --charge-kw")
    p.add_argument('--battery-kwh', type=float, default=240.0)
    p.add_argument('--reserve-kwh', type=float, default=0.0,
                   help='minimum SOC (kWh) at every node, in pricing, seed realization and replay (default 0)')
    p.add_argument('--start-fee', type=float, default=0.0, help='per-charge start fee (chains used 5)')
    p.add_argument('--non-strict-tariff', action='store_true',
                   help='extend the last tariff hour to the horizon (24-hour tariffs used by the chains)')
    p.add_argument('--seed-routes', action='append', default=[],
                   help='route JSON list (e.g. a fixed_duty frontier_routes.json) added as initial columns')
    p.add_argument('--seed-realize', nargs='?', const='matched', default=None,
                   choices=('matched', 'frontier', 'cheapest'),
                   help='keep only seed trip sequences and re-realize their charging under the CURRENT physics. '
                        'Per sequence, from its cost/return-energy Pareto set: matched (bare flag) = cheapest '
                        'route + per source return energy the cheapest route returning at least as much; '
                        'frontier = every Pareto route (about G/soc_step routes per sequence); cheapest = one. '
                        'Required for seeds under station-specific power and for --seed-from-run')
    p.add_argument('--seed-routes-instance', default=None,
                   help='instance CSV the --seed-routes trip ids refer to (mapped by Ordered_Trip_ID); '
                        'default: the current instance (requires --seed-realize)')
    p.add_argument('--seed-from-run', action='append', default=[],
                   help='previous run directory (summary.json, columns.jsonl, selected_routes.json); '
                        'hash-verified, mapped by Ordered_Trip_ID, re-realized (requires --seed-realize)')
    p.add_argument('--seed-scope', choices=('selected', 'pool'), default='selected',
                   help='--seed-from-run: the selected routes or every authenticated column')
    p.add_argument('--seed-source-csv', action='append', default=[],
                   help='local copy of a --seed-from-run source instance (one per run, same order); '
                        'must match the recorded input hash')
    p.add_argument('--seed-joint-start', action='store_true',
                   help='with --seed-realize: search one record per seed sequence that is JOINTLY plug-feasible '
                        '(seed_joint_start.py), admit it as ordinary columns and start the fleet MIP from it when '
                        'the dive gives no start or a larger one. Off (default) = historical path. girowin: first '
                        'tries each sequence charging only inside its own --seed-routes charging_stops minutes '
                        '(method giro_windows), then the sequential search. curve2: giro_windows runs first in every '
                        'case and each placed GIRO-timed copy is admitted as an ordinary column')
    p.add_argument('--seed-joint-seconds', type=float, default=900.0,
                   help='time budget of the --seed-joint-start SEQUENTIAL search (spent inside --cg-seconds; curve2: '
                        'no longer shared with giro_windows, see --seed-giro-seconds)')
    p.add_argument('--seed-giro-seconds', type=float, default=600.0,
                   help='curve2: own time budget of the --seed-joint-start giro_windows method (tried first; spent '
                        'inside --cg-seconds, before the sequential search). Every placed GIRO-timed copy is admitted '
                        'as an ordinary column even when other GIRO routes cannot be placed')
    p.add_argument('--charge-curve', choices=('none', *sorted(CHARGE_CURVES)), default='none',
                   help="curve copy: 'giro' = GIRO's SOC charging curve (step semantics) at every station without a "
                        "--station-kw override (give PARX=60); 'none' (default) = constant --charge-kw (historical)")
    p.add_argument('--max-trip2trip-min', type=float, default=None,
                   help='max idle minutes on a direct trip->trip arc (default: build_problem default 57; '
                        'GERAD MDEVSP beta = 45)')
    args = p.parse_args()
    from master_lp_gurobi import gurobi_preflight
    gurobi_preflight()
    data = Path(args.data_dir)
    problem = build_problem(data, args.csv, **problem_kwargs(args.max_trip2trip_min))
    prices = load_station_hourly_prices(Path(args.prices), CHARGING_STATIONS)
    plugs = json.loads(args.plugs)
    partial = resolve_partial_pricing(args.partial_pricing, plugs)
    if args.directional_smoothing and args.smoothing != 'auto':
        raise SystemExit('--directional-smoothing requires --smoothing auto')
    seed_inputs = bool(args.seed_routes or args.seed_from_run)
    if (args.seed_from_run or args.seed_routes_instance) and not args.seed_realize:
        raise SystemExit('--seed-from-run / --seed-routes-instance require --seed-realize')
    if args.seed_realize and not seed_inputs:
        raise SystemExit('--seed-realize needs --seed-routes or --seed-from-run')
    if args.seed_joint_start and not args.seed_realize:
        raise SystemExit('--seed-joint-start requires --seed-realize')
    if args.seed_source_csv and len(args.seed_source_csv) != len(args.seed_from_run):
        raise SystemExit('give one --seed-source-csv per --seed-from-run')
    # authenticate and map realization seeds before the (long) graph build
    realization = realization_seeds(args, data / args.csv) if args.seed_realize else None
    tick = time.monotonic()
    captured = {m.__name__: m.CHARGE_START_COST
                for m in (capacity_event_pricer, event_pricer_network, expanded_path_realization)}
    if any(v != args.start_fee for v in captured.values()) or config.CHARGE_START_COST != args.start_fee:
        raise RuntimeError(f'start fee {args.start_fee} not applied consistently: {captured}')
    curve = None
    if args.charge_curve != 'none':
        curve = CHARGE_CURVES[args.charge_curve](args.battery_kwh)
        if 'PARX' not in {key.split('_')[0] for key in parse_station_kw(args.station_kw)}:
            raise SystemExit('--charge-curve applies to every station without a --station-kw override; '
                             'give the depot its constant power (e.g. --station-kw PARX=60)')
        power = StationPower(args.charge_kw, parse_station_kw(args.station_kw), curve=curve)
    else:
        power = StationPower(args.charge_kw, parse_station_kw(args.station_kw))
    if seed_inputs and not power.uniform and not args.seed_realize:
        raise SystemExit(f'seeds under station-specific power {power.record()} require --seed-realize')
    two_grid = {} if args.soc_node_step is None else dict(soc_node_step=args.soc_node_step)
    net = CapacityTerminalNetwork(problem, prices, plugs=plugs, soc_step=args.soc_step, block_min=5,
                                  g_kwh=args.battery_kwh, charge_kw=args.charge_kw, reserve_kwh=args.reserve_kwh,
                                  strict_tariff_coverage=not args.non_strict_tariff, station_kw=power.overrides,
                                  **two_grid, **({} if curve is None else dict(charge_curve=curve)))
    graph_seconds = time.monotonic() - tick
    if two_grid:
        # Node grid (delta) and charge-target grid (Delta); window-cache size right after the build.
        two_grid.update(charge_target_step=args.soc_step, node_levels=len(net.grid),
                        charge_target_levels=(len(net.grid) if net._charge_target_levels is None
                                              else len(net._charge_target_levels)),
                        graph_nodes=len(net.node_meta), build_window_cache_entries=len(net._window_cache))
    seeds, seed_realization = realization or ([], None)
    resume_records = resume_info = None
    if args.resume_columns:
        resume_records = [json.loads(line) for line in Path(args.resume_columns).read_text().splitlines() if line.strip()]
        resume_info = dict(path=args.resume_columns, sha256=sha(args.resume_columns), lines=len(resume_records))
    if realization is None:
        for path in args.seed_routes:
            seeds.extend(json.loads(Path(path).read_text()))
    dive_options = dict(max_discrepancy=args.dive_max_discrepancy, max_depth=args.dive_max_depth,
                        candidates=args.dive_candidates, strong_cg_seconds=args.dive_strong_cg_seconds,
                        strong_depth=args.dive_strong_depth, restarts=args.dive_restarts,
                        fix_ratio=args.dive_fix_ratio, perturb=args.dive_perturb, explore=args.dive_explore,
                        seed=args.dive_seed)
    result = run(net, args.out, target=args.target, fleet_cap=args.fleet_cap,
                 cg_seconds=args.cg_seconds, mip_seconds=args.mip_seconds, seeds=seeds,
                 smoothing=args.smoothing, dive_seconds=args.dive_seconds, dive_theta=args.dive_theta,
                 partial_pricing=partial, directional=args.directional_smoothing,
                 dive_mode=args.dive_mode, dive_options=dive_options,
                 integer_pricing_seconds=args.integer_pricing_seconds,
                 integer_pricing_options=dict(gamma=args.integer_pricing_gamma, beta0=args.integer_pricing_beta0,
                                              rep_seconds=args.integer_pricing_rep_seconds,
                                              rep_columns=args.integer_pricing_rep_columns),
                 partition=args.partition, seed_realization=seed_realization,
                 dive_stop_iters=args.dive_stop_iters, dive_stop_rel=args.dive_stop_rel,
                 dive_resume=json.loads(Path(args.dive_resume_fixed).read_text()) if args.dive_resume_fixed else None,
                 resume_records=resume_records, resume_info=resume_info,
                 seed_joint=(dict(seconds=args.seed_joint_seconds, giro_seconds=args.seed_giro_seconds)
                             if args.seed_joint_start else None))
    if partial is not None or args.directional_smoothing:
        result['stabilization_settings'] = dict(partial_pricing=partial, directional=args.directional_smoothing)
    result.update(graph_seconds=graph_seconds, plugs=plugs, smoothing=args.smoothing, seed_routes=args.seed_routes,
                  capacity_alternatives=net.n_alternatives, capacity_window_keys=int(len(net.key_arrival)),
                  capacity_terminal_alternatives=int(len(net.t_src)), packed_arcs=int(net.n_arcs))
    if two_grid:
        result['two_grid'] = two_grid
    result['input_hashes'] = {str(path): sha(path) for path in
                              [data / args.csv, Path(args.prices), data / 'Ref_dict.csv', data / 'par_ref_dhd.csv']}
    result['inputs'] = dict(data_dir=str(data), instance=str(data / args.csv), tariff=str(Path(args.prices)))
    result['physics'] = dict(battery_kwh=args.battery_kwh, initial_kwh=args.battery_kwh, **power.record(),
                             reserve_kwh=args.reserve_kwh, soc_step=args.soc_step, time_step=5, shared_capacity=True,
                             plug_rows='1-minute conservative, lazy', charge_start_fee=args.start_fee,
                             coverage='partition' if args.partition else 'cover',
                             non_strict_tariff=bool(args.non_strict_tariff), bus_cost_kx=BUS_COST_KX,
                             max_trip2trip_min=57.0 if args.max_trip2trip_min is None else args.max_trip2trip_min,
                             max_station_to_trip_wait_min=HORIZON_MIN)
    if two_grid:
        # soc_step keeps its CLI meaning (Delta, charge targets); replay and floors use soc_node_step.
        result['physics']['soc_node_step'] = args.soc_node_step
    result['dive_settings'] = dict(seconds=args.dive_seconds, theta=args.dive_theta)
    if args.dive_stop_iters > 0:
        result['dive_settings'].update(stop_iters=args.dive_stop_iters, stop_rel_percent=args.dive_stop_rel)
    if args.dive_resume_fixed:
        result['dive_settings'].update(resume_fixed=args.dive_resume_fixed, resume_fixed_sha256=sha(args.dive_resume_fixed))
    if args.dive_mode != 'simple':
        result['dive_settings'].update(mode=args.dive_mode, **dive_options)
    if args.integer_pricing_seconds > 0:
        result['integer_pricing_settings'] = dict(
            seconds=args.integer_pricing_seconds, gamma=args.integer_pricing_gamma, beta0=args.integer_pricing_beta0,
            rep_seconds=args.integer_pricing_rep_seconds, rep_columns=args.integer_pricing_rep_columns)
    if args.max_trip2trip_min is not None:
        result['physics']['max_trip2trip_min'] = args.max_trip2trip_min
    selected = (Path(args.out) / 'selected_routes.json').is_file()
    result['selection_state'] = 'selected' if selected else 'no_selection'
    save(Path(args.out) / 'summary.json', result)
    if not selected:
        sys.exit(NO_SELECTION_EXIT)


if __name__ == '__main__':
    main()
