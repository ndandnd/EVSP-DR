"""Fallback for a fresh terminal-CG attempt that produced no selection.

Failure mode (first seen 2026-09-25, r21_spatial_4808_x0p75, job 462768): CG
reaches its pricing certificate, but the stage-1 fleet MIP over the finite
fresh pool (covering rows, fleet <= cap, aggregate terminal energy >= target)
is integer infeasible, so run_terminal_energy_cg.py writes no
selected_routes.json.

This entry point forms the UNION pool
    fresh CG columns (columns.jsonl of the finished fresh_cg attempt)
  + fixed-duty frontier columns (frontier_routes.json of the same cell's
    fixed_duty attempt: every cost/terminal-energy frontier point of every GIRO
    trip sequence on the same event graph and tariff),
deduplicated with the key run_terminal_energy_cg.run().add() uses, each column
tagged with its origin, and solves the SAME two-stage covering MIP as
run_terminal_energy_cg.run() (fleet, then charging with fleet <= stage-1
incumbent; same rows, parameters and time budgets). The fixed-duty optimum is
in the union, so the union is feasible and its charging optimum is <= the
fixed-duty optimum.

This is NOT a pure fresh-CG answer. The summary records the origin of every
selected route, how many came from each origin, and which selected routes
have exactly a GIRO duty's trip sequence (no rerouting on that bus).
Outputs use the fresh_cg schema, so terminal_duplicate_cleanup.py consumes
them unchanged.
"""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time

# Import first: sets config.CHARGE_START_COST = 0 before cost users import it.
from run_terminal_energy_cg import NO_SELECTION_EXIT, audit_energy, resolve_inputs, save, sha
import config
from config import BUS_COST_KX

FRESH = 'fresh_cg'
FIXED = 'fixed_duty_frontier'
BOTH = 'fresh_cg+fixed_duty_frontier'
SCHEMA = 'evsp-dr-terminal-pool-fallback-v1'
SEMANTICS = ('fresh CG columns + fixed-duty frontier columns (GIRO trip sequences), '
             'same two-stage covering MIP as the fresh_cg stage; NOT a pure fresh-CG answer')


def column_key(record):
    """Deduplication key of run_terminal_energy_cg.run().add()."""
    return (frozenset(record['trips']), record['terminal_energy_kwh'], record['cost'])


def check_column(record, trips):
    if not record['trips'] or len(set(record['trips'])) != len(record['trips']):
        raise ValueError('Empty or repeated-trip route')
    unknown = set(record['trips']) - set(trips)
    if unknown:
        raise ValueError(f'route covers trips outside the instance: {sorted(unknown)[:5]}')


def union_pool(fresh, fixed, trips):
    """Fresh columns first (in pool order), then fixed-duty frontier columns.

    Returns (records, stats). Every record is a copy carrying 'pool_origin'
    (FRESH, FIXED or BOTH); a fixed column whose key matches a fresh column is
    not added again, the fresh record is re-tagged BOTH instead.
    """
    records, index = [], {}
    for source, origin in ((fresh, FRESH), (fixed, FIXED)):
        for record in source:
            check_column(record, trips)
            key = column_key(record)
            if key in index:
                kept = records[index[key]]
                if kept['pool_origin'] != origin:
                    kept['pool_origin'] = BOTH
                continue
            record = dict(record)
            record.pop('pool_origin', None)
            record['pool_origin'] = origin
            index[key] = len(records)
            records.append(record)
    counts = Counter(r['pool_origin'] for r in records)
    stats = dict(fresh_input=len(fresh), fixed_duty_frontier_input=len(fixed),
                 union_after_dedup=len(records), only_fresh_cg=counts.get(FRESH, 0),
                 only_fixed_duty_frontier=counts.get(FIXED, 0), in_both=counts.get(BOTH, 0),
                 dedup_key='(frozenset(trips), terminal_energy_kwh, cost) as run_terminal_energy_cg.add')
    return records, index, stats


def giro_sequences(fixed_summary):
    """trip tuple -> GIRO duty id, from the fixed_duty summary's duties."""
    return {tuple(d['trips']): str(d['duty_id']) for d in fixed_summary['duties']}


def two_stage_mip(records, trips, *, target, fleet_cap, mip_seconds, out, threads):
    """The finite-pool MIP of run_terminal_energy_cg.run(), rebuilt on `records`.

    Covering rows (>= 1), aggregate terminal energy >= target, fleet <= cap,
    binaries; stage 1 minimises the fleet (TimeLimit mip_seconds/2), stage 2
    minimises sum(cost - BUS_COST_KX) with fleet <= stage-1 incumbent, warm
    started, in the remaining time. Method=1 and MIPGap=0 as in run().
    """
    import gurobipy as gp
    out = Path(out)
    m = gp.Model('terminal_pool_fallback')
    m.Params.Threads = threads
    m.Params.Method = 1
    m.Params.MIPGap = 0
    rows = {t: m.addConstr(gp.LinExpr() >= 1, name=f'trip_{t}') for t in trips}
    energy_row = m.addConstr(gp.LinExpr() >= target, name='aggregate_return_energy_kwh')
    fleet_row = m.addConstr(gp.LinExpr() <= fleet_cap, name='fleet_cap')
    variables = []
    for record in records:
        coefficients = [1.0] * len(record['trips']) + [record['terminal_energy_kwh'], 1.0]
        constraints = [rows[t] for t in record['trips']] + [energy_row, fleet_row]
        variables.append(m.addVar(obj=1, vtype=gp.GRB.BINARY,
                                  column=gp.Column(coefficients, constraints)))
    m.Params.TimeLimit = mip_seconds / 2
    m.Params.LogFile = str(out / 'fleet.gurobi.log')
    tick = time.monotonic()
    m.optimize()
    fleet_stage = dict(status=m.Status, seconds=time.monotonic()-tick,
                       bound=m.ObjBound if m.Status != gp.GRB.INFEASIBLE else None,
                       buses=round(m.ObjVal) if m.SolCount else None)
    charging_stage, selected = None, []
    if m.SolCount:
        cap = round(m.ObjVal)
        starts = [v.X for v in variables]
        m.addConstr(gp.quicksum(variables) <= cap, name='stage_one_incumbent_fleet_cap')
        for v, record, start in zip(variables, records, starts):
            v.Obj = record['cost'] - BUS_COST_KX
            v.Start = start
        m.Params.TimeLimit = max(1, mip_seconds - (time.monotonic()-tick))
        m.Params.LogFile = str(out / 'charging.gurobi.log')
        m.optimize()
        selected = [r for r, v in zip(records, variables) if m.SolCount and v.X > .5]
        charging_stage = dict(status=m.Status, cost=m.ObjVal if m.SolCount else None,
                              bound=m.ObjBound, fleet=len(selected) if selected else None)
    m.dispose()
    return fleet_stage, charging_stage, selected


def origin_report(selected, giro):
    rows = []
    for i, r in enumerate(selected):
        rows.append(dict(index=i, pool_origin=r['pool_origin'], trips=list(r['trips']),
                         giro_duty_id=giro.get(tuple(r['trips'])),
                         charging_cost=r['cost'] - BUS_COST_KX,
                         terminal_energy_kwh=r['terminal_energy_kwh']))
    counts = Counter(r['pool_origin'] for r in selected)
    matching = [row['giro_duty_id'] for row in rows if row['giro_duty_id'] is not None]
    trip_counts = Counter(t for r in selected for t in r['trips'])
    return dict(
        selected_route_origins=rows,
        selected_origin_counts={FRESH: counts.get(FRESH, 0), FIXED: counts.get(FIXED, 0),
                                BOTH: counts.get(BOTH, 0)},
        n_selected_matching_giro_duty=len(matching),
        selected_giro_duty_ids=matching,
        all_selected_are_giro_sequences=bool(selected) and len(matching) == len(selected),
        selected_duplicate_trip_count=sum(c - 1 for c in trip_counts.values()),
        rerouting_note=('all selected routes are GIRO trip sequences: no rerouting'
                        if selected and len(matching) == len(selected) else
                        'some selected routes are not GIRO trip sequences'))


def no_selection_source(attempt):
    """Summary of a fresh_cg attempt that finished without a selection."""
    attempt = Path(attempt)
    meta = json.loads((attempt / 'attempt.json').read_text())
    summary_path = attempt / 'out' / 'summary.json'
    summary = json.loads(summary_path.read_text())
    if (attempt / 'out' / 'selected_routes.json').exists():
        raise ValueError(f'{attempt} has a selection; the fallback is only for no-selection attempts')
    legacy = meta.get('state') == 'finished' and meta.get('returncode') == 0
    explicit = (meta.get('returncode') == NO_SELECTION_EXIT
                and summary.get('selection_state') == 'no_selection')
    if not (legacy or explicit):
        raise ValueError(f'{attempt}: state {meta.get("state")} rc {meta.get("returncode")} '
                         'is neither finished-without-selection nor no_selection exit')
    if meta.get('stage') != 'fresh_cg' or meta.get('fallback'):
        raise ValueError(f'{attempt} is not an original fresh_cg attempt')
    for key in ('input_hashes', 'inputs', 'terminal_target_kwh', 'fleet_cap', 'columns_sha256'):
        if key not in summary:
            raise ValueError(f'fresh_cg summary lacks {key}')
    return meta, summary_path, summary


def argv_value(argv, flag, default):
    return float(argv[argv.index(flag) + 1]) if flag in argv else default


def fallback_reason(summary):
    fleet = summary.get('fleet_stage') or {}
    if fleet.get('status') == 3:
        return 'fresh_cg stage-1 fleet MIP INFEASIBLE (Gurobi status 3) on the finite fresh pool'
    if fleet.get('buses') is None:
        return f'fresh_cg stage-1 fleet MIP found no incumbent (Gurobi status {fleet.get("status")})'
    return (f'fresh_cg charging stage produced no selection (status '
            f'{(summary.get("charging_stage") or {}).get("status")})')


def load_cell(data, instance, tariff):
    """(problem, station prices) exactly as run_terminal_energy_cg.main builds them."""
    from audit_giro_known_columns import build_problem, HORIZON_MIN
    from config import CHARGING_STATIONS
    from utils_v2 import load_station_hourly_prices
    problem = build_problem(Path(data), str(instance), max_station_to_trip_wait_min=HORIZON_MIN)
    return problem, load_station_hourly_prices(Path(tariff), CHARGING_STATIONS)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--cg-attempt', required=True, help='results/<cell>/fresh_cg/job<J>_r<R>')
    p.add_argument('--fixed-attempt', required=True, help='results/<cell>/fixed_duty/job<J>_r<R>')
    p.add_argument('--out', required=True)
    p.add_argument('--mip-seconds', type=float,
                   help="default: the source fresh_cg argv's --mip-seconds (else 3600)")
    p.add_argument('--threads', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    p.add_argument('--check-only', action='store_true',
                   help='run every input guard, the replay and the union; no MIP, no output')
    args = p.parse_args(argv)
    if config.CHARGE_START_COST != 0:
        raise RuntimeError('zero start fee was not applied before imports')
    cg_meta, cg_summary_path, cg = no_selection_source(args.cg_attempt)
    for path, h in cg['input_hashes'].items():
        if sha(path) != h:
            raise RuntimeError(f'input hash mismatch: {path}')
    pool_path = Path(args.cg_attempt) / 'out' / 'columns.jsonl'
    if sha(pool_path) != cg['columns_sha256']:
        raise RuntimeError('fresh columns.jsonl hash differs from the summary')
    fresh = [json.loads(line) for line in pool_path.read_text().splitlines() if line.strip()]
    if len(fresh) != cg['columns']:
        raise RuntimeError('fresh pool size differs from the summary')

    fixed_attempt = Path(args.fixed_attempt)
    fixed_meta = json.loads((fixed_attempt / 'attempt.json').read_text())
    if fixed_meta.get('state') != 'finished' or fixed_meta.get('stage') != 'fixed_duty':
        raise RuntimeError(f'{fixed_attempt} is not a finished fixed_duty attempt')
    frontier_path = fixed_attempt / 'out' / 'frontier_routes.json'
    fixed_summary_path = fixed_attempt / 'out' / 'summary.json'
    fixed_selected_path = fixed_attempt / 'out' / 'selected_routes.json'
    hashes = fixed_meta.get('output_hashes') or {}
    for path in (frontier_path, fixed_summary_path, fixed_selected_path):
        if hashes.get(path.name) != sha(path):
            raise RuntimeError(f'{path} differs from the fixed_duty attempt output_hashes')
    fixed_summary = json.loads(fixed_summary_path.read_text())
    for role in ('data_dir', 'instance', 'tariff'):
        if Path(fixed_summary['inputs'][role]) != Path(cg['inputs'][role]):
            raise RuntimeError(f'fixed_duty {role} differs from the fresh_cg {role}')
    for path, h in cg['input_hashes'].items():
        if fixed_summary['input_hashes'].get(path) != h:
            raise RuntimeError(f'fixed_duty input hash differs: {path}')
    if not math.isclose(fixed_summary['terminal_target_kwh'], cg['terminal_target_kwh'], abs_tol=1e-9):
        raise RuntimeError('fixed_duty terminal target differs from the fresh_cg target')
    if fixed_summary['fleet_cap'] > cg['fleet_cap']:
        raise RuntimeError('fixed_duty fleet exceeds the fresh_cg fleet cap')
    fixed = json.loads(frontier_path.read_text())
    fixed_selected = json.loads(fixed_selected_path.read_text())

    from expanded_path_realization import realize_expanded_path, realized_costs
    from types import SimpleNamespace
    data, instance, tariff = resolve_inputs(cg)
    problem, prices = load_cell(data, instance, tariff)
    phys = cg['physics']
    kw = dict(g_kwh=phys['battery_kwh'], charge_kw=phys['charge_kw'], reserve_kwh=phys['reserve_kwh'],
              soc_step=phys['soc_step'], block_min=phys['time_step'])
    net = SimpleNamespace(problem=problem, g=kw['g_kwh'], charge_kw=kw['charge_kw'],
                          reserve=kw['reserve_kwh'], soc_step=kw['soc_step'], block_min=kw['block_min'])

    def replay(record):
        """Energy and both costs of a record re-derived on this cell's graph and tariff."""
        audit_energy(net, record)
        realized, detail = realize_expanded_path(problem, record, time_model='event', **kw)
        costs = realized_costs(realized, detail['mapping'], station_prices=prices)
        if abs(costs['recomputed_expanded_grid_cost'] - record['cost']) > 1e-5:
            raise RuntimeError('expanded-grid cost does not replay under the cell tariff')
        if abs(costs['continuous_realized_cost'] - record['continuous_realized_cost']) > 1e-5:
            raise RuntimeError('continuous cost does not replay under the cell tariff')

    tick = time.monotonic()
    for record in fixed:  # the columns not produced by this cell's CG
        replay(dict(record))
    replay_seconds = time.monotonic() - tick
    trips = list(problem.trips)
    records, index, pool_stats = union_pool(fresh, fixed, trips)
    fixed_keys = [column_key(r) for r in fixed_selected]
    fixed_in_union = (all(k in index for k in fixed_keys) and len(fixed_selected) <= cg['fleet_cap']
                      and set(t for r in fixed_selected for t in r['trips']) == set(trips)
                      and sum(r['terminal_energy_kwh'] for r in fixed_selected)
                      >= cg['terminal_target_kwh'] - 1e-9)
    if not fixed_in_union:
        raise RuntimeError('fixed_duty selection is not a feasible point of the union pool')

    if args.check_only:
        print(json.dumps(dict(check_only=True, pool=pool_stats, fixed_duty_solution_in_union=True,
                              fixed_frontier_replay_seconds=replay_seconds,
                              fallback_reason=fallback_reason(cg)), indent=2))
        return 0
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    with (out / 'columns.jsonl').open('w') as stream:
        for record in records:
            stream.write(json.dumps(record) + '\n')
    mip_seconds = (args.mip_seconds if args.mip_seconds is not None
                   else argv_value(cg_meta.get('argv', []), '--mip-seconds', 3600.0))
    giro = giro_sequences(fixed_summary)
    summary = {k: cg[k] for k in ('cg_stop', 'cg_pricing_certified', 'cg_seconds',
                                  'terminal_target_kwh', 'fleet_cap', 'last_iteration',
                                  'weighted_full_graph_lp_lower_bound', 'certificate_tolerance',
                                  'lp_seconds', 'pricing_seconds', 'graph_seconds',
                                  'input_hashes', 'inputs', 'physics') if k in cg}
    summary.update(
        schema=SCHEMA, fallback=True, fallback_semantics=SEMANTICS,
        fallback_reason=fallback_reason(cg),
        columns=len(records), columns_sha256=sha(out / 'columns.jsonl'),
        proof_scope=('MIP optimal over the finite UNION pool (fresh CG + fixed-duty frontier) only; '
                     'weighted_full_graph_lp_lower_bound is the fresh CG certificate and remains a '
                     'valid lower bound on the full expanded-graph LP'),
        pool=pool_stats, fixed_duty_solution_in_union=fixed_in_union,
        fixed_duty_charging_cost=fixed_summary.get('charging_cost'),
        fixed_frontier_replay_verified=True, fixed_frontier_replay_seconds=replay_seconds,
        mip_seconds=mip_seconds, threads=args.threads,
        source_fresh_cg=dict(attempt=str(Path(args.cg_attempt)), summary=str(cg_summary_path),
                             summary_sha256=sha(cg_summary_path), columns_path=str(pool_path),
                             columns=cg['columns'], columns_sha256=cg['columns_sha256'],
                             fleet_stage=cg.get('fleet_stage'), charging_stage=cg.get('charging_stage'),
                             slurm_job_id=cg_meta.get('slurm_job_id')),
        source_fixed_duty=dict(attempt=str(fixed_attempt), frontier_routes=str(frontier_path),
                               frontier_routes_sha256=sha(frontier_path),
                               summary_sha256=sha(fixed_summary_path),
                               selected_routes_sha256=sha(fixed_selected_path),
                               slurm_job_id=fixed_meta.get('slurm_job_id'),
                               execution_commit=fixed_meta.get('execution_commit')))
    fleet_stage, charging_stage, selected = two_stage_mip(
        records, trips, target=cg['terminal_target_kwh'], fleet_cap=cg['fleet_cap'],
        mip_seconds=mip_seconds, out=out, threads=args.threads)
    summary['fleet_stage'] = fleet_stage
    if charging_stage is not None:
        summary['charging_stage'] = charging_stage
    if selected:
        for record in selected:
            replay(record)
        for record in selected:
            record['giro_duty_id'] = giro.get(tuple(record['trips']))
        summary['individual_replay_verified'] = True
        summary['selected_terminal_kwh'] = sum(r['terminal_energy_kwh'] for r in selected)
        summary['selected_continuous_charging_cost'] = sum(
            r['continuous_realized_cost'] - BUS_COST_KX for r in selected)
        summary.update(origin_report(selected, giro))
        summary['selection_state'] = 'selected'
        save(out / 'selected_routes.json', selected)
    else:
        summary['selection_state'] = 'no_selection'
    save(out / 'summary.json', summary)
    return 0 if selected else NO_SELECTION_EXIT


if __name__ == '__main__':
    sys.exit(main())
