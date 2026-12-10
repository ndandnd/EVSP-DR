#!/usr/bin/env python3
"""Fixed-block evaluator v3 (price_response_20261201, 1 Dec 2026 evening): v2 + time accounting and time ties.

Copy of evaluate_blocks_v2.py (left unchanged: tasks in flight exec it) with one addition. Same model, same cost.
  3. Time accounting inside the model, with the definitions of route_metrics.py:
       waiting  = sum over trip-to-trip gaps of (next start - previous end) - driving in the gap - charging in the gap
       charging = kWh x 60 / kW in every cell (how the judge writes the session end)
       deadhead = minutes of the chosen legs
     milp.time = {gap_min, wait_min, charge_min, charge_min_in_service, deadhead_min} of the returned schedule.
     --tie-time: with total cost <= optimum + tie_tol, minimise and maximise the minutes used inside the gaps
     (driving + charging), the charging minutes and the deadhead minutes. milp.time_ties = {wait_min: [lo, hi],
     charge_min: [lo, hi], deadhead_min: [lo, hi], and the solver's outer bounds and optimality flags}: the range
     of each over ALL cost-optimal schedules of this block set at this price. Cost does not pin waiting or
     charging time (equal price at a 60 kW and a 240 kW charger; charging in a gap or before / after service),
     so a change in waiting counts as a response only when the two intervals do not overlap.
Rows have v = 3 and otherwise the v2 fields.

--- v2 docstring ---
Fixed-block evaluator v2 (price_response_20261201, 1 Dec 2026): price families and energy scaling.

Same judge as evaluate_blocks.py (copy of its reopt(), itself a copy of W-CP reoptimize_charging + night price, site
tracking and tie re-solves), with two additions; evaluate_blocks.py is left unchanged (array tasks in flight exec it):
  1. Price families affine in one parameter theta: price(s, h) = BASE x (1 + theta x shape(s, h)). The tracked
     quantity is the exposure X = sum over charging cells of shape(s, h) x kWh, so cost(theta) of any fixed schedule
     is cost(0) + theta x BASE x X: linear in theta. Hence the optimal cost is concave in theta, X is non-increasing
     among optimal schedules, and switch points are intersections of these lines. --tie re-solves min/max X among
     schedules within tie_tol of the optimum, at every theta including 0 (the flat tie interval of that shape).
     Families: price files prices/<pid>.csv with a sidecar prices/<pid>.shape.json {family, theta, shape: {station:
     [25 hourly values]}} (code/make_prices_v2.py); legacy one-site ids d<site>_<pct> (shape -1 at the site, theta =
     pct/100) and flat (theta 0; shape -1 at --track-site). Every cell's price is checked against BASE (1 + theta x
     shape) (hours >= 25 use the hour-24 shape, as the solver pads the tariff).
  2. Energy scaling: --dh-scale multiplies every deadhead arc's energy (pull-out, pull-in, trip-to-trip, detours to
     and from stations), --trip-scale every service trip's energy. Both the MILP and the continuous replay read the
     scaled values (ctx.arc and a copy of the problem), from a pristine cached problem each time.
Rows carry family, theta, dh_scale, trip_scale and exposure fields; write them outside eval/giro, eval/cand,
eval/rerun_* and eval/giro_flatties* (analyze_pr.py keys rows without the scales).
Usage: evaluate_blocks_v2.py --inst C_c3_k02 --blocks giro --prices bell17_000 bell17_100 --fee 0 --reserve 36
         --choice visited all --dh-scale 1 2 --trip-scale 1 --tie --out eval2/x.jsonl [--track-site 7880C]"""
import argparse
import copy
import dataclasses
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_blocks as EB  # noqa: E402  (same physics, problem cache, block loader)

ctp = EB.ctp
BASE = EB.BASE_PRICE
STATIONS6 = ['2190L', '4808', '3127L', '7880C', 'JON_A', 'PARX']


def shape_of(pid, track_site):
    """(family, theta, shape {station: [25]}) of a price id."""
    side = EB.HERE / 'prices' / f'{pid}.shape.json'
    if side.is_file():
        d = json.loads(side.read_text())
        return d['family'], float(d['theta']), {s: [float(x) for x in v] for s, v in d['shape'].items()}
    if pid == 'flat':
        if track_site is None:
            raise ValueError('flat needs --track-site to define the exposure')
        site, theta = track_site, 0.0
    elif pid.startswith('d') and '_' in pid:
        site, pct = pid[1:].rsplit('_', 1)
        theta = float(pct.replace('p', '.')) / 100.0
    else:
        raise ValueError(f'price id {pid}: no shape sidecar and not a legacy one-site id')
    return f'd{site}', theta, {s: [(-1.0 if s == site else 0.0)] * 25 for s in STATIONS6}


def context(inst, pid, fee, reserve, dh_scale, trip_scale):
    ctx, raw = EB.context(inst, pid, fee, reserve)
    if dh_scale != 1.0 or trip_scale != 1.0:
        scaled = {t: e * trip_scale for t, e in ctx.problem.trip_energy.items()}
        if dataclasses.is_dataclass(ctx.problem):  # never touch the cached problem: replace on a copy
            prob = dataclasses.replace(ctx.problem, trip_energy=scaled)
        else:
            prob = copy.copy(ctx.problem)
            prob.trip_energy = scaled
        ctx.problem = prob
        ctx.arc = {k: (t, e * dh_scale) for k, (t, e) in ctx.arc.items()}
    return ctx, raw


def reopt(ctx, routes, *, choice, shape, theta, tie, tie_time=False, seconds=120, threads=2, gap=1e-6,
          tie_tol=1e-4):
    """evaluate_blocks.reopt with the exposure expression (no night price, no flat_ties: v2 runs are daytime-only)."""
    import gurobipy as gp
    m = gp.Model('pr_charging_v3')
    m.Params.LogToConsole = 0
    m.Params.Threads = threads
    m.Params.TimeLimit = seconds
    m.Params.MIPGap = gap
    m.Params.FeasibilityTol = 1e-9
    m.Params.IntFeasTol = 1e-9
    objective, plug, terminals, layout = gp.LinExpr(), ctp.defaultdict(list), [], []
    expo, dh_all, charged = gp.LinExpr(), gp.LinExpr(), gp.LinExpr()
    used_in, charge_min, charge_in, dh_min = gp.LinExpr(), gp.LinExpr(), gp.LinExpr(), gp.LinExpr()
    gap_total = 0.0
    worst = 0.0
    for r, route in enumerate(routes):
        seq = list(route['trips'])
        ends = [EB.DEPOT] + seq + [EB.DEPOT]
        current = ctp.gaps_of(route)
        soc, route_layout, visits = ctx.g, [], []
        for gi in range(len(seq) + 1):
            a, b = ends[gi], ends[gi + 1]
            station, stop = current[gi]
            opts = ctp.gap_options(ctx, a, b, station, choice)
            in_service = ctp.is_trip(a) and ctp.is_trip(b)
            if in_service:
                gap_total += ctx.problem.start_min[b] - ctx.problem.end_min[a]
            if not any(o.station == station for o in opts):
                raise ValueError(f'route {r} gap {gi}: current node {station} is not an option')
            ys, entries = [], []
            dh, charge = gp.LinExpr(), gp.LinExpr()
            for o in opts:
                y = m.addVar(vtype=gp.GRB.BINARY)
                y.Start = 1.0 if o.station == station else 0.0
                ys.append(y)
                dh.add(y, o.deadhead)
                drive = float(o.travel_in) + (float(o.travel_out) if o.station is not None else 0.0)
                dh_min.add(y, drive)
                if in_service:
                    used_in.add(y, drive)
                cell_vars = []
                if o.station is not None:
                    m.addConstr(soc - o.kwh_in >= ctx.reserve - (ctx.g + o.kwh_in) * (1 - y))
                    session = None
                    if stop is not None and o.station == station:
                        kw = ctx.power.kw(station)
                        session = (stop[1], stop[1] + stop[3] * 60.0 / kw, kw)
                    total, ws = gp.LinExpr(), []
                    cs = ctp.cells(ctx, o.station, o.arrival, o.latest)
                    zs = []
                    bs = EB.base_station_name(o.station)
                    for ci, (lo, hi, minute, price, cap) in enumerate(cs):
                        u, z, w = m.addVar(ub=cap), m.addVar(vtype=gp.GRB.BINARY), m.addVar(vtype=gp.GRB.BINARY)
                        m.addConstr(u <= cap * z)
                        m.addConstr(z <= y)
                        m.addConstr(w >= z - (zs[-1] if zs else 0))
                        objective.add(u, price)
                        objective.add(w, ctx.fee)
                        total.add(u)
                        per_kwh = 60.0 / ctx.power.kw(o.station)
                        charge_min.add(u, per_kwh)
                        if in_service:
                            used_in.add(u, per_kwh)
                            charge_in.add(u, per_kwh)
                        sh = shape[bs][min(int(math.floor(lo / 60.0 + 1e-9)), 24)]
                        worst = max(worst, abs(price - BASE * (1.0 + theta * sh)))
                        if sh != 0.0:
                            expo.add(u, sh)
                        ws.append(w)
                        zs.append(z)
                        overlap = 0.0 if session is None else max(0.0, min(hi, session[1]) - max(lo, session[0]))
                        u.Start = min(cap, overlap * session[2] / 60.0) if overlap > 1e-12 else 0.0
                        z.Start = 1.0 if overlap > 1e-12 else 0.0
                        w.Start = 1.0 if overlap > 1e-12 and not (cell_vars and cell_vars[-1][2] > 1e-12) else 0.0
                        cell_vars.append((u, z, overlap, (lo, hi, minute, price, cap)))
                        if ctx.capacitated(o.station):
                            plug[(bs, minute)].append(z)
                    for ci in range(1, len(cs) - 1):
                        m.addConstr(cell_vars[ci][0] >= cs[ci][4] * (zs[ci - 1] + zs[ci] + zs[ci + 1] - 2))
                    if ws:
                        m.addConstr(gp.quicksum(ws) <= 1)
                        m.addConstr(total >= ctp.EPS_KWH * gp.quicksum(ws))
                    visits.append((o.station, y, gp.quicksum(ws)))
                    m.addConstr(soc - o.kwh_in + total <= ctx.g + ctx.g * (1 - y))
                    charge.add(total)
                entries.append((o, y, cell_vars))
            m.addConstr(gp.quicksum(ys) == 1)
            nxt = m.addVar(lb=ctx.reserve, ub=ctx.g)
            m.addConstr(nxt == soc - dh + charge - (ctx.problem.trip_energy[b] if ctp.is_trip(b) else 0.0))
            dh_all.add(dh)
            charged.add(charge)
            soc = nxt
            route_layout.append((a, b, entries))
        for i, (s_i, y_i, w_i) in enumerate(visits):
            for s_j, _y_j, w_j in visits[i + 1:]:
                if s_j == s_i:
                    m.addConstr(w_j <= w_i + (1 - y_i))
        terminals.append(soc)
        layout.append(route_layout)
    if worst > 1e-12:
        m.dispose()
        raise ValueError(f'cell prices differ from BASE (1 + theta x shape) by up to {worst:g}')
    m.addConstr(gp.quicksum(terminals) >= ctx.target)
    rows = 0
    for (s, minute), zs in plug.items():
        if len(zs) > ctx.plugs[s]:
            m.addConstr(gp.quicksum(zs) <= ctx.plugs[s])
            rows += 1
    m.setObjective(objective, gp.GRB.MINIMIZE)
    tick = time.monotonic()
    m.optimize()
    info = dict(status=m.Status, seconds=time.monotonic() - tick, variables=m.NumVars, binaries=m.NumBinVars,
                plug_rows=rows, sol_count=m.SolCount, objective=m.ObjVal if m.SolCount else None,
                bound=m.ObjBound if m.SolCount else None, mip_gap=m.MIPGap if m.SolCount else None,
                optimal=m.Status == gp.GRB.OPTIMAL, night_cost=0.0)
    if not m.SolCount:
        m.dispose()
        return None, info
    info.update(day_cost=objective.getValue(), exposure=expo.getValue(), deadhead_kwh=dh_all.getValue(),
                charged_kwh_model=charged.getValue(), terminal_soc=[t.X for t in terminals],
                time=dict(gap_min=gap_total, wait_min=gap_total - used_in.getValue(),
                          charge_min=charge_min.getValue(), charge_min_in_service=charge_in.getValue(),
                          deadhead_min=dh_min.getValue()))
    out = []
    try:
        for r, (route, route_layout) in enumerate(zip(routes, layout)):
            nodes, stops_at = [EB.DEPOT], {}
            for a, b, entries in route_layout:
                o, _y, cell_vars = next(e for e in entries if e[1].X > .5)
                if o.station is not None:
                    nodes.append(o.station)
                    run = [c for c in cell_vars if c[1].X > .5]
                    kwh = sum(max(0.0, c[0].X) for c in run)
                    if run and kwh > 1e-9:
                        kw = ctx.power.kw(o.station)
                        first = run[0][3]
                        begin = first[0] if len(run) == 1 else first[1] - max(0.0, run[0][0].X) * 60.0 / kw
                        stops_at[len(nodes) - 1] = [o.station, max(begin, o.arrival), None, kwh]
                nodes.append(b)
            out.append(ctp.finalize_continuous(ctx, nodes, stops_at, source=route.get('source_route_index', r),
                                               semantics='continuous_reoptimized',
                                               deadhead_trips=route.get('deadhead_trips', ())))
    except ValueError as exc:
        info['extraction_error'] = str(exc)
        out = None
    if (tie or tie_time) and info['optimal']:
        m.addConstr(objective <= m.ObjVal + tie_tol)
    if tie_time and info['optimal']:
        tt = {}
        for name, expr, flip in (('wait_min', used_in, True), ('charge_min', charge_min, False),
                                 ('deadhead_min', dh_min, False)):
            vals, bounds, opt = [], [], []
            for sense in (gp.GRB.MINIMIZE, gp.GRB.MAXIMIZE):
                m.setObjective(expr, sense)
                m.optimize()
                v = expr.getValue() if m.SolCount else None
                bd = m.ObjBound if m.Status in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT) else None
                vals.append(v)
                bounds.append(bd)
                opt.append(m.SolCount > 0 and m.Status == gp.GRB.OPTIMAL)
            if flip:  # waiting = gap total - minutes used in the gaps
                vals = [None if v is None else gap_total - v for v in reversed(vals)]
                bounds = [None if v is None else gap_total - v for v in reversed(bounds)]
                opt = list(reversed(opt))
            tt[name] = vals
            tt[name + '_outer'] = bounds
            tt[name + '_optimal'] = opt
        info['time_ties'] = tt
    if tie and info['optimal']:
        for sense, key in ((gp.GRB.MINIMIZE, 'min'), (gp.GRB.MAXIMIZE, 'max')):
            m.setObjective(expo, sense)
            m.optimize()
            info[f'exposure_{key}'] = expo.getValue() if m.SolCount else None
            info[f'exposure_{key}_optimal'] = m.SolCount > 0 and m.Status == gp.GRB.OPTIMAL
            info[f'deadhead_kwh_at_exposure_{key}'] = dh_all.getValue() if m.SolCount else None
    m.dispose()
    return out, info


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--inst', required=True)
    p.add_argument('--blocks', nargs='+', default=['giro'])
    p.add_argument('--prices', nargs='+', required=True)
    p.add_argument('--fee', type=float, nargs='+', default=[0.0])
    p.add_argument('--reserve', type=float, nargs='+', default=[36.0])
    p.add_argument('--choice', nargs='+', default=['visited', 'all'])
    p.add_argument('--dh-scale', type=float, nargs='+', default=[1.0])
    p.add_argument('--trip-scale', type=float, nargs='+', default=[1.0])
    p.add_argument('--track-site', default=None, help='flat only: exposure = -kWh at this site')
    p.add_argument('--tie', action='store_true')
    p.add_argument('--tie-time', action='store_true', help='min / max waiting, charging and deadhead minutes '
                   'over all cost-optimal schedules')
    p.add_argument('--seconds', type=float, default=120)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if EB.sha(EB.DATA / 'par_ref_dhd.csv') != EB.DHD_SHA:
        raise ValueError('par_ref_dhd.csv differs from the cluster runs')
    out = Path(a.out)
    name = out.parent.name
    if name in ('giro', 'cand') or name.startswith(('rerun_', 'giro_flatties')):
        raise ValueError(f'v2 rows must not go to eval/{name} (analyze_pr.py would mix them in)')
    out.parent.mkdir(parents=True, exist_ok=True)
    for spec in a.blocks:
        routes, meta = EB.load_blocks(a.inst, spec)
        for fee in a.fee:
            for res in a.reserve:
                for pid in a.prices:
                    family, theta, shape = shape_of(pid, a.track_site)
                    for dhs in a.dh_scale:
                        for trs in a.trip_scale:
                            ctx, raw = context(a.inst, pid, fee, res, dhs, trs)
                            for choice in a.choice:
                                row = dict(v=3, inst=a.inst, blocks=spec, **meta, price_id=pid, family=family,
                                           theta=theta, dh_scale=dhs, trip_scale=trs, fee=fee, reserve=res,
                                           night='none', choice=choice,
                                           prices_sha256=EB.sha(EB.HERE / 'prices' / f'{pid}.csv'))
                                try:
                                    with ctp.start_fee(fee):
                                        res_routes, info = reopt(ctx, routes, choice=choice, shape=shape, theta=theta,
                                                                 tie=a.tie, tie_time=a.tie_time, seconds=a.seconds,
                                                                 threads=a.threads)
                                        rep = ctp.replay(ctx, res_routes, mode='continuous') if res_routes else \
                                            dict(valid=False, reason=info.get('extraction_error') or f"status {info['status']}")
                                except ValueError as exc:
                                    res_routes, info, rep = None, dict(error=str(exc)), dict(valid=False, reason=str(exc))
                                row.update(milp=info, replay_valid=rep.get('valid'), replay_reason=rep.get('reason'),
                                           exact_once=rep.get('exact_once'),
                                           plug_overload_minutes=rep.get('plug_overload_minutes'))
                                if res_routes and rep.get('valid'):
                                    day = rep['continuous_cost']
                                    row.update(day_cost_replay=day, day_matches_model=ctp.close(day, info['day_cost'], 1e-4),
                                               total_cost=day, station_kwh=EB.station_kwh(res_routes),
                                               starts=sum(len(r['charging_stops']['stations']) for r in res_routes),
                                               charged_kwh=rep.get('charged_kwh'), terminal_kwh=rep.get('terminal_kwh'),
                                               consumption_kwh=rep.get('consumption_kwh'),
                                               schedule=[dict(trips=r['trips'], route_nodes=r['route_nodes'],
                                                              charging_stops=r['charging_stops']) for r in res_routes])
                                with out.open('a') as f:
                                    f.write(json.dumps(row) + '\n')
                                print(a.inst, meta['sequences_key'], pid, f'th={theta:g} dh={dhs:g} trip={trs:g}',
                                      f'f{fee:g} r{res:g} {choice}', 'status', info.get('status'),
                                      'total', round(row.get('total_cost', float('nan')), 3), 'X',
                                      [round(x, 1) if isinstance(x, float) else x for x in
                                       (info.get('exposure'), info.get('exposure_min'), info.get('exposure_max'))],
                                      'dh', round(info.get('deadhead_kwh') or float('nan'), 1),
                                      'valid', rep.get('valid'), flush=True)


if __name__ == '__main__':
    main()
