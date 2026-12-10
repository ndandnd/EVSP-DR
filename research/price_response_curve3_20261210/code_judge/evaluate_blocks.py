#!/usr/bin/env python3
"""Fixed-block evaluator for the price-response pilot (price_response_20261201, 1 Dec 2026).

One evaluator for every arm: given a set of bus blocks (trip sequences), re-optimise charging at continuous SOC with
the step-3 MILP of cover_to_partition.reoptimize_charging (W-CP, .codex-work/cover-partition-20261104, used read-only;
the model below is a copy of that function with three additions):
  1. night_price: the end-of-day energy is valued, i.e. each bus pays night_price x (battery - terminal SOC) for its
     overnight refill. None = daytime-only accounting (the R-NOV default: every bus starts full for free, target 0).
  2. site tracking: kWh charged at one site, deadhead kWh and charged kWh are linear expressions of the model.
  3. tie-proof behaviour: after the optimum V*, two re-solves with total cost <= V* + tol minimise and maximise the
     site kWh, so the reported response is an interval over all cost-optimal schedules, not an arbitrary vertex.
Arms: choice='visited' (R: retime/resize the existing visits) and choice='all' (S: any station or direct per gap,
including detours). The trip-reassignment arm J is the lower envelope over candidate block sets (GIRO's + the
cluster candidates), each evaluated here with choice='all'.
Physics as the cluster runs: 240 kWh, initial 240, PARX 60 kW, other stations 240 kW, DEFAULT_PLUGS, plug rows per
station-minute, start fee and reserve per run. No plugs are held by the rest of the fleet (only the instance's buses).

Usage: evaluate_blocks.py --inst C_c3_k02 --blocks giro [--blocks path/selected_routes.json ...] --prices flat d7880C_10
         --fee 0 --reserve 36 --night none 1.0 --choice visited all --out results.jsonl [--tie] [--seconds 120]
Run with python3 -B (never write .pyc into .codex-work)."""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
HERE = Path(os.environ.get('PR_ROOT', Path(__file__).resolve().parent.parent))
sys.dont_write_bytecode = True
WCP = Path(os.environ.get('PR_WCP', REPO / '.codex-work/cover-partition-20261104/src'))  # cluster: frozen copy
sys.path.insert(0, str(WCP))
import cover_to_partition as ctp  # noqa: E402
from audit_giro_known_columns import DEPOT, HORIZON_MIN, STATIONS, build_problem  # noqa: E402
from config import BUS_COST_KX, CHARGING_STATIONS  # noqa: E402
from expanded_path_realization import normalize_event_station_prices  # noqa: E402
from station_power import StationPower  # noqa: E402
from utils_v2 import base_station_name, load_station_hourly_prices  # noqa: E402

DATA = Path(os.environ.get('PR_DATA', REPO / '.codex-work/capacity-packed-20261001/data'))
DHD_SHA = '5993e922c671f053611635578b32a1be13bab87b3b5fd8c02b699b81fe0eb66c'
TRACK = ('3127L', '7880C', 'JON_A', 'PARX', 'window_10_15')
BASE_PRICE = 0.09920000000000001  # flat base of every price file (make_prices.py)
PHYSICS = dict(battery_kwh=240.0, charge_kw=240.0, station_kw={'PARX': 60.0}, max_trip2trip_min=57.0,
               max_station_to_trip_wait_min=1560.0)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


_PROB = {}


def problem(inst):
    if inst not in _PROB:
        csv = HERE / 'instances' / f'{inst}.csv'
        _PROB[inst] = build_problem(DATA, str(csv), max_trip2trip_min=PHYSICS['max_trip2trip_min'],
                                    max_station_to_trip_wait_min=PHYSICS['max_station_to_trip_wait_min'])
    return _PROB[inst]


def context(inst, pid, fee, reserve):
    raw = load_station_hourly_prices(HERE / 'prices' / f'{pid}.csv', CHARGING_STATIONS)
    prices = normalize_event_station_prices(raw, horizon_min=HORIZON_MIN, strict_tariff_coverage=False)
    power = StationPower.from_mapping({'charge_kw': PHYSICS['charge_kw'], 'station_kw': PHYSICS['station_kw']})
    ctx = ctp.Context(problem=problem(inst), prices=prices, power=power, g=PHYSICS['battery_kwh'], reserve=reserve,
                      soc_step=2.5, plugs=dict(ctp.DEFAULT_PLUGS), fee=fee, target=0.0, block_min=5,
                      horizon=HORIZON_MIN, fleet_cap=None)
    return ctx, raw


def reopt(ctx, routes, *, choice, night_price, site, tie, tie_on_disc=True, flat_ties=False, seconds=120, threads=2,
          gap=1e-6, tie_tol=1e-4):
    """Copy of ctp.reoptimize_charging (W-CP lines 567-689) + night_price, site tracking and tie re-solves."""
    import gurobipy as gp
    m = gp.Model('pr_charging')
    m.Params.LogToConsole = 0
    m.Params.Threads = threads
    m.Params.TimeLimit = seconds
    m.Params.MIPGap = gap
    m.Params.FeasibilityTol = 1e-9
    m.Params.IntFeasTol = 1e-9
    objective, plug, terminals, layout = gp.LinExpr(), ctp.defaultdict(list), [], []
    site_kwh, dh_all, charged, disc = gp.LinExpr(), gp.LinExpr(), gp.LinExpr(), gp.LinExpr()
    track = {k: gp.LinExpr() for k in TRACK}  # flat-price tie intervals: kWh per site and in the 10-15 window
    for r, route in enumerate(routes):
        seq = list(route['trips'])
        ends = [DEPOT] + seq + [DEPOT]
        current = ctp.gaps_of(route)
        soc, route_layout, visits = ctx.g, [], []
        for gi in range(len(seq) + 1):
            a, b = ends[gi], ends[gi + 1]
            station, stop = current[gi]
            opts = ctp.gap_options(ctx, a, b, station, choice)
            if not any(o.station == station for o in opts):
                raise ValueError(f'route {r} gap {gi}: current node {station} is not an option')
            ys, entries = [], []
            dh, charge = gp.LinExpr(), gp.LinExpr()
            for o in opts:
                y = m.addVar(vtype=gp.GRB.BINARY)
                y.Start = 1.0 if o.station == station else 0.0
                ys.append(y)
                dh.add(y, o.deadhead)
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
                    at_site = site is not None and base_station_name(o.station) == site
                    for ci, (lo, hi, minute, price, cap) in enumerate(cs):
                        u, z, w = m.addVar(ub=cap), m.addVar(vtype=gp.GRB.BINARY), m.addVar(vtype=gp.GRB.BINARY)
                        m.addConstr(u <= cap * z)
                        m.addConstr(z <= y)
                        m.addConstr(w >= z - (zs[-1] if zs else 0))
                        objective.add(u, price)
                        objective.add(w, ctx.fee)
                        total.add(u)
                        if at_site:
                            site_kwh.add(u)
                        bs = base_station_name(o.station)
                        if bs in track:
                            track[bs].add(u)
                        if 600 <= lo and hi <= 900:
                            track['window_10_15'].add(u)
                        elif lo < 900 and hi > 600:
                            track['window_10_15'].add(u, (min(hi, 900) - max(lo, 600)) / (hi - lo))
                        if price < BASE_PRICE * (1 - 1e-9):
                            disc.add(u)  # kWh bought at a discounted station-hour (spatial or temporal)
                        ws.append(w)
                        zs.append(z)
                        overlap = 0.0 if session is None else max(0.0, min(hi, session[1]) - max(lo, session[0]))
                        u.Start = min(cap, overlap * session[2] / 60.0) if overlap > 1e-12 else 0.0
                        z.Start = 1.0 if overlap > 1e-12 else 0.0
                        w.Start = 1.0 if overlap > 1e-12 and not (cell_vars and cell_vars[-1][2] > 1e-12) else 0.0
                        cell_vars.append((u, z, overlap, (lo, hi, minute, price, cap)))
                        if ctx.capacitated(o.station):
                            plug[(base_station_name(o.station), minute)].append(z)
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
    m.addConstr(gp.quicksum(terminals) >= ctx.target)
    rows = 0
    for (s, minute), zs in plug.items():
        if len(zs) > ctx.plugs[s]:
            m.addConstr(gp.quicksum(zs) <= ctx.plugs[s])
            rows += 1
    night = gp.LinExpr()
    if night_price is not None:
        for t in terminals:
            night.add(t, -night_price)
        night.addConstant(night_price * ctx.g * len(terminals))
    total_obj = objective + night
    m.setObjective(total_obj, gp.GRB.MINIMIZE)
    tick = time.monotonic()
    m.optimize()
    info = dict(status=m.Status, seconds=time.monotonic() - tick, variables=m.NumVars, binaries=m.NumBinVars,
                plug_rows=rows, sol_count=m.SolCount, objective=m.ObjVal if m.SolCount else None,
                bound=m.ObjBound if m.SolCount else None, mip_gap=m.MIPGap if m.SolCount else None,
                optimal=m.Status == gp.GRB.OPTIMAL)
    if not m.SolCount:
        m.dispose()
        return None, info
    info.update(day_cost=objective.getValue(), night_cost=night.getValue() if night_price is not None else 0.0,
                site_kwh=site_kwh.getValue(), disc_kwh=disc.getValue(), deadhead_kwh=dh_all.getValue(), charged_kwh_model=charged.getValue(),
                terminal_soc=[t.X for t in terminals])
    out = []
    try:
        for r, (route, route_layout) in enumerate(zip(routes, layout)):
            nodes, stops_at = [DEPOT], {}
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
    if (flat_ties or (tie and tie_on_disc)) and info['optimal']:
        vstar = m.ObjVal
        m.addConstr(total_obj <= vstar + tie_tol)
    if flat_ties and info['optimal']:
        info['ties'] = {}
        for name, expr in track.items():
            vals = []
            for sense in (gp.GRB.MINIMIZE, gp.GRB.MAXIMIZE):
                m.setObjective(expr, sense)
                m.optimize()
                vals.append(expr.getValue() if m.SolCount and m.Status == gp.GRB.OPTIMAL else None)
            info['ties'][name] = vals
    if tie and tie_on_disc and info['optimal']:
        for sense, key in ((gp.GRB.MINIMIZE, 'min'), (gp.GRB.MAXIMIZE, 'max')):
            m.setObjective(disc, sense)
            m.optimize()
            ok = m.SolCount > 0 and m.Status == gp.GRB.OPTIMAL
            info[f'disc_kwh_{key}'] = disc.getValue() if m.SolCount else None
            info[f'disc_kwh_{key}_optimal'] = ok
            info[f'deadhead_kwh_at_disc_{key}'] = dh_all.getValue() if m.SolCount else None
    m.dispose()
    return out, info


def overnight_capacity(ctx, routes):
    """Minutes between the depot arrival after the last trip and the next day's pull-out for the first trip, x 60 kW."""
    rows = []
    for route in routes:
        t = [n for n in route['route_nodes'] if ctp.is_trip(n)]
        first, last = t[0], t[-1]
        t_in = ctx.arc.get((last, DEPOT), (0.0, 0.0))[0]
        t_out = ctx.arc.get((DEPOT, first), (0.0, 0.0))[0]
        window = ctx.problem.start_min[first] + 1440.0 - t_out - (ctx.problem.end_min[last] + t_in)
        rows.append(dict(window_min=window, refill_cap_kwh=window * ctx.power.kw('PARX') / 60.0))
    return rows


def station_kwh(routes):
    out = {}
    for r in routes:
        for s, k in zip(r['charging_stops']['stations'], r['charging_stops']['kwh']):
            b = base_station_name(s)
            out[b] = out.get(b, 0.0) + float(k)
    return out


def load_blocks(inst, spec):
    if spec == 'giro':
        path = HERE / 'seeds' / f'giro_{inst}.json'
    else:
        path = Path(spec)
    recs = json.loads(path.read_text())
    routes = [dict(trips=list(r['trips']), route_nodes=list(r['route_nodes']),
                   charging_stops={k: list(v) for k, v in r['charging_stops'].items()},
                   cost=r.get('cost', BUS_COST_KX), source_route_index=i, deadhead_trips=list(r.get('deadhead_trips', [])))
              for i, r in enumerate(recs)]
    seqs = sorted(tuple(r['trips']) for r in routes)
    key = hashlib.sha256(json.dumps(seqs).encode()).hexdigest()[:16]
    return routes, dict(source=str(path), source_sha256=sha(path), sequences_key=key, buses=len(routes))


def site_of(pid):
    return None if pid == 'flat' or pid.startswith('t') else pid[1:].rsplit('_', 1)[0]


def discount_of(pid):
    return None if pid == 'flat' else float(pid.rsplit('_', 1)[1].replace('p', '.')) / 100.0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--inst', required=True)
    p.add_argument('--blocks', nargs='+', default=['giro'])
    p.add_argument('--prices', nargs='+', required=True)
    p.add_argument('--fee', type=float, nargs='+', default=[0.0])
    p.add_argument('--reserve', type=float, nargs='+', default=[36.0])
    p.add_argument('--night', nargs='+', default=['none'], help="'none' or a multiplier of the PARX price")
    p.add_argument('--choice', nargs='+', default=['visited', 'all'])
    p.add_argument('--track-site', default=None, help='site to track at flat prices (default: the discounted site)')
    p.add_argument('--tie', action='store_true')
    p.add_argument('--flat-ties', action='store_true', help='at flat prices: min/max kWh per site and in 10-15 '
                   'among cost-optimal schedules')
    p.add_argument('--seconds', type=float, default=120)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if sha(DATA / 'par_ref_dhd.csv') != DHD_SHA:
        raise ValueError('par_ref_dhd.csv differs from the cluster runs')
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for spec in a.blocks:
        routes, meta = load_blocks(a.inst, spec)
        for fee in a.fee:
            for res in a.reserve:
                for pid in a.prices:
                    ctx, raw = context(a.inst, pid, fee, res)
                    site = site_of(pid) or a.track_site
                    parx = float(raw['PARX'][0]) if isinstance(raw['PARX'], (list, tuple)) else float(list(raw['PARX'].values())[0]) if isinstance(raw['PARX'], dict) else None
                    for night in a.night:
                        npr = None if night == 'none' else float(night) * parx
                        for choice in a.choice:
                            row = dict(inst=a.inst, blocks=spec, **meta, price_id=pid, site=site,
                                       discount=discount_of(pid),
                                       fee=fee, reserve=res, night=night, night_price=npr, choice=choice,
                                       prices_sha256=sha(HERE / 'prices' / f'{pid}.csv'))
                            try:
                                with ctp.start_fee(fee):
                                    res_routes, info = reopt(ctx, routes, choice=choice, night_price=npr, site=site,
                                                             tie=a.tie, tie_on_disc=pid != 'flat',
                                                             flat_ties=a.flat_ties and pid == 'flat',
                                                             seconds=a.seconds, threads=a.threads)
                                    rep = ctp.replay(ctx, res_routes, mode='continuous') if res_routes else \
                                        dict(valid=False, reason=info.get('extraction_error') or f"status {info['status']}")
                            except ValueError as exc:
                                res_routes, info, rep = None, dict(error=str(exc)), dict(valid=False, reason=str(exc))
                            row.update(milp=info, replay_valid=rep.get('valid'), replay_reason=rep.get('reason'),
                                       exact_once=rep.get('exact_once'), plug_overload_minutes=rep.get('plug_overload_minutes'))
                            if res_routes and rep.get('valid'):
                                day = rep['continuous_cost']
                                row.update(day_cost_replay=day, day_matches_model=ctp.close(day, info['day_cost'], 1e-4),
                                           total_cost=day + info['night_cost'], station_kwh=station_kwh(res_routes),
                                           starts=sum(len(r['charging_stops']['stations']) for r in res_routes),
                                           charged_kwh=rep.get('charged_kwh'), terminal_kwh=rep.get('terminal_kwh'),
                                           overnight=overnight_capacity(ctx, res_routes),
                                           schedule=[dict(trips=r['trips'], route_nodes=r['route_nodes'],
                                                          charging_stops=r['charging_stops']) for r in res_routes])
                            with out.open('a') as f:
                                f.write(json.dumps(row) + '\n')
                            print(a.inst, meta['sequences_key'], pid, f'f{fee:g} r{res:g} night={night} {choice}',
                                  'status', info.get('status'), 'total', round(row.get('total_cost', float('nan')), 3),
                                  'disc kWh', [round(x, 1) if isinstance(x, float) else x for x in
                                               (info.get('disc_kwh'), info.get('disc_kwh_min'), info.get('disc_kwh_max'))],
                                  'valid', rep.get('valid'), flush=True)


if __name__ == '__main__':
    main()
