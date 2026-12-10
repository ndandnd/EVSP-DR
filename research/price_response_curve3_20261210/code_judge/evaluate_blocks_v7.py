#!/usr/bin/env python3
"""Fixed-block evaluator v7 (10 Dec 2026): copy of evaluate_blocks_v6.py (unchanged original; running jobs use it) with
the R6 fixes of the outside review (code_review_20261210/REVIEW_GPT.md; FIXES_v7.diff in this folder).  Rows: v = 7.
  * ONE CANONICAL SCHEDULE.  Both charging modes check, before any replay, that every route's occupancy copy
    expanded_grid_charging_stops is exactly its charging_stops (finalize_curve writes them identically; a record
    whose copies differ is rejected, as the W-CP continuous replay already does for curve none) and that a stored
    capacity_occupancy equals the occupancy of charging_stops.  Charging, cost and plug occupancy are then all
    derived from charging_stops (canonical_record).
  * ACCEPTANCE GATE.  Every row (curve giro and none) carries acceptance(): accepted = replay_valid AND exactly-once
    passenger SERVICE (trips minus deadhead_trips, each served once; reported as service_exact_once, separately from
    cover_valid = every trip physically traversed) AND zero plug-overload minutes AND day_matches_model (replayed bill
    = MILP bill).  acceptance_failures lists the failed conditions; publication and collectors must use 'accepted',
    not replay_valid (replay_valid keeps v6/v3 physical-cover semantics). Only accepted rows expose total_cost
    and schedule; rejected rows retain diagnostic replay and coverage fields.
  * Everything else (model, extraction, replay physics) is v6's.
Original v6 docstring follows.

Fixed-block evaluator v6 (10 Dec 2026): v3 + GIRO's state-of-charge charging curve at the terminal chargers and a
settable trip-to-trip waiting limit. Built on v3, NOT on v4 / v5 (no overnight refill in the bill).

Why "v6": evaluate_blocks_v4.py and evaluate_blocks_v5.py already exist (8 Dec 2026, overnight refill; rows_f37_night
carry v = 4). This file is a copy of evaluate_blocks_v3.py's reopt() and main() (v3, v4, v5 are left unchanged).
Rows: v = 6 and otherwise the v3 fields, plus 'physics' = {charge_curve, max_trip2trip, battery_kwh, depot_kw,
terminal_kw, curve semantics} and, with the curve on, 'curve_replay' (independent replay checks).

User decisions of 10 Dec 2026: battery 240 kWh for every bus, start of day full, reserve 36 kWh (per run), no idle
draw, no minimum session, no setup time, start fee 0 (per run), depot PARX a constant 60 kW with unlimited plugs, plug
counts unchanged (2190L, 4808, 7880C, JON_A 1; 3127L 2). ONLY the terminal chargers change, from a constant 240 kW to
GIRO's curve (Par_Notes.docx image 2), STEP semantics (calibrated: reproduces all 333 GIRO terminal sessions):
  SOC band (10(k-1), 10k] % charges at P_k = 371.5, 357, 342.5, 328, 313.5, 299, 284.5, 270 (271 at 3127L), 150, 120 kW.
  F(s) = integral_0^s 60 / P(u) du  (minutes; s in kWh, SOC % = 100 s / 240) is convex piecewise linear with breakpoints
  every 24 kWh. A session that raises the battery from s0 to s1 lasts exactly F(s1) - F(s0) minutes (full power along
  the curve, one contiguous session, as v3's "one full-power session").

--charge-curve none builds v3's model exactly (same variables, rows and order; W-CP's finalize and replay) and must
reproduce v3 rows. --charge-curve giro (default) changes the model at the five terminal chargers only:
  * per charging cell (minute cells, as v3) a minutes variable tau <= cell length x z; the interior-cell-full row of v3
    (u >= cap (z- + z + z+ - 2)) moves to tau; u <= 371.5 x tau / 60 (kWh bound by the curve maximum).
  * per gap and curve group (3127L | the four others): the arrival SOC s0 = soc - sum_o y_o kwh_in_o (one option per gap
    is chosen), and the gap's window is cut into segments at every cell where the price or the exposure shape of a
    terminal option of that group changes (one segment at a flat price). With sigma_0 = s0, sigma_j = sigma_{j-1} +
    kWh of the group's cells in segment j, phi_j = F(sigma_j) (Gurobi addGenConstrPWL, exact, 11 breakpoints) and
    phi_j - phi_{j-1} = minutes (tau) of the group's cells in segment j.
    Hence the session's occupied minutes equal its curve time, and the kWh bought in every price segment is exactly the
    kWh the curve delivers there (a full-power session from the occupied start, see the docstring of segments()).
  * time accounting (milp.time, --tie-time): charging minutes at the terminals = tau; PARX unchanged (kWh x 60 / 60).
  * extraction: cst = start of the occupied run (v3 rule, with tau in place of kWh x 60 / kW), kWh = sum of u,
    cet = cst + F(s0 + kWh) - F(s0) with s0 from a walk of the route.
  * replay (replay_curve, independent of the MILP): model arcs, trip times, arrival <= cst, cet <= next departure,
    reserve and battery bounds, cet - cst = F(s1) - F(s0) (PARX: kWh), per-hour kWh by integrating the curve, priced with
    the same tariff lookup as W-CP, start fee per session, plug minutes from (cst, cet) with W-CP's occupancy rule,
    exactly-once coverage. day_matches_model compares this bill with the MILP's.
--max-trip2trip M (default 57 = the generator's and v3's): the judge's graph has a trip -> trip arc only when the gap
  is <= M minutes (pricing_dp_og.build_dag, 'if trip_gap_min > max_trip2trip: continue', reached through
  audit_giro_known_columns.build_problem(max_trip2trip_min=...) from evaluate_blocks.PHYSICS); a longer gap has no
  direct option in gap_options() and must stop at a station. v6 builds its own problem cache keyed (inst, M); M = 57
  reuses evaluate_blocks.problem() (the same object v3 uses).
Downstream code that converts kWh to minutes with 60 / 240 (code/route_metrics.py) is wrong for curve rows.
Usage: evaluate_blocks_v6.py --inst C_c2_k05 --blocks giro --prices fpC-C_c2_k05_000 --choice all --threads 1
         --seconds 300 --out rows_v6/x.jsonl [--charge-curve giro|none] [--max-trip2trip 57]
Everything else (price families, exposure, scaling, tie re-solves, time accounting): see evaluate_blocks_v3.py."""
import argparse
import bisect
import dataclasses
import copy
import json
import math
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_blocks as EB  # noqa: E402  (same physics, problem cache, block loader)
import evaluate_blocks_v3 as V3  # noqa: E402  (shape_of, context; v3 is not modified)
from audit_giro_known_columns import HORIZON_MIN, build_problem  # noqa: E402
from capacity_event_pricer import record_occupancy  # noqa: E402
from config import CHARGING_STATIONS  # noqa: E402
from expanded_path_realization import _tariff_identity, normalize_event_station_prices  # noqa: E402
from station_power import StationPower  # noqa: E402
from utils_v2 import base_station_name, load_station_hourly_prices  # noqa: E402

ctp = EB.ctp
BASE = EB.BASE_PRICE
VERSION = 7
GIRO_KW = (371.5, 357.0, 342.5, 328.0, 313.5, 299.0, 284.5, 270.0, 150.0, 120.0)
GIRO_KW_3127L = GIRO_KW[:7] + (271.0,) + GIRO_KW[8:]
TERMINALS = ('2190L', '4808', '3127L', '7880C', 'JON_A')
TOL_MIN = 1e-6


class Curve:
    """STEP charging curve on a battery of B kWh: band k (k = 0..9) = SOC (10k, 10(k+1)] % at kw[k]."""

    def __init__(self, kw, battery):
        self.kw = tuple(float(x) for x in kw)
        self.battery = float(battery)
        w = self.battery / 10.0
        self.xs = [w * k for k in range(11)]
        self.ys = [0.0]
        for k in range(10):
            self.ys.append(self.ys[-1] + w * 60.0 / self.kw[k])
        self.pmax = max(self.kw)

    def F(self, s):
        """minutes from empty to s kWh."""
        s = min(max(float(s), 0.0), self.battery)
        k = min(int(s / (self.battery / 10.0)), 9)
        return self.ys[k] + (s - self.xs[k]) * 60.0 / self.kw[k]

    def G(self, t):
        """kWh reached after t minutes from empty (inverse of F)."""
        t = min(max(float(t), 0.0), self.ys[-1])
        k = min(max(bisect.bisect_right(self.ys, t) - 1, 0), 9)
        return min(self.xs[k] + (t - self.ys[k]) * self.kw[k] / 60.0, self.battery)

    def minutes(self, s0, kwh):
        return self.F(s0 + kwh) - self.F(s0)

    def kwh_by(self, s0, t):
        """kWh delivered t minutes into a full-power session started at s0."""
        return self.G(self.F(s0) + t) - s0


def curves_for(mode, battery):
    """{base station: Curve} of the charging-curve mode ({} = constant power everywhere, v3)."""
    if mode == 'none':
        return {}
    if mode != 'giro':
        raise ValueError(f'unknown charge curve {mode}')
    c, c3 = Curve(GIRO_KW, battery), Curve(GIRO_KW_3127L, battery)
    return {s: (c3 if s == '3127L' else c) for s in TERMINALS}


def physics_record(mode, max_t2t):
    rec = dict(charge_curve=mode, max_trip2trip=float(max_t2t), battery_kwh=EB.PHYSICS['battery_kwh'],
               depot_kw=EB.PHYSICS['station_kw']['PARX'], start_full=True)
    if mode == 'giro':
        rec.update(terminal_kw='GIRO curve', curve_kw=list(GIRO_KW), curve_kw_3127L=list(GIRO_KW_3127L),
                   curve_semantics='STEP: band (10(k-1),10k] % at P_k; session minutes = F(s1) - F(s0)',
                   curve_source='Par_Notes.docx image 2 (calibration.json sha256 a85cea63...)')
    else:
        rec.update(terminal_kw=EB.PHYSICS['charge_kw'])
    return rec


# ----------------------------------------------------------------------------------------- problem / context
_PROB = {}


def problem(inst, max_t2t):
    if float(max_t2t) == float(EB.PHYSICS['max_trip2trip_min']):
        return EB.problem(inst)
    key = (inst, float(max_t2t))
    if key not in _PROB:
        csv = EB.HERE / 'instances' / f'{inst}.csv'
        _PROB[key] = build_problem(EB.DATA, str(csv), max_trip2trip_min=float(max_t2t),
                                   max_station_to_trip_wait_min=EB.PHYSICS['max_station_to_trip_wait_min'])
    return _PROB[key]


def context(inst, pid, fee, reserve, dh_scale, trip_scale, max_t2t):
    """V3.context at the default limit; otherwise the same construction on the (inst, max_t2t) problem."""
    if float(max_t2t) == float(EB.PHYSICS['max_trip2trip_min']):
        return V3.context(inst, pid, fee, reserve, dh_scale, trip_scale)
    raw = load_station_hourly_prices(EB.HERE / 'prices' / f'{pid}.csv', CHARGING_STATIONS)
    prices = normalize_event_station_prices(raw, horizon_min=HORIZON_MIN, strict_tariff_coverage=False)
    power = StationPower.from_mapping({'charge_kw': EB.PHYSICS['charge_kw'], 'station_kw': EB.PHYSICS['station_kw']})
    ctx = ctp.Context(problem=problem(inst, max_t2t), prices=prices, power=power, g=EB.PHYSICS['battery_kwh'],
                      reserve=reserve, soc_step=2.5, plugs=dict(ctp.DEFAULT_PLUGS), fee=fee, target=0.0, block_min=5,
                      horizon=HORIZON_MIN, fleet_cap=None)
    if dh_scale != 1.0 or trip_scale != 1.0:
        scaled = {t: e * trip_scale for t, e in ctx.problem.trip_energy.items()}
        if dataclasses.is_dataclass(ctx.problem):
            ctx.problem = dataclasses.replace(ctx.problem, trip_energy=scaled)
        else:
            prob = copy.copy(ctx.problem)
            prob.trip_energy = scaled
            ctx.problem = prob
        ctx.arc = {k: (t, e * dh_scale) for k, (t, e) in ctx.arc.items()}
    return ctx, raw


def session_minutes(ctx, curves, station, s0, kwh):
    cv = curves.get(base_station_name(station))
    return cv.minutes(s0, kwh) if cv is not None else kwh * 60.0 / ctx.power.kw(station)


# ----------------------------------------------------------------------------------------- MILP
def segments(m, gp, s0, group_cells, curve, battery, floor):
    """Exact curve rows of one gap and one curve group.

    group_cells: {'cells': [(lo, u, tau)], 'changes': [(lo, key differs from the previous cell of the same option)]}
    over every terminal option of the group in this gap; key = (price, exposure shape).
    Boundaries = every lo where an option's key differs from its previous cell's key (union over the options). With
    sigma_0 = s0, sigma_j = sigma_{j-1} + E_j, phi_j = F(sigma_j) and phi_j - phi_{j-1} = T_j: the occupied run's
    minutes in each segment equal the curve time of the kWh bought there. As the run is contiguous with full interior
    cells, a full-power session starting at (first boundary - (phi_1 - phi_0)) delivers exactly E_j in each segment.
    Returns the number of PWL constraints added."""
    bounds = sorted({lo for lo, is_change in group_cells['changes'] if is_change})
    nseg = len(bounds) + 1
    E = [gp.LinExpr() for _ in range(nseg)]
    T = [gp.LinExpr() for _ in range(nseg)]
    for lo, u, tau in group_cells['cells']:
        j = bisect.bisect_right(bounds, lo + 1e-9)
        E[j].add(u)
        T[j].add(tau)
    # F on [floor, battery] (floor = reserve: every arrival SOC is >= the reserve, see reopt): breakpoints every
    # battery / 10 kWh above the floor, exact values of F
    xs = [float(floor)] + [x for x in curve.xs if x > floor + 1e-9]
    ys = [curve.F(x) for x in xs]
    sig_prev = s0
    phi_prev = m.addVar(lb=ys[0], ub=ys[-1])
    m.addGenConstrPWL(s0, phi_prev, xs, ys)
    for j in range(nseg):
        sig = m.addVar(lb=floor, ub=battery)
        phi = m.addVar(lb=ys[0], ub=ys[-1])
        m.addConstr(sig == sig_prev + E[j])
        m.addGenConstrPWL(sig, phi, xs, ys)
        m.addConstr(phi - phi_prev == T[j])
        sig_prev, phi_prev = sig, phi
    return nseg + 1


def reopt(ctx, routes, *, choice, shape, theta, tie, tie_time=False, seconds=120, threads=2, gap=1e-6,
          tie_tol=1e-4, curves=None):
    """v3 reopt (copied) + the terminal charging curve when curves is a non-empty {station: Curve}."""
    import gurobipy as gp
    curves = curves or {}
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
    n_pwl = 0
    for r, route in enumerate(routes):
        seq = list(route['trips'])
        ends = [EB.DEPOT] + seq + [EB.DEPOT]
        current = ctp.gaps_of(route)
        soc, route_layout, visits = ctx.g, [], []
        hint = ctx.g  # curve mode only: SOC of the current (start) schedule, for the MIP start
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
            groups = {}  # curve mode: id(curve) -> {'curve', 'cells', 'changes'}
            arr_kwh_in = gp.LinExpr()  # curve mode: sum_o y_o kwh_in_o
            hint_session = None
            if curves:
                cur = next(o for o in opts if o.station == station)
                hint_arr = hint - cur.kwh_in
                hint_kwh = 0.0
                if stop is not None:
                    k = max(0.0, min(float(stop[3]), ctx.g - hint_arr))
                    cvh = curves.get(base_station_name(station))
                    if cvh is not None:
                        start = max(float(stop[1]), cur.arrival)
                        dur = cvh.minutes(hint_arr, k)
                        if start + dur > cur.latest:
                            start = max(cur.arrival, cur.latest - dur)
                        if start + dur > cur.latest:
                            dur = max(0.0, cur.latest - start)
                            k = cvh.kwh_by(hint_arr, dur)
                        hint_session = (start, start + dur, hint_arr, cvh)
                    hint_kwh = k
                hint = hint_arr + hint_kwh - cur.kwh_out - (ctx.problem.trip_energy[b] if ctp.is_trip(b) else 0.0)
            for o in opts:
                y = m.addVar(vtype=gp.GRB.BINARY)
                y.Start = 1.0 if o.station == station else 0.0
                ys.append(y)
                dh.add(y, o.deadhead)
                if curves:
                    arr_kwh_in.add(y, o.kwh_in)
                drive = float(o.travel_in) + (float(o.travel_out) if o.station is not None else 0.0)
                dh_min.add(y, drive)
                if in_service:
                    used_in.add(y, drive)
                cell_vars = []
                if o.station is not None:
                    m.addConstr(soc - o.kwh_in >= ctx.reserve - (ctx.g + o.kwh_in) * (1 - y))
                    cv = curves.get(base_station_name(o.station)) if curves else None
                    session = None
                    if stop is not None and o.station == station:
                        if cv is None:
                            kw = ctx.power.kw(station)
                            session = (stop[1], stop[1] + stop[3] * 60.0 / kw, kw)
                        elif hint_session is not None:
                            session = hint_session
                    total, ws = gp.LinExpr(), []
                    cs = ctp.cells(ctx, o.station, o.arrival, o.latest)
                    zs, taus = [], []
                    bs = EB.base_station_name(o.station)
                    if cv is not None:
                        grp = groups.setdefault(id(cv), dict(curve=cv, cells=[], changes=[]))
                        prev_key = None
                    for ci, (lo, hi, minute, price, cap) in enumerate(cs):
                        if cv is not None:
                            cap = (hi - lo) * cv.pmax / 60.0
                        u, z, w = m.addVar(ub=cap), m.addVar(vtype=gp.GRB.BINARY), m.addVar(vtype=gp.GRB.BINARY)
                        m.addConstr(u <= cap * z)
                        m.addConstr(z <= y)
                        m.addConstr(w >= z - (zs[-1] if zs else 0))
                        objective.add(u, price)
                        objective.add(w, ctx.fee)
                        total.add(u)
                        sh = shape[bs][min(int(math.floor(lo / 60.0 + 1e-9)), 24)]
                        if cv is None:
                            per_kwh = 60.0 / ctx.power.kw(o.station)
                            charge_min.add(u, per_kwh)
                            if in_service:
                                used_in.add(u, per_kwh)
                                charge_in.add(u, per_kwh)
                        else:
                            tau = m.addVar(ub=hi - lo)
                            m.addConstr(tau <= (hi - lo) * z)
                            m.addConstr(u <= cv.pmax / 60.0 * tau)
                            taus.append(tau)
                            charge_min.add(tau)
                            if in_service:
                                used_in.add(tau)
                                charge_in.add(tau)
                            key = (price, sh)
                            grp['cells'].append((lo, u, tau))
                            grp['changes'].append((lo, prev_key is not None and key != prev_key))
                            prev_key = key
                        worst = max(worst, abs(price - BASE * (1.0 + theta * sh)))
                        if sh != 0.0:
                            expo.add(u, sh)
                        ws.append(w)
                        zs.append(z)
                        if cv is None:
                            overlap = 0.0 if session is None else max(0.0, min(hi, session[1]) - max(lo, session[0]))
                            u.Start = min(cap, overlap * session[2] / 60.0) if overlap > 1e-12 else 0.0
                        else:
                            overlap = 0.0 if session is None else max(0.0, min(hi, session[1]) - max(lo, session[0]))
                            if overlap > 1e-12:
                                s_a, cvh = session[2], session[3]
                                u.Start = cvh.kwh_by(s_a, min(hi, session[1]) - session[0]) - \
                                    cvh.kwh_by(s_a, max(lo, session[0]) - session[0])
                                tau.Start = overlap
                            else:
                                u.Start = 0.0
                                tau.Start = 0.0
                        z.Start = 1.0 if overlap > 1e-12 else 0.0
                        w.Start = 1.0 if overlap > 1e-12 and not (cell_vars and cell_vars[-1][2] > 1e-12) else 0.0
                        cell_vars.append((u, z, overlap, (lo, hi, minute, price, cap)) if cv is None else
                                         (u, z, overlap, (lo, hi, minute, price, cap), tau))
                        if ctx.capacitated(o.station):
                            plug[(bs, minute)].append(z)
                    for ci in range(1, len(cs) - 1):
                        if cv is None:
                            m.addConstr(cell_vars[ci][0] >= cs[ci][4] * (zs[ci - 1] + zs[ci] + zs[ci + 1] - 2))
                        else:
                            m.addConstr(taus[ci] >= (cs[ci][1] - cs[ci][0]) * (zs[ci - 1] + zs[ci] + zs[ci + 1] - 2))
                    if ws:
                        m.addConstr(gp.quicksum(ws) <= 1)
                        m.addConstr(total >= ctp.EPS_KWH * gp.quicksum(ws))
                    visits.append((o.station, y, gp.quicksum(ws)))
                    m.addConstr(soc - o.kwh_in + total <= ctx.g + ctx.g * (1 - y))
                    charge.add(total)
                entries.append((o, y, cell_vars))
            m.addConstr(gp.quicksum(ys) == 1)
            if groups:
                # arrival SOC of the chosen option: >= reserve in every feasible solution (station options by the
                # reserve row above; the direct option because nxt >= reserve after its deadhead and trip)
                s0 = m.addVar(lb=ctx.reserve, ub=ctx.g)
                m.addConstr(s0 == soc - arr_kwh_in)
                for grp in groups.values():
                    n_pwl += segments(m, gp, s0, grp, grp['curve'], ctx.g, ctx.reserve)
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
    if curves:
        info.update(curve_pwl=n_pwl, gen_constrs=m.NumGenConstrs)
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
            nodes, stops_at, model_min = [EB.DEPOT], {}, {}
            for a, b, entries in route_layout:
                o, _y, cell_vars = next(e for e in entries if e[1].X > .5)
                if o.station is not None:
                    nodes.append(o.station)
                    run = [c for c in cell_vars if c[1].X > .5]
                    kwh = sum(max(0.0, c[0].X) for c in run)
                    if run and kwh > 1e-9:
                        first = run[0][3]
                        if len(run[0]) == 4:
                            kw = ctx.power.kw(o.station)
                            begin = first[0] if len(run) == 1 else first[1] - max(0.0, run[0][0].X) * 60.0 / kw
                        else:
                            begin = first[0] if len(run) == 1 else first[1] - max(0.0, run[0][4].X)
                            model_min[len(nodes) - 1] = sum(max(0.0, c[4].X) for c in run)
                        stops_at[len(nodes) - 1] = [o.station, max(begin, o.arrival), None, kwh]
                nodes.append(b)
            if curves:
                out.append(finalize_curve(ctx, curves, nodes, stops_at, model_min,
                                          source=route.get('source_route_index', r),
                                          deadhead_trips=route.get('deadhead_trips', ())))
            else:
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


# ----------------------------------------------------------------------------------------- curve finalize / replay
def finalize_curve(ctx, curves, nodes, stops_at, model_min, *, source, deadhead_trips=()):
    """Record of one route under the curve physics: cet = cst + session minutes from the walked arrival SOC."""
    stops_at = {i: [s, float(a), None, float(k)] for i, (s, a, _b, k) in stops_at.items() if k > 1e-9}
    soc, done, resid = ctx.g, {}, 0.0
    for i in range(1, len(nodes)):
        u, v = nodes[i - 1], nodes[i]
        soc -= ctx.arc[(u, v)][1]
        if ctp.is_trip(v):
            soc -= ctx.problem.trip_energy[v]
        elif i in stops_at:
            st, cst, _cet, kwh = stops_at[i]
            dur = session_minutes(ctx, curves, st, soc, kwh)
            if i in model_min:
                resid = max(resid, abs(dur - model_min[i]))
            done[i] = [st, cst, cst + dur, kwh]
            soc += kwh
    stops = [done[i] for i in sorted(done)]
    if ctp.match_stops(nodes, stops).keys() != done.keys():
        raise ValueError('a waypoint shares its name with a later charging stop')
    trips = [n for n in nodes if ctp.is_trip(n)]
    record = dict(trips=trips, route_nodes=list(nodes), charging_stops=ctp.stops_dict(stops),
                  expanded_grid_charging_stops=ctp.stops_dict(stops), source_route_index=source,
                  deadhead_trips=[t for t in trips if t in set(deadhead_trips)])
    record['service_trips'] = [t for t in trips if t not in set(deadhead_trips)]
    rep = replay_route_curve(ctx, curves, record, None)
    record.update(cost=rep['cost'], continuous_realized_cost=rep['cost'], terminal_energy_kwh=rep['terminal_kwh'],
                  continuous_terminal_energy_kwh=rep['terminal_kwh'], cost_semantics='curve_realized_cost',
                  schedule_semantics='continuous_reoptimized_curve', model_minutes_residual=resid)
    record['capacity_occupancy'] = sorted([s, mi, c] for (s, mi), c in record_occupancy(record).items())
    return record


def replay_route_curve(ctx, curves, record, shape):
    """Independent walk of one route under the curve physics. Raises ValueError on any violation."""
    record = canonical_record(record)
    nodes = record['route_nodes']
    if len(nodes) < 3 or nodes[0] != EB.DEPOT or nodes[-1] != EB.DEPOT:
        raise ValueError('route must start and end at the depot')
    stops = ctp.stop_list(record)
    soc, time_now, si, prev = float(ctx.g), None, 0, nodes[0]
    elec, expo, charged, worst_dur = 0.0, 0.0, 0.0, 0.0
    for pos, v in enumerate(nodes[1:], start=1):
        is_last = pos == len(nodes) - 1
        key = None if (isinstance(prev, str) and isinstance(v, str) and prev == v) else (prev, v)
        if key is not None and key not in ctx.arc:
            raise ValueError(f'missing model arc {prev}->{v}')
        travel, dhk = ctx.arc.get(key, (0.0, 0.0))
        soc -= dhk
        if soc < ctx.reserve - 1e-6:
            raise ValueError(f'SOC {soc:.3f} < reserve before {v}')
        if ctp.is_trip(v):
            if time_now is not None and time_now + travel > ctx.problem.start_min[v] + 1e-6:
                raise ValueError(f'arrives {time_now + travel:.3f} after trip {v} start')
            soc -= ctx.problem.trip_energy[v]
            if soc < ctx.reserve - 1e-6:
                raise ValueError(f'SOC {soc:.3f} < reserve after trip {v}')
            time_now = ctx.problem.end_min[v]
        elif is_last:
            if time_now is not None:
                time_now += travel
        elif si < len(stops) and stops[si][0] == v:
            st, cst, cet, kwh = stops[si]
            cst, cet, kwh = float(cst), float(cet), float(kwh)
            si += 1
            if time_now is not None and time_now + travel > cst + 1e-6:
                raise ValueError(f'reaches {v} at {time_now + travel:.3f} after cst {cst}')
            if cst < -1e-6 or cet > ctx.horizon + 1e-6 or kwh < -1e-9:
                raise ValueError(f'charging stop at {v} outside the horizon or negative')
            if soc + kwh > ctx.g + 1e-6:
                raise ValueError(f'charge at {v} raises SOC to {soc + kwh:.3f}')
            dur = session_minutes(ctx, curves, st, soc, kwh)
            worst_dur = max(worst_dur, abs((cet - cst) - dur))
            if abs((cet - cst) - dur) > TOL_MIN:
                raise ValueError(f'session at {v} lasts {cet - cst:.6f} min, physics {dur:.6f}')
            cv = curves.get(base_station_name(st))
            cursor, got = cst, 0.0
            while cursor < cet - 1e-12:
                nxt = min(cet, (math.floor(cursor / 60.0 + 1e-12) + 1) * 60.0)
                if nxt >= cet - 1e-12:
                    piece = kwh - got
                elif cv is not None:
                    piece = cv.kwh_by(soc, nxt - cst) - got
                else:
                    piece = kwh * (nxt - cursor) / (cet - cst)
                price = _tariff_identity(st, cursor, ctx.prices)['price_per_kwh']
                elec += piece * price
                if shape is not None:
                    expo += piece * shape[base_station_name(st)][min(int(math.floor(cursor / 60.0 + 1e-9)), 24)]
                got += piece
                cursor = nxt
            soc += kwh
            charged += kwh
            time_now = cet
        elif time_now is not None:
            time_now += travel
        prev = v
    if si != len(stops):
        raise ValueError(f'{len(stops) - si} charging stop record(s) were not consumed')
    if time_now is not None and time_now > ctx.horizon + 1e-6:
        raise ValueError(f'ends at {time_now:.3f} past horizon')
    return dict(cost=elec + ctx.fee * len(stops), electricity=elec, terminal_kwh=soc, charged_kwh=charged,
                exposure=expo, max_duration_residual=worst_dur)


def canonical_record(route):
    """v7 (R6): the route with its one canonical schedule (charging_stops) after asserting exact correspondence of the
    occupancy copy (expanded_grid_charging_stops) and of a stored capacity_occupancy.  Raises ValueError."""
    stops = route.get('charging_stops')
    if not isinstance(stops, dict):
        raise ValueError('route has no charging_stops')
    fields = ('stations', 'cst', 'cet', 'kwh')
    if any(not isinstance(stops.get(k), (list, tuple)) for k in fields):
        raise ValueError('charging_stops must contain station, start, end and kWh arrays')
    if len({len(stops[k]) for k in fields}) != 1:
        raise ValueError('charging_stops fields have different lengths')
    for station, start, end, kwh in zip(*(stops[k] for k in fields)):
        if not isinstance(station, str) or not station:
            raise ValueError('charging_stops has an invalid station')
        if any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x)
               for x in (start, end, kwh)):
            raise ValueError('charging_stops has a non-finite or nonnumeric time/energy')
        if end < start or kwh < 0:
            raise ValueError('charging_stops has a reversed interval or negative energy')
    if 'expanded_grid_charging_stops' in route and route['expanded_grid_charging_stops'] != stops:
        raise ValueError('occupancy copy expanded_grid_charging_stops differs from charging_stops')
    canon = dict(route, expanded_grid_charging_stops=stops)
    if 'capacity_occupancy' in route:
        occ = sorted([s, mi, c] for (s, mi), c in record_occupancy(canon).items())
        stored = route['capacity_occupancy']
        if not isinstance(stored, (list, tuple)) or any(
                not isinstance(x, (list, tuple)) or len(x) != 3 or not isinstance(x[0], str) or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                    for v in x[1:]) for x in stored):
            raise ValueError('stored capacity_occupancy is malformed')
        if sorted(list(x) for x in stored) != occ:
            raise ValueError('stored capacity_occupancy differs from the occupancy of charging_stops')
    return canon


def replay_schedule(ctx, curves, routes, shape):
    """Validate the canonical continuous records in both modes, retaining v3 cost semantics when off."""
    try:
        canonical = [canonical_record(route) for route in routes]
    except ValueError as exc:
        return dict(valid=False, fleet=len(routes), reason=str(exc))
    if curves:
        return replay_curve(ctx, curves, canonical, shape)
    return ctp.replay(ctx, canonical, mode='continuous')


def acceptance(rep, info, day_matches_model):
    """v7 (R6): the final acceptance gate of a row (curve giro or none).  Exactly-once SERVICE is reported separately
    from cover (physical traversal) and required; so are a valid replay, no plug overload and bill agreement."""
    failures = []
    if rep.get('valid') is not True:
        failures.append('replay_invalid')
    if rep.get('exact_once') is not True:
        failures.append('service_not_exactly_once')
    overload = rep.get('plug_overload_minutes')
    if overload != 0:
        failures.append('plug_overload' if overload else 'plug_overload_not_computed')
    if day_matches_model is not True:
        failures.append('bill_differs_from_model' if day_matches_model is False else 'bill_not_compared')
    if info.get('extraction_error'):
        failures.append('extraction_error')
    if info.get('error'):
        failures.append('solver_error')
    return dict(accepted=not failures, acceptance_failures=failures, service_exact_once=rep.get('exact_once'),
                cover_valid=rep.get('cover_valid'), duplicate_service=rep.get('duplicate_service'),
                unserved=rep.get('unserved'))


def replay_curve(ctx, curves, routes, shape):
    """ctp.replay (continuous mode) with the curve physics: same checks and keys, plus exposure and residuals.
    v7: each route is first reduced to its canonical schedule (canonical_record); occupancy comes from it."""
    out = dict(mode='continuous_curve', fleet=len(routes), routes=[], valid=False,
               occupancy_source='charging_stops (canonical)')
    try:
        coverage, physical, occupancy = ctp.Counter(), ctp.Counter(), ctp.Counter()
        for route in routes:
            route = canonical_record(route)
            if len(set(route['trips'])) != len(route['trips']):
                raise ValueError('repeated trip inside a route')
            if not set(route.get('deadhead_trips', [])) <= set(route['trips']):
                raise ValueError('deadhead trip absent from the route path')
            if [n for n in route['route_nodes'] if ctp.is_trip(n)] != list(route['trips']):
                raise ValueError('trip sequence differs from route nodes')
            row = replay_route_curve(ctx, curves, route, shape)
            if not ctp.close(route['cost'], row['cost']):
                raise ValueError('stored route cost differs from the curve replay')
            if not ctp.close(route['terminal_energy_kwh'], row['terminal_kwh']):
                raise ValueError('terminal energy mismatch')
            row.update(continuous_cost=row['cost'], consumption_kwh=ctp.consumption(ctx, route['route_nodes']),
                       deadhead_in_place=len(route.get('deadhead_trips', [])))
            out['routes'].append(row)
            coverage.update(ctp.served(route))
            physical.update(route['trips'])
            for k, n in ctp.plug_occupancy(ctx, route).items():
                occupancy[k] += n
        trips = list(ctx.problem.trips)
        overload = sorted([s, mi, n] for (s, mi), n in occupancy.items() if n > ctx.plugs[base_station_name(s)])
        rows = out['routes']
        out.update(exact_once=coverage == ctp.Counter({t: 1 for t in trips}), cover_valid=set(physical) == set(trips),
                   duplicate_service=sum(max(0, n - 1) for n in coverage.values()),
                   unserved=sorted(set(trips) - set(coverage)), plug_overload_minutes=len(overload),
                   plug_overloads=overload[:20], physical_duplicates=sum(max(0, n - 1) for n in physical.values()),
                   terminal_kwh=sum(r['terminal_kwh'] for r in rows),
                   continuous_cost=sum(r['continuous_cost'] for r in rows),
                   charged_kwh=sum(r['charged_kwh'] for r in rows),
                   consumption_kwh=sum(r['consumption_kwh'] for r in rows),
                   exposure=sum(r['exposure'] for r in rows),
                   max_duration_residual=max([r['max_duration_residual'] for r in rows] or [0.0]),
                   model_minutes_residual=max([r.get('model_minutes_residual', 0.0) for r in routes] or [0.0]))
        if not out['cover_valid'] or overload or out['terminal_kwh'] < ctx.target - ctp.TOL or \
                (ctx.fleet_cap is not None and len(routes) > ctx.fleet_cap):
            raise ValueError('failed fleet, cover, plug-minute or aggregate terminal-energy constraints')
        out['valid'] = True
    except (ValueError, KeyError, RuntimeError) as exc:
        out['reason'] = str(exc)
    return out


# ----------------------------------------------------------------------------------------- main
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
    p.add_argument('--charge-curve', choices=['giro', 'none'], default='giro',
                   help="terminal chargers: 'giro' = GIRO's STEP SOC curve (default), 'none' = constant 240 kW (v3)")
    p.add_argument('--max-trip2trip', type=float, default=EB.PHYSICS['max_trip2trip_min'],
                   help='longest trip -> trip gap with a direct arc (minutes; default 57, as the generator)')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if EB.sha(EB.DATA / 'par_ref_dhd.csv') != EB.DHD_SHA:
        raise ValueError('par_ref_dhd.csv differs from the cluster runs')
    out = Path(a.out)
    name = out.parent.name
    if name in ('giro', 'cand') or name.startswith(('rerun_', 'giro_flatties')):
        raise ValueError(f'v7 rows must not go to eval/{name} (analyze_pr.py would mix them in)')
    out.parent.mkdir(parents=True, exist_ok=True)
    curves = curves_for(a.charge_curve, EB.PHYSICS['battery_kwh'])
    phys = physics_record(a.charge_curve, a.max_trip2trip)
    for spec in a.blocks:
        routes, meta = EB.load_blocks(a.inst, spec)
        for fee in a.fee:
            for res in a.reserve:
                for pid in a.prices:
                    family, theta, shape = V3.shape_of(pid, a.track_site)
                    for dhs in a.dh_scale:
                        for trs in a.trip_scale:
                            ctx, raw = context(a.inst, pid, fee, res, dhs, trs, a.max_trip2trip)
                            for choice in a.choice:
                                row = dict(v=VERSION, inst=a.inst, blocks=spec, **meta, price_id=pid, family=family,
                                           theta=theta, dh_scale=dhs, trip_scale=trs, fee=fee, reserve=res,
                                           night='none', choice=choice,
                                           prices_sha256=EB.sha(EB.HERE / 'prices' / f'{pid}.csv'), physics=phys)
                                try:
                                    with ctp.start_fee(fee):
                                        res_routes, info = reopt(ctx, routes, choice=choice, shape=shape, theta=theta,
                                                                 tie=a.tie, tie_time=a.tie_time, seconds=a.seconds,
                                                                 threads=a.threads, curves=curves)
                                        if not res_routes:
                                            rep = dict(valid=False, reason=info.get('extraction_error') or
                                                       f"status {info['status']}")
                                        else:
                                            rep = replay_schedule(ctx, curves, res_routes, shape)
                                except ValueError as exc:
                                    res_routes, info, rep = None, dict(error=str(exc)), dict(valid=False, reason=str(exc))
                                row.update(milp=info, replay_valid=rep.get('valid'), replay_reason=rep.get('reason'),
                                           exact_once=rep.get('exact_once'),
                                           plug_overload_minutes=rep.get('plug_overload_minutes'))
                                if curves:
                                    row['curve_replay'] = dict(
                                        exposure=rep.get('exposure'), max_duration_residual_min=rep.get(
                                            'max_duration_residual'), model_minutes_residual_min=rep.get(
                                            'model_minutes_residual'))
                                day_ok = None
                                if res_routes and rep.get('valid'):
                                    day = rep['continuous_cost']
                                    day_ok = ctp.close(day, info['day_cost'], 1e-4)
                                    row.update(day_cost_replay=day, day_matches_model=day_ok)
                                row.update(acceptance(rep, info, day_ok))
                                if row['accepted']:
                                    row.update(total_cost=day, station_kwh=EB.station_kwh(res_routes),
                                               starts=sum(len(r['charging_stops']['stations']) for r in res_routes),
                                               charged_kwh=rep.get('charged_kwh'), terminal_kwh=rep.get('terminal_kwh'),
                                               consumption_kwh=rep.get('consumption_kwh'),
                                               schedule=[dict(trips=r['trips'], route_nodes=r['route_nodes'],
                                                              charging_stops=r['charging_stops'],
                                                              **({'deadhead_trips': r['deadhead_trips']}
                                                                 if r.get('deadhead_trips') else {})) for r in res_routes])
                                with out.open('a') as f:
                                    f.write(json.dumps(row) + '\n')
                                print(a.inst, meta['sequences_key'], pid, f'th={theta:g} dh={dhs:g} trip={trs:g}',
                                      f'f{fee:g} r{res:g} {choice}', f'curve={a.charge_curve} t2t={a.max_trip2trip:g}',
                                      'status', info.get('status'),
                                      'total', round(row.get('total_cost', float('nan')), 3), 'X',
                                      [round(x, 1) if isinstance(x, float) else x for x in
                                       (info.get('exposure'), info.get('exposure_min'), info.get('exposure_max'))],
                                      'dh', round(info.get('deadhead_kwh') or float('nan'), 1),
                                      'sec', round(info.get('seconds') or float('nan'), 1),
                                      'valid', rep.get('valid'), 'accepted', row['accepted'], flush=True)


if __name__ == '__main__':
    main()
