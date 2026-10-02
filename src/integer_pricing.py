"""Integer-aware column generation for the plug-capacity master (IPColGen adaptation). HEURISTIC.

Adaptation of Maher & Ronnberg (MPC 2023), "Integer programming column generation: accelerating
branch-and-price using a novel pricing scheme for finding high-quality solutions in set covering,
packing and partitioning problems" (local text: guide_parts/integer/maher_ronnberg_2023.txt), to
the set-covering EVSP master of run_capacity_terminal_cg.py:

    min  sum_r c_r x_r
    s.t. sum_{r ∋ t} x_r >= 1                     (trip t; covering rows I_c)
         sum_r e_r x_r >= target                   (aggregate return energy; covering, RHS target)
         sum_r x_r <= fleet_cap                    (identical vehicles; paper's implicit L set)
         sum_r occ_r(s, m) x_r <= plugs[s]         (station-minute plug rows; packing, RHS plugs)

It is a large-neighbourhood search (paper Alg. 1, l.696-708; Alg. 2, l.1396-1431) around an integer
incumbent J_IP drawn from the column pool:

  destroy  remove a set D of incumbent routes -> partial solution Ĵ = J_IP minus D (route replacement
           = |D| = 1 swept over every route first, which is exactly Zhao et al.'s GIP-CG setting,
           Prop. 1 l.454; then pairs, then larger random sets, ending with Ĵ = ∅);
  repair   (i) repair pricing [REP-CG_ql] (l.1193): the exact capacity pricer is called with
               trip duals    γ ū_t + β_t                (β_t only on trips Ĵ leaves uncovered, Î_c0)
               plug duals    γ λ̄_k + β_k  on free minutes (Î_p0), M on minutes Ĵ saturates (Î_p1)
               energy dual   γ β̄ + β_E                  (β_E only while Ĵ is short of the target)
               fleet dual    γ μ̄
           every returned column that respects Theorem 1 (no unit on a saturated minute) is added
           to the RMP-LP (re-solved for fresh duals, l.1408-1412) and to the repair pool;
           β is multiplied by α = 3 where the Theorem-2 average-column inequality is violated and
           divided by 3 where it holds (§4.2, l.1466-1474), capped below M so the static penalty keeps
           dominating (Theorem 1, l.1063-1066); pricing for the neighbourhood stops as
           soon as no inequality is violated (Alg. 2 l.15-16) or after `rounds * S` calls;
           (ii) repair problem [REP] (l.742): the pool MIP with Ĵ fixed to 1, columns that break
           Theorem 1 fixed to 0, and elastic slacks so infeasible incumbents can be repaired
           lexicographically (violation first, then cost).
  accept   if (violation, cost) strictly decreases (l.766-769); the neighbourhood schedule then
           restarts from the new incumbent (Alg. 2 l.20-24). The search stops at the local optimum
           of l.773-779 (every neighbourhood down to Ĵ = ∅ tried without improvement) or at the
           time budget.

When the certified pool has NO plug-feasible fleet_cap selection, the start is the elastic pool
optimum (a "current, not necessarily feasible, integer solution", l.403 / Zhao et al.), so the same
loop doubles as repair pricing for infeasible fixings.

Exactness: nothing here changes the LP certificate. The certificate (cg_stop, last_iteration,
weighted_full_graph_capacity_lp_lower_bound, columns_sha256) is written by the driver before this
runs. Repair columns are ordinary feasible routes produced by the exact pricer (surcharges only
steer pricing; the stored cost is the true route cost); adding them to a certified RMP cannot move
its LP optimum. The only output that reaches the driver is a set of pool indices used as a MIP start.
"""
from __future__ import annotations

import itertools
import json
import math
import os
import random
import time
import traceback
from collections import defaultdict
from pathlib import Path

from capacity_event_pricer import record_occupancy
from config import BUS_COST_KX
from run_terminal_energy_cg import audit_energy

M_SATURATED = 1e7      # static penalty per unit on a minute Ĵ saturates (Theorem 1); same scale as the dive block
BETA_SHARE = 0.5       # dynamic penalties are capped at BETA_SHARE * M_SATURATED (see repair_pricing)
ELASTIC_PENALTY = 1e7  # [REP] slack price per uncovered trip / overbooked plug-minute / g kWh short
ALPHA = 3.0            # dynamic-penalty update factor (paper §4.2, l.1473)
TOL = 1e-6


def _cap_occ(record, plugs):
    return {k: v for k, v in record_occupancy(record).items() if plugs.get(k[0]) is not None}


def _key(trips, energy, cost, occ_items):
    return (frozenset(trips), energy, cost, tuple(sorted(occ_items)))


def _stored_key(record):
    occ = (((s, m), c) for s, m, c in record['capacity_occupancy'])
    return _key(record['trips'], record['terminal_energy_kwh'], record['cost'], occ)


def selection_status(records, indices, *, plugs, trips, target, fleet_cap, g):
    """Violation vector and cost of an integer selection (pool indices)."""
    load = defaultdict(int)
    covered = set()
    energy = cost = 0.0
    for i in indices:
        r = records[i]
        covered.update(r['trips'])
        energy += r['terminal_energy_kwh']
        cost += r['cost']
        for s, m, c in r['capacity_occupancy']:
            load[(s, m)] += c
    uncovered = sorted(set(trips) - covered)
    over = {k: v - plugs[k[0]] for k, v in load.items() if v > plugs[k[0]]}
    short = max(0.0, target - energy)
    fleet_excess = max(0, len(indices) - fleet_cap)
    violation = len(uncovered) + sum(over.values()) + short / g + fleet_excess
    return dict(violation=violation, cost=cost, uncovered=uncovered, overbooked=over,
                energy_short_kwh=short, fleet_excess=fleet_excess, buses=len(indices),
                charging_cost=cost - BUS_COST_KX * len(indices), feasible=violation <= TOL)


def feasible_partial(records, plugs, incumbent, destroy):
    """Grow D greedily until Ĵ = J_IP minus D overbooks no plug minute (else hard plug rows cannot hold)."""
    destroy = list(destroy)
    while True:
        keep = [i for i in incumbent if i not in destroy]
        load = defaultdict(int)
        for i in keep:
            for s, mm, c in records[i]['capacity_occupancy']:
                load[(s, mm)] += c
        over = {k for k, v in load.items() if v > plugs[k[0]]}
        if not over:
            return destroy
        blame = sorted(keep, key=lambda i: (-sum(1 for s, mm, _c in records[i]['capacity_occupancy']
                                                 if (s, mm) in over), i))
        destroy.append(blame[0])


def _better(a, b):
    """Lexicographic (violation, cost) comparison of two selection_status dicts."""
    if b is None:
        return True
    if a['violation'] < b['violation'] - TOL:
        return True
    return a['violation'] <= b['violation'] + TOL and a['cost'] < b['cost'] - 1e-6


class PoolMIP:
    """Elastic set-covering pool MIP over ctx.records, synchronised as the pool grows ([REP] model)."""

    def __init__(self, ctx, threads):
        import gurobipy as gp
        self.gp, self.ctx = gp, ctx
        self.m = gp.Model('integer_pricing_pool')
        self.m.Params.OutputFlag = 0
        self.m.Params.Threads = threads
        self.m.Params.MIPGap = 0
        self.plugs = ctx.plugs
        self.cover = {t: self.m.addConstr(
            gp.LinExpr(1.0, self.m.addVar(obj=ELASTIC_PENALTY)) >= 1, name=f'trip_{t}')
            for t in ctx.net.problem.trips}
        short = self.m.addVar(obj=ELASTIC_PENALTY / ctx.net.g)
        self.energy = self.m.addConstr(gp.LinExpr(1.0, short) >= ctx.target, name='energy')
        self.fleet = self.m.addConstr(gp.LinExpr() <= ctx.fleet_cap, name='fleet')
        self.rows = {}
        self.incidence = defaultdict(list)  # (station, minute) -> [(index, count)] over the whole pool
        self.x = []
        self.sync()

    def sync(self):
        gp = self.gp
        records = self.ctx.records
        new_keys = set()
        for i in range(len(self.x), len(records)):
            r = records[i]
            coeffs = [1.0] * len(r['trips']) + [r['terminal_energy_kwh'], 1.0]
            constrs = [self.cover[t] for t in r['trips']] + [self.energy, self.fleet]
            for s, mm, c in r['capacity_occupancy']:
                self.incidence[(s, mm)].append((i, c))
                new_keys.add((s, mm))
                if (s, mm) in self.rows:
                    coeffs.append(float(c))
                    constrs.append(self.rows[(s, mm)])
            self.x.append(self.m.addVar(obj=r['cost'], vtype=gp.GRB.BINARY, column=gp.Column(coeffs, constrs)))
        for k in new_keys:
            if k in self.rows or sum(c for _i, c in self.incidence[k]) <= self.plugs[k[0]]:
                continue
            over = self.m.addVar(obj=ELASTIC_PENALTY)
            expr = gp.LinExpr([float(c) for _i, c in self.incidence[k]], [self.x[i] for i, _c in self.incidence[k]])
            self.rows[k] = self.m.addConstr(expr - over <= self.plugs[k[0]], name=f'plug_{k[0]}_{k[1]}')

    def solve(self, *, fixed=(), forbidden=(), start=(), time_limit):
        """[REP]: columns in `fixed` at 1, `forbidden` at 0; returns selected indices or None."""
        self.sync()
        fixed, forbidden = set(fixed), set(forbidden) - set(fixed)
        for i, v in enumerate(self.x):
            v.LB = 1.0 if i in fixed else 0.0
            v.UB = 0.0 if i in forbidden else 1.0
            v.Start = 1.0 if i in start else 0.0
        self.m.Params.TimeLimit = max(0.5, time_limit)
        self.m.optimize()
        for v in self.x:
            v.LB, v.UB = 0.0, 1.0
        if not self.m.SolCount:
            return None
        return sorted(i for i, v in enumerate(self.x) if v.X > 0.5)

    def dispose(self):
        self.m.dispose()


class IntegerPricer:
    def __init__(self, ctx, *, gamma, beta0, rounds, batch_size, rep_seconds, rep_columns,
                 max_per_size, seed, threads):
        self.ctx, self.net, self.plugs = ctx, ctx.net, ctx.plugs
        self.trips = tuple(ctx.net.problem.trips)
        self.gamma, self.beta0, self.rounds = gamma, beta0, rounds
        self.batch_size, self.rep_seconds, self.rep_columns = batch_size, rep_seconds, rep_columns
        self.max_per_size = max_per_size
        self.rng = random.Random(seed)
        self.pool = PoolMIP(ctx, threads)
        self.lookup = {_stored_key(r): i for i, r in enumerate(ctx.records)}
        self.price_max = max([float(p) for curve in self.net.prices.values() for p in curve.values()] or [1.0])
        self.stats = dict(pricing_calls=0, pricing_seconds=0.0, lp_resolves=0, rep_solves=0, rep_seconds=0.0,
                          columns_offered=0, columns_new=0, columns_rejected_theorem1=0)

    # ---- master interaction -------------------------------------------------------------------
    def resolve_lp(self):
        """Re-solve the RMP-LP (lazy plug rows exactly as the driver) and return its duals."""
        gp, m, ctx = self.pool.gp, self.ctx.m, self.ctx
        m.Params.TimeLimit = gp.GRB.INFINITY
        self.stats['lp_resolves'] += 1
        for _ in range(1000):
            m.optimize()
            if m.Status in (gp.GRB.INFEASIBLE, gp.GRB.INF_OR_UNBD):
                for v in ctx.artificial:
                    v.UB = gp.GRB.INFINITY
                m.optimize()
            if m.Status != gp.GRB.OPTIMAL:
                return None
            keys = ctx.violated()
            if keys:
                ctx.add_rows(keys)
                continue
            if any(v.UB > 0 for v in ctx.artificial) and all(v.X <= 1e-9 for v in ctx.artificial):
                for v in ctx.artificial:
                    v.UB = 0.0
                continue
            break
        return dict(trip={t: r.Pi for t, r in ctx.rows.items()}, energy=max(0.0, ctx.energy_row.Pi),
                    fleet=ctx.fleet_row.Pi, plug={k: -r.Pi for k, r in ctx.cap_rows.items() if r.Pi < -1e-12},
                    objective=m.ObjVal)

    def add_column(self, record):
        """Add a priced route to the RMP (driver add) and return its pool index."""
        before = len(self.ctx.records)
        self.ctx.add(record)
        if len(self.ctx.records) > before:
            i = len(self.ctx.records) - 1
            self.lookup[_stored_key(self.ctx.records[i])] = i
            self.stats['columns_new'] += 1
            return i
        audited = audit_energy(self.net, dict(record))
        key = _key(audited['trips'], audited['terminal_energy_kwh'], audited['cost'],
                   _cap_occ(audited, self.plugs).items())
        return self.lookup.get(key)

    def status(self, indices):
        return selection_status(self.ctx.records, indices, plugs=self.plugs, trips=self.trips,
                                target=self.ctx.target, fleet_cap=self.ctx.fleet_cap, g=self.net.g)

    # ---- partial solutions -----------------------------------------------------------------------
    def load(self, indices):
        load = defaultdict(int)
        for i in indices:
            for s, mm, c in self.ctx.records[i]['capacity_occupancy']:
                load[(s, mm)] += c
        return load

    def make_feasible_partial(self, incumbent, destroy):
        return feasible_partial(self.ctx.records, self.plugs, incumbent, destroy)

    def neighbourhoods(self, incumbent):
        """Destroy sets, smallest first: every single route, then interacting pairs, then random sets."""
        n = len(incumbent)
        records = self.ctx.records
        conflict = set(self.status(incumbent)['overbooked'])

        def touches(i):
            return sum(1 for s, mm, _c in records[i]['capacity_occupancy'] if (s, mm) in conflict)

        def stations(i):
            return {s for s, _m, _c in records[i]['capacity_occupancy']}

        if n < self.ctx.fleet_cap:
            # adaptation: a free bus slot -> first keep every incumbent route (D = ∅) and price
            # routes for what is still uncovered; also gives Ĵ = ∅ for an empty incumbent
            yield []
        singles = sorted(incumbent, key=lambda i: (-touches(i), -records[i]['cost'], i))
        yield from ([i] for i in singles)
        ordered = sorted(incumbent)
        for k in range(2, n + 1):
            if k == n:
                subsets = [tuple(ordered)]  # Ĵ = ∅: the last neighbourhood (paper's local optimum test)
            elif k == 2:
                subsets = sorted(itertools.combinations(ordered, 2),
                                 key=lambda p: (-(touches(p[0]) + touches(p[1])),
                                                -len(stations(p[0]) & stations(p[1])), p))[:self.max_per_size]
            else:  # random sets (paper: random destroy), sampled without enumerating C(n, k)
                want = min(math.comb(n, k), max(1, self.max_per_size // k))
                subsets = set()
                while len(subsets) < want:
                    subsets.add(tuple(sorted(self.rng.sample(ordered, k))))
                subsets = sorted(subsets)
            yield from (list(p) for p in subsets)

    # ---- repair pricing [REP-CG_ql] --------------------------------------------------------------
    def repair_pricing(self, partial, deadline, log):
        ctx, records, plugs = self.ctx, self.ctx.records, self.plugs
        slots = ctx.fleet_cap - len(partial)
        covered = {t for i in partial for t in records[i]['trips']}
        uncovered = [t for t in self.trips if t not in covered]
        load = self.load(partial)
        residual = lambda k: plugs[k[0]] - load.get(k, 0)  # noqa: E731
        saturated = {k for k in load if residual(k) <= 0}
        energy_gap = ctx.target - sum(records[i]['terminal_energy_kwh'] for i in partial)
        duals = self.resolve_lp()
        if duals is None:
            log['stop'] = 'rmp_lp_not_optimal'
            return []
        positive = [v for v in duals['trip'].values() if v > 1e-9]
        s_trip = max(1.0, sum(positive) / len(positive)) if positive else BUS_COST_KX / max(1, len(self.trips))
        s_plug = max([1e-3, self.net.charge_kw / 60.0 * self.price_max] + list(duals['plug'].values()))
        s_energy = max(self.price_max, duals['energy'])
        # Theorem 1 needs the static M to dominate the dynamic terms (l.1063-1066). M stays at the
        # dive's 1e7 scale: the pricer sums plug surcharges in per-station prefix arrays and asserts
        # its rc to 2e-5, so much larger values risk cancellation. The dynamic side is bounded
        # instead. While Ĵ saturates a minute, the trip and energy β that a single route can collect
        # (each uncovered trip at most once, at most g kWh) total at most BETA_SHARE * M. Every
        # plug-minute β is at most BETA_SHARE * M.
        terms = len(uncovered) + (1 if energy_gap > TOL else 0)
        trip_cap = BETA_SHARE * M_SATURATED / max(1, terms) if saturated else math.inf
        energy_cap = trip_cap / self.net.g
        plug_cap = BETA_SHARE * M_SATURATED
        beta_trip = {t: min(trip_cap, self.beta0 * s_trip) for t in uncovered}
        beta_energy = min(energy_cap, self.beta0 * s_energy) if energy_gap > TOL else 0.0
        beta_plug = {}
        generated, round_columns = [], []
        log.update(slots=slots, uncovered=uncovered, saturated_minutes=len(saturated),
                   energy_gap_kwh=energy_gap, rounds=[])
        for _ in range(self.rounds * slots):
            if time.monotonic() >= deadline:
                log['stop'] = 'time_limit'
                break
            g = self.gamma
            alpha = {t: g * duals['trip'].get(t, 0.0) + beta_trip.get(t, 0.0) for t in self.trips}
            capd = {k: g * lam for k, lam in duals['plug'].items() if k not in saturated}
            for k, b in beta_plug.items():
                if k not in saturated:
                    capd[k] = capd.get(k, 0.0) + b
            for k in saturated:
                capd[k] = M_SATURATED
            tick = time.monotonic()
            batch = self.net.capacity_terminal_batch(
                alpha, {k: v for k, v in capd.items() if v > 1e-12}, terminal_dual=g * duals['energy'] + beta_energy,
                route_dual=g * duals['fleet'], objective='combined-cost', limit=self.batch_size)
            self.stats['pricing_calls'] += 1
            self.stats['pricing_seconds'] += time.monotonic() - tick
            first = None
            for item in batch:
                rec = item['record']
                self.stats['columns_offered'] += 1
                occ = _cap_occ(rec, plugs)
                if any(c > residual(k) for k, c in occ.items()):  # Theorem 1: never in a [REP] solution
                    self.stats['columns_rejected_theorem1'] += 1
                    continue
                idx = self.add_column(rec)
                if idx is None:
                    continue
                generated.append(idx)
                if first is None:
                    first = idx
            if first is None:
                log['stop'] = 'no_admissible_column'
                break
            round_columns.append(first)
            duals = self.resolve_lp() or duals  # Alg. 2 line 13: re-solve RMP-LP for the next round
            # Theorem 2 with slots S = fleet_cap - |Ĵ| and N round columns: the generated columns
            # must, on average, cover each uncovered trip N/S times, use at most residual*N/S of a
            # free plug minute and bring at least energy_gap*N/S kWh.
            n_cols = len(round_columns)
            share = n_cols / slots
            cover = defaultdict(int)
            use = defaultdict(int)
            energy = 0.0
            for i in round_columns:
                for t in records[i]['trips']:
                    cover[t] += 1
                for s, mm, c in records[i]['capacity_occupancy']:
                    use[(s, mm)] += c
                energy += records[i]['terminal_energy_kwh']
            violated = 0
            for t in uncovered:
                if cover[t] < share - TOL:
                    beta_trip[t] = min(trip_cap, beta_trip[t] * ALPHA)
                    violated += 1
                else:
                    beta_trip[t] /= ALPHA
            for k in use:
                if k not in saturated:
                    beta_plug.setdefault(k, min(plug_cap, self.beta0 * s_plug))
            for k in list(beta_plug):
                if use.get(k, 0) > residual(k) * share + TOL:
                    beta_plug[k] = min(plug_cap, beta_plug[k] * ALPHA)
                    violated += 1
                else:
                    beta_plug[k] /= ALPHA
            if energy_gap > TOL:
                if energy < energy_gap * share - TOL:
                    beta_energy = min(energy_cap, beta_energy * ALPHA)
                    violated += 1
                else:
                    beta_energy /= ALPHA
            log['rounds'].append(dict(column=first, trips=records[first]['trips'], batch=len(batch),
                                      violated_inequalities=violated))
            if not violated:  # Alg. 2 lines 15-16
                log['stop'] = 'theorem2_satisfied'
                break
        else:
            log['stop'] = 'round_limit'
        return generated

    # ---- LNS -------------------------------------------------------------------------------------
    def rep(self, partial, incumbent, repair_columns, deadline):
        self.pool.sync()  # repair columns must be in pool.incidence before the Theorem-1 filter
        load = self.load(partial)
        forbidden = set()
        for k, used in load.items():
            res = self.plugs[k[0]] - used
            for i, c in self.pool.incidence.get(k, ()):
                if c > res:
                    forbidden.add(i)  # Theorem 1 static property
        if self.rep_columns == 'repair':  # paper: [REP] over J^R only
            allowed = set(partial) | set(repair_columns)
            forbidden |= {i for i in range(len(self.ctx.records)) if i not in allowed}
        tick = time.monotonic()
        sel = self.pool.solve(fixed=partial, forbidden=forbidden, start=set(incumbent),
                              time_limit=min(self.rep_seconds, deadline - time.monotonic()))
        self.stats['rep_solves'] += 1
        self.stats['rep_seconds'] += time.monotonic() - tick
        return sel

    def run(self, seconds, start=None, out=None):
        started = time.monotonic()
        state = dict(best=None, best_status=None, initial=None, local_optimum=False, neighbourhoods=0,
                     improvements=0)
        history = []
        error = None
        try:
            self._search(started + seconds, start, out, state, history)
        except Exception:  # noqa: BLE001  heuristic: keep the best-so-far and let the driver's pool MIP run
            error = traceback.format_exc()
        best, best_status = state['best'], state['best_status']
        summary = dict(
            label='HEURISTIC (IPColGen adaptation); does not affect the LP certificate',
            seconds=time.monotonic() - started, budget_seconds=seconds, initial=state['initial'],
            neighbourhoods=state['neighbourhoods'], improvements=state['improvements'],
            local_optimum=state['local_optimum'], gamma=self.gamma, beta0=self.beta0, rounds=self.rounds,
            rep_columns=self.rep_columns, columns_after=len(self.ctx.records), **self.stats)
        if error is not None:
            summary['error'] = error
        if best is not None:
            summary['final'] = {k: best_status[k] for k in
                                ('violation', 'cost', 'charging_cost', 'buses', 'feasible', 'uncovered',
                                 'energy_short_kwh')}
            summary['final']['overbooked_minutes'] = len(best_status['overbooked'])
        self.pool.dispose()
        return dict(summary=summary, incumbent=best if best_status and best_status['feasible'] else None,
                    history=history)

    def _search(self, deadline, start, out, state, history):
        started = time.monotonic()
        best, best_status, origin = None, None, None
        candidates = []
        if start:
            candidates.append(('dive', sorted(start)))
        sel = self.pool.solve(time_limit=min(max(self.rep_seconds, 0.25 * (deadline - started)),
                                             deadline - time.monotonic()),
                              start=set(start or ()))
        if sel is not None:
            candidates.append(('pool_mip', sel))
        for name, indices in candidates:
            st = self.status(indices)
            if _better(st, best_status):
                best, best_status, origin = indices, st, name
        state.update(best=best, best_status=best_status)
        if best is not None:
            state['initial'] = dict(origin=origin, **{k: best_status[k]
                                                      for k in ('violation', 'cost', 'buses', 'feasible')})
        while best is not None and time.monotonic() < deadline:
            improved = False
            tried = set()
            for destroy in self.neighbourhoods(best):
                if time.monotonic() >= deadline:
                    break
                destroy = self.make_feasible_partial(best, destroy)
                partial = sorted(i for i in best if i not in destroy)
                if tuple(partial) in tried:
                    continue
                tried.add(tuple(partial))
                state['neighbourhoods'] += 1
                log = dict(step=state['neighbourhoods'], destroyed=sorted(destroy), partial=partial,
                           elapsed_s=time.monotonic() - started)
                history.append(log)
                repair_columns = self.repair_pricing(partial, deadline, log)
                if time.monotonic() >= deadline:
                    break
                sel = self.rep(partial, best, repair_columns, deadline)
                st = self.status(sel) if sel is not None else None
                log.update(repair_columns=len(repair_columns), rep_selection=sel,
                           rep_violation=st['violation'] if st else None, rep_cost=st['cost'] if st else None)
                if st is not None and _better(st, best_status):
                    log['accepted'] = True
                    best, best_status, improved = sel, st, True
                    state.update(best=best, best_status=best_status, improvements=state['improvements'] + 1)
                if out is not None:
                    _save(Path(out) / 'integer_pricing_log.json', history)
                if improved:
                    break  # Alg. 2 lines 20-24: new partial solutions from the new incumbent
            if not improved:
                state['local_optimum'] = time.monotonic() < deadline
                break


def _save(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, default=str))
    os.replace(tmp, path)


def integer_pricing(ctx, seconds, *, start=None, gamma=0.9, beta0=0.5, rounds=3, batch_size=10,
                    rep_seconds=10.0, rep_columns='pool', max_per_size=10, seed=0):
    """Run the IPColGen-style LNS for `seconds`; returns {'summary', 'incumbent', 'history'}.

    `incumbent` is a sorted list of pool indices of a plug-feasible selection (or None).
    """
    if rep_columns not in {'pool', 'repair'}:
        raise ValueError('rep_columns must be pool or repair')
    threads = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    pricer = IntegerPricer(ctx, gamma=gamma, beta0=beta0, rounds=rounds, batch_size=batch_size,
                           rep_seconds=rep_seconds, rep_columns=rep_columns, max_per_size=max_per_size,
                           seed=seed, threads=threads)
    result = pricer.run(seconds, start=start, out=ctx.out)
    if ctx.out is not None:
        out = Path(ctx.out)
        _save(out / 'integer_pricing.json', result['summary'])
        _save(out / 'integer_pricing_log.json', result['history'])  # final state, also after an error
        if result['incumbent'] is not None:
            _save(out / 'integer_pricing_routes.json', [ctx.records[i] for i in result['incumbent']])
    return result
