"""Diving strategies for the plug-capacity column generation (run_capacity_terminal_cg).

All dives here are PRIMAL HEURISTICS.  They only produce an integer, plug-feasible selection that is
handed to the pool MIP as a start; they never touch the CG lower bound / certificate, which is
computed and saved before any dive starts.

Modes (``--dive-mode``):

``simple``  the GERAD / de Vos dive that lived inline in run_capacity_terminal_cg.py at 40c531a1,
            adapted here (de Vos, van Lieshout & Dollevoet TS 2024 §4.2.4.2): fix every
            column with LP value >= theta (at least the largest), block plug minutes saturated by
            fixed columns, re-run CG, repeat. No backtracking. Integral selections pass a binary
            and serialized-selection master-constraint acceptance gate.
``lds``     Sadykov et al. (IJOC 2019) §5.2 "diving with limited discrepancy search": the same
            theta rounding rule, but a dive node that ends infeasible (big-M artificials left after
            CG, LP not optimal) or with no fixable column is backtracked: the node's state is
            restored exactly, the columns of the failed branch go to a tabu list inherited by the
            sibling subtree, and the next branch is tried, up to ``max_discrepancy`` backtracks on a
            root-to-leaf path and only at depth <= ``max_depth``.
``strong``  Sadykov et al. §5.3 strong diving (as used by Parmentier, Martinelli & Vidal TS 2023
            §4.4): at each node up to ``candidates`` columns (largest LP values, plug-compatible) are
            tentatively fixed one at a time, the restricted LP is re-solved (optionally with a short
            CG), and the candidate with the smallest resulting LP objective is fixed; the other
            candidates are the LDS siblings.  ``strong_depth`` > 0 limits strong evaluation to the
            first nodes (Parmentier) and falls back to the theta rule below.
``ricard``  Ricard, Desaulniers, Lodi & Rousseau §3.2: branch on the total number of vehicles first
            (when the LP route weight is fractional, fix the fleet to ceil(weight) by turning the
            fleet row into an equality; LDS siblings are ceil+1 .. fleet_cap), then fix up to 3
            schedules with value >= 0.99, otherwise the schedule with the largest fractional value.

Optional for the non-simple modes: diving with restarts (Sadykov §5.4: re-fix a random
``fix_ratio`` share of the incumbent and pure-dive again, ``restarts`` times), full LDS exploration
with incumbent pruning (``explore``), and a Charnes (1952) right-hand-side perturbation of the
covering rows during the dive (Ricard §3.3; rows ``>= 1`` become ``>= 1 - eps*u_t``, which keeps every
integer cover feasible and is undone after the dive).

What is restored on backtrack: variable lower bounds of fixed columns, the blocked-minute surcharge
map, the fleet row sense/rhs, and the upper bounds of the big-M artificials (cg_loop toggles them).
Columns and plug rows generated inside an abandoned subtree are valid for the full master LP and are
kept (the column pool G of Sadykov §5.1 is never shrunk either).
"""
import math
import random
import time
from collections import defaultdict

MODES = ('simple', 'lds', 'strong', 'ricard')
INT_TOL = 1e-6
ART_TOL = 1e-7
BLOCK_SURCHARGE = 1e7  # prohibitive pricing surcharge on saturated plug minutes (same as the simple dive)

DEFAULT_OPTIONS = dict(max_discrepancy=2, max_depth=0, candidates=3, strong_cg_seconds=0.0, strong_depth=0,
                       restarts=0, fix_ratio=0.5, perturb=0.0, explore=False, seed=0,
                       ricard_threshold=0.99, ricard_max_fix=3)


TRIP_KEY = '__trip__'  # pseudo-resource: in partition (exactly-once) mode every trip has capacity 1


class DiveContext:
    """Handles on the driver's master state (the objects are shared, not copied)."""

    def __init__(self, *, m, variables, records, artificial, plugs, fleet_row, fleet_cap, trip_rows, target,
                 cg_loop, history, out, started, save, partition=False):
        self.m, self.variables, self.records, self.artificial = m, variables, records, artificial
        self.plugs, self.fleet_row, self.fleet_cap, self.trip_rows = plugs, fleet_row, fleet_cap, trip_rows
        self.target, self.cg_loop, self.history = target, cg_loop, history
        self.out, self.started, self.save = out, started, save
        # Fixing must keep the fixed set feasible: plug minutes always, and in partition mode also
        # trip disjointness (two fixed columns sharing a trip would violate an '= 1' row).
        self.partition = bool(partition)
        self.limits = dict(plugs)
        if self.partition:
            self.limits[TRIP_KEY] = 1

    def occ(self, i):
        """Resource use of column i checked by the dive: plug minutes (+ trips in partition mode)."""
        occ = self.records[i]['capacity_occupancy']
        if self.partition:
            occ = list(occ) + [[TRIP_KEY, t, 1] for t in self.records[i]['trips']]
        return occ

    def blocked_from(self, load, surcharge):
        """Plug minutes saturated by the fixed columns (pricing surcharge map; trips never included)."""
        return {k: surcharge for k, v in load.items() if k[0] != TRIP_KEY and v >= self.plugs[k[0]]}


def run_dive(ctx, summary, *, mode='simple', seconds, theta=0.7, options=None, resume=None):
    """Run the dive selected by ``mode``; returns the set of selected column indices or None."""
    if mode == 'simple':
        return simple_dive(ctx, summary, seconds=seconds, theta=theta, resume=resume)
    if resume is not None:
        raise ValueError('dive resume is implemented for the simple dive only')
    if mode not in MODES:
        raise ValueError(f'unknown dive mode {mode!r}; expected one of {MODES}')
    opts = dict(DEFAULT_OPTIONS)
    opts.update(options or {})
    unknown = set(opts) - set(DEFAULT_OPTIONS)
    if unknown:
        raise ValueError(f'unknown dive options {sorted(unknown)}')
    return Diver(ctx, mode=mode, seconds=seconds, theta=theta, **opts).run(summary)


def route_key(record):
    """Master identity of a column (same fields as the driver's duplicate check, ordered trips)."""
    return (tuple(record['trips']), record['terminal_energy_kwh'], record['cost'],
            tuple(tuple(x) for x in sorted(record.get('capacity_occupancy') or [])))


def simple_dive(ctx, summary, *, seconds, theta, resume=None):
    """Theta dive with fail-closed acceptance of the serialized binary selection.

    Checkpoint: after every fixing step the fixed routes are written to ``dive_fixed.json``. ``resume`` (that
    file from a preempted attempt) re-fixes those routes before the first step; each must already be a column
    (seeded from the preempted attempt's pool). Identity is the master key, else the cheapest column with the
    same ordered trips; unmatched routes are recorded and skipped.
    """
    import gurobipy as gp
    m, variables, records, artificial = ctx.m, ctx.variables, ctx.records, ctx.artificial
    plugs, fleet_cap, cg_loop, out, started, save = (ctx.limits, ctx.fleet_cap, ctx.cg_loop, ctx.out,
                                                     ctx.started, ctx.save)
    dive_seconds, dive_theta = seconds, theta
    dive_start = None
    # GERAD / de Vos dive: fix the columns the LP is (nearly) sure about, keep pricing around
    # them, block plug minutes the fixed columns saturate, repeat until the LP is integral.
    dive_tick = time.monotonic()
    dive_deadline = dive_tick + dive_seconds
    fixed, blocked, dive_log = set(), {}, []
    dive_state = 'time_limit'
    acceptance_problems = []
    resume_report = None
    if resume is not None:
        by_key, by_trips = {}, {}
        for i, r in enumerate(records):
            by_key.setdefault(route_key(r), i)
            j = by_trips.get(tuple(r['trips']))
            if j is None or r['cost'] < records[j]['cost']:
                by_trips[tuple(r['trips'])] = i
        exact = fallback = 0
        unmatched = []
        for r in resume:
            i = by_key.get(route_key(r))
            if i is not None:
                exact += 1
            else:
                i = by_trips.get(tuple(r['trips']))
                if i is None:
                    unmatched.append(r['trips'])
                    continue
                fallback += 1
            fixed.add(i)
        load = defaultdict(int)
        for i in fixed:
            variables[i].LB = 1.0
            for st, mm, c in ctx.occ(i):
                load[(st, mm)] += c
        overloaded = sorted(f'{st}:{mm}' for (st, mm), v in load.items() if plugs.get(st) is not None and v > plugs[st])
        resume_report = dict(routes=len(resume), exact=exact, same_trips_cheapest=fallback, unmatched=unmatched,
                             overloaded_minutes=overloaded)
        if overloaded:
            # cannot happen for a checkpoint of this physics; fail closed rather than dive on an infeasible set
            for i in fixed:
                variables[i].LB = 0.0
            fixed = set()
            resume_report['discarded'] = True
        else:
            blocked = ctx.blocked_from(load, 1e7)
            node_stop, _ = cg_loop(dive_deadline, blocked, 0.0)
            dive_log.append(dict(fixed=len(fixed), resumed=True, blocked_minutes=len(blocked), node_stop=node_stop,
                                 rmp_objective=m.ObjVal if m.Status == gp.GRB.OPTIMAL else None,
                                 columns=len(records), elapsed_s=time.monotonic() - started,
                                 dive_s=time.monotonic() - dive_tick))
            save(out / 'dive.json', dive_log)
    while time.monotonic() < dive_deadline:
        # Flush pending rows/columns/bounds before reading status: an old optimal primal is
        # not evidence for the updated model. Do not solve beyond the dive budget here.
        m.update()
        if m.Status != gp.GRB.OPTIMAL:
            dive_state = 'lp_not_optimal'
            break
        try:
            xs = [v.X for v in variables]
            arts = [v.X for v in artificial]
        except (gp.GurobiError, AttributeError):
            dive_state = 'lp_primal_unavailable'
            break
        if any(not math.isfinite(x) or x < -INT_TOL or x > 1 + INT_TOL for x in xs):
            dive_state = 'nonbinary_domain'
            break
        if any(not math.isfinite(x) or x < -ART_TOL for x in arts):
            dive_state = 'invalid_artificial_primal'
            break
        art = sum(arts)
        frac = sorted(((x, i) for i, x in enumerate(xs)
                       if i not in fixed and abs(x) > INT_TOL and abs(x - 1) > INT_TOL), reverse=True)
        if not frac:
            if art > ART_TOL:
                dive_state = 'infeasible_artificials'
            else:
                selected = [i for i, x in enumerate(xs) if abs(x - 1) <= INT_TOL]
                try:
                    acceptance_problems = audit_selection(ctx, selected, values=xs)
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    acceptance_problems = [f'invalid serialized selection: {error}']
                if not fixed.issubset(selected):
                    acceptance_problems.append('fixed routes absent from binary selection')
                dive_state = 'selection_audit_failed' if acceptance_problems else 'integral'
            break
        load = defaultdict(int)
        for i in fixed:
            for st, mm, c in ctx.occ(i):
                load[(st, mm)] += c
        chosen = []
        for x, i in frac:
            if chosen and x < dive_theta:
                break
            if len(fixed) + len(chosen) + 1 > fleet_cap:
                break
            occ = ctx.occ(i)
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
        blocked = ctx.blocked_from(load, 1e7)
        node_stop, _ = cg_loop(dive_deadline, blocked, 0.0)
        dive_log.append(dict(fixed=len(fixed), newly_fixed=[float(xs[i]) for i in chosen],
                             blocked_minutes=len(blocked), node_stop=node_stop,
                             rmp_objective=m.ObjVal if m.Status == gp.GRB.OPTIMAL else None,
                             columns=len(records), elapsed_s=time.monotonic() - started,
                             dive_s=time.monotonic() - dive_tick))
        save(out / 'dive.json', dive_log)
        save(out / 'dive_fixed.json', [records[i] for i in sorted(fixed)])  # checkpoint for a requeued attempt
    dive_selected = selected if dive_state == 'integral' else []
    summary['dive'] = dict(state=dive_state, steps=len(dive_log), fixed=len(fixed),
                           rmp_objective=m.ObjVal if m.Status == gp.GRB.OPTIMAL else None,
                           columns_after_dive=len(records), theta=dive_theta, seconds=time.monotonic() - dive_tick)
    if resume_report is not None:
        summary['dive']['resume'] = resume_report
    if acceptance_problems:
        summary['dive']['audit'] = acceptance_problems
    if dive_state == 'integral':
        # The exact selection saved/transferred above passed the independent acceptance gate.
        from config import BUS_COST_KX
        sel = [records[i] for i in dive_selected]
        summary['dive'].update(buses=len(sel), charging_cost=sum(r['cost'] - BUS_COST_KX for r in sel))
        dive_start = set(dive_selected)
        save(out / 'dive_selected_routes.json', sel)
    for i in fixed:
        variables[i].LB = 0.0
    m.update()  # publish released bounds for subsequent pool MIP / heuristic hooks
    save(out / 'summary.json', summary)
    return dive_start


def audit_selection(ctx, selected, *, values=None):
    """Serialized-selection master check; route physics is replayed upstream, not certified here."""
    problems = []
    if len(set(selected)) != len(selected) or any(i < 0 or i >= len(ctx.records) for i in selected):
        return ['invalid selected route indices']
    if values is not None:
        if len(values) != len(ctx.records):
            return ['primal/record count mismatch']
        bad = [i for i, x in enumerate(values) if not math.isfinite(x)
               or min(abs(x), abs(x - 1)) > INT_TOL]
        expected = {i for i, x in enumerate(values) if abs(x - 1) <= INT_TOL}
        if bad or expected != set(selected):
            problems.append(f'nonbinary selection/primal {bad[:5]}')
    records = [ctx.records[i] for i in selected]
    covered = {t for r in records for t in r['trips']}
    if covered - set(ctx.trip_rows):
        problems.append('unknown trips in selection')
    missing = [t for t in ctx.trip_rows if t not in covered]
    load = defaultdict(int)
    for r in records:
        # Recompute every occupied minute from the serialized charge windows, not the lazy
        # master rows or cached coefficients. Synthetic fixed-pool records have no windows.
        if 'expanded_grid_charging_stops' in r or 'charging_stops' in r:
            from capacity_event_pricer import record_occupancy
            stops = r.get('expanded_grid_charging_stops') or r.get('charging_stops') or {}
            keys = ('stations', 'cst', 'cet')
            if any(k not in stops for k in keys) or len({len(stops[k]) for k in keys}) != 1:
                problems.append('malformed serialized charging windows')
                continue
            if any(not math.isfinite(float(a)) or not math.isfinite(float(b)) or b < a
                   for a, b in zip(stops['cst'], stops['cet'])):
                problems.append('invalid serialized charging times')
                continue
            occ = record_occupancy(r)
        else:
            occ = {(st, mm): c for st, mm, c in r['capacity_occupancy']}
        for (st, mm), c in occ.items():
            load[(st, mm)] += c
    over = {f'{st}:{mm}': v for (st, mm), v in load.items()
            if ctx.plugs.get(st) is not None and v > ctx.plugs[st]}
    energies = [r['terminal_energy_kwh'] for r in records]
    energy = sum(energies)
    if not all(math.isfinite(e) for e in energies):
        problems.append('nonfinite return energy')
    if missing:
        problems.append(f'uncovered trips {missing[:5]}')
    if ctx.partition:
        visits = defaultdict(int)
        for r in records:
            for t in r['trips']:
                visits[t] += 1
        twice = sorted(t for t, n in visits.items() if n > 1)
        if twice:
            problems.append(f'trips covered more than once {twice[:5]}')
    if len(records) > ctx.fleet_cap:
        problems.append(f'fleet {len(records)} > {ctx.fleet_cap}')
    if energy < ctx.target - 1e-6:
        problems.append(f'return energy {energy} < {ctx.target}')
    if over:
        problems.append(f'plug violations {dict(list(over.items())[:5])}')
    return problems


class _Stop(Exception):
    pass


class Diver:
    """Depth-first dive with limited discrepancy backtracking (Sadykov et al. 2019, Tables 1-4)."""

    def __init__(self, ctx, *, mode, seconds, theta, max_discrepancy, max_depth, candidates, strong_cg_seconds,
                 strong_depth, restarts, fix_ratio, perturb, explore, seed, ricard_threshold, ricard_max_fix):
        self.ctx, self.mode, self.theta = ctx, mode, theta
        self.max_disc = max(0, int(max_discrepancy))
        self.max_depth = int(max_depth) if max_depth and max_depth > 0 else math.inf
        self.candidates = max(1, int(candidates))
        self.strong_cg_seconds = float(strong_cg_seconds)
        self.strong_depth = int(strong_depth) if strong_depth and strong_depth > 0 else math.inf
        self.restarts, self.fix_ratio, self.perturb = int(restarts), float(fix_ratio), float(perturb)
        self.explore = bool(explore)
        self.rng = random.Random(seed)
        self.ricard_threshold, self.ricard_max_fix = float(ricard_threshold), int(ricard_max_fix)
        self.deadline = time.monotonic() + seconds
        self.fixed, self.blocked, self.fleet_fixed = set(), {}, None
        self.log, self.nodes, self.backtracks, self.strong_evaluations = [], 0, 0, 0
        self.incumbent, self.incumbent_cost, self.incumbent_found_at = None, math.inf, None
        self.improvements, self.restarts_done, self.last_failure = 0, 0, None
        self.max_depth_reached = 0

    # ---------------------------------------------------------------- state
    def snapshot(self):
        fr = self.ctx.fleet_row
        return dict(fixed=frozenset(self.fixed), blocked=dict(self.blocked), fleet_fixed=self.fleet_fixed,
                    fleet=(fr.Sense, fr.RHS), art_ub=[v.UB for v in self.ctx.artificial])

    def restore(self, snap):
        for i in self.fixed - snap['fixed']:
            self.ctx.variables[i].LB = 0.0
        for i in snap['fixed']:
            self.ctx.variables[i].LB = 1.0
        self.fixed = set(snap['fixed'])
        self.blocked = dict(snap['blocked'])
        self.fleet_fixed = snap['fleet_fixed']
        self.ctx.fleet_row.Sense, self.ctx.fleet_row.RHS = snap['fleet']
        for v, ub in zip(self.ctx.artificial, snap['art_ub']):
            v.UB = ub
        self.ctx.m.update()

    def load(self, columns):
        load = defaultdict(int)
        for i in columns:
            for st, mm, c in self.ctx.occ(i):
                load[(st, mm)] += c
        return load

    def apply(self, decision):
        kind, value = decision
        if kind == 'fleet':
            self.ctx.fleet_row.Sense, self.ctx.fleet_row.RHS = '=', float(value)
            self.fleet_fixed = value
        else:
            for i in value:
                self.ctx.variables[i].LB = 1.0
                self.fixed.add(i)
            self.blocked = self.ctx.blocked_from(self.load(self.fixed), BLOCK_SURCHARGE)
        self.ctx.m.update()

    # ---------------------------------------------------------------- LP reading
    def lp_state(self):
        """('integral'|'fractional'|'infeasible_artificials'|'lp_not_optimal', xs, frac, objective)."""
        import gurobipy as gp
        m = self.ctx.m
        if m.Status != gp.GRB.OPTIMAL:
            return 'lp_not_optimal', None, None, None
        xs = [v.X for v in self.ctx.variables]
        if sum(v.X for v in self.ctx.artificial) > ART_TOL:
            return 'infeasible_artificials', xs, None, m.ObjVal
        # binary master: anything not within tolerance of 0 or 1 is a rounding candidate (x > 1 included)
        frac = sorted(((x, i) for i, x in enumerate(xs)
                       if i not in self.fixed and INT_TOL < x and abs(x - 1.0) > INT_TOL), reverse=True)
        nonbinary_fixed = [i for i in self.fixed if abs(xs[i] - 1.0) > INT_TOL]
        if not frac and not nonbinary_fixed:
            return 'integral', xs, frac, m.ObjVal
        return 'fractional', xs, frac, m.ObjVal

    def fleet_bound(self):
        return self.fleet_fixed if self.fleet_fixed is not None else self.ctx.fleet_cap

    def compatible(self, frac, tabu):
        """Fractional columns in LP order that are not tabu and fit the fixed plug load."""
        load = self.load(self.fixed)
        plugs = self.ctx.limits
        out = []
        for x, i in frac:
            if i in tabu:
                continue
            if any(load[(st, mm)] + c > plugs[st] for st, mm, c in self.ctx.occ(i)):
                continue
            out.append((x, i))
        return out

    def greedy_fix(self, frac, tabu, *, threshold, max_fix=None, first_free=True):
        """de Vos rule: take columns in LP order while x >= threshold (the first one regardless when
        first_free), skipping plug conflicts with already fixed + chosen columns, within the fleet bound."""
        load = self.load(self.fixed)
        plugs = self.ctx.limits
        chosen = []
        for x, i in frac:
            if i in tabu:
                continue
            if (chosen or not first_free) and x < threshold:
                break
            if len(self.fixed) + len(chosen) + 1 > self.fleet_bound():
                break
            if max_fix is not None and len(chosen) >= max_fix:
                break
            occ = self.ctx.occ(i)
            if any(load[(st, mm)] + c > plugs[st] for st, mm, c in occ):
                continue
            chosen.append(i)
            for st, mm, c in occ:
                load[(st, mm)] += c
        return chosen

    # ---------------------------------------------------------------- choosers
    def choose(self, node, tabu):
        xs, frac, depth = node['xs'], node['frac'], node['depth']
        if self.mode == 'ricard' and self.fleet_fixed is None:
            weight = sum(xs)
            if abs(weight - round(weight)) > INT_TOL:
                for k in range(math.ceil(weight - INT_TOL), self.ctx.fleet_cap + 1):
                    if ('fleet', k) not in tabu and k >= len(self.fixed):
                        return ('fleet', k)
                return None
        if self.mode == 'strong' and depth <= self.strong_depth:
            if 'ranked' not in node:
                node['ranked'] = self.strong_rank(node, tabu)
            for score, i in node['ranked']:
                if i not in tabu:
                    return ('fix', (i,))
            return None
        if node.get('single'):
            # a multi-column fixing failed at this node: fall back to Sadykov's one-column rounding
            chosen = self.greedy_fix(frac, tabu, threshold=math.inf, max_fix=1)
        elif self.mode == 'ricard':
            chosen = self.greedy_fix(frac, tabu, threshold=self.ricard_threshold, max_fix=self.ricard_max_fix,
                                     first_free=False)
            if not chosen:
                chosen = self.greedy_fix(frac, tabu, threshold=math.inf, max_fix=1)
        else:  # lds, and strong beyond strong_depth: de Vos theta rule (theta > 1 = Sadykov single column)
            chosen = self.greedy_fix(frac, tabu, threshold=self.theta)
        return ('fix', tuple(chosen)) if chosen else None

    def strong_rank(self, node, tabu):
        """Tentatively fix each of the best ``candidates`` columns, re-solve, score by LP objective."""
        import gurobipy as gp
        m = self.ctx.m
        cands = [i for _x, i in self.compatible(node['frac'], tabu)
                 if len(self.fixed) + 1 <= self.fleet_bound()][:self.candidates]
        scored = []
        for i in cands:
            if time.monotonic() >= self.deadline:
                raise _Stop()
            snap = self.snapshot()
            tick, h0 = time.monotonic(), len(self.ctx.history)
            self.apply(('fix', (i,)))
            if self.strong_cg_seconds > 0:
                stop, _ = self.ctx.cg_loop(min(self.deadline, time.monotonic() + self.strong_cg_seconds),
                                           self.blocked, 0.0)
            else:
                m.Params.TimeLimit = max(1e-3, self.deadline - time.monotonic())
                m.optimize()
                stop = 'lp_only'
            ok = (m.Status == gp.GRB.OPTIMAL and sum(v.X for v in self.ctx.artificial) <= ART_TOL)
            score = m.ObjVal if ok else math.inf
            self.strong_evaluations += 1
            self.record_log(kind='strong_eval', depth=node['depth'], decision=('fix', (i,)), stop=stop,
                            objective=score if ok else None, tick=tick, h0=h0, x=float(node['xs'][i]))
            self.restore(snap)
            scored.append((score, i))
        scored.sort(key=lambda s: (s[0], -node['xs'][s[1]]))
        return scored

    # ---------------------------------------------------------------- search
    def record_log(self, *, kind, depth, decision, stop, objective, tick, h0, **extra):
        iters = sum(1 for h in self.ctx.history[h0:] if 'min_reduced_cost' in h)
        entry = dict(kind=kind, depth=depth, decision=[decision[0], list(decision[1])
                                                       if isinstance(decision[1], tuple) else decision[1]],
                     node_stop=stop, rmp_objective=objective, cg_iterations=iters,
                     seconds=time.monotonic() - tick, fixed=len(self.fixed), blocked_minutes=len(self.blocked),
                     fleet_fixed=self.fleet_fixed, columns=len(self.ctx.records),
                     elapsed_s=time.monotonic() - self.ctx.started, **extra)
        self.log.append(entry)
        self.ctx.save(self.ctx.out / 'dive.json', self.log)
        return entry

    def try_incumbent(self, xs, depth):
        selected = [i for i, x in enumerate(xs) if x > 0.5]
        problems = audit_selection(self.ctx, selected)
        if problems:
            self.last_failure = 'leaf_audit_failed: ' + '; '.join(problems)
            return False
        cost = sum(self.ctx.records[i]['cost'] for i in selected)
        if cost < self.incumbent_cost - 1e-9:
            if self.incumbent is not None:
                self.improvements += 1
            self.incumbent, self.incumbent_cost = list(selected), cost
            self.incumbent_found_at = dict(node=self.nodes, depth=depth, backtracks=self.backtracks,
                                           elapsed_s=time.monotonic() - self.ctx.started)
        return True

    def node(self, depth, tabu, disc):
        """Recursive LDS node (Sadykov Table 2 / Table 3).  Returns True when the search must stop."""
        import gurobipy as gp
        self.nodes += 1
        self.max_depth_reached = max(self.max_depth_reached, depth)
        state, xs, frac, objective = self.lp_state()
        if state == 'integral':
            found = self.try_incumbent(xs, depth)
            return found and not self.explore
        if state != 'fractional':
            self.last_failure = state
            return False
        if self.incumbent is not None and objective >= self.incumbent_cost - 1e-6:
            self.last_failure = 'pruned_by_incumbent'
            return False
        if time.monotonic() >= self.deadline:
            raise _Stop()
        info = dict(xs=xs, frac=frac, depth=depth)
        while True:
            decision = self.choose(info, tabu)
            if decision is None:
                self.last_failure = 'no_fixable_column'
                return False
            snap = self.snapshot()
            tick, h0 = time.monotonic(), len(self.ctx.history)
            self.apply(decision)
            stop, certified = self.ctx.cg_loop(self.deadline, self.blocked, 0.0)
            obj = self.ctx.m.ObjVal if self.ctx.m.Status == gp.GRB.OPTIMAL else None
            self.record_log(kind='node', depth=depth + 1, decision=decision, stop=stop, objective=obj,
                            tick=tick, h0=h0, certified=certified, discrepancies=disc,
                            newly_fixed=[float(xs[i]) for i in decision[1]] if decision[0] == 'fix' else [])
            if self.node(depth + 1, tabu, disc):
                return True
            self.restore(snap)
            if time.monotonic() >= self.deadline:
                raise _Stop()
            if disc + 1 > self.max_disc or depth > self.max_depth:
                return False
            disc += 1
            self.backtracks += 1
            if decision[0] == 'fix' and len(decision[1]) > 1 and not info.get('single'):
                # failed multi-column (theta / >=0.99) fixing: the discrepancy is to retry this node
                # with one column at a time; nothing becomes tabu yet
                info['single'] = True
            else:
                keys = [('fleet', decision[1])] if decision[0] == 'fleet' else list(decision[1])
                tabu = tabu | frozenset(keys)
            self.log.append(dict(kind='backtrack', depth=depth, single=bool(info.get('single')),
                                 tabu=[list(k) if isinstance(k, tuple) else k for k in sorted(tabu, key=str)],
                                 discrepancies=disc, reason=self.last_failure,
                                 elapsed_s=time.monotonic() - self.ctx.started))
            self.ctx.save(self.ctx.out / 'dive.json', self.log)

    def run(self, summary):
        import gurobipy as gp
        ctx = self.ctx
        tick = time.monotonic()
        h_start = len(ctx.history)
        root = self.snapshot()
        trip_rhs = {t: r.RHS for t, r in ctx.trip_rows.items()}
        root_state, _xs, _frac, root_obj = self.lp_state()
        state = 'time_limit'
        try:
            if self.perturb > 0:
                for t, r in ctx.trip_rows.items():
                    r.RHS = trip_rhs[t] - self.perturb * self.rng.uniform(0.5, 1.0)
                ctx.m.update()
                ctx.cg_loop(self.deadline, self.blocked, 0.0)
            self.node(1, frozenset(), 0)
            state = 'integral' if self.incumbent is not None else (self.last_failure or 'no_solution')
            self.restore(root)
            for _ in range(self.restarts if self.incumbent is not None else 0):
                if time.monotonic() >= self.deadline:
                    break
                keep = self.rng.sample(sorted(self.incumbent), math.ceil(self.fix_ratio * len(self.incumbent)))
                self.restarts_done += 1
                h0, tick_r = len(ctx.history), time.monotonic()
                self.apply(('fix', tuple(sorted(keep))))
                stop, _ = ctx.cg_loop(self.deadline, self.blocked, 0.0)
                self.record_log(kind='restart', depth=1, decision=('fix', tuple(sorted(keep))), stop=stop,
                                objective=ctx.m.ObjVal if ctx.m.Status == gp.GRB.OPTIMAL else None,
                                tick=tick_r, h0=h0)
                saved_disc, self.max_disc = self.max_disc, 0  # Table 4 step 2.4: PURE DIVING
                try:
                    self.node(2, frozenset(), 0)
                finally:
                    self.max_disc = saved_disc
                    self.restore(root)
        except _Stop:
            state = 'integral' if self.incumbent is not None else 'time_limit'
        finally:
            self.restore(root)
            for t, r in ctx.trip_rows.items():
                r.RHS = trip_rhs[t]
            ctx.m.update()
        dive = dict(state=state, mode=self.mode, steps=sum(1 for e in self.log if e['kind'] == 'node'),
                    nodes=self.nodes, backtracks=self.backtracks, strong_evaluations=self.strong_evaluations,
                    restarts=self.restarts_done, improvements=self.improvements,
                    max_depth_reached=self.max_depth_reached, root_lp_state=root_state,
                    root_rmp_objective=root_obj, columns_after_dive=len(ctx.records), theta=self.theta,
                    seconds=time.monotonic() - tick, last_failure=self.last_failure,
                    cg_iterations=sum(e.get('cg_iterations', 0) for e in self.log),
                    settings=dict(max_discrepancy=self.max_disc,
                                  max_depth=None if self.max_depth == math.inf else self.max_depth,
                                  candidates=self.candidates, strong_cg_seconds=self.strong_cg_seconds,
                                  strong_depth=None if self.strong_depth == math.inf else self.strong_depth,
                                  restarts=self.restarts, fix_ratio=self.fix_ratio, perturb=self.perturb,
                                  explore=self.explore),
                    heuristic=True)
        summary['dive'] = dive
        selected = None
        if self.incumbent is not None:
            from config import BUS_COST_KX
            sel = [ctx.records[i] for i in self.incumbent]
            dive.update(buses=len(sel), charging_cost=sum(r['cost'] - BUS_COST_KX for r in sel),
                        rmp_objective=self.incumbent_cost, found_at=self.incumbent_found_at,
                        audit=audit_selection(ctx, self.incumbent))
            selected = set(self.incumbent)
            ctx.save(ctx.out / 'dive_selected_routes.json', sel)
        # CG rows appended inside the dive price a node LP (fixings, blocked surcharges, equality fleet
        # row, perturbed rhs): their lagrangian_bound is not a bound of the master LP.  Tag them.
        for h in ctx.history[h_start:]:
            h['in_dive'] = True
        if len(ctx.history) > h_start:
            ctx.save(ctx.out / 'iterations.json', ctx.history)
        ctx.save(ctx.out / 'dive.json', self.log)
        ctx.save(ctx.out / 'summary.json', summary)
        return selected
