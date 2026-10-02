"""Exact charger-capacity pricing on the packed event graph.

The packed (lazy) event graph keeps ONE arc per (source node, target node): the cheapest of all
ways to get there (direct deadhead, or charging at any reachable station).  Capacity duals make a
charging alternative's cost depend on which station-minutes its window occupies, so the packed
"cheapest transition" must be refreshed each pricing call.  This module keeps, for every packed
arc, the alternatives that charge at a CAPACITATED station and could ever win (strictly cheaper
than the best alternative that capacity duals can never touch), and per call

  1. finds alternatives whose dwell window [arrival, latest] meets a minute with a nonzero
     capacity dual (vectorised interval stabbing),
  2. re-chooses each such alternative's charging window over an exact candidate set (tariff-hour
     breakpoints and the dual-minute entry/exit points) with O(1) prefix-sum costs,
  3. resets the packed arc cost to the cheapest alternative, and runs the unchanged vectorised
     shortest path.

Occupancy is the master's conservative 1-minute rule: a window [s, e) occupies minute m iff
m + 1 > s + TOL and m < e - TOL.  Capacity rows are `sum <= plugs`, so their duals are <= 0; we
pass lambda = -dual >= 0 (a nonnegative surcharge per occupied minute).

Terminal (sink) alternatives get the same treatment: return-energy options at capacitated
stations are kept unless dominated (cost <=, energy >=) by an option duals can never change.
"""
from __future__ import annotations

import math

import numpy as np

from audit_giro_known_columns import HORIZON_MIN, STATIONS
from config import BUS_COST_KX, CHARGE_START_COST, charge_cost_premium
from event_pricer_network import TOL, EventExpandedNetwork
from terminal_energy_pricer import TerminalEnergyNetwork
from utils_v2 import base_station_name

H = int(math.ceil(HORIZON_MIN)) + 2


def occupied_range(start, end):
    """Inclusive minute range occupied by window [start, end) under the conservative rule."""
    first = int(math.floor(start + TOL))
    last = int(math.ceil(end - TOL)) - 1
    return first, last


def record_occupancy(record):
    """{(base_station, minute): count} from a route record's expanded-grid charging stops."""
    stops = record.get('expanded_grid_charging_stops') or record.get('charging_stops') or {}
    occ = {}
    for station, cst, cet in zip(stops.get('stations', []), stops.get('cst', []), stops.get('cet', [])):
        base = base_station_name(station)
        first, last = occupied_range(float(cst), float(cet))
        for minute in range(first, last + 1):
            occ[(base, minute)] = occ.get((base, minute), 0) + 1
    return occ


class CapacityTerminalNetwork(TerminalEnergyNetwork):
    """TerminalEnergyNetwork (packed arcs) with exact per-call charger-capacity re-costing."""

    def __init__(self, *args, plugs, **kwargs):
        kwargs['arc_mode'] = 'lazy'
        self.plugs = {base_station_name(k): v for k, v in plugs.items()}
        self.capacitated = {s for s, c in self.plugs.items() if c is not None}
        self._alts_building = {}
        self.cap_terminal = {}
        super().__init__(*args, **kwargs)
        self._finish_alternatives()
        self._build_price_integrals()

    # ------------------------------------------------------------------ construction
    def _is_cap(self, action):
        return action['kind'] == 'charge' and base_station_name(action['station']) in self.capacitated

    def _add(self, source, target, cost, trip, action):
        if target == self.SINK:
            _, last_trip, level = self.node_meta[source]
            energy = (self.grid[action['exit_level']] - action['outbound_kwh']
                      if action['kind'] == 'charge' else
                      self.grid[level] - self.problem.trip_energy[last_trip] - action['deadhead_kwh'])
            if self._is_cap(action):
                self.cap_terminal.setdefault(source, []).append((float(cost), float(energy), dict(action)))
            else:
                options = self.terminal_options.setdefault(source, [])
                if not any(c <= cost and e >= energy for c, e, a in options):
                    options[:] = [(c, e, a) for c, e, a in options if not (cost <= c and energy >= e)]
                    options.append((float(cost), float(energy), dict(action)))
        else:
            self._alts_building.setdefault(source, {}).setdefault(target, []).append(
                (float(cost), self._is_cap(action), action))
        EventExpandedNetwork._add(self, source, target, cost, trip, action)

    def _finalize_source(self, source):
        super()._finalize_source(source)
        alts = self._alts_building.pop(source, {})
        if not alts:
            return
        start, end = self._arc_slices[source]
        targets = self._arc_targets[start:end]
        for offset, target in zip(range(start, end), targets):
            options = alts.get(target)
            if not options:
                continue
            free = [(c, a) for c, cap, a in options if not cap]
            floor = min((c for c, _a in free), default=math.inf)
            keep = [(c, a) for c, cap, a in options if cap and c < floor - 1e-12]
            if not keep:
                continue
            floor_action = min(free, key=lambda x: x[0])[1] if free else None
            self._arc_floor_rows.append((offset, floor, floor_action))
            for c, a in keep:
                self._alt_rows.append((offset, a, c))

    def _build_arcs(self):
        self._arc_floor_rows = []
        self._alt_rows = []
        super()._build_arcs()

    def _finish_alternatives(self):
        # terminal capacitated options survive only if no capacity-free option dominates them
        for source, options in list(self.cap_terminal.items()):
            free = self.terminal_options.get(source, [])
            kept = [o for o in options if not any(c <= o[0] and e >= o[1] for c, e, _a in free)]
            if kept:
                self.cap_terminal[source] = kept
            else:
                del self.cap_terminal[source]
        n = len(self._alt_rows)
        self.alt_arc = np.fromiter((r[0] for r in self._alt_rows), dtype=np.int64, count=n)
        self.alt_base_cost = np.fromiter((r[2] for r in self._alt_rows), dtype=np.float64, count=n)
        self.alt_action = [r[1] for r in self._alt_rows]
        self.alt_station = [base_station_name(a['station']) for a in self.alt_action]
        self.alt_arrival = np.fromiter((a['arrival_min'] for a in self.alt_action), dtype=np.float64, count=n)
        self.alt_latest = np.fromiter((a['deadline_min'] for a in self.alt_action), dtype=np.float64, count=n)
        self.alt_energy = np.fromiter((a['kwh'] for a in self.alt_action), dtype=np.float64, count=n)
        self.floor_of_arc = {r[0]: (r[1], r[2]) for r in self._arc_floor_rows}
        self.alts_by_station = {}
        for i, s in enumerate(self.alt_station):
            self.alts_by_station.setdefault(s, []).append(i)
        self.alts_by_station = {s: np.asarray(v, dtype=np.int64) for s, v in self.alts_by_station.items()}
        del self._alt_rows, self._arc_floor_rows
        self.term_rows = [(source, c, e, a) for source, opts in sorted(self.cap_terminal.items())
                          for c, e, a in opts]

    def _build_price_integrals(self):
        """F_s(x) = integral_0^x price_s(tau) dtau (per minute, hourly piecewise constant)."""
        self._integral = {}
        for station in {base_station_name(s) for s in STATIONS}:
            curve = self.prices[station]
            hours = int(math.ceil(H / 60.0)) + 1
            per_hour = np.array([curve.get(h, curve[max(curve)]) for h in range(hours)], dtype=np.float64)
            cum = np.concatenate([[0.0], np.cumsum(per_hour * 60.0)])
            self._integral[station] = (per_hour, cum)

    def energy_cost(self, station, start, duration):
        per_hour, cum = self._integral[station]

        def F(x):
            h = min(int(math.floor(x / 60.0)), len(per_hour) - 1)
            return cum[h] + per_hour[h] * (x - 60.0 * h)
        return (self.charge_kw / 60.0) * float(charge_cost_premium) * (F(start + duration) - F(start))

    # ------------------------------------------------------------------ pricing
    def _dual_index(self, cap_duals):
        """Per station: dense lambda >= 0 by minute, its prefix sums, sorted active minutes."""
        dense = {}
        for (station, minute), lam in cap_duals.items():
            if lam < -1e-9:
                raise ValueError('capacity surcharge must be nonnegative (pass -dual of <= rows)')
            if lam <= 1e-12 or not 0 <= minute < H:
                continue
            station = base_station_name(station)
            dense.setdefault(station, np.zeros(H, dtype=np.float64))[int(minute)] += lam
        index = {}
        for station, lam in dense.items():
            prefix = np.concatenate([[0.0], np.cumsum(lam)])
            index[station] = (lam, prefix, np.flatnonzero(lam > 0))
        return index

    @staticmethod
    def _cap_term(prefix, start, end):
        first, last = occupied_range(start, end)
        first, last = max(first, 0), min(last, len(prefix) - 2)
        return 0.0 if last < first else float(prefix[last + 1] - prefix[first])

    def best_window(self, station, arrival, latest, energy, index):
        """Exact min over window starts of energy cost + capacity surcharge. Returns (cost, start)."""
        duration = float(energy) * 60.0 / self.charge_kw
        hi = latest - duration
        if hi < arrival - TOL:
            return None
        cands = {arrival, hi}
        h = 60.0 * math.ceil(arrival / 60.0)
        while h <= latest + TOL:
            cands.add(h)
            cands.add(h - duration)
            h += 60.0
        entry = index.get(station)
        if entry is not None:
            lam, prefix, active = entry
            lo_i = np.searchsorted(active, arrival - 1.0 + TOL, side='right')
            hi_i = np.searchsorted(active, latest - TOL, side='left')
            for m in active[lo_i:hi_i]:
                cands.add(float(m) + 1.0)
                cands.add(float(m) - duration)
        best = None
        for t in sorted(cands):
            if t < arrival - TOL or t > hi + TOL:
                continue
            t = min(max(t, arrival), hi)
            cost = self.energy_cost(station, t, duration)
            if entry is not None:
                cost += self._cap_term(entry[1], t, t + duration)
            if best is None or cost < best[0] - 1e-12:
                best = (cost, t)
        return best

    def _affected(self, index):
        """Indices of capacitated alternatives whose dwell window meets an active dual minute."""
        hits = []
        for station, (lam, prefix, active) in index.items():
            ids = self.alts_by_station.get(station)
            if ids is None or not len(active):
                continue
            arr, lat = self.alt_arrival[ids], self.alt_latest[ids]
            lo = np.searchsorted(active, arr - 1.0 + TOL, side='right')
            hi = np.searchsorted(active, lat - TOL, side='left')
            hits.append(ids[hi > lo])
        return np.concatenate(hits) if hits else np.zeros(0, dtype=np.int64)

    def capacity_costs(self, cap_duals):
        """Per-call packed arc costs and the chosen alternative/window of every re-costed arc."""
        index = self._dual_index(cap_duals)
        costs = np.array(self._arc_costs_np, copy=True)
        choice = {}
        if not index:
            return costs, choice, index
        affected = self._affected(index)
        if not len(affected):
            return costs, choice, index
        alt_cost = {}
        for i in affected.tolist():
            got = self.best_window(self.alt_station[i], float(self.alt_arrival[i]),
                                   float(self.alt_latest[i]), float(self.alt_energy[i]), index)
            alt_cost[i] = (math.inf, None) if got is None else (CHARGE_START_COST + got[0], got[1])
        touched = np.unique(self.alt_arc[affected])
        touched_set = set(touched.tolist())
        best = {arc: (self.floor_of_arc[arc][0], None, None) for arc in touched_set}
        for i in np.flatnonzero(np.isin(self.alt_arc, touched)).tolist():
            arc = int(self.alt_arc[i])
            c, start = alt_cost.get(i, (float(self.alt_base_cost[i]), self.alt_action[i]['cst']))
            if c < best[arc][0] - 1e-12:
                best[arc] = (c, i, start)
        for arc, (c, i, start) in best.items():
            costs[arc] = c
            choice[arc] = (i, start)
        return costs, choice, index

    def _shortest_path(self, dense, costs, *, objective, route_dual):
        values = np.full(len(self.node_meta), np.inf, dtype=np.float64)
        parent = np.full(len(self.node_meta), -1, dtype=np.int32)
        values[0] = 0.0
        dual_by_node = np.zeros(len(self.node_meta), dtype=np.float64)
        trip_nodes = self._node_dual_np >= 0
        dual_by_node[trip_nodes] = np.asarray(dense, dtype=np.float64)[self._node_dual_np[trip_nodes]]
        for source in self.topo:
            value = values[source]
            if not np.isfinite(value):
                continue
            start, end = self._arc_slices[source]
            if start == end:
                continue
            targets = self._arc_targets_np[start:end]
            arc_costs = costs[start:end]
            if objective == 'charging-cost' and source == 0:
                arc_costs = arc_costs - BUS_COST_KX
            cand = value + arc_costs - dual_by_node[targets] - (route_dual if source == 0 else 0.0)
            improved = cand < values[targets] - 1e-12
            if np.any(improved):
                values[targets[improved]] = cand[improved]
                parent[targets[improved]] = source
        return values, parent

    def _arc_offset(self, source, target):
        start, end = self._arc_slices[source]
        rel = np.flatnonzero(self._arc_targets_np[start:end] == int(target))
        if len(rel) != 1:
            raise RuntimeError(f'missing packed edge {source}->{target}')
        return start + int(rel[0])

    def _action_for(self, source, target, choice):
        offset = self._arc_offset(source, target)
        if offset not in choice:
            return self._edge_action(source, target)
        i, start = choice[offset]
        if i is None:  # a capacity-free alternative wins after re-costing
            floor_action = self.floor_of_arc[offset][1]
            return dict(floor_action)
        action = dict(self.alt_action[i])
        duration = action['kwh'] * 60.0 / self.charge_kw
        action['cst'], action['cet'] = start, start + duration
        return action

    def capacity_terminal_batch(self, trip_duals, cap_duals, *, terminal_dual=0.0, route_dual=0.0,
                                objective='combined-cost', limit=30):
        if objective not in {'combined-cost', 'charging-cost'}:
            raise ValueError('capacity pricing supports combined-cost and charging-cost objectives')
        if terminal_dual < -1e-8:
            raise ValueError('Return-energy >= row requires nonnegative dual')
        dense = [float(trip_duals.get(t, 0.0)) for t in self.problem.trips]
        costs, choice, index = self.capacity_costs(cap_duals)
        values, parent = self._shortest_path(dense, costs, objective=objective, route_dual=route_dual)
        candidates = []
        for source, options in self.terminal_options.items():
            if np.isfinite(values[source]):
                for cost, energy, action in options:
                    candidates.append((float(values[source]) + cost - terminal_dual * energy, source, energy, action))
        for source, cost, energy, action in self.term_rows:
            if not np.isfinite(values[source]):
                continue
            station = base_station_name(action['station'])
            if station in index:
                got = self.best_window(station, action['arrival_min'], action['deadline_min'], action['kwh'], index)
                if got is None:
                    continue
                cost = CHARGE_START_COST + got[0]
                action = dict(action)
                action['cst'], action['cet'] = got[1], got[1] + action['kwh'] * 60.0 / self.charge_kw
            candidates.append((float(values[source]) + cost - terminal_dual * energy, source, energy, action))
        candidates.sort(key=lambda row: (row[0], row[1], row[2]))
        result, seen = [], set()
        for rc, source, energy, terminal in candidates:
            if result and (rc >= -1e-9 or len(result) >= limit):
                break
            actions, node = [terminal], source
            while node != 0:
                previous = int(parent[node])
                if previous < 0:
                    raise RuntimeError(f'event parent missing for node {node}')
                actions.append(self._action_for(previous, node, choice))
                node = previous
            record = self._record(list(reversed(actions)))
            record['terminal_energy_kwh'] = energy
            key = (frozenset(record['trips']), energy, record['cost'], tuple(record['expanded_grid_charging_stops']['cst']))
            if key in seen:
                continue
            seen.add(key)
            occ = record_occupancy(record)
            surcharge = sum(cap_duals.get((s, m), 0.0) for (s, m), k in occ.items() for _ in range(k))
            objective_cost = record['cost'] if objective == 'combined-cost' else record['cost'] - BUS_COST_KX
            recomputed = (objective_cost - sum(trip_duals.get(t, 0) for t in record['trips'])
                          - terminal_dual * energy - route_dual + surcharge)
            if not math.isclose(rc, recomputed, abs_tol=2e-5, rel_tol=1e-9):
                raise RuntimeError(f'capacity pricing cost mismatch: {rc} != {recomputed}')
            record['capacity_occupancy'] = sorted([s, m, k] for (s, m), k in occ.items())
            result.append({'rc': rc, 'record': record})
        return result
