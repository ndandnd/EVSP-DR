"""Exact charger-capacity pricing on the packed event graph (vectorised).

The packed (lazy) event graph keeps ONE arc per (source node, target node): the cheapest of all
ways to get there (direct deadhead, or charging at any reachable station).  Capacity duals make a
charging alternative's cost depend on which station-minutes its window occupies, so the packed
"cheapest transition" must be refreshed each pricing call.  For every packed arc we keep the
alternatives that charge at a CAPACITATED station and could ever win (strictly cheaper than the
best alternative that capacity duals can never touch: direct, or an uncapacitated station).

Alternatives are stored as compact arrays.  Many share a window KEY (station, arrival, latest,
energy); a key's best window under given duals is the same for all of them.  Per pricing call:

  1. keys whose dwell window [arrival, latest] meets a minute with a nonzero dual are found by
     vectorised interval stabbing;
  2. each affected key's window is re-chosen over an exact candidate set (tariff-hour breakpoints
     and the entry/exit points of every active dual minute) in one NumPy evaluation, with prefix
     sums for the energy integral and for the capacity surcharge;
  3. every packed arc with an affected alternative gets cost min(capacity-free floor, min over
     its alternatives) via a segment minimum (alternatives are stored in arc order);
  4. the unchanged vectorised shortest path runs on the re-costed arc array;
  5. only arcs on returned routes are mapped back to a concrete charging action and window.

curve copy (10 Dec 2026, --charge-curve): at a SOC-curve station (StationPower.curved) the duration and the
energy delivered per tariff hour depend on the ENTRY SOC, so such a key also carries its (entry, exit) grid
levels, the window search integrates the curve band by band (per-band start offsets tau_j, prefix price
integral F: cost(C) = prem/60 * sum_j P_j (F(C + tau_{j+1}) - F(C + tau_j))) and adds hour - tau_j to the exact
candidate starts.  Constant-power stations (and runs without a curve) use the historical code unchanged.

Occupancy is the master's conservative 1-minute rule: a window [s, e) occupies minute m iff
m + 1 > s + TOL and m < e - TOL.  Capacity rows are `sum <= plugs`; callers pass lambda = -dual
>= 0, a surcharge per occupied minute.  Terminal (sink) alternatives get the same treatment.
"""
from __future__ import annotations

import math

import numpy as np

from audit_giro_known_columns import HORIZON_MIN, STATIONS
from config import BUS_COST_KX, CHARGE_START_COST, charge_cost_premium
from event_pricer_network import TOL, EventExpandedNetwork, _floor_level
from terminal_energy_pricer import TerminalEnergyNetwork
from utils_v2 import base_station_name

H = int(math.ceil(HORIZON_MIN)) + 2
CHUNK = 4_000_000  # candidate-matrix entries per vectorised block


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
        self._cap_terminal_building = {}
        self.last_stats = {}
        super().__init__(*args, **kwargs)
        self._finish_alternatives()
        self._build_price_integrals()

    # ------------------------------------------------------------------ construction
    def _is_cap(self, action):
        return action['kind'] == 'charge' and base_station_name(action['station']) in self.capacitated

    def _key_id(self, action):
        key = (base_station_name(action['station']), float(action['arrival_min']),
               float(action['deadline_min']), float(action['kwh']))
        if self._curve_station(action['station']):
            # curve copy: the same energy from a different entry SOC is a different window
            key = key + (int(action['entry_level']), int(action['exit_level']))
        kid = self._key_index.get(key)
        if kid is None:
            kid = self._key_index[key] = len(self._keys)
            self._keys.append(key)
        return kid

    def _add(self, source, target, cost, trip, action):
        if target == self.SINK:
            _, last_trip, level = self.node_meta[source]
            energy = (self.grid[action['exit_level']] - action['outbound_kwh']
                      if action['kind'] == 'charge' else
                      self.grid[level] - self.problem.trip_energy[last_trip] - action['deadhead_kwh'])
            if self._is_cap(action):
                self._cap_terminal_building.setdefault(source, []).append((float(cost), float(energy), action))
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
            # Keep ties too: under station-uniform tariffs a capacitated charge often costs exactly the
            # same as a capacity-free one, and the packed arc's tie-break may store the capacitated
            # one as its winner; it must then be re-costable when its plug minutes get duals.
            keep = [(c, a) for c, cap, a in options if cap and c <= floor + 1e-9]
            if not keep:
                continue
            recipe = self._action_recipe(min(free, key=lambda x: x[0])[1]) if free else -1
            self._u_arc.append(offset)
            self._u_floor.append(floor)
            self._u_recipe.append(recipe)
            self._u_start.append(len(self._a_key))
            for c, a in keep:
                self._a_key.append(self._key_id(a))
                self._a_base.append(c)
                self._a_exit.append(int(a['exit_level']))

    def _build_arcs(self):
        self._keys, self._key_index = [], {}
        self._u_arc, self._u_floor, self._u_recipe, self._u_start = [], [], [], []
        self._a_key, self._a_base, self._a_exit = [], [], []
        super()._build_arcs()

    def _finish_alternatives(self):
        station_ids = {s: i for i, s in enumerate(sorted({k[0] for k in self._keys} | self.capacitated))}
        self.station_names = sorted(station_ids, key=station_ids.get)
        # terminal alternatives at capacitated stations: kept unless a capacity-free option dominates
        t_src, t_key, t_base, t_energy, t_exit, t_station = [], [], [], [], [], []
        for source, options in sorted(self._cap_terminal_building.items()):
            free = self.terminal_options.get(source, [])
            for c, e, a in options:
                if any(fc <= c and fe >= e for fc, fe, _ in free):
                    continue
                t_src.append(source); t_key.append(self._key_id(a)); t_base.append(c); t_energy.append(e)
                t_exit.append(int(a['exit_level'])); t_station.append(a['station'])
        del self._cap_terminal_building
        n_keys = len(self._keys)
        self.key_station = np.fromiter((station_ids[k[0]] for k in self._keys), dtype=np.int16, count=n_keys)
        self.key_arrival = np.fromiter((k[1] for k in self._keys), dtype=np.float64, count=n_keys)
        self.key_latest = np.fromiter((k[2] for k in self._keys), dtype=np.float64, count=n_keys)
        self.key_energy = np.fromiter((k[3] for k in self._keys), dtype=np.float64, count=n_keys)
        # curve copy: grid levels of SOC-curve keys (-1 for constant-power keys)
        self.key_entry = np.fromiter((k[4] if len(k) > 4 else -1 for k in self._keys), dtype=np.int32, count=n_keys)
        self.key_exit = np.fromiter((k[5] if len(k) > 4 else -1 for k in self._keys), dtype=np.int32, count=n_keys)
        self.keys_by_station = {s: np.flatnonzero(self.key_station == i) for s, i in station_ids.items()}
        self.u_arc = np.asarray(self._u_arc, dtype=np.int64)
        self.u_floor = np.asarray(self._u_floor, dtype=np.float64)
        self.u_recipe = np.asarray(self._u_recipe, dtype=np.int64)
        self.u_start = np.asarray(self._u_start, dtype=np.int64)
        self.a_key = np.asarray(self._a_key, dtype=np.int32)
        self.a_base = np.asarray(self._a_base, dtype=np.float64)
        self.a_exit = np.asarray(self._a_exit, dtype=np.int16)
        self.a_unit = np.repeat(np.arange(len(self.u_arc), dtype=np.int64),
                                np.diff(np.append(self.u_start, len(self.a_key))))
        self.unit_of_arc = {int(a): i for i, a in enumerate(self.u_arc.tolist())}
        self.t_src = np.asarray(t_src, dtype=np.int64)
        self.t_key = np.asarray(t_key, dtype=np.int32)
        self.t_base = np.asarray(t_base, dtype=np.float64)
        self.t_energy = np.asarray(t_energy, dtype=np.float64)
        self.t_exit = np.asarray(t_exit, dtype=np.int16)
        self.t_station = t_station
        for name in ('_keys', '_key_index', '_u_arc', '_u_floor', '_u_recipe', '_u_start',
                     '_a_key', '_a_base', '_a_exit'):
            delattr(self, name)
        self.n_alternatives = int(len(self.a_key))

    def _build_price_integrals(self):
        """F_s(x) = integral_0^x price_s(tau) dtau, minutes; hourly piecewise-constant prices."""
        self._integral = {}
        hours = int(math.ceil(H / 60.0)) + 1
        for station in {base_station_name(s) for s in STATIONS}:
            curve = self.prices[station]
            per_hour = np.array([curve.get(h, curve[max(curve)]) for h in range(hours)], dtype=np.float64)
            cum = np.concatenate([[0.0], np.cumsum(per_hour * 60.0)])
            self._integral[station] = (per_hour, cum)

    def _F(self, station, x):
        per_hour, cum = self._integral[station]
        h = np.clip(np.floor(x / 60.0).astype(np.int64), 0, len(per_hour) - 1)
        return cum[h] + per_hour[h] * (x - 60.0 * h)

    def energy_cost(self, station, start, duration, profile=None):
        if profile is not None:  # curve copy: band by band
            return float(sum((kw / 60.0) * float(charge_cost_premium)
                             * float(np.diff(self._F(station, np.array([start + a, start + b], dtype=np.float64)))[0])
                             for a, b, kw in profile))
        f = self._F(station, np.array([start, start + duration], dtype=np.float64))
        return float((self.power.kw(station) / 60.0) * float(charge_cost_premium) * (f[1] - f[0]))

    # ------------------------------------------------------------------ curve copy helpers
    def _curve_station(self, station):
        power = getattr(self, 'power', None)
        return power is not None and getattr(power, 'curve', None) is not None and power.curved(station)

    def _curve_tables(self, station):
        """(tau, kw) for a SOC-curve station: tau[entry, exit, j] = minutes from the entry level to the start of
        band j (clipped to [entry, exit]), j = 0..B (tau[..., B] = duration); kw[j] = band power.  Built once."""
        base = base_station_name(station)
        tables = self.__dict__.setdefault('_curve_table_cache', {})
        if base not in tables:
            bands = self.power.curve.bands(base)
            levels = len(self.grid)
            grid = np.asarray(self.grid, dtype=np.float64)
            tau = np.zeros((levels, levels, len(bands) + 1), dtype=np.float64)
            lo = np.array([b[0] for b in bands])
            hi = np.array([b[1] for b in bands])
            kw = np.array([b[2] for b in bands], dtype=np.float64)
            s0 = grid[:, None, None]
            s1 = np.maximum(grid[None, :, None], s0)
            piece = np.clip(np.minimum(s1, hi) - np.maximum(s0, lo), 0.0, None) * 60.0 / kw  # (L, L, B)
            tau[:, :, 1:] = np.cumsum(piece, axis=2)
            tables[base] = (tau, kw)
        return tables[base]

    def _key_profile(self, kid, station):
        """Charge profile of a SOC-curve key (StationPower.profile of its levels) or None (constant power)."""
        if int(self.key_entry[kid]) < 0:
            return None
        return self._curve_profile(station, int(self.key_entry[kid]), int(self.key_exit[kid]))

    def _key_base_window(self, kid, station):
        """The capacity-free (base) window of key ``kid``: same function as the graph build."""
        from event_pricer_network import _best_charge_window
        profile = self._key_profile(kid, station)
        if profile is None:
            return _best_charge_window(station, float(self.key_arrival[kid]), float(self.key_latest[kid]),
                                       float(self.key_energy[kid]), event_times=self.events,
                                       station_prices=self.prices, charge_kw=self.power.kw(station))
        return self._charge_window(station, float(self.key_arrival[kid]), float(self.key_latest[kid]),
                                   float(self.key_energy[kid]), int(self.key_entry[kid]), int(self.key_exit[kid]))

    # ------------------------------------------------------------------ pricing
    def _dual_index(self, cap_duals):
        """Per station: prefix sums of lambda >= 0 by minute and the sorted active minutes."""
        dense = {}
        for (station, minute), lam in cap_duals.items():
            if lam < -1e-9:
                raise ValueError('capacity surcharge must be nonnegative (pass -dual of <= rows)')
            if lam <= 1e-12 or not 0 <= minute < H:
                continue
            station = base_station_name(station)
            dense.setdefault(station, np.zeros(H, dtype=np.float64))[int(minute)] += lam
        return {s: (np.concatenate([[0.0], np.cumsum(lam)]), np.flatnonzero(lam > 0)) for s, lam in dense.items()}

    def _window_search_curve(self, station, keys, index, *, real_cost=True):
        """curve copy: _window_search for keys of a SOC-curve station (per-key band offsets tau_j)."""
        tau_table, kw = self._curve_tables(station)
        prem = float(charge_cost_premium) if real_cost else 0.0
        prefix, active = index.get(station, (None, np.zeros(0, dtype=np.int64)))
        hours = 60.0 * np.arange(int(math.ceil(H / 60.0)) + 1, dtype=np.float64)
        act = active.astype(np.float64)
        out_cost = np.full(len(keys), np.inf)
        out_start = np.full(len(keys), np.nan)
        nb = len(kw)
        n_cand = 2 + (nb + 1) * len(hours) + 2 * len(act)
        step = max(1, CHUNK // max(n_cand * (nb + 1), 1))
        for lo_i in range(0, len(keys), step):
            k = keys[lo_i:lo_i + step]
            arr, lat = self.key_arrival[k], self.key_latest[k]
            tau = tau_table[self.key_entry[k], self.key_exit[k]]  # (n, nb + 1)
            dur = tau[:, -1]
            hi = lat - dur
            cols = [arr[:, None], hi[:, None]]
            for j in range(nb + 1):
                cols.append(hours[None, :] - tau[:, j][:, None])
            if len(act):
                cols += [np.broadcast_to(act + 1.0, (len(k), len(act))), act[None, :] - dur[:, None]]
            C = np.concatenate(cols, axis=1)
            valid = (C >= arr[:, None] - TOL) & (C <= hi[:, None] + TOL)
            C = np.minimum(np.maximum(C, arr[:, None]), np.maximum(hi, arr)[:, None])
            end = C + dur[:, None]
            cost = np.zeros_like(C)
            if prem:
                F_prev = self._F(station, C + tau[:, 0][:, None])
                for j in range(nb):
                    F_next = self._F(station, C + tau[:, j + 1][:, None])
                    cost = cost + (kw[j] / 60.0) * prem * (F_next - F_prev)
                    F_prev = F_next
            if prefix is not None:
                first = np.clip(np.floor(C + TOL).astype(np.int64), 0, H - 1)
                last = np.clip(np.ceil(end - TOL).astype(np.int64) - 1, -1, H - 1)
                term = np.where(last >= first, prefix[np.maximum(last, 0) + 1] - prefix[first], 0.0)
                cost = cost + term
            cost = np.where(valid, cost, np.inf)
            j = np.argmin(cost, axis=1)
            rows = np.arange(len(k))
            out_cost[lo_i:lo_i + len(k)] = cost[rows, j]
            out_start[lo_i:lo_i + len(k)] = C[rows, j]
        return out_cost, out_start

    def _window_search(self, station, keys, index, *, real_cost=True):
        """Vectorised exact best window for the given keys of one station: (cost, start) arrays."""
        if self._curve_station(station):
            return self._window_search_curve(station, keys, index, real_cost=real_cost)
        P = self.power.kw(station)
        prem = float(charge_cost_premium) if real_cost else 0.0
        prefix, active = index.get(station, (None, np.zeros(0, dtype=np.int64)))
        hours = 60.0 * np.arange(int(math.ceil(H / 60.0)) + 1, dtype=np.float64)
        act = active.astype(np.float64)
        out_cost = np.full(len(keys), np.inf)
        out_start = np.full(len(keys), np.nan)
        n_cand = 2 + 2 * len(hours) + 2 * len(act)
        step = max(1, CHUNK // n_cand)
        for lo_i in range(0, len(keys), step):
            k = keys[lo_i:lo_i + step]
            arr, lat, en = self.key_arrival[k], self.key_latest[k], self.key_energy[k]
            dur = en * 60.0 / P
            hi = lat - dur
            cols = [arr[:, None], hi[:, None], np.broadcast_to(hours, (len(k), len(hours))),
                    hours[None, :] - dur[:, None]]
            if len(act):
                cols += [np.broadcast_to(act + 1.0, (len(k), len(act))), act[None, :] - dur[:, None]]
            C = np.concatenate(cols, axis=1)
            valid = (C >= arr[:, None] - TOL) & (C <= hi[:, None] + TOL)
            C = np.minimum(np.maximum(C, arr[:, None]), np.maximum(hi, arr)[:, None])
            end = C + dur[:, None]
            cost = (P / 60.0) * prem * (self._F(station, end) - self._F(station, C))
            if prefix is not None:
                first = np.clip(np.floor(C + TOL).astype(np.int64), 0, H - 1)
                last = np.clip(np.ceil(end - TOL).astype(np.int64) - 1, -1, H - 1)
                term = np.where(last >= first, prefix[np.maximum(last, 0) + 1] - prefix[first], 0.0)
                cost = cost + term
            cost = np.where(valid, cost, np.inf)
            j = np.argmin(cost, axis=1)
            rows = np.arange(len(k))
            out_cost[lo_i:lo_i + len(k)] = cost[rows, j]
            out_start[lo_i:lo_i + len(k)] = C[rows, j]
        return out_cost, out_start

    def best_window(self, station, arrival, latest, energy, index, profile=None):
        """Scalar reference (tests): exact min over window starts. Returns (cost, start) or None.
        curve copy: ``profile`` (SOC-curve charge) replaces the constant-kW duration and cost."""
        if profile is not None:
            duration = float(profile[-1][1]) if profile else 0.0
        else:
            duration = float(energy) * 60.0 / self.power.kw(station)
        hi = latest - duration
        if hi < arrival - TOL:
            return None
        cands = {arrival, hi}
        for h in range(int(math.ceil(H / 60.0)) + 1):
            cands.update({60.0 * h, 60.0 * h - duration})
            if profile is not None:
                cands.update(60.0 * h - float(offset) for piece in profile for offset in piece[:2])
        prefix, active = index.get(station, (None, ()))
        for m in active:
            cands.update({float(m) + 1.0, float(m) - duration})
        best = None
        for t in sorted(cands):
            if t < arrival - TOL or t > hi + TOL:
                continue
            t = min(max(t, arrival), hi)
            cost = self.energy_cost(station, t, duration, profile)
            if prefix is not None:
                first, last = occupied_range(t, t + duration)
                first, last = max(first, 0), min(last, H - 1)
                if last >= first:
                    cost += float(prefix[last + 1] - prefix[first])
            if best is None or cost < best[0] - 1e-12:
                best = (cost, t)
        return best

    def _affected_keys(self, index):
        hits = []
        for station, (prefix, active) in index.items():
            ids = self.keys_by_station.get(station)
            if ids is None or not len(ids) or not len(active):
                continue
            lo = np.searchsorted(active, self.key_arrival[ids] - 1.0 + TOL, side='right')
            hi = np.searchsorted(active, self.key_latest[ids] - TOL, side='left')
            hits.append(ids[hi > lo])
        return np.concatenate(hits) if hits else np.zeros(0, dtype=np.int64)

    def capacity_costs(self, cap_duals, *, objective='combined-cost'):
        """Per-call pricing costs and reconstruction state; records always retain physical cost.

        Phase I zeros bus/energy/session costs but still minimizes plug surcharges. Existing
        pruning stays valid: a free parallel arc has the same next state and zero resource
        cost, while without a free floor all capped alternatives were retained. Terminal
        free dominance retains an option with at least as much energy (energy dual >= 0).
        """
        real_cost = objective != 'artificial-elimination'
        index = self._dual_index(cap_duals)
        costs = np.array(self._arc_costs_np, copy=True) if real_cost else np.zeros_like(self._arc_costs_np)
        floor = self.u_floor if real_cost else np.where(np.isfinite(self.u_floor), 0.0, np.inf)
        base = self.a_base if real_cost else np.zeros_like(self.a_base)
        fee = CHARGE_START_COST if real_cost else 0.0
        key_cost = np.full(len(self.key_arrival), np.nan)
        key_start = np.full(len(self.key_arrival), np.nan)
        state = dict(index=index, key_cost=key_cost, key_start=key_start, touched=set(), floor=floor)
        if not index:
            self.last_stats = dict(active_minutes=0, affected_keys=0)
            return costs, state
        affected = self._affected_keys(index)
        for station in index:
            ids = affected[self.key_station[affected] == self.station_names.index(station)] \
                if station in self.station_names else np.zeros(0, dtype=np.int64)
            if len(ids):
                c, s = self._window_search(station, ids, index, real_cost=real_cost)
                key_cost[ids] = fee + c
                key_start[ids] = s
        if len(self.a_key):
            hit = ~np.isnan(key_cost[self.a_key])
            if hit.any():
                alt_cost = np.where(hit, key_cost[self.a_key], base)
                unit_hit = np.maximum.reduceat(hit.astype(np.int8), self.u_start) > 0
                seg_min = np.minimum.reduceat(alt_cost, self.u_start)
                units = np.flatnonzero(unit_hit)
                costs[self.u_arc[units]] = np.minimum(floor[units], seg_min[units])
                state['touched'] = set(self.u_arc[units].tolist())
                state['alt_cost'] = alt_cost
        self.last_stats = dict(active_minutes=int(sum(len(v[1]) for v in index.values())),
                               affected_keys=int(len(affected)), touched_arcs=len(state['touched']))
        return costs, state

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

    def _charge_action(self, source, target, station, target_level, start=None):
        """Rebuild a charge action (as _edge_action does) for an explicit station / exit level."""
        kind, trip, level = self.node_meta[source]
        successor = None if target == self.SINK else self.node_meta[target][1]
        inbound_min, inbound_kwh = self.trip_station[trip][station]
        outbound_min, outbound_kwh = (self.station_depot[station] if successor is None
                                      else self.station_trip[station][successor])
        depart = float(self.problem.end_min[trip])
        arrival = depart + inbound_min
        deadline = HORIZON_MIN if successor is None else self.problem.start_min[successor]
        latest = float(deadline) - outbound_min
        soc_exit = self.grid[level] - self.problem.trip_energy[trip]
        entry = _floor_level(self.grid, self.soc_step, soc_exit - inbound_kwh)
        energy = self.grid[target_level] - self.grid[entry]
        profile = self._curve_profile(station, entry, target_level)  # curve copy; None = constant power
        duration = (energy * 60.0 / self.power.kw(station) if profile is None
                    else (float(profile[-1][1]) if profile else 0.0))
        return {
            'kind': 'charge', 'from_trip': trip, 'next_trip': successor, 'station': station,
            'arrival_min': arrival, 'deadline_min': latest,
            'cst': start, 'cet': None if start is None else start + duration, 'kwh': energy,
            'inbound_min': inbound_min, 'outbound_min': outbound_min,
            'inbound_kwh': inbound_kwh, 'outbound_kwh': outbound_kwh,
            'entry_level': entry, 'exit_level': target_level,
        }

    def _station_from_key(self, kid):
        base = self.station_names[int(self.key_station[kid])]
        return next(s for s in STATIONS if base_station_name(s) == base)

    def _action_for(self, source, target, state):
        offset = self._arc_offset(source, target)
        if offset not in state['touched']:
            return self._edge_action(source, target)
        unit = self.unit_of_arc[offset]
        lo = int(self.u_start[unit])
        hi = int(self.u_start[unit + 1]) if unit + 1 < len(self.u_start) else len(self.a_key)
        seg = state['alt_cost'][lo:hi]
        j = int(np.argmin(seg))
        if not seg[j] < state['floor'][unit] - 1e-12:  # a capacity-free alternative wins
            recipe = int(self.u_recipe[unit])
            if recipe == 0:
                kind, trip, _level = self.node_meta[source]
                successor = None if target == self.SINK else self.node_meta[target][1]
                travel, deadhead = (self.trip_depot[trip] if successor is None else self.trip_trip[trip][successor])
                return {'kind': 'direct', 'from_trip': trip, 'next_trip': successor,
                        'travel_min': travel, 'deadhead_kwh': deadhead}
            station_index, target_level = divmod(recipe - 1, len(self.grid))
            station = STATIONS[station_index]
            action = self._charge_action(source, target, station, target_level)
            if self._curve_station(station):  # curve copy: the graph build's own window
                sel = self._charge_window(station, action['arrival_min'], action['deadline_min'], action['kwh'],
                                          action['entry_level'], action['exit_level'])
            else:
                from event_pricer_network import _best_charge_window
                sel = _best_charge_window(station, action['arrival_min'], action['deadline_min'], action['kwh'],
                                          event_times=self.events, station_prices=self.prices,
                                          charge_kw=self.power.kw(station))
            action['cst'], action['cet'] = sel[1], sel[2]
            return action
        kid = int(self.a_key[lo + j])
        station = self._station_from_key(kid)
        start = state['key_start'][kid]
        if np.isnan(start):  # unaffected alternative of a touched arc: its base window
            sel = self._key_base_window(kid, station)  # curve copy: entry-SOC aware; constant power unchanged
            start = sel[1]
        return self._charge_action(source, target, station, int(self.a_exit[lo + j]), float(start))

    def capacity_terminal_batch(self, trip_duals, cap_duals, *, terminal_dual=0.0, route_dual=0.0,
                                objective='combined-cost', limit=30):
        if objective not in {'combined-cost', 'charging-cost', 'artificial-elimination'}:
            raise ValueError('unsupported capacity pricing objective')
        real_cost = objective != 'artificial-elimination'
        if terminal_dual < -1e-8:
            raise ValueError('Return-energy >= row requires nonnegative dual')
        dense = [float(trip_duals.get(t, 0.0)) for t in self.problem.trips]
        costs, state = self.capacity_costs(cap_duals, objective=objective)
        values, parent = self._shortest_path(dense, costs, objective=objective, route_dual=route_dual)
        candidates = []
        for source, options in self.terminal_options.items():
            if np.isfinite(values[source]):
                for cost, energy, action in options:
                    candidates.append((float(values[source]) + (cost if real_cost else 0.0)
                                       - terminal_dual * energy, source, energy, action))
        if len(self.t_src):
            # capacitated terminal alternatives: re-cost affected keys (window search shares the memo)
            need = np.flatnonzero(np.isfinite(values[self.t_src]))
            tk = self.t_key[need]
            missing = tk[np.isnan(state['key_cost'][tk])]
            for station, (prefix, active) in state['index'].items():
                if station not in self.station_names:
                    continue
                sid = self.station_names.index(station)
                ids = np.unique(missing[self.key_station[missing] == sid])
                if len(ids):
                    lo = np.searchsorted(active, self.key_arrival[ids] - 1.0 + TOL, side='right')
                    hi = np.searchsorted(active, self.key_latest[ids] - TOL, side='left')
                    ids = ids[hi > lo]
                    if len(ids):
                        c, s = self._window_search(station, ids, state['index'], real_cost=real_cost)
                        state['key_cost'][ids] = (CHARGE_START_COST if real_cost else 0.0) + c
                        state['key_start'][ids] = s
            kc = state['key_cost'][tk]
            tcost = np.where(np.isnan(kc), self.t_base[need] if real_cost else 0.0, kc)
            rc = values[self.t_src[need]] + tcost - terminal_dual * self.t_energy[need]
            order = np.argsort(rc)[:max(limit * 4, limit)]
            for o in order.tolist():
                i = int(need[o])
                if not np.isfinite(rc[o]):
                    continue
                candidates.append((float(rc[o]), int(self.t_src[i]), float(self.t_energy[i]), ('cap', i)))
        candidates.sort(key=lambda row: (row[0], row[1], row[2]))
        result, seen = [], set()
        for rc, source, energy, terminal in candidates:
            if result and (rc >= -1e-9 or len(result) >= limit):
                break
            if isinstance(terminal, tuple):
                i = terminal[1]
                kid = int(self.t_key[i])
                station = self.t_station[i]
                start = state['key_start'][kid]
                if np.isnan(start):
                    sel = self._key_base_window(kid, station)  # curve copy: entry-SOC aware
                    start = sel[1]
                terminal = self._charge_action(source, self.SINK, station, int(self.t_exit[i]), float(start))
            actions, node = [terminal], source
            while node != 0:
                previous = int(parent[node])
                if previous < 0:
                    raise RuntimeError(f'event parent missing for node {node}')
                actions.append(self._action_for(previous, node, state))
                node = previous
            record = self._record(list(reversed(actions)))
            record['terminal_energy_kwh'] = energy
            key = (frozenset(record['trips']), energy, record['cost'],
                   tuple(record['expanded_grid_charging_stops']['cst']))
            if key in seen:
                continue
            seen.add(key)
            occ = getattr(self, 'column_occupancy', record_occupancy)(record)  # subclass hook
            surcharge = sum(cap_duals.get((s, m), 0.0) * k for (s, m), k in occ.items())
            objective_cost = (record['cost'] if objective == 'combined-cost' else
                              record['cost'] - BUS_COST_KX if objective == 'charging-cost' else 0.0)
            recomputed = (objective_cost - sum(trip_duals.get(t, 0) for t in record['trips'])
                          - terminal_dual * energy - route_dual + surcharge)
            if not math.isclose(rc, recomputed, abs_tol=2e-5, rel_tol=1e-9):
                raise RuntimeError(f'capacity pricing cost mismatch: {rc} != {recomputed}')
            record['capacity_occupancy'] = sorted([s, m, k] for (s, m), k in occ.items())
            result.append({'rc': rc, 'record': record})
        return result
