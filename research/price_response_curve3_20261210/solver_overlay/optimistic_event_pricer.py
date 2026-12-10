"""Optimistic ("dual network") event graph: a discretization-independent LOWER BOUND.

de Vos, van Lieshout & Dollevoet (TS 2024, Section 4.2.3) price on a *primal* network that rounds
the state of charge (SOC) DOWN (every path is a feasible duty, so the CG value is an upper-side
quantity of the discretized model only) and obtain a TRUE lower bound by solving the same LP on a
*dual* network with the same nodes but OPTIMISTIC rounding, in which every feasible continuous duty
is representable at no greater cost.  This module transfers that idea to our event graph.

Conservative graph (event_pricer_network / capacity_event_pricer):
  node (trip j, level L)  =  SOC at the start of j is AT LEAST grid[L]   (floor after consumption)
  a charge visit buys grid[exit] - grid[floor(arrival SOC)] >= one grid step,
  plug rows occupy every minute a window touches (1-minute conservative rule).

Optimistic graph (this module), same nodes, same packed arrays, same exact capacity re-costing:
  node (trip j, level L)  =  SOC at the start of j is AT MOST grid[L]    (ceil after consumption)
  direct arc  (i, L) -> (j, ceil(grid[L] - e_i - dh)),   terminal credit grid[L] - e_i - dh;
  charge arc  (i, L) -> (j, L')  buys only E_opt(L') = max(0, grid[L'-1] + out - a_hat) kWh, the
      least energy with which ANY continuous duty could land in level L' (a_hat = grid[L] - e_i - in
      is an upper bound on the true arrival SOC); L' runs from the largest zero-energy level up to
      ceil(g - out).  Terminal charge arcs are parametrised by the post-charge level P with
      E_opt(P) = max(0, grid[P-1] - a_hat) and credit grid[P] - out;
  the start fee is charged only when E_opt > 0;
  plug rows (station s, minute m) are read as the INSTANT t_m = m + 0.5: a window [s, e) occupies
      row m iff s < t_m - TOL and e > t_m + TOL (strict containment of the midpoint).

Validity (full argument in docs/capacity_rebuild/optimistic_bound.md): every continuous-time,
continuous-SOC column maps to an optimistic column with the same trips, cost <= , return energy >= ,
and row occupancy <= its instantaneous occupancy at every t_m.  Hence the optimistic capacity LP is
<= the continuous capacity LP <= the continuous integer optimum.  Requires nonnegative tariffs.

Optimistic routes are NOT physically feasible schedules: they are never validated by physical replay,
never fed to a MIP as a solution, and their records carry ``optimistic_relaxation: True``.
"""
from __future__ import annotations

import math

import numpy as np

from audit_giro_known_columns import DEPOT, HORIZON_MIN, STATIONS
from capacity_event_pricer import CHUNK, H, CapacityTerminalNetwork
from config import BUS_COST_KX, CHARGE_START_COST, charge_cost_premium
from event_pricer_network import TOL, EventExpandedNetwork, _best_charge_window, _window_cost
from terminal_energy_pricer import TerminalEnergyNetwork
from utils_v2 import base_station_name

ENERGY_TOL = 1e-9  # kWh; an optimistic charge of at most this is "no charge" (no fee, no window)
LEVEL_TOL = 1e-9   # kWh tolerance of the ceil/floor level maps (same as the conservative floor)
OCCUPANCY_RULE = 'strict_midpoint'  # row (s, m) <=> instant m + 0.5, strict containment


def ceil_level(grid, value):
    """Smallest level l with grid[l] >= value (clamped to [0, top])."""
    step = grid[1] - grid[0] if len(grid) > 1 else 1.0
    level = max(int(math.ceil((value - LEVEL_TOL) / step)), 0)
    level = min(level, len(grid) - 1)
    while level > 0 and grid[level - 1] >= value - LEVEL_TOL:
        level -= 1
    while level < len(grid) - 1 and grid[level] < value - LEVEL_TOL:
        level += 1
    return level


def floor_index(grid, value):
    """Largest level l with grid[l] <= value, or -1 if none."""
    step = grid[1] - grid[0] if len(grid) > 1 else 1.0
    level = min(int(math.floor((value + LEVEL_TOL) / step)), len(grid) - 1)
    if level < 0:
        return -1
    while level >= 0 and grid[level] > value + LEVEL_TOL:
        level -= 1
    while level < len(grid) - 1 and grid[level + 1] <= value + LEVEL_TOL:
        level += 1
    return level


def optimistic_occupied_range(start, end):
    """Inclusive row range (minute m <=> instant m + 0.5) strictly inside window [start, end)."""
    first = int(math.floor(start - 0.5 + TOL)) + 1
    last = int(math.ceil(end - 0.5 - TOL)) - 1
    return first, last


def optimistic_record_occupancy(record):
    """{(base_station, minute): count} under the strict-midpoint rule."""
    stops = record.get('expanded_grid_charging_stops') or record.get('charging_stops') or {}
    occ = {}
    for station, cst, cet in zip(stops.get('stations', []), stops.get('cst', []), stops.get('cet', [])):
        base = base_station_name(station)
        first, last = optimistic_occupied_range(float(cst), float(cet))
        for minute in range(first, last + 1):
            occ[(base, minute)] = occ.get((base, minute), 0) + 1
    return occ


class OptimisticArcsMixin:
    """Optimistic SOC arithmetic for EventExpandedNetwork subclasses (node level = SOC upper bound)."""

    optimistic_relaxation = True
    occupancy_rule = OCCUPANCY_RULE

    def __init__(self, problem, station_prices, *args, **kwargs):
        if float(charge_cost_premium) < 0:
            raise ValueError('optimistic bound requires a nonnegative charge cost premium')
        for station, curve in station_prices.items():
            if curve and min(float(v) for v in curve.values()) < 0:
                raise ValueError(f'optimistic bound requires nonnegative tariffs (station {station})')
        # node levels are SOC UPPER bounds: the top level must reach the battery size, else ceil_level
        # clamps below g and the start-of-day SOC is not representable (same grid formula as the base)
        if kwargs.get('soc_node_step') is not None:
            raise ValueError('optimistic bound does not support the two-grid soc_node_step option')
        g, step = float(kwargs['g_kwh']), float(kwargs['soc_step'])
        if round(int(g / step) * step, 9) < g - LEVEL_TOL:
            raise ValueError(f'optimistic bound requires battery_kwh {g} to be a multiple of soc_step {step}')
        super().__init__(problem, station_prices, *args, **kwargs)

    # ------------------------------------------------------------------ arithmetic
    def _opt_energy(self, a_hat, level, outbound_kwh, terminal):
        """Least energy with which a continuous duty arriving with SOC <= a_hat lands in ``level``."""
        if level <= 0:
            return 0.0
        floor_soc = self.grid[level - 1] + (0.0 if terminal else float(outbound_kwh))
        return round(max(0.0, floor_soc - a_hat), 9)

    def _charge_levels(self, a_hat, outbound_kwh, terminal):
        """Range of target levels that a continuous duty can be mapped to (see module docstring)."""
        top = len(self.grid) - 1
        if terminal:
            return min(floor_index(self.grid, a_hat) + 1, top), top
        if self.g - outbound_kwh < -LEVEL_TOL:
            return 1, 0
        high = ceil_level(self.grid, self.g - outbound_kwh)
        low = min(max(floor_index(self.grid, a_hat - outbound_kwh) + 1, 0), high)
        return low, high

    # ------------------------------------------------------------------ arc generation
    def _source_candidates(self):
        for trip, (travel, deadhead) in sorted(self.depot_trip.items()):
            if travel > self.problem.start_min[trip] + TOL:
                continue
            level = ceil_level(self.grid, self.g - deadhead)
            node = self.trip_node.get((trip, level))
            if node is not None:
                yield node, BUS_COST_KX, trip, {
                    'kind': 'source', 'trip': trip,
                    'travel_min': travel, 'deadhead_kwh': deadhead,
                }

    def _direct_candidates(self, trip, soc_exit, depart):
        options = list(sorted(self.trip_trip.get(trip, {}).items()))
        if trip in self.trip_depot:
            options.append((None, self.trip_depot[trip]))
        for successor, (travel, deadhead) in options:
            deadline = HORIZON_MIN if successor is None else self.problem.start_min[successor]
            remaining = soc_exit - deadhead
            if depart + travel > deadline + TOL or remaining < self.reserve - TOL:
                continue
            if successor is None:
                target = self.SINK
            else:
                level = ceil_level(self.grid, remaining)
                if self.grid[level] + TOL < self.problem.trip_energy[successor] + self.reserve:
                    continue
                target = self.trip_node.get((successor, level))
                if target is None:
                    continue
            yield target, 0.0, successor, {
                'kind': 'direct', 'from_trip': trip, 'next_trip': successor,
                'travel_min': travel, 'deadhead_kwh': deadhead,
            }

    def _charge_candidates(self, trip, soc_exit, depart):
        for station, (inbound_min, inbound_kwh) in sorted(self.trip_station.get(trip, {}).items()):
            arrival = depart + inbound_min
            a_hat = soc_exit - inbound_kwh
            if a_hat < self.reserve - TOL:
                continue
            destinations = list(sorted(self.station_trip.get(station, {}).items()))
            if station in self.station_depot:
                destinations.append((None, self.station_depot[station]))
            for successor, (outbound_min, outbound_kwh) in destinations:
                deadline = HORIZON_MIN if successor is None else self.problem.start_min[successor]
                latest = float(deadline) - outbound_min
                if latest < arrival - TOL:
                    continue
                terminal = successor is None
                low, high = self._charge_levels(a_hat, outbound_kwh, terminal)
                for level in range(low, high + 1):
                    if terminal:
                        if self.grid[level] - outbound_kwh < self.reserve - TOL:
                            continue
                        target = self.SINK
                    else:
                        if self.grid[level] + TOL < self.problem.trip_energy[successor] + self.reserve:
                            continue
                        target = self.trip_node.get((successor, level))
                        if target is None:
                            continue
                    energy = self._opt_energy(a_hat, level, outbound_kwh, terminal)
                    selected = self._opt_window(station, arrival, latest, energy)
                    if selected is None:
                        break  # E_opt is nondecreasing in the level
                    energy_cost, start, end = selected
                    action = self._opt_action(trip, successor, station, arrival, latest, start, end, energy,
                                              inbound_min, outbound_min, inbound_kwh, outbound_kwh, a_hat, level)
                    cost = (CHARGE_START_COST if energy > ENERGY_TOL else 0.0) + energy_cost
                    yield target, cost, successor, action

    def _opt_window(self, station, arrival, latest, energy):
        cache_key = (station, round(arrival, 9), round(latest, 9), round(energy, 9))
        if cache_key not in self._window_cache:
            self._window_cache[cache_key] = _best_charge_window(
                station, arrival, latest, energy, event_times=self.events,
                station_prices=self.prices, charge_kw=self.power.kw(station))
        return self._window_cache[cache_key]

    @staticmethod
    def _opt_action(trip, successor, station, arrival, latest, start, end, energy, inbound_min, outbound_min,
                    inbound_kwh, outbound_kwh, a_hat, level):
        return {
            'kind': 'charge', 'from_trip': trip, 'next_trip': successor, 'station': station,
            'arrival_min': arrival, 'deadline_min': latest,
            'cst': start, 'cet': end, 'kwh': energy,
            'inbound_min': inbound_min, 'outbound_min': outbound_min,
            'inbound_kwh': inbound_kwh, 'outbound_kwh': outbound_kwh,
            'entry_level': None, 'entry_soc_upper_kwh': a_hat,
            'exit_level': level, 'optimistic': True,
        }

    def _charge_action(self, source, target, station, target_level, start=None):
        """Rebuild an optimistic charge action for an explicit station / target level."""
        _kind, trip, level = self.node_meta[source]
        successor = None if target == self.SINK else self.node_meta[target][1]
        inbound_min, inbound_kwh = self.trip_station[trip][station]
        outbound_min, outbound_kwh = (self.station_depot[station] if successor is None
                                      else self.station_trip[station][successor])
        arrival = float(self.problem.end_min[trip]) + inbound_min
        deadline = HORIZON_MIN if successor is None else self.problem.start_min[successor]
        latest = float(deadline) - outbound_min
        a_hat = self.grid[level] - self.problem.trip_energy[trip] - inbound_kwh
        energy = self._opt_energy(a_hat, int(target_level), outbound_kwh, successor is None)
        duration = energy * 60.0 / self.power.kw(station)
        return self._opt_action(trip, successor, station, arrival, latest, start,
                                None if start is None else start + duration, energy, inbound_min,
                                outbound_min, inbound_kwh, outbound_kwh, a_hat, int(target_level))

    def _edge_action(self, source, target):
        if self.arc_mode == 'explicit' or source == 0:
            return super()._edge_action(source, target)
        key = (int(source), int(target))
        cached = self._selected_action_cache.get(key)
        if cached is not None:
            return cached
        start, end = self._arc_slices[source]
        relative = np.flatnonzero(self._arc_targets_np[start:end] == int(target))
        if len(relative) != 1:
            raise RuntimeError(f'missing lazy optimistic edge {source}->{target}')
        recipe = int(self._arc_recipes_np[start + int(relative[0])])
        if recipe == 0:
            return super()._edge_action(source, target)
        station_index, target_level = divmod(recipe - 1, len(self.grid))
        action = self._charge_action(source, target, STATIONS[station_index], target_level)
        selected = self._opt_window(action['station'], action['arrival_min'], action['deadline_min'], action['kwh'])
        if selected is None:
            raise RuntimeError(f'cannot reconstruct optimistic window for {source}->{target}')
        action['cst'], action['cet'] = selected[1], selected[2]
        self._selected_action_cache[key] = action
        return action

    # ------------------------------------------------------------------ records
    def _record(self, actions):
        """Optimistic column record.  Replays the optimistic SOC arithmetic (never physical replay)."""
        if not actions or actions[0]['kind'] != 'source':
            raise RuntimeError('optimistic route must start with a source action')
        trips = [actions[0]['trip']] + [a['next_trip'] for a in actions[1:] if a.get('next_trip') is not None]
        route_nodes = [DEPOT, trips[0]]
        stops = {'stations': [], 'cst': [], 'cet': [], 'kwh': []}
        cost = float(BUS_COST_KX)
        trip = trips[0]
        level = ceil_level(self.grid, self.g - actions[0]['deadhead_kwh'])
        credit = None
        for action in actions[1:]:
            if credit is not None:
                raise RuntimeError('optimistic route continues after the depot')
            successor = action.get('next_trip')
            soc_exit = self.grid[level] - self.problem.trip_energy[trip]
            if action['kind'] == 'direct':
                remaining = soc_exit - action['deadhead_kwh']
                if remaining < self.reserve - 1e-6:
                    raise RuntimeError('optimistic replay below reserve on a direct arc')
                if successor is None:
                    credit = remaining
                else:
                    level = ceil_level(self.grid, remaining)
            elif action['kind'] == 'charge':
                a_hat = soc_exit - action['inbound_kwh']
                if a_hat < self.reserve - 1e-6:
                    raise RuntimeError('optimistic replay below reserve at a station')
                exit_level = int(action['exit_level'])
                energy = self._opt_energy(a_hat, exit_level, action['outbound_kwh'], successor is None)
                if abs(energy - float(action['kwh'])) > 1e-6:
                    raise RuntimeError(f'optimistic charge energy mismatch {energy} != {action["kwh"]}')
                duration = energy * 60.0 / self.power.kw(action['station'])
                cst, cet = float(action['cst']), float(action['cet'])
                if (cst < action['arrival_min'] - 1e-6 or cet > action['deadline_min'] + 1e-6
                        or abs(cet - cst - duration) > 1e-6):
                    raise RuntimeError('optimistic charging window outside the dwell or of wrong length')
                route_nodes.append(action['station'])
                if energy > ENERGY_TOL:
                    stops['stations'].append(action['station'])
                    stops['cst'].append(cst)
                    stops['cet'].append(cet)
                    stops['kwh'].append(energy)
                    cost += CHARGE_START_COST + _window_cost(action['station'], cst, duration, energy,
                                                             self.prices, self.power.kw(action['station']))
                if successor is None:
                    credit = self.grid[exit_level] - action['outbound_kwh']
                else:
                    level = exit_level
            else:
                raise RuntimeError(f'unexpected action kind {action["kind"]}')
            if successor is not None:
                if self.grid[level] + 1e-6 < self.problem.trip_energy[successor] + self.reserve:
                    raise RuntimeError('optimistic replay reaches a trip without its energy')
                route_nodes.append(successor)
                trip = successor
        if credit is None:
            raise RuntimeError('optimistic route does not return to the depot')
        if credit < self.reserve - 1e-6:
            raise RuntimeError('optimistic replay returns below reserve')
        route_nodes.append(DEPOT)
        return {
            'trips': trips,
            'route_nodes': route_nodes,
            'charging_stops': {k: list(v) for k, v in stops.items()},
            'expanded_grid_charging_stops': stops,
            'cost': cost,
            'expanded_grid_cost': cost,
            'continuous_realized_cost': cost,
            'optimistic_terminal_credit_kwh': float(credit),
            'optimistic_relaxation': True,
            'occupancy_rule': OCCUPANCY_RULE,
            'cost_semantics': 'optimistic_relaxation_cost_lower_bound',
            'master_cost_semantics': 'optimistic_relaxation_cost_lower_bound',
            'continuous_cost_pricing_certified': False,
            'physical_realization': {'status': 'optimistic_relaxation_not_a_schedule'},
        }

    def column_occupancy(self, record):
        return optimistic_record_occupancy(record)

    def audit_column(self, record):
        """Runner hook replacing physical replay: the column must be an optimistic record whose
        master return energy is the replayed optimistic credit."""
        if not record.get('optimistic_relaxation'):
            raise RuntimeError('non-optimistic column offered to the optimistic master')
        credit = float(record['optimistic_terminal_credit_kwh'])
        if 'terminal_energy_kwh' in record and not math.isclose(
                credit, record['terminal_energy_kwh'], abs_tol=1e-6):
            raise RuntimeError('optimistic pricing/master return-energy mismatch')
        record['terminal_energy_kwh'] = credit
        record['continuous_terminal_energy_kwh'] = credit
        return record

    def metrics(self):
        out = super().metrics()
        out.update(optimistic_relaxation=True, occupancy_rule=OCCUPANCY_RULE)
        return out


class OptimisticTerminalNetwork(OptimisticArcsMixin, TerminalEnergyNetwork):
    """Capacity-free optimistic graph (explicit or lazy); used for enumeration in tests."""


class OptimisticCapacityNetwork(OptimisticArcsMixin, CapacityTerminalNetwork):
    """Optimistic graph with exact per-call plug-dual re-costing under the strict-midpoint rule."""

    def _is_cap(self, action):
        return (action['kind'] == 'charge' and float(action['kwh']) > ENERGY_TOL
                and base_station_name(action['station']) in self.capacitated)

    def _finalize_source(self, source):
        """As CapacityTerminalNetwork._finalize_source, but capacitated alternatives that TIE the
        capacity-free floor are retained too.

        The packed arc breaks cost ties by action JSON, so a capacitated charge can be the stored
        recipe while an equally cheap capacity-free option (e.g. PARX at the same tariff) exists.  The
        base class drops such a tied alternative (``c < floor``), so under plug duals the arc is never
        re-costed yet its reconstructed action is the capacitated one, and capacity_terminal_batch
        raises 'capacity pricing cost mismatch' (reproduced in the tests on a tie fixture).  Retaining
        ties makes the arc touched when its key is hit; the segment minimum then returns the floor
        and _action_for reconstructs the capacity-free action (ties go to the floor).
        """
        EventExpandedNetwork._finalize_source(self, source)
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
            keep = [(c, a) for c, cap, a in options if cap and c <= floor + 1e-12]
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

    def _window_search(self, station, keys, index, *, real_cost=True):
        """Exact min over window starts of energy cost + strict-midpoint plug surcharge.

        f(start) = energy(start) + S(start).  energy is continuous, piecewise linear with
        breakpoints start in {60h, 60h - dur}; S is piecewise constant and LOWER semicontinuous
        (strict containment: at start = m + 0.5 row m has just left, at start = m + 0.5 - dur it
        has not yet entered).  Hence the minimum is attained on
            {arrival, latest - dur, 60h, 60h - dur, m + 0.5, m + 0.5 - dur : m active}.
        """
        P = self.power.kw(station)
        prem = float(charge_cost_premium) if real_cost else 0.0
        prefix, active = index.get(station, (None, np.zeros(0, dtype=np.int64)))
        hours = 60.0 * np.arange(int(math.ceil(H / 60.0)) + 1, dtype=np.float64)
        mid = active.astype(np.float64) + 0.5
        out_cost = np.full(len(keys), np.inf)
        out_start = np.full(len(keys), np.nan)
        n_cand = 2 + 2 * len(hours) + 2 * len(mid)
        step = max(1, CHUNK // n_cand)
        for lo_i in range(0, len(keys), step):
            k = keys[lo_i:lo_i + step]
            arr, lat, en = self.key_arrival[k], self.key_latest[k], self.key_energy[k]
            dur = en * 60.0 / P
            hi = lat - dur
            cols = [arr[:, None], hi[:, None], np.broadcast_to(hours, (len(k), len(hours))),
                    hours[None, :] - dur[:, None]]
            if len(mid):
                cols += [np.broadcast_to(mid, (len(k), len(mid))), mid[None, :] - dur[:, None]]
            C = np.concatenate(cols, axis=1)
            valid = (C >= arr[:, None] - TOL) & (C <= hi[:, None] + TOL)
            C = np.minimum(np.maximum(C, arr[:, None]), np.maximum(hi, arr)[:, None])
            end = C + dur[:, None]
            cost = (P / 60.0) * prem * (self._F(station, end) - self._F(station, C))
            if prefix is not None:
                first = np.clip(np.floor(C - 0.5 + TOL).astype(np.int64) + 1, 0, H - 1)
                last = np.clip(np.ceil(end - 0.5 - TOL).astype(np.int64) - 1, -1, H - 1)
                term = np.where(last >= first, prefix[np.maximum(last, 0) + 1] - prefix[first], 0.0)
                cost = cost + term
            cost = np.where(valid, cost, np.inf)
            j = np.argmin(cost, axis=1)
            rows = np.arange(len(k))
            out_cost[lo_i:lo_i + len(k)] = cost[rows, j]
            out_start[lo_i:lo_i + len(k)] = C[rows, j]
        return out_cost, out_start

    def best_window(self, station, arrival, latest, energy, index):
        """Scalar reference (tests): exact min over the strict-midpoint candidate set."""
        duration = float(energy) * 60.0 / self.power.kw(station)
        hi = latest - duration
        if hi < arrival - TOL:
            return None
        cands = {arrival, hi}
        for h in range(int(math.ceil(H / 60.0)) + 1):
            cands.update({60.0 * h, 60.0 * h - duration})
        prefix, active = index.get(station, (None, ()))
        for m in active:
            cands.update({float(m) + 0.5, float(m) + 0.5 - duration})
        best = None
        for t in sorted(cands):
            if t < arrival - TOL or t > hi + TOL:
                continue
            t = min(max(t, arrival), hi)
            cost = self.energy_cost(station, t, duration)
            if prefix is not None:
                first, last = optimistic_occupied_range(t, t + duration)
                first, last = max(first, 0), min(last, H - 1)
                if last >= first:
                    cost += float(prefix[last + 1] - prefix[first])
            if best is None or cost < best[0] - 1e-12:
                best = (cost, t)
        return best

    def _affected_keys(self, index):
        """Keys whose dwell (arrival, latest) strictly contains an active instant m + 0.5."""
        hits = []
        for station, (_prefix, active) in index.items():
            ids = self.keys_by_station.get(station)
            if ids is None or not len(ids) or not len(active):
                continue
            mid = active.astype(np.float64) + 0.5
            lo = np.searchsorted(mid, self.key_arrival[ids] + TOL, side='right')
            hi = np.searchsorted(mid, self.key_latest[ids] - TOL, side='left')
            hits.append(ids[hi > lo])
        return np.concatenate(hits) if hits else np.zeros(0, dtype=np.int64)
