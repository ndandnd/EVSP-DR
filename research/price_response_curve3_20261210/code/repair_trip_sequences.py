"""Deterministic ownership repair, followed by fresh time-feasible route materialization.

This module does not price, optimize charging, validate energy, or prove dispatch
feasibility. Its output is a candidate input for the independent v7 charging judge.
Only a trip's existing passenger-service owners are eligible to keep that trip.
Old deadhead-in-place occurrences and all unowned occurrences are physically absent
from the rebuilt sequences and nodes; no old charging schedule is reused.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
from collections import Counter
from collections.abc import Mapping


def _trip_list(values, label):
    if not isinstance(values, (list, tuple, set, frozenset)):
        raise ValueError(f'{label} must be a collection of trip IDs')
    values = list(values)
    if any(isinstance(t, bool) or not isinstance(t, (int, str)) for t in values):
        raise ValueError(f'{label} must contain integer or string trip IDs (not bool)')
    if len(set(values)) != len(values):
        raise ValueError(f'{label} repeats a trip')
    return values


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def canonical_plan_id(sequences):
    """Full SHA256 of the ordered trips on each bus, independent of bus labels/order.

    Empty buses do not belong to a plan. Sorting canonical JSON strings preserves
    distinctions between integer and string IDs without relying on mixed-type sort.
    """
    rows = [list(seq) for seq in sequences if seq]
    rows.sort(key=_encoded)
    return hashlib.sha256(_encoded(rows).encode('utf-8')).hexdigest()


def enumerate_repairs(records, target_trips, max_variants=64):
    """Return ``{'variants': [...], 'report': ...}``; never mutate ``records``.

    Each variant contains ``sequences``, ``ownership`` (trip -> original route
    index), full ``plan_id``, ``fleet``, ``source_route_indices`` aligned with the
    nonempty sequences, and ``empty_route_indices``. The report's ``exhaustive``
    refers only to eligible ownership assignments, not physical feasibility.

    Enumerate all assignments if their product is at most ``max_variants``.
    Otherwise try first-owner, last-owner and load-balanced ownership, followed by
    deterministically spaced mixed-radix assignments, with at most max_variants
    distinct assignments. Canonical equivalent plans are returned only once.
    Missing service, foreign trips, or repeated trips within one route raise
    ValueError. No unsuccessful downstream search proves global infeasibility.
    """
    if isinstance(max_variants, bool) or not isinstance(max_variants, int) or max_variants < 1:
        raise ValueError('max_variants must be a positive integer')
    if not isinstance(records, (list, tuple)):
        raise ValueError('records must be a list or tuple of route mappings')
    target = sorted(_trip_list(target_trips, 'target_trips'), key=_encoded)
    target_set = set(target)
    owners = {trip: [] for trip in target}
    routes, removed_deadhead = [], []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f'route {index} is not a mapping')
        if not isinstance(record.get('trips'), (list, tuple)):
            raise ValueError(f'route {index} trips must be an ordered list or tuple')
        trips = _trip_list(record['trips'], f'route {index} trips')
        foreign = set(trips) - target_set
        if foreign:
            raise ValueError(f'route {index} contains foreign trips: {sorted(foreign, key=_encoded)!r}')
        deadhead = _trip_list(record.get('deadhead_trips', []), f'route {index} deadhead_trips')
        if not set(deadhead) <= set(trips):
            raise ValueError(f'route {index} deadhead trip is absent from its trip list')
        removed_deadhead.append([t for t in trips if t in set(deadhead)])
        service = [t for t in trips if t not in set(deadhead)]
        routes.append(service)
        for trip in service:
            owners[trip].append(index)
    missing = [trip for trip in target if not owners[trip]]
    if missing:
        raise ValueError(f'missing passenger service for trips: {missing!r}')

    product = math.prod(len(owners[trip]) for trip in target)
    exhaustive = product <= max_variants
    choices = [owners[trip] for trip in target]

    def balanced_assignment():
        loads = Counter()
        assignment = {}
        # Fixed service contributes to the load before flexible ownership is chosen.
        for trip in sorted(target, key=lambda t: (len(owners[t]), _encoded(t))):
            route = min(owners[trip], key=lambda r: (loads[r], r))
            assignment[trip] = route
            loads[route] += 1
        return tuple(assignment[trip] for trip in target)

    def decode(rank):
        values = []
        for options in reversed(choices):
            rank, offset = divmod(rank, len(options))
            values.append(options[offset])
        return tuple(reversed(values))

    if exhaustive:
        candidates = [('exhaustive', assignment) for assignment in itertools.product(*choices)]
    else:
        candidates = []
        seen_assignments = set()

        def add(strategy, assignment):
            if len(candidates) < max_variants and assignment not in seen_assignments:
                seen_assignments.add(assignment)
                candidates.append((strategy, assignment))

        add('first_owner', tuple(o[0] for o in choices))
        add('last_owner', tuple(o[-1] for o in choices))
        add('balanced_load', balanced_assignment())
        if max_variants > 1:
            # Distinct spaced ranks are guaranteed because product > max_variants.
            for i in range(max_variants):
                add('spaced_ownership', decode(i * (product - 1) // (max_variants - 1)))

    variants, seen_plans = [], {}
    for strategy, assignment in candidates:
        ownership = dict(zip(target, assignment))
        kept = [[trip for trip in seq if ownership[trip] == index] for index, seq in enumerate(routes)]
        source_indices = [index for index, seq in enumerate(kept) if seq]
        sequences = [kept[index] for index in source_indices]
        plan_id = canonical_plan_id(sequences)
        if plan_id in seen_plans:
            existing = seen_plans[plan_id]
            if strategy not in existing['strategies']:
                existing['strategies'].append(strategy)
            existing['equivalent_assignments'] += 1
            continue
        variant = dict(sequences=sequences, ownership=ownership, plan_id=plan_id,
                       fleet=len(sequences), source_route_indices=source_indices,
                       empty_route_indices=[index for index, seq in enumerate(kept) if not seq],
                       strategies=[strategy], equivalent_assignments=1)
        variants.append(variant)
        seen_plans[plan_id] = variant

    report = dict(schema='trip-ownership-repair-v1', input_fleet=len(records), target_trip_count=len(target),
                  input_service_occurrences=sum(map(len, routes)),
                  duplicate_service_occurrences=sum(max(0, len(owners[t]) - 1) for t in target),
                  existing_deadhead_removed=removed_deadhead,
                  existing_deadhead_occurrences_removed=sum(map(len, removed_deadhead)),
                  assignment_product=product, assignments_evaluated=len(candidates),
                  assignment_limit=max_variants, exhaustive=exhaustive,
                  search_mode='exhaustive_assignments' if exhaustive else 'bounded_ownership_heuristics',
                  strategies=list(dict.fromkeys(strategy for strategy, _ in candidates)),
                  variants_returned=len(variants), equivalent_assignments_removed=len(candidates) - len(variants),
                  energy_feasibility_checked=False, dispatch_validated=False, infeasibility_proven=False,
                  no_survivor_interpretation='No accepted repair found among these candidates; not a global infeasibility proof.')
    return dict(variants=variants, report=report)


def materialize_records(sequences, ctx, ctp, DEPOT):
    """Build fresh judge inputs using a time-feasible option in every rebuilt gap.

    Prefer a direct option; otherwise use the lexicographically first feasible
    station. The station is a placeholder, not a fixed visit: call v7 with
    ``choice='all'`` to reoptimize station choice and charging. Stops are empty,
    including on station placeholders. No cost, terminal SOC or old occupancy is
    copied. Raise ValueError if a particular candidate has no time-feasible gap;
    this does not establish infeasibility of other ownership assignments.
    """
    if not isinstance(sequences, (list, tuple)):
        raise ValueError('sequences must be a list or tuple')
    target = set(ctx.problem.trips)
    seen, records = set(), []
    for index, values in enumerate(sequences):
        if not isinstance(values, (list, tuple)):
            raise ValueError(f'sequence {index} must be ordered')
        seq = _trip_list(values, f'sequence {index}')
        if not seq:
            raise ValueError('empty buses must be dropped by enumerate_repairs before materialization')
        if any(not ctp.is_trip(t) or t not in target for t in seq):
            raise ValueError(f'sequence {index} contains an unknown or non-trip node')
        if seen.intersection(seq):
            raise ValueError('materialization requires exactly-once trip ownership')
        seen.update(seq)
        nodes, chosen = [DEPOT], []
        ends = [DEPOT, *seq, DEPOT]
        for gap, (a, b) in enumerate(zip(ends, ends[1:])):
            depart = ctx.problem.end_min[a] if ctp.is_trip(a) else 0.0
            deadline = ctx.problem.start_min[b] if ctp.is_trip(b) else ctx.horizon
            options = ctp.gap_options(ctx, a, b, None, choice='all')
            feasible = []
            for option in options:
                numbers = (depart, deadline, option.travel_in, option.travel_out)
                if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                           for v in numbers):
                    raise ValueError(f'route {index} gap {gap}: nonfinite time option')
                if option.travel_in < 0 or option.travel_out < 0:
                    raise ValueError(f'route {index} gap {gap}: negative travel time')
                if depart + option.travel_in + option.travel_out > deadline + 1e-9:
                    continue
                if option.station is not None:
                    if not isinstance(option.station, str) or option.station == DEPOT:
                        raise ValueError(f'route {index} gap {gap}: invalid station option')
                    if not all(isinstance(v, (int, float)) and math.isfinite(v)
                               for v in (option.arrival, option.latest)):
                        raise ValueError(f'route {index} gap {gap}: nonfinite station window')
                    if option.arrival > option.latest + 1e-9:
                        continue
                feasible.append(option)
            if not feasible:
                raise ValueError(f'route {index} gap {gap} ({a!r} -> {b!r}): no time-feasible option; '
                                 'candidate rejected, not a global infeasibility proof')
            option = min(feasible, key=lambda o: (o.station is not None, str(o.station),
                                                 o.travel_in + o.travel_out, o.travel_in))
            chosen.append(option.station)
            if option.station is not None:
                nodes.append(option.station)
            nodes.append(b)
        record = dict(trips=list(seq), service_trips=list(seq), deadhead_trips=[], route_nodes=nodes,
                      charging_stops=ctp.stops_dict([]), expanded_grid_charging_stops=ctp.stops_dict([]),
                      repair_sequence_index=index,
                      repair_materialization=dict(time_feasible=True, energy_feasibility_checked=False,
                                                  gap_count=len(seq) + 1,
                                                  station_placeholder_count=sum(s is not None for s in chosen)))
        gaps = ctp.gaps_of(record)
        if len(gaps) != len(seq) + 1 or [station for station, _ in gaps] != chosen:
            raise ValueError(f'route {index}: rebuilt station-gap correspondence failed')
        records.append(record)
    if seen != target:
        raise ValueError(f'materialized sequences omit passenger trips: {sorted(target - seen, key=_encoded)!r}')
    return records
