"""--seed-joint-start: a JOINTLY plug-feasible charging plan for the seeded trip sequences (9 Dec 2026).

Why: --seed-realize gives each seed trip sequence the charging plan that is cheapest for that bus ALONE (zero plug
duals, seed_realization.py).  Under a tariff that surcharges some chargers, those per-bus plans can all move to the
same unsurcharged single-plug charger and clash, so the k seeds no longer form a feasible selection of the pool MIP,
and the fleet MIP may end its time limit without any integer solution.  This module searches one record per seed
sequence such that the records TOGETHER respect every plug row (the master's conservative 1-minute occupancy).  It
never touches the master: the caller admits the result through the ordinary add() (same physical replay audit, cost
under the CURRENT tariff) and uses the admitted columns as the fleet-MIP start.

Method, all on the solver's own network and its exact capacity pricer:
  0. The cheapest realized record per sequence; if those records are already plug-feasible together, that is the set.
  1. Sequential plug-aware realization.  Sequences are realized one at a time by
     CapacityTerminalNetwork.capacity_terminal_batch (the pricer of the column generation) with
       * trip duals +FORCE on the sequence's own trips and -FORCE on every other trip, so the shortest path is that
         exact trip sequence (the returned route is checked and rejected otherwise), and
       * a surcharge BLOCK on every plug-minute already saturated by the sequences placed before it (the dive's rule
         load >= plugs; a station with 0 plugs is blocked at every minute).
     Orders: most capacitated-charger minutes first, then conflict-driven reorderings (sequences that could not be
     placed without a conflict move to the front), then seeded shuffles, until one order places every sequence
     without conflict or the time budget ends.  A conflict-free set gets one improvement pass (each sequence
     re-realized against the others' plug use; kept only if cheaper and still conflict-free).
  2. If no order succeeds: a small selection MIP over every record generated above (at most one per sequence, trip
     rows as in the master, return-energy row, fleet cap, plug rows built as the pool MIP builds them: one row per
     plug-minute whose total possible occupancy exceeds the plug count; minimise cost).
This is a heuristic: found=False does NOT prove that no jointly plug-feasible plan exists on the solver's grid.

girowin (10 Dec 2026, solver_src_girowin_20261210): method 'giro_windows', tried between step 0 and step 1 when the
seeds carry their source plan's own charging sessions (--seed-routes files, e.g. GIRO's duties; run() keeps them
before realize_seeds drops them, source_windows below).  Every sequence j is realized ALONE (realize_blocked) with
BLOCK on every capacitated (station, minute) of the horizon EXCEPT the minutes GIRO's own sessions of sequence j
occupy (master's conservative rule, record_occupancy); stations with 0 plugs stay blocked; uncapacitated stations
(PARX) are free.  A record is accepted only if its plug occupancy is contained in its own GIRO minutes (count per
(station, minute) at most GIRO's count).  GIRO's own sessions do not overload any plug row (measured, diag_seed), so
records charging only inside their own GIRO minutes are jointly plug-feasible by construction.  Charging power is the
MODEL's (net.power): constant power (240 kW terminals, PARX 60 kW) in the historical trees, where GIRO's recorded
sessions imply more (median ~279 kW) and a window may give less energy than GIRO got there; under --charge-curve giro
(curve trees) the terminals follow GIRO's step SOC curve, which reproduces GIRO's sessions up to a 45 s setup at
3127L/7880C/JON_A that the model omits (our charging is then slightly faster than GIRO's in the same window).  The
report compares the kWh.  If every sequence is placed, the usual finish check (no overload, return-energy target,
fleet cap) decides; otherwise the sequential search below runs unchanged.
The accepted records are admitted next to the ordinary (moved) matched seeds, which stay in the pool.

curve2 (10 Dec 2026, solver_src_curve2_20261210, built on solver_src_curve_20261210):
  * PARTIAL ADMISSION.  Every GIRO-timed copy that is placed (its record charges at capacitated stations only inside
    its own GIRO minutes, audited by realize_blocked) is handed to the caller through ``giro_placed`` (a list of
    (sequence index, record)) and admitted as an ordinary column (admit_giro_copies, through the master's add()),
    EVEN WHEN other GIRO routes cannot be placed.  So the pool keeps one unmoved copy of GIRO's schedule next to
    the moved (matched) seeds.  Before curve2 the method was all-or-nothing (a single unplaced route kept every
    GIRO-timed copy out of the pool).  The COMPLETE set, when all are placed and pass finish(), is still returned as
    the joint start (method 'giro_windows', the fleet-MIP start) exactly as before.
  * ORDER.  giro_windows is tried BEFORE the 'matched_seeds_already_jointly_feasible' early return (so the unmoved
    copies always enter); if it passes it is the start, else the matched early return / sequential search follow.
    It is also tried when the seed set is not applicable (copies admitted; never a start then).
  * BUDGETS.  giro_windows has its own budget (``giro_seconds``, --seed-giro-seconds, default 600) and the
    sequential search keeps its full ``seconds`` (--seed-joint-seconds), started after the giro attempt ends; both
    are spent inside --cg-seconds.  The deadline is checked before every route's pricing call (a single call is not
    interrupted).
  * CURVE.  The window minutes are GIRO's RECORDED cst/cet (no power model enters them).  The placed records come
    from CapacityTerminalNetwork.capacity_terminal_batch, which on a curve graph searches windows with the curve
    durations (_window_search_curve) and builds actions with cet = cst + curve profile duration (_charge_action),
    so the subset test compares GIRO's minutes with curve-timed charging.
"""
from __future__ import annotations

import os
import random
import time
import traceback
from collections import defaultdict

from capacity_event_pricer import H, record_occupancy
from config import BUS_COST_KX
from utils_v2 import base_station_name

FORCE = 1e9      # |trip dual| forcing a sequence; above any route cost + blocked surcharges (route cost ~ 1e5)
BLOCK = 1e5      # surcharge per saturated plug-minute; above any real charging-cost difference
MAX_ORDERS = 200


class _OutOfTime(Exception):
    pass


def _plug_occupancy(occupancy, plugs, record):
    """{(station, minute): count} at capacitated stations only (exactly the keys add() gives plug rows)."""
    return {k: c for k, c in occupancy(record).items() if plugs.get(k[0]) is not None}


def _overloaded(plugs, occupancies):
    load = defaultdict(int)
    for occ in occupancies:
        for k, c in occ.items():
            load[k] += c
    return {k: v for k, v in load.items() if v > plugs[k[0]]}


def realize_blocked(net, trips, surcharge, audit):
    """Cheapest record serving exactly ``trips`` in order under per-minute plug surcharges, or None."""
    own = set(trips)
    duals = {t: (FORCE if t in own else -FORCE) for t in net.problem.trips}
    batch = net.capacity_terminal_batch(duals, surcharge, terminal_dual=0.0, route_dual=0.0,
                                        objective='combined-cost', limit=1)
    for item in batch:
        record = item['record']
        if tuple(record['trips']) == tuple(trips):
            record.pop('capacity_occupancy', None)  # add() recomputes it, as for every admitted column
            return audit(dict(record))
    return None


# --------------------------------------------------------------------------- girowin: 'giro_windows'
def _sessions(stops):
    """[(base station, cst, cet, kwh)] of a charging_stops dict (realized kWh; 0 where absent)."""
    stops = stops or {}
    stations = list(stops.get('stations', []))
    kwh = list(stops.get('kwh', stops.get('energy', [])))
    kwh += [0.0] * (len(stations) - len(kwh))
    return [(base_station_name(s), float(a), float(e), float(k))
            for s, a, e, k in zip(stations, stops.get('cst', []), stops.get('cet', []), kwh)]


def source_windows(routes, plugs):
    """{trip tuple: window} for the seed routes that carry their source plan's own sessions (``source_charging_stops``,
    kept by seed_realization.map_routes(keep_charging=True)).  ``window``: 'minutes' {(base station, minute): count}
    at CAPACITATED stations under the master's conservative rule (record_occupancy), plus GIRO's sessions and kWh.
    The first route of a repeated trip sequence wins (counted).  Pure bookkeeping; no network needed."""
    windows, repeated = {}, 0
    for route in routes:
        stops = route.get('source_charging_stops')
        trips = tuple(route.get('trips') or ())
        if not stops or not trips:
            continue
        if trips in windows:
            repeated += 1
            continue
        occ = record_occupancy({'charging_stops': stops})
        sessions = _sessions(stops)
        windows[trips] = dict(
            minutes={k: c for k, c in occ.items() if plugs.get(k[0]) is not None},
            sessions=[dict(station=s, cst=a, cet=e, kwh=k) for s, a, e, k in sessions],
            kwh_capacitated=sum(k for s, _a, _e, k in sessions if plugs.get(s) is not None),
            kwh_uncapacitated=sum(k for s, _a, _e, k in sessions if plugs.get(s) is None))
    return dict(windows=windows, repeated_sequences_ignored=repeated)


def _record_kwh(record, own, plugs):
    """Charged kWh of ``record`` split: inside its own GIRO minutes / outside them (capacitated) / uncapacitated.
    Reads the SAME stop list as record_occupancy (and so the plug rows / subset check): expanded-grid stops first
    (review 10 Dec: realized columns carry identical times in both lists but grid vs continuous kWh)."""
    stops = record.get('expanded_grid_charging_stops') or record.get('charging_stops') or {}
    out = dict(inside_giro_minutes=0.0, capacitated_outside_giro_minutes=0.0, uncapacitated=0.0)
    for s, a, e, k in _sessions(stops):
        if plugs.get(s) is None:
            out['uncapacitated'] += k
            continue
        minutes = record_occupancy({'charging_stops': {'stations': [s], 'cst': [a], 'cet': [e]}})
        inside = all(m in own for m in minutes)
        out['inside_giro_minutes' if inside else 'capacitated_outside_giro_minutes'] += k
    return {key: round(v, 4) for key, v in out.items()}


def _safe_kwh(record, own, plugs):
    """_record_kwh for the report only: a malformed field must not end the placement attempt."""
    try:
        return _record_kwh(record, own, plugs)
    except Exception as error:  # noqa: BLE001 - report-only
        return dict(kwh_error=f'{type(error).__name__}: {str(error)[:200]}')


def giro_window_records(net, sequences, windows, *, occupancy, audit, plugs, deadline, cheapest=None,
                        placed_out=None):
    """One record per sequence that charges at capacitated stations ONLY inside that sequence's own GIRO minutes.

    Returns (records in ``sequences`` order or None if any sequence is not placed, report).  Never raises: an
    unexpected error ends the attempt with report['error'] (records None), so the caller falls through.
    curve2: ``placed_out`` (a list, optional) receives (index, record) for EVERY placed sequence as soon as it is
    placed, so the caller can admit the placed copies whatever happens to the rest of the attempt."""
    rep = dict(tried=True, sequences=len(sequences), placed=0, all_placed=False, per_sequence=[],
               rule='BLOCK on every capacitated (station, minute) except the sequence\'s own GIRO minutes; '
                    '0-plug stations blocked; uncapacitated stations free; accept iff plug occupancy <= own GIRO '
                    'count at every (station, minute)')
    tick = time.monotonic()
    try:
        capacitated = [s for s, c in plugs.items() if c is not None]
        records = []
        for j, trips in enumerate(sequences):
            entry = dict(index=j, trips=len(trips), first_trip=trips[0] if trips else None, placed=False)
            rep['per_sequence'].append(entry)
            window = windows.get(tuple(trips))
            if window is None:
                entry['reason'] = 'no_source_charging_for_sequence'
                records.append(None)
                continue
            own = window['minutes']
            entry.update(giro_plug_minutes=len(own), giro_sessions=len(window['sessions']),
                         giro_kwh_capacitated=round(window['kwh_capacitated'], 4),
                         giro_kwh_uncapacitated=round(window['kwh_uncapacitated'], 4))
            if cheapest is not None and j < len(cheapest) and cheapest[j] is not None:
                moved = cheapest[j]
                entry.update(matched_cost=moved['cost'] - BUS_COST_KX,
                             matched_terminal_energy_kwh=moved.get('terminal_energy_kwh'),
                             matched_kwh=_safe_kwh(moved, own, plugs))
            if time.monotonic() > deadline:
                entry['reason'] = 'time_budget'
                rep['stopped'] = 'time_budget'
                records.append(None)
                continue
            surcharge = {(s, mm): BLOCK for s in capacitated for mm in range(H)
                         if plugs[s] <= 0 or (s, mm) not in own}
            t0 = time.monotonic()
            try:
                record = realize_blocked(net, trips, surcharge, audit)
            except Exception as error:  # noqa: BLE001 - pricer cost check / physical replay / anything: reported
                entry.update(reason='audit_or_pricing_error', error=f'{type(error).__name__}: {str(error)[:300]}',
                             seconds=round(time.monotonic() - t0, 3))
                records.append(None)
                continue
            entry['seconds'] = round(time.monotonic() - t0, 3)
            if record is None:
                entry['reason'] = 'no_record'
                records.append(None)
                continue
            occ = _plug_occupancy(occupancy, plugs, record)
            outside = {k: c for k, c in occ.items() if c > own.get(k, 0)}
            entry.update(cost=record['cost'] - BUS_COST_KX, terminal_energy_kwh=record.get('terminal_energy_kwh'),
                         record_plug_minutes=len(occ), kwh=_safe_kwh(record, own, plugs))
            if outside:
                entry.update(reason='record_charged_outside_giro_minutes', outside_plug_minutes=len(outside),
                             outside_stations=sorted({k[0] for k in outside}),
                             outside_first=[[s, mm] for s, mm in sorted(outside)[:6]])
                records.append(None)
                continue
            entry['placed'] = True
            rep['placed'] += 1
            records.append(record)
            if placed_out is not None:  # curve2: hand the placed copy out at once (partial admission)
                placed_out.append((j, record))
        rep['all_placed'] = bool(sequences) and all(r is not None for r in records)
        rep['seconds'] = round(time.monotonic() - tick, 3)
        return (records if rep['all_placed'] else None), rep
    except Exception:  # noqa: BLE001 - the attempt must never stop the run or the fallback search
        rep.update(all_placed=False, error=traceback.format_exc(), seconds=round(time.monotonic() - tick, 3))
        return None, rep


def admit_giro_copies(placed, add, report):
    """curve2: admit every placed GIRO-timed copy as an ordinary column through ``add`` (the master's add():
    physical replay audit, cost under the current tariff, duplicates of existing columns return False).

    ``placed``: [(sequence index, record)] as filled by giro_window_records(placed_out=...).  ``report``: the joint
    report; the counts go to report['giro_windows'] and each placed route's per_sequence entry gets 'admitted'
    ('new_column' / 'duplicate_of_pool_column' / False with 'admission_error').  Never raises.  Returns the counts.
      admitted          placed copies now in the pool (new + duplicate)
      admitted_partial  of those, the ones admitted although the GIRO set was NOT complete (all_placed false): the
                        copies the all-or-nothing rule before curve2 would have kept out of the pool"""
    giro = report.get('giro_windows') if isinstance(report.get('giro_windows'), dict) else None
    if giro is None:
        giro = report['giro_windows'] = {}
    per = {e.get('index'): e for e in giro.get('per_sequence', []) if isinstance(e, dict)}
    new = duplicate = failed = 0
    for j, record in placed or ():
        entry = per.get(j)
        try:
            ok = add(record)
        except Exception as error:  # noqa: BLE001 - one bad copy must not keep the others out
            failed += 1
            if entry is not None:
                entry.update(admitted=False, admission_error=f'{type(error).__name__}: {str(error)[:300]}')
            continue
        if ok:
            new += 1
        else:
            duplicate += 1
        if entry is not None:
            entry['admitted'] = 'new_column' if ok else 'duplicate_of_pool_column'
    admitted = new + duplicate
    counts = dict(placed=len(placed or ()), admitted=admitted, new_columns=new,
                  duplicates_of_pool_columns=duplicate, failed=failed,
                  admitted_partial=0 if giro.get('all_placed') else admitted)
    giro['admission'] = dict(counts, rule='curve2: every placed GIRO-timed copy enters the pool as an ordinary column, '
                                          'complete set or not; only the complete set (finish passed) is the start')
    giro['admitted'] = admitted
    giro['admitted_partial'] = counts['admitted_partial']
    return counts


def joint_seed_start(net, seeds, **options):
    """Returns (records or None, report).  ``seeds``: the realized seed records (one or more per sequence).
    Never raises: an unexpected error is returned in report['error'] with whatever the report already holds
    (in particular plug_conflicts_among_matched_seeds)."""
    report = {}
    try:
        return _joint_seed_start(net, seeds, report, **options)
    except Exception:  # noqa: BLE001 - the option must never stop the run
        report.update(found=False, error=traceback.format_exc())
        return None, report


def _joint_seed_start(net, seeds, report, *, occupancy, audit, plugs, trips, partition, target, fleet_cap,
                      seconds=900.0, shuffle_seed=0, giro_windows=None, giro_seconds=600.0, giro_placed=None):
    # giro_windows (girowin): source_windows(...) of the ORIGINAL seed routes, or None (method not tried).
    # curve2: giro_seconds = the giro_windows budget (separate from ``seconds``, the sequential search's);
    # giro_placed = a list receiving (index, record) of every placed GIRO-timed copy (admit_giro_copies).
    tick = time.monotonic()
    sequences, cheapest = [], {}
    for record in seeds:
        key = tuple(record['trips'])
        if key not in cheapest:
            sequences.append(key)
            cheapest[key] = record
        elif record['cost'] < cheapest[key]['cost']:
            cheapest[key] = record
    base = [cheapest[s] for s in sequences]
    base_occ = [_plug_occupancy(occupancy, plugs, r) for r in base]
    over = _overloaded(plugs, base_occ)
    report.update(method=None, sequences=len(sequences), found=False, buses=None, cost=None,
                  # diagnosis test: plug-minutes over capacity among the ordinary (cheapest) matched realizations
                  plug_conflicts_among_matched_seeds=len(over),
                  plug_conflict_excess_among_matched_seeds=sum(v - plugs[k[0]] for k, v in over.items()),
                  plug_conflict_stations_among_matched_seeds=sorted({k[0] for k in over}),
                  matched_cheapest_charging_cost=sum(r['cost'] - BUS_COST_KX for r in base),
                  settings=dict(seconds=float(seconds), giro_seconds=float(giro_seconds), force_trip_dual=FORCE,
                                block_surcharge_per_minute=BLOCK, shuffle_seed=shuffle_seed, max_orders=MAX_ORDERS),
                  heuristic='found=false does not prove that no jointly plug-feasible plan exists')

    def finish(records, method):
        report['seconds'] = time.monotonic() - tick
        if records is None:
            return None, report
        occs = [_plug_occupancy(occupancy, plugs, r) for r in records]
        energy = sum(r['terminal_energy_kwh'] for r in records)
        if _overloaded(plugs, occs) or energy < target - 1e-6 or len(records) > fleet_cap:
            report['rejected_candidate_set'] = method
            return None, report
        report.update(method=method, found=True, buses=len(records),
                      cost=sum(r['cost'] - BUS_COST_KX for r in records),
                      master_cost=sum(r['cost'] for r in records), return_energy_kwh=energy)
        return records, report

    covered = [t for s in sequences for t in s]
    missing = sorted(set(trips) - set(covered))
    applicable = not (not sequences or missing or (partition and len(covered) != len(set(covered)))
                      or len(sequences) > fleet_cap)
    if not applicable:
        # the method realizes EVERY seed sequence; it applies to seed sets that cover the trips (operator duties)
        report['not_applicable'] = dict(uncovered_trips=len(missing), sequences=len(sequences), fleet_cap=fleet_cap,
                                        overlapping_trips=len(covered) - len(set(covered)))
    # curve2: where the run goes if the giro set is not the start (the historical order after giro_windows)
    after_giro = ('none (seed set not applicable)' if not applicable else
                  'matched_seeds_already_jointly_feasible' if not over else 'sequential_plug_aware')
    report['matched_seeds_already_jointly_feasible'] = bool(applicable and not over)

    # girowin: 'giro_windows' -- each sequence charging only inside its own GIRO minutes (module docstring).
    # curve2: tried FIRST (before the matched early return and also when not applicable), with its own budget;
    # every placed copy goes to ``giro_placed`` for admission.  Any failure (a sequence not placed, the joint check,
    # an error) falls through to the historical order below.
    try:
        windows = (giro_windows or {}).get('windows') or {}
        if not windows:
            report['giro_windows'] = dict(tried=False, reason='seeds carry no source charging_stops '
                                                              '(only --seed-routes files with charging_stops do)')
        else:
            giro_deadline = time.monotonic() + float(giro_seconds)
            placed, giro_report = giro_window_records(net, sequences, windows, occupancy=occupancy, audit=audit,
                                                      plugs=plugs, deadline=giro_deadline, cheapest=base,
                                                      placed_out=giro_placed)
            giro_report['repeated_sequences_ignored'] = (giro_windows or {}).get('repeated_sequences_ignored', 0)
            giro_report['budget_seconds'] = float(giro_seconds)
            report['giro_windows'] = giro_report
            if placed is not None and not applicable:
                giro_report['joint_check'] = dict(passed=False, reason='seed set not applicable (see not_applicable)')
            elif placed is not None:
                occs = [_plug_occupancy(occupancy, plugs, r) for r in placed]
                energy = sum(r['terminal_energy_kwh'] for r in placed)
                check = dict(overloaded_plug_minutes=len(_overloaded(plugs, occs)), return_energy_kwh=energy,
                             target_kwh=target, buses=len(placed), fleet_cap=fleet_cap)
                giro_report['joint_check'] = check
                records, _ = finish(placed, 'giro_windows')
                if records is not None:
                    check['passed'] = True
                    return records, report
                check['passed'] = False
                report.pop('rejected_candidate_set', None)  # not the final outcome: the order below decides
                report.pop('seconds', None)
            else:
                giro_report['joint_check'] = dict(passed=False, reason='not every sequence placed')
            giro_report['fell_through_to'] = after_giro
    except Exception:  # noqa: BLE001 - never stop the fallback search
        report['giro_windows'] = dict(report.get('giro_windows') or {}, error=traceback.format_exc(),
                                      fell_through_to=after_giro)
        for key in ('rejected_candidate_set', 'seconds', 'master_cost', 'return_energy_kwh'):
            report.pop(key, None)  # restore the pre-attempt top level, so the order below reports alone
        report.update(method=None, found=False, buses=None, cost=None)

    if not applicable:
        return finish(None, None)
    if not over:
        return finish(base, 'matched_seeds_already_jointly_feasible')
    deadline = time.monotonic() + float(seconds)  # curve2: the sequential search's own budget starts here
    n = len(sequences)
    blocked_always = {(s, mm): BLOCK for s, c in plugs.items() if c is not None and c <= 0 for mm in range(H)}
    candidates = [{} for _ in range(n)]  # per sequence: identity -> (record, plug occupancy)
    stats = dict(orders_tried=0, pricing_calls=0, pricing_failures={}, improved_in_pass=0)
    report['sequential'] = stats

    def remember(j, record, occ):
        identity = (record['cost'], record['terminal_energy_kwh'], tuple(sorted(occ.items())))
        candidates[j].setdefault(identity, (record, occ))

    for j in range(n):
        remember(j, base[j], base_occ[j])

    def realize(j, load):
        if time.monotonic() > deadline:
            raise _OutOfTime
        surcharge = dict(blocked_always)
        surcharge.update({k: BLOCK for k, v in load.items() if v >= plugs[k[0]]})
        stats['pricing_calls'] += 1
        try:
            record = realize_blocked(net, sequences[j], surcharge, audit)
        except (RuntimeError, ValueError) as error:  # pricer cost check / physical replay: this order fails
            name = type(error).__name__
            stats['pricing_failures'][name] = stats['pricing_failures'].get(name, 0) + 1
            return None, None
        if record is None:
            stats['pricing_failures']['sequence_not_returned'] = (
                stats['pricing_failures'].get('sequence_not_returned', 0) + 1)
            return None, None
        occ = _plug_occupancy(occupancy, plugs, record)
        remember(j, record, occ)
        return record, occ

    usage = [sum(occ.values()) for occ in base_occ]
    order = sorted(range(n), key=lambda j: (-usage[j], j))
    tried, rng, found = set(), random.Random(shuffle_seed), None
    try:
        while stats['orders_tried'] < MAX_ORDERS and found is None:
            if tuple(order) in tried:
                for _ in range(100):
                    rng.shuffle(order)
                    if tuple(order) not in tried:
                        break
                else:
                    break  # (small n) every order tried
            tried.add(tuple(order))
            stats['orders_tried'] += 1
            load, placed, failed = defaultdict(int), {}, []
            for j in order:
                record, occ = realize(j, load)
                if record is None:
                    failed.append(j)
                    continue
                if any(load[k] + c > plugs[k[0]] for k, c in occ.items()):
                    failed.append(j)
                placed[j] = (record, occ)
                for k, c in occ.items():
                    load[k] += c
            if failed:
                order = failed + [j for j in order if j not in failed]
                continue
            stats['found_with_order'] = list(order)
            found = placed  # conflict-free; the pass below only swaps in cheaper records that keep it so
            for j in range(n):  # improvement pass: re-realize each sequence against the others' plug use
                others = defaultdict(int)
                for i, (_r, occ) in placed.items():
                    if i != j:
                        for k, c in occ.items():
                            others[k] += c
                record, occ = realize(j, others)
                if (record is not None and record['cost'] < placed[j][0]['cost'] - 1e-9
                        and not any(others[k] + c > plugs[k[0]] for k, c in occ.items())):
                    placed[j] = (record, occ)
                    stats['improved_in_pass'] += 1
    except _OutOfTime:
        stats['stopped'] = 'time_budget'
    stats['candidates'] = sum(len(c) for c in candidates)
    if found is not None:
        return finish([found[j][0] for j in range(n)], 'sequential_plug_aware')
    chosen, selection = _select(candidates, plugs, trips, partition, target, fleet_cap,
                                max(1.0, min(300.0, deadline - time.monotonic() + 60.0)))
    report['selection_mip'] = selection
    return finish(chosen, 'selection_mip_over_sequential_candidates')


def _select(candidates, plugs, trips, partition, target, fleet_cap, seconds):
    """Selection MIP over the generated records (at most one per sequence); the pool MIP's row rules."""
    import gurobipy as gp
    m = gp.Model('seed_joint_selection')
    m.Params.OutputFlag = 0
    m.Params.Threads = int(os.environ.get('SLURM_CPUS_PER_TASK', '1'))
    m.Params.TimeLimit = seconds
    chosen, entries = None, []
    by_trip, by_key = defaultdict(list), defaultdict(list)
    for per_sequence in candidates:
        group = []
        for record, occ in per_sequence.values():
            v = m.addVar(vtype=gp.GRB.BINARY, obj=record['cost'])
            entries.append((v, record))
            group.append(v)
            for t in record['trips']:
                by_trip[t].append(v)
            for k, c in occ.items():
                by_key[k].append((v, c))
        m.addConstr(gp.quicksum(group) <= 1)
    for t in trips:
        expr = gp.quicksum(by_trip.get(t, []))
        m.addConstr(expr == 1 if partition else expr >= 1)
    m.addConstr(gp.quicksum(r['terminal_energy_kwh'] * v for v, r in entries) >= target)
    m.addConstr(gp.quicksum(v for v, _r in entries) <= fleet_cap)
    rows = 0
    for k, items in by_key.items():
        if sum(c for _v, c in items) > plugs[k[0]]:
            m.addConstr(gp.quicksum(c * v for v, c in items) <= plugs[k[0]])
            rows += 1
    m.optimize()
    info = dict(status=m.Status, columns=len(entries), plug_rows=rows, solutions=m.SolCount)
    if m.SolCount:
        chosen = [r for v, r in entries if v.X > 0.5]
    m.dispose()
    return chosen, info
