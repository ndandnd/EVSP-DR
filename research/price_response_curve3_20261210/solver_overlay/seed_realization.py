"""Re-realize inherited seed columns under the CURRENT capacity-network physics.

A seed column carries charging windows, energies and costs from the physics it was priced under.
After a change of charging power (e.g. depot PARX 240 -> 60 kW), soc step, battery, fee or tariff
those are stale (AGENTS.md: never silently reuse columns after changing charging power).  This
module keeps ONLY each seed's trip sequence and recomputes its charging from scratch on the
current ``CapacityTerminalNetwork``:

* trips are mapped to the current instance by stable identity (``Ordered_Trip_ID``; the solver's
  trip ids are CSV row positions and shift between nested ladder instances), trips absent from
  the current instance are dropped, routes left empty are skipped;
* for each distinct sequence a dynamic program over the event graph restricted to that exact
  trip order (``_iter_sequence_arcs`` with the fixed-sequence index) gives the cheapest path to
  every (last trip, SOC level) node; every terminal option (capacity-free AND capacitated-station
  sink alternatives) is appended, giving the sequence's cost/return-energy Pareto set.  Admitted:
  'matched' (default) its cheapest member plus, per source column return energy, the cheapest
  member returning at least that much; 'frontier' all of it; 'cheapest' one route;
* every record is rebuilt by ``net._record`` (continuous realization, tariff-block cost,
  ``validate_injected_route`` under the current station power) and audited by ``audit_energy``.
  Only such records are admitted; everything else is counted with a reason.

Plug capacity is not part of the realization (zero capacity duals): capacity is enforced by the
master's plug rows exactly as for priced columns.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from event_pricer_network import _best_charge_window
from run_terminal_energy_cg import audit_energy, resolve_inputs, sha
from scale_ladder_trip_identity import identity as instance_identity

MODES = ('matched', 'frontier', 'cheapest')
# build_problem's column renames; trips are compared on these normalized fields
_RENAME = {'From1': 'SL', 'Start1': 'ST', 'End1': 'ET', 'To1': 'EL', 'Usage kWh': 'Energy used'}


# --------------------------------------------------------------------------- trip identity
def _instance_trips(path):
    """[(Ordered_Trip_ID, (SL, ST, ET, EL, energy))] in solver order (row i is solver trip i)."""
    frame = pd.read_csv(path, dtype=str).rename(columns=_RENAME).reset_index(drop=True)
    missing = {'SL', 'ST', 'ET', 'EL', 'Energy used', 'Ordered_Trip_ID'} - set(frame.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    rows = []
    for _, row in frame.iterrows():
        attrs = tuple(str(row[c]).strip() for c in ('SL', 'ST', 'ET', 'EL')) + (float(row['Energy used']),)
        rows.append((int(float(row['Ordered_Trip_ID'])), attrs))
    ids = [r[0] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f'{path}: repeated Ordered_Trip_ID')
    return rows


def instance_trip_map(source_csv, target_csv):
    """Source solver trip -> current solver trip by Ordered_Trip_ID.

    Returns (mapping, conflicts, record): mapping[source] is the current trip or None (absent);
    conflicts holds source trips whose Ordered_Trip_ID exists in both instances but whose
    location/time/energy fields differ (identity broken: such routes are rejected, not mapped).
    """
    source, target = _instance_trips(source_csv), _instance_trips(target_csv)
    position = {oid: (i, attrs) for i, (oid, attrs) in enumerate(target)}
    mapping, conflicts = {}, set()
    for i, (oid, attrs) in enumerate(source):
        hit = position.get(oid)
        if hit is None:
            mapping[i] = None
        elif hit[1][:4] != attrs[:4] or not math.isclose(hit[1][4], attrs[4], abs_tol=1e-9):
            mapping[i], conflicts = None, conflicts | {i}
        else:
            mapping[i] = hit[0]
    record = dict(identity='Ordered_Trip_ID', source_trips=len(source), target_trips=len(target),
                  source_trips_absent_from_target=sum(1 for i, v in mapping.items()
                                                      if v is None and i not in conflicts),
                  conflicting_trips=len(conflicts),
                  source_identity=instance_identity(Path(source_csv)),
                  target_identity=instance_identity(Path(target_csv)))
    return mapping, conflicts, record


def map_routes(routes, mapping=None, conflicts=(), keep_charging=False):
    """Trip lists in current solver ids (order kept); per-route rejections counted with a reason.

    mapping None = the routes already use the current instance's solver ids.
    keep_charging (girowin, 10 Dec 2026; only with --seed-joint-start): also carry the route's own
    ``charging_stops`` (station, cst, cet, kwh: the source plan's sessions, e.g. GIRO's) unchanged under
    ``source_charging_stops``.  Default False = historical output, byte-identical.  Realization ignores the key;
    seed_joint_start.source_windows reads it for the 'giro_windows' method.
    """
    mapped, reasons, dropped_routes, dropped_trips = [], Counter(), 0, 0
    for route in routes:
        trips = list(route.get('trips') or [])
        if mapping is not None:
            if any(t in conflicts for t in trips):
                reasons['trip_identity_conflict'] += 1
                continue
            if any(t not in mapping for t in trips):
                reasons['trip_not_in_source_instance'] += 1
                continue
            kept = [mapping[t] for t in trips if mapping[t] is not None]
            if kept and len(kept) < len(trips):
                dropped_routes += 1
                dropped_trips += len(trips) - len(kept)
            trips = kept
        if not trips:
            reasons['empty_after_mapping'] += 1
            continue
        mapped.append({'trips': trips, **({'terminal_energy_kwh': route['terminal_energy_kwh']}
                                          if route.get('terminal_energy_kwh') is not None else {}),
                       **({'source_charging_stops': json.loads(json.dumps(route['charging_stops']))}
                          if keep_charging and route.get('charging_stops') else {})})
    stats = dict(routes_in=len(routes), routes_mapped=len(mapped),
                 routes_with_dropped_trips=dropped_routes, dropped_trip_occurrences=dropped_trips,
                 mapping_rejections=dict(sorted(reasons.items())))
    return mapped, stats


# --------------------------------------------------------------------------- previous-run columns
def _canonical(record):
    return json.dumps(record, sort_keys=True, separators=(',', ':'))


def load_run_seeds(run_dir, scope='selected', source_csv=None):
    """Routes of a previous capacity-CG run, hash-authenticated, plus provenance.

    columns.jsonl must match a recorded hash: ``columns_sha256`` (taken after CG) or
    ``integer_pricing.columns_sha256_after``.  Columns appended later without a recorded hash
    (dive) are excluded: then only the first ``columns`` lines are used, if they reproduce
    ``columns_sha256``.  selected_routes.json carries no recorded hash; each selected record must
    appear verbatim among the authenticated columns.  The source instance CSV (recorded path, or
    ``source_csv``) must match the run's recorded input hash.
    """
    if scope not in ('selected', 'pool'):
        raise ValueError(f'unknown seed scope {scope!r}')
    run_dir = Path(run_dir)
    summary_path = run_dir / 'summary.json'
    summary = json.loads(summary_path.read_text())
    raw = (run_dir / 'columns.jsonl').read_bytes()
    lines = raw.splitlines(keepends=True)
    full = hashlib.sha256(raw).hexdigest()
    recorded = {'columns_sha256': summary.get('columns_sha256'),
                'integer_pricing.columns_sha256_after': (summary.get('integer_pricing') or {}).get(
                    'columns_sha256_after')}
    matched = [field for field, value in recorded.items() if value and value == full]
    if matched:
        used, authentication = lines, dict(columns_hash_field=matched[0], columns_scope='full_file')
    else:
        count = summary.get('columns')
        prefix = lines[:count] if isinstance(count, int) else []
        if not prefix or hashlib.sha256(b''.join(prefix)).hexdigest() != summary.get('columns_sha256'):
            raise ValueError(f'{run_dir}/columns.jsonl matches no recorded hash')
        used, authentication = prefix, dict(columns_hash_field='columns_sha256', columns_scope='cg_prefix',
                                            unauthenticated_tail_lines=len(lines) - len(prefix))
    columns = [json.loads(line) for line in used]
    provenance = dict(kind='previous_run', run_dir=str(run_dir), scope=scope,
                      summary_sha256=sha(summary_path), columns_file_sha256=full,
                      authenticated_columns=len(columns), **authentication,
                      source_physics=summary.get('physics'),
                      source_cg_stop=summary.get('cg_stop'))
    if scope == 'selected':
        selected_path = run_dir / 'selected_routes.json'
        routes = json.loads(selected_path.read_text())
        known = {_canonical(c) for c in columns}
        if any(_canonical(r) not in known for r in routes):
            raise ValueError(f'{selected_path} has routes absent from the authenticated columns')
        provenance.update(selected_routes_sha256=sha(selected_path),
                          selected_authentication='each record verbatim in authenticated columns.jsonl')
    else:
        routes = columns
    _data, instance, _tariff = resolve_inputs(summary)
    expected = next((h for k, h in summary['input_hashes'].items() if Path(k) == Path(instance)), None)
    if expected is None:
        raise ValueError(f'{summary_path}: no recorded hash for source instance {instance}')
    read = Path(source_csv) if source_csv else instance
    if sha(read) != expected:
        raise ValueError(f'source instance {read} does not match the recorded hash of {instance}')
    provenance.update(source_instance=str(instance), source_instance_read=str(read),
                      source_instance_sha256=expected)
    return routes, read, provenance


# --------------------------------------------------------------------------- realization
def capacitated_terminal_index(net):
    """node -> indices of its capacitated-station sink alternatives (CapacityTerminalNetwork)."""
    index = {}
    for i, node in enumerate(np.asarray(getattr(net, 't_src', ())).tolist()):
        index.setdefault(int(node), []).append(i)
    return index


def _capacitated_terminal_action(net, node, i):
    kid = int(net.t_key[i])
    station = net.t_station[i]
    if hasattr(net, '_curve_station') and net._curve_station(station):
        # curve copy: SOC-curve key -> the graph build's own entry-SOC-aware window
        selected = net._key_base_window(kid, station)
    else:
        selected = _best_charge_window(station, float(net.key_arrival[kid]), float(net.key_latest[kid]),
                                       float(net.key_energy[kid]), event_times=net.events,
                                       station_prices=net.prices, charge_kw=net.power.kw(station))
    if selected is None:
        return None
    return net._charge_action(node, net.SINK, station, int(net.t_exit[i]), float(selected[1]))


def sequence_frontier(net, trips, *, cap_terminals=None, mode='frontier', source_energies=()):
    """Routes serving exactly ``trips`` in order on the current graph, from its cost/return-energy
    Pareto set: all of it ('frontier'), its cheapest member ('cheapest'), or the cheapest member
    plus, per source return energy, the cheapest member returning at least that much ('matched').

    Returns (records, failures) where failures is a Counter of per-candidate rejection reasons.
    Requires ``net.set_fixed_sequence_index(True)`` for speed; correctness does not depend on it
    (targets are filtered by trip).
    """
    trips = tuple(trips)
    meta = net.node_meta

    def on(node, trip):
        return meta[node][0] == 'trip' and meta[node][1] == trip

    current = {}
    for target, cost in net._iter_sequence_arcs(0, trips[0]):
        if on(target, trips[0]):
            candidate = (cost, ((0, target),))
            if target not in current or candidate < current[target]:
                current[target] = candidate
    for trip in trips[1:]:
        following = {}
        for source, (cost, edges) in current.items():
            for target, edge_cost in net._iter_sequence_arcs(source, trip):
                if not on(target, trip):
                    continue
                candidate = (cost + edge_cost, edges + ((source, target),))
                if target not in following or candidate < following[target]:
                    following[target] = candidate
        current = following
        if not current:
            break
    candidates = []
    for node, (cost, edges) in current.items():
        for sink_cost, energy, action in net.terminal_options.get(node, []):
            candidates.append((cost + sink_cost, -energy, edges, node, action))
        for i in (cap_terminals or {}).get(node, ()):
            candidates.append((cost + float(net.t_base[i]), -float(net.t_energy[i]), edges, node, ('cap', i)))
    candidates.sort(key=lambda c: (c[0], c[1], c[2]))
    failures, built = Counter(), {}

    def realize(i):
        """Record of candidate i (memoized), or None with the failure counted."""
        if i in built:
            return built[i]
        cost, neg_energy, edges, node, action = candidates[i]
        built[i] = None
        if isinstance(action, tuple):
            action = _capacitated_terminal_action(net, node, action[1])
            if action is None:
                failures['terminal_window_missing'] += 1
                return None
        try:
            record = net._record([net._edge_action(s, t) for s, t in edges] + [action])
            if not math.isclose(record['cost'], cost, abs_tol=1e-5, rel_tol=1e-9):
                failures['graph_record_cost_mismatch'] += 1
                return None
            record['terminal_energy_kwh'] = -neg_energy
            built[i] = audit_energy(net, record)
        except (RuntimeError, ValueError):
            failures['replay_failed'] += 1
        return built[i]

    chosen = []
    if mode == 'frontier':  # every realizable cost/return-energy Pareto point
        best_energy = -math.inf
        for i, candidate in enumerate(candidates):
            if -candidate[1] > best_energy + 1e-9 and realize(i) is not None:
                best_energy = -candidate[1]
                chosen.append(i)
    else:
        cheapest = next((i for i in range(len(candidates)) if realize(i) is not None), None)
        chosen = [] if cheapest is None else [cheapest]
        if mode == 'matched' and cheapest is not None:
            # for each source return energy: the cheapest route returning at least as much, else the
            # route returning the most
            for target in sorted(set(source_energies or ())):
                hit = next((i for i, c in enumerate(candidates)
                            if -c[1] >= target - 1e-9 and realize(i) is not None), None)
                if hit is None:
                    hit = next(i for i in sorted(range(len(candidates)),
                                                 key=lambda i: (candidates[i][1], candidates[i][0], i))
                               if realize(i) is not None)
                if hit not in chosen:
                    chosen.append(hit)
            chosen.sort()
    return [built[i] for i in chosen], failures


def realize_seeds(net, routes, *, mode='matched'):
    """Realize every distinct trip sequence of ``routes`` (current solver ids) on ``net``.

    Returns (records, report).  Records carry ``seed_realization`` provenance; trips not in the
    current network, repeated trips and sequences without a valid realization are rejected.
    """
    if mode not in MODES:
        raise ValueError(f'unknown seed realization mode {mode!r}')
    net.set_fixed_sequence_index(True)  # O(nodes) trip bounds; pricing traversal unchanged
    cap_terminals = capacitated_terminal_index(net)
    sequences, route_reasons, duplicates = [], Counter(), 0
    seen = {}  # sequence -> source return energies (mode 'matched')
    for route in routes:
        trips = tuple(route.get('trips') or ())
        if not trips:
            route_reasons['empty_route'] += 1
        elif len(set(trips)) != len(trips):
            route_reasons['repeated_trip'] += 1
        elif any(t not in net.trip_position for t in trips):
            route_reasons['trip_not_in_current_instance'] += 1
        else:
            if trips in seen:
                duplicates += 1
            else:
                seen[trips] = []
                sequences.append(trips)
            if route.get('terminal_energy_kwh') is not None:
                seen[trips].append(float(route['terminal_energy_kwh']))
    records, sequence_reasons, failures, realized = [], Counter(), Counter(), 0
    for trips in sequences:
        found, failed = sequence_frontier(net, trips, cap_terminals=cap_terminals, mode=mode,
                                          source_energies=seen[trips])
        failures.update(failed)
        if not found:
            sequence_reasons['replay_failed' if failed else 'no_feasible_realization'] += 1
            continue
        realized += 1
        for record in found:
            record['seed_realization'] = dict(mode=mode, sequence_records=len(found))
        records.extend(found)
    report = dict(mode=mode, seed_routes_in=len(routes),
                  route_rejections=dict(sorted(route_reasons.items())),
                  duplicate_sequences=duplicates, unique_sequences=len(sequences),
                  sequences_realized=realized, sequences_rejected=len(sequences) - realized,
                  sequence_rejections=dict(sorted(sequence_reasons.items())),
                  candidate_failures=dict(sorted(failures.items())),
                  realized_records=len(records),
                  physics='current network: station power, soc step, battery, fee, tariff, terminal options; '
                          'zero plug duals (capacity enforced by master plug rows)')
    return records, report
