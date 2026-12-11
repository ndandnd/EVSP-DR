"""Independent, solver-free accounting for the curve analysis overlay.

This module deliberately imports neither the judge's curve helpers nor the old
sweep analysis.  Optimal means a certified fixed-sequence MILP, not a routing
certificate.  The 1e-4 selection tolerance is a reporting policy, not MIPGap.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

LEVELS = (0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100, 150, 200)
INSTANCES = ('C_c2_k05', 'C_c4_k05', 'C_c5_k05', 'C_c6_k05', 'E_a5_k05',
             'E_a7_k05', 'E_b2_k05', 'E_b4_k05', 'E_b7_k05')
BASE_USD = .0992
KWH_PER_KM = 2.
KW = (371.5, 357., 342.5, 328., 313.5, 299., 284.5, 270., 150., 120.)
KW_3127 = KW[:7] + (271.,) + KW[8:]
PLUGS = {'2190L': 1, '4808': 1, '7880C': 1, 'JON_A': 1, '3127L': 2, 'PARX': None}
DHD_SHA = '5993e922c671f053611635578b32a1be13bab87b3b5fd8c02b699b81fe0eb66c'


class Blocked(ValueError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_read(path):
    def bad(x):
        raise Blocked('Nonfinite JSON number: ' + x)
    return json.loads(Path(path).read_text(), parse_constant=bad)


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def csv_read(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def csv_write(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as stream:
        out = csv.DictWriter(stream, fieldnames=fields)
        out.writeheader()
        out.writerows(rows)


def authenticate_adapter_exports(root):
    """Require the full-campaign adapter commit point and unchanged exports."""
    root = Path(root)
    report = json_read(root / 'adapter_report.json')
    if report.get('publication_ready') is not True:
        raise Blocked('Adapter is not publication_ready; collection is incomplete, timed, rejected, or unauthenticated')
    if (report.get('schema') != 'curve-collection-adapter-v1' or report.get('evaluation_curve') != 'giro'
            or report.get('fixed_fleet') != 5 or report.get('family') != 'fpC'
            or set(report.get('requested_instances', [])) != set(INSTANCES)
            or report.get('price_levels') != list(LEVELS) or report.get('evaluation_max_trip2trip') != 57.):
        raise Blocked('Adapter receipt does not describe the required full campaign and physics')
    hashes = report.get('output_sha256') or {}
    actual_rows = {str(p.relative_to(root)) for p in (root / 'rows_sweep_curve').glob('*/*.jsonl')}
    if not actual_rows or actual_rows != {p for p in hashes if p.startswith('rows_sweep_curve/') and p.endswith('.jsonl')}:
        raise Blocked('Adapter row inventory differs from its authenticated output list')
    for relative, expected in hashes.items():
        path = root / relative
        # Symlinks to original, immutable accepted rows are permitted in the
        # pipeline's private comparison view; lexical path escape is not.
        if Path(relative).is_absolute() or '..' in Path(relative).parts or not path.is_file() or sha(path) != expected:
            raise Blocked('Adapter output changed after adaptation: ' + relative)
    required = {'sweep_provenance_curve.csv', 'runs_table_curve.csv', 'provenance_origins_curve.jsonl'}
    if not required <= set(hashes):
        raise Blocked('Adapter receipt omits provenance/run-table hashes')
    return report


def number(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise Blocked('Invalid finite number: ' + name)
    return float(x)


def close(actual, expected, name, atol=1e-4, rtol=1e-7):
    actual, expected = number(actual, name), number(expected, name)
    if abs(actual - expected) > atol + rtol * max(abs(actual), abs(expected)):
        raise Blocked(f'{name}: {actual:.12g} != {expected:.12g}')


def valid_row(row, inst, *, curve=False):
    m, sched = row.get('milp') or {}, row.get('schedule') or []
    if row.get('inst') != inst or row.get('buses') != 5 or len(sched) != 5:
        raise Blocked('Wrong instance/fleet or absent schedule')
    if m.get('optimal') is not True or row.get('replay_valid') is not True or row.get('exact_once') is not True:
        raise Blocked('Missing fixed-sequence proof / replay / exactly-once check')
    if row.get('day_matches_model') is not True or abs(number(row.get('plug_overload_minutes'), 'plug overload')) > 1e-6:
        raise Blocked('Bill or capacity gate failed')
    listed, traversed = [], []
    for bus in sched:
        trips = bus.get('trips', [])
        physical = [n for n in bus.get('route_nodes', []) if type(n) is int]
        if physical != trips:
            raise Blocked('Trip metadata differs from the physical route')
        listed += trips
        traversed += physical
    if not listed or len(listed) != len(set(listed)) or Counter(listed) != Counter(traversed):
        raise Blocked('Not exactly once')
    for k in ('day_cost', 'exposure', 'deadhead_kwh'):
        number(m.get(k), k)
    charged = number(row.get('charged_kwh'), 'charged_kwh')
    if charged <= 0 or m['exposure'] < -1e-5 or m['exposure'] > charged + 1e-3:
        raise Blocked('Invalid charged energy / literal exposure')
    if row.get('fee') != 0 or row.get('dh_scale') != 1 or row.get('trip_scale') != 1 or row.get('night') != 'none':
        raise Blocked('Analysis requires the recorded fee-zero, unscaled, day-electricity setting')
    close(m['day_cost'], BASE_USD * (charged + row['theta'] * m['exposure']), 'bill identity')
    close(row.get('total_cost'), m['day_cost'], 'published/model bill')
    if curve:
        p = row.get('physics') or {}
        if row.get('v') != 7 or row.get('accepted') is not True or p.get('charge_curve') != 'giro':
            raise Blocked('New results must be accepted native v7 curve rows')
        if p.get('battery_kwh') != 240 or p.get('depot_kw') != 60 or p.get('start_full') is not True:
            raise Blocked('Unexpected battery/depot/initial condition')
        if tuple(p.get('curve_kw', [])) != KW or tuple(p.get('curve_kw_3127L', [])) != KW_3127:
            raise Blocked('Unauthenticated charging curve')
    return row


def load_pools(folder, *, curve=False, instances=INSTANCES, strict=False):
    """Return complete pools only, and explicit rejected/missing-cell diagnostics.

    Historical incomplete plans are excluded as in the original published pool;
    new adapter output must have no incomplete or rejected cells at all.
    """
    folder, pools, issues, source_hashes = Path(folder), {}, [], {}
    for inst in instances:
        plans = {}
        for path in sorted((folder / inst).glob('*.jsonl')):
            source_hashes[str(path.resolve())] = sha(path)
            cells = {}
            for n, line in enumerate(path.read_text().splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    prefix = f'fpC-{inst}_'
                    if not row.get('price_id', '').startswith(prefix):
                        continue
                    level = int(row['price_id'][len(prefix):])
                    if level not in LEVELS:
                        raise Blocked('Unexpected price level')
                    close(row.get('theta'), level / 100., 'price level', atol=1e-10)
                    valid_row(row, inst, curve=curve)
                    if level in cells:
                        if curve:
                            raise Blocked('Duplicate price cell')
                        issues.append({'inst': inst, 'plan': path.stem, 'line': n,
                                       'reason': 'Historical duplicate valid cell: choose minimum-bill copy, stable on exact ties'})
                        if row['milp']['day_cost'] >= cells[level]['milp']['day_cost']:
                            continue
                    cells[level] = row
                except (ValueError, KeyError, TypeError) as exc:
                    issues.append({'inst': inst, 'plan': path.stem, 'line': n, 'reason': str(exc)})
            missing = sorted(set(LEVELS) - set(cells))
            if missing:
                issues.append({'inst': inst, 'plan': path.stem, 'missing_levels': missing})
            else:
                plans[path.stem] = cells
        if 'giro' not in plans:
            issues.append({'inst': inst, 'reason': 'No complete proven GIRO comparator'})
        pools[inst] = plans
    ready = all('giro' in pools[i] for i in instances) and (not strict or not issues)
    return pools, {'ready': ready, 'issues': issues, 'source_hashes': source_hashes,
                   'complete_plans': {i: len(p) for i, p in pools.items()},
                   'complete_cells': sum(len(p) * len(LEVELS) for p in pools.values())}


def provenance(path):
    return {(r['inst'], r['set']): r.get('build_pct', '') for r in csv_read(path)}


def select_pool(plans, inst, prov):
    """Independent implementation of the published baseline/stable-selection rule."""
    def rank(name):
        if name == 'giro':
            return 0, 0, name
        try:
            return 1, int(float(prov[(inst, name)])), name
        except (KeyError, ValueError):
            return 2, 0, name
    bill = lambda p, l: plans[p][l]['milp']['day_cost']
    minimum = min(bill(p, 0) for p in plans)
    flat = [p for p in plans if bill(p, 0) - minimum <= 1e-4 * (abs(bill(p, 0)) + abs(minimum))]
    low2 = min(bill(p, 2) for p in flat)
    baseline = min((p for p in flat if bill(p, 2) <= low2 + 1e-6), key=rank)
    chosen, current = {}, baseline
    for level in LEVELS:
        best = min(bill(p, level) for p in plans)
        now = bill(current, level)
        if level and now - best > 1e-4 * (abs(now) + abs(best)):
            current = min((p for p in plans if bill(p, level) <= best + 1e-6), key=rank)
        chosen[level] = current
    return baseline, chosen


def verify_selection_tables(pools, prov, tables):
    rows = csv_read(Path(tables) / 'sweep_table.csv')
    by = {(r['inst'], int(r['level_pct'])): r for r in rows}
    expected = {(i, l) for i in pools for l in LEVELS}
    if len(rows) != len(expected) or set(by) != expected:
        raise Blocked('Sweep table is not the exact requested instance × level grid')
    switches = {r['inst']: r for r in csv_read(Path(tables) / 'sweep_switch.csv')}
    for inst, plans in pools.items():
        baseline, selected = select_pool(plans, inst, prov)
        if switches[inst]['flat_best_plan'] != baseline:
            raise Blocked('Independent baseline mismatch: ' + inst)
        for level, plan in selected.items():
            r = by[inst, level]
            if r['sel_plan'] != plan:
                raise Blocked(f'Independent selection mismatch: {inst} {level}')
            close(float(r['sel_bill']), plans[plan][level]['milp']['day_cost'], 'selected bill', atol=1e-3)
    return {'status': 'verified', 'instances': len(pools), 'cells': len(expected),
            'baseline_rule': 'flat materiality tolerance, +2% bill, GIRO/build/id ties',
            'selection_relative_materiality': 1e-4, 'selection_absolute_tie_usd': 1e-6}


def session_segments(start_soc, kwh, start_min, station, physics):
    """Split at *both* SOC-band and hourly boundaries, using local analytic laws.

    Returned tuples are (start minute, end minute, clock hour, kWh). This avoids
    a constant-power allocation across a band transition within an hour.
    """
    g = float(physics['battery_kwh'])
    if start_soc < -1e-6 or kwh < -1e-8 or start_soc + kwh > g + 1e-5:
        raise Blocked('Session SOC outside battery bounds')
    powers = physics['curve_kw_3127L'] if station == '3127L' else physics['curve_kw']
    if station == 'PARX':
        powers = [physics['depot_kw']] * 10
    remaining, soc, t, out = max(0., kwh), start_soc, start_min, []
    while remaining > 1e-9:
        band = min(9, max(0, int(math.floor((soc + 1e-8) / (g / 10)))))
        rate = float(powers[band]) / 60.
        if rate <= 0:
            raise Blocked('Nonpositive charging power')
        upper = g * (band + 1) / 10
        energy = min(remaining, max(0., upper - soc))
        next_hour = (math.floor((t + 1e-9) / 60) + 1) * 60.
        energy = min(energy, max(0., next_hour - t) * rate)
        if energy <= 1e-10:
            raise Blocked('Curve integration stalled at a boundary')
        end = t + energy / rate
        out.append((t, end, min(24, int(math.floor((t + 1e-8) / 60))), energy))
        soc += energy
        remaining -= energy
        t = end
    return out


def audit_schedule(row, problem, arcs, shape):
    """Independent physical/energy/bill recount of one accepted curve schedule.

    Rebuild graph inputs externally; require matching source hashes before this
    call. No imports or functions from evaluate_blocks_v7 / Curve are used.
    """
    valid_row(row, row['inst'], curve=True)
    phys = row['physics']
    reserve = float(row['reserve'])
    trips_required = set(problem.trip_energy)
    all_trips, hourly, sessions, events = [], [], [], defaultdict(list)
    dh = consumption = charged = terminal = 0.
    for bi, bus in enumerate(row['schedule']):
        nodes, stops = bus['route_nodes'], bus['charging_stops']
        if nodes[0] != 'PARX_0' or nodes[-1] != 'PARX_0':
            raise Blocked('Route endpoints differ from depot')
        arrays = [stops[k] for k in ('stations', 'cst', 'cet', 'kwh')]
        if len({len(a) for a in arrays}) != 1:
            raise Blocked('Ragged charging arrays')
        cs, si, soc, time_now = list(zip(*arrays)), 0, float(phys['battery_kwh']), None
        for pos, (u, v) in enumerate(zip(nodes, nodes[1:]), 1):
            if u == v and isinstance(u, str):
                travel, energy = 0., 0.
            else:
                travel, energy = arcs[(u, v)]
            dh += energy
            consumption += energy
            soc -= energy
            if soc < reserve - 1e-5:
                raise Blocked('SOC below reserve on arrival')
            if type(v) is int:
                if time_now is not None and time_now + travel > problem.start_min[v] + 1e-5:
                    raise Blocked('Missed trip start')
                all_trips.append(v)
                soc -= problem.trip_energy[v]
                consumption += problem.trip_energy[v]
                if soc < reserve - 1e-5:
                    raise Blocked('SOC below reserve after trip')
                time_now = problem.end_min[v]
            elif pos < len(nodes) - 1 and si < len(cs) and cs[si][0] == v:
                _, st, en, q = cs[si]
                si += 1
                if time_now is not None and time_now + travel > st + 1e-5:
                    raise Blocked('Charging precedes arrival')
                if st < -1e-6 or en > 1560 + 1e-5 or en < st:
                    raise Blocked('Charging outside horizon')
                station = v.rsplit('_', 1)[0]
                parts = session_segments(soc, q, st, station, phys)
                end = parts[-1][1] if parts else st
                close(end, en, 'curve session end minute', atol=1e-4)
                for a, b, hour, energy_part in parts:
                    weight = shape[station][hour]
                    if weight not in (0, 1):
                        raise Blocked('Literal share requires a binary surcharge mask')
                    hourly.append(dict(bus=bi, station=station, start_min=a, end_min=b,
                                       hour=hour, kwh=energy_part, surcharge_kwh=energy_part * weight))
                sessions.append(dict(bus=bi, station=station, start_min=st, end_min=en,
                                     arrival_soc_kwh=soc, kwh=q))
                if q > 0 and en > st:
                    events[station] += [(st, 1), (en, -1)]
                soc += q
                charged += q
                time_now = en
            elif time_now is not None:
                time_now += travel
        if si != len(cs):
            raise Blocked('Unconsumed charging record')
        if time_now is not None and time_now > 1560 + 1e-5:
            raise Blocked('Route ends after horizon')
        terminal += soc
    if Counter(all_trips) != Counter({t: 1 for t in trips_required}):
        raise Blocked('Recount is not exactly once over the source instance')
    for station, evs in events.items():
        cap = PLUGS[station]
        if cap is None:
            continue
        count, previous, overload = 0, None, 0.
        for t, change in sorted(evs):
            if previous is not None and count > cap:
                overload += t - previous
            count += change
            previous = t
        if overload > 1e-5:
            raise Blocked(f'Independent plug-overload minutes at {station}: {overload}')
    exposure = sum(x['surcharge_kwh'] for x in hourly)
    bill = BASE_USD * (charged + row['theta'] * exposure)
    checks = {'charged_kwh': (charged, row['charged_kwh']), 'terminal_kwh': (terminal, row['terminal_kwh']),
              'consumption_kwh': (consumption, row['consumption_kwh']),
              'exposure': (exposure, row['milp']['exposure']), 'bill_usd': (bill, row['milp']['day_cost']),
              'deadhead_kwh': (dh, row['milp']['deadhead_kwh']),
              'closed_energy': (5 * phys['battery_kwh'] + charged - consumption, terminal)}
    for name, pair in checks.items():
        close(*pair, name, atol=1e-3)
    for station in PLUGS:
        close(sum(x['kwh'] for x in hourly if x['station'] == station),
              row['station_kwh'].get(station, 0.), 'station energy ' + station, atol=1e-3)
    return dict(status='verified', charged_kwh=charged, surcharge_kwh=exposure, bill_usd=bill,
                deadhead_km=dh / KWH_PER_KM, terminal_kwh=terminal,
                energy_balance_residual_kwh=checks['closed_energy'][0] - terminal,
                max_identity_residual=max(abs(a - b) for a, b in checks.values()),
                hourly=hourly, sessions=sessions)
