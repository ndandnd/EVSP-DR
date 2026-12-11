"""Build new adaptive price masks from accepted, curve-costed schedules.

The footprint is one optimal charging schedule, not a unique economic response.
Positive-length sessions mark every overlapping hourly cell, without truncating
fractional minutes. Existing price files are never silently replaced.
"""
import csv
import hashlib
import io
import json
import math
from pathlib import Path

LEVELS = (0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100, 150, 200)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def station_base(station):
    head, sep, tail = str(station).rpartition('_')
    return head if sep and tail.isdigit() else str(station)


def charging_cells(schedule, stations, blocks=25):
    cells = set()
    total = 0.
    for bus in schedule:
        stops = bus.get('charging_stops') or {}
        arrays = [stops.get(k, []) for k in ('stations', 'cst', 'cet', 'kwh')]
        if len({len(v) for v in arrays}) != 1:
            raise ValueError('charging arrays have different lengths')
        for station, start, end, energy in zip(*arrays):
            station = station_base(station)
            start, end, energy = map(float, (start, end, energy))
            if station not in stations or not all(map(math.isfinite, (start, end, energy))):
                raise ValueError('unknown station or non-finite session')
            if start < 0 or end < start or energy < 0 or (energy > 0 and end <= start):
                raise ValueError('invalid charging interval')
            if energy == 0:
                continue  # Waiting and zero-energy visits are not charging cells.
            first, last = math.floor(start / 60), math.ceil(end / 60) - 1
            for hour in range(first, last + 1):
                cells.add((station, min(hour, blocks - 1)))
            total += energy
    return cells, total


def eligible(row, price_id):
    info = row.get('milp') or {}
    phys = row.get('physics') or {}
    return (row.get('price_id') == price_id and row.get('accepted') is True
            and row.get('replay_valid') is True and row.get('exact_once') is True
            and row.get('service_exact_once') is True and row.get('day_matches_model') is True
            and row.get('plug_overload_minutes') == 0 and row.get('acceptance_failures') == []
            and row.get('v') == 7 and phys.get('charge_curve') == 'giro'
            and phys.get('depot_kw') == 60 and phys.get('battery_kwh') == 240
            and phys.get('max_trip2trip') == 57 and phys.get('start_full') is True
            and row.get('fee') == 0 and row.get('reserve') == 36
            and row.get('buses') == 5 and info.get('optimal') is True
            and info.get('status') == 2 and isinstance(row.get('schedule'), list)
            and bool(row['schedule']) and math.isfinite(float(info.get('day_cost', float('nan')))))


def choose_winner(rows, price_id, prefer_generated=False):
    """Historical own-mask tie rule: rounded cost, generated origin, level, ID."""
    candidates = []
    for row in rows:
        if not eligible(row, price_id):
            continue
        col = row.get('collection') or {}
        origins = col.get('origins') or []
        generated = [o for o in origins if o.get('source_kind') in ('mip', 'dive')]
        levels = []
        for origin in generated:
            try:
                levels.append(int(origin['build_price'].rsplit('_', 1)[1]))
            except (KeyError, ValueError):
                pass
        key = (round(float(row['milp']['day_cost']), 6),
               0 if (prefer_generated and generated) else 1,
               min(levels, default=-1) if prefer_generated else 0,
               col.get('plan_id') or row.get('sequences_key', ''))
        candidates.append((key, row))
    if not candidates:
        raise ValueError(f'no accepted, proved five-bus plan at {price_id}')
    candidates.sort(key=lambda v: v[0])
    return candidates[0][1], [r for k, r in candidates if k[0] == candidates[0][0][0]]


def mask_from_cells(cells, stations, blocks=25):
    return {s: [float((s, h) in cells) for h in range(blocks)] for s in stations}


def union_mask(a, b):
    if set(a) != set(b) or any(len(a[s]) != len(b[s]) for s in a):
        raise ValueError('mask dimensions differ')
    return {s: [float(bool(x) or bool(y)) for x, y in zip(a[s], b[s])] for s in a}


def write_prices(base_csv, shape, family, price_dir, levels=LEVELS):
    """Create an entire family only after checking all existing files agree."""
    if not family or Path(family).name != family or '/' in family or '\\' in family:
        raise ValueError('unsafe family name')
    with Path(base_csv).open() as stream:
        base = list(csv.DictReader(stream))
    cells = {(r['station'], int(r['time_block'])) for r in base}
    expected = {(s, h) for s, v in shape.items() for h in range(len(v))}
    if cells != expected or len(cells) != len(base):
        raise ValueError('flat price grid and mask differ')
    if any(v not in (0, 1) for values in shape.values() for v in values):
        raise ValueError('adaptive masks must be binary')
    files = {}
    for level in levels:
        if not isinstance(level, int) or level < 0:
            raise ValueError('nonnegative integer price level required')
        pid = f'{family}_{level:03d}'
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=['time_block', 'station', 'cost'], lineterminator='\n')
        writer.writeheader()
        for r in base:
            cost = float(r['cost'])
            if not math.isfinite(cost) or cost < 0:
                raise ValueError('invalid baseline price')
            writer.writerow(dict(r, cost=repr(cost * (1 + level / 100 * shape[r['station']][int(r['time_block'])]))))
        files[pid + '.csv'] = stream.getvalue()
        files[pid + '.shape.json'] = json.dumps(dict(family=family, theta=level / 100, shape=shape), sort_keys=True) + '\n'
    price_dir = Path(price_dir)
    for name, text in files.items():
        path = price_dir / name
        if path.exists() and path.read_text() != text:
            raise ValueError(f'existing price differs; choose a new family: {path}')
    price_dir.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        path = price_dir / name
        if not path.exists():
            with path.open('x') as stream:
                stream.write(text)
    return {name: sha(price_dir / name) for name in files}
