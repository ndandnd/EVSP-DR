"""GERAD MDEVSP benchmark instances -> EVSP-DR (Partille-format) inputs, plus a GERAD-rule replay audit.

Source: https://www.gerad.ca/~guyd/mdevsp.html (zip ``MDEVSP/dataArticleJuliette.zip``), the instances
of Gerbaux, Cappart & Desaulniers (C&OR 173, 106848, 2025), reused by Sabatier Montanaro, Jacquet,
Cappart & Desaulniers (CPAIOR 2025, LNCS 15763, pp. 103-118).  Physical parameters that are not in the
zip's readme come from Gerbaux's master thesis (Polytechnique Montreal 2023, Tableau 5.2 and p.37-38)
and CPAIOR Table 2.  See docs/capacity_rebuild/gerad_mdevsp_bench.md for the full faithfulness ledger.

Two jobs, both outside the solver:

* ``convert``: write trips.csv / Ref_dict.csv / par_ref_dhd.csv / prices / plugs.json / manifest.json for
  one GERAD instance restricted to a line subset (and, for multi-depot subsets, ONE depot), so that
  ``audit_giro_known_columns.build_problem`` and ``run_capacity_terminal_cg.py`` read it unchanged.
* ``audit``: replay selected routes of a run under GERAD's own rules (concave piecewise-linear charging,
  15-minute charger periods, beta = 45, GERAD cost structure).  Diagnostic only: it never feeds back
  into pricing, LP bounds or certificates.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------------------------
# GERAD parameters.  readme.md (zip) gives speed / consumption / deadhead cost; Gerbaux thesis
# Tableau 5.2 (p.39) and the charging curve text (p.37-38) give the rest; CPAIOR Table 2 agrees.
# ---------------------------------------------------------------------------------------------
SPEED_KM_PER_MIN = 18.0 / 60.0          # readme: "speed (18/60 km per minute)"
MOVE_KWH_PER_KM = 1.050                 # readme: 1050 Wh per km
IDLE_KWH_PER_MIN = 11.0 / 60.0          # readme: 11000/60 Wh per minute (idle during a scheduled trip)
BATTERY_KWH = 100.0                     # thesis Tableau 5.2: sigma_max = 100 kWh
SOC_MIN_KWH = 0.0                       # thesis Tableau 5.2 / CPAIOR Table 2: sigma_min = 0
# thesis p.37-38: recharge rate in Wh/min of 1539.7 for 0-55 min, 716.0 for 55-69, 240.5 for 69-91
CHARGE_SEGMENTS = ((55.0, 1.5397), (14.0, 0.7160), (22.0, 0.2405))  # (minutes, kWh per minute)
PERIOD_MIN = 15                         # delta = 15 min charger periods
BETA_MIN = 45                           # max idle between consecutive trips (direct connection)
GAMMA_MIN = 30                          # min stay for a mid-day depot return (not modelled by us)
COSTS = dict(bus=1000.0, wait_per_min=2.0, deadhead_per_min=4.0, depot_return=30.0,
             recharge_start=30.0, recharge_per_min=2.0)
# Paper fleet per depot (CPAIOR Table 1; thesis Tableau 5.1 has A-E and calls G 'F'); depots.txt says 200.
PAPER_FLEET_PER_DEPOT = dict(A=60, B=60, C=30, D=60, E=50, F=70, G=200)
PAPER_DEPOT_RETURNS = dict(A=True, B=True, C=True, D=False, E=True, F=True, G=True)
# First-segment charge power: exact for SOC <= 84.68 kWh, optimistic above (see ledger).
CHARGE_KW_FIRST_SEGMENT = CHARGE_SEGMENTS[0][1] * 60.0  # 92.382 kW
# Flat price that reproduces GERAD's 2 per charging-minute at the first-segment rate.
FLAT_PRICE_PER_KWH = COSTS['recharge_per_min'] / CHARGE_SEGMENTS[0][1]

OUR_STATION_BASES = ('2190L', '4808', '3127L', '7880C', 'JON_A', 'PARX')
DEFAULT_STATION_MAP = {'nr1': '2190L', 'nr2': '4808'}
DEPOT_LOCATION = 'PARX'                 # audit_giro_known_columns.DEPOT = 'PARX_0'
NO_CHARGER_REF = 'NO_CHARGER_PARX_1'    # PARX_1 (co-located depot charger) must be unreachable
HORIZON_MIN = 1560.0                    # audit_giro_known_columns.HORIZON_MIN
MAX_TRIP2CHARGE_MIN = 61.0              # build_problem -> build_dag(max_trip2charge=61)


def _split(line):
    return [field.strip() for field in line.strip().rstrip(';').split(';')]


@dataclass(frozen=True)
class GeradInstance:
    name: str
    subset: str | None
    path: Path
    depots: tuple          # ((node, buses), ...)
    stations: tuple        # ((node, chargers), ...)
    trips: tuple           # ((trip_id, dep_node, dep_min, arr_node, arr_min, line), ...)
    hlp: dict              # (node, node) -> minutes


def read_instance(path) -> GeradInstance:
    """Parse the four GERAD files exactly as documented in the zip's readme.md."""
    path = Path(path)
    depots = tuple((f[0], int(f[1])) for f in map(_split, (path / 'depots.txt').read_text().splitlines()) if f[0])
    stations = tuple((f[0], int(f[1])) for f in map(_split, (path / 'recharge.txt').read_text().splitlines())
                     if f[0])
    trips = []
    for f in map(_split, (path / 'voyages.txt').read_text().splitlines()):
        if f[0]:
            trips.append((f[0], f[1], int(f[2]), f[3], int(f[4]), f[5]))
    hlp = {}
    for f in map(_split, (path / 'hlp.txt').read_text().splitlines()):
        if f[0]:
            hlp[(f[0], f[1])] = int(f[2])
    subset = None
    for parent in path.parents:
        if parent.name in PAPER_FLEET_PER_DEPOT:
            subset = parent.name
            break
    return GeradInstance(path.name, subset, path, depots, stations, tuple(trips), hlp)


# ------------------------------- energy (readme.md formulas) ---------------------------------
def deadhead_kwh(minutes: float) -> float:
    return float(minutes) * SPEED_KM_PER_MIN * MOVE_KWH_PER_KM


def trip_energy_kwh(inst: GeradInstance, trip) -> float:
    _tid, dep, dep_t, arr, arr_t, _line = trip
    travel = inst.hlp[(dep, arr)]
    idle = arr_t - dep_t - travel
    if idle < 0:
        raise ValueError(f'trip {trip[0]} shorter than its hlp travel time')
    return deadhead_kwh(travel) + idle * IDLE_KWH_PER_MIN


# ------------------------------- GERAD charging function -------------------------------------
def curve_energy(t_min: float, segments=CHARGE_SEGMENTS) -> float:
    """kWh delivered from empty after t minutes of charging (concave, piecewise linear)."""
    energy, left = 0.0, max(0.0, float(t_min))
    for length, rate in segments:
        step = min(left, length)
        energy += step * rate
        left -= step
        if left <= 0:
            break
    return energy


def curve_time(soc: float, segments=CHARGE_SEGMENTS) -> float:
    """Minutes from empty to reach ``soc`` (inverse of curve_energy)."""
    t, energy = 0.0, 0.0
    for length, rate in segments:
        if soc <= energy + length * rate + 1e-12:
            return t + max(0.0, soc - energy) / rate
        t += length
        energy += length * rate
    return t


def curve_deliverable(soc: float, minutes: float, segments=CHARGE_SEGMENTS) -> float:
    """kWh the GERAD charger adds in ``minutes`` starting from ``soc`` (f(s, D) - s)."""
    full = curve_energy(sum(length for length, _ in segments), segments)
    start = curve_time(min(soc, full), segments)
    return max(0.0, curve_energy(start + max(0.0, minutes), segments) - soc)


def linear_segments(charge_kw: float, battery_kwh: float):
    """Linear charging (our model) in the CHARGE_SEGMENTS format, for tests and comparisons."""
    rate = charge_kw / 60.0
    return ((battery_kwh / rate, rate),)


# ------------------------------- conversion --------------------------------------------------
def _hhmm(minutes: int) -> str:
    return f'{minutes // 60:02d}:{minutes % 60:02d}'


def select_trips(inst: GeradInstance, *, lines=None, start_min=None, end_min=None, max_trips=None):
    out = []
    for trip in sorted(inst.trips, key=lambda t: (t[2], t[4], t[0])):
        if lines and trip[5] not in lines:
            continue
        if start_min is not None and trip[2] < start_min:
            continue
        if end_min is not None and trip[4] > end_min:
            continue
        out.append(trip)
    return out[:max_trips] if max_trips else out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def convert(instance_dir, out_dir, *, lines=None, depot=None, station_map=None, start_min=None,
            end_min=None, max_trips=None, price_per_kwh=FLAT_PRICE_PER_KWH, plug_override=None,
            plug_scale_by_trips=False, fleet_cap=None) -> dict:
    """Write one converted instance; return its manifest.  ``depot`` selects ONE GERAD depot."""
    inst = read_instance(instance_dir)
    out = Path(out_dir)
    depot_nodes = [node for node, _ in inst.depots]
    if depot is None:
        if len(depot_nodes) != 1:
            raise ValueError(f'{inst.name} has depots {depot_nodes}; pass --depot (one-depot-at-a-time)')
        depot = depot_nodes[0]
    if depot not in depot_nodes:
        raise ValueError(f'unknown depot {depot}; choose from {depot_nodes}')
    gerad_stations = dict(inst.stations)
    if station_map is None:
        station_map = {node: ours for node, ours in DEFAULT_STATION_MAP.items() if node in gerad_stations}
    station_map = dict(station_map)
    unknown = set(station_map) - set(gerad_stations)
    missing = set(gerad_stations) - set(station_map)
    if unknown or missing:
        raise ValueError(f'station_map must cover exactly {sorted(gerad_stations)}')
    bad = set(station_map.values()) - set(OUR_STATION_BASES[:-1])
    if bad or len(set(station_map.values())) != len(station_map):
        raise ValueError('map GERAD stations to distinct non-PARX names from config.CHARGING_STATIONS')
    asym = [(a, b) for (a, b), t in inst.hlp.items() if inst.hlp.get((b, a)) != t]
    if asym:
        raise ValueError(f'hlp.txt is asymmetric ({len(asym)} pairs); par_ref_dhd.csv is unordered')

    trips = select_trips(inst, lines=lines, start_min=start_min, end_min=end_min, max_trips=max_trips)
    if not trips:
        raise ValueError('selection is empty')
    for trip in trips:
        if trip[4] + max(inst.hlp[(trip[3], depot)], 0) > HORIZON_MIN:
            raise ValueError(f'trip {trip[0]} cannot return to the depot before HORIZON_MIN')
    terminals = sorted({t[1] for t in trips} | {t[3] for t in trips})
    max_to_station = max(inst.hlp[(n, s)] for n in terminals for s in station_map)
    if max_to_station > MAX_TRIP2CHARGE_MIN:
        raise ValueError(f'a terminal is {max_to_station} min from a station; build_dag drops trip->station '
                         f'arcs above {MAX_TRIP2CHARGE_MIN} min (would be an unfaithful restriction)')

    out.mkdir(parents=True, exist_ok=False)
    # trips.csv (Partille column names read by build_problem)
    rows = []
    energies = {}
    for index, trip in enumerate(trips):
        energies[trip[0]] = trip_energy_kwh(inst, trip)
        rows.append(dict(Ordered_Trip_ID=index, From1=trip[1], Start1=_hhmm(trip[2]), End1=_hhmm(trip[4]),
                         To1=trip[3], **{'Usage kWh': round(energies[trip[0]], 6)},
                         gerad_trip_id=trip[0], gerad_line=trip[5], dep_min=trip[2], arr_min=trip[4]))
    header = list(rows[0])
    with (out / 'trips.csv').open('w') as stream:
        stream.write(','.join(header) + '\n')
        for row in rows:
            stream.write(','.join(str(row[k]) for k in header) + '\n')

    # Ref_dict.csv: GERAD node ids are used verbatim as Locations and Refs.
    used = terminals + [depot] + sorted(station_map)
    ref_rows = [(DEPOT_LOCATION, depot, 1, ''), (f'{DEPOT_LOCATION}_0', depot, 1, ''),
                (f'{DEPOT_LOCATION}_1', NO_CHARGER_REF, '', '')]
    ref_rows += [(ours, node, '', 1) for node, ours in sorted(station_map.items())]
    ref_rows += [(node, node, '', '') for node in terminals]
    with (out / 'Ref_dict.csv').open('w') as stream:
        stream.write('Location,Ref,Depot,Charging Station\n')
        for row in ref_rows:
            stream.write(','.join(str(v) for v in row) + '\n')

    # par_ref_dhd.csv: every unordered pair of distinct used refs (hlp is symmetric and complete).
    unique = sorted(set(used))
    with (out / 'par_ref_dhd.csv').open('w') as stream:
        stream.write('Start Place,End Place,Base Duration,Energy used\n')
        for i, a in enumerate(unique):
            for b in unique[i + 1:]:
                minutes = inst.hlp[(a, b)]
                stream.write(f'{a},{b},{float(minutes)},{deadhead_kwh(minutes):.6f}\n')

    with (out / 'prices_gerad_flat.csv').open('w') as stream:
        stream.write('time_block,cost\n')
        for hour in range(int(math.ceil(HORIZON_MIN / 60.0)) + 1):
            stream.write(f'{hour},{price_per_kwh:.12g}\n')

    if plug_override is not None and plug_scale_by_trips:
        raise ValueError('use either plug_override or plug_scale_by_trips')
    plugs = {base: None for base in OUR_STATION_BASES}
    for node, ours in station_map.items():
        count = gerad_stations[node]
        if plug_override is not None:
            count = plug_override
        elif plug_scale_by_trips:  # keep GERAD's plugs-per-trip ratio on the subset (NOT faithful)
            count = max(1, int(round(count * len(trips) / len(inst.trips))))
        plugs[ours] = int(count)
    (out / 'plugs.json').write_text(json.dumps(plugs, sort_keys=True))

    fleet = fleet_cap if fleet_cap is not None else PAPER_FLEET_PER_DEPOT.get(inst.subset or '', len(trips))
    manifest = dict(
        schema='evsp-dr-gerad-mdevsp-conversion-v1',
        source=dict(instance=inst.name, subset=inst.subset, path='/'.join(inst.path.resolve().parts[-3:]),
                    files={f: _sha(inst.path / f) for f in ('depots.txt', 'recharge.txt', 'voyages.txt',
                                                            'hlp.txt')}),
        selection=dict(lines=sorted(lines) if lines else None, start_min=start_min, end_min=end_min,
                       max_trips=max_trips, depot=depot, depots_in_instance=depot_nodes,
                       one_depot_restriction=len(depot_nodes) > 1,
                       depot_returns_in_gerad=PAPER_DEPOT_RETURNS.get(inst.subset or ''),
                       trips=len(trips), trips_in_instance=len(inst.trips),
                       first_departure_min=trips[0][2], last_arrival_min=max(t[4] for t in trips)),
        mapping=dict(depot={DEPOT_LOCATION: depot}, stations=station_map,
                     disabled_stations=[s for s in OUR_STATION_BASES if s not in station_map.values()],
                     depot_charger='PARX_1 -> ' + NO_CHARGER_REF + ' (no deadhead pairs: unreachable)'),
        plugs=plugs,
        plug_override=plug_override,
        plug_scale_by_trips=bool(plug_scale_by_trips),
        faithful_plugs=plug_override is None and not plug_scale_by_trips,
        gerad_chargers={node: count for node, count in inst.stations},
        parameters=dict(battery_kwh=BATTERY_KWH, soc_min_kwh=SOC_MIN_KWH, charge_segments=CHARGE_SEGMENTS,
                        charge_kw_first_segment=CHARGE_KW_FIRST_SEGMENT, period_min=PERIOD_MIN,
                        beta_min=BETA_MIN, gamma_min=GAMMA_MIN, costs=COSTS,
                        speed_km_per_min=SPEED_KM_PER_MIN, move_kwh_per_km=MOVE_KWH_PER_KM,
                        idle_kwh_per_min=IDLE_KWH_PER_MIN, flat_price_per_kwh=price_per_kwh,
                        paper_fleet_per_depot=PAPER_FLEET_PER_DEPOT.get(inst.subset or ''),
                        depots_txt_buses=dict(inst.depots)),
        stats=dict(total_trip_kwh=sum(energies.values()), max_terminal_to_station_min=max_to_station,
                   terminals=terminals),
        recommended_flags=['--target', '0', '--fleet-cap', str(fleet), '--charge-kw',
                           f'{CHARGE_KW_FIRST_SEGMENT:.4f}', '--battery-kwh', f'{BATTERY_KWH:g}',
                           '--max-trip2trip-min', str(BETA_MIN), '--plugs', json.dumps(plugs, sort_keys=True)],
        unmapped_gerad_costs=dict(
            recharge_start=('GERAD cHF = 30 is NOT passed: at base 40c531a1 any non-zero --start-fee makes '
                            'run_capacity_terminal_cg.py raise "start fee was not applied before imports" '
                            '(run_terminal_energy_cg resets config.CHARGE_START_COST on import)'),
            deadhead_waiting_depot_return='not representable in our route cost; see gerad_mdevsp audit'),
        outputs={f: _sha(out / f) for f in ('trips.csv', 'Ref_dict.csv', 'par_ref_dhd.csv',
                                            'prices_gerad_flat.csv', 'plugs.json')},
    )
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True))
    return manifest


# ------------------------------- GERAD-rule replay audit -------------------------------------
def _arc(problem, u, v):
    for successor, travel, energy, _kind in problem.adjacency.get(u, ()):
        if successor == v:
            return float(travel), float(energy)
    raise KeyError(f'route uses missing arc {u!r}->{v!r}')


def _periods(start, end, period=PERIOD_MIN):
    """15-minute periods a window [start, end) touches (period p covers [p*15, (p+1)*15))."""
    first = int(math.floor(start / period + 1e-9))
    last = int(math.ceil(end / period - 1e-9)) - 1
    return range(first, max(first, last) + 1)


def audit_routes(problem, routes, *, depot, plugs=None, battery_kwh=BATTERY_KWH, segments=CHARGE_SEGMENTS,
                 period=PERIOD_MIN, beta=BETA_MIN, horizon=HORIZON_MIN, tol=1e-6) -> dict:
    """Replay routes under GERAD's rules.  Diagnostic only; never used for bounds or certificates.

    Per charging stop: arrival SOC s (continuous replay), our window [cst, cet) and realized kWh k.
    * curve_ok: GERAD's concave charger delivers >= k inside [cst, cet) starting from s;
    * period_ok: some run of whole 15-min periods inside [arrival, deadline] delivers >= k
      (GERAD charges over consecutive whole periods, CPAIOR Sec.2 / thesis Sec.3.1);
    * periods: the periods our window touches (for the per-period plug count below).
    Route level: SOC never < 0, direct trip->trip idle <= beta, and the GERAD cost
    1000 + 4*deadhead_min + 2*idle_min_outside_depot + 30*recharges (no depot returns in our routes;
    cW = cHV = 2, so charger dwell and terminal idle cost the same).
    Route-set level: GERAD covers every trip exactly once (CPAIOR eq. (2), thesis (3.2)); our master only
    covers (>= 1), and riding a trip twice is free in our objective.  ``overcovered_trips`` /
    ``extra_trip_visits`` count that, ``uncovered_trips`` the opposite.
    """
    from utils_v2 import base_station_name
    out_routes = []
    period_load = defaultdict(int)
    for route in routes:
        nodes = route['route_nodes']
        stops = route['charging_stops']
        soc = float(battery_kwh)
        min_soc = soc
        deadhead_min = 0.0
        time_now = None
        idle = 0.0
        beta_violations = []
        stop_reports = []
        stop_index = 0
        prev = nodes[0]
        for position in range(1, len(nodes)):
            node = nodes[position]
            travel, energy = _arc(problem, prev, node)
            soc -= energy
            min_soc = min(min_soc, soc)
            deadhead_min += travel  # pull-out, connections and pull-in are all deadheads in GERAD
            if node in problem.trip_energy:
                start = float(problem.start_min[node])
                if time_now is not None:
                    gap = start - time_now - travel
                    idle += max(0.0, gap)
                    if prev in problem.trip_energy and start - float(problem.end_min[prev]) > beta + tol:
                        beta_violations.append([prev, node, start - float(problem.end_min[prev])])
                soc -= float(problem.trip_energy[node])
                min_soc = min(min_soc, soc)
                time_now = float(problem.end_min[node])
            elif node == depot:
                pass
            else:  # charging station visit
                cst, cet = float(stops['cst'][stop_index]), float(stops['cet'][stop_index])
                arrival = cst if time_now is None else time_now + travel  # pull-out to a charger: just in time
                nxt = nodes[position + 1]
                out_travel, _ = _arc(problem, node, nxt)
                terminal_stop = nxt not in problem.trip_energy
                deadline = (horizon - out_travel if terminal_stop
                            else float(problem.start_min[nxt]) - out_travel)
                kwh = float(stops['kwh'][stop_index])
                deliverable = curve_deliverable(soc, cet - cst, segments)
                first_p = int(math.ceil(arrival / period - 1e-9))
                last_p = int(math.floor(deadline / period + 1e-9))
                period_minutes = max(0, last_p - first_p) * period
                period_deliverable = curve_deliverable(soc, period_minutes, segments)
                touched = list(_periods(cst, cet, period))
                for p in touched:
                    period_load[(base_station_name(node), p)] += 1
                stop_reports.append(dict(station=node, arrival=arrival, deadline=deadline, cst=cst, cet=cet,
                                         arrival_soc=soc, kwh=kwh, gerad_deliverable_in_window=deliverable,
                                         curve_ok=deliverable + tol >= kwh,
                                         gerad_whole_period_deliverable=period_deliverable,
                                         period_ok=period_deliverable + tol >= kwh,
                                         window_inside_dwell=cst + tol >= arrival and cet <= deadline + tol,
                                         periods=touched))
                soc = min(float(battery_kwh), soc + kwh)
                # dwell at the charger costs cHV = cW = 2 per minute; a stop before pull-in leaves at cet
                leave = cet if terminal_stop else deadline
                idle += max(0.0, leave - arrival)
                time_now = leave
                stop_index += 1
            prev = node
        n_charges = len(stop_reports)
        cost = (COSTS['bus'] + COSTS['deadhead_per_min'] * deadhead_min + COSTS['wait_per_min'] * idle
                + COSTS['recharge_start'] * n_charges)
        out_routes.append(dict(trips=route['trips'], min_soc=min_soc, soc_ok=min_soc >= SOC_MIN_KWH - tol,
                               beta_violations=beta_violations, deadhead_min=deadhead_min, idle_min=idle,
                               recharges=n_charges, gerad_cost_estimate=cost, stops=stop_reports))
    period_violations = {}
    if plugs:
        for (station, p), load in sorted(period_load.items()):
            cap = plugs.get(station)
            if cap is not None and load > cap:
                period_violations[f'{station}:{p}'] = load
    stops = [s for r in out_routes for s in r['stops']]
    visits = defaultdict(int)
    for route in routes:
        for trip in route['trips']:
            visits[trip] += 1
    return dict(
        schema='evsp-dr-gerad-replay-audit-v2',
        scope='diagnostic only: GERAD rules replayed on our routes; never used for LP bounds or certificates',
        routes=len(out_routes), stops=len(stops),
        uncovered_trips=sorted(t for t in problem.trips if visits.get(t, 0) == 0),
        overcovered_trips={str(t): n for t, n in sorted(visits.items()) if n > 1},
        extra_trip_visits=sum(n - 1 for n in visits.values() if n > 1),
        curve_violations=sum(not s['curve_ok'] for s in stops),
        whole_period_unrealizable=sum(not s['period_ok'] for s in stops),
        window_outside_dwell=sum(not s['window_inside_dwell'] for s in stops),
        soc_violations=sum(not r['soc_ok'] for r in out_routes),
        beta_violations=sum(len(r['beta_violations']) for r in out_routes),
        period_plug_violations=period_violations,
        gerad_cost_estimate=sum(r['gerad_cost_estimate'] for r in out_routes),
        per_route=out_routes,
    )


def fleet_lower_bound(problem, *, depot, beta=BETA_MIN, period=PERIOD_MIN) -> int:
    """Minimum path cover of the trips under GERAD's connection rules, energy and capacities relaxed.

    i -> j is allowed directly if the build_problem arc exists and start_j - end_i <= beta (CPAIOR Sec. 2.2,
    item 2), or through a station s if one whole delta-period fits between arrival at s and the latest
    departure to j (a visit must recharge, and recharging uses whole periods; thesis Sec. 3.1).  Every
    GERAD schedule without mid-day depot returns covers its trips (exactly once) along such connections,
    so the value is a valid lower bound on GERAD's fleet for this trip set ONLY for subset D (no depot
    returns), and only if ``problem`` was built with max_trip2trip_min >= beta (fewer direct arcs would
    over-estimate).  Diagnostic, like the audit; never used by the solver.
    """
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching
    trips = list(problem.trips)
    index = {t: k for k, t in enumerate(trips)}
    out_arcs = {u: {v: travel for v, travel, _e, _k in arcs} for u, arcs in problem.adjacency.items()}
    stations = [s for s in out_arcs if s != depot and s not in index]
    edges = set()
    for i in trips:
        for j in trips:
            if i == j:
                continue
            gap = float(problem.start_min[j]) - float(problem.end_min[i])
            if j in out_arcs[i] and gap <= beta + 1e-9:
                edges.add((index[i], index[j]))
                continue
            for s in stations:
                if s in out_arcs[i] and j in out_arcs[s]:
                    arrival = float(problem.end_min[i]) + out_arcs[i][s]
                    leave = float(problem.start_min[j]) - out_arcs[s][j]
                    if (math.ceil(arrival / period - 1e-9) + 1) * period <= leave + 1e-9:
                        edges.add((index[i], index[j]))
                        break
    rows, cols = zip(*edges) if edges else ((), ())
    graph = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(trips), len(trips)))
    matched = maximum_bipartite_matching(graph, perm_type='column')
    return len(trips) - int((matched >= 0).sum())


# ------------------------------- local validation --------------------------------------------
def validate(converted_dir, *, max_trip2trip_min=BETA_MIN, soc_step=2.5, block_min=5, limit=10) -> dict:
    """Build the capacity event network on a converted instance and price twice (no plug duals, then a
    synthetic 100-minute plug dual block at the first mapped station).  Writes validation.json."""
    import time
    import config
    config.CHARGE_START_COST = 0.0  # driver default (--start-fee 0); binds only if the pricers are not yet imported
    import event_pricer_network
    from audit_giro_known_columns import STATIONS, build_problem
    from capacity_event_pricer import CapacityTerminalNetwork
    from utils_v2 import load_station_hourly_prices
    converted = Path(converted_dir)
    manifest = json.loads((converted / 'manifest.json').read_text())
    tick = time.monotonic()
    problem = build_problem(converted, 'trips.csv', max_station_to_trip_wait_min=HORIZON_MIN,
                            max_trip2trip_min=max_trip2trip_min)
    arcs_by_kind = defaultdict(int)
    arcs_into_station = defaultdict(int)
    for _u, arcs in problem.adjacency.items():
        for v, _travel, _energy, kind in arcs:
            arcs_by_kind[kind] += 1
            if v in STATIONS:
                arcs_into_station[v] += 1
    prices = load_station_hourly_prices(converted / 'prices_gerad_flat.csv', config.CHARGING_STATIONS)
    plugs = json.loads((converted / 'plugs.json').read_text())
    net = CapacityTerminalNetwork(problem, prices, plugs=plugs, soc_step=soc_step, block_min=block_min,
                                  g_kwh=BATTERY_KWH, charge_kw=CHARGE_KW_FIRST_SEGMENT, reserve_kwh=0,
                                  strict_tariff_coverage=True)
    build_s = time.monotonic() - tick
    duals = {t: 0.4 * config.BUS_COST_KX for t in problem.trips}
    calls = []
    station = sorted(manifest['mapping']['stations'].values())[0]
    for name, cap in (('no_plug_duals', {}), ('synthetic_plug_duals', {(station, m): 50.0 for m in range(600, 700)})):
        tick = time.monotonic()
        batch = net.capacity_terminal_batch(duals, cap, terminal_dual=0.0, route_dual=0.0,
                                            objective='combined-cost', limit=limit)
        calls.append(dict(name=name, seconds=time.monotonic() - tick, columns=len(batch),
                          min_rc=batch[0]['rc'] if batch else None,
                          best_trips=batch[0]['record']['trips'] if batch else None,
                          best_charging=batch[0]['record']['charging_stops'] if batch else None,
                          stats={k: v for k, v in net.last_stats.items() if isinstance(v, (int, float, str))}))
    report = dict(schema='evsp-dr-gerad-local-validation-v1', converted=converted.name, trips=len(problem.trips),
                  max_trip2trip_min=max_trip2trip_min, arcs_by_kind=dict(arcs_by_kind),
                  arcs_into_station=dict(arcs_into_station), build_seconds=build_s, packed_arcs=int(net.n_arcs),
                  capacity_alternatives=int(net.n_alternatives), window_keys=int(len(net.key_arrival)),
                  soc_levels=len(net.grid), charge_start_fee=float(event_pricer_network.CHARGE_START_COST),
                  pricing_calls=calls)
    (converted / 'validation.json').write_text(json.dumps(report, indent=2, default=str))
    return report


# ------------------------------- CLI ---------------------------------------------------------
def _parse_map(text):
    if not text:
        return None
    return dict(item.split('=', 1) for item in text.split(','))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('convert', help='GERAD instance dir -> EVSP-DR data dir')
    c.add_argument('instance_dir')
    c.add_argument('out_dir')
    c.add_argument('--lines', help='comma-separated GERAD line numbers, e.g. 814,815 (one real line = 2n,2n+1)')
    c.add_argument('--depot', help='GERAD depot node (required for multi-depot subsets C, E, F, G)')
    c.add_argument('--station-map', help='e.g. nr1=2190L,nr2=4808 (default)')
    c.add_argument('--start-min', type=int)
    c.add_argument('--end-min', type=int)
    c.add_argument('--max-trips', type=int)
    c.add_argument('--price', type=float, default=FLAT_PRICE_PER_KWH)
    c.add_argument('--plug-override', type=int, help='NON-FAITHFUL stress test: same plug count at every station')
    c.add_argument('--plug-scale-by-trips', action='store_true',
                   help='NON-FAITHFUL: plugs = max(1, round(u_h * subset_trips / instance_trips))')
    c.add_argument('--fleet-cap', type=int)
    a = sub.add_parser('audit', help='replay a run directory under GERAD rules')
    a.add_argument('converted_dir')
    a.add_argument('run_dir')
    a.add_argument('--routes', default='selected_routes.json')
    a.add_argument('--max-trip2trip-min', type=float, default=None)
    v = sub.add_parser('validate', help='build the capacity event network and price twice (local check)')
    v.add_argument('converted_dir')
    v.add_argument('--max-trip2trip-min', type=float, default=BETA_MIN)
    args = p.parse_args(argv)
    if args.cmd == 'validate':
        report = validate(args.converted_dir, max_trip2trip_min=args.max_trip2trip_min)
        print(json.dumps({k: v for k, v in report.items() if k != 'pricing_calls'}, indent=2))
        for call in report['pricing_calls']:
            print(call['name'], round(call['seconds'], 3), call['min_rc'], call['stats'])
        return 0
    if args.cmd == 'convert':
        manifest = convert(args.instance_dir, args.out_dir, lines=args.lines.split(',') if args.lines else None,
                           depot=args.depot, station_map=_parse_map(args.station_map), start_min=args.start_min,
                           end_min=args.end_min, max_trips=args.max_trips, price_per_kwh=args.price,
                           plug_override=args.plug_override, plug_scale_by_trips=args.plug_scale_by_trips,
                           fleet_cap=args.fleet_cap)
        print(json.dumps(dict(selection=manifest['selection'], plugs=manifest['plugs'],
                              recommended_flags=manifest['recommended_flags']), indent=2))
        return 0
    from audit_giro_known_columns import DEPOT, build_problem
    converted, run_dir = Path(args.converted_dir), Path(args.run_dir)
    kwargs = dict(max_station_to_trip_wait_min=HORIZON_MIN)
    if args.max_trip2trip_min is not None:
        kwargs['max_trip2trip_min'] = args.max_trip2trip_min
    problem = build_problem(converted, 'trips.csv', **kwargs)
    routes = json.loads((run_dir / args.routes).read_text())
    plugs = json.loads((converted / 'plugs.json').read_text())
    report = audit_routes(problem, routes, depot=DEPOT, plugs=plugs)
    manifest = json.loads((converted / 'manifest.json').read_text())
    if manifest['selection'].get('depot_returns_in_gerad') is False and (args.max_trip2trip_min or 57) >= BETA_MIN:
        report['gerad_fleet_lower_bound'] = dict(
            value=fleet_lower_bound(problem, depot=DEPOT),
            scope='min path cover under GERAD connection rules, energy/plugs relaxed; valid for subset D only')
    else:
        report['gerad_fleet_lower_bound'] = dict(value=None, scope='not computed: depot returns allowed or beta < 45')
    target = run_dir / ('gerad_audit_' + Path(args.routes).stem + '.json')
    target.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'per_route'}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
