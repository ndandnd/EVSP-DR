"""GERAD MDEVSP converter, flag-off regression for --max-trip2trip-min, and the GERAD replay audit."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'tests'))

import run_terminal_energy_cg  # noqa: F401,E402  (zero start fee, as the other capacity tests)
import gerad_mdevsp as gm  # noqa: E402
from audit_giro_known_columns import DEPOT, HORIZON_MIN, STATIONS, build_problem  # noqa: E402

RAW = ROOT / 'data' / 'external' / 'gerad_mdevsp' / 'raw'
D150 = RAW / 'D' / 'Test' / 'Network9a_10_150'
C101 = RAW / 'C' / 'Test' / 'Network9c_22_101'


def _convert(tmp, instance=D150, **kw):
    out = Path(tmp) / 'conv'
    kw.setdefault('lines', ['814', '815'])
    return out, gm.convert(instance, out, **kw)


class GeradFormatTests(unittest.TestCase):
    def test_reader_matches_readme_format(self):
        inst = gm.read_instance(D150)
        self.assertEqual(inst.subset, 'D')
        self.assertEqual(inst.depots, (('n601', 200),))
        self.assertEqual(inst.stations, (('nr1', 4),))
        self.assertEqual(inst.trips[0], ('B0', 'n3300440', 120, 'n3102204', 151, '410'))  # voyages.txt line 1
        self.assertEqual(len(inst.trips), 682)
        nodes = {a for a, _ in inst.hlp}
        self.assertEqual(len(inst.hlp), len(nodes) ** 2)  # complete
        self.assertTrue(all(inst.hlp[(b, a)] == t for (a, b), t in inst.hlp.items()))  # symmetric

    def test_energy_formula_hand_computed(self):
        inst = gm.read_instance(D150)
        trip = next(t for t in inst.trips if t[0] == 'B627')  # n3300370 -> n3400167, 242 -> 278, hlp 13
        self.assertEqual((trip[1], trip[2], trip[3], trip[4]), ('n3300370', 242, 'n3400167', 278))
        expected = 13 * 0.3 * 1.05 + (36 - 13) * 11.0 / 60.0  # 4.095 + 4.21667
        self.assertAlmostEqual(gm.trip_energy_kwh(inst, trip), expected, places=9)
        self.assertAlmostEqual(gm.deadhead_kwh(28), 28 * 0.315, places=12)

    def test_times_past_midnight_round_trip(self):
        from audit_giro_known_columns import _total_minutes
        self.assertEqual(gm._hhmm(1469), '24:29')
        self.assertEqual(_total_minutes('24:29'), 1469)
        self.assertEqual(_total_minutes(gm._hhmm(1474)), 1474)  # latest arrival in the whole set

    def test_charging_curve(self):
        self.assertAlmostEqual(gm.curve_energy(55), 84.6835, places=6)
        self.assertAlmostEqual(gm.curve_energy(69), 84.6835 + 14 * 0.716, places=6)
        self.assertAlmostEqual(gm.curve_energy(91), 100.0, delta=0.01)  # thesis: full in 91 minutes
        self.assertAlmostEqual(gm.curve_time(gm.curve_energy(60)), 60.0, places=9)
        # first segment = linear 92.382 kW; above 84.68 kWh GERAD is slower than our linear model
        self.assertAlmostEqual(gm.curve_deliverable(10.0, 20.0), 20 * 1.5397, places=9)
        self.assertLess(gm.curve_deliverable(84.0, 10.0), 10 * 1.5397)
        self.assertAlmostEqual(gm.CHARGE_KW_FIRST_SEGMENT, 92.382, places=9)


class GeradConversionTests(unittest.TestCase):
    def test_converted_instance_reads_through_build_problem(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, manifest = _convert(tmp)
            problem = build_problem(out, 'trips.csv', max_station_to_trip_wait_min=HORIZON_MIN)
            frame = problem.frame
            self.assertEqual(len(problem.trips), manifest['selection']['trips'])
            self.assertEqual(manifest['selection']['trips'], 55)
            for trip in problem.trips:
                self.assertEqual(problem.start_min[trip], frame['dep_min'][trip])
                self.assertEqual(problem.end_min[trip], frame['arr_min'][trip])
            into = {s: 0 for s in STATIONS}
            for _u, arcs in problem.adjacency.items():
                for v, travel, energy, kind in arcs:
                    if v in into:
                        into[v] += 1
                    if kind == 'trip_trip':
                        self.assertAlmostEqual(energy, travel * 0.315, places=5)
            self.assertGreater(into['2190L_0'], 0)
            for station in ('4808_0', 'PARX_1', '3127L_0', '7880C_0', 'JON_A_0'):
                self.assertEqual(into[station], 0, station)  # unmapped / depot charger unreachable
            self.assertEqual(json.loads((out / 'plugs.json').read_text())['2190L'], 4)
            self.assertIn('--max-trip2trip-min', manifest['recommended_flags'])

    def test_multi_depot_requires_one_depot_and_maps_two_stations(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                _convert(tmp, C101)
            out, manifest = _convert(tmp, C101, depot='n601b')
            self.assertTrue(manifest['selection']['one_depot_restriction'])
            plugs = json.loads((out / 'plugs.json').read_text())
            self.assertEqual((plugs['2190L'], plugs['4808']), (2, 2))
            problem = build_problem(out, 'trips.csv', max_station_to_trip_wait_min=HORIZON_MIN)
            into = {s: sum(v == s for arcs in problem.adjacency.values() for v, *_ in arcs) for s in STATIONS}
            self.assertGreater(into['2190L_0'], 0)
            self.assertGreater(into['4808_0'], 0)
            self.assertEqual(into['PARX_1'], 0)

    def test_plug_variants_are_labelled_non_faithful(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, faithful = _convert(tmp)
            self.assertTrue(faithful['faithful_plugs'])
        with tempfile.TemporaryDirectory() as tmp:
            out, scaled = _convert(tmp, plug_scale_by_trips=True)  # round(4 * 55 / 682) -> max(1, 0) = 1
            self.assertFalse(scaled['faithful_plugs'])
            self.assertEqual(json.loads((out / 'plugs.json').read_text())['2190L'], 1)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                _convert(tmp, plug_override=1, plug_scale_by_trips=True)

    def test_converted_graph_matches_gerad_connection_rules(self):
        """Oracle built from the raw GERAD files only: same arcs, travel times and deadhead kWh as GERAD."""
        for instance, depot, lines in ((D150, None, ('814', '815')), (C101, 'n601b', ('814', '815'))):
            with tempfile.TemporaryDirectory() as tmp:
                out, manifest = _convert(tmp, instance, depot=depot, lines=list(lines))
                problem = build_problem(out, 'trips.csv', max_station_to_trip_wait_min=HORIZON_MIN,
                                        max_trip2trip_min=45)
            rows = lambda name: [r.split(';') for r in (instance / name).read_text().split()]  # noqa: E731
            hlp = {(r[0], r[1]): int(r[2]) for r in rows('hlp.txt')}
            voyages = {r[0]: (r[1], int(r[2]), r[3], int(r[4])) for r in rows('voyages.txt') if r[5] in lines}
            gerad_depot = manifest['selection']['depot']
            stations = {f'{ours}_0': node for node, ours in manifest['mapping']['stations'].items()}
            ids = list(problem.frame['gerad_trip_id'])
            self.assertEqual(sorted(ids), sorted(voyages))
            expected = {}
            for s, node in stations.items():
                expected[DEPOT, s] = hlp[gerad_depot, node]
                expected[s, DEPOT] = hlp[node, gerad_depot]
            for i, a in enumerate(ids):
                dep_a, start_a, arr_a, end_a = voyages[a]
                self.assertEqual((problem.start_min[i], problem.end_min[i]), (start_a, end_a))
                self.assertAlmostEqual(problem.trip_energy[i], hlp[dep_a, arr_a] * 0.315
                                       + (end_a - start_a - hlp[dep_a, arr_a]) * 11 / 60, places=5)
                expected[DEPOT, i] = hlp[gerad_depot, dep_a]
                expected[i, DEPOT] = hlp[arr_a, gerad_depot]
                for s, node in stations.items():
                    expected[i, s] = hlp[arr_a, node]
                    if hlp[node, dep_a] <= start_a:
                        expected[s, i] = hlp[node, dep_a]
                for j, b in enumerate(ids):
                    dep_b, start_b, _arr_b, _end_b = voyages[b]
                    if i != j and hlp[arr_a, dep_b] <= start_b - end_a <= 45:  # CPAIOR Sec. 2.2 item 2
                        expected[i, j] = hlp[arr_a, dep_b]
            got = {}
            for u, arcs in problem.adjacency.items():
                for v, travel, energy, _kind in arcs:
                    got[u, v] = travel
                    self.assertAlmostEqual(energy, travel * 0.315, places=5)  # readme: 18/60 km/min x 1.05
            self.assertEqual(got, expected)

    def test_constants_match_build_problem(self):
        import inspect
        self.assertEqual(gm.HORIZON_MIN, HORIZON_MIN)
        self.assertIn(f'max_trip2charge={int(gm.MAX_TRIP2CHARGE_MIN)},', inspect.getsource(build_problem))

    def test_beta_flag_removes_long_direct_connections(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = _convert(tmp)
            loose = build_problem(out, 'trips.csv', max_station_to_trip_wait_min=HORIZON_MIN)
            tight = build_problem(out, 'trips.csv', max_station_to_trip_wait_min=HORIZON_MIN, max_trip2trip_min=45)

            def gaps(problem):
                return {(u, v): problem.start_min[v] - problem.end_min[u]
                        for u, arcs in problem.adjacency.items() if u in problem.start_min
                        for v, _t, _e, kind in arcs if kind == 'trip_trip'}
            g_loose, g_tight = gaps(loose), gaps(tight)
            self.assertTrue(all(g <= 45 for g in g_tight.values()))
            self.assertTrue(any(45 < g <= 57 for g in g_loose.values()), 'fixture must contain 46-57 min gaps')
            self.assertEqual(set(g_tight), {k for k, g in g_loose.items() if g <= 45})


class DriverFlagRegressionTests(unittest.TestCase):
    def test_flag_off_is_the_historical_build_problem_call(self):
        from run_capacity_terminal_cg import problem_kwargs
        self.assertEqual(problem_kwargs(None), dict(max_station_to_trip_wait_min=HORIZON_MIN))
        self.assertEqual(problem_kwargs(45), dict(max_station_to_trip_wait_min=HORIZON_MIN, max_trip2trip_min=45.0))
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = _convert(tmp)
            historical = build_problem(out, 'trips.csv', max_station_to_trip_wait_min=HORIZON_MIN)
            flag_off = build_problem(out, 'trips.csv', **problem_kwargs(None))
            self.assertEqual(historical.adjacency, flag_off.adjacency)

    def test_flag_default_is_none_in_cli(self):
        import run_capacity_terminal_cg as driver
        source = Path(driver.__file__).read_text()
        self.assertIn("'--max-trip2trip-min', type=float, default=None", source)
        self.assertIn('build_problem(data, args.csv, **problem_kwargs(args.max_trip2trip_min))', source)


def _toy_problem():
    s = STATIONS[0]
    adj = {DEPOT: [(0, 10.0, 3.15, 'depot_trip')],
           0: [(1, 5.0, 1.575, 'trip_trip')],
           1: [(s, 3.0, 0.945, 'trip_station')],
           s: [(2, 2.0, 0.63, 'station_trip')],
           2: [(DEPOT, 10.0, 3.15, 'trip_depot')]}
    return SimpleNamespace(trips=(0, 1, 2), adjacency=adj, start_min={0: 100.0, 1: 140.0, 2: 220.0},
                           end_min={0: 130.0, 1: 170.0, 2: 250.0}, trip_energy={0: 30.0, 1: 30.0, 2: 30.0})


class GeradReplayAuditTests(unittest.TestCase):
    def test_hand_route_cost_soc_and_curve(self):
        s = STATIONS[0]
        route = dict(trips=[0, 1, 2], route_nodes=[DEPOT, 0, 1, s, 2, DEPOT],
                     charging_stops=dict(stations=[s], cst=[173.0], cet=[193.0], kwh=[30.0]))
        rep = gm.audit_routes(_toy_problem(), [route], depot=DEPOT, plugs={'2190L': 1})
        r = rep['per_route'][0]
        # deadheads 10 + 5 + 3 + 2 + 10 = 30 min; idle: 140-130-5 = 5 at terminal, dwell 173..218 = 45
        self.assertAlmostEqual(r['deadhead_min'], 30.0)
        self.assertAlmostEqual(r['idle_min'], 50.0)
        self.assertAlmostEqual(r['gerad_cost_estimate'], 1000 + 4 * 30 + 2 * 50 + 30)
        stop = r['stops'][0]
        # SOC at arrival 100 - 3.15 - 30 - 1.575 - 30 - 0.945 = 34.33; 20 min at 1.5397 = 30.79 >= 30
        self.assertAlmostEqual(stop['arrival_soc'], 100 - 3.15 - 30 - 1.575 - 30 - 0.945, places=9)
        self.assertTrue(stop['curve_ok'] and stop['period_ok'] and stop['window_inside_dwell'])
        self.assertEqual(stop['periods'], [11, 12])  # [173, 193) touches periods 165-180 and 180-195
        self.assertEqual(rep['beta_violations'], 0)
        self.assertTrue(r['soc_ok'])
        # 30 kWh in 15 minutes is beyond the GERAD curve (23.1 kWh) though fine for a 120 kW linear model
        fast = dict(route, charging_stops=dict(stations=[s], cst=[173.0], cet=[188.0], kwh=[30.0]))
        rep = gm.audit_routes(_toy_problem(), [fast], depot=DEPOT)
        self.assertEqual(rep['curve_violations'], 1)
        self.assertEqual(rep['whole_period_unrealizable'], 0)  # dwell 173..218 holds 2 whole periods
        self.assertEqual((rep['uncovered_trips'], rep['overcovered_trips'], rep['extra_trip_visits']), ([], {}, 0))

    def test_exactly_once_coverage(self):
        """GERAD covers every trip exactly once (CPAIOR eq. (2)); our cover master may ride a trip twice."""
        s = STATIONS[0]
        problem = _toy_problem()
        problem.adjacency[0].append((DEPOT, 10.0, 3.15, 'trip_depot'))
        full = dict(trips=[0, 1, 2], route_nodes=[DEPOT, 0, 1, s, 2, DEPOT],
                    charging_stops=dict(stations=[s], cst=[173.0], cet=[193.0], kwh=[30.0]))
        short = dict(trips=[0], route_nodes=[DEPOT, 0, DEPOT], charging_stops=dict(stations=[], cst=[], cet=[], kwh=[]))
        rep = gm.audit_routes(problem, [full, short, short], depot=DEPOT)
        self.assertEqual((rep['uncovered_trips'], rep['overcovered_trips'], rep['extra_trip_visits']),
                         ([], {'0': 3}, 2))
        rep = gm.audit_routes(problem, [short], depot=DEPOT)
        self.assertEqual((rep['uncovered_trips'], rep['extra_trip_visits']), ([1, 2], 0))

    def test_fleet_lower_bound_rules(self):
        problem = _toy_problem()  # 0 -> 1 direct (gap 10), 1 -> station -> 2: arrive 173, leave by 218
        self.assertEqual(gm.fleet_lower_bound(problem, depot=DEPOT), 1)
        late = _toy_problem()
        late.start_min[1] = 176.0  # gap 46 > beta: the direct arc still exists in the toy adjacency
        self.assertEqual(gm.fleet_lower_bound(late, depot=DEPOT), 2)
        short = _toy_problem()
        short.start_min[2] = 196.0  # leave by 194: no whole 15-min period fits after arrival 173
        self.assertEqual(gm.fleet_lower_bound(short, depot=DEPOT), 2)

    def test_fleet_lower_bound_d150_l814_matches_pilot_fleet(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, _ = _convert(tmp)
            loose = build_problem(out, 'trips.csv', max_station_to_trip_wait_min=HORIZON_MIN)
        self.assertEqual(gm.fleet_lower_bound(loose, depot=DEPOT), 9)  # beta applied inside, not by the graph

    def test_contested_cg_solution_audit(self):
        """End-to-end on contested_problem: plug-feasible at minute level; GERAD period/curve checks run."""
        from capacity_event_pricer import CapacityTerminalNetwork
        from run_capacity_terminal_cg import run
        from test_capacity_event_pricer import KW, PLUGS, contested_problem, flat_prices
        net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
        with tempfile.TemporaryDirectory() as tmp:
            res = run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=20)
            routes = json.loads((Path(tmp) / 'run' / 'selected_routes.json').read_text())
        self.assertEqual(res['selected_plug_violations'], {})
        linear = gm.audit_routes(contested_problem(), routes, depot=DEPOT, plugs=PLUGS,
                                 battery_kwh=KW['g_kwh'], segments=gm.linear_segments(KW['charge_kw'], KW['g_kwh']))
        self.assertEqual(linear['curve_violations'], 0)       # our own physics replays cleanly
        self.assertEqual(linear['soc_violations'], 0)
        self.assertEqual(linear['window_outside_dwell'], 0)
        self.assertEqual(linear['stops'], sum(len(r['charging_stops']['cst']) for r in routes))
        visits = [t for r in routes for t in r['trips']]
        self.assertEqual(linear['uncovered_trips'], [])
        self.assertEqual(linear['extra_trip_visits'], len(visits) - len(set(visits)))
        for key, load in linear['period_plug_violations'].items():
            self.assertGreater(load, PLUGS[key.split(':')[0]])
        slow = gm.audit_routes(contested_problem(), routes, depot=DEPOT, plugs=PLUGS, battery_kwh=KW['g_kwh'],
                               segments=((240.0, 1.0),))  # 60 kW: the 22.5-minute windows cannot deliver
        self.assertGreater(slow['curve_violations'], 0)


if __name__ == '__main__':
    unittest.main()
