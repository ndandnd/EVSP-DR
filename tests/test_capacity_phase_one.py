"""Phase-I oracle captures every generated arc before pruning and enumerates starts minute by minute."""
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import run_terminal_energy_cg  # fee-zero default
import capacity_event_pricer as cap
import event_pricer_network as event
from audit_giro_known_columns import DEPOT, STATIONS
from config import BUS_COST_KX
from run_capacity_terminal_cg import run
from utils_v2 import base_station_name

A = STATIONS[0]
BA = base_station_name(A)
PARX = next(s for s in STATIONS if base_station_name(s) == 'PARX')
KW = dict(soc_step=60, block_min=5, g_kwh=240, charge_kw=240, reserve_kwh=0)


def problem(two=True, free=False):
    trips = (0, 1) if two else (0,)
    stations = (A, PARX) if free else (A,)
    adj = {DEPOT: [(t, 0., 0., 'depot_trip') for t in trips]}
    for t in trips:
        adj[t] = [(DEPOT, 0., 0., 'trip_depot')] + [(s, 0., 0., 'trip_station') for s in stations]
    for s in stations:
        adj[s] = [(DEPOT, 0., 0., 'station_depot')] + ([(1, 0., 0., 'station_trip')] if two else [])
    return SimpleNamespace(trips=trips, start_min={0: 0., 1: 50.}, end_min={0: 10., 1: 60.},
                           trip_energy={0: 120., 1: 180.}, adjacency=adj)


def prices():
    return {base_station_name(s): {h: (0.1 if h == 0 else 2.0 + h) for h in range(27)} for s in STATIONS}


class Unpruned(event.EventExpandedNetwork):
    def __init__(self, *args, **kwargs):
        self.oracle_out = {}
        super().__init__(*args, arc_mode='explicit', **kwargs)

    def _add(self, source, target, cost, trip, action):
        self.oracle_out.setdefault(source, []).append((target, dict(action)))
        super()._add(source, target, cost, trip, action)


def enumerate_rc(prob, tariff, trip_duals, beta, gamma, plug_duals):
    graph = Unpruned(prob, tariff, **KW)
    cache = {}
    def surcharge(action):
        if action['kind'] != 'charge':
            return 0.
        station = base_station_name(action['station'])
        arr, latest = action['arrival_min'], action['deadline_min']
        duration = action['kwh'] * 60 / graph.charge_kw
        key = station, arr, latest, duration
        if key not in cache:
            # Fixture times/durations and all discontinuities are integers. Enumerating every
            # integer start is exhaustive here, independently of production candidate arrays.
            assert all(abs(v - round(v)) < 1e-9 for v in (arr, latest, duration))
            cache[key] = min(sum(plug_duals.get((station, m), 0.)
                                 for m in range(start, start + round(duration)))
                             for start in range(round(arr), round(latest - duration) + 1))
        return cache[key]
    best = math.inf
    count = 0
    def visit(node, actions, resource_cost):
        nonlocal best, count
        for target, action in graph.oracle_out.get(node, []):
            path = actions + [action]
            value = resource_cost + surcharge(action)
            if target != graph.SINK:
                visit(target, path, value)
                continue
            trips = [a['trip'] for a in path if a['kind'] == 'source'] + [a['next_trip'] for a in path if a.get('next_trip') is not None]
            _, last_trip, level = graph.node_meta[node]
            energy = (graph.grid[action['exit_level']] - action['outbound_kwh'] if action['kind'] == 'charge'
                      else graph.grid[level] - prob.trip_energy[last_trip] - action['deadhead_kwh'])
            best = min(best, value - sum(trip_duals.get(t, 0.) for t in trips) - beta * energy - gamma)
            count += 1
    visit(0, [], 0.)
    assert count > 0
    return best


class CapacityPhaseOneTests(unittest.TestCase):
    def test_all_arc_window_oracle_and_zero_real_costs(self):
        for free in (False, True):
            for plug_duals in ({}, {(BA, m): 1.0 for m in range(10, 25)},
                               {(BA, m): 0.03 for m in range(1560)}):
                with mock.patch.object(cap, 'CHARGE_START_COST', 9.), mock.patch.object(event, 'CHARGE_START_COST', 9.):
                    prob, tariff = problem(free=free), prices()
                    net = cap.CapacityTerminalNetwork(prob, tariff, plugs={BA: 1, 'PARX': None}, **KW)
                    alpha, beta, gamma = {0: 7., 1: 11.}, .17, -.3
                    batch = net.capacity_terminal_batch(alpha, plug_duals, terminal_dual=beta, route_dual=gamma,
                                                        objective='artificial-elimination')
                    if not free and plug_duals:
                        self.assertEqual(batch[0]['record']['trips'], [0, 1])
                        self.assertEqual(len(batch[0]['record']['expanded_grid_charging_stops']['stations']), 2)
                    self.assertAlmostEqual(batch[0]['rc'], enumerate_rc(prob, tariff, alpha, beta, gamma, plug_duals), places=7)
                    for item in batch:
                        record = item['record']
                        expected = -sum(alpha[t] for t in record['trips']) - beta * record['terminal_energy_kwh'] - gamma
                        expected += sum(plug_duals.get(k, 0.) * c for k, c in cap.record_occupancy(record).items())
                        self.assertAlmostEqual(item['rc'], expected, places=7)
                        self.assertGreaterEqual(record['cost'], BUS_COST_KX)  # provenance still physical
                    phase_two = net.capacity_terminal_batch(alpha, plug_duals, terminal_dual=beta, route_dual=gamma)
                    for item in phase_two:
                        r = item['record']
                        expected = r['cost'] - sum(alpha[t] for t in r['trips']) - beta * r['terminal_energy_kwh'] - gamma
                        expected += sum(plug_duals.get(k, 0.) * c for k, c in cap.record_occupancy(r).items())
                        self.assertAlmostEqual(item['rc'], expected, places=7)

    def test_terminal_window_can_move_to_expensive_hour_in_phase_one(self):
        net = cap.CapacityTerminalNetwork(problem(two=False), prices(), plugs={BA: 1}, **KW)
        duals = {(BA, m): 1. for m in range(10, 60)}
        result = net.capacity_terminal_batch({0: 1.}, duals, terminal_dual=1., objective='artificial-elimination')[0]
        self.assertEqual(result['record']['terminal_energy_kwh'], 240.)
        self.assertGreaterEqual(result['record']['expanded_grid_charging_stops']['cst'][0], 60.)
        self.assertAlmostEqual(result['rc'], -241.)
        self.assertGreater(result['record']['cost'] - BUS_COST_KX, 12.)  # expensive-hour provenance retained

    def test_fresh_terminal_target_discovers_route_and_feasible_pool(self):
        net = cap.CapacityTerminalNetwork(problem(two=False), prices(), plugs={BA: 1}, **KW)
        with tempfile.TemporaryDirectory() as tmp:
            result = run(net, Path(tmp) / 'run', target=200., fleet_cap=1, cg_seconds=10, mip_seconds=2)
            self.assertEqual(result['cg_stop'], 'pricing_certified')
            self.assertTrue(result['cg_pricing_certified'])
            self.assertEqual(result['fleet_stage']['buses'], 1)
            self.assertEqual(result['selected_plug_violations'], {})
            self.assertGreaterEqual(result['selected_terminal_kwh'], 200.)

    def test_optimistic_override_accepts_zero_cost_window_search(self):
        from optimistic_event_pricer import OptimisticCapacityNetwork
        net = OptimisticCapacityNetwork(problem(two=False), prices(), plugs={BA: 1}, **KW)
        duals = {(BA, m): 1. for m in range(10, 60)}
        item = net.capacity_terminal_batch({0: 1.}, duals, terminal_dual=1., route_dual=-.3,
                                           objective='artificial-elimination')[0]
        r = item['record']
        expected = -1. - r['terminal_energy_kwh'] + .3
        expected += sum(duals.get(k, 0.) * c for k, c in net.column_occupancy(r).items())
        self.assertAlmostEqual(item['rc'], expected, places=7)
        self.assertTrue(r['optimistic_relaxation'])
