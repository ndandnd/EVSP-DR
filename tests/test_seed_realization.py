"""Sequential-ladder seeding: re-realize inherited seed columns under the current station power."""
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_station_power import BA, KW, PLUGS, A, problem, prices  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork  # noqa: E402
from run_exact_pool_mip import validate_injected_route  # noqa: E402
from seed_realization import (instance_trip_map, load_run_seeds, map_routes,  # noqa: E402
                              realize_seeds)
from utils_v2 import base_station_name  # noqa: E402

BASE_COMMIT = '3a0ab6a8'
ALPHA = {0: 100030.0, 1: 100020.0}


def net_at(station_kw=None, prob=None):
    return CapacityTerminalNetwork(prob or problem(), prices(), plugs=PLUGS, station_kw=station_kw, **KW)


def source_route():
    """A [0, 1] column priced at uniform 240 kW (charges at station A in 45 min)."""
    batch = net_at().capacity_terminal_batch(ALPHA, {}, limit=50)
    return next(r['record'] for r in batch if r['record']['trips'] == [0, 1])


def sessions(record, base):
    stops = record['expanded_grid_charging_stops']
    return [(c, e, k) for s, c, e, k in zip(stops['stations'], stops['cst'], stops['cet'], stops['kwh'])
            if base_station_name(s) == base]


def write_csv(path, rows):
    fields = ['Identifier', 'From1', 'Start1', 'End1', 'To1', 'Distance1', 'Usage kWh', 'count_trip_id',
              'Ordered_Trip_ID']
    with open(path, 'w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for i, (oid, start, end, usage) in enumerate(rows):
            writer.writerow(['Regular', '4808', start, end, '2190', '1.0', usage, i, oid])


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class RealizationTests(unittest.TestCase):
    def test_parx60_style_realization_changes_charging_but_keeps_trips(self):
        src = source_route()
        self.assertTrue(sessions(src, BA))
        for cst, cet, kwh in sessions(src, BA):
            self.assertAlmostEqual(cet - cst, kwh / 4.0, places=6)          # 240 kW source
        slow = net_at({BA: 60})
        records, report = realize_seeds(slow, [src])
        self.assertEqual(report['sequences_realized'], 1)
        self.assertEqual(report['sequences_rejected'], 0)
        self.assertGreaterEqual(len(records), 1)
        self.assertNotIn(src['expanded_grid_charging_stops'],
                         [r['expanded_grid_charging_stops'] for r in records])
        for rec in records:
            self.assertEqual(rec['trips'], src['trips'])
            for cst, cet, kwh in sessions(rec, BA):
                self.assertAlmostEqual(cet - cst, kwh, places=6)            # 60 kW: one minute per kWh
            self.assertIsNone(validate_injected_route(slow.problem, rec, slow.g, slow.power, slow.reserve, 1560.0,
                                                      arrival_grace_min=0.0))
        # same terminal energy as the source costs more now (A at 60 kW cannot deliver it in time)
        same = [r for r in records if abs(r['terminal_energy_kwh'] - src['terminal_energy_kwh']) < 1e-9]
        self.assertTrue(same and same[0]['cost'] > src['cost'])
        # the stale source column itself fails replay under the new physics
        self.assertIsNotNone(validate_injected_route(slow.problem, src, slow.g, slow.power, slow.reserve, 1560.0,
                                                     arrival_grace_min=0.0))
        cheapest, rep = realize_seeds(slow, [src], mode='cheapest')
        self.assertEqual(len(cheapest), 1)
        self.assertEqual(cheapest[0]['cost'], min(r['cost'] for r in records))

    def test_frontier_includes_capacitated_terminal_alternatives(self):
        net = net_at()
        records, _ = realize_seeds(net, [{'trips': [0]}], mode='frontier')
        energies = [r['terminal_energy_kwh'] for r in records]
        self.assertEqual(energies, sorted(energies))
        self.assertEqual(max(energies), 240.0)       # full recharge at a capacitated station before return
        costs = [r['cost'] for r in records]
        self.assertEqual(costs, sorted(costs))

    def test_matched_mode_keeps_cheapest_and_source_energy_routes(self):
        net = net_at({BA: 60})
        frontier, _ = realize_seeds(net, [{'trips': [0, 1]}], mode='frontier')
        by_energy = {r['terminal_energy_kwh']: r['cost'] for r in frontier}
        self.assertGreater(len(by_energy), 2)
        records, report = realize_seeds(net, [{'trips': [0, 1], 'terminal_energy_kwh': 75.0},
                                              {'trips': [0, 1], 'terminal_energy_kwh': 1000.0}])
        self.assertEqual(report['mode'], 'matched')
        self.assertEqual(report['duplicate_sequences'], 1)
        cheapest = min(frontier, key=lambda r: r['cost'])
        least_75 = min((r for r in frontier if r['terminal_energy_kwh'] >= 75.0), key=lambda r: r['cost'])
        most = max(frontier, key=lambda r: r['terminal_energy_kwh'])   # nothing returns 1000 kWh
        self.assertEqual([(r['cost'], r['terminal_energy_kwh']) for r in records],
                         sorted({(r['cost'], r['terminal_energy_kwh']) for r in (cheapest, least_75, most)}))
        bare, _ = realize_seeds(net, [{'trips': [0, 1]}])               # no source energy: cheapest only
        self.assertEqual([r['cost'] for r in bare], [cheapest['cost']])

    def test_infeasible_sequence_rejected_with_reason(self):
        net = net_at({BA: 60}, problem((A,), gap=40.0))
        records, report = realize_seeds(net, [{'trips': [0, 1]}, {'trips': [0]}, {'trips': [0, 1]},
                                              {'trips': []}, {'trips': [1, 1]}, {'trips': [7]}])
        self.assertEqual(report['sequence_rejections'], {'no_feasible_realization': 1})
        self.assertEqual(report['route_rejections'],
                         {'empty_route': 1, 'repeated_trip': 1, 'trip_not_in_current_instance': 1})
        self.assertEqual(report['duplicate_sequences'], 1)
        self.assertEqual({tuple(r['trips']) for r in records}, {(0,)})


class TripIdentityTests(unittest.TestCase):
    def test_ordered_trip_id_mapping_across_nested_instances(self):
        with tempfile.TemporaryDirectory() as tmp:
            k, k1 = Path(tmp) / 'k.csv', Path(tmp) / 'k1.csv'
            write_csv(k, [(11, '4:00', '5:00', 10.0), (12, '6:00', '7:00', 12.0), (13, '8:00', '9:00', 9.0)])
            # k+1 interleaves a new duty's trip (Ordered_Trip_ID 99) and drops trip 13
            write_csv(k1, [(11, '4:00', '5:00', 10.0), (99, '5:30', '5:50', 3.0), (12, '6:00', '7:00', 12.0)])
            mapping, conflicts, record = instance_trip_map(k, k1)
            self.assertEqual(mapping, {0: 0, 1: 2, 2: None})
            self.assertEqual(conflicts, set())
            self.assertEqual(record['identity'], 'Ordered_Trip_ID')
            routes, stats = map_routes([{'trips': [0, 1]}, {'trips': [1, 2]}, {'trips': [2]}], mapping, conflicts)
            self.assertEqual(routes, [{'trips': [0, 2]}, {'trips': [2]}])
            self.assertEqual(stats['routes_with_dropped_trips'], 1)
            self.assertEqual(stats['mapping_rejections'], {'empty_after_mapping': 1})
            # same id, different trip: identity conflict, the route is rejected (not silently remapped)
            write_csv(k1, [(11, '4:00', '5:00', 10.0), (12, '6:05', '7:00', 12.0)])
            mapping, conflicts, _ = instance_trip_map(k, k1)
            self.assertEqual(conflicts, {1})
            routes, stats = map_routes([{'trips': [0, 1]}, {'trips': [0]}], mapping, conflicts)
            self.assertEqual(routes, [{'trips': [0]}])
            self.assertEqual(stats['mapping_rejections'], {'trip_identity_conflict': 1})


class DriverTests(unittest.TestCase):
    def _source_run(self, tmp):
        from run_capacity_terminal_cg import run
        out = Path(tmp) / 'k240'
        res = run(net_at(), out, target=0.0, fleet_cap=2, cg_seconds=60, mip_seconds=10)
        self.assertTrue(res['cg_pricing_certified'])
        instance = Path(tmp) / 'instance.csv'
        write_csv(instance, [(5, '0:00', '0:10', 190.0), (6, '3:00', '3:10', 100.0)])
        res['input_hashes'] = {str(instance): file_sha(instance)}
        res['inputs'] = dict(data_dir=tmp, instance=str(instance), tariff=str(instance))
        (out / 'summary.json').write_text(json.dumps(res, indent=2) + '\n')
        return out, instance

    def test_seed_from_previous_run_under_new_power(self):
        from run_capacity_terminal_cg import run
        with tempfile.TemporaryDirectory() as tmp:
            out, instance = self._source_run(tmp)
            for scope, mode in (('selected', 'matched'), ('pool', 'frontier')):
                routes, csv_path, provenance = load_run_seeds(out, scope)
                self.assertEqual(provenance['columns_scope'], 'full_file')
                mapping, conflicts, provenance['trip_identity'] = instance_trip_map(csv_path, instance)
                seeds, provenance['mapping'] = map_routes(routes, mapping, conflicts)
                slow = net_at({BA: 60})
                res = run(slow, Path(tmp) / f'k60_{scope}', target=0.0, fleet_cap=2, cg_seconds=60, mip_seconds=10,
                          seeds=seeds, seed_realization=dict(mode=mode, provenance=dict(sources=[provenance])))
                rep = res['seed_realization']
                self.assertTrue(res['cg_pricing_certified'])
                self.assertEqual(rep['initial_columns'], 'realized_seeds')
                self.assertGreater(rep['admitted_columns'], 0)
                self.assertEqual(rep['admitted_columns'] + rep['realized_duplicates_in_master'],
                                 rep['realized_records'])
                self.assertEqual(rep['sources'][0]['trip_identity']['identity'], 'Ordered_Trip_ID')
                columns = [json.loads(line) for line in
                           (Path(tmp) / f'k60_{scope}' / 'columns.jsonl').read_text().splitlines()]
                for rec in columns[:rep['admitted_columns']]:
                    self.assertIn('seed_realization', rec)
                    self.assertIsNone(validate_injected_route(slow.problem, rec, slow.g, slow.power, slow.reserve,
                                                              1560.0, arrival_grace_min=0.0))

    def test_columns_hash_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, _instance = self._source_run(tmp)
            # appended without a recorded hash (as a dive does): only the authenticated CG prefix is used
            with (out / 'columns.jsonl').open('a') as stream:
                stream.write(json.dumps({'trips': [0, 1], 'cost': 0.0}) + '\n')
            routes, _, provenance = load_run_seeds(out, 'pool')
            self.assertEqual(provenance['columns_scope'], 'cg_prefix')
            self.assertEqual(provenance['unauthenticated_tail_lines'], 1)
            self.assertNotIn({'trips': [0, 1], 'cost': 0.0}, routes)
            # a modified authenticated line is refused
            lines = (out / 'columns.jsonl').read_text().splitlines(keepends=True)
            lines[0] = lines[0].replace('"cost": ', '"cost": 1', 1)
            (out / 'columns.jsonl').write_text(''.join(lines))
            with self.assertRaises(ValueError):
                load_run_seeds(out, 'pool')

    def test_source_instance_hash_is_enforced(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, instance = self._source_run(tmp)
            other = Path(tmp) / 'other.csv'
            write_csv(other, [(5, '0:00', '0:10', 190.0)])
            with self.assertRaises(ValueError):
                load_run_seeds(out, 'selected', source_csv=other)

    def test_seeds_refused_under_station_power_without_realization(self):
        from run_capacity_terminal_cg import run
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                run(net_at({BA: 60}), Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=30, mip_seconds=5,
                    seeds=[source_route()])

    def test_all_seeds_rejected_falls_back_to_default_columns(self):
        from run_capacity_terminal_cg import run
        with tempfile.TemporaryDirectory() as tmp:
            net = net_at({BA: 60}, problem((A,), gap=40.0))
            res = run(net, Path(tmp) / 'run', target=0.0, fleet_cap=2, cg_seconds=60, mip_seconds=10,
                      seeds=[{'trips': [0, 1]}], seed_realization=dict(mode='frontier'))
            rep = res['seed_realization']
            self.assertEqual(rep['sequence_rejections'], {'no_feasible_realization': 1})
            self.assertEqual(rep['admitted_columns'], 0)
            self.assertEqual(rep['initial_columns'], 'default_direct_singletons')
            # (trip 1 is unreachable from the depot in this fixture: the instance itself is infeasible)
            plain = run(net_at({BA: 60}, problem((A,), gap=40.0)), Path(tmp) / 'plain', target=0.0, fleet_cap=2,
                        cg_seconds=60, mip_seconds=10)
            self.assertEqual(res['cg_stop'], plain['cg_stop'])
            self.assertEqual((Path(tmp) / 'run' / 'columns.jsonl').read_bytes(),
                             (Path(tmp) / 'plain' / 'columns.jsonl').read_bytes())


def load_base_module():
    """run_capacity_terminal_cg.py as of the base commit (historical seed path reference)."""
    source = subprocess.run(['git', 'show', f'{BASE_COMMIT}:src/run_capacity_terminal_cg.py'], cwd=REPO,
                            check=True, text=True, capture_output=True).stdout
    module = types.ModuleType('run_capacity_terminal_cg_base')
    module.__file__ = str(REPO / 'src/run_capacity_terminal_cg.py')
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
    return module


class UniformPathUnchangedTests(unittest.TestCase):
    TIMING = {'cg_seconds', 'lp_seconds', 'pricing_seconds', 'last_iteration', 'fleet_stage', 'charging_stage'}

    def test_uniform_seeded_and_default_runs_byte_identical_to_base_commit(self):
        import run_capacity_terminal_cg as current
        base = load_base_module()
        seed = source_route()
        for seeds in ([], [seed]):
            outputs = {}
            with tempfile.TemporaryDirectory() as tmp:
                for name, module in (('base', base), ('current', current)):
                    out = Path(tmp) / name
                    res = module.run(net_at(), out, target=0.0, fleet_cap=2, cg_seconds=60, mip_seconds=10,
                                     seeds=[dict(s) for s in seeds])
                    outputs[name] = dict(
                        columns=(out / 'columns.jsonl').read_bytes(),
                        selected=(out / 'selected_routes.json').read_bytes(),
                        summary_keys=sorted(res),
                        summary={k: v for k, v in res.items() if k not in self.TIMING})
            self.assertEqual(outputs['base'], outputs['current'], f'seeds={len(seeds)}')


if __name__ == '__main__':
    unittest.main()
