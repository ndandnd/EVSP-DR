"""Integer-aware column generation (src/integer_pricing.py, --integer-pricing-seconds)."""
import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_terminal_energy_cg  # noqa: F401,E402  (zero start fee like the campaign)
from audit_giro_known_columns import DEPOT  # noqa: E402
from capacity_event_pricer import CapacityTerminalNetwork, record_occupancy  # noqa: E402
from config import BUS_COST_KX  # noqa: E402
from integer_pricing import feasible_partial, selection_status  # noqa: E402
from run_terminal_energy_cg import audit_energy  # noqa: E402
from terminal_energy_pricer import TerminalEnergyNetwork  # noqa: E402
from test_capacity_event_pricer import A, B, BA, KW, PLUGS, contested_problem, flat_prices  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = '40c531a1'
CERTIFICATE_KEYS = ('cg_stop', 'cg_pricing_certified', 'columns', 'plug_rows_generated', 'columns_sha256',
                    'weighted_full_graph_capacity_lp_lower_bound', 'certificate_tolerance', 'proof_scope')


def seed_route(trips, station, cst, energy=20.0):
    """One contested_problem route charging at `station` from minute `cst` (explicit window)."""
    prob = contested_problem()
    for t in (0, 2):
        prob.adjacency[t] = [a for a in prob.adjacency[t] if a[0] in (station, DEPOT)]
    net = TerminalEnergyNetwork(prob, flat_prices(), arc_mode='explicit', **KW)

    def visit(node, actions):
        for _cost, e, terminal in net.terminal_options.get(node, []):
            acts = actions + [terminal]
            got = ([a['trip'] for a in acts if a['kind'] == 'source']
                   + [a['next_trip'] for a in acts if a.get('next_trip') is not None])
            if got == list(trips) and e == energy and terminal['kind'] == 'direct':
                acts = copy.deepcopy(acts)
                for a in acts:
                    if a['kind'] == 'charge':
                        a['cst'], a['cet'] = cst, cst + a['kwh'] * 60.0 / net.charge_kw
                rec = net._record(acts)
                rec['terminal_energy_kwh'] = e
                rec = audit_energy(net, rec)
                rec['capacity_occupancy'] = sorted([s, m, c] for (s, m), c in record_occupancy(rec).items())
                return rec
        for target, _c, _d, action in net.out[node]:
            if target != net.SINK:
                found = visit(target, actions + [action])
                if found:
                    return found
        return None
    return visit(0, [])


def infeasible_pool_seeds():
    """Certified-LP pool with no plug-feasible 2-bus selection.

    Each 2-trip route must charge 90 kWh (22.5 min at 240 kW) inside [10, 40); two such windows at
    one single-plug station always overlap, so an integer solution needs one bus at A and one at B.
    The seeds pair the routes the other way: (0,1)@A, (2,3)@A, (0,3)@B, (2,1)@B. x = 1/2 on all four
    covers every trip, loads every plug minute to exactly 1 and costs 2*BUS + 13.5 = the full
    capacity-LP optimum, so CG certifies without generating a cross-station pair, while every
    2-route cover in the pool puts both buses on the same plug.
    """
    return [seed_route((0, 1), A, 10.0), seed_route((2, 3), A, 17.5),
            seed_route((0, 3), B, 10.0), seed_route((2, 1), B, 17.5)]


def run_fixture(tmp, name, *, seeds=(), runner=None, **kwargs):
    if runner is None:
        from run_capacity_terminal_cg import run as runner
    net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
    res = runner(net, Path(tmp) / name, target=0.0, fleet_cap=2, cg_seconds=120, mip_seconds=20,
                 seeds=list(seeds), **kwargs)
    selected = Path(tmp) / name / 'selected_routes.json'
    return res, (json.loads(selected.read_text()) if selected.exists() else [])


def plug_load(routes):
    load = {}
    for r in routes:
        for s, m, c in r['capacity_occupancy']:
            load[(s, m)] = load.get((s, m), 0) + c
    return load


def assert_certificate_equal(test, a, b):
    for key in CERTIFICATE_KEYS:
        test.assertEqual(a.get(key), b.get(key), key)
    for key in ('rmp_objective', 'min_reduced_cost', 'columns', 'plug_rows'):
        test.assertEqual(a['last_iteration'][key], b['last_iteration'][key], key)


class SelectionStatusTests(unittest.TestCase):
    def test_violation_vector(self):
        seeds = infeasible_pool_seeds()
        st = selection_status(seeds, [0, 1], plugs=PLUGS, trips=(0, 1, 2, 3), target=0.0, fleet_cap=2, g=240)
        self.assertFalse(st['feasible'])
        self.assertEqual(st['uncovered'], [])
        self.assertTrue(st['overbooked'])
        self.assertTrue(all(k[0] == BA for k in st['overbooked']))
        st = selection_status(seeds, [0], plugs=PLUGS, trips=(0, 1, 2, 3), target=0.0, fleet_cap=2, g=240)
        self.assertEqual(st['uncovered'], [2, 3])
        self.assertEqual(st['violation'], 2)
        st = selection_status(seeds, [0, 3], plugs=PLUGS, trips=(0, 1, 2, 3), target=500.0, fleet_cap=2, g=240)
        self.assertAlmostEqual(st['energy_short_kwh'], 460.0)

    def test_feasible_partial_removes_overbooking_route(self):
        seeds = infeasible_pool_seeds()
        destroy = feasible_partial(seeds, PLUGS, [0, 1], [])  # (0,1)@A and (2,3)@A collide on A
        self.assertEqual(len(destroy), 1)
        self.assertIn(destroy[0], (0, 1))
        self.assertEqual(feasible_partial(seeds, PLUGS, [0, 3], []), [])
        self.assertEqual(feasible_partial(seeds, PLUGS, [0, 1], [1]), [1])


class OffFlagRegressionTests(unittest.TestCase):
    def test_flag_off_is_bit_identical_to_base_commit(self):
        try:
            source = subprocess.run(['git', '-C', str(ROOT), 'show', f'{BASE_COMMIT}:src/run_capacity_terminal_cg.py'],
                                    check=True, capture_output=True, text=True).stdout
        except (OSError, subprocess.CalledProcessError):
            self.skipTest('base commit not available')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'base_run_capacity_terminal_cg.py'
            path.write_text(source)
            spec = importlib.util.spec_from_file_location('base_run_capacity_terminal_cg', path)
            base = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(base)
            from run_capacity_terminal_cg import run
            for seeds in ((), infeasible_pool_seeds()):
                ref, ref_sel = run_fixture(tmp, f'base{len(seeds)}', seeds=seeds, runner=base.run)
                new, new_sel = run_fixture(tmp, f'new{len(seeds)}', seeds=seeds, runner=run)
                off, off_sel = run_fixture(tmp, f'off{len(seeds)}', seeds=seeds, runner=run,
                                           integer_pricing_seconds=0.0)
                for res, sel, name in ((new, new_sel, 'new'), (off, off_sel, 'off')):
                    self.assertEqual((Path(tmp) / f'base{len(seeds)}' / 'columns.jsonl').read_bytes(),
                                     (Path(tmp) / f'{name}{len(seeds)}' / 'columns.jsonl').read_bytes())
                    assert_certificate_equal(self, ref, res)
                    self.assertEqual(sel, ref_sel)
                    self.assertNotIn('integer_pricing', res)
                    for key in ('plug_rows_in_mip', 'selected_plug_violations', 'selected_terminal_kwh'):
                        self.assertEqual(ref.get(key), res.get(key), key)
                    self.assertEqual(ref['fleet_stage']['status'], res['fleet_stage']['status'])
                    self.assertEqual(ref['fleet_stage']['buses'], res['fleet_stage']['buses'])
                    self.assertEqual(ref.get('charging_stage'), res.get('charging_stage'))


class IntegerInfeasiblePoolTests(unittest.TestCase):
    def test_repairs_certified_pool_with_no_plug_feasible_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            off, off_sel = run_fixture(tmp, 'off', seeds=infeasible_pool_seeds())
            self.assertTrue(off['cg_pricing_certified'], off['cg_stop'])
            self.assertAlmostEqual(off['last_iteration']['rmp_objective'], 2 * BUS_COST_KX + 13.5, places=6)
            self.assertEqual(off['fleet_stage']['status'], 3, 'fixture must make the pool MIP infeasible')
            self.assertEqual(off_sel, [])
            on, on_sel = run_fixture(tmp, 'on', seeds=infeasible_pool_seeds(), integer_pricing_seconds=30)
            log = json.loads((Path(tmp) / 'on' / 'integer_pricing_log.json').read_text())
            routes = json.loads((Path(tmp) / 'on' / 'integer_pricing_routes.json').read_text())
        assert_certificate_equal(self, off, on)  # the heuristic never touches the LP certificate
        ip = on['integer_pricing']
        self.assertTrue(ip['label'].startswith('HEURISTIC'))
        self.assertFalse(ip['initial']['feasible'])
        self.assertTrue(ip['final']['feasible'])
        self.assertNotEqual(ip['columns_sha256_after'], on['columns_sha256'])
        for sel in (on_sel, routes):
            self.assertEqual({t for r in sel for t in r['trips']}, {0, 1, 2, 3})
            self.assertLessEqual(len(sel), 2)
            self.assertTrue(all(v <= PLUGS[s] for (s, _m), v in plug_load(sel).items()))
        self.assertEqual(on['selected_plug_violations'], {})
        # the LP bound is attained: the repaired schedule is optimal (one bus at A, one at B)
        self.assertAlmostEqual(on['charging_stage']['cost'], 13.5, places=6)
        self.assertAlmostEqual(ip['final']['cost'], 2 * BUS_COST_KX + 13.5, places=6)
        # route replacement: with Ĵ = {(0,1)@A} the repair column covers {2, 3} and avoids A's busy minutes
        steps = [h for h in log if h['partial'] == [0] and h['uncovered'] == [2, 3]]
        self.assertTrue(steps)
        self.assertTrue(any(r['trips'] == [2, 3] for h in steps for r in h['rounds']))
        self.assertTrue(any(h.get('accepted') for h in log))

    def test_paper_repair_only_rep_also_repairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            on, on_sel = run_fixture(tmp, 'on', seeds=infeasible_pool_seeds(), integer_pricing_seconds=30,
                                     integer_pricing_options=dict(rep_columns='repair'))
        self.assertTrue(on['integer_pricing']['final']['feasible'])
        self.assertEqual({t for r in on_sel for t in r['trips']}, {0, 1, 2, 3})
        self.assertEqual(on['selected_plug_violations'], {})


class ContestedProblemTests(unittest.TestCase):
    def test_contested_problem_incumbent_is_plug_feasible_and_not_worse(self):
        with tempfile.TemporaryDirectory() as tmp:
            off, off_sel = run_fixture(tmp, 'off')
            on, on_sel = run_fixture(tmp, 'on', integer_pricing_seconds=30)
            routes = json.loads((Path(tmp) / 'on' / 'integer_pricing_routes.json').read_text())
        assert_certificate_equal(self, off, on)
        ip = on['integer_pricing']
        self.assertTrue(ip['initial']['feasible'])
        self.assertTrue(ip['final']['feasible'])
        self.assertEqual({t for r in routes for t in r['trips']}, {0, 1, 2, 3})
        self.assertTrue(all(v <= PLUGS[s] for (s, _m), v in plug_load(routes).items()))
        self.assertLessEqual(len(on_sel), len(off_sel))
        self.assertLessEqual(on['charging_stage']['cost'], off['charging_stage']['cost'] + 1e-6)
        self.assertLessEqual(on['charging_stage']['cost'], ip['final']['charging_cost'] + 1e-6)
        self.assertGreaterEqual(on['charging_stage']['cost'] + 2 * BUS_COST_KX + 1e-6,
                                on['last_iteration']['rmp_objective'])
        self.assertEqual(on['selected_plug_violations'], {})

    def test_dive_start_and_energy_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            on, on_sel = run_fixture(tmp, 'dive', dive_seconds=30, integer_pricing_seconds=30)
            self.assertEqual(on['dive']['state'], 'integral')
            self.assertEqual(on['integer_pricing']['initial']['origin'], 'dive')
            self.assertLessEqual(on['integer_pricing']['final']['cost'],
                                 2 * BUS_COST_KX + on['dive']['charging_cost'] + 1e-6)
            net = CapacityTerminalNetwork(contested_problem(), flat_prices(), plugs=PLUGS, **KW)
            from run_capacity_terminal_cg import run
            res = run(net, Path(tmp) / 'energy', target=60.0, fleet_cap=2, cg_seconds=120, mip_seconds=20,
                      seeds=infeasible_pool_seeds(), integer_pricing_seconds=30)
            sel = json.loads((Path(tmp) / 'energy' / 'selected_routes.json').read_text())
        self.assertTrue(res['integer_pricing']['final']['feasible'])
        self.assertGreaterEqual(sum(r['terminal_energy_kwh'] for r in sel), 60.0 - 1e-9)
        self.assertEqual({t for r in sel for t in r['trips']}, {0, 1, 2, 3})
        self.assertEqual(res['selected_plug_violations'], {})


if __name__ == '__main__':
    unittest.main()
