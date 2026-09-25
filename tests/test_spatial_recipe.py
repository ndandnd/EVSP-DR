import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'src'))

from run_terminal_energy_cg import resolve_inputs  # noqa: E402  (sets zero fee)
import config  # noqa: E402
from audit_giro_known_columns import DEPOT, STATIONS  # noqa: E402
from terminal_duplicate_cleanup import frontier  # noqa: E402
from terminal_energy_pricer import TerminalEnergyNetwork  # noqa: E402
from utils_v2 import load_station_hourly_prices  # noqa: E402
from config import BUS_COST_KX, CHARGING_STATIONS  # noqa: E402

A, B = STATIONS[0], STATIONS[1]  # 2190L_0, 4808_0


def two_station_problem():
    """Trip 0 drains the bus; both stations are free to reach before trip 1."""
    return SimpleNamespace(
        trips=(0, 1), start_min={0: 0.0, 1: 180.0}, end_min={0: 10.0, 1: 190.0},
        trip_energy={0: 190.0, 1: 100.0},
        adjacency={
            DEPOT: [(0, 0.0, 0.0, 'depot_trip')],
            0: [(A, 0.0, 0.0, 'trip_station'), (B, 0.0, 0.0, 'trip_station'),
                (DEPOT, 0.0, 0.0, 'trip_depot')],
            A: [(1, 0.0, 0.0, 'station_trip'), (DEPOT, 0.0, 0.0, 'station_depot')],
            B: [(1, 0.0, 0.0, 'station_trip'), (DEPOT, 0.0, 0.0, 'station_depot')],
            1: [(DEPOT, 0.0, 0.0, 'trip_depot')],
        })


def station_prices(price_a, price_b):
    return {s.rsplit('_', 1)[0]: {h: (price_a if s == A else price_b if s == B else 0.1)
                                  for h in range(27)} for s in STATIONS}


class SpatialRecipeTests(unittest.TestCase):
    def test_zero_fee_applied(self):
        self.assertEqual(config.CHARGE_START_COST, 0.0)

    def test_fixed_sequence_frontier_follows_station_prices(self):
        for price_a, price_b, cheap in [(0.1, 0.05, B), (0.05, 0.1, A)]:
            net = TerminalEnergyNetwork(two_station_problem(), station_prices(price_a, price_b),
                                        soc_step=30, block_min=30, g_kwh=240, charge_kw=240,
                                        reserve_kwh=0, fixed_sequence_index=True)
            routes = frontier(net, (0, 1))
            self.assertTrue(routes)
            charged = [r for r in routes if r['charging_stops']['stations']]
            self.assertTrue(charged)
            for route in charged:
                self.assertEqual(set(route['charging_stops']['stations']), {cheap})
                grid = route['expanded_grid_charging_stops']
                self.assertEqual(set(grid['stations']), {cheap})
                kwh = sum(grid['kwh'])  # master cost is priced on expanded-grid kWh
                self.assertAlmostEqual(route['cost'] - BUS_COST_KX, kwh * min(price_a, price_b), places=6)

    def test_station_hourly_loader_requires_every_station(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'partial.csv'
            path.write_text('time_block,station,cost\n0,2190L,0.1\n')
            with self.assertRaises(ValueError):
                load_station_hourly_prices(path, CHARGING_STATIONS)

    def test_resolve_inputs_never_uses_file_name_prefix(self):
        legacy = {'input_hashes': {'/d/inst/Some_instance.csv': 'x', '/t/duck_spatial.csv': 'y',
                                   '/d/Ref_dict.csv': 'z', '/d/par_ref_dhd.csv': 'w'}}
        data, instance, tariff = resolve_inputs(legacy)
        self.assertEqual((str(data), str(instance), str(tariff)),
                         ('/d', '/d/inst/Some_instance.csv', '/t/duck_spatial.csv'))
        explicit = dict(legacy, inputs={'data_dir': '/d', 'instance': '/d/inst/Some_instance.csv',
                                        'tariff': '/t/duck_spatial.csv'})
        self.assertEqual(resolve_inputs(explicit)[2], Path('/t/duck_spatial.csv'))
        forged = dict(legacy, inputs={'data_dir': '/d', 'instance': '/d/inst/Some_instance.csv',
                                      'tariff': '/t/other.csv'})
        with self.assertRaises(ValueError):
            resolve_inputs(forged)


if __name__ == '__main__':
    unittest.main()
