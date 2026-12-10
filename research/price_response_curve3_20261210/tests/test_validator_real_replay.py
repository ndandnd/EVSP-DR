"""Independent validator gate using actual curve3 replay and handwritten four-trip inputs.

Run: python3 -B tests/test_validator_real_replay.py code/validate_selection_curve3.py
Only data loading is replaced by a tiny known graph. Power, graph records, grid and
continuous replay, repricing, occupancy and final acceptance are the real source.
"""
import copy
import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SOLVER = ROOT / 'solver_src_curve3_20261210'
sys.path.insert(0, str(SOLVER))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import Check
from capacity_event_pricer import CapacityTerminalNetwork
from expanded_path_realization import normalize_event_station_prices
from run_terminal_energy_cg import audit_energy
from station_power import giro_terminal_curve

SOURCE = Path(sys.argv[1]).resolve()
spec = importlib.util.spec_from_file_location('validator_under_test', SOURCE)
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)
check = Check('actual curve3 validator replay')


def toy_problem():
    depot, station, parx = 'PARX_0', '2190L_0', 'PARX_1'
    times = {0: (300., 360.), 1: (420., 480.), 2: (600., 660.), 3: (700., 760.)}
    adjacency = {depot: [(t, 10., 3., 'depot_trip') for t in times]}
    for t in times:
        adjacency[t] = [(depot, 10., 3., 'trip_depot'), (station, 5., 1., 'trip_station'),
                        (parx, 15., 4., 'trip_station')]
    adjacency[0].append((1, 5., 1., 'trip_trip'))
    adjacency[2].append((3, 5., 1., 'trip_trip'))
    adjacency[station] = [(t, 5., 1., 'station_trip') for t in times] + [(depot, 10., 3., 'station_depot')]
    adjacency[parx] = [(t, 15., 4., 'station_trip') for t in times] + [(depot, 1., 0., 'station_depot')]
    return SimpleNamespace(trips=tuple(times), adjacency=adjacency,
                           start_min={t: a for t, (a, b) in times.items()},
                           end_min={t: b for t, (a, b) in times.items()}, trip_energy={t: 70. for t in times})


problem = toy_problem()
raw_prices = {s: {h: 0.1 + 0.037 * ((h * 7 + i) % 5) for h in range(27)}
              for i, s in enumerate(validator.DEFAULT_PLUGS)}
prices = normalize_event_station_prices(raw_prices, horizon_min=validator.HORIZON_MIN,
                                       strict_tariff_coverage=False)
validator.build_problem = lambda *args, **kwargs: problem
validator.load_station_hourly_prices = lambda *args, **kwargs: raw_prices


def network(mode):
    return CapacityTerminalNetwork(problem, prices, plugs=validator.DEFAULT_PLUGS, soc_step=7.5,
        soc_node_step=2.5, block_min=5, g_kwh=240, charge_kw=240, reserve_kwh=36,
        strict_tariff_coverage=False, station_kw={'PARX': 60},
        charge_curve=giro_terminal_curve(240) if mode == 'giro' else None)


def record(net, trips):
    result = net.fixed_sequence_record(trips)
    assert result is not None, trips
    return audit_energy(net, result)


with tempfile.TemporaryDirectory() as td:
    folder = Path(td)
    for name in ('hourly_prices_flat.csv', 'instance.csv', 'Ref_dict.csv', 'par_ref_dhd.csv'):
        (folder / name).write_text('synthetic fixture: ' + name + '\n')
    hashes = {str(path): validator.sha(path) for path in folder.iterdir()}
    validator.COMMON_HASHES = {Path(path).name: digest for path, digest in hashes.items()}

    def run(routes, mode='giro', request=None, kind='mip', modify_summary=None, plugs=None):
        physics = dict(validator.REQUIRED_PHYSICS)
        physics.update(validator.power_for_mode(mode).record(), charge_start_fee=0,
                       reserve_kwh=36, soc_step=7.5, soc_node_step=2.5, max_trip2trip_min=57.)
        cost = sum(r['cost'] - validator.BUS_COST_KX for r in routes)
        summary = dict(physics=physics, plugs=validator.DEFAULT_PLUGS if plugs is None else plugs, terminal_target_kwh=0,
            fleet_cap=5, input_hashes=hashes,
            inputs=dict(data_dir=str(folder), instance=str(folder / 'instance.csv'),
                        tariff=str(folder / 'hourly_prices_flat.csv')),
            charging_stage=dict(fleet=len(routes), cost=cost),
            dive=dict(state='integral', buses=len(routes), charging_cost=cost))
        if modify_summary:
            modify_summary(summary)
        summary_path, selected_path = folder / 'summary.json', folder / 'selected.json'
        summary_path.write_text(json.dumps(summary))
        selected_path.write_text(json.dumps(routes))
        receipt = {}
        try:
            validator.validate(summary_path, selected_path, 'baseline', receipt, 7.5, 2.5, 36,
                               57., kind, mode if request is None else request, 0, plugs)
        except Exception as exc:
            receipt.update(raised=type(exc).__name__, reason=str(exc))
        return receipt

    check('uses local curve3 replay module',
          Path(sys.modules['expanded_path_realization'].__file__).resolve().parent == SOLVER)
    networks = {mode: network(mode) for mode in ('giro', 'none')}
    records = {mode: record(net, (0, 1, 2, 3)) for mode, net in networks.items()}
    check('treatments have distinct generated charging schedules',
          records['giro']['charging_stops'] != records['none']['charging_stops'])
    for mode in ('giro', 'none'):
        result = run([records[mode]], mode=mode)
        check(mode + ' real replay validates', result.get('validated') is True
              and result.get('physical_valid') is True and result.get('exact_once') is True, result)
    result = run([records['giro']], kind='dive', modify_summary=lambda s: s['charging_stage'].update(cost=-99))
    check('real dive replay ignores different MIP incumbent', result.get('validated') is True, result)
    result = run([records['giro']], modify_summary=lambda s: s['charging_stage'].update(cost=-99))
    check('real MIP mismatch retains physical verdict', result.get('raised') == 'Rejected'
          and result.get('physical_valid') is True and result.get('validated') is False, result)
    result = run([records['none']], mode='none', request='giro')
    check('mismatched treatment rejected before replay', result.get('raised') == 'Rejected', result)

    unused_closed = dict(validator.DEFAULT_PLUGS, **{'4808': 0})
    result = run([records['giro']], plugs=unused_closed)
    check('explicit unused charger closure validates real replay', result.get('validated') is True
          and result.get('plugs', {}).get('4808') == 0, result)
    result = run([records['giro']], plugs=unused_closed,
                 modify_summary=lambda s: s.update(plugs=validator.DEFAULT_PLUGS))
    check('summary plug treatment mismatch rejected', result.get('raised') == 'Rejected'
          and 'plugs' in result.get('reason', ''), result)
    closed_record = copy.deepcopy(records['giro'])
    used_station = validator.base_station_name(closed_record['charging_stops']['stations'][0])
    used_closed = dict(validator.DEFAULT_PLUGS, **{used_station: 0})
    # Occupancy metadata is optional. Check independently recomputed physical occupancy.
    closed_record.pop('capacity_occupancy', None)
    result = run([closed_record], plugs=used_closed)
    check('use of explicitly closed charger rejected by actual occupancy', result.get('raised') == 'Rejected'
          and result.get('route_replay_valid') is True and result.get('grid_plug_overload_minutes', 0) > 0, result)
    for name, bad_plugs in [('negative', dict(validator.DEFAULT_PLUGS, **{'4808': -1})),
                            ('fractional', dict(validator.DEFAULT_PLUGS, **{'4808': 0.5})),
                            ('boolean', dict(validator.DEFAULT_PLUGS, **{'4808': True})),
                            ('incomplete', {'4808': 0})]:
        result = run([records['giro']], plugs=bad_plugs)
        check(name + ' plug treatment rejected explicitly', result.get('raised') == 'Rejected', result)

    mutations = {
        'cost tampering': lambda r: r.update(cost=r['cost'] + 1),
        'terminal-energy tampering': lambda r: r.update(terminal_energy_kwh=r['terminal_energy_kwh'] + 1),
        'canonical-copy mismatch': lambda r: r['expanded_grid_charging_stops']['cet'].__setitem__(
            0, r['expanded_grid_charging_stops']['cet'][0] + 1),
        'continuous-energy tampering': lambda r: r['charging_stops']['kwh'].__setitem__(
            0, r['charging_stops']['kwh'][0] + 10),
        'route-node omission': lambda r: r.update(route_nodes=[]),
    }
    for name, mutate in mutations.items():
        tampered = copy.deepcopy(records['giro'])
        mutate(tampered)
        result = run([tampered])
        check(name + ' rejected by real gate', result.get('raised') == 'Rejected'
              and result.get('validated') is False, result)

    singles = [record(networks['giro'], (t,)) for t in problem.trips]
    result = run(singles + [copy.deepcopy(singles[0])])
    check('real cover-only duplicate remains nonpublication diagnostic',
          result.get('raised') == 'Rejected' and result.get('route_replay_valid') is True
          and result.get('cover_feasible') is True and result.get('exact_once') is False
          and result.get('duplicate_service') == 1 and result.get('publication_eligible') is False, result)
    deadhead = copy.deepcopy(singles)
    deadhead[0]['deadhead_trips'] = [0]
    result = run(deadhead)
    check('real path coverage cannot count deadhead as service', result.get('raised') == 'Rejected'
          and result.get('cover_valid') is True and result.get('cover_feasible') is False
          and result.get('unserved') == [0], result)

sys.exit(check.finish())
