"""Saved-selection replay and complete frozen-model identity; no solver/graph construction."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from audit_giro_known_columns import DEPOT, STATIONS, HORIZON_MIN
from config import BUS_COST_KX
from run_optimistic_bound import _check_compatible, _upper_bound, bound_report

A = STATIONS[0]
BASE = A.rsplit('_', 1)[0]


def metadata(*, physics=None, paths=None):
    paths = paths or dict(instance=Path('/data/instance.csv'), tariff=Path('/data/tariff.csv'),
                          reference=Path('/data/Ref_dict.csv'), deadhead=Path('/data/par_ref_dhd.csv'))
    hashes = {str(p): hashlib.sha256(role.encode()).hexdigest() for role, p in paths.items()}
    ph = dict(battery_kwh=240.0, initial_kwh=240.0, charge_kw=240.0, reserve_kwh=0,
              soc_step=30.0, time_step=30, charge_start_fee=0.0, non_strict_tariff=False,
              coverage='cover', shared_capacity=True, bus_cost_kx=BUS_COST_KX,
              max_trip2trip_min=57.0, max_station_to_trip_wait_min=HORIZON_MIN)
    ph.update(physics or {})
    return dict(terminal_target_kwh=0.0, fleet_cap=2, plugs={BASE: 1}, physics=ph,
                input_hashes=hashes, inputs=dict(instance=str(paths['instance']), tariff=str(paths['tariff'])))


@pytest.fixture
def replay(tmp_path):
    paths = {role: tmp_path / name for role, name in (
        ('instance', 'instance.csv'), ('tariff', 'tariff.csv'),
        ('reference', 'Ref_dict.csv'), ('deadhead', 'par_ref_dhd.csv'))}
    for role, path in paths.items():
        path.write_text(role)
    prob = SimpleNamespace(trips=(0, 1), start_min={0: 0.0, 1: 0.0}, end_min={0: 10.0, 1: 10.0},
                           trip_energy={0: 190.0, 1: 190.0},
                           adjacency={DEPOT: [(0, 0, 0, 'depot_trip'), (1, 0, 0, 'depot_trip')],
                                      0: [(A, 0, 0, 'trip_station'), (DEPOT, 0, 0, 'trip_depot')],
                                      1: [(A, 0, 0, 'trip_station'), (DEPOT, 0, 0, 'trip_depot')],
                                      A: [(DEPOT, 0, 0, 'station_depot')]})
    ctx = dict(selection_dir=tmp_path, input_paths=paths, problem=prob,
               prices={BASE: {h: 0.1 for h in range(27)}})
    return metadata(paths=paths), ctx


def direct(trip):
    return dict(trips=[trip], route_nodes=[DEPOT, trip, DEPOT], cost=BUS_COST_KX,
                terminal_energy_kwh=50.0,
                charging_stops=dict(stations=[], cst=[], cet=[], kwh=[]))


def charged(trip, start=10.0):
    return dict(trips=[trip], route_nodes=[DEPOT, trip, A, DEPOT], cost=BUS_COST_KX + 3.0,
                terminal_energy_kwh=60.0,
                charging_stops=dict(stations=[A], cst=[start], cet=[start + 7.5], kwh=[30.0]))


def save_selection(ctx, records, name='dive_selected_routes.json'):
    path = ctx['selection_dir'] / name
    path.write_text(json.dumps(records))
    return path


def test_integral_summary_without_selection_is_not_upper_bound():
    cons = metadata()
    cons['dive'] = dict(state='integral', buses=1, charging_cost=-10)
    cons['charging_stage'] = dict(fleet=1, cost=1)
    cons['selected_plug_violations'] = {}
    assert _upper_bound(cons)['value'] is None


def test_valid_replay_recomputes_fleet_cost_and_hash(replay):
    cons, ctx = replay
    cons['dive'] = dict(state='integral', buses=99, charging_cost=-10)
    path = save_selection(ctx, [direct(0), direct(1)])
    ub = _upper_bound(cons, **ctx)
    assert ub['value'] == 2 * BUS_COST_KX
    assert ub['fleet'] == 2
    assert ub['charging_cost'] == 0
    assert ub['audit']['selection_sha256'] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert 'raw GIRO transfers unaudited' in ub['audit']['scope']


@pytest.mark.parametrize('failure', ['coverage', 'fleet', 'terminal', 'duplicate', 'fractional',
                                     'cost', 'physics', 'energy', 'plug', 'malformed'])
def test_unsafe_integral_dive_rejected(replay, failure):
    cons, ctx = replay
    cons['dive'] = dict(state='integral', buses=2, charging_cost=0)
    rows = [direct(0), direct(1)]
    if failure == 'coverage': rows = rows[:1]
    if failure == 'fleet': cons['fleet_cap'] = 1
    if failure == 'terminal': cons['terminal_target_kwh'] = 101
    if failure == 'duplicate': rows.append(deepcopy(rows[0])); cons['fleet_cap'] = 3
    if failure == 'fractional': rows[0]['weight'] = 1.25
    if failure == 'cost': rows[0]['cost'] += 1
    if failure == 'physics': rows[0]['route_nodes'] = [DEPOT, 0, 'UNKNOWN', DEPOT]
    if failure == 'energy': rows[0]['terminal_energy_kwh'] += 1
    if failure == 'plug': rows = [charged(0), charged(1)]
    if failure == 'malformed': rows[0] = 17
    save_selection(ctx, rows)
    assert _upper_bound(cons, **ctx)['value'] is None


def test_valid_charge_uses_realized_cost_and_omitted_station_is_unlimited(replay):
    cons, ctx = replay
    cons['plugs'] = {}
    save_selection(ctx, [charged(0), charged(1)])
    ub = _upper_bound(cons, **ctx)
    assert ub['value'] == 2 * BUS_COST_KX + 6
    assert ub['audit']['recomputed_continuous_objective'] == 2 * BUS_COST_KX + 2


def test_all_minutes_recomputed_ignoring_cached_capacity(replay):
    cons, ctx = replay
    rows = [charged(0), charged(1)]
    for row in rows: row['capacity_occupancy'] = []
    save_selection(ctx, rows)
    ub = _upper_bound(cons, **ctx)
    assert ub['value'] is None
    assert any('plug violations' in p for a in ub['selection_audits'] for p in a['problems'])


def test_modified_frozen_inputs_rejected(replay):
    cons, ctx = replay
    save_selection(ctx, [direct(0), direct(1)])
    ctx['input_paths']['deadhead'].write_text('modified')
    assert _upper_bound(cons, **ctx)['value'] is None


@pytest.mark.parametrize('key', ['initial_kwh', 'battery_kwh', 'charge_kw', 'reserve_kwh',
                                'soc_step', 'time_step', 'charge_start_fee', 'non_strict_tariff',
                                'coverage', 'shared_capacity', 'bus_cost_kx',
                                'max_trip2trip_min', 'max_station_to_trip_wait_min'])
def test_missing_required_physics_incompatible(key):
    cons, opt = metadata(), metadata()
    del cons['physics'][key]
    assert _check_compatible(cons, opt, True)
    with pytest.raises(SystemExit): _check_compatible(cons, opt, False)


@pytest.mark.parametrize('key,value', [('initial_kwh', 230), ('coverage', 'partition'),
                                      ('beta', 45), ('max_trip2trip_min', 45),
                                      ('charge_kw', float('nan'))])
def test_changed_physics_incompatible(key, value):
    cons, opt = metadata(), metadata()
    cons['physics'][key] = value
    assert _check_compatible(cons, opt, True)


@pytest.mark.parametrize('change', ['missing_hash', 'extra_hash', 'changed_hash', 'missing_inputs',
                                   'duplicate_basename', 'swapped_roles'])
def test_complete_input_roles_required(change):
    cons, opt = metadata(), metadata()
    keys = list(cons['input_hashes'])
    if change == 'missing_hash': del cons['input_hashes'][keys[-1]]
    if change == 'extra_hash': cons['input_hashes']['/data/extra.csv'] = 'a' * 64
    if change == 'changed_hash': cons['input_hashes'][keys[-1]] = 'a' * 64
    if change == 'missing_inputs': cons.pop('input_hashes')
    if change == 'duplicate_basename': cons['input_hashes']['/other/instance.csv'] = cons['input_hashes'].pop(keys[1])
    if change == 'swapped_roles': cons['inputs']['instance'], cons['inputs']['tariff'] = cons['inputs']['tariff'], cons['inputs']['instance']
    assert _check_compatible(cons, opt, True)


def test_legacy_complete_hash_order_and_explicit_paths_are_compatible():
    cons, opt = metadata(), metadata()
    cons.pop('inputs')
    hashes = opt['input_hashes']
    opt['input_hashes'] = {str(Path('/relocated') / Path(p).name): h for p, h in hashes.items()}
    opt['inputs'] = dict(instance='/relocated/instance.csv', tariff='/relocated/tariff.csv')
    assert _check_compatible(cons, opt, False) == []


def certified(value):
    return dict(cg_pricing_certified=True, cg_stop='pricing_certified',
                last_iteration=dict(rmp_objective=value, route_weight=2),
                weighted_full_graph_capacity_lp_lower_bound=value)


def test_allow_mismatch_cannot_publish_common_gap(replay):
    cons, ctx = replay
    cons.update(certified(2 * BUS_COST_KX))
    opt = deepcopy(cons)
    opt['physics']['beta'] = 45
    save_selection(ctx, [direct(0), direct(1)])
    report = bound_report(cons, opt, **ctx)
    assert not report['common_model_valid']
    for key in ('optimistic_lower_bound', 'conservative_lp', 'upper_bound'):
        assert report[key]['value'] is None
    assert all(report['gap_split'][key] is None for key in ('discretization_part', 'integer_part', 'total'))
    assert report['mismatched_model_diagnostics']['upper_bound']['value'] == 2 * BUS_COST_KX


def test_same_frozen_model_publishes_audited_gap(replay):
    cons, ctx = replay
    cons.update(certified(2 * BUS_COST_KX - 1))
    opt = deepcopy(cons); opt.update(certified(2 * BUS_COST_KX - 3))
    save_selection(ctx, [direct(0), direct(1)])
    report = bound_report(cons, opt, **ctx)
    assert report['common_model_valid']
    assert report['gap_split']['total'] == 3
    assert report['gap_split']['discretization_part'] == 2
    assert report['gap_split']['integer_part'] == 1
    assert 'relaxation slack' in report['gap_split']['labels']['discretization_part']
    assert 'pool/search slack' in report['gap_split']['labels']['integer_part']


@pytest.mark.parametrize('mode', ['existing', 'run_conservative', 'mismatch'])
def test_main_writes_report_without_graph_build_or_solver(replay, monkeypatch, mode):
    import run_optimistic_bound as reporter
    import master_lp_gurobi
    cons, ctx = replay
    physics = dict(soc_step=2.5, time_step=5, charge_kw=350.0,
                   max_trip2trip_min=57.0, max_station_to_trip_wait_min=reporter.HORIZON_MIN)
    cons['physics'].update(physics)
    cons.update(certified(2 * BUS_COST_KX))
    source = ctx['selection_dir'] / 'summary.json'
    if mode == 'mismatch': cons['physics']['initial_kwh'] = 200
    source.write_text(json.dumps(cons))
    monkeypatch.setattr(reporter, 'build_problem', lambda *a, **k: ctx['problem'])
    monkeypatch.setattr(reporter, 'load_station_hourly_prices', lambda *a, **k: ctx['prices'])
    monkeypatch.setattr(master_lp_gurobi, 'gurobi_preflight', lambda: None)

    class NoGraph:
        n_arcs = 0
        n_alternatives = 0
        key_arrival = []
        def __init__(self, *a, **k): pass

    monkeypatch.setattr(reporter, 'OptimisticCapacityNetwork', NoGraph)
    monkeypatch.setattr(reporter, 'CapacityTerminalNetwork', NoGraph)
    def fake_run(net, out, **kwargs):
        out.mkdir()
        result = certified(2 * BUS_COST_KX)
        result.update(terminal_target_kwh=kwargs['target'], fleet_cap=kwargs['fleet_cap'])
        return result
    monkeypatch.setattr(reporter, 'run', fake_run)
    out = ctx['selection_dir'] / 'report'
    argv = ['reporter', '--data-dir', str(ctx['selection_dir']), '--csv', 'instance.csv',
            '--prices', str(ctx['input_paths']['tariff']), '--out', str(out),
            '--target', '0', '--fleet-cap', '2', '--plugs', json.dumps(cons['plugs'])]
    argv += ['--run-conservative'] if mode == 'run_conservative' else ['--conservative-summary', str(source)]
    if mode == 'mismatch': argv += ['--allow-mismatch']
    monkeypatch.setattr(sys, 'argv', argv)
    reporter.main()
    report = json.loads((out / 'bound_report.json').read_text())
    assert report['common_model_valid'] == (mode != 'mismatch')
    if mode == 'mismatch': assert report['gap_split']['total'] is None


def test_alias_plug_keys_enforce_same_base_station_capacity(replay):
    cons, ctx = replay
    cons['plugs'] = {A: 1}
    save_selection(ctx, [charged(0), charged(1)])
    ub = _upper_bound(cons, **ctx)
    assert ub['value'] is None
    assert any('plug violations' in p for a in ub['selection_audits'] for p in a['problems'])


def test_conflicting_plug_aliases_fail_closed(replay):
    cons, ctx = replay
    cons['plugs'] = {A: 1, BASE: None}
    save_selection(ctx, [charged(0), charged(1)])
    ub = _upper_bound(cons, **ctx)
    assert ub['value'] is None
    assert any('conflicting plug aliases' in p for p in ub['audit_problems'])


@pytest.mark.parametrize('endpoint,value', [('lb', float('nan')), ('lb', float('inf')),
                                          ('lp', float('nan')), ('lp', float('-inf'))])
def test_nonfinite_certified_endpoints_are_suppressed(replay, endpoint, value):
    cons, ctx = replay
    cons.update(certified(2 * BUS_COST_KX))
    opt = deepcopy(cons)
    if endpoint == 'lb': opt['weighted_full_graph_capacity_lp_lower_bound'] = value
    else: cons['last_iteration']['rmp_objective'] = value
    save_selection(ctx, [direct(0), direct(1)])
    report = bound_report(cons, opt, **ctx)
    name = 'optimistic_lower_bound' if endpoint == 'lb' else 'conservative_lp'
    assert report[name]['source'] is None
    assert report[name]['value'] is None
    json.dumps(report, allow_nan=False)


def test_both_models_missing_connection_limits_cannot_publish_common_claim(replay):
    cons, ctx = replay
    cons.update(certified(2 * BUS_COST_KX))
    for key in ('max_trip2trip_min', 'max_station_to_trip_wait_min'):
        del cons['physics'][key]
    opt = deepcopy(cons)
    save_selection(ctx, [direct(0), direct(1)])
    report = bound_report(cons, opt, **ctx)
    assert not report['common_model_valid']
    assert report['gap_split']['total'] is None


def test_changed_bus_objective_rejects_ub_and_common_gap(replay):
    cons, ctx = replay
    cons.update(certified(2 * BUS_COST_KX))
    opt = deepcopy(cons)
    cons['physics']['bus_cost_kx'] += 1
    save_selection(ctx, [direct(0), direct(1)])
    assert _upper_bound(cons, **ctx)['value'] is None
    report = bound_report(cons, opt, **ctx)
    assert not report['common_model_valid']
    assert report['gap_split']['total'] is None
