"""Shared fixture of the curve3 validator tests (10 Dec 2026): executes a validator FILE's own functions (validate,
require, close, main and any curve3 helper) with the input/replay helpers mocked SUCCESSFUL, so a test isolates the
validator's own control logic (selection identity, schedule correspondence, exit codes).  It does not test physics.
Pattern of the review's reviewer_audit/test_validator_selection_identity.py."""
import argparse
import ast
import json
import math
import os
import traceback
from collections import Counter
from pathlib import Path
from types import SimpleNamespace


def record_occupancy(record):
    """Copy of capacity_event_pricer.record_occupancy (TOL = 1e-9 rule) on the base station name."""
    stops = record.get('expanded_grid_charging_stops') or record.get('charging_stops') or {}
    occ = {}
    for station, cst, cet in zip(stops.get('stations', []), stops.get('cst', []), stops.get('cet', [])):
        base = station.split('_')[0]
        for minute in range(int(math.floor(float(cst) + 1e-9)), int(math.ceil(float(cet) - 1e-9))):
            occ[(base, minute)] = occ.get((base, minute), 0) + 1
    return occ


def namespace(source, *, plugs=None, realize=None):
    tree = ast.parse(Path(source).read_text())
    keep = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            keep.append(node)
        elif isinstance(node, ast.Assign) and all(isinstance(t, ast.Name) and t.id in ('SUMMARY_BLOCK', 'STOP_KEYS')
                                                    for t in node.targets):
            keep.append(node)
    tree.body = keep
    class Power:
        def __init__(self, default_kw=240, overrides=None, curve=None):
            self.curve = curve

        def record(self):
            return {'charge_curve': self.curve} if self.curve is not None else {}

        @classmethod
        def from_mapping(cls, mapping):
            return cls(curve=mapping.get('charge_curve'))

        def __eq__(self, other):
            return isinstance(other, Power) and self.curve == other.curve

    power = Power(curve='test-curve')
    plugs = plugs or {'PARX': None, '2190L': 1}
    ns = dict(json=json, math=math, os=os, argparse=argparse, traceback=traceback, Counter=Counter, Path=Path,
              __doc__='validator under test', POWER=power, StationPower=Power,
              giro_terminal_curve=lambda capacity: 'test-curve',
              REQUIRED_PHYSICS={}, COMMON_HASHES={}, DEFAULT_PLUGS=plugs, HORIZON_MIN=1500, CHARGING_STATIONS=[],
              BUS_COST_KX=100000, sha=lambda p: 'hash', problem_kwargs=lambda t: {},
              build_problem=lambda *a, **kw: SimpleNamespace(trips=[1, 2], start_min={1: 10, 2: 30},
                                                             end_min={1: 20, 2: 40}),
              load_station_hourly_prices=lambda *a: [], normalize_event_station_prices=lambda *a, **kw: [],
              realize_expanded_path=realize or (lambda *a, **kw: ({}, dict(mapping={'expanded_grid_terminal_soc_kwh': 36}))),
              validate_injected_route=lambda *a, **kw: None,
              realized_costs=lambda *a, **kw: dict(continuous_realized_charging_blocks_sha256='blocks',
                                                   recomputed_expanded_grid_cost=100001,
                                                   continuous_realized_cost=100001),
              validate_continuous_charging_blocks=lambda *a, **kw: {'block_schedule_sha256': 'blocks'},
              base_station_name=lambda s: s.split('_')[0], record_occupancy=record_occupancy)
    exec(compile(tree, str(source), 'exec'), ns)
    return ns


def route(trips, stops=None, expanded=None, **extra):
    stops = stops or dict(stations=[], cst=[], cet=[], kwh=[])
    r = dict(trips=list(trips), cost=100001, continuous_realized_cost=100001, terminal_energy_kwh=36,
             continuous_realized_charging_blocks=[], charging_stops=stops,
             expanded_grid_charging_stops=expanded if expanded is not None else json.loads(json.dumps(stops)))
    r.update(extra)
    return r


def write_case(td, routes, *, charging_stage=None, dive=None, fleet_cap=3):
    d = Path(td)
    paths = [d / 'prices.csv', d / 'instance.csv', d / 'Ref_dict.csv', d / 'par_ref_dhd.csv']
    for p in paths:
        p.write_text('x')
    summary = dict(physics=dict(charge_curve='test-curve', charge_start_fee=0, max_trip2trip_min=57, reserve_kwh=36, soc_step=7.5,
                                soc_node_step=2.5),
                   plugs=None, terminal_target_kwh=0, fleet_cap=fleet_cap,
                   inputs=dict(data_dir=str(d), tariff=str(paths[0]), instance=str(paths[1])),
                   input_hashes={str(p): 'hash' for p in paths})
    if charging_stage is not None:
        summary['charging_stage'] = charging_stage
    if dive is not None:
        summary['dive'] = dive
    sp, rp = d / 'summary.json', d / 'selected.json'
    sp.write_text(json.dumps(summary))
    rp.write_text(json.dumps(routes))
    return sp, rp, summary


def call_validate(ns, sp, rp, kind, arm='baseline', curve='giro'):
    """validate(); the plugs of the mock summary are set to the namespace's DEFAULT_PLUGS."""
    s = json.loads(sp.read_text())
    s['plugs'] = ns['DEFAULT_PLUGS']
    sp.write_text(json.dumps(s))
    receipt = {'validated': False}
    import inspect
    params = inspect.signature(ns['validate']).parameters
    try:
        if 'selection_kind' in params:
            options = dict(selection_kind=kind)
            if 'charge_curve' in params:
                options.update(charge_curve=curve, start_fee=0)
            ns['validate'](sp, rp, arm, receipt, 7.5, 2.5, 36, 57, **options)
        else:
            ns['validate'](sp, rp, arm, receipt, 7.5, 2.5, 36, 57)
        receipt['raised'] = None
    except Exception as exc:  # noqa: BLE001
        receipt['raised'] = type(exc).__name__
        receipt['reason'] = str(exc)
    return receipt
