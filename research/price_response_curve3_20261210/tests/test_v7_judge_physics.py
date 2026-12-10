#!/usr/bin/env python3
"""Thirteen tiny local judge MILPs with independent band/hour cost oracles.

Run: PR_WCP=/path/to/wcp/src python -B tests/test_v7_judge_physics.py JUDGE.py --out results.json
Accepts old v6 or new v7. No production instances, cluster jobs or remote writes.
"""
import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
sys.dont_write_bytecode = True
ap = argparse.ArgumentParser()
ap.add_argument('judge', type=Path)
ap.add_argument('--out', type=Path)
a = ap.parse_args()
sys.path.insert(0, str(a.judge.resolve().parent))
spec = importlib.util.spec_from_file_location('judge_physics_under_test', a.judge.resolve())
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)
import evaluate_blocks_v3 as V3
CTP = J.ctp
STATIONS = ['2190L', '4808', '3127L', '7880C', 'JON_A', 'PARX']


def manual_bands(station):
    """Independent step rates, transcribed from the audited specification.

    No call to the judge's Curve/F/G/PWL implementation is used by this oracle.
    """
    return [371.5, 357, 342.5, 328, 313.5, 299, 284.5,
            271 if station.split("_0")[0] == "3127L" else 270, 150, 120]

def manual_duration(soc, energy, station):
    elapsed = 0.0
    for i, rate in enumerate(manual_bands(station)):
        portion = max(0.0, min(soc + energy, (i + 1) * 24.0) - max(soc, i * 24.0))
        elapsed += portion * 60.0 / rate
    return elapsed

def manual_delivery(soc, minutes, station):
    delivered = 0.0
    remaining = max(0.0, minutes)
    for i, rate in enumerate(manual_bands(station)):
        available = max(0.0, (i + 1) * 24.0 - max(soc, i * 24.0))
        portion = min(available, remaining * rate / 60.0)
        delivered += portion
        remaining -= portion * 60.0 / rate
    return delivered

def make_context(start, end, energies, arcs, *, shape=None, theta=0, horizon=180):
    shape = shape or {s: [0.0] * 25 for s in STATIONS}
    prices = {s: {h: J.BASE * (1 + theta * shape[s][h]) for h in range(25)} for s in STATIONS}
    ctx = SimpleNamespace(
        g=240.0, reserve=36.0, fee=0.0, target=0.0, horizon=horizon,
        fleet_cap=None, plugs=dict(CTP.DEFAULT_PLUGS), arc=arcs, prices=prices,
        power=J.StationPower.from_mapping({"charge_kw": 240, "station_kw": {"PARX": 60}}),
        problem=SimpleNamespace(trips=list(energies), start_min=start, end_min=end, trip_energy=energies),
    )
    ctx.capacitated = lambda station: ctx.plugs.get(J.base_station_name(station)) is not None
    return ctx, shape

def two_trip_case(s0, energy, station, *, a, slack, varying=False, alternatives=False):
    curves = J.curves_for("giro", 240)
    cv = curves[J.base_station_name(station)]
    duration = manual_duration(s0, energy, station)
    b = a + duration + slack
    dep = J.EB.DEPOT
    arcs = {(dep, 1): (0, 0), (1, station): (0, 0), (station, 2): (0, 0), (2, dep): (0, 0)}
    if alternatives:
        other = "3127L_0" if station != "3127L_0" else "2190L_0"
        arcs[(1, other)] = (0.25, 0.5)
        arcs[(other, 2)] = (0.25, 0.5)
    shape = {s: [0.0] * 25 for s in STATIONS}
    if varying:
        for s in STATIONS:
            shape[s][0] = -0.5
    ctx, shape = make_context({1: 0, 2: b}, {1: a, 2: b + 2},
                              {1: 240 - s0, 2: s0 + energy - 36}, arcs,
                              shape=shape, theta=1 if varying else 0)
    stops = CTP.stops_dict([[station, a, a + duration, energy]])
    route = dict(trips=[1, 2], route_nodes=[dep, 1, station, 2, dep], charging_stops=stops)
    return ctx, shape, route, curves

def check_small_milps():
    cases = [
        (36, 40, "2190L_0", 58.3, 0.3, True, False),
        (47.999, 24.1, "2190L_0", 58.3, 0.3, True, False),
        (168, 40, "3127L_0", 58.3, 0.3, True, False),
        (191.9, 30, "2190L_0", 58.3, 0.3, True, False),
        (216, 23, "3127L_0", 59.2, 0.3, True, False),
        (168, 40, "2190L_0", 58.3, 1.0, True, True),
        (40, 36, "2190L_0", 50.0, 4.0, False, False),
    ]
    out = []
    for s0, energy, station, a, slack, varying, alternatives in cases:
        ctx, shape, route, curves = two_trip_case(s0, energy, station, a=a, slack=slack,
                                                varying=varying, alternatives=alternatives)
        rows, info = J.reopt(ctx, [route], choice="all" if alternatives else "visited", shape=shape,
                             theta=1 if varying else 0, tie=False, seconds=10, threads=1, curves=curves)
        replay = getattr(J, 'replay_schedule', J.replay_curve)
        rep = replay(ctx, curves, rows, shape) if rows else {}
        assert info["optimal"] and rows and rep.get("valid"), (info, rep)
        assert abs(info["day_cost"] - rep["continuous_cost"]) < 1e-6
        assert abs(info["exposure"] - rep["exposure"]) < 1e-6
        assert abs(info["charged_kwh_model"] - rep["charged_kwh"]) < 1e-6
        assert rep["model_minutes_residual"] < 1e-6
        independent = None
        if not alternatives:
            cheap = min(energy, manual_delivery(s0, max(0.0, 60 - a), station)) if varying else 0.0
            expected_cost = J.BASE * (energy - 0.5 * cheap)
            expected_exposure = -0.5 * cheap
            actual_stops = CTP.stop_list(rows[0])
            assert len(actual_stops) == 1
            stop = actual_stops[0]
            assert abs(info["charged_kwh_model"] - energy) < 1e-6
            assert abs(rep["terminal_kwh"] - 36.0) < 1e-6
            assert abs(rep["continuous_cost"] - expected_cost) < 1e-6
            assert abs(info["exposure"] - expected_exposure) < 1e-6
            independent_duration_residual = (stop[2] - stop[1]) - manual_duration(s0, stop[3], station)
            assert abs(independent_duration_residual) < 1e-6
            independent = dict(oracle="direct integration of fixed SOC bands; cheap-first charging window",
                               expected_cost=expected_cost, expected_exposure=expected_exposure,
                               replay_cost_error=rep["continuous_cost"] - expected_cost,
                               model_cost_error=info["day_cost"] - expected_cost,
                               duration_error_min=independent_duration_residual,
                               terminal_soc_kwh=rep["terminal_kwh"])
        else:
            candidates = []
            deadline = a + manual_duration(s0, energy, station) + slack
            for site, travel, deadhead in [(station, 0.0, 0.0), ("3127L_0", 0.25, 0.5)]:
                arrival_soc, need, earliest = s0 - deadhead, energy + 2 * deadhead, a + travel
                duration = manual_duration(arrival_soc, need, site)
                if earliest + duration <= deadline - travel + 1e-9:
                    cheap = min(need, manual_delivery(arrival_soc, 60 - earliest, site))
                    candidates.append(dict(station=site, expected_cost=J.BASE * (need - 0.5 * cheap)))
            expected_cost = min(c["expected_cost"] for c in candidates)
            assert abs(info["day_cost"] - expected_cost) < 1e-6
            assert abs(rep["continuous_cost"] - expected_cost) < 1e-6
            independent = dict(oracle="enumerate both station options; direct SOC-band integration",
                               candidates=candidates, expected_cost=expected_cost,
                               model_cost_error=info["day_cost"] - expected_cost,
                               replay_cost_error=rep["continuous_cost"] - expected_cost)
        out.append(dict(arrival_soc_kwh=s0, minimum_charge_kwh=energy, station=station,
                        crosses_tariff_boundary=varying, two_curve_groups=alternatives,
                        optimal=info["optimal"], replay_valid=rep["valid"],
                        cost_residual=info["day_cost"] - rep["continuous_cost"],
                        exposure_residual=info["exposure"] - rep["exposure"],
                        duration_residual_min=rep["model_minutes_residual"],
                        independent_oracle=independent, variables=info["variables"], seconds=info["seconds"]))
    # Same copied formulation with curve disabled: compare a feasible small solve.
    ctx, shape, route, _ = two_trip_case(40, 36, "2190L_0", a=50, slack=5)
    old_rows, old = V3.reopt(ctx, [route], choice="visited", shape=shape, theta=0,
                            tie=False, seconds=10, threads=1)
    new_rows, new = J.reopt(ctx, [route], choice="visited", shape=shape, theta=0,
                            tie=False, seconds=10, threads=1, curves={})
    old.pop("seconds", None)
    new.pop("seconds", None)
    assert old == new and old_rows == new_rows
    if hasattr(J, 'replay_schedule'):
        rep = J.replay_schedule(ctx, {}, new_rows, shape)
        assert rep['valid'], rep
        assert J.acceptance(rep, new, abs(rep['continuous_cost'] - new['day_cost']) < 1e-6)['accepted']
    return {"curve_cases": out, "curve_disabled_baseline_identical": True,
            "canonical_dispatch_checked": hasattr(J, 'replay_schedule')}

def check_late_cheap_hour_and_reserve():
    s0, energy, station, a, slack = 191.9, 30.0, "2190L_0", 58.3, 0.3
    ctx, shape, route, curves = two_trip_case(s0, energy, station, a=a, slack=slack)
    for site in STATIONS:
        shape[site][1] = -0.5
        ctx.prices[site][1] = J.BASE * 0.5
    rows, info = J.reopt(ctx, [route], choice="visited", shape=shape, theta=1,
                         tie=False, seconds=10, threads=1, curves=curves)
    rep = J.replay_curve(ctx, curves, rows, shape) if rows else {}
    assert rows and info["optimal"] and rep["valid"]
    early = min(energy, manual_delivery(s0, 60 - (a + slack), station))
    expected = J.BASE * (early + 0.5 * (energy - early))
    assert abs(info["day_cost"] - expected) < 1e-6
    assert abs(rep["continuous_cost"] - expected) < 1e-6
    stop = CTP.stop_list(rows[0])[0]
    assert abs(stop[1] - (a + slack)) < 1e-6
    # Change only the incoming deadhead so SOC falls below reserve before charging.
    bad = copy.deepcopy(rows[0])
    dep = J.EB.DEPOT
    ctx.arc[(1, station)] = (0, s0 - ctx.reserve + 0.001)
    rejected = False
    try:
        J.replay_route_curve(ctx, curves, bad, shape)
    except ValueError as exc:
        rejected = "reserve before" in str(exc)
    assert rejected
    return dict(optimal=True, expected_cost=expected, model_cost_error=info["day_cost"] - expected,
                replay_cost_error=rep["continuous_cost"] - expected, latest_start_min=stop[1],
                expected_latest_start_min=a + slack, below_reserve_arrival_rejected=rejected)

def check_plug_capacity():
    station, dep, arrival, charge = "2190L_0", J.EB.DEPOT, 40.0, 36.0
    duration = manual_duration(arrival, charge, station)
    a, b = 50.0, 50.0 + duration + 0.1
    starts, ends, energies, arcs, routes = {}, {}, {}, {}, []
    for first, second in [(1, 2), (3, 4)]:
        starts.update({first: 0, second: b})
        ends.update({first: a, second: b + 2})
        energies.update({first: 240 - arrival, second: arrival + charge - 36})
        arcs.update({(dep, first): (0, 0), (first, station): (0, 0),
                     (station, second): (0, 0), (second, dep): (0, 0)})
        stops = CTP.stops_dict([[station, a, a + duration, charge]])
        routes.append(dict(trips=[first, second], route_nodes=[dep, first, station, second, dep],
                           charging_stops=stops))
    ctx, shape = make_context(starts, ends, energies, arcs)
    curves = J.curves_for("giro", 240)
    one_rows, one = J.reopt(ctx, routes, choice="visited", shape=shape, theta=0,
                            tie=False, seconds=10, threads=1, curves=curves)
    assert not one_rows and one["status"] == 3  # proven infeasible, not just timed out
    ctx.plugs["2190L"] = 2
    two_rows, two = J.reopt(ctx, routes, choice="visited", shape=shape, theta=0,
                            tie=False, seconds=10, threads=1, curves=curves)
    rep = J.replay_curve(ctx, curves, two_rows, shape) if two_rows else {}
    assert two_rows and two["optimal"] and rep["valid"] and rep["plug_overload_minutes"] == 0
    expected = 2 * charge * J.BASE
    assert abs(two["day_cost"] - expected) < 1e-6
    return dict(one_plug_status=one["status"], one_plug_proven_infeasible=True,
                two_plugs_optimal=two["optimal"], two_plugs_replay_valid=rep["valid"],
                required_duration_each_min=duration, shared_window_min=b-a,
                model_cost_error=two["day_cost"] - expected)

def check_depot_constant_power():
    station, dep = "PARX_1", J.EB.DEPOT
    arcs = {(dep, 1): (0, 0), (1, station): (0, 0), (station, 2): (0, 0), (2, dep): (0, 0)}
    shape = {s: [0.0] * 25 for s in STATIONS}
    shape["PARX"][0] = -0.5
    ctx, shape = make_context({1: 0, 2: 90}, {1: 50, 2: 92}, {1: 200, 2: 40}, arcs,
                              shape=shape, theta=1)
    # Deliberately stale 240-kW seed duration; it is only a hint, not accepted as an upper bound.
    route = dict(trips=[1, 2], route_nodes=[dep, 1, station, 2, dep],
                 charging_stops=CTP.stops_dict([[station, 50, 59, 36]]))
    curves = J.curves_for("giro", 240)
    rows, info = J.reopt(ctx, [route], choice="visited", shape=shape, theta=1,
                         tie=False, seconds=10, threads=1, curves=curves)
    rep = J.replay_curve(ctx, curves, rows, shape) if rows else {}
    assert rows and info["optimal"] and rep["valid"]
    stop = CTP.stop_list(rows[0])[0]
    assert abs(stop[2] - stop[1] - 36.0) < 1e-6
    expected = J.BASE * (36 - 0.5 * 10)
    assert abs(info["day_cost"] - expected) < 1e-6
    assert abs(rep["continuous_cost"] - expected) < 1e-6
    return dict(depot_kw=60, expected_duration_min=36, actual_duration_min=stop[2]-stop[1],
                stale_seed_duration_min=9, seed_reoptimized=True,
                model_cost_error=info["day_cost"] - expected,
                replay_cost_error=rep["continuous_cost"] - expected)

def check_curve_helpers():
    maximum = 0.0
    for curve in set(J.curves_for("giro", 240).values()):
        for state in [0, 36, 47.999999, 48, 168, 191.999999, 192, 216, 239.999999, 240]:
            maximum = max(maximum, abs(curve.G(curve.F(state)) - state))
    assert maximum < 1e-9
    return {"inverse_maximum_residual_kwh": maximum}

with CTP.start_fee(0.0):  # match the production main() fee context, including shared constant-power helpers
    report = dict(judge=str(a.judge.resolve()), curve_helpers=check_curve_helpers(),
                  synthetic_milps=check_small_milps(), late_cheap_hour_and_reserve=check_late_cheap_hour_and_reserve(),
                  plug_capacity=check_plug_capacity(), depot_constant_power=check_depot_constant_power(),
                  models=13, optimal_feasible=12, expected_proven_infeasible=1)
if a.out:
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
