"""R6 of the outside review.  (A) judge: charging, cost and plug occupancy from ONE canonical schedule (a stale
occupancy copy or stored capacity_occupancy is rejected before replay) and an acceptance gate that requires
exactly-once passenger service (reported separately from cover), no overload and bill agreement.  (B) curve3 replay
(validator): the occupancy copy and the stored MIP occupancy must correspond exactly to charging_stops.
Judge cases are the review's reviewer_audit/judge/check_judge.py contexts (no Gurobi solve).
Usage: python -B test_r6_canonical_schedule.py JUDGE.py [VALIDATOR.py]
(FAIL on evaluate_blocks_v6.py + validate_selection_curve.py, PASS on evaluate_blocks_v7.py + validate_selection_curve3.py)
Environment: PR_WCP (default: the cluster's wcp_src_1c9110c0)."""
import ast
import contextlib
import copy
import importlib.util
import io
import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from runner_env import Check  # noqa: E402
from validator_env import call_validate, namespace, route, write_case  # noqa: E402

JUDGE = Path(sys.argv[1]).resolve()
VALIDATOR = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None
os.environ.setdefault('PR_WCP', '/home/nc437/ladder-lite/price_response_20261201/wcp_src_1c9110c0')
check = Check(f'R6 canonical schedule on {JUDGE.name}' + (f' + {VALIDATOR.name}' if VALIDATOR else ''))

sys.path.insert(0, str(JUDGE.parent))
spec = importlib.util.spec_from_file_location('judge_under_test', JUDGE)
J = importlib.util.module_from_spec(spec)
spec.loader.exec_module(J)
CTP = J.ctp
STATIONS = ['2190L', '4808', '3127L', '7880C', 'JON_A', 'PARX']


def make_context(start, end, energies, arcs, horizon=180):
    shape = {s: [0.0] * 25 for s in STATIONS}
    prices = {s: {h: J.BASE for h in range(25)} for s in STATIONS}
    ctx = SimpleNamespace(g=240.0, reserve=36.0, fee=0.0, target=0.0, horizon=horizon, fleet_cap=None,
                          plugs=dict(CTP.DEFAULT_PLUGS), arc=arcs, prices=prices,
                          power=J.StationPower.from_mapping({'charge_kw': 240, 'station_kw': {'PARX': 60}}),
                          problem=SimpleNamespace(trips=list(energies), start_min=start, end_min=end,
                                                  trip_energy=energies))
    ctx.capacitated = lambda station: ctx.plugs.get(J.base_station_name(station)) is not None
    return ctx, shape


# ---------------------------------------------------------------- (A) judge
dep, station = J.EB.DEPOT, '2190L_0'
arcs = {(dep, t): (0, 0) for t in (1, 2)}
arcs.update({(t, station): (0, 0) for t in (1, 2)})
arcs[(station, dep)] = (0, 0)
ctx, shape = make_context({1: 0, 2: 0}, {1: 10, 2: 10}, {1: 200, 2: 200}, arcs)
curves = J.curves_for('giro', 240)
dur = curves['2190L'].minutes(40, 20)


def two_routes(starts):
    out = []
    for t, s in zip((1, 2), starts):
        stops = CTP.stops_dict([[station, s, s + dur, 20]])
        out.append(dict(trips=[t], route_nodes=[dep, t, station, dep], charging_stops=stops,
                        expanded_grid_charging_stops=copy.deepcopy(stops), cost=20 * J.BASE, terminal_energy_kwh=60))
    return out


routes = two_routes([10, 10])
control = J.replay_curve(ctx, curves, routes, shape)
check('control: a real overlap on the 1-plug charger is rejected', control['valid'] is False, control.get('reason'))
routes[1]['expanded_grid_charging_stops'] = CTP.stops_dict([[station, 20, 20 + dur, 20]])
stale = J.replay_curve(ctx, curves, routes, shape)
check('stale occupancy copy (charging_stops overlap, copy does not): rejected before replay',
      stale['valid'] is False and 'occupancy copy' in str(stale.get('reason')), (stale['valid'], stale.get('reason')))

routes = two_routes([10, 30])
clean = J.replay_curve(ctx, curves, routes, shape)
check('control: non-overlapping consistent routes replay valid', clean['valid'] is True, clean.get('reason'))
routes[0]['capacity_occupancy'] = [['2190L', 70, 1]]  # what a stale MIP occupancy would claim
bad_occ = J.replay_curve(ctx, curves, routes, shape)
check('stored capacity_occupancy differing from charging_stops: rejected',
      bad_occ['valid'] is False and 'capacity_occupancy' in str(bad_occ.get('reason')),
      (bad_occ['valid'], bad_occ.get('reason')))
routes = two_routes([10, 30])
for r in routes:
    r['capacity_occupancy'] = sorted([s, m, c] for (s, m), c in J.record_occupancy(r).items())
good_occ = J.replay_curve(ctx, curves, routes, shape)
check('stored capacity_occupancy equal to charging_stops occupancy: valid', good_occ['valid'] is True,
      good_occ.get('reason'))

accept = getattr(J, 'acceptance', None)
check('judge has an acceptance gate', accept is not None)
if accept is not None:
    g = accept(clean, {}, True)
    check('clean replay, bill matches: accepted', g['accepted'] is True and g['acceptance_failures'] == [], g)
    g = accept(clean, {}, False)
    check('bill differs from the MILP: not accepted', g['accepted'] is False and
          'bill_differs_from_model' in g['acceptance_failures'], g)
    g = accept(control, {}, None)
    check('invalid replay (overlap): not accepted', g['accepted'] is False and 'replay_invalid' in g['acceptance_failures'], g)

ctx1, shape1 = make_context({1: 0}, {1: 1}, {1: 10}, {(dep, 1): (0, 0), (1, dep): (0, 0)})
one = dict(trips=[1], route_nodes=[dep, 1, dep], charging_stops=CTP.stops_dict([]), cost=0, terminal_energy_kwh=230)
dup = J.replay_curve(ctx1, {}, [one, copy.deepcopy(one)], shape1)
unserved = J.replay_curve(ctx1, {}, [dict(one, deadhead_trips=[1])], shape1)
if accept is not None:
    g = accept(dup, {}, True)
    check('duplicate passenger service: not accepted, reported separately from cover',
          g['accepted'] is False and 'service_not_exactly_once' in g['acceptance_failures'] and
          g['service_exact_once'] is False and g['cover_valid'] is True and g['duplicate_service'] == 1, g)
    g = accept(unserved, {}, True)
    check('trip traversed as deadhead but not served: not accepted (unserved reported)',
          g['accepted'] is False and g['service_exact_once'] is False and g['cover_valid'] is True and
          g['unserved'] == [1], g)

# Route-level replay is also an independent entry point; it must not bypass schema/copy checks.
bad_route = copy.deepcopy(one)
bad_route['charging_stops']['kwh'] = [20.0]
try:
    J.replay_route_curve(ctx1, {}, bad_route, shape1)
    malformed_rejected = False
except ValueError:
    malformed_rejected = True
check('unequal charging arrays cannot be silently truncated by zip', malformed_rejected)

if hasattr(J, 'canonical_record'):
    bad_route = two_routes([10, 30])[0]
    bad_route['charging_stops']['kwh'][0] = float('nan')
    bad_route['expanded_grid_charging_stops'] = copy.deepcopy(bad_route['charging_stops'])
    try:
        J.canonical_record(bad_route)
        finite_rejected = False
    except ValueError:
        finite_rejected = True
    check('non-finite canonical charging energy is rejected', finite_rejected)

if hasattr(J, 'replay_schedule'):
    # Constant-power path uses v3 cost conventions, but the same canonical metadata guard.
    with patch.object(CTP, 'replay', return_value=dict(valid=True)) as physical:
        constant = copy.deepcopy(one)
        constant['capacity_occupancy'] = [['2190L', 70, 1]]
        rep = J.replay_schedule(ctx1, {}, [constant], shape1)
        check('constant-power mode rejects stale stored occupancy before calling v3 replay',
              rep['valid'] is False and not physical.called, rep)
else:
    check('both physics modes have a common canonical replay entry', False)


def main_output(mode, physical):
    """Exercise actual main publication, only mocking input/solve/replay boundaries."""
    rep = dict(physical)
    info = dict(status=2, optimal=True, sol_count=1, seconds=0, day_cost=0.0)
    meta = dict(sequences_key='toy')
    with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
        dest = Path(td) / 'rows.jsonl'
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(J.EB, 'sha', return_value=J.EB.DHD_SHA))
            stack.enter_context(patch.object(J.EB, 'load_blocks', return_value=([one], meta)))
            stack.enter_context(patch.object(J, 'context', return_value=(ctx1, {})))
            stack.enter_context(patch.object(J.V3, 'shape_of', return_value=('flat', 0, shape1)))
            stack.enter_context(patch.object(J, 'reopt', return_value=([one], info)))
            stack.enter_context(patch.object(J, 'replay_curve', return_value=rep))
            stack.enter_context(patch.object(CTP, 'replay', return_value=rep))
            if hasattr(J, 'replay_schedule'):
                stack.enter_context(patch.object(J, 'replay_schedule', return_value=rep))
            J.main(['--inst', 'toy', '--prices', 'flat', '--choice', 'all', '--charge-curve', mode,
                    '--out', str(dest)])
        return json.loads(dest.read_text())


base_rep = dict(valid=True, exact_once=True, cover_valid=True, duplicate_service=0, unserved=[],
                plug_overload_minutes=0, continuous_cost=0.0, charged_kwh=0.0,
                terminal_kwh=230.0, consumption_kwh=10.0)
for mode in ('giro', 'none'):
    published = main_output(mode, base_rep)
    check(f'{mode}: accepted main row publishes the normal cost and schedule',
          published.get('accepted') is True and published.get('total_cost') == 0 and bool(published.get('schedule')),
          published)
    for reason, changes in [('duplicate', dict(exact_once=False, duplicate_service=1)),
                            ('unserved', dict(exact_once=False, unserved=[1])),
                            ('bill', dict(continuous_cost=1.0))]:
        rejected = main_output(mode, dict(base_rep, **changes))
        check(f'{mode}: final {reason} rejection withholds success cost and schedule',
              rejected.get('accepted') is False and 'total_cost' not in rejected and 'schedule' not in rejected,
              rejected)

tree = ast.parse(JUDGE.read_text())
main_fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main'), None)
calls = [n for n in ast.walk(main_fn) if isinstance(n, ast.Call) and getattr(n.func, 'id', None) == 'acceptance']
check('main() applies the acceptance gate to every row (curve giro and none)', len(calls) == 1 and
      not any(isinstance(p, ast.If) and 'curves' in ast.unparse(p.test) and any(c in ast.walk(p) for c in calls)
              for p in ast.walk(main_fn)), len(calls))

# ---------------------------------------------------------------- (B) curve3 replay (validator)
if VALIDATOR is None:
    sys.exit(check.finish())
ns = namespace(VALIDATOR, plugs={'PARX': None, '2190L': 1})
kw = dict(charging_stage=dict(status=2, fleet=2, cost=2.0), dive=dict(state='integral', buses=2, charging_cost=2.0))


def stops(s, a, b, k=10.0):
    return dict(stations=[s], cst=[a], cet=[b], kwh=[k])


with tempfile.TemporaryDirectory() as td:
    base = [route([1], stops('2190L_0', 100.0, 110.0)), route([2], stops('2190L_0', 200.0, 210.0))]
    sp, rp, _ = write_case(td, base, **kw)
    r = call_validate(ns, sp, rp, 'mip')
    check('validator control: consistent non-overlapping selection validated', r.get('validated') is True, r.get('reason'))

    sel = copy.deepcopy(base)
    sel[0]['expanded_grid_charging_stops'] = stops('2190L_0', 130.0, 140.0)
    sp, rp, _ = write_case(td, sel, **kw)
    r = call_validate(ns, sp, rp, 'mip')
    check('validator: occupancy copy cst differs from charging_stops -> rejected',
          r.get('validated') is False and 'occupancy copy' in str(r.get('reason')), r.get('reason'))

    sel = [route([1], stops('2190L_0', 100.0, 110.0), stops('2190L_0', 100.0, 110.0)),
           route([2], stops('2190L_0', 105.0, 115.0), stops('2190L_0', 300.0, 310.0))]
    sp, rp, _ = write_case(td, sel, **kw)
    r = call_validate(ns, sp, rp, 'mip')
    check('validator: real overlap hidden by a stale occupancy copy -> rejected', r.get('validated') is False,
          (r.get('validated'), r.get('reason')))

    sel = copy.deepcopy(base)
    sel[0]['capacity_occupancy'] = [['2190L', m, 1] for m in range(150, 160)]
    sp, rp, _ = write_case(td, sel, **kw)
    r = call_validate(ns, sp, rp, 'mip')
    check('validator: stored capacity_occupancy differs from charging_stops -> rejected',
          r.get('validated') is False and 'capacity_occupancy' in str(r.get('reason')), r.get('reason'))

    sel = copy.deepcopy(base)
    for x in sel:
        x['capacity_occupancy'] = [['2190L', m, 1] for m in range(int(x['charging_stops']['cst'][0]),
                                                                    int(x['charging_stops']['cet'][0]))]
    sel[0]['expanded_grid_charging_stops']['kwh'] = [7.5]  # grid kWh legitimately differ from realized kWh
    sp, rp, _ = write_case(td, sel, **kw)
    r = call_validate(ns, sp, rp, 'mip')
    check('validator: matching capacity_occupancy and grid-vs-realized kWh difference -> validated',
          r.get('validated') is True, r.get('reason'))

sys.exit(check.finish())
