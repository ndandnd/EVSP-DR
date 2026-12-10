"""R4 of the outside review: the curve-off regression test must be a gate (nonzero exit on empty outputs, wrong row
counts, mismatched case identities, objective differences, failed replays, and a valid row without schedule).
Runs the test file's main() with its solver runs and replay mocked.
Usage: python -B test_r4_curve_off_gate.py TEST_FILE.py  (FAIL on test_v6_curve_off.py, PASS on test_v7_curve_off.py)"""
import contextlib
import copy
import io
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import Check, load  # noqa: E402

SRC = Path(sys.argv[1]).resolve()
check = Check(f'R4 curve-off gate on {SRC.name}')
SCHED = [dict(trips=[1], route_nodes=['D', 1, 'D'], charging_stops=dict(stations=[], cst=[], cet=[], kwh=[]))]


def row(choice='all', cost=10.0, inst='toy', pid='fpC-toy_000', schedule=True, **extra):
    r = dict(v=3, inst=inst, blocks='giro', sequences_key='k', price_id=pid, family='flat', theta=0.0, dh_scale=1.0,
             trip_scale=1.0, fee=0.0, reserve=36.0, night='none', choice=choice, physics={},
             milp=dict(status=2, seconds=1.0, objective=cost, optimal=True), replay_valid=True, exact_once=True,
             day_matches_model=True, plug_overload_minutes=0,
             total_cost=cost, day_cost_replay=cost, terminal_kwh=100.0)
    if schedule:
        r['schedule'] = copy.deepcopy(SCHED)
    r.update(extra)
    return r


def v7(r):
    r = copy.deepcopy(r)
    r.update(v=7, accepted=True, acceptance_failures=[], service_exact_once=True, cover_valid=True,
             duplicate_service=0, unserved=[])
    return r


def gate(name, rows3, rows7, choices=('all',), extra_args=(), replay=None):
    mod = load(SRC, f'curve_off_{name}')
    with tempfile.TemporaryDirectory() as td:
        mod.R = Path(td)

        def fake_run(script, args, out, extra=()):
            return (copy.deepcopy(rows3) if 'v3' in script else copy.deepcopy(rows7)), 0.0
        mod.run = fake_run
        mod.replay_const = replay or (lambda r: (r['total_cost'], r['terminal_kwh']))
        argv = ['test', '--inst', 'toy', '--tag', name, '--choice', *choices, *extra_args]
        out = io.StringIO()
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(out):
            try:
                code = mod.main()
            except SystemExit as exc:
                code = exc.code
    return (0 if code is None else code), out.getvalue()


code, _ = gate('identical', [row()], [v7(row())])
check('identical rows (v7 acceptance fields whitelisted by name): exit 0', code == 0, code)
code, _ = gate('empty', [], [])
check('empty outputs: nonzero exit', code not in (0, None), code)
code, _ = gate('objective', [row(cost=10.0)], [v7(row(cost=20.0))])
check('different objectives: nonzero exit', code not in (0, None), code)
code, _ = gate('tolerance', [row(cost=10.0)], [v7(row(cost=10.0 + 1e-12))])
check('objective within numerical tolerance: exit 0', code == 0, code)
code, _ = gate('count', [row()], [v7(row()), v7(row(choice='visited'))])
check('row count differs from the expected one per choice: nonzero exit', code not in (0, None), code)
code, _ = gate('identity', [row(choice='all')], [v7(row(choice='visited'))])
check('case identity differs (choice): nonzero exit', code not in (0, None), code)
code, _ = gate('wrongcase', [row(inst='other')], [v7(row(inst='other'))])
check('rows of a case that was not requested: nonzero exit', code not in (0, None), code)
alt = v7(row())
alt['schedule'][0]['charging_stops'] = dict(stations=['PARX_0'], cst=[1.0], cet=[2.0], kwh=[1.0])
code, _ = gate('schedule', [row()], [alt])
check('equal-cost replay-valid alternative optimum: exit 0 by default', code == 0, code)
code, _ = gate('strict_schedule', [row()], [alt], extra_args=('--require-identical-schedules',))
check('explicit deterministic schedule comparison still rejects differences', code not in (0, None), code)
code, _ = gate('noschedule', [row(schedule=False)], [v7(row(schedule=False))])
check('valid v3 row without schedule (no replay cross-check): nonzero exit', code not in (0, None), code)
code, _ = gate('extra_field', [row()], [v7(row(unexpected=1))])
check('a field outside the by-name whitelist: nonzero exit', code not in (0, None), code)

code, _ = gate('reorder', [row(), row(choice='visited')], [v7(row(choice='visited')), v7(row())],
               choices=('all', 'visited'))
check('complete cases may be reordered: exit 0', code == 0, code)
code, _ = gate('duplicates', [row(), row()], [v7(row()), v7(row())], choices=('all', 'visited'))
check('duplicate identities cannot replace a requested case', code not in (0, None), code)
code, _ = gate('wrongblock', [row(blocks='other')], [v7(row(blocks='other'))])
check('both sides using the wrong blocks fail', code not in (0, None), code)
code, _ = gate('wrongreserve', [row(reserve=0)], [v7(row(reserve=0))])
check('both sides using the wrong reserve fail', code not in (0, None), code)
missing = row()
missing.pop('sequences_key')
code, _ = gate('missingid', [missing], [v7(missing)])
check('both sides missing an identity component fail', code not in (0, None), code)
bad_accept = v7(row())
bad_accept.update(accepted=False, acceptance_failures=['service_not_exactly_once'])
code, _ = gate('notaccepted', [row()], [bad_accept])
check('v7 acceptance fields cannot be ignored when rejected', code not in (0, None), code)
code, _ = gate('nan', [row(cost=float('nan'))], [v7(row(cost=float('nan')))])
check('matching NaN objectives fail', code not in (0, None), code)
limited = row()
limited['milp'].update(status=9, optimal=False)
code, _ = gate('timelimited', [limited], [v7(limited)])
check('matching time-limited outcomes are inconclusive, not a passing regression', code not in (0, None), code)

def fail_new_replay(r):
    if r.get('v') == 7:
        raise ValueError('new schedule has a real plug overlap')
    return r['total_cost'], r['terminal_kwh']

code, _ = gate('newreplay', [row()], [alt], replay=fail_new_replay)
check('new alternative schedule must also pass independent replay', code not in (0, None), code)

infeasible = row(schedule=False)
infeasible.update(milp=dict(status=3, sol_count=0, optimal=False), replay_valid=False, exact_once=None,
                  total_cost=None, day_cost_replay=None, terminal_kwh=None, day_matches_model=None,
                  plug_overload_minutes=None)
infeasible_new = copy.deepcopy(infeasible)
infeasible_new.update(v=7, accepted=False, acceptance_failures=['replay_invalid'], service_exact_once=None,
                      cover_valid=None, duplicate_service=None, unserved=None)
code, _ = gate('proveninfeasible', [infeasible], [infeasible_new])
check('matching proven infeasible cases pass the outcome comparison', code == 0, code)

sys.exit(check.finish())
