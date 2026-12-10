"""Explicit matched-control physics and path overrides; OLD fails, NEW passes."""
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import Check, load, setup, run_main, write_solve

RUNNER = Path(sys.argv[1]).resolve()
check = Check('runner matched controls')


def solve(dest, argv, kwargs):
    write_solve(dest, 'selected')
    return 0


for mode in ('giro', 'none'):
    mod = load(RUNNER, 'runner_control_' + mode)
    with tempfile.TemporaryDirectory() as td:
        manifest, task, dest = setup(mod, td, task_extra={
            'charge_curve': mode, 'max_trip2trip': 90., 'seed': False,
            'limits': {'cg': 111, 'mip': 222, 'dive': 333}})
        calls = []
        rc, rec = run_main(mod, manifest, dest, solve, calls=calls)
        solver = next(c for c in calls if any(str(x).endswith('run_capacity_terminal_cg.py') for x in c[:4]))
        validator = next(c for c in calls if '--selected' in c)
        value = lambda argv, opt: argv[argv.index(opt) + 1] if opt in argv else None
        check(f'{mode}: explicit mode reaches solver and validator',
              value(solver, '--charge-curve') == value(validator, '--charge-curve') == mode)
        check(f'{mode}: receipt and physics identity record selected mode',
              (rec or {}).get('charge_curve') == mode
              and (rec or {}).get('physics_fingerprint', {}).get('charge_curve') == mode)
        check(f'{mode}: budgets, waiting, battery, depot and reserve preserved',
              [value(solver, x) for x in ['--cg-seconds', '--mip-seconds', '--dive-seconds',
                                         '--max-trip2trip-min', '--battery-kwh', '--station-kw', '--reserve-kwh']]
              == ['111', '222', '333', '90.0', '240', 'PARX=60', '36'])
        check(f'{mode}: from-scratch arm passes no seed flags',
              '--seed-routes' not in solver and '--seed-realize' not in solver)
        check(f'{mode}: consistent verified attempt', rc == 0 and (rec or {}).get('status') == 'verified')

# An absent setting is refused, never silently converted to the curve.
mod = load(RUNNER, 'runner_control_missing')
with tempfile.TemporaryDirectory() as td:
    manifest, task, dest = setup(mod, td)
    doc = json.loads(manifest.read_text())
    doc.pop('charge_curve', None)
    doc['tasks'][0].pop('charge_curve', None)
    manifest.write_text(json.dumps(doc))
    calls = []
    rc, rec = run_main(mod, manifest, dest, solve, calls=calls)
    check('missing mode refuses before execution', rc == 2 and not calls and not dest.exists())

# A manifest-wide declaration is also explicit and valid.
mod = load(RUNNER, 'runner_control_manifest')
with tempfile.TemporaryDirectory() as td:
    manifest, task, dest = setup(mod, td)
    doc = json.loads(manifest.read_text())
    doc['charge_curve'] = 'none'
    doc['tasks'][0].pop('charge_curve', None)
    manifest.write_text(json.dumps(doc))
    rc, rec = run_main(mod, manifest, dest, solve)
    check('manifest-wide mode is honored', rc == 0 and (rec or {}).get('charge_curve') == 'none')

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    env = {'PR_GEN_ROOT': str(root), 'PR_SOLVER': str(root / 'sources'),
           'PR_VALIDATOR': str(root / 'validate.py'), 'PR_EV': str(root / 'judge.py'),
           'PR_WCP': str(root / 'wcp'), 'PR_ROOT': str(root / 'inputs'), 'PR_DATA': str(root / 'data')}
    with patch.dict(os.environ, env):
        mod = load(RUNNER, 'runner_control_paths')
    check('deployment path overrides are honored',
          str(mod.ROOT) == env['PR_GEN_ROOT'] and str(mod.SOLVER) == env['PR_SOLVER']
          and str(mod.VALIDATOR) == env['PR_VALIDATOR'] and str(getattr(mod, 'JUDGE', '')) == env['PR_EV']
          and getattr(mod, 'JUDGE_ENV', {}) == {k: env[k] for k in ('PR_WCP', 'PR_ROOT', 'PR_DATA')})

mod = load(RUNNER, 'runner_control_shutdown')
with tempfile.TemporaryDirectory() as td:
    manifest, task, dest = setup(mod, td, task_extra={'plugs': {'2190L': 0}})
    calls = []
    rc, rec = run_main(mod, manifest, dest, solve, calls=calls)
    expected = {'2190L': 0, '4808': 1, '7880C': 1, 'JON_A': 1, '3127L': 2, 'PARX': None}
    commands = [c for c in calls if '--selected' in c or
                any(str(x).endswith('run_capacity_terminal_cg.py') for x in c[:4])]
    check('plug shutdown propagates identical complete maps to solver and validator',
          len(commands) == 2 and all('--plugs' in c and json.loads(c[c.index('--plugs') + 1]) == expected
                                    for c in commands))
    check('physics fingerprint authenticates effective plug treatment',
          (rec or {}).get('physics_fingerprint', {}).get('plugs') == expected)

sys.exit(check.finish())
