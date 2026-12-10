"""R1 (and the runner side of R2) of the outside review: terminal receipt, exit status, done/failed marker, pool
retention, per-selection validator return codes.  Usage: python -B test_r1_runner_receipt.py RUNNER.py
Must FAIL on run_gen_curve2.py and PASS on run_gen_curve3.py (exit 1 / 0)."""
import os
import json
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import Check, load, pool_kept, run_main, setup, write_solve  # noqa: E402

RUNNER = Path(sys.argv[1]).resolve()
check = Check(f'R1 runner contract on {RUNNER.name}')
OK = dict(validated=True, outcome='validated', physical_valid=True)


def case(name, solver, validators=None, task_extra=None):
    mod = load(RUNNER, f'runner_r1_{name}')
    with tempfile.TemporaryDirectory() as td:
        manifest, task, dest = setup(mod, td, task_extra=task_extra)
        calls = []
        digest = {}

        def solver_wrap(d, argv, kw):
            return solver(d, argv, kw, digest)
        rc, receipt = run_main(mod, manifest, dest, solver_wrap, validators, calls)
        return dict(rc=rc, receipt=receipt or {}, done=(dest / 'done').read_text().strip() if (dest / 'done').exists()
                    else None, failed=(dest / 'failed').read_text().strip() if (dest / 'failed').exists() else None,
                    raw_pool=(dest / 'solve/columns.jsonl').exists(), kept=pool_kept(dest, digest.get('pool')),
                    calls=calls)


def crash(d, argv, kw, digest):  # solver exits 17 after writing part of its pool, no summary
    digest['pool'] = write_solve(d, None, mip=False)
    return 17


def ok_both(d, argv, kw, digest):
    digest['pool'] = write_solve(d, 'selected', mip=True, dive=True)
    return 0


def ok_mip(d, argv, kw, digest):
    digest['pool'] = write_solve(d, 'selected', mip=True)
    return 0


def no_sel(d, argv, kw, digest):
    digest['pool'] = write_solve(d, 'no_selection', mip=False)
    return 3


def wall(d, argv, kw, digest):
    digest['pool'] = write_solve(d, None, mip=False)
    raise subprocess.TimeoutExpired(argv, kw.get('timeout') or 1)


def sigterm(d, argv, kw, digest):
    digest['pool'] = write_solve(d, None, mip=False)
    os.kill(os.getpid(), signal.SIGTERM)
    return 0


def expect(name, r, status, code, *, kept):
    rec = r['receipt']
    check(f'{name}: receipt status {status}', rec.get('status') == status, rec.get('status'))
    check(f'{name}: process exit {code}', r['rc'] == code, r['rc'])
    if status == 'verified':
        check(f'{name}: done written, no failed marker', r['done'] == 'ok' and r['failed'] is None, (r['done'], r['failed']))
    else:
        check(f'{name}: failed marker = status, no done', r['done'] is None and r['failed'] == status,
              (r['done'], r['failed']))
    if kept:
        check(f'{name}: pool kept as columns.jsonl.gz (sha verified)', r['kept'] and not r['raw_pool'],
              (r['kept'], r['raw_pool']))
    else:
        check(f'{name}: pool removed after verification', not r['kept'] and not r['raw_pool'])
    check(f'{name}: pool retention recorded', bool(rec.get('pool_retention', {}).get('action')),
          rec.get('pool_retention'))


r = case('solver_exit_17', crash)
expect('solver exit 17', r, 'solver_failed', 10, kept=True)

r = case('validator_crash', ok_mip, {'mip': (4, dict(validated=False, outcome='error', reason='boom'))})
expect('validator exit 4', r, 'validator_failed', 11, kept=True)
check('validator exit 4: per-selection return code recorded',
      r['receipt'].get('validation', {}).get('mip', {}).get('returncode') == 4, r['receipt'].get('validation'))

r = case('validator_no_file', ok_mip, {'mip': (0, None)})
expect('validator exit 0 without verification.json', r, 'validator_failed', 11, kept=True)

r = case('rejected', ok_mip, {'mip': (3, dict(validated=False, outcome='rejected', reason='overload'))})
expect('validator exit 3 (rejected)', r, 'selection_rejected', 12, kept=True)

r = case('no_selection', no_sel)
expect('solver exit 3, no selection', r, 'no_incumbent', 3, kept=True)

r = case('verified', ok_both)
expect('verified MIP + dive', r, 'verified', 0, kept=False)
val = r['receipt'].get('validation', {})
check('verified: validator return codes recorded per selection',
      val.get('mip', {}).get('returncode') == 0 and val.get('dive', {}).get('returncode') == 0, val)
vcalls = [c for c in r['calls'] if not isinstance(c, str) and '--selected' in c]
kinds = {Path(c[c.index('--selected') + 1]).name: (c[c.index('--selection-kind') + 1] if '--selection-kind' in c
                                                     else None) for c in vcalls}
check('R2 wiring: dive validated with --selection-kind dive, MIP with mip',
      kinds == {'selected_routes.json': 'mip', 'dive_selected_routes.json': 'dive'}, kinds)

r = case('dive_rejected', ok_both, {'dive': (3, dict(validated=False, outcome='rejected', reason='x'))})
expect('MIP verified, dive rejected', r, 'selection_rejected', 12, kept=True)

r = case('wall', wall, task_extra=dict(runner_wall_seconds=5))
expect('runner wall limit', r, 'timeout', 124, kept=True)

r = case('sigterm', sigterm)
expect('SIGTERM (Slurm time limit)', r, 'timeout', 124, kept=True)

def missing_summary(d, argv, kw, digest):
    digest['pool'] = write_solve(d, None, mip=False)
    return 0


def malformed_summary(d, argv, kw, digest):
    digest['pool'] = write_solve(d, 'selected', mip=True)
    (d / 'solve/summary.json').write_text('[]')
    return 0


def no_mip_with_dive(d, argv, kw, digest):
    digest['pool'] = write_solve(d, 'no_selection', mip=False, dive=True)
    return 3


expect('solver exit 0 without summary', case('missing_summary', missing_summary), 'solver_failed', 10, kept=True)
expect('nonobject summary', case('malformed_summary', malformed_summary), 'solver_failed', 10, kept=True)
expect('dive rejection without MIP incumbent', case('no_mip_dive_reject', no_mip_with_dive,
       {'dive': (3, dict(validated=False, outcome='rejected', reason='overload'))}),
       'selection_rejected', 12, kept=True)
for field, value in [('physical_valid', False), ('outcome', 'error'),
                     ('selected_sha256', 'wrong'), ('summary_sha256', 'wrong'),
                     ('selection_kind', 'dive')]:
    invalid = dict(OK, **{field: value})
    expect(f'inconsistent validator {field}', case('inconsistent_' + field, ok_mip, {'mip': (0, invalid)}),
           'validator_failed', 11, kept=True)
expect('verified keep_pool requested', case('keep_pool', ok_mip, task_extra={'keep_pool': True}),
       'verified', 0, kept=True)

# A failed atomic replacement must leave the previous complete JSON readable.
from unittest.mock import patch
mod = load(RUNNER, 'runner_atomic')
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / 'receipt.json'
    path.write_text('{"status": "running"}\n')
    if hasattr(mod, 'write_json_atomic'):
        with patch.object(mod.os, 'replace', side_effect=OSError('injected rename failure')):
            try:
                mod.write_json_atomic(path, {'status': 'verified'})
            except OSError:
                pass
        check('atomic receipt failure preserves previous complete receipt',
              json.loads(path.read_text()) == {'status': 'running'})
    else:
        check('atomic receipt writer exists', False)

sys.exit(check.finish())
