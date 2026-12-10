"""R7 guard (dormant finding: the curve runners never resumed; curve3 keeps it dormant): every attempt records a
physics fingerprint, and a task with any resume key is refused before execution with a specific reason: cross-physics
(fingerprint differs), pre-curve3 receipt (no fingerprint), another task, unsupported key; an authenticated same-task,
same-physics resume is refused as 'not enabled'.  Usage: python -B test_r7_resume_guard.py RUNNER.py
(FAIL on run_gen_curve2.py, which ignores resume keys and runs; PASS on run_gen_curve3.py)"""
import contextlib
import io
import gzip
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import FAKE_TREE, Check, load, run_main, setup, write_solve  # noqa: E402

RUNNER = Path(sys.argv[1]).resolve()
check = Check(f'R7 resume guard on {RUNNER.name}')
POOL = b'{"col": 1}\n{"col": 2}\n'


def ok_mip(d, argv, kw):
    write_solve(d, 'selected', mip=True)
    return 0


def prior(root, task, fingerprint, *, task_id=None):
    prev = Path(root) / 'runs_gen' / task['id'] / 'attempt_old_r0'
    (prev / 'solve').mkdir(parents=True)
    with gzip.open(prev / 'solve' / 'columns.jsonl.gz', 'wb') as f:
        f.write(POOL)
    rec = dict(task=dict(task, id=task_id or task['id']), status='timeout')
    if fingerprint is not None:
        rec['physics_fingerprint'] = fingerprint
    (prev / 'receipt.json').write_text(json.dumps(rec))
    return prev


def attempt(name, make_fp, *, task_id=None, extra_keys=None):  # -> (rc, receipt, solver calls, stderr)
    mod = load(RUNNER, f'runner_r7_{name}')
    with tempfile.TemporaryDirectory() as td:
        manifest, task, dest = setup(mod, td)
        fp = (mod.physics_fingerprint(task, FAKE_TREE, None, True) if hasattr(mod, 'physics_fingerprint')
              else dict(solver_tree_sha256=FAKE_TREE))
        prev = prior(td, task, make_fp(dict(fp)), task_id=task_id)
        m = json.loads(manifest.read_text())
        m['tasks'][0]['resume_from'] = str(prev)
        m['tasks'][0].update(extra_keys or {})
        manifest.write_text(json.dumps(m))
        calls = []
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc, receipt = run_main(mod, manifest, dest, ok_mip, calls=calls)
        print('   stderr:', err.getvalue().strip()[:200])
        solver = [c for c in calls if not isinstance(c, str) and any(str(x).endswith('run_capacity_terminal_cg.py') for x in c[:4])]
        return rc, receipt, solver, err.getvalue()


def refused(name, rc, solver, err, why):
    check(f'{name}: refused before execution (nonzero exit, solver not run, no attempt receipt)',
          rc not in (0, None) and not solver, (rc, len(solver)))
    check(f'{name}: refusal names the reason ({why})', why in err, err.strip()[:200])


rc, receipt, solver, err = attempt('prices', lambda fp: dict(fp, prices_sha256='0' * 64))
refused('cross-physics (other price file)', rc, solver, err, 'cross-physics')
rc, receipt, solver, err = attempt('curve', lambda fp: dict(fp, charge_curve='none', charge_kw=240))
refused('cross-physics (constant 240 kW pool under the curve)', rc, solver, err, 'cross-physics')
rc, receipt, solver, err = attempt('solver', lambda fp: dict(fp, solver_tree_sha256='e' * 64))
refused('cross-physics (other solver tree)', rc, solver, err, 'cross-physics')
rc, receipt, solver, err = attempt('nofp', lambda fp: None)
refused('pre-curve3 receipt without a physics fingerprint', rc, solver, err, 'no physics_fingerprint')
rc, receipt, solver, err = attempt('othertask', lambda fp: fp, task_id='another-task')
refused('earlier attempt of another task', rc, solver, err, 'cross-task')
rc, receipt, solver, err = attempt('otherkey', lambda fp: fp, extra_keys=dict(resume_columns='/tmp/x.jsonl'))
refused('unsupported resume key (resume_columns)', rc, solver, err, 'resume keys')
rc, receipt, solver, err = attempt('same', lambda fp: fp)
refused('same task, same physics (resume stays dormant)', rc, solver, err, 'not enabled')
mod = load(RUNNER, 'runner_r7_record')
with tempfile.TemporaryDirectory() as td:
    manifest, task, dest = setup(mod, td)
    rc, receipt = run_main(mod, manifest, dest, ok_mip)
    fp = (receipt or {}).get('physics_fingerprint') or {}
    check('every receipt records a physics fingerprint (curve, prices, solver digest, data)',
          fp.get('charge_curve') == 'giro' and fp.get('prices_sha256') == task['prices_sha256'] and
          fp.get('solver_tree_sha256') == FAKE_TREE and fp.get('data_dir') == task['data_dir'], fp)

for key, value in [('resume_columns', ''), ('resume', False), ('dive-resume-fixed', None)]:
    mod = load(RUNNER, 'runner_r7_presence')
    with tempfile.TemporaryDirectory() as td:
        manifest, task, dest = setup(mod, td, task_extra={key: value})
        calls = []
        rc, receipt = run_main(mod, manifest, dest, ok_mip, calls=calls)
        solver = [c for c in calls if not isinstance(c, str)
                  and any(str(x).endswith('run_capacity_terminal_cg.py') for x in c[:4])]
        check(f'resume key {key} is refused even when its value is empty/false', rc == 2 and not solver,
              (rc, len(solver)))

sys.exit(check.finish())
