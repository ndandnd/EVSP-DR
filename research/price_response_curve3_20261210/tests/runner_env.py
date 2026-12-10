"""Shared fixture of the curve3 runner tests (10 Dec 2026): loads a runner FILE (old or new) as a module, points it at
a temporary ROOT / SOLVER / VALIDATOR / JUDGE, writes hashed toy inputs and a manifest, and runs main() with a fake
subprocess.run.  No solver, validator, Gurobi or cluster job is used; nothing outside the temporary folder is written."""
import gzip
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

FAKE_TREE = 'f' * 64


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Check:
    def __init__(self, title):
        self.title, self.fails, self.n = title, [], 0

    def __call__(self, name, cond, info=''):
        self.n += 1
        print(('PASS ' if cond else 'FAIL ') + name + ('' if cond or not info else f'  [{str(info)[:300]}]'), flush=True)
        if not cond:
            self.fails.append(name)

    def finish(self):
        print(f'{self.title}: {self.n - len(self.fails)}/{self.n} checks passed', flush=True)
        return 1 if self.fails else 0


class Interrupted(Exception):
    pass


def setup(mod, td, *, task_extra=None, tree=FAKE_TREE, patch_tree=True, patch_judge=True):
    """Temporary layout; returns (manifest path, task, attempt dir)."""
    root = Path(td)
    for name in ['data', 'root/instances', 'root/seeds', 'solver', 'code', 'code_judge']:
        (root / name).mkdir(parents=True, exist_ok=True)
    inputs = dict(prices=root / 'data/hourly_prices_flat.csv', dhd=root / 'data/par_ref_dhd.csv',
                  ref=root / 'data/Ref_dict.csv',
                  csv=root / 'root/instances/toy.csv', seeds=root / 'root/seeds/giro_toy.json',
                  validator=root / 'code/validator.py', judge=root / 'code_judge/evaluate_blocks_v7.py')
    for key, path in inputs.items():
        if not path.exists():
            path.write_text(f'{key}\n')
    (root / 'solver' / 'run_capacity_terminal_cg.py').write_text('# toy solver\n')
    mod.ROOT = root
    mod.SOLVER = root / 'solver'
    mod.VALIDATOR = inputs['validator']
    if hasattr(mod, 'JUDGE'):
        mod.JUDGE = inputs['judge']
    mod.NOMINAL_DHD = mod.sha(inputs['dhd'])
    if patch_tree and hasattr(mod, 'tree_digest'):
        mod.tree_digest = lambda path: tree
    if patch_judge and hasattr(mod, 'judge_fingerprint'):
        mod.judge_fingerprint = lambda: dict(judge='toy', judge_sha256=mod.sha(inputs['judge']), helpers={})
    task = dict(id='toy-run', data_dir=str(root / 'data'), inst='toy', arm='simple', k=1, seed=True, charge_curve='giro',
                limits=dict(cg=1, mip=1, dive=1), csv_sha256=mod.sha(inputs['csv']),
                prices_sha256=mod.sha(inputs['prices']), seeds_sha256=mod.sha(inputs['seeds']))
    task.update(task_extra or {})
    manifest = root / 'manifest.json'
    manifest.write_text(json.dumps(dict(tasks=[task], charge_curve='giro', solver_tree_sha256=tree,
                                       solver_tree_recipe='sha256sum-paths-c-v1')))
    dest = root / 'runs_gen' / task['id'] / 'attempt_t_r0'
    return manifest, task, dest


def summary(state):
    return dict(selection_state=state, columns=1, columns_sha256='x', cg_stop='certified',
                charging_stage=dict(fleet=1, cost=1.0) if state == 'selected' else None,
                dive=dict(state='integral', buses=1, charging_cost=1.0))


def run_main(mod, manifest, dest, solver, validators=None, calls=None):
    """solver(dest) -> returncode or raises; validators: {kind: (rc, verification dict or None)}.
    Returns (exit code, receipt dict or None).  main()'s return value None (old runner) counts as exit 0."""
    validators = validators or {}
    calls = calls if calls is not None else []

    real_run = subprocess.run

    def fake_run(argv, **kwargs):
        calls.append(argv)
        if isinstance(argv, str) or '-c' in list(argv[:3]):
            return real_run(argv, **kwargs)  # the digest recipe / judge probe run for real (R5 tests)
        if any(str(a).endswith('run_capacity_terminal_cg.py') for a in argv[:4]):
            return SimpleNamespace(returncode=solver(dest, argv, kwargs))
        out = Path(argv[argv.index('--out') + 1])
        kind = argv[argv.index('--selection-kind') + 1] if '--selection-kind' in argv else (
            'dive' if 'dive_selected' in argv[argv.index('--selected') + 1] else 'mip')
        rc, ver = validators.get(kind, (0, dict(validated=True, outcome='validated', physical_valid=True)))
        if isinstance(ver, dict):
            ver = dict(ver)
            ver.setdefault('selection_kind', kind)
            ver.setdefault('selected_sha256', hashlib.sha256(Path(argv[argv.index('--selected') + 1]).read_bytes()).hexdigest())
            ver.setdefault('summary_sha256', hashlib.sha256(Path(argv[argv.index('--summary') + 1]).read_bytes()).hexdigest())
        if ver is not None:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(ver))
        return SimpleNamespace(returncode=rc)

    def on_term(signum, frame):
        raise Interrupted('SIGTERM reached the test (runner installed no handler)')

    old = signal.signal(signal.SIGTERM, on_term)
    env = {'SLURM_JOB_ID': 't', 'SLURM_RESTART_COUNT': '0'}
    try:
        with patch.dict(os.environ, env), patch.object(mod.subprocess, 'run', fake_run):
            try:
                rc = mod.main(SimpleNamespace(manifest=str(manifest), index=0))
            except SystemExit as exc:
                rc = exc.code
            except Exception as exc:  # noqa: BLE001 - an escaping exception is a contract failure, recorded
                rc = f'raised {type(exc).__name__}: {exc}'
    finally:
        signal.signal(signal.SIGTERM, old)
    rc = 0 if rc is None else rc
    receipt = json.loads((dest / 'receipt.json').read_text()) if (dest / 'receipt.json').is_file() else None
    return rc, receipt


def write_solve(dest, state, *, mip=True, dive=False, pool=b'{"col": 1}\n' * 50):
    s = dest / 'solve'
    s.mkdir(parents=True, exist_ok=True)
    (s / 'columns.jsonl').write_bytes(pool)
    if state is not None:
        (s / 'summary.json').write_text(json.dumps(summary(state)))
    if mip:
        (s / 'selected_routes.json').write_text('[{"trips": [1]}]')
    if dive:
        (s / 'dive_selected_routes.json').write_text('[{"trips": [1]}]')
    return hashlib.sha256(pool).hexdigest()


def pool_kept(dest, digest):
    gz = dest / 'solve' / 'columns.jsonl.gz'
    if not gz.is_file():
        return False
    with gzip.open(gz, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest() == digest
