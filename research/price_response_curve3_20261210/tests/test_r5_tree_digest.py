"""R5 of the outside review: the runner recomputes the solver tree digest with the recorded recipe before executing,
refuses a mismatch, re-checks it after the solver, and records the judge file hash and its helper module versions.
Portable fixture: no cluster paths, sha256sum executable or locale dependency.
Usage: python -B test_r5_tree_digest.py RUNNER.py  (FAIL on run_gen_curve2.py, PASS on run_gen_curve3.py)"""
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import Check, load, run_main, setup, write_solve  # noqa: E402

RUNNER = Path(sys.argv[1]).resolve()
check = Check(f'R5 solver digest on {RUNNER.name}')
# No cluster access or locale installation is needed. The independent expected
# digest uses the documented byte-level list, not the runner helper.
mod = load(RUNNER, 'runner_r5_digest')
with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    contents = {'z.py': b'z\n', 'A.sh': b'a\n', 'sub/file name.py': b'spaces\n',
                'sub/é.py': b'unicode\n', '_a.py': b'underscore\n'}
    for name, data in contents.items():
        p = root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (root / '__pycache__').mkdir()
    (root / '__pycache__/ignored.py').write_text('ignored')
    (root / 'ignored.txt').write_text('ignored')
    entries = sorted(('./' + name, data) for name, data in contents.items())
    listing = ''.join(hashlib.sha256(data).hexdigest() + '  ' + name + '\n' for name, data in entries)
    expected = hashlib.sha256(listing.encode()).hexdigest()
    got = mod.tree_digest(root) if hasattr(mod, 'tree_digest') else None
    check('portable recipe hashes py/sh paths including spaces and non-ASCII', got == expected, got)
    import os
    from unittest.mock import patch
    for locale in ['C', 'en_US.UTF-8', 'nonexistent_LOCALE']:
        with patch.dict(os.environ, {'LC_ALL': locale}):
            got = mod.tree_digest(root) if hasattr(mod, 'tree_digest') else None
        check(f'recipe is independent of locale {locale}', got == expected, got)
    (root / 'z.py').write_text('changed')
    got = mod.tree_digest(root) if hasattr(mod, 'tree_digest') else None
    check('editing a source changes the digest', got != expected and got is not None, got)


def ok_mip(d, argv, kw):
    write_solve(d, 'selected', mip=True)
    return 0


# a false manifest digest is refused before anything runs
mod = load(RUNNER, 'runner_r5_false')
with tempfile.TemporaryDirectory() as td:
    manifest, task, dest = setup(mod, td, patch_tree=False, tree='deliberately-not-a-real-tree-hash')
    calls = []
    rc, receipt = run_main(mod, manifest, dest, ok_mip, calls=calls)
    solver_calls = [c for c in calls if not isinstance(c, str) and any(str(x).endswith('run_capacity_terminal_cg.py') for x in c[:4])]
    check('false manifest digest: solver never executed', not solver_calls, len(solver_calls))
    check('false manifest digest: nonzero exit, no attempt directory', rc not in (0, None) and not dest.exists(),
          (rc, dest.exists()))
    refusals = sorted(dest.parent.glob('refused_*.json'))
    check('false manifest digest: durable refusal record names the digest mismatch',
          len(refusals) == 1 and 'digest mismatch' in json.loads(refusals[0].read_text()).get('reason', ''),
          [p.name for p in refusals])

# the true digest runs; the receipt records the live digest, the judge and its helpers
mod = load(RUNNER, 'runner_r5_true')
with tempfile.TemporaryDirectory() as td:
    manifest, task, dest = setup(mod, td, patch_tree=False, patch_judge=False)
    root = Path(td)
    (root / 'code_judge' / 'judge_helper_r5.py').write_text('X = 1\n')
    (root / 'wcp').mkdir()
    (root / 'wcp' / 'wcp_helper_r5.py').write_text('Y = 2\n')
    (root / 'external').mkdir()
    (root / 'external' / 'external_helper_r5.py').write_text('Z = 3\n')
    (root / 'code_judge' / 'evaluate_blocks_v7.py').write_text(
        f'import sys\nsys.path.append({str(root / "external")!r})\n'
        'import judge_helper_r5, wcp_helper_r5, external_helper_r5\nVERSION = 7\n')
    if hasattr(mod, 'JUDGE_ENV'):
        mod.JUDGE_ENV = dict(mod.JUDGE_ENV, PR_WCP=str(root / 'wcp'))
    live = mod.tree_digest(root / 'solver') if hasattr(mod, 'tree_digest') else 'unknown'
    m = json.loads(manifest.read_text())
    m['solver_tree_sha256'] = live
    manifest.write_text(json.dumps(m))
    rc, receipt = run_main(mod, manifest, dest, ok_mip)
    receipt = receipt or {}
    check('true digest: the attempt runs and verifies', rc == 0 and receipt.get('status', 'verified') == 'verified',
          (rc, receipt.get('status')))
    check('receipt: solver digest is the recomputed one, marked verified before execution',
          receipt.get('solver_tree_sha256') == live and
          (receipt.get('solver_tree_recipe') or {}).get('verified_before_execution') is True, receipt.get('solver_tree_recipe'))
    check('receipt: solver digest recomputed after the solver', receipt.get('solver_tree_sha256_after') == live,
          receipt.get('solver_tree_sha256_after'))
    judge = receipt.get('judge') or {}
    jsha = hashlib.sha256((root / 'code_judge' / 'evaluate_blocks_v7.py').read_bytes()).hexdigest()
    check('receipt: judge file sha256', judge.get('judge_sha256') == jsha, judge)
    helpers = judge.get('helpers') or {}
    check('receipt: actual judge helper versions (including transitive external source, with sha256)',
          {'judge_helper_r5', 'wcp_helper_r5', 'external_helper_r5'} <= set(helpers) and
          helpers['judge_helper_r5']['sha256'] == hashlib.sha256(b'X = 1\n').hexdigest(), judge)


# the tree changes while the solver runs -> not verified
def mutate(d, argv, kw):
    write_solve(d, 'selected', mip=True)
    solver_path = next(Path(x) for x in argv if str(x).endswith('run_capacity_terminal_cg.py'))
    (solver_path.parent / 'late.py').write_text('# changed during the run\n')
    return 0


mod = load(RUNNER, 'runner_r5_mutate')
with tempfile.TemporaryDirectory() as td:
    manifest, task, dest = setup(mod, td, patch_tree=False)
    live = mod.tree_digest(Path(td) / 'solver') if hasattr(mod, 'tree_digest') else 'unknown'
    m = json.loads(manifest.read_text())
    m['solver_tree_sha256'] = live
    manifest.write_text(json.dumps(m))
    rc, receipt = run_main(mod, manifest, dest, mutate)
    check('tree changed during execution: solver_failed, nonzero exit',
          (receipt or {}).get('status') == 'solver_failed' and rc not in (0, None), (rc, (receipt or {}).get('status')))

# Missing/broken actual helpers fail before any solver work instead of leaving
# an apparently complete provenance receipt with helpers_error.
mod = load(RUNNER, 'runner_r5_broken_judge')
with tempfile.TemporaryDirectory() as td:
    manifest, task, dest = setup(mod, td, patch_judge=False)
    (Path(td) / 'code_judge/evaluate_blocks_v7.py').write_text('import missing_review_helper_1210\n')
    calls = []
    rc, receipt = run_main(mod, manifest, dest, ok_mip, calls=calls)
    solver_calls = [c for c in calls if not isinstance(c, str)
                    and any(str(x).endswith('run_capacity_terminal_cg.py') for x in c[:4])]
    check('unavailable judge helper provenance refuses solver work', rc == 2 and not solver_calls and not dest.exists())

sys.exit(check.finish())
