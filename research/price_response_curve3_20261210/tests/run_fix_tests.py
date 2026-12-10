"""Run each review regression against its old and fixed implementation.

The old files are explicit read-only inputs; no production file is rewritten.
Reports include complete logs so an import failure cannot masquerade as evidence.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--old-code', type=Path, required=True)
    p.add_argument('--old-judge', type=Path, required=True)
    p.add_argument('--old-girowin', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    tests = Path(__file__).resolve().parent
    release = tests.parent
    code, judge = release/'code', release/'code_judge'
    cases = [
        ('r1', 'test_r1_runner_receipt.py', [a.old_code/'run_gen_curve2.py'], [code/'run_gen_curve3.py']),
        ('r2', 'test_r2_selection_kind.py', [a.old_code/'validate_selection_curve.py'], [code/'validate_selection_curve3.py']),
        ('r3', 'test_r3_giro_copies.py', [a.old_girowin], [release/'solver_src_curve3_20261210']),
        ('r4', 'test_r4_curve_off_gate.py', [a.old_code/'test_v6_curve_off.py'], [code/'test_v7_curve_off.py']),
        ('r5', 'test_r5_tree_digest.py', [a.old_code/'run_gen_curve2.py'], [code/'run_gen_curve3.py']),
        ('r6', 'test_r6_canonical_schedule.py', [a.old_judge/'evaluate_blocks_v6.py', a.old_code/'validate_selection_curve.py'], [judge/'evaluate_blocks_v7.py', code/'validate_selection_curve3.py']),
        ('r7', 'test_r7_resume_guard.py', [a.old_code/'run_gen_curve2.py'], [code/'run_gen_curve3.py']),
    ]
    a.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONHASHSEED='0')
    results = []
    for key, script, old_args, new_args in cases:
        for version, args in [('old',old_args), ('fixed',new_args)]:
            command = [sys.executable,'-B',str(tests/script),*[str(x.resolve()) for x in args]]
            tick = time.monotonic()
            run = subprocess.run(command,capture_output=True,text=True,env=env)
            log = a.output/f'{key}_{version}.log'
            log.write_text(run.stdout+run.stderr)
            # Missing dependencies are deliberately injected by the provenance tests.
            # A completed test summary distinguishes those cases from test startup failure.
            completed = 'checks passed' in run.stdout
            infrastructure_error = not completed and any(
                s in run.stderr for s in ('ModuleNotFoundError:', 'ImportError:', 'No such file or directory'))
            expected = (run.returncode == 0 if version == 'fixed' else run.returncode != 0) and not infrastructure_error
            row = dict(finding=key,version=version,exit_code=run.returncode,expected=expected,
                       infrastructure_error=infrastructure_error,seconds=time.monotonic()-tick,
                       command=command,log=str(log),log_sha256=hashlib.sha256(log.read_bytes()).hexdigest())
            results.append(row)
            print(f'{key} {version}: exit={run.returncode} expected={expected}',flush=True)
    positive = [
        ('runner_controls', 'test_runner_controls.py', [code/'run_gen_curve3.py']),
        ('runner_processes', 'test_runner_processes.py', [code/'run_gen_curve3.py']),
        ('validator_fail_closed', 'test_validator_fail_closed.py', [code/'validate_selection_curve3.py']),
        ('validator_real_replay', 'test_validator_real_replay.py', [code/'validate_selection_curve3.py',
                                                               release/'solver_src_curve3_20261210']),
        ('judge_physics', 'test_v7_judge_physics.py', [judge/'evaluate_blocks_v7.py']),
    ]
    for key, script, args in positive:
        command = [sys.executable, '-B', str(tests/script), *[str(x.resolve()) for x in args]]
        tick = time.monotonic()
        run = subprocess.run(command, capture_output=True, text=True, env=env)
        log = a.output/f'{key}.log'
        log.write_text(run.stdout+run.stderr)
        results.append(dict(finding=key, version='fixed', exit_code=run.returncode,
                            expected=run.returncode == 0, seconds=time.monotonic()-tick,
                            command=command, log=str(log),
                            log_sha256=hashlib.sha256(log.read_bytes()).hexdigest()))
        print(f'{key}: exit={run.returncode}', flush=True)
    syntax = []
    for f in sorted(release.rglob('*.py')):
        ast.parse(f.read_text(),filename=str(f));syntax.append(str(f.relative_to(release)))
    report = dict(all_expectations_met=all(r['expected'] for r in results),tests=results,
                  parsed_python_files=len(syntax),python=sys.version)
    (a.output/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    return 0 if report['all_expectations_met'] else 1


if __name__=='__main__':
    raise SystemExit(main())
