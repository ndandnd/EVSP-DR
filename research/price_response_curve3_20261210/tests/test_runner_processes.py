"""Real solver/validator child timeout and SIGTERM cleanup; no Slurm or license."""
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import Check, load, pool_kept, setup

RUNNER = Path(sys.argv[1]).resolve()
check = Check('runner child processes')
POOL = b'{"partial": 1}\n'
for phase in ('solver', 'validation'):
    for mode in ('wall', 'signal'):
        mod = load(RUNNER, 'runner_process_' + phase + '_' + mode)
        with tempfile.TemporaryDirectory() as td:
            manifest, task, dest = setup(mod, td, patch_tree=False,
                                        task_extra={'runner_wall_seconds': .3 if mode == 'wall' else None})
            code = '''import json, os, signal, sys, time
from pathlib import Path
out = Path(sys.argv[sys.argv.index('--out') + 1])
out.mkdir(parents=True)
(out / 'columns.jsonl').write_bytes(b'{"partial": 1}\\n')
(out.parent / 'solver.pid').write_text(str(os.getpid()))
'''
            interrupt = ('os.kill(os.getppid(), signal.SIGTERM)\n' if mode == 'signal' else '')
            interrupt += 'time.sleep(.5)\nraise SystemExit(23)\n'
            if phase == 'solver':
                code += interrupt
            else:
                code += "(out / 'summary.json').write_text(json.dumps({'selection_state': 'selected'}))\n"
                code += "(out / 'selected_routes.json').write_text('[{\"trips\": [1]}]')\n"
                validator = '''import os, signal, sys, time
from pathlib import Path
out = Path(sys.argv[sys.argv.index('--out') + 1])
(out.parent.parent / 'validator.pid').write_text(str(os.getpid()))
'''
                (Path(td) / 'code/validator.py').write_text(validator + interrupt)
            (Path(td) / 'solver/run_capacity_terminal_cg.py').write_text(code)
            doc = json.loads(manifest.read_text())
            if hasattr(mod, 'tree_digest'):
                doc['solver_tree_sha256'] = mod.tree_digest(Path(td) / 'solver')
            manifest.write_text(json.dumps(doc))

            def reject_unhandled(signum, frame):
                raise RuntimeError('unhandled SIGTERM')

            old = signal.signal(signal.SIGTERM, reject_unhandled)
            try:
                with patch.dict(os.environ, {'SLURM_JOB_ID': 't', 'SLURM_RESTART_COUNT': '0'}):
                    try:
                        rc = mod.main(SimpleNamespace(manifest=str(manifest), index=0))
                    except Exception as exc:
                        rc = type(exc).__name__
            finally:
                signal.signal(signal.SIGTERM, old)
            rec_path = dest / 'receipt.json'
            receipt = json.loads(rec_path.read_text()) if rec_path.is_file() else {}
            label = f'{phase} {mode}'
            check(f'{label}: real subprocess yields timeout receipt and exit124',
                  rc == 124 and receipt.get('status') == 'timeout', (rc, receipt.get('status')))
            check(f'{label}: receipt identifies interrupted phase', receipt.get('timeout', {}).get('phase') == phase)
            check(f'{label}: interrupted pool is retained byte-for-byte',
                  pool_kept(dest, hashlib.sha256(POOL).hexdigest()))
            check(f'{label}: no done marker on interrupted run', not (dest / 'done').exists())
            for child in ('solver', 'validator') if phase == 'validation' else ('solver',):
                pid_file = dest / f'{child}.pid'
                alive = False
                if pid_file.is_file():
                    try:
                        os.kill(int(pid_file.read_text()), 0)
                        alive = True
                    except ProcessLookupError:
                        pass
                check(f'{label}: {child} exited and was reaped', pid_file.is_file() and not alive)

sys.exit(check.finish())
