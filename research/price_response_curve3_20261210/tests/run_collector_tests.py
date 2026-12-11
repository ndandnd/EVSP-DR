"""Run the collector's synthetic regressions and save hashed logs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
a.out.mkdir(parents=True,exist_ok=False)
tests=Path(__file__).resolve().parent
names=['test_repair_trip_sequences.py','test_cost_plan_v7.py','test_collect_plans_v7.py',
       'test_collector_joint_physics.py']
results=[]
for name in names:
    tick=time.monotonic()
    run=subprocess.run([sys.executable,'-B',str(tests/name)],capture_output=True,text=True,
                       env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
    log=a.out/(name+'.log');log.write_text(run.stdout+run.stderr)
    results.append(dict(test=name,passed=run.returncode==0,exit_code=run.returncode,
                        seconds=time.monotonic()-tick,log=str(log),
                        log_sha256=hashlib.sha256(log.read_bytes()).hexdigest()))
    print(name,'PASS' if run.returncode==0 else 'FAIL',flush=True)
report=dict(all_passed=all(x['passed'] for x in results),tests=results,python=sys.version)
(a.out/'results.json').write_text(json.dumps(report,indent=2)+'\n')
raise SystemExit(0 if report['all_passed'] else 1)
