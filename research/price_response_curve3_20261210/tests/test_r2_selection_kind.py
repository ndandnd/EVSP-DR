"""R2 of the outside review: a selection is compared with the summary block of the algorithm that produced it
(--selection-kind mip | dive), physical validity is recorded independently, absent incumbents are explicit, and the
exit code separates rejection (3) from a validator error (4).  Physical/input helpers are mocked successful.
Usage: python -B test_r2_selection_kind.py VALIDATOR.py   (FAIL on validate_selection_curve.py, PASS on curve3)"""
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import Check  # noqa: E402
from validator_env import call_validate, namespace, route, write_case  # noqa: E402

SRC = Path(sys.argv[1]).resolve()
check = Check(f'R2 selection kind on {SRC.name}')
ROUTES = [route([1]), route([2])]  # fleet 2, grid cost 2 (each route 100001 - 100000)
MIP_OTHER = dict(status=2, fleet=1, cost=0.5)  # the pool MIP found something else
DIVE_SAME = dict(state='integral', buses=2, charging_cost=2.0)

with tempfile.TemporaryDirectory() as td:
    ns = namespace(SRC)
    sp, rp, _ = write_case(td, ROUTES, charging_stage=MIP_OTHER, dive=DIVE_SAME)
    r = call_validate(ns, sp, rp, 'dive')
    check('dive matching summary[dive] but not the pool MIP is validated', r.get('validated') is True, r.get('reason'))
    check('dive: physical_valid recorded True', r.get('physical_valid') is True, r)

    r = call_validate(ns, sp, rp, 'mip')
    check('mip differing from summary[charging_stage] is rejected', r.get('validated') is False and
          r.get('raised') == 'Rejected', (r.get('raised'), r.get('reason')))
    check('mip identity failure keeps physical_valid True (independent of the algorithm)',
          r.get('physical_valid') is True, r)
    check('mip identity failure names the compared block', "charging_stage" in str(r.get('reason')), r.get('reason'))

    sp, rp, _ = write_case(td, ROUTES, charging_stage=dict(status=9, fleet=None, cost=None), dive=DIVE_SAME)
    r = call_validate(ns, sp, rp, 'mip')
    check('absent MIP incumbent: explicit rejection, not a TypeError/KeyError',
          r.get('raised') == 'Rejected' and 'no incumbent' in str(r.get('reason')), (r.get('raised'), r.get('reason')))

    sp, rp, _ = write_case(td, ROUTES, charging_stage=dict(status=2, fleet=2, cost=2.0), dive=dict(state='fractional'))
    r = call_validate(ns, sp, rp, 'dive')
    check('non-integral dive block: explicit rejection', r.get('raised') == 'Rejected' and 'no incumbent' in
          str(r.get('reason')), (r.get('raised'), r.get('reason')))
    r = call_validate(ns, sp, rp, 'mip')
    check('mip matching summary[charging_stage] is validated', r.get('validated') is True, r.get('reason'))

    # Matching numeric fields cannot authenticate a stale/nonintegral dive incumbent.
    sp, rp, _ = write_case(td, ROUTES, charging_stage=dict(status=2, fleet=2, cost=2.0),
                           dive=dict(state='fractional', buses=2, charging_cost=2.0))
    r = call_validate(ns, sp, rp, 'dive')
    check('dive with matching numbers but non-integral state is rejected',
          r.get('raised') == 'Rejected' and r.get('physical_valid') is True, r)

    # main(): exit codes 0 validated / 3 rejected / 4 validator error
    def run_main(ns, sp, rp, kind):
        out = Path(td) / f'ver_{kind}.json'
        argv = ['validator', '--summary', str(sp), '--selected', str(rp), '--out', str(out), '--arm', 'baseline',
                '--start-fee', '0', '--soc-step', '7.5', '--soc-node-step', '2.5', '--reserve-kwh', '36']
        if '--selection-kind' in SRC.read_text():
            argv += ['--selection-kind', kind]
        if "p.add_argument('--charge-curve'" in SRC.read_text():
            argv += ['--charge-curve', 'giro']
        code = None
        with patch.object(sys, 'argv', argv), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            try:
                ns['main']()
            except SystemExit as exc:
                code = exc.code
        ver = json.loads(out.read_text()) if out.is_file() else {}
        return code, ver

    code, ver = run_main(ns, sp, rp, 'mip')
    check('main: validated -> exit 0', code == 0 and ver.get('validated') is True, (code, ver.get('reason')))
    code, ver = run_main(ns, sp, rp, 'dive')
    check('main: rejected -> exit 3, outcome rejected', code == 3 and ver.get('outcome') == 'rejected', (code, ver))

    def boom(*a, **kw):
        raise RuntimeError('replay helper crashed')
    ns_crash = namespace(SRC, realize=boom)
    code, ver = run_main(ns_crash, sp, rp, 'mip')
    check('main: validator crash -> exit 4, outcome error (not a rejection)', code == 4 and ver.get('outcome') == 'error',
          (code, ver.get('outcome'), ver.get('reason')))

sys.exit(check.finish())
