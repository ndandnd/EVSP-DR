"""Validator contract regression gate; mocks physics only to isolate acceptance decisions.

Usage: python3 -B test_validator_fail_closed.py VALIDATOR.py
The legacy validator must fail; curve3 must pass. Real replay is exercised separately.
"""
import copy
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runner_env import Check
from validator_env import call_validate, namespace, route, write_case

SOURCE = Path(sys.argv[1]).resolve()
check = Check(f'fail-closed validator on {SOURCE.name}')
BASE = [route([1]), route([2])]
MATCH = dict(charging_stage=dict(status=2, fleet=2, cost=2),
             dive=dict(state='integral', buses=2, charging_cost=2))

with tempfile.TemporaryDirectory() as td:
    ns = namespace(SOURCE)

    def run(routes=BASE, mutate=None, curve='giro', kind='mip'):
        sp, rp, summary = write_case(td, copy.deepcopy(routes), **MATCH)
        if mutate:
            mutate(summary)
            sp.write_text(json.dumps(summary))
        return call_validate(ns, sp, rp, kind, curve=curve)

    check('control accepted', run().get('validated') is True)
    constant = run(mutate=lambda s: s['physics'].pop('charge_curve'), curve='none')
    check('explicit constant-power control accepted', constant.get('validated') is True, constant)
    for request, stored in [('none', 'test-curve'), ('giro', None)]:
        result = run(mutate=lambda s: s['physics'].update(charge_curve=stored), curve=request)
        check(f'curve treatment mismatch rejected ({request})', result.get('raised') == 'Rejected', result)
    result = run(curve=None)
    check('omitted curve mode rejected', result.get('raised') == 'Rejected', result)

    mutations = {
        'missing stop fields': lambda r: r[0].update(charging_stops={}),
        'nonfinite charging energy': lambda r: r[0].update(charging_stops=dict(
            stations=['2190L_0'], cst=[100], cet=[101], kwh=[float('nan')])),
        'negative session duration': lambda r: r[0].update(charging_stops=dict(
            stations=['2190L_0'], cst=[101], cet=[100], kwh=[4])),
        'positive zero-duration energy': lambda r: r[0].update(charging_stops=dict(
            stations=['2190L_0'], cst=[100], cet=[100], kwh=[4])),
        'nonfinite route cost': lambda r: r[0].update(cost=float('inf')),
        'unknown trip': lambda r: r[0].update(trips=[999]),
        'repeated route trip': lambda r: r[0].update(trips=[1, 1]),
        'invalid deadhead marker': lambda r: r[0].update(deadhead_trips=[999]),
        'malformed occupancy': lambda r: r[0].update(capacity_occupancy=[['2190L', 100]]),
    }
    for name, mutate in mutations.items():
        selected = copy.deepcopy(BASE)
        mutate(selected)
        result = run(selected)
        check(name + ' is a scientific rejection, not a crash', result.get('raised') == 'Rejected'
              and result.get('validated') is False, result)

    duplicate = run([route([1]), route([1, 2])])
    check('cover-feasible duplicate service rejected explicitly', duplicate.get('raised') == 'Rejected'
          and duplicate.get('cover_feasible') is True and duplicate.get('exact_once') is False
          and duplicate.get('duplicate_service') == 1 and duplicate.get('publication_eligible') is False, duplicate)
    deadhead = run([route([1], deadhead_trips=[1]), route([2])])
    check('physical traversal cannot replace passenger service', deadhead.get('raised') == 'Rejected'
          and deadhead.get('cover_valid') is True and deadhead.get('service_cover_valid') is False
          and deadhead.get('unserved') == [1], deadhead)
    nonfinite = run(mutate=lambda s: s['charging_stage'].update(cost=float('nan')))
    check('nonfinite summary cost rejected with physical validity retained',
          nonfinite.get('raised') == 'Rejected' and nonfinite.get('physical_valid') is True, nonfinite)
    check('nonfinite rejection receipt is strict-JSON serializable',
          bool(json.dumps(nonfinite, allow_nan=False)))

sys.exit(check.finish())
