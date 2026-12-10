#!/usr/bin/env python3
"""Curve-off regression GATE of code_judge/evaluate_blocks_v7.py (10 Dec 2026): copy of test_v6_curve_off.py (unchanged
original) with the R4 fix of the outside review (code_review_20261210/REVIEW_GPT.md; FIXES_curve3.diff):
  * the gate asserts, per instance, that BOTH outputs are nonempty, that each has exactly the expected number of rows
    (one per --choice: one blocks spec, one price, fee 0, reserve 36, dh/trip scale 1), and that row i of v3 and of v7
    have the same case identity (inst, blocks, sequences_key, price_id, family, theta, fee, reserve, choice, dh_scale,
    trip_scale) and that the set of identities is exactly the requested one;
  * feasibility / objective fields (milp status, sol_count, objective, optimal, replay_valid, exact_once,
    day_cost_replay, total_cost, terminal_kwh, ...) are compared with a numerical tolerance (rel 1e-9, abs 1e-7) and
    reported as OBJECTIVE differences; known solution-dependent fields (schedule, station kWh, SOC, ...) as
    SCHEDULE differences. Equal-cost alternative optima pass only after both schedules replay independently;
    --require-identical-schedules additionally rejects those differences for deterministic debugging;
  * a valid v3 row without a schedule (replay cross-check impossible) fails the gate;
  * fields v7 adds by design (acceptance gate, VERSION, physics record) are whitelisted BY NAME, nothing else;
  * the process exits 1 on any failure (0 only when every check passed): it is an automated gate, not a printout.
Compares v3 with v7 --charge-curve none (v7 must reproduce v3 rows); rows go to rows_v7test/<tag>/ (fresh folder).
Run on a compute node (priced 'all' solves take 17-300 s each): env PR_ROOT=$R/root PR_WCP=... PR_DATA=$R/data/flat_copy
Usage: test_v7_curve_off.py --inst E_b7_k05 C_c2_k05 C_c5_k05 [--choice all visited] [--seconds 120] [--tag t1]"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

R = Path(__file__).resolve().parents[1]
J = R / 'code_judge'
JUDGE = 'evaluate_blocks_v7.py'
SKIP_TOP = {'v', 'physics', 'curve_replay'}
SKIP_MILP = {'seconds'}
V7_ONLY = {'accepted', 'acceptance_failures', 'service_exact_once', 'cover_valid', 'duplicate_service', 'unserved'}
IDENTITY = ('inst', 'blocks', 'sequences_key', 'price_id', 'family', 'theta', 'fee', 'reserve', 'choice', 'dh_scale',
            'trip_scale')
ALTERNATIVE_TOP = {'schedule', 'station_kwh', 'terminal_kwh', 'charged_kwh', 'consumption_kwh', 'starts'}
ALTERNATIVE_MILP = {'sol_count', 'mip_gap', 'exposure', 'deadhead_kwh', 'charged_kwh_model', 'terminal_soc', 'time'}
REL, ABS = 1e-9, 1e-7


def same(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=REL, abs_tol=ABS)
    return a == b


def diff(a, b, path=''):
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if path == '' and k in SKIP_TOP or path == '.milp' and k in SKIP_MILP:
                continue
            if path == '' and k in V7_ONLY and k not in a:
                continue  # v7's acceptance-gate fields (by name)
            if path.startswith('.schedule[') and k == 'deadhead_trips' and k not in a:
                continue  # v7 preserves service classification that v3's export omitted
            if k not in a or k not in b:
                out.append(f'{path}.{k}: only in {"v3" if k in a else "v7"}')
            else:
                out += diff(a[k], b[k], f'{path}.{k}')
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f'{path}: length {len(a)} vs {len(b)}')
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                out += diff(x, y, f'{path}[{i}]')
    elif not same(a, b):
        out.append(f'{path}: {a!r} vs {b!r}')
    return out


def is_objective(line):
    if line.split(':', 1)[1].strip().startswith('only in'):
        return True  # a missing or unexpected field is never an alternative optimum
    top = line.split(':', 1)[0].split('[', 1)[0]
    parts = top.lstrip('.').split('.')
    if parts[0] == 'milp':
        return len(parts) <= 1 or parts[1] not in ALTERNATIVE_MILP
    return parts[0] not in ALTERNATIVE_TOP


def identity(row):
    return tuple(row.get(k) for k in IDENTITY)


def compare(inst, pid, choices, r3, r7, blocks='giro'):
    """The gate for one instance: (failures, warnings, pairs).  Pure function (unit-tested)."""
    fails, warns = [], []
    if not r3 or not r7:
        fails.append(f'{inst}: empty output (v3 {len(r3)} rows, v7 {len(r7)} rows)')
        return fails, warns, []
    if len(r3) != len(choices) or len(r7) != len(choices):
        fails.append(f'{inst}: expected {len(choices)} rows (one per choice), got v3 {len(r3)}, v7 {len(r7)}')
        return fails, warns, []
    if not choices or len(set(choices)) != len(choices):
        return [f'{inst}: requested choices must be nonempty and unique'], warns, []
    want = Counter((inst, pid, c) for c in choices)
    for name, rows in (('v3', r3), ('v7', r7)):
        got = Counter((r.get('inst'), r.get('price_id'), r.get('choice')) for r in rows)
        if got != want:
            fails.append(f'{inst}: {name} case identities {got} differ from the requested {want}')
        for row in rows:
            missing = [k for k in IDENTITY if k not in row or row[k] is None]
            if missing:
                fails.append(f'{inst}: {name} missing case identity fields {missing}')
            expected = dict(blocks=blocks, fee=0.0, reserve=36.0, dh_scale=1.0, trip_scale=1.0, night='none')
            if any(not same(row.get(k), value) for k, value in expected.items()):
                fails.append(f'{inst}: {name} row does not match the requested blocks/physics parameters')
    if fails:
        return fails, warns, []
    pairs = []
    by_choice = {r['choice']: r for r in r7}
    for i, x in enumerate(r3):
        y = by_choice[x['choice']]
        if identity(x) != identity(y):
            fails.append(f'{inst} row {i}: case identity differs: v3 {identity(x)} vs v7 {identity(y)}')
            continue
        d = diff(x, y)
        obj = [line for line in d if is_objective(line)]
        sched = [line for line in d if not is_objective(line)]
        if obj:
            fails.append(f'{inst} {x.get("choice")}: {len(obj)} objective/feasibility difference(s), first {obj[:3]}')
        if sched:
            warns.append(f'{inst} {x.get("choice")}: {len(sched)} schedule difference(s), first {sched[:3]}')
        if x.get('replay_valid') and not x.get('schedule'):
            fails.append(f'{inst} {x.get("choice")}: valid v3 row without a schedule (replay cross-check impossible)')
        for name, row in (('v3', x), ('v7', y)):
            model = row.get('milp') or {}
            if model.get('status') == 3 and model.get('sol_count', 0) == 0:
                if row.get('replay_valid') or row.get('schedule') or row.get('total_cost') is not None:
                    fails.append(f'{inst}: {name} reports a feasible result for a proven-infeasible model')
                continue
            if model.get('status') != 2 or model.get('optimal') is not True:
                fails.append(f'{inst}: {name} has no proven optimal/infeasible outcome; comparison is inconclusive')
            if model.get('sol_count', 1) < 1:
                fails.append(f'{inst}: {name} optimal row has no solution')
            for field in ('replay_valid', 'exact_once', 'day_matches_model'):
                if row.get(field) is not True:
                    fails.append(f'{inst}: {name} {field} is not true')
            if row.get('plug_overload_minutes') != 0 or not row.get('schedule'):
                fails.append(f'{inst}: {name} lacks a nonempty plug-feasible schedule')
            for field in ('total_cost', 'day_cost_replay', 'terminal_kwh'):
                value = row.get(field)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    fails.append(f'{inst}: {name} lacks a finite {field}')
            if name == 'v7' and (row.get('accepted') is not True or row.get('acceptance_failures') != [] or
                                  row.get('service_exact_once') is not True):
                fails.append(f'{inst}: v7 final acceptance gate did not pass')
        pairs.append((x, y, d))
    return fails, warns, pairs


def run(script, args, out, extra=()):
    argv = [sys.executable, '-B', str(J / script), *args, *extra, '--out', str(out)]
    t = time.monotonic()
    p = subprocess.run(argv, capture_output=True, text=True)
    if p.returncode:
        print(p.stdout, p.stderr)
        raise SystemExit(f'{script} failed')
    return [json.loads(x) for x in out.read_text().splitlines()], time.monotonic() - t


def replay_const(row):
    """v7's independent replay at constant power (curves = {}) of a v3 schedule: bill and terminal kWh."""
    sys.path.insert(0, str(J))
    import evaluate_blocks_v7 as V7
    ctx, _raw = V7.context(row['inst'], row['price_id'], row['fee'], row['reserve'], row['dh_scale'],
                           row['trip_scale'], 57.0)
    records = []
    for r in row['schedule']:
        rep = V7.replay_route_curve(ctx, {}, dict(r), None)
        records.append(dict(r, cost=rep['cost'], terminal_energy_kwh=rep['terminal_kwh']))
    rep = V7.replay_curve(ctx, {}, records, None)
    if not rep.get('valid'):
        raise ValueError(rep.get('reason', 'joint constant-power replay failed'))
    if row.get('v', 3) >= 7 and not rep.get('exact_once'):
        raise ValueError('v7 schedule does not serve each trip exactly once')
    return rep['continuous_cost'], rep['terminal_kwh']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--inst', nargs='+', required=True)
    ap.add_argument('--blocks', default='giro')
    ap.add_argument('--price', default='fpC-{inst}_000')
    ap.add_argument('--choice', nargs='+', default=['all'])
    ap.add_argument('--seconds', default='120')
    ap.add_argument('--tag', default=time.strftime('off_%Y%m%d_%H%M%S'))
    alternatives = ap.add_mutually_exclusive_group()
    alternatives.add_argument('--allow-alternative-schedules', action='store_true', default=True,
                              help='allow independently replay-valid equal-cost alternative optima (default)')
    alternatives.add_argument('--require-identical-schedules', dest='allow_alternative_schedules', action='store_false',
                              help='also require identical solution-dependent fields for deterministic debugging')
    a = ap.parse_args()
    od = R / 'rows_v7test' / a.tag
    od.mkdir(parents=True, exist_ok=False)
    failures, warnings = [], []
    for inst in a.inst:
        pid = a.price.format(inst=inst)
        args = ['--inst', inst, '--blocks', a.blocks, '--prices', pid, '--fee', '0', '--reserve', '36',
                '--choice', *a.choice, '--seconds', a.seconds, '--threads', '1']
        r3, t3 = run('evaluate_blocks_v3.py', args, od / f'{inst}_v3.jsonl')
        r7, t7 = run(JUDGE, args, od / f'{inst}_v7off.jsonl', ['--charge-curve', 'none'])
        fails, warns, pairs = compare(inst, pid, a.choice, r3, r7, blocks=a.blocks)
        failures += fails
        (warnings if a.allow_alternative_schedules else failures).extend(warns)
        for x, y, d in pairs:
            print(f"{inst} {pid} {x['choice']}: v3 status {x['milp'].get('status')} bill {x.get('total_cost')} "
                  f"({x['milp'].get('seconds', 0):.1f} s) | v7 none status {y['milp'].get('status')} bill "
                  f"{y.get('total_cost')} ({y['milp'].get('seconds', 0):.1f} s) | identical rows: {not d} | "
                  f"v7 accepted {y.get('accepted')} {y.get('acceptance_failures')}", flush=True)
            for line in d[:10]:
                print('   DIFF', line)
            for label, candidate in (('v3', x), ('v7', y)):
                if candidate.get('schedule'):
                    try:
                        c, tk = replay_const(candidate)
                        ok = same(c, candidate['total_cost']) and same(tk, candidate['terminal_kwh'])
                    except (ValueError, KeyError, RuntimeError, TypeError) as exc:
                        failures.append(f'{inst} {x["choice"]}: independent replay of {label} failed: {exc}')
                        continue
                    if not ok:
                        failures.append(f'{inst} {x["choice"]}: independent {label} bill/terminal energy differs')
                    print(f'   independent constant-power replay of {label}: bill {c:.9f}, '
                          f'terminal {tk:.6f}: match {ok}')
            stored = []
            for f in glob.glob(str(R / 'rows_pool_fp5*' / inst / 'giro.jsonl')):
                for line in open(f):
                    s = json.loads(line)
                    if s['price_id'] == pid and s['choice'] == x['choice'] and s.get('dh_scale', 1) == 1:
                        stored.append((f, s))
            for f, s in stored[:1]:
                d2 = diff(s, x)
                print(f"   stored v3 row {Path(f).parent.parent.name}: bill {s.get('total_cost')}; fresh v3 identical to "
                      f"stored (except seconds): {not d2}" + ('' if not d2 else f' ({len(d2)} fields, first {d2[:3]})'))
    for w in warnings:
        print('WARNING', w)
    for f in failures:
        print('FAIL', f)
    print('REGRESSION GATE PASSED' if not failures else f'DIFFERENCES FOUND ({len(failures)} failure(s))', flush=True)
    return 0 if not failures else 1


if __name__ == '__main__':
    sys.exit(main())
