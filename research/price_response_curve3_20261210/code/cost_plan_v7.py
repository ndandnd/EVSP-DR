"""Serial v7 costing of one fixed plan, with authenticated per-price receipts.

Only complete, hash-authenticated scientific results are reused. Failed or
interrupted attempts remain intact. Accepted incumbents are useful feasible
costs; only native MILP optimal=True denotes a fixed-sequence optimum, within
native tolerances. Neither establishes global routing optimality.
"""
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

SCHEMA = 'cost-plan-v7-cell-v1'
KW = [371.5, 357., 342.5, 328., 313.5, 299., 284.5, 270., 150., 120.]
KW3127 = KW[:7] + [271.] + KW[8:]
REUSABLE = {'accepted', 'infeasible'}

_ACTIVE_JUDGES = {}
_JUDGES_LOCK = threading.RLock()
_SHUTTING_DOWN = threading.Event()


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def terminate_active_judges():
    """Stop current judge process groups and prevent further launches.

    Safe for the collector's main-thread SIGTERM/SIGINT handler. Each owning
    worker reaps its process and writes a terminal receipt before returning.
    This is a permanent shutdown latch for this imported worker module.
    """
    _SHUTTING_DOWN.set()
    with _JUDGES_LOCK:
        active = list(_ACTIVE_JUDGES.values())
        for proc in active:
            _kill_group(proc)
    return [proc.pid for proc in active]


def _run_judge(argv, env, log, wall_seconds):
    with _JUDGES_LOCK:
        if _SHUTTING_DOWN.is_set():
            raise Interrupted()
        proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        _ACTIVE_JUDGES[proc.pid] = proc
        # A signal can arrive while Popen is creating its new process.
        if _SHUTTING_DOWN.is_set():
            _kill_group(proc)
    try:
        code = proc.wait(timeout=wall_seconds)
        if _SHUTTING_DOWN.is_set():
            raise Interrupted()
        return code
    finally:
        if proc.poll() is None:
            _kill_group(proc)
            proc.wait()
        with _JUDGES_LOCK:
            _ACTIVE_JUDGES.pop(proc.pid, None)


class Interrupted(Exception):
    pass


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def atomic_text(path, text):
    path = Path(path)
    tmp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex + '.tmp')
    with tmp.open('w') as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value):
    atomic_text(path, json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def read_json(path):
    def nonfinite(value):
        raise ValueError(f'non-finite JSON number {value}')
    return json.loads(Path(path).read_text(), parse_constant=nonfinite)


def finite(value):
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def named(value, what):
    require(isinstance(value, str) and value not in {'', '.', '..'} and Path(value).name == value
            and '/' not in value and '\\' not in value, f'invalid {what}')
    return value


def _runner():
    path = Path(__file__).with_name('run_gen_curve3.py')
    spec = importlib.util.spec_from_file_location('cost_plan_private_runner_' + uuid.uuid4().hex, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def authenticate_sources(provenance, judge, env):
    require(Path(provenance['judge']).resolve() == judge, 'provenance judge path mismatch')
    require(sha(judge) == provenance['judge_sha256'], 'judge source changed')
    require(provenance.get('judge_version') == 7, 'judge provenance is not v7')
    require(provenance.get('python') == sys.version.split()[0], 'judge provenance Python version mismatch')
    helpers = provenance.get('helpers')
    require(isinstance(helpers, dict) and bool(helpers), 'judge helper provenance is empty')
    for name, record in helpers.items():
        require(sha(record['path']) == record['sha256'], f'judge helper source changed: {name}')
    for key in ('PR_ROOT', 'PR_DATA', 'PR_WCP'):
        require(Path(provenance['env'][key]).resolve() == Path(env[key]).resolve(), f'provenance {key} mismatch')
    # Strip capture timestamps and unrelated metadata from the stable identity.
    return {'judge': str(judge), 'judge_sha256': provenance['judge_sha256'],
            'judge_version': 7, 'helpers': helpers, 'python': provenance.get('python'),
            'env': {key: str(Path(env[key]).resolve()) for key in ('PR_ROOT', 'PR_DATA', 'PR_WCP')}}


def source_snapshot(judge, env, supplied):
    judge = Path(judge).resolve()
    if supplied is None:
        runner = _runner()
        runner.JUDGE = judge
        runner.SOLVER = Path(env.get('PR_SOLVER', runner.SOLVER))
        runner.JUDGE_ENV = {key: env[key] for key in ('PR_ROOT', 'PR_DATA', 'PR_WCP')}
        runner.JUDGE_ENV['PYTHONNOUSERSITE'] = '1'
        try:
            supplied = runner.judge_fingerprint()
        except runner.Refused as exc:
            raise ValueError(f'judge provenance probe failed: {exc}') from exc
    return authenticate_sources(supplied, judge, env)


def physics(mode, wait):
    out = dict(charge_curve=mode, max_trip2trip=float(wait), battery_kwh=240., depot_kw=60., start_full=True)
    if mode == 'none':
        out['terminal_kw'] = 240.
    else:
        out.update(terminal_kw='GIRO curve', curve_kw=KW, curve_kw_3127L=KW3127,
                   curve_semantics='STEP: band (10(k-1),10k] % at P_k; session minutes = F(s1) - F(s0)')
    return out


def validate_row(row, fingerprint):
    """Return scientific status/proof class only after identity and physics checks."""
    require(isinstance(row, dict), 'row is not an object')
    case = fingerprint['case']
    expected = dict(v=7, inst=case['inst'], blocks=case['plan_path'], source=case['plan_path'],
                    source_sha256=case['plan_sha256'], sequences_key=case['sequences_key'], buses=case['buses'],
                    price_id=case['price_id'], prices_sha256=case['price_sha256'], choice='all',
                    fee=0., reserve=36., dh_scale=1., trip_scale=1., night='none')
    for key, value in expected.items():
        require(row.get(key) == value and not (isinstance(value, (int, float)) and isinstance(row.get(key), bool)),
                f'row identity mismatch: {key}')
    require(isinstance(row.get('physics'), dict), 'row lacks physics')
    for key, value in fingerprint['physics'].items():
        actual = row['physics'].get(key)
        require((actual is value) if isinstance(value, bool) else actual == value, f'row physics mismatch: {key}')
    require(isinstance(row.get('accepted'), bool), 'row lacks explicit accepted boolean')
    info = row.get('milp')
    require(isinstance(info, dict), 'row lacks native MILP report')
    require(isinstance(info.get('optimal'), bool), 'MILP optimal flag missing')
    require(type(info.get('status')) is int and type(info.get('sol_count')) is int and info['sol_count'] >= 0,
            'MILP status/incumbent count malformed')
    require(info['optimal'] == (info['status'] == 2), 'native status and optimal flag disagree')
    if info.get('error') or info.get('extraction_error'):
        raise ValueError('judge reports solver/extraction error')
    if row['accepted'] is False:
        if info.get('status') == 3 and info.get('sol_count') == 0:
            return 'infeasible', 'fixed_sequence_infeasible'
        if info.get('sol_count') == 0:
            return 'no_incumbent', None
        return 'rejected', None
    # Do not trust accepted=True on its own, including in a cached raw row.
    require(row.get('replay_valid') is True, 'accepted row fails replay')
    require(row.get('exact_once') is True and row.get('service_exact_once') is True,
            'accepted row is not exactly-once passenger service')
    require(type(row.get('plug_overload_minutes')) is int and row['plug_overload_minutes'] == 0,
            'accepted row has missing/nonzero plug overload')
    require(row.get('day_matches_model') is True, 'accepted row lacks bill agreement')
    require(row.get('acceptance_failures') == [], 'accepted row carries acceptance failures')
    costs = [row.get('total_cost'), row.get('day_cost_replay'), info.get('day_cost'), info.get('objective')]
    require(all(finite(x) for x in costs), 'accepted row has missing/non-finite costs')
    require(all(math.isclose(costs[0], x, abs_tol=1e-4, rel_tol=1e-9) for x in costs[1:]),
            'accepted cost fields disagree')
    require(type(info.get('sol_count')) is int and info['sol_count'] > 0, 'accepted row lacks MILP incumbent')
    schedule = row.get('schedule')
    require(isinstance(schedule, list) and len(schedule) == case['buses'], 'accepted row lacks complete schedule')
    require(sorted(tuple(r['trips']) for r in schedule) == [tuple(x) for x in case['sequences']],
            'accepted schedule changes fixed trip sequences')
    if info['optimal']:
        require(info.get('status') == 2, 'optimal flag conflicts with native status')
        require(finite(info.get('bound')) and finite(info.get('mip_gap')) and 0 <= info['mip_gap'] <= 1.0001e-6,
                'optimal row lacks consistent native bound/gap')
        require(info['bound'] <= info['objective'] + 1e-4, 'native bound exceeds incumbent')
        require(abs(info['objective'] - info['bound']) <= max(1e-4, abs(info['objective']) * 1.0001e-6),
                'native optimal bound contradicts reported gap')
        return 'accepted', 'fixed_sequence_optimum'
    require(info.get('status') != 2, 'native optimal status conflicts with optimal flag')
    return 'accepted', 'accepted_milp_incumbent'


def load_one_row(path):
    raw = Path(path).read_bytes()
    require(raw.endswith(b'\n'), 'raw rows are truncated or lack terminating newline')
    lines = raw.splitlines()
    require(len(lines) == 1 and bool(lines[0].strip()), f'expected exactly one judge row, got {len(lines)}')
    return read_json(path)


def cached_cell(cell, fp):
    for attempt in sorted(cell.glob('attempt_*'), reverse=True):
        try:
            receipt = read_json(attempt / 'receipt.json')
            complete = read_json(attempt / 'complete.json')
            require(complete['receipt_sha256'] == sha(attempt / 'receipt.json'), 'receipt checksum changed')
            require(receipt.get('fingerprint_sha256') == identity(fp) and receipt.get('fingerprint') == fp,
                    'stale cell fingerprint')
            require(receipt.get('status') in REUSABLE and receipt.get('returncode') == 0, 'cell is not reusable')
            require(receipt['raw_sha256'] == sha(attempt / 'raw_rows.jsonl'), 'raw row checksum changed')
            row = load_one_row(attempt / 'raw_rows.jsonl')
            status, proof = validate_row(row, fp)
            require(status == receipt['status'] and proof == receipt.get('solution_class'), 'receipt disagrees with row')
            return dict(receipt, reused=True), row
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            continue
    return None


def run_cell(cell, fp, command, env, wall_seconds, check_inputs):
    attempt = cell / f'attempt_{time.time_ns()}_{uuid.uuid4().hex[:8]}'
    attempt.mkdir(parents=True)
    raw = attempt / 'raw_rows.jsonl'
    argv = command + ['--out', str(raw)]
    receipt = dict(schema=SCHEMA, status='running', fingerprint=fp, fingerprint_sha256=identity(fp),
                   attempt=str(attempt), argv=argv, started_unix=time.time(), reused=False)
    atomic_json(attempt / 'receipt.json', receipt)
    row, stopped = None, False
    try:
        check_inputs()
        with (attempt / 'stdout.log').open('w') as log:
            returncode = _run_judge(argv, env, log, wall_seconds)
        receipt['returncode'] = returncode
        check_inputs()
        if returncode:
            receipt.update(status='process_failed', reason=f'judge exited {returncode}')
        elif not raw.is_file() or not raw.stat().st_size:
            receipt.update(status='missing', reason='judge produced no row')
        else:
            row = load_one_row(raw)
            receipt['status'], receipt['solution_class'] = validate_row(row, fp)
            if receipt['status'] != 'accepted':
                receipt['reason'] = row.get('replay_reason') or ', '.join(row.get('acceptance_failures') or []) or receipt['status']
    except subprocess.TimeoutExpired:
        receipt.update(status='timeout', returncode=None, reason='judge process wall limit', wall_seconds=wall_seconds)
    except Interrupted:
        receipt.update(status='timeout', returncode=None, reason='shutdown interrupted judge process')
        stopped = True
    except (OSError, ValueError, KeyError, TypeError) as exc:
        receipt.update(status='invalid', reason=f'{type(exc).__name__}: {exc}')
    receipt['ended_unix'] = time.time()
    receipt['raw_sha256'] = sha(raw) if raw.is_file() else None
    atomic_json(attempt / 'receipt.json', receipt)
    if receipt.get('status') in REUSABLE and receipt.get('returncode') == 0:
        atomic_json(attempt / 'complete.json', {'receipt_sha256': sha(attempt / 'receipt.json')})
    return receipt, row, stopped


@contextmanager
def exclusive(out):
    with (out / '.cost_plan.lock').open('a') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def cost_plan(*, judge, inst, plan_path, prices, out_dir, env, charge_curve='giro', max_trip2trip=57,
              seconds=300, threads=1, judge_provenance=None, wall_seconds=None):
    """Cost each requested price serially. Return and atomically save summary.json.

    Default wall cap is MILP seconds +120 for model construction/replay; pass an
    explicit wall_seconds for a measured larger overhead. Source authentication
    and final durable writes are outside that subprocess wall cap. A complete
    15-cell accepted grid is required for comparison_ready, independently of
    whether every cell attained native fixed-sequence MILP optimality.
    """
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    with exclusive(out):
        return _cost_plan(judge, inst, plan_path, prices, out, env, charge_curve, max_trip2trip,
                          seconds, threads, judge_provenance, wall_seconds)


def _cost_plan(judge, inst, plan_path, prices, out, env, mode, wait, seconds, threads, supplied, wall):
    summary = dict(schema='cost-plan-v7-summary-v1', status='running', inst=inst, cells=[],
                   complete_accepted=False, complete_optimal=False, comparison_ready=False, technical_failure=False,
                   consistency_failure=False, global_optimality_claim=False,
                   proof_scope='Fixed input trip sequences and charging MILP only; native solver tolerances apply.')
    accepted = []

    def save():
        joined = [] if summary.get('consistency_failure') else accepted
        atomic_text(out / 'accepted_rows.jsonl', ''.join(json.dumps(r, sort_keys=True, allow_nan=False) + '\n' for r in joined))
        summary['accepted_rows_path'] = str(out / 'accepted_rows.jsonl')
        summary['accepted_rows_sha256'] = sha(out / 'accepted_rows.jsonl')
        summary['status_counts'] = dict(Counter(c['status'] for c in summary['cells']))
        atomic_json(out / 'summary.json', summary)

    save()
    old_handler = None
    try:
        named(inst, 'instance')
        require(mode in {'giro', 'none'}, 'charge_curve must be giro or none')
        require(finite(wait) and wait > 0 and finite(seconds) and seconds > 0, 'invalid waiting/time limit')
        require(type(threads) is int and threads > 0, 'threads must be a positive integer')
        wall = seconds + 120 if wall is None else wall
        require(finite(wall) and wall > 0, 'wall_seconds must be positive')
        require(isinstance(prices, list) and bool(prices), 'prices must be a nonempty ordered list')
        ids = [named(p['id'], 'price id') for p in prices]
        require(len(set(ids)) == len(ids), 'duplicate requested price ids')
        require(all(isinstance(p.get('sha256'), str) and len(p['sha256']) == 64 for p in prices), 'missing price SHA256')
        process_env = dict(os.environ)
        process_env.update(env)
        process_env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
        process_env.pop('PYTHONPATH', None)
        for key in ('PR_ROOT', 'PR_DATA', 'PR_WCP'):
            require(key in env, f'explicit {key} is required')
        judge, plan = Path(judge).resolve(), Path(plan_path).resolve()
        root, data = Path(env['PR_ROOT']).resolve(), Path(env['PR_DATA']).resolve()
        sources = source_snapshot(judge, process_env, supplied)
        records = read_json(plan)
        require(isinstance(records, list) and bool(records), 'plan must contain at least one route')
        sequences = sorted(tuple(r['trips']) for r in records)
        plan_sha = sha(plan)
        input_paths = {'instance': root / 'instances' / f'{inst}.csv', 'reference': data / 'Ref_dict.csv',
                       'deadhead': data / 'par_ref_dhd.csv', 'plan': plan}
        inputs = {k: {'path': str(p), 'sha256': sha(p)} for k, p in input_paths.items()}
        base = dict(sources=sources, inputs=inputs, worker_sha256=sha(__file__),
                    physics=physics(mode, wait), limits={'seconds': float(seconds), 'threads': threads, 'wall_seconds': float(wall)})
        summary.update(requested_prices=prices, expected_cells=len(prices), plan_path=str(plan), plan_sha256=plan_sha,
                       common_fingerprint=base, started_unix=time.time())
        if threading.current_thread() is threading.main_thread():
            def terminated(_signum, _frame):
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
                raise Interrupted()
            old_handler = signal.signal(signal.SIGTERM, terminated)
        stopped = False
        for price in prices:
            if stopped:
                summary['cells'].append({'price_id': price['id'], 'status': 'not_run', 'reason': 'worker interrupted'})
                continue
            cell = out / 'cells' / identity(price['id'])[:20]
            try:
                tariff = root / 'prices' / (price['id'] + '.csv')
                require(sha(tariff) == price['sha256'], f'price hash mismatch: {price["id"]}')
                shape = tariff.with_suffix('.shape.json')
                shape_sha = sha(shape) if shape.is_file() else None
                fp = dict(base, case=dict(inst=inst, plan_path=str(plan), plan_sha256=plan_sha,
                          sequences_key=hashlib.sha256(json.dumps(sequences).encode()).hexdigest()[:16],
                          sequences=[list(s) for s in sequences], buses=len(records), price_id=price['id'],
                          price_sha256=price['sha256'], shape_sha256=shape_sha))

                def check_inputs():
                    authenticate_sources(sources, judge, process_env)
                    for record in inputs.values():
                        require(sha(record['path']) == record['sha256'], f'input changed: {record["path"]}')
                    require(sha(tariff) == price['sha256'], 'price changed during costing')
                    require((sha(shape) if shape.is_file() else None) == shape_sha, 'price shape changed during costing')

                check_inputs()
                reuse = cached_cell(cell, fp)
                if reuse:
                    receipt, row = reuse
                else:
                    command = [sys.executable, '-B', str(judge), '--inst', inst, '--blocks', str(plan),
                               '--prices', price['id'], '--charge-curve', mode, '--max-trip2trip', str(float(wait)),
                               '--fee', '0', '--reserve', '36', '--choice', 'all', '--dh-scale', '1', '--trip-scale', '1',
                               '--seconds', str(float(seconds)), '--threads', str(threads)]
                    receipt, row, stopped = run_cell(cell, fp, command, process_env, wall, check_inputs)
                result = {k: receipt.get(k) for k in ('status', 'reason', 'solution_class', 'attempt', 'reused', 'fingerprint_sha256')}
                result.update(price_id=price['id'], receipt_path=str(Path(receipt['attempt']) / 'receipt.json'),
                              raw_path=str(Path(receipt['attempt']) / 'raw_rows.jsonl'), raw_sha256=receipt.get('raw_sha256'),
                              receipt_sha256=sha(Path(receipt['attempt']) / 'receipt.json'), join_eligible=False)
                if receipt['status'] == 'accepted':
                    result.update(total_cost=row['total_cost'], optimal=row['milp']['optimal'],
                                  native_bound=row['milp'].get('bound'), native_mip_gap=row['milp'].get('mip_gap'))
                    accepted_row = dict(row, costing_cell={'fingerprint_sha256': identity(fp), 'attempt': receipt['attempt'],
                                                         'solution_class': receipt['solution_class']})
                    result.update(accepted_row=accepted_row, join_eligible=True)
                    accepted.append(accepted_row)
                summary['cells'].append(result)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                summary['cells'].append({'price_id': price['id'], 'status': 'input_failed', 'reason': f'{type(exc).__name__}: {exc}'})
            save()
        summary['complete_accepted'] = len(accepted) == len(prices)
        summary['comparison_ready'] = len(prices) == 15 and summary['complete_accepted']
        summary['all_fixed_sequence_optimal'] = summary['complete_accepted'] and all(r['milp']['optimal'] is True for r in accepted)
        summary['complete_optimal'] = summary['all_fixed_sequence_optimal']
        summary['status'] = 'complete_accepted' if summary['complete_accepted'] else ('interrupted' if stopped else 'incomplete')
    except Interrupted:
        summary.update(status='interrupted', reason='SIGTERM interrupted worker')
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        summary.update(status='preflight_failed', reason=f'{type(exc).__name__}: {exc}')
    finally:
        observed = {c['status'] for c in summary['cells']}
        if 'infeasible' in observed and 'accepted' in observed:
            summary.update(status='consistency_failed', consistency_failure=True, complete_accepted=False,
                           complete_optimal=False, comparison_ready=False, all_fixed_sequence_optimal=False,
                           reason='Same fixed plan was proven infeasible at one price and accepted at another; prices change only the objective.')
            for cell in summary['cells']:
                cell['join_eligible'] = False
        summary['technical_failure'] = (summary['status'] in {'preflight_failed', 'interrupted', 'consistency_failed'}
                                        or bool(observed & {'input_failed', 'invalid', 'rejected', 'process_failed', 'missing', 'timeout', 'not_run'}))
        if old_handler is not None:
            signal.signal(signal.SIGTERM, old_handler)
        summary['ended_unix'] = time.time()
        save()
    return summary
