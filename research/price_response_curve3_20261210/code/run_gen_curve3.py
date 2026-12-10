"""Curve3 experiment runner: authenticated sources and fail-closed receipts.

Manifest must declare charge_curve (giro or none), solver_tree_recipe and
solver_tree_sha256. A task may explicitly override charge_curve for matched
controls. Physics and solver budgets otherwise match run_gen_curve2.py.

Only verified attempts exit 0 and write done. All other attempts retain their
column pool (verified gzip); no resume form is supported. Environment path
settings permit isolated tests and deployment without editing production files:
PR_GEN_ROOT, PR_SOLVER, PR_VALIDATOR, PR_EV, PR_WCP, PR_ROOT and PR_DATA.
An optional runner_wall_seconds bounds solver plus validation execution; source
preflight and final pool preservation are outside that execution deadline.
"""
import argparse, gzip, hashlib, json, math, os, shutil, signal, socket, subprocess, sys, time, traceback
from pathlib import Path

ROOT = Path(os.environ.get('PR_GEN_ROOT', '/home/nc437/ladder-lite/price_response_20261201/wave2_20261207'))
SOLVER = Path(os.environ.get('PR_SOLVER', '/home/nc437/ladder-lite/price_response_20261201/solver_src_curve3_20261210'))
VALIDATOR = Path(os.environ.get('PR_VALIDATOR', ROOT / 'code' / 'validate_selection_curve3.py'))
JUDGE = Path(os.environ.get('PR_EV', ROOT / 'code_judge' / 'evaluate_blocks_v7.py'))
JUDGE_ENV = dict(PR_ROOT=os.environ.get('PR_ROOT', str(ROOT / 'root')),
                 PR_WCP=os.environ.get('PR_WCP', '/home/nc437/ladder-lite/price_response_20261201/wcp_src_1c9110c0'),
                 PR_DATA=os.environ.get('PR_DATA', str(ROOT / 'data' / 'flat_copy')))
DEFAULT_PLUGS = {'2190L': 1, '4808': 1, '7880C': 1, 'JON_A': 1, '3127L': 2, 'PARX': None}
GRID = ['--soc-step', '7.5', '--soc-node-step', '2.5']
I30 = ['--dive-stop-iters', '30', '--dive-stop-rel', '0.01']
ARMS = dict(ldsx=['--dive-mode', 'lds', '--dive-max-discrepancy', '3', '--dive-explore', *I30],
            simple=['--dive-mode', 'simple', *I30])
NOMINAL_DHD = '5993e922c671f053611635578b32a1be13bab87b3b5fd8c02b699b81fe0eb66c'
NO_SELECTION_EXIT = 3  # solver run_terminal_energy_cg.NO_SELECTION_EXIT: no selected_routes.json
VALIDATOR_REJECTED, VALIDATOR_ERROR = 3, 4  # validate_selection_curve3.py exit codes (0 = validated)
EXIT = dict(verified=0, no_incumbent=3, solver_failed=10, validator_failed=11, selection_rejected=12, timeout=124)
STATUSES = tuple(EXIT)
# Equivalent to LC_ALL=C find/sort/sha256sum for ordinary UTF-8 paths;
# shell parsing, locale availability and xargs whitespace are not involved.
TREE_RECIPE = 'sha256sum-paths-c-v1'
TREE_RECIPE_DESCRIPTION = ('SHA256 of UTF-8 lines <file sha256>  ./<relative path>\n; '
                           '*.py/*.sh regular files outside __pycache__, paths sorted by UTF-8 bytes')
RESUME_KEYS = ('resume_from', 'resume', 'resume_columns', 'dive_resume_fixed')


class Refused(Exception):
    """The attempt is refused before execution (no attempt directory, exit 2)."""


class Terminated(Exception):
    """SIGTERM received (Slurm time limit or preemption)."""


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json_atomic(path, obj):
    path = Path(path)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        f.write(json.dumps(obj, indent=1, default=str) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    try:
        fd = os.open(str(path.parent), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def write_marker(path, text):
    """Plain-text marker ('done' / 'failed'), written atomically."""
    tmp = Path(path).with_name(f'.{Path(path).name}.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        f.write(text + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def tree_digest(path):
    """Portable, deterministic source-tree digest used by both runner and manifest."""
    root = Path(path)
    if not root.is_dir():
        raise Refused(f'solver directory is missing: {root}')
    paths = []
    for file in root.rglob('*'):
        rel = file.relative_to(root)
        if '__pycache__' in rel.parts or file.suffix not in {'.py', '.sh'}:
            continue
        if file.is_symlink():
            raise Refused(f'source symlink is not supported by {TREE_RECIPE}: {rel}')
        if file.is_file():
            name = './' + rel.as_posix()
            if any(c in name for c in ('\n', '\r', '\\')):
                raise Refused(f'source path cannot be represented by {TREE_RECIPE}: {name!r}')
            paths.append((name, file))
    if not paths:
        raise Refused(f'no Python or shell sources in solver directory: {root}')
    listing = ''.join(f'{sha(file)}  {name}\n'
                      for name, file in sorted(paths, key=lambda row: row[0].encode('utf-8')))
    return hashlib.sha256(listing.encode('utf-8')).hexdigest()


JUDGE_PROBE = r'''
import hashlib, json, os, sys, sysconfig
judge, roots = sys.argv[1], [os.path.realpath(r) for r in sys.argv[2:]]
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(judge))
if os.environ.get('PR_WCP'):
    sys.path.append(os.environ['PR_WCP'])  # evaluate_blocks inserts it first itself
import importlib.util
spec = importlib.util.spec_from_file_location('evaluate_blocks_judge', judge)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)
out = {}
installed = [os.path.realpath(p) for k, p in sysconfig.get_paths().items()
             if k in ('stdlib', 'platstdlib', 'purelib', 'platlib')]
def under(path, directories):
    return any(path == r or path.startswith(r + os.sep) for r in directories)
for name, m in sorted(sys.modules.items()):
    f = getattr(m, '__file__', None)
    if not f:
        continue
    f = os.path.realpath(f)
    if f.endswith('.py') and (under(f, roots) or not under(f, installed)):
        out[name] = dict(path=f, sha256=hashlib.sha256(open(f, 'rb').read()).hexdigest())
print(json.dumps(dict(helpers=out, judge_version=getattr(mod, 'VERSION', None), python=sys.version.split()[0])))
'''


def judge_fingerprint():
    """R5: the charging judge and every helper module it imports (from the judge, W-CP and solver folders)."""
    rec = dict(judge=str(JUDGE), judge_sha256=sha(JUDGE) if JUDGE.is_file() else None, env=JUDGE_ENV)
    try:
        roots = [str(JUDGE.parent), JUDGE_ENV['PR_WCP'], str(SOLVER)]
        env = dict(os.environ, **JUDGE_ENV, PYTHONDONTWRITEBYTECODE='1')
        env.pop('PYTHONPATH', None)
        p = subprocess.run([sys.executable, '-B', '-c', JUDGE_PROBE, str(JUDGE), *roots], capture_output=True,
                           text=True, env=env, cwd=str(JUDGE.parent), timeout=300)
        if p.returncode:
            rec['helpers_error'] = (p.stderr or p.stdout).strip()[-600:]
        else:
            rec.update(json.loads(p.stdout.strip().splitlines()[-1]))
    except Exception as exc:
        rec['helpers_error'] = f'{type(exc).__name__}: {exc}'
    if not rec.get('judge_sha256') or rec.get('helpers_error') or not rec.get('helpers'):
        raise Refused(f'judge provenance unavailable: {rec.get("helpers_error", "missing judge or helpers")}')
    rec['captured_unix'] = time.time()
    return rec


def plug_map(task):
    """Complete station map shared by solver, validator and physics identity."""
    overrides = task.get('plugs')
    if overrides is None:
        return dict(DEFAULT_PLUGS)
    if not isinstance(overrides, dict) or set(overrides) - set(DEFAULT_PLUGS):
        raise Refused('plugs must map known station names to counts or null')
    result = dict(DEFAULT_PLUGS, **overrides)
    if any(v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0)
           for v in result.values()):
        raise Refused('plug counts must be non-negative integers or null')
    return result


def time_left(deadline):
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired('runner_wall_seconds', 0)
    return remaining


def physics_fingerprint(task, solver_digest, t2t, seed_on, charge_curve=None):
    """R7: everything a pooled column's cost and feasibility depend on (no seeds: they only initialize)."""
    ref = Path(task['data_dir']) / 'Ref_dict.csv'
    return dict(solver_tree_sha256=solver_digest, inst=task['inst'], data_dir=str(task['data_dir']),
                csv_sha256=task['csv_sha256'], prices_sha256=task['prices_sha256'], dhd_sha256=NOMINAL_DHD,
                ref_dict_sha256=sha(ref) if ref.is_file() else None,
                charge_curve=charge_curve if charge_curve is not None else task['charge_curve'], charge_kw=240,
                battery_kwh=240, station_kw={'PARX': 60}, reserve_kwh=36, grid=list(GRID),
                max_trip2trip_min=57.0 if t2t is None else float(t2t), start_fee=0, target=0, non_strict_tariff=True,
                master=task.get('master', 'partition'), fleet_cap=task.get('fleet_cap', task['k'] + 2),
                plugs=plug_map(task))


def resume_guard(task, fingerprint):
    """R7 guard: None when the task asks for no resume; otherwise Refused with the specific reason."""
    present = [k for k in task if k in RESUME_KEYS or k.replace('-', '_').startswith(('resume', 'dive_resume'))]
    if not present:
        return None
    if present != ['resume_from']:
        raise Refused(f'resume keys {present} refused: only resume_from (an earlier curve3 attempt of this task)')
    prev = Path(task['resume_from'])
    try:
        old = json.loads((prev / 'receipt.json').read_text())
    except (OSError, ValueError) as exc:
        raise Refused(f'resume_from has no readable receipt: {exc}')
    if (old.get('task') or {}).get('id') != task['id']:
        raise Refused('cross-task resume refused: resume_from belongs to task %r' % (old.get('task') or {}).get('id'))
    fp_old = old.get('physics_fingerprint')
    if not isinstance(fp_old, dict):
        raise Refused('cross-physics resume refused: the earlier receipt has no physics_fingerprint (pre-curve3)')
    diff = sorted(k for k in set(fp_old) | set(fingerprint) if fp_old.get(k) != fingerprint.get(k))
    if diff:
        raise Refused(f'cross-physics resume refused: fingerprint differs in {diff}; import/reprice instead')
    raise Refused('same-task, same-physics resume authenticated but not enabled in run_gen_curve3.py (R7 dormant)')


def gzip_pool(col):
    """Stream columns.jsonl into columns.jsonl.gz, verify the decompressed sha256, then remove the original."""
    raw = sha(col)
    size = col.stat().st_size
    gz = col.with_name(col.name + '.gz')
    tmp = gz.with_name(f'.{gz.name}.{os.getpid()}.tmp')
    with col.open('rb') as src, gzip.open(tmp, 'wb', compresslevel=6) as dst:
        shutil.copyfileobj(src, dst, 1 << 22)
    h = hashlib.sha256()
    with gzip.open(tmp, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    if h.hexdigest() != raw:
        raise RuntimeError('gzip round trip differs; columns.jsonl kept uncompressed')
    with tmp.open('rb') as stream:
        os.fsync(stream.fileno())
    os.replace(tmp, gz)
    fd = os.open(str(gz.parent), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    col.unlink()
    return dict(action='gzipped', path=str(gz), columns_sha256=raw, bytes=size, gz_bytes=gz.stat().st_size,
                gz_sha256=sha(gz))


def retain_pool(dest, status, keep):
    col = dest / 'solve' / 'columns.jsonl'
    rule = 'keep (gzip) unless verified; delete after verification unless keep_pool = true'
    if not col.is_file():
        return dict(rule=rule, action='absent')
    try:
        if status != 'verified' or keep:
            return dict(gzip_pool(col), rule=rule)
        raw, size = sha(col), col.stat().st_size
        col.unlink()
        return dict(rule=rule, action='deleted_after_verification', columns_sha256=raw, bytes=size)
    except Exception as exc:  # noqa: BLE001 - never lose the pool because retention failed
        return dict(rule=rule, action='kept_uncompressed', error=f'{type(exc).__name__}: {exc}')


def read_json(path):
    try:
        return json.loads(Path(path).read_text()), None
    except (OSError, ValueError) as exc:
        return None, f'{type(exc).__name__}: {exc}'


def run_validation(kind, sel, s, dest, env, t2t, charge_curve, plugs, timeout=None):
    """R1/R2: one selection through validate_selection_curve3.py; returns the per-selection record."""
    v = dest / f'validate_{kind}'
    v.mkdir()
    out = v / 'verification.json'
    cmd = [sys.executable, '-B', str(VALIDATOR), '--summary', str(s), '--selected', str(sel), '--out', str(out),
           '--arm', 'baseline', '--selection-kind', kind, '--charge-curve', charge_curve,
           '--start-fee', '0', *GRID, '--reserve-kwh', '36',
           '--max-trip2trip-min', str(57.0 if t2t is None else float(t2t)),
           '--plugs', json.dumps(plugs, sort_keys=True)]
    with (v / 'validation.log').open('w') as log:
        rc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
    ver, err = read_json(out)
    rec = dict(returncode=rc, selection=str(sel), selection_sha256=sha(sel), verification=str(out),
               verification_sha256=sha(out) if out.is_file() else None)
    if ver is not None and not isinstance(ver, dict):
        ver, err = None, 'verification.json must contain an object'
    if ver is None:
        rec.update(outcome='validator_failed', reason=f'no readable verification.json ({err})')
    elif (rc == 0 and ver.get('validated') is True and ver.get('outcome') == 'validated'
          and ver.get('physical_valid') is True and ver.get('selection_kind') == kind
          and ver.get('selected_sha256') == rec['selection_sha256']
          and ver.get('summary_sha256') == sha(s)):
        rec.update(outcome='verified', physical_valid=True, fleet=ver.get('fleet'))
    elif rc == VALIDATOR_REJECTED and ver.get('validated') is False and ver.get('outcome') == 'rejected':
        rec.update(outcome='rejected', reason=ver.get('reason'), physical_valid=ver.get('physical_valid'))
    else:
        rec.update(outcome='validator_failed', reason=ver.get('reason') or f'validator exit {rc} with '
                   f"validated={ver.get('validated')!r}, outcome={ver.get('outcome')!r}")
    return rec


def classify(receipt):
    """R1: the single terminal status of a finished (not terminated) attempt."""
    if receipt.get('solver_problem'):
        return 'solver_failed'
    val = receipt.get('validation', {})
    if any(r['outcome'] == 'validator_failed' for r in val.values()):
        return 'validator_failed'
    if any(r['outcome'] == 'rejected' for r in val.values()):
        return 'selection_rejected'
    if 'mip' not in val:
        return 'no_incumbent'
    return 'verified'


def prepare(o):
    """Checks before execution: inputs, solver digest (R5), resume guard (R7). Raises Refused."""
    man = json.loads(Path(o.manifest).read_text())
    if o.index < 0:
        raise Refused('task index must be non-negative')
    task = dict(man['tasks'][o.index])
    curve = task.get('charge_curve', man.get('charge_curve'))
    if curve not in {'giro', 'none'}:
        raise Refused('manifest/task must explicitly set charge_curve to giro or none')
    task['charge_curve'] = curve
    if man.get('solver_tree_recipe') != TREE_RECIPE:
        raise Refused(f'manifest solver_tree_recipe must be {TREE_RECIPE!r}; regenerate the manifest digest')
    data = Path(task['data_dir'])
    csv = ROOT / 'root/instances' / f"{task['inst']}.csv"
    seeds = ROOT / 'root/seeds' / f"giro_{task['inst']}.json"
    seed_on = task.get('seed', True)
    if not isinstance(seed_on, bool):
        raise Refused(f'seed must be true or false: {seed_on!r}')
    if seed_on and not task.get('seeds_sha256'):
        raise Refused('seed = true needs seeds_sha256 in the task')
    checks = [(csv, task['csv_sha256']), (data / 'hourly_prices_flat.csv', task['prices_sha256']),
              (data / 'par_ref_dhd.csv', NOMINAL_DHD)]
    if task.get('seeds_sha256'):
        checks.append((seeds, task['seeds_sha256']))
    for path, digest in checks:
        if sha(path) != digest:
            raise Refused(f'input differs from the manifest: {path}')
    if man.get('solver_dir') is not None and Path(man['solver_dir']).resolve() != SOLVER.resolve():
        raise Refused(f"manifest solver_dir {man['solver_dir']} is not this runner's solver {SOLVER}")
    declared = man.get('solver_tree_sha256')
    live = tree_digest(SOLVER)
    if declared != live:
        raise Refused(f'solver tree digest mismatch: manifest {declared!r}, live {live}')
    lim = dict(task['limits'])
    for name in ('cg', 'mip', 'dive'):
        value = lim[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise Refused(f'{name} budget must be a finite non-negative number: {value!r}')
    if task.get('arm') not in ARMS or task.get('master', 'partition') not in {'partition', 'cover'}:
        raise Refused('unsupported arm or master sense')
    t2t = task.get('max_trip2trip')
    if t2t is not None and not (isinstance(t2t, (int, float)) and not isinstance(t2t, bool) and math.isfinite(t2t) and t2t > 0):
        raise Refused(f'max_trip2trip must be a positive number of minutes: {t2t!r}')
    joint = task.get('seed_joint', False)
    if joint and not seed_on:
        raise Refused('seed_joint requires seed = true (--seed-joint-start requires --seed-realize)')
    if joint is not False and not (joint is True or (isinstance(joint, (int, float)) and math.isfinite(joint) and joint > 0)):
        raise Refused(f'seed_joint must be true/false or a positive number of seconds: {joint!r}')
    giro_s = task.get('giro_seconds')
    if giro_s is not None:
        if not joint:
            raise Refused('giro_seconds requires seed_joint (--seed-giro-seconds is a --seed-joint-start budget)')
        if isinstance(giro_s, bool) or not isinstance(giro_s, (int, float)) or not math.isfinite(giro_s) or giro_s < 0:
            raise Refused(f'giro_seconds must be a non-negative number of seconds: {giro_s!r}')
    wall = task.get('runner_wall_seconds')
    if wall is not None and (isinstance(wall, bool) or not isinstance(wall, (int, float)) or not math.isfinite(wall) or wall <= 0):
        raise Refused(f'runner_wall_seconds must be a positive number: {wall!r}')
    fingerprint = physics_fingerprint(task, live, t2t, seed_on, curve)
    resume_guard(task, fingerprint)  # R7: refuses every resume request (reason specific)
    validator_sha = sha(VALIDATOR)
    judge = judge_fingerprint()
    return dict(man=man, task=task, data=data, csv=csv, seeds=seeds, seed_on=seed_on, lim=lim, t2t=t2t, joint=joint,
                giro_s=giro_s, wall=wall, live=live, fingerprint=fingerprint, curve=curve,
                validator_sha256=validator_sha, judge=judge, plugs=plug_map(task))


def main(o):
    try:
        c = prepare(o)
    except (Refused, OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        print(f'REFUSED: {exc}', file=sys.stderr, flush=True)
        try:  # best effort: a durable trace next to the task's attempts (no attempt directory is created)
            task = json.loads(Path(o.manifest).read_text())['tasks'][o.index]
            where = ROOT / task.get('runs_dir', 'runs_gen') / task['id']
            where.mkdir(parents=True, exist_ok=True)
            job = os.environ.get('SLURM_JOB_ID', 'local') + '_r' + os.environ.get('SLURM_RESTART_COUNT', '0')
            write_json_atomic(where / f'refused_{job}.json', dict(status='refused', reason=str(exc), index=o.index,
                                                                   manifest=o.manifest, host=socket.gethostname(),
                                                                   time_unix=time.time(), source=sha(__file__)))
        except Exception:  # noqa: BLE001 - the refusal itself must stand
            pass
        return 2
    task, data, csv, seeds, lim, t2t, joint, giro_s = (c[k] for k in ('task', 'data', 'csv', 'seeds', 'lim', 't2t',
                                                                    'joint', 'giro_s'))
    extra = ((['--max-trip2trip-min', str(float(t2t))] if t2t is not None else [])
             + (['--seed-joint-start'] if joint else [])
             + (['--seed-joint-seconds', str(float(joint))] if joint and joint is not True else [])
             + (['--seed-giro-seconds', str(float(giro_s))] if giro_s is not None else []))
    attempt = 'attempt_' + os.environ.get('SLURM_JOB_ID', 'local') + '_r' + os.environ.get('SLURM_RESTART_COUNT', '0')
    dest = ROOT / task.get('runs_dir', 'runs_gen') / task['id'] / attempt
    dest.mkdir(parents=True, exist_ok=False)
    argv = [sys.executable, '-B', '-u', str(SOLVER / 'run_capacity_terminal_cg.py'), '--data-dir', str(data),
            '--csv', str(csv), '--prices', str(data / 'hourly_prices_flat.csv'), '--target', '0',
            *(['--partition'] if task.get('master', 'partition') == 'partition' else []),
            '--fleet-cap', str(task.get('fleet_cap', task['k'] + 2)), '--cg-seconds', str(lim['cg']), '--mip-seconds', str(lim['mip']),
            '--dive-seconds', str(lim['dive']), *ARMS[task['arm']], '--charge-kw', '240', '--battery-kwh', '240',
            '--start-fee', '0', '--non-strict-tariff', '--station-kw', 'PARX=60', '--reserve-kwh', '36', *GRID, '--charge-curve', c['curve'],
            *(['--seed-routes', str(seeds), '--seed-realize', 'matched'] if c['seed_on'] else []), *extra,
            '--out', str(dest / 'solve')]
    argv += ['--plugs', json.dumps(c['plugs'], sort_keys=True)]
    assert not any(str(x).startswith(('--resume', '--dive-resume')) for x in argv), 'R7: this runner never resumes'
    receipt = dict(task=task, index=o.index, manifest=o.manifest, manifest_sha256=sha(o.manifest), attempt=attempt,
                   host=socket.gethostname(), limits=lim, argv=argv, source=sha(__file__), status='running',
                   solver_tree_sha256=c['live'], solver_tree_sha256_manifest=c['man'].get('solver_tree_sha256'),
                   solver_tree_recipe=dict(id=TREE_RECIPE, description=TREE_RECIPE_DESCRIPTION, verified_before_execution=True),
                   physics_fingerprint=c['fingerprint'], started_unix=time.time(),
                   solver_dir=str(SOLVER), validator=str(VALIDATOR), validator_sha256=c['validator_sha256'],
                   judge=c['judge'], charge_curve=c['curve'], max_trip2trip_min=57.0 if t2t is None else float(t2t),
                   seed_joint=joint, seed=c['seed_on'], giro_seconds=(600.0 if joint and giro_s is None else giro_s),
                   runner_wall_seconds=c['wall'])
    rpath = dest / 'receipt.json'
    write_json_atomic(rpath, receipt)

    def on_term(signum, _frame):
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        raise Terminated(signal.Signals(signum).name)

    active_phase, active_selection = 'starting', None
    previous = signal.signal(signal.SIGTERM, on_term)
    status = None
    try:
        tick = time.monotonic()
        deadline = None if c['wall'] is None else tick + c['wall']
        active_phase, active_selection = 'solver', None
        try:
            with (dest / 'stdout.log').open('w') as log:
                p = subprocess.run(argv, cwd=SOLVER, stdout=log, stderr=subprocess.STDOUT, timeout=time_left(deadline))
            receipt.update(exit_code=p.returncode, wall_seconds=time.monotonic() - tick)
        except subprocess.TimeoutExpired:
            receipt.update(exit_code=None, wall_seconds=time.monotonic() - tick,
                           timeout=dict(source='runner_wall_seconds', seconds=c['wall'], phase='solver'))
            status = 'timeout'
        if status is None:
            after = tree_digest(SOLVER)
            receipt['solver_tree_sha256_after'] = after
            s = dest / 'solve' / 'summary.json'
            d, err = read_json(s) if s.is_file() else (None, 'summary.json missing')
            problems = []
            if p.returncode not in (0, NO_SELECTION_EXIT):
                problems.append(f'solver exit {p.returncode}')
            if after != c['live']:
                problems.append('solver tree changed during execution')
            if d is not None and not isinstance(d, dict):
                d, err = None, 'summary.json must contain an object'
            if d is None:
                problems.append(f'summary unreadable: {err}')
            else:
                receipt.update({k: d.get(k) for k in ('cg_stop', 'cg_seconds', 'columns', 'columns_sha256',
                                                      'graph_seconds', 'dive', 'fleet_stage', 'charging_stage',
                                                      'seed_realization', 'seed_joint_start', 'selection_state')},
                               cg_pricing_certified=d.get('cg_pricing_certified'))
                mip_file = (dest / 'solve' / 'selected_routes.json').is_file()
                state = d.get('selection_state')
                if p.returncode == 0 and (state != 'selected' or not mip_file):
                    problems.append(f'solver exit 0 but selection_state={state!r}, selected_routes.json={mip_file}')
                if p.returncode == NO_SELECTION_EXIT and (state != 'no_selection' or mip_file):
                    problems.append(f'solver exit 3 but selection_state={state!r}, selected_routes.json={mip_file}')
            if problems:
                receipt['solver_problem'] = problems
            else:
                env = dict(os.environ, PYTHONPATH=str(SOLVER), CHANCE_DHD_SHA256=NOMINAL_DHD,
                           CHANCE_PRICES_SHA256=task['prices_sha256'], PR_START_FEE='0',
                           PR_COVERAGE=task.get('master', 'partition'))
                receipt['validation'] = {}
                for kind, name in (('mip', 'selected_routes.json'), ('dive', 'dive_selected_routes.json')):
                    sel = dest / 'solve' / name
                    if sel.is_file():
                        active_phase, active_selection = 'validation', kind
                        rec = run_validation(kind, sel, s, dest, env, t2t, c['curve'], c['plugs'],
                                             timeout=time_left(deadline))
                        receipt['validation'][kind] = rec
                        receipt[f'validator_{kind}'] = rec['returncode']
            status = classify(receipt)
    except Terminated as exc:
        status = 'timeout'
        receipt['timeout'] = dict(source='signal', signal=str(exc), phase=active_phase,
                                  selection_kind=active_selection)
    except subprocess.TimeoutExpired:
        status = 'timeout'
        receipt['timeout'] = dict(source='runner_wall_seconds', seconds=c['wall'], phase=active_phase,
                                  selection_kind=active_selection)
    except Exception:  # noqa: BLE001 - a runner bug is a technical failure with a receipt, never a silent success
        status = 'solver_failed' if 'validation' not in receipt else 'validator_failed'
        receipt['runner_error'] = traceback.format_exc()[-3000:]
    finally:
        signal.signal(signal.SIGTERM, previous if previous is not None else signal.SIG_DFL)
    receipt.update(status=status, exit_status=EXIT[status], ended_unix=time.time())
    write_json_atomic(rpath, receipt)  # terminal receipt first: the pool step below may be killed
    receipt['pool_retention'] = retain_pool(dest, status, bool(task.get('keep_pool')))
    if receipt['pool_retention'].get('error'):
        status = 'solver_failed'
        receipt.update(status=status, exit_status=EXIT[status], runner_error='pool retention failed')
    write_json_atomic(rpath, receipt)
    write_marker(dest / ('done' if status == 'verified' else 'failed'), 'ok' if status == 'verified' else status)
    return EXIT[status]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--index', type=int)
    a = ap.parse_args()
    if a.index is None:
        a.index = int(os.environ['SLURM_ARRAY_TASK_ID'])
    sys.exit(main(a))
