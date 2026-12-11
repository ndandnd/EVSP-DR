"""Read-only native collection audit and explicit legacy analysis adapter.

Accepted incumbents remain incumbents. Publication requires a complete, proved
15-price comparison on every requested instance; see ADAPTER.md for the contract.
No solver, collector, source result or historical 240-kW output is modified.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile
import time

from cost_plan_v7 import identity, physics, validate_row
from repair_trip_sequences import canonical_plan_id

SCHEMA = 'curve-collection-adapter-v1'
LEVELS = [0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100, 150, 200]
NINE = ['C_c2_k05', 'C_c4_k05', 'C_c5_k05', 'C_c6_k05', 'E_a5_k05', 'E_a7_k05', 'E_b2_k05', 'E_b4_k05', 'E_b7_k05']
TERMINAL = {'verified', 'selection_rejected', 'no_incumbent', 'solver_failed', 'validator_failed', 'timeout'}
RUN_FIELDS = ['base', 'inst', 'family', 'level_pct', 'arm', 'finished', 'cg_stop', 'converged', 'buses',
              'selection_state', 'wall_hours', 'exact_once', 'n_variants', 'plan_ids', 'in_pool', 'returned_giro',
              'task_id', 'attempt', 'generation_status', 'receipt_sha256', 'manifest_sha256', 'build_curve',
              'initialization_json', 'generation_budgets_json', 'source_hashes_json', 'repaired_fleet5_plans',
              'latest_attempt_authenticated', 'cg_pricing_certified']
MANAGED = ['rows_sweep_curve', 'sweep_provenance_curve.csv', 'provenance_origins_curve.jsonl',
           'runs_table_curve.csv', 'adapter_report.json']


def require(value, message):
    if not value:
        raise ValueError(message)


def dump(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def safe_name(value):
    require(isinstance(value, str) and value not in ('', '.', '..') and Path(value).name == value
            and '/' not in value and '\\' not in value, f'unsafe identifier: {value!r}')
    return value


class Reader:
    """Optional local mirror maps affect reads, never the preserved native provenance."""
    def __init__(self, mappings=()):
        self.maps = sorted([(Path(a), Path(b)) for a, b in mappings], key=lambda x: -len(str(x[0])))
        self.hashes = {}

    def path(self, path):
        path = Path(path)
        for source, target in self.maps:
            if path.is_relative_to(source):
                return target / path.relative_to(source)
        return path

    def raw(self, path):
        raw = self.path(path).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        key = str(path)
        require(key not in self.hashes or self.hashes[key] == digest, f'input changed during adaptation: {path}')
        self.hashes[key] = digest
        return raw

    def sha(self, path):
        self.raw(path)
        return self.hashes[str(path)]

    def json(self, path):
        def bad(token):
            raise ValueError(f'nonfinite JSON token {token}: {path}')
        return json.loads(self.raw(path), parse_constant=bad)

    def lines(self, path):
        raw = self.raw(path)
        require(not raw or raw.endswith(b'\n'), f'truncated JSONL: {path}')
        def bad(token):
            raise ValueError(f'nonfinite JSON token {token}: {path}')
        return [json.loads(line, parse_constant=bad) for line in raw.splitlines() if line.strip()]

    def verify_unchanged(self):
        for path, digest in list(self.hashes.items()):
            require(hashlib.sha256(self.path(path).read_bytes()).hexdigest() == digest,
                    f'input changed during adaptation: {path}')


def read_builds(reader, manifests, wave, requested, issues):
    builds, cases, seen = {}, {}, {}
    for mp in manifests:
        manifest = reader.json(mp)
        digest = reader.hashes[str(mp)]
        for original in manifest['tasks']:
            if original['inst'] not in requested:
                continue
            task = dict(original, charge_curve=original.get('charge_curve', manifest.get('charge_curve')))
            tid, inst = task['id'], safe_name(task['inst'])
            require(not Path(tid).is_absolute() and '..' not in Path(tid).parts, 'unsafe build task path')
            if tid in seen:
                require(task == seen[tid], f'conflicting registered task: {tid}')
                continue
            seen[tid] = task
            csv_path = wave / 'root/instances' / (inst + '.csv')
            require(reader.sha(csv_path) == task['csv_sha256'], f'instance hash mismatch: {inst}')
            trips = [int(r['count_trip_id']) for r in csv.DictReader(io.StringIO(reader.raw(csv_path).decode()))]
            require(trips and len(set(trips)) == len(trips), f'invalid instance trips: {inst}')
            case = dict(target_k=task['k'], target_trips=sorted(trips), csv_sha256=task['csv_sha256'],
                        seeds_sha256=task.get('seeds_sha256'), max_trip2trip=float(task.get('max_trip2trip', 57)))
            require(case['target_k'] == 5, f'non-five-bus target: {inst}')
            require(case['max_trip2trip'] == 57., f'this adapter requires the registered 57-minute treatment: {inst}')
            require(inst not in cases or cases[inst] == case, f'conflicting instance assumptions: {inst}')
            cases[inst] = case
            base = task.get('runs_dir', 'runs_gen')
            require(not Path(base).is_absolute() and '..' not in Path(base).parts, 'unsafe runs directory')
            folder = wave / base / tid
            attempts = []
            for local in reader.path(folder).glob('attempt_*'):
                ap = folder / local.name
                try:
                    rec = reader.json(ap / 'receipt.json')
                    stamp = float(rec['started_unix'])
                    require(math.isfinite(stamp), 'invalid attempt start time')
                except (OSError, ValueError, KeyError, TypeError):
                    rec, stamp = None, local.stat().st_mtime
                attempts.append((stamp, str(ap), rec))
            latest = max(attempts, default=None)
            build = dict(task=task, manifest=str(mp), manifest_sha256=digest, manifest_record=manifest,
                         attempt=latest[1] if latest else '', receipt=latest[2] if latest else None,
                         authenticated=False, inst=inst)
            builds[tid] = build
            rec = build['receipt']
            try:
                require(rec is not None and rec.get('status') in TERMINAL, 'latest attempt is missing/nonterminal')
                require(rec.get('task') == task and rec.get('manifest_sha256') == digest, 'manifest/task mismatch')
                require(rec.get('source') == manifest['runner_sha256'] and
                        rec.get('solver_tree_sha256') == manifest['solver_tree_sha256'], 'execution source mismatch')
                build['receipt_sha256'] = reader.sha(Path(build['attempt']) / 'receipt.json')
                build['authenticated'] = True
            except (OSError, ValueError, KeyError, TypeError) as exc:
                issues.append(dict(kind='build_not_authenticated', inst=inst, task_id=tid, reason=str(exc)))
    for inst in requested:
        if inst not in cases:
            issues.append(dict(kind='unregistered_instance', inst=inst))
    return builds, cases


def authenticate_origin(reader, origin, plan, builds, wave):
    inst = plan['inst']
    kind = origin['source_kind']
    source = Path(origin['source_file'])
    require(reader.sha(source) == origin['source_sha256'], 'origin selection hash mismatch')
    if kind == 'giro_fixed_duties':
        require(source == wave / 'root/seeds' / f'giro_{inst}.json', 'unexpected GIRO source')
    else:
        require(kind in ('mip', 'dive'), f'unsupported origin kind: {kind}')
        build = builds[origin['task_id']]
        rec, task = build['receipt'], build['task']
        require(build['authenticated'] and origin['attempt'] == build['attempt'], 'origin is not latest authenticated attempt')
        require(origin['receipt_sha256'] == build['receipt_sha256'] and
                origin['manifest_sha256'] == build['manifest_sha256'] and
                origin['source_manifest'] == build['manifest'], 'origin provenance differs from current build')
        expected = Path(build['attempt']) / 'solve' / ('selected_routes.json' if kind == 'mip' else 'dive_selected_routes.json')
        require(source == expected, 'origin selection path mismatch')
        require(origin['build_curve'] == task['charge_curve'] and origin['build_price'] == task['price_id'] and
                origin['initialization'] == {k: task.get(k) for k in ('seed', 'seed_joint', 'giro_seconds')} and
                origin['generation_budgets'] == task.get('limits') and
                origin['build_wait_limit'] == float(task.get('max_trip2trip', 57)) and
                origin['generation_status'] == rec['status'], 'origin build settings mismatch')
        ver = rec['validation'][kind]
        require(origin['generation_validation'] == ver.get('outcome'), 'origin validator status mismatch')
        require(ver['selection_sha256'] == origin['source_sha256'], 'runner selection authentication mismatch')
        vp = Path(build['attempt']) / f'validate_{kind}/verification.json'
        require(reader.sha(vp) == ver['verification_sha256'], 'generation verification hash mismatch')
        require(reader.json(vp)['summary_sha256'] == reader.sha(Path(build['attempt']) / 'solve/summary.json'),
                'generation summary hash mismatch')
    original = reader.json(source)
    require(len(original) == origin['original_fleet'], 'origin fleet mismatch')
    ownership = origin['ownership']
    rebuilt = []
    for index, route in enumerate(original):
        deadhead = set(route.get('deadhead_trips', []))
        kept = [t for t in route['trips'] if t not in deadhead and ownership.get(str(t), ownership.get(t)) == index]
        if kept:
            rebuilt.append(kept)
    require(canonical_plan_id(rebuilt) == plan['plan_id'], 'origin ownership does not produce this repaired plan')


def authenticated_cell(reader, cell, plan, case, prices, source_summaries):
    pid = cell['price_id']
    require(pid in prices, 'cell is off the requested price grid')
    rp = Path(cell['receipt_path'])
    require(reader.sha(rp) == cell['receipt_sha256'], 'costing receipt checksum mismatch')
    receipt = reader.json(rp)
    if receipt['status'] in ('accepted', 'infeasible'):
        require(reader.json(rp.parent / 'complete.json')['receipt_sha256'] == reader.hashes[str(rp)],
                'costing completion checksum mismatch')
    require(receipt['status'] in ('accepted', 'infeasible', 'no_incumbent') and receipt['returncode'] == 0,
            'costing attempt is not a completed scientific result')
    raw_path = Path(cell['raw_path'])
    require(raw_path == rp.parent / 'raw_rows.jsonl' and str(rp.parent) == cell['attempt'], 'costing attempt path mismatch')
    require(reader.sha(raw_path) == receipt['raw_sha256'] == cell['raw_sha256'], 'raw costing row checksum mismatch')
    rows = reader.lines(raw_path)
    require(len(rows) == 1, 'native cell must contain exactly one row')
    fp = receipt['fingerprint']
    require(identity(fp) == receipt['fingerprint_sha256'] == cell['fingerprint_sha256'], 'cell fingerprint mismatch')
    expected_case = fp['case']
    require(expected_case['inst'] == plan['inst'] and expected_case['price_id'] == pid and
            expected_case['plan_sha256'] == plan['plan_sha256'] and expected_case['plan_path'] == plan['plan_file'] and
            expected_case['sequences'] == sorted(plan['sequences']) and expected_case['buses'] == plan['fleet'],
            'costing plan identity differs from pool snapshot')
    require(fp['physics'] == physics('giro', case['max_trip2trip']), 'costing physics differs from curve treatment')
    require(expected_case['price_sha256'] == prices[pid]['sha256'], 'price hash differs from pool snapshot')
    for item in fp['inputs'].values():
        require(reader.sha(item['path']) == item['sha256'], 'costing input hash mismatch')
    source = fp['sources']
    require(source['judge_version'] == 7 and reader.sha(source['judge']) == source['judge_sha256'], 'judge source mismatch')
    require(bool(source.get('helpers')), 'missing judge helper provenance')
    for item in source['helpers'].values():
        require(reader.sha(item['path']) == item['sha256'], 'judge helper source mismatch')
    root = Path(source['env']['PR_ROOT'])
    price_path = root / 'prices' / (pid + '.csv')
    require(reader.sha(price_path) == expected_case['price_sha256'], 'evaluation price changed')
    shape = price_path.with_suffix('.shape.json')
    require((reader.sha(shape) if reader.path(shape).is_file() else None) == expected_case['shape_sha256'],
            'evaluation shape changed')
    prices[pid]['shape_sha256'] = expected_case['shape_sha256']
    source_detail = dict(source, costing_worker_sha256=fp['worker_sha256'])
    source_summaries[identity(source_detail)] = source_detail
    status, proof = validate_row(rows[0], fp)
    require(status == receipt['status'] == cell['status'] and proof == receipt['solution_class'] == cell['solution_class'],
            'native costing status/proof disagreement')
    if status == 'accepted':
        require(cell.get('join_eligible') is True, 'accepted costing cell not join-eligible')
        joined = dict(rows[0], costing_cell=dict(fingerprint_sha256=identity(fp), attempt=receipt['attempt'], solution_class=proof))
        require(joined == cell['accepted_row'], 'costing accepted row differs from native row')
        require(rows[0]['milp']['optimal'] is cell['optimal'], 'cell optimal flag differs from native MILP')
        require(canonical_plan_id([r['trips'] for r in rows[0]['schedule']]) == plan['plan_id'], 'schedule plan identity mismatch')
        served = [t for r in rows[0]['schedule'] for t in r['trips'] if t not in set(r.get('deadhead_trips', []))]
        require(Counter(served) == Counter(case['target_trips']), 'native schedule does not serve target exactly once')
        require(all(isinstance(rows[0]['milp'].get(k), (int, float)) and
                    not isinstance(rows[0]['milp'][k], bool) and math.isfinite(rows[0]['milp'][k])
                    for k in ('exposure', 'deadhead_kwh', 'charged_kwh_model')), 'analysis metric missing/nonfinite')
        level = int(pid.rsplit('_', 1)[1])
        require(rows[0].get('family') == f"fpC-{plan['inst']}" and
                abs(rows[0].get('theta', -1) - level / 100) <= 1e-9, 'native tariff family/theta mismatch')
        return status, joined
    return status, None


def csv_write(path, rows, fields):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def adapt(collections_root, out_root, manifests, wave, instances=NINE, path_maps=()):
    collections_root, out_root, wave = map(Path, (collections_root, out_root, wave))
    instances = list(instances)
    require(instances and len(instances) == len(set(instances)), 'requested instances must be nonempty and unique')
    for inst in instances:
        safe_name(inst)
    require(out_root.resolve() != collections_root.resolve() and
            not out_root.resolve().is_relative_to(collections_root.resolve()), 'output must be outside source collection')
    require(not any(out_root.name == x for x in ('rows_sweep_giro', 'rows_sweep_curve')), 'out-root must be an analysis root')
    reader = Reader(path_maps)
    issues, aliases, plan_states, exported, all_origins, provenance, sources = [], {}, {}, {}, [], [], {}
    report = dict(schema=SCHEMA, status='partial', publication_ready=False, currency='USD', family='fpC',
                  evaluation_curve='giro', fixed_fleet=5, requested_instances=instances, price_levels=LEVELS,
                  evaluation_max_trip2trip=57., full_campaign_scope=set(instances) == set(NINE),
                  collection_root=str(collections_root), output_root=str(out_root), instances={},
                  issues=issues, no_global_optimality_claim=True)
    builds, cases = {}, {}
    try:
        builds, cases = read_builds(reader, [Path(p) for p in manifests], wave, instances, issues)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        issues.append(dict(kind='manifest_or_build_error', reason=str(exc)))
    for inst in instances:
        directory = collections_root / inst
        state = report['instances'][inst] = dict(publication_ready=False, plans=[], evaluation_prices=[])
        try:
            require(inst in cases, 'instance not authenticated from registered manifest')
            case = cases[inst]
            receipt = reader.json(directory / 'collection_receipt.json')
            require(receipt.get('status') in ('costing_finished', 'costing_finished_with_errors'), 'collection is not terminal')
            if receipt['status'] != 'costing_finished' or receipt.get('technical_build_failures') or receipt.get('technical_cost_failures'):
                issues.append(dict(kind='collection_technical_failures', inst=inst))
            pool = reader.json(directory / 'pool_snapshot.json')
            outcomes = reader.json(directory / 'plan_outcomes.json')
            inventory = reader.json(directory / 'build_inventory.json')
            reader.json(directory / 'repair_report.json')
            require(outcomes == receipt['plan_outcomes'], 'collection receipt and plan outcomes disagree')
            require(pool['levels'] == LEVELS == receipt['price_levels'] and pool['evaluation_curve'] == receipt['evaluation_curve'] == 'giro',
                    'collection has wrong treatment or grid')
            require(pool['instances'].get(inst) == case, 'pool instance differs from authenticated target')
            requested_builds = {tid: b for tid, b in builds.items() if b['inst'] == inst}
            require({e['task_id'] for e in inventory if 'task_id' in e} == set(requested_builds), 'collection omitted registered builds')
            for event in inventory:
                if 'task_id' not in event:
                    require(event.get('state') != 'baseline_missing', 'GIRO baseline missing')
                    continue
                b = requested_builds[event['task_id']]
                require(b['authenticated'] and event.get('attempt') == b['attempt'] and
                        event['manifest_sha256'] == b['manifest_sha256'], 'collection does not represent the latest build attempt')
                require(event['state'] in ('collected', 'no_selection'), 'collection build authentication/technical failure')
            prices = {r['id']: dict(r) for r in pool['evaluation_prices'][inst]}
            require(set(prices) == {f'fpC-{inst}_{level:03d}' for level in LEVELS}, 'price list not complete fpC grid15')
            state['evaluation_prices'] = list(prices.values())
            plans = {p['plan_id']: p for p in pool['plans'] if p['inst'] == inst}
            require(len(plans) == len(pool['plans']) and len({o['plan_id'] for o in outcomes}) == len(outcomes)
                    and {o['plan_id'] for o in outcomes} == set(plans), 'duplicate/foreign/missing plan outcomes')
            baseline = [p['plan_id'] for p in plans.values() if any(o['source_kind'] == 'giro_fixed_duties' for o in p['origins'])]
            require(len(baseline) == 1, 'expected exactly one canonical GIRO baseline plan')
            aliases.update({(inst, pid): 'giro' if pid == baseline[0] else pid for pid in plans})
            accepted_rows = reader.lines(directory / 'accepted_rows.jsonl')
            exact_rows = reader.lines(directory / 'exact_cost_rows.jsonl')
            def indexed(rows):
                result = {}
                for row in rows:
                    key = (row['collection']['plan_id'], row['price_id'])
                    require(key not in result, 'duplicate joined plan-price row')
                    result[key] = row
                return result
            accepted, exact = indexed(accepted_rows), indexed(exact_rows)
            require(set(exact) <= set(accepted), 'exact rows absent from accepted rows')
            require(len(accepted) == receipt['accepted_rows'] and len(exact) == receipt['exact_cost_rows'], 'collection row counts mismatch')
            seen_accepted = set()
            for outcome in outcomes:
                plan = plans[outcome['plan_id']]
                pid, alias = plan['plan_id'], aliases[(inst, plan['plan_id'])]
                require(canonical_plan_id(plan['sequences']) == pid and len(plan['sequences']) == plan['fleet'], 'pool plan identity/fleet mismatch')
                require(Counter(t for seq in plan['sequences'] for t in seq) == Counter(case['target_trips']),
                        'pool plan does not cover target trips exactly once')
                require(outcome['origins'] == plan['origins'] and outcome['fleet'] == plan['fleet'], 'plan origins/fleet changed')
                require(plan['origins'] and reader.sha(plan['plan_file']) == plan['plan_sha256'], 'materialized plan changed')
                for origin in plan['origins']:
                    if origin['source_kind'] == 'giro_fixed_duties':
                        require(origin['source_sha256'] == case['seeds_sha256'], 'GIRO seed differs from registered seed hash')
                    authenticate_origin(reader, origin, plan, builds, wave)
                    all_origins.append(dict(inst=inst, set=alias, plan_id=pid, origin=origin))
                numeric = [(int(o['build_price'].rsplit('_', 1)[1]), o) for o in plan['origins'] if o.get('build_price')]
                provenance.append(dict(inst=inst, set=alias, build_pct='GIRO' if alias == 'giro' else min((x[0] for x in numeric), default=''),
                    source='GIRO' if alias == 'giro' else 'fpC:curve3', plan_id=pid, fleet=plan['fleet'],
                    origin_count=len(plan['origins']), origins_json=dump(plan['origins'])))
                cost = outcome['costing']
                cells = cost['cells']
                require(len({c['price_id'] for c in cells}) == len(cells), 'duplicate native price cell')
                require(set(c['price_id'] for c in cells) <= set(prices), 'off-grid costing cell')
                statuses, rows = [], []
                for cell in cells:
                    if cell['status'] not in ('accepted', 'infeasible', 'no_incumbent'):
                        statuses.append(cell['status'])
                        continue
                    status, row = authenticated_cell(reader, cell, plan, case, prices, sources)
                    statuses.append(status)
                    key = (pid, cell['price_id'])
                    if row is None:
                        require(key not in accepted, 'unaccepted native cell appears in accepted export')
                        continue
                    require(key in accepted, 'accepted native cell missing from joined export')
                    full = accepted[key]
                    require({k: v for k, v in full.items() if k != 'collection'} == row, 'joined row differs from native accepted cell')
                    meta = full['collection']
                    require(meta['origins'] == plan['origins'] and meta['fleet'] == plan['fleet'] and meta['target_k'] == 5 and
                            meta['evaluation_curve'] == 'giro', 'joined collection provenance mismatch')
                    require((key in exact) == row['milp']['optimal'], 'exact-cost membership differs from native proof')
                    if key in exact:
                        require(exact[key] == full, 'exact-cost row differs from accepted row')
                    seen_accepted.add(key)
                    rows.append(full)
                complete = len(cells) == 15 and all(s == 'accepted' for s in statuses)
                optimal = complete and all(r['milp']['optimal'] is True for r in rows)
                infeasible = len(cells) == 15 and all(s == 'infeasible' for s in statuses)
                require(cost['complete_accepted'] is complete and cost['complete_optimal'] is optimal, 'native grid completion flags disagree')
                for row in rows:
                    require(row['collection']['complete_accepted_grid'] is complete and
                            row['collection']['complete_optimal_grid'] is optimal, 'joined grid completion flags disagree')
                status = ('excluded_nonfive_fleet' if plan['fleet'] != 5 else 'proved_infeasible_grid' if infeasible
                          else 'complete_optimal_grid' if optimal else 'partial_or_unproved_grid')
                ps = dict(plan_id=pid, set=alias, fleet=plan['fleet'], status=status,
                          complete_accepted_grid=complete, complete_optimal_grid=optimal,
                          missing_levels=[level for level in LEVELS if f'fpC-{inst}_{level:03d}' not in {c['price_id'] for c in cells}],
                          cell_status_counts=dict(Counter(statuses)), accepted_cells=len(rows),
                          unproved_accepted_cells=sum(not r['milp']['optimal'] for r in rows))
                state['plans'].append(ps)
                plan_states[(inst, pid)] = ps
                if plan['fleet'] == 5:
                    exported[(inst, alias)] = sorted([dict(r, adapter=dict(schema=SCHEMA, plan_id=pid, set=alias,
                        currency='USD', fixed_fleet=5, solution_class=r['costing_cell']['solution_class'],
                        complete_accepted_grid=complete, complete_optimal_grid=optimal)) for r in rows],
                        key=lambda r: int(r['price_id'].rsplit('_', 1)[1]))
                    if status == 'partial_or_unproved_grid':
                        issues.append(dict(kind=status, inst=inst, plan_id=pid, details=ps))
            require(seen_accepted == set(accepted), 'unaccounted joined accepted rows')
            eligible = [p for p in state['plans'] if p['status'] == 'complete_optimal_grid']
            require(any(p['set'] == 'giro' for p in eligible), 'GIRO baseline lacks complete proved five-bus grid')
            state['eligible_plans'] = [p['set'] for p in eligible]
            state['no_alternative_plan_found'] = not any(p['set'] != 'giro' for p in eligible)
            state['publication_ready'] = not any(i.get('inst') == inst for i in issues)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            issues.append(dict(kind='collection_audit_failed', inst=inst, reason=str(exc)))
    run_rows = []
    for tid, b in builds.items():
        t, r = b['task'], b['receipt'] or {}
        related = {(o['inst'], o['plan_id']) for o in all_origins if o['origin'].get('task_id') == tid}
        ids = sorted(aliases[key] for key in related)
        usable = sorted(aliases[key] for key in related if plan_states.get(key, {}).get('status') == 'complete_optimal_grid')
        init = {k: t.get(k) for k in ('seed', 'seed_joint', 'giro_seconds')}
        row = dict(base=t.get('runs_dir', 'runs_gen'), inst=t['inst'], family=t['price_id'].split('-')[0],
            level_pct=int(t['price_id'].rsplit('_', 1)[1]), arm=t['arm'], finished=int(r.get('status') in TERMINAL),
            cg_stop=r.get('cg_stop') or '', converged=int(r.get('cg_stop') == 'pricing_certified' and r.get('cg_pricing_certified') is True),
            buses=(r.get('charging_stage') or {}).get('fleet') or (r.get('fleet_stage') or {}).get('buses') or '',
            selection_state=r.get('selection_state') or '', wall_hours=(r['wall_seconds'] / 3600 if 'wall_seconds' in r else ''),
            exact_once='', n_variants=len(ids), plan_ids=' '.join(ids), in_pool=' '.join(usable), returned_giro=int('giro' in ids),
            task_id=tid, attempt=b['attempt'], generation_status=r.get('status', ''), receipt_sha256=b.get('receipt_sha256', ''),
            manifest_sha256=b['manifest_sha256'], build_curve=t['charge_curve'], initialization_json=dump(init),
            generation_budgets_json=dump(t.get('limits')), source_hashes_json=dump({k: r.get(k) for k in ('source', 'solver_tree_sha256', 'validator_sha256')}),
            repaired_fleet5_plans=' '.join(usable), latest_attempt_authenticated=int(b['authenticated']),
            cg_pricing_certified=int(r['cg_pricing_certified']) if isinstance(r.get('cg_pricing_certified'), bool) else '')
        if b['authenticated'] and (r.get('validation') or {}).get('mip'):
            try:
                v = reader.json(Path(b['attempt']) / 'validate_mip/verification.json')
                row['exact_once'] = int(v['exact_once']) if isinstance(v.get('exact_once'), bool) else ''
            except (OSError, ValueError):
                pass
        run_rows.append(row)
    try:
        reader.verify_unchanged()
    except (OSError, ValueError) as exc:
        issues.append(dict(kind='source_changed_during_adaptation', reason=str(exc)))
    report.update(source_hashes=reader.hashes, judge_sources=list(sources.values()),
        generation_summary=dict(builds=len(builds), statuses=dict(Counter((b['receipt'] or {}).get('status', 'missing') for b in builds.values())),
            cg_stops=dict(Counter((b['receipt'] or {}).get('cg_stop', 'unknown') for b in builds.values())),
            build_curves=sorted({b['task']['charge_curve'] for b in builds.values()}),
            initialization=[json.loads(s) for s in sorted({r['initialization_json'] for r in run_rows})],
            source_code_hashes=[json.loads(s) for s in sorted({r['source_hashes_json'] for r in run_rows})],
            max_trip2trip=sorted({c['max_trip2trip'] for c in cases.values()})),
        accepted_rows_exported=sum(map(len, exported.values())), provenance_origins=len(all_origins),
        excluded_nonfive_plans=sum(p['status'] == 'excluded_nonfive_fleet' for p in plan_states.values()),
        scope_ready=not issues and all(s['publication_ready'] for s in report['instances'].values()))
    report['publication_ready'] = report['scope_ready'] and report['full_campaign_scope']
    report['status'] = 'ready' if report['publication_ready'] else 'partial'
    out_root.mkdir(parents=True, exist_ok=True)
    prior = out_root / 'adapter_report.json'
    if any((out_root / name).exists() for name in MANAGED):
        require(prior.is_file() and json.loads(prior.read_text()).get('schema') == SCHEMA,
                'refusing to replace outputs not owned by this adapter')
    with tempfile.TemporaryDirectory(prefix='.curve_adapter_', dir=out_root) as temporary:
        stage = Path(temporary)
        (stage / 'rows_sweep_curve').mkdir()
        for (inst, alias), rows in sorted(exported.items()):
            if not rows:
                continue
            folder = stage / 'rows_sweep_curve' / inst
            folder.mkdir(exist_ok=True)
            (folder / (alias + '.jsonl')).write_text(''.join(dump(r) + '\n' for r in rows))
        csv_write(stage / 'sweep_provenance_curve.csv', provenance,
                  ['inst', 'set', 'build_pct', 'source', 'plan_id', 'fleet', 'origin_count', 'origins_json'])
        (stage / 'provenance_origins_curve.jsonl').write_text(''.join(dump(r) + '\n' for r in all_origins))
        csv_write(stage / 'runs_table_curve.csv', run_rows, RUN_FIELDS)
        report['output_sha256'] = {str(p.relative_to(stage)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in stage.rglob('*') if p.is_file()}
        (stage / 'adapter_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        archive = out_root / 'adapter_history' / str(time.time_ns())
        if prior.exists():
            archive.mkdir(parents=True)
            # Remove the prior ready receipt first; the final receipt is the publication commit point.
            for name in reversed(MANAGED):
                existing = out_root / name
                if existing.exists():
                    existing.rename(archive / name)
        for name in MANAGED:
            (stage / name).rename(out_root / name)
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collections-root', type=Path, required=True)
    p.add_argument('--out-root', type=Path, required=True)
    p.add_argument('--manifest', nargs='+', type=Path, required=True)
    p.add_argument('--wave', type=Path, required=True)
    p.add_argument('--instances', nargs='+', default=NINE)
    p.add_argument('--path-map', action='append', default=[], metavar='NATIVE=LOCAL', help='optional read-only mirror mapping')
    args = p.parse_args(argv)
    mappings = []
    for value in args.path_map:
        require('=' in value, 'path-map must be NATIVE=LOCAL')
        mappings.append(value.split('=', 1))
    report = adapt(args.collections_root, args.out_root, args.manifest, args.wave, args.instances, mappings)
    print(json.dumps(dict(status=report['status'], publication_ready=report['publication_ready'],
                          issues=len(report['issues']), out=str(args.out_root))))
    return 0 if report['publication_ready'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
