"""Hermetic native-artifact contract tests; no solver or cluster required."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'code'))
import adapt_curve_collection as A


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    return path


def routes(sequences):
    return [dict(trips=s, route_nodes=['PARX_0', *s, 'PARX_0'],
                 charging_stops=dict(stations=[], cst=[], cet=[], kwh=[])) for s in sequences]


class Fixture:
    inst = 'C_c2_k05'

    def __init__(self, root, *, timed=(), missing=(), extra=None, inst='C_c2_k05', giro_only=False):
        self.inst = inst
        self.root, self.wave, self.collections = root, root / 'wave', root / 'collections'
        self.directory = self.collections / self.inst
        self.out = root / 'analysis'
        self.manifest = root / f'manifest_{inst}.json'
        self.target = list(range(1, 7))
        self.csv = self.wave / 'root/instances' / (self.inst + '.csv')
        self.csv.parent.mkdir(parents=True, exist_ok=True)
        self.csv.write_text('count_trip_id\n' + ''.join(f'{n}\n' for n in self.target))
        self.reference = root / 'data/Ref_dict.csv'; self.reference.parent.mkdir(exist_ok=True)
        self.reference.write_text('reference fixture\n')
        self.deadhead = root / 'data/par_ref_dhd.csv'; self.deadhead.write_text('deadhead fixture\n')
        self.judge = root / 'source/evaluate_blocks_v7.py'; self.judge.parent.mkdir(exist_ok=True)
        self.judge.write_text('# immutable synthetic native judge fixture\n')
        self.helper = root / 'source/helper.py'; self.helper.write_text('# helper\n')
        self.sources = dict(judge=str(self.judge), judge_sha256=sha(self.judge), judge_version=7, python='fixture',
                            helpers={'helper': dict(path=str(self.helper), sha256=sha(self.helper))},
                            env={'PR_ROOT': str(self.wave / 'root'), 'PR_DATA': str(root / 'data'), 'PR_WCP': str(root / 'wcp')})
        self.sequences = {'giro': [[1, 2], [3], [4], [5], [6]],
                          'candidate': [[1], [2, 3], [4], [5], [6]]}
        if giro_only:
            del self.sequences['candidate']
        if extra:
            self.sequences[extra] = [[1], [2], [3, 4], [5], [6]] if extra == 'infeasible' else [[1, 2, 3], [4], [5], [6]]
        self.seed = write(self.wave / 'root/seeds' / f'giro_{self.inst}.json', routes(self.sequences['giro']))
        self.tasks = []
        build_role = 'giro' if giro_only else 'candidate'
        specs = [(0, build_role), (100, build_role)] + ([(200, extra)] if extra else [])
        for level, role in specs:
            price = f'fpC-{self.inst}_{level:03d}'
            self.tasks.append(dict(id=f'curve3/{self.inst}/{price}/simple', inst=self.inst, k=5, arm='simple',
                price_id=price, charge_curve='giro', seed=True, seed_joint=True, giro_seconds=0,
                max_trip2trip=57., limits=dict(cg=10800, dive=5400, mip=1800), runs_dir='runs_curve',
                csv_sha256=sha(self.csv), seeds_sha256=sha(self.seed)))
        write(self.manifest, dict(tasks=self.tasks, charge_curve='giro', runner_sha256='a' * 64, solver_tree_sha256='b' * 64))
        origins = {role: [] for role in self.sequences}
        origins['giro'] = [dict(source_kind='giro_fixed_duties', source_file=str(self.seed), source_sha256=sha(self.seed),
            original_fleet=5, build_curve=None, build_price=None, build_wait_limit=None,
            ownership={str(t): i for i, s in enumerate(self.sequences['giro']) for t in s}, empty_route_indices=[], exhaustive=True)]
        self.inventory, self.attempts = [], []
        for task, (level, role) in zip(self.tasks, specs):
            attempt = self.wave / task['runs_dir'] / task['id'] / 'attempt_10_r0'
            self.attempts.append(attempt)
            selected = write(attempt / 'solve/selected_routes.json', routes(self.sequences[role]))
            summary = write(attempt / 'solve/summary.json', {'cg_stop': 'cg_time_limit'})
            vp = write(attempt / 'validate_mip/verification.json', dict(summary_sha256=sha(summary), exact_once=True))
            receipt = dict(task=task, manifest_sha256=sha(self.manifest), source='a' * 64,
                solver_tree_sha256='b' * 64, validator_sha256='c' * 64, started_unix=10., status='verified',
                cg_stop='cg_time_limit', charging_stage={'fleet': len(self.sequences[role])}, selection_state='selected',
                wall_seconds=3600., validation={'mip': dict(selection_sha256=sha(selected), verification_sha256=sha(vp), outcome='validated')})
            rp = write(attempt / 'receipt.json', receipt)
            origins[role].append(dict(source_kind='mip', source_file=str(selected), source_sha256=sha(selected),
                task_id=task['id'], build_curve='giro', build_price=task['price_id'], build_wait_limit=57.,
                original_fleet=len(self.sequences[role]), initialization={k: task[k] for k in ('seed', 'seed_joint', 'giro_seconds')},
                generation_budgets=task['limits'], generation_status='verified', generation_validation='validated',
                receipt_sha256=sha(rp), manifest_sha256=sha(self.manifest), source_manifest=str(self.manifest), attempt=str(attempt),
                ownership={str(t): i for i, s in enumerate(self.sequences[role]) for t in s}, empty_route_indices=[], exhaustive=True))
            self.inventory.append(dict(task_id=task['id'], manifest=str(self.manifest), manifest_sha256=sha(self.manifest),
                                       index=len(self.inventory), attempt=str(attempt), state='collected', selections=1))
        prices = []
        for level in A.LEVELS:
            name = f'fpC-{self.inst}_{level:03d}'
            tariff = self.wave / 'root/prices' / (name + '.csv'); tariff.parent.mkdir(exist_ok=True)
            tariff.write_text(f'price fixture {level}\n')
            write(tariff.with_suffix('.shape.json'), dict(family=f'fpC-{self.inst}', theta=level / 100, shape={}))
            prices.append(dict(id=name, sha256=sha(tariff), surcharge_percent=level))
        self.case = dict(target_k=5, target_trips=self.target, csv_sha256=sha(self.csv), seeds_sha256=sha(self.seed), max_trip2trip=57.)
        self.plans, self.outcomes, accepted, exact = [], [], [], []
        self.ids, self.native = {}, {}
        for role, sequences in self.sequences.items():
            canonical = sorted(sequences, key=lambda s: json.dumps(s, separators=(',', ':')))
            pid = A.canonical_plan_id(sequences); self.ids[role] = pid
            plan_file = write(self.directory / 'plans' / self.inst / (pid + '.json'), routes(canonical))
            plan = dict(inst=self.inst, plan_id=pid, sequences=canonical, fleet=len(sequences), target_k=5,
                        origins=origins[role], plan_file=str(plan_file), plan_sha256=sha(plan_file),
                        evaluation_curve='giro', evaluation_wait_limit=57.)
            self.plans.append(plan)
            cells = []
            for price in prices:
                level = price['surcharge_percent']
                if (role, level) in missing:
                    continue
                attempt = self.directory / 'costs' / self.inst / pid / 'cells' / str(level) / 'attempt_20'
                mode = 'infeasible' if role == 'infeasible' else 'timed' if (role, level) in timed else 'optimal'
                fingerprint = dict(sources=self.sources, worker_sha256='d' * 64,
                    inputs={k: dict(path=str(v), sha256=sha(v)) for k, v in
                            {'instance': self.csv, 'reference': self.reference, 'deadhead': self.deadhead, 'plan': plan_file}.items()},
                    physics=A.physics('giro', 57.), limits=dict(seconds=300., threads=1, wall_seconds=420.),
                    case=dict(inst=self.inst, plan_path=str(plan_file), plan_sha256=sha(plan_file),
                        sequences_key=hashlib.sha256(json.dumps(sorted(tuple(s) for s in sequences)).encode()).hexdigest()[:16],
                        sequences=sorted(sequences), buses=len(sequences), price_id=price['id'], price_sha256=price['sha256'],
                        shape_sha256=sha(self.wave / 'root/prices' / (price['id'] + '.shape.json'))))
                total = 100. + level
                row = dict(v=7, inst=self.inst, blocks=str(plan_file), source=str(plan_file), source_sha256=sha(plan_file),
                    sequences_key=fingerprint['case']['sequences_key'], buses=len(sequences), price_id=price['id'],
                    family=f'fpC-{self.inst}', theta=level / 100, prices_sha256=price['sha256'], choice='all', fee=0., reserve=36.,
                    dh_scale=1., trip_scale=1., night='none', physics=fingerprint['physics'], accepted=mode != 'infeasible',
                    replay_valid=mode != 'infeasible', exact_once=True, service_exact_once=True, plug_overload_minutes=0,
                    day_matches_model=True, acceptance_failures=[], total_cost=total, day_cost_replay=total,
                    schedule=routes(sorted(sequences)), charged_kwh=1000., station_kwh={'PARX': 0},
                    milp=dict(status=2, sol_count=1, optimal=True, objective=total, day_cost=total, bound=total,
                              mip_gap=0., exposure=100., deadhead_kwh=20., charged_kwh_model=1000.))
                if mode == 'timed':
                    row['milp'].update(status=9, optimal=False, bound=total - 1, mip_gap=1 / total)
                if mode == 'infeasible':
                    row['milp'].update(status=3, optimal=False, sol_count=0)
                raw = attempt / 'raw_rows.jsonl'; raw.parent.mkdir(parents=True)
                raw.write_text(json.dumps(row) + '\n')
                status, proof = A.validate_row(row, fingerprint)
                receipt = dict(status=status, solution_class=proof, returncode=0, attempt=str(attempt),
                    fingerprint=fingerprint, fingerprint_sha256=A.identity(fingerprint), raw_sha256=sha(raw))
                rp = write(attempt / 'receipt.json', receipt)
                write(attempt / 'complete.json', dict(receipt_sha256=sha(rp)))
                cell = dict(status=status, solution_class=proof, attempt=str(attempt), price_id=price['id'],
                    receipt_path=str(rp), receipt_sha256=sha(rp), raw_path=str(raw), raw_sha256=sha(raw),
                    fingerprint_sha256=A.identity(fingerprint), join_eligible=mode != 'infeasible')
                if mode != 'infeasible':
                    ar = dict(row, costing_cell=dict(fingerprint_sha256=A.identity(fingerprint), attempt=str(attempt), solution_class=proof))
                    cell.update(accepted_row=ar, optimal=row['milp']['optimal'])
                self.native[(role, level)] = (row, rp, raw)
                cells.append(cell)
            complete = len(cells) == 15 and all(c['status'] == 'accepted' for c in cells)
            optimal = complete and all(c.get('optimal') for c in cells)
            costing = dict(cells=cells, complete_accepted=complete, complete_optimal=optimal, technical_failure=False)
            self.outcomes.append(dict(inst=self.inst, plan_id=pid, fleet=len(sequences), target_k=5, origins=origins[role], costing=costing))
            for c in cells:
                if c['status'] != 'accepted':
                    continue
                full = dict(c['accepted_row'], collection=dict(plan_id=pid, fleet=len(sequences), target_k=5,
                    matches_target_fleet=len(sequences) == 5, within_target_fleet=len(sequences) <= 5, origins=origins[role],
                    evaluation_curve='giro', complete_accepted_grid=complete, complete_optimal_grid=optimal))
                accepted.append(full)
                if c['optimal']:
                    exact.append(full)
        self.accepted, self.exact = accepted, exact
        self.pool = dict(plans=self.plans, instances={self.inst: self.case}, evaluation_prices={self.inst: prices},
                         levels=A.LEVELS, evaluation_curve='giro', materialization_failures=[])
        write(self.directory / 'pool_snapshot.json', self.pool)
        write(self.directory / 'plan_outcomes.json', self.outcomes)
        write(self.directory / 'build_inventory.json', self.inventory)
        write(self.directory / 'repair_report.json', [])
        self.save_rows()

    def save_rows(self):
        (self.directory / 'accepted_rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.accepted))
        (self.directory / 'exact_cost_rows.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in self.exact))
        write(self.directory / 'collection_receipt.json', dict(status='costing_finished', plan_outcomes=self.outcomes,
            price_levels=A.LEVELS, evaluation_curve='giro', technical_build_failures=[], technical_cost_failures=[],
            accepted_rows=len(self.accepted), exact_cost_rows=len(self.exact)))

    def adapt(self, instances=None):
        return A.adapt(self.collections, self.out, [self.manifest], self.wave, instances or [self.inst])


class AdapterTests(unittest.TestCase):
    def fixture(self, **kwargs):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        return Fixture(Path(temporary.name), **kwargs)

    def test_complete_export_preserves_schema_all_origins_proof_and_hashes(self):
        f = self.fixture()
        before = {str(p): sha(p) for p in f.root.rglob('*') if p.is_file()}
        report = f.adapt()
        self.assertTrue(report['scope_ready'], report['issues'])
        self.assertFalse(report['publication_ready'])  # a complete subset is still not the nine-instance campaign
        self.assertEqual(report['currency'], 'USD')
        self.assertEqual(report['accepted_rows_exported'], 30)
        baseline = [json.loads(s) for s in (f.out / 'rows_sweep_curve' / f.inst / 'giro.jsonl').read_text().splitlines()]
        candidate = [json.loads(s) for s in (f.out / 'rows_sweep_curve' / f.inst / (f.ids['candidate'] + '.jsonl')).read_text().splitlines()]
        self.assertEqual([int(r['price_id'].rsplit('_', 1)[1]) for r in candidate], A.LEVELS)
        self.assertEqual(baseline[0]['collection']['plan_id'], f.ids['giro'])
        self.assertEqual(candidate[0]['collection'], f.accepted[15]['collection'])
        self.assertEqual(candidate[0]['sequences_key'], f.native[('candidate', 0)][0]['sequences_key'])
        self.assertEqual(candidate[0]['milp'], f.native[('candidate', 0)][0]['milp'])
        with (f.out / 'sweep_provenance_curve.csv').open() as stream:
            provenance = list(csv.DictReader(stream))
        row = next(r for r in provenance if r['set'] != 'giro')
        self.assertEqual(row['build_pct'], '0')
        self.assertEqual(len(json.loads(row['origins_json'])), 2)
        with (f.out / 'runs_table_curve.csv').open() as stream:
            runs = list(csv.DictReader(stream))
        self.assertEqual(len(runs), 2)
        self.assertTrue(all(r['converged'] == '0' and r['latest_attempt_authenticated'] == '1' for r in runs))
        self.assertTrue(all(r['in_pool'] == f.ids['candidate'] for r in runs))
        self.assertTrue(all(r['exact_once'] == '1' for r in runs))
        for path, digest in report['output_sha256'].items():
            self.assertEqual(sha(f.out / path), digest)
        self.assertEqual(before, {p: sha(p) for p in before})

    def test_timed_incumbent_kept_but_never_promoted(self):
        f = self.fixture(timed={('candidate', 200)})
        report = f.adapt()
        self.assertFalse(report['publication_ready'])
        rows = [json.loads(s) for s in (f.out / 'rows_sweep_curve' / f.inst / (f.ids['candidate'] + '.jsonl')).read_text().splitlines()]
        self.assertEqual(len(rows), 15)
        self.assertFalse(rows[-1]['milp']['optimal'])
        self.assertEqual(rows[-1]['adapter']['solution_class'], 'accepted_milp_incumbent')
        self.assertFalse(rows[-1]['adapter']['complete_optimal_grid'])
        self.assertTrue(any(i['kind'] == 'partial_or_unproved_grid' for i in report['issues']))

    def test_missing_cell_does_not_shrink_required_grid(self):
        f = self.fixture(missing={('candidate', 200)})
        report = f.adapt()
        self.assertFalse(report['publication_ready'])
        state = next(p for p in report['instances'][f.inst]['plans'] if p['set'] != 'giro')
        self.assertEqual(state['missing_levels'], [200])
        self.assertEqual(report['price_levels'], A.LEVELS)

    def test_all_proven_infeasible_candidate_may_be_excluded(self):
        f = self.fixture(extra='infeasible')
        report = f.adapt()
        self.assertTrue(report['scope_ready'], report['issues'])
        excluded = next(p for p in report['instances'][f.inst]['plans'] if p['plan_id'] == f.ids['infeasible'])
        self.assertEqual(excluded['status'], 'proved_infeasible_grid')
        self.assertFalse((f.out / 'rows_sweep_curve' / f.inst / (f.ids['infeasible'] + '.jsonl')).exists())

    def test_four_bus_plan_reported_and_excluded_from_fixed_fleet(self):
        f = self.fixture(extra='four_bus')
        report = f.adapt()
        self.assertTrue(report['scope_ready'], report['issues'])
        self.assertEqual(report['excluded_nonfive_plans'], 1)
        self.assertEqual(report['accepted_rows_exported'], 30)

    def test_stale_latest_attempt_blocks_old_success_and_replaces_output_safely(self):
        f = self.fixture()
        self.assertTrue(f.adapt()['scope_ready'])
        sentinel = f.out / 'rows_sweep_giro/sentinel.txt'; sentinel.parent.mkdir(); sentinel.write_text('historical baseline')
        prior = f.attempts[0]
        old = json.loads((prior / 'receipt.json').read_text())
        write(prior.parent / 'attempt_new/receipt.json', dict(old, status='running', started_unix=99.))
        report = f.adapt()
        self.assertFalse(report['publication_ready'])
        self.assertFalse(list((f.out / 'rows_sweep_curve').glob('*/*.jsonl')))
        self.assertTrue(list((f.out / 'adapter_history').glob('*/rows_sweep_curve/*/giro.jsonl')))
        self.assertEqual(sentinel.read_text(), 'historical baseline')

    def test_raw_cost_tamper_rejected_despite_accepted_flag(self):
        f = self.fixture()
        row, _, raw = f.native[('candidate', 0)]
        raw.write_text(json.dumps(dict(row, total_cost=1.)) + '\n')
        report = f.adapt()
        self.assertFalse(report['publication_ready'])
        self.assertTrue(any('checksum mismatch' in i.get('reason', '') for i in report['issues']))

    def test_exact_file_cannot_promote_timed_row(self):
        f = self.fixture(timed={('candidate', 200)})
        f.exact.append(copy.deepcopy(f.accepted[-1])); f.save_rows()
        report = f.adapt()
        self.assertFalse(report['publication_ready'])
        self.assertTrue(any('membership differs' in i.get('reason', '') for i in report['issues']))

    def test_joined_origin_loss_and_duplicate_rows_rejected(self):
        for corruption in ('origin', 'duplicate'):
            with self.subTest(corruption=corruption):
                f = self.fixture()
                if corruption == 'origin':
                    f.accepted[-1]['collection']['origins'] = []
                    f.exact[-1] = copy.deepcopy(f.accepted[-1])
                else:
                    f.accepted.append(copy.deepcopy(f.accepted[0]))
                f.save_rows()
                report = f.adapt()
                self.assertFalse(report['publication_ready'])

    def test_changed_judge_or_shape_blocks_publication(self):
        for which in ('judge', 'shape'):
            with self.subTest(which=which):
                f = self.fixture()
                target = f.judge if which == 'judge' else next((f.wave / 'root/prices').glob('*.shape.json'))
                target.write_text(target.read_text() + '\n')
                report = f.adapt()
                self.assertFalse(report['publication_ready'])

    def test_running_collection_cannot_reuse_old_joined_rows(self):
        f = self.fixture()
        write(f.directory / 'collection_receipt.json', dict(status='running'))
        report = f.adapt()
        self.assertFalse(report['publication_ready'])
        self.assertEqual(report['accepted_rows_exported'], 0)

    def test_all_nine_required_by_default_and_unknown_outputs_protected(self):
        f = self.fixture()
        report = f.adapt(A.NINE)
        self.assertFalse(report['publication_ready'])
        self.assertEqual(len(report['requested_instances']), 9)
        unknown = f.root / 'unowned'
        (unknown / 'rows_sweep_curve').mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, 'not owned'):
            A.adapt(f.collections, unknown, [f.manifest], f.wave, [f.inst])

    def test_complete_all_nine_campaign_is_publication_ready(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        fixtures = [Fixture(root, inst=inst) for inst in A.NINE]
        f = fixtures[0]
        report = A.adapt(f.collections, f.out, [x.manifest for x in fixtures], f.wave)
        self.assertTrue(report['publication_ready'], report['issues'])
        self.assertTrue(report['full_campaign_scope'])
        self.assertEqual(report['accepted_rows_exported'], 9 * 2 * 15)

    def test_complete_giro_only_campaign_is_valid_null_result(self):
        temporary = tempfile.TemporaryDirectory(); self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        fixtures = [Fixture(root, inst=inst, giro_only=True) for inst in A.NINE]
        f = fixtures[0]
        report = A.adapt(f.collections, f.out, [x.manifest for x in fixtures], f.wave)
        self.assertTrue(report['publication_ready'], report['issues'])
        self.assertEqual(report['accepted_rows_exported'], 9 * 15)
        for state in report['instances'].values():
            self.assertTrue(state['no_alternative_plan_found'])
            self.assertEqual(state['eligible_plans'], ['giro'])
        with (f.out / 'runs_table_curve.csv').open() as stream:
            runs = list(csv.DictReader(stream))
        self.assertEqual(len(runs), 18)
        self.assertTrue(all(r['latest_attempt_authenticated'] == '1' and r['in_pool'] == 'giro' for r in runs))
        write(fixtures[0].attempts[0].parent / 'attempt_999_r0/receipt.json',
              dict(task=fixtures[0].tasks[0], started_unix=999., status='running'))
        blocked = A.adapt(f.collections, f.out, [x.manifest for x in fixtures], f.wave)
        self.assertFalse(blocked['publication_ready'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
