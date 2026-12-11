"""Hermetic subprocess tests for cost_plan_v7; no Gurobi, cluster or input dataset."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest

sys.dont_write_bytecode = True
WORKER = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'code/cost_plan_v7.py'
spec = importlib.util.spec_from_file_location('tested_cost_worker', WORKER)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)

FAKE_JUDGE = r'''
import argparse, hashlib, json, os, signal, sys, time
from pathlib import Path
import fake_helper
VERSION = 7

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    p=argparse.ArgumentParser()
    for k in ('inst','blocks','prices','out','charge-curve','max-trip2trip','fee','reserve','choice','dh-scale','trip-scale','seconds','threads'):
        p.add_argument('--'+k, required=True)
    a=p.parse_args()
    out=Path(a.out)
    root=Path(os.environ['PR_ROOT'])
    count=Path(os.environ['COST_TEST_COUNTER'])
    n=int(count.read_text())+1 if count.exists() else 1
    count.write_text(str(n))
    (out.parent/'pid.txt').write_text(str(os.getpid()))
    kind=fake_helper.CASES.get(a.prices, fake_helper.KIND)
    if kind == 'missing': return
    if kind == 'partial_all':
        out.write_text('{"partial":')
        time.sleep(5)
        return
    if kind == 'partial_once' and n == 1:
        out.write_text('{"partial":')
        time.sleep(5)
        return
    if kind == 'signal':
        out.write_text('{"partial":')
        os.kill(os.getppid(), signal.SIGTERM)
        time.sleep(5)
        return
    routes=json.loads(Path(a.blocks).read_text())
    seq=sorted(tuple(r['trips']) for r in routes)
    kw=[371.5,357.,342.5,328.,313.5,299.,284.5,270.,150.,120.]
    physics=dict(charge_curve=a.charge_curve,max_trip2trip=float(a.max_trip2trip),battery_kwh=240.,depot_kw=60.,start_full=True)
    if a.charge_curve == 'giro':
        physics.update(terminal_kw='GIRO curve',curve_kw=kw,curve_kw_3127L=kw[:7]+[271.]+kw[8:],
                       curve_semantics='STEP: band (10(k-1),10k] % at P_k; session minutes = F(s1) - F(s0)')
    else: physics['terminal_kw']=240.
    row=dict(v=7,inst=a.inst,blocks=a.blocks,source=a.blocks,source_sha256=sha(a.blocks),
             sequences_key=hashlib.sha256(json.dumps(seq).encode()).hexdigest()[:16],buses=len(routes),
             price_id=a.prices,prices_sha256=sha(root/'prices'/f'{a.prices}.csv'),choice=a.choice,
             fee=float(a.fee),reserve=float(a.reserve),dh_scale=float(a.dh_scale),trip_scale=float(a.trip_scale),night='none',
             physics=physics,accepted=True,replay_valid=True,exact_once=True,service_exact_once=True,
             plug_overload_minutes=0,day_matches_model=True,acceptance_failures=[],
             total_cost=12.5,day_cost_replay=12.5,schedule=routes,
             milp=dict(status=2,optimal=True,sol_count=1,objective=12.5,day_cost=12.5,bound=12.5,mip_gap=0.))
    if kind == 'incumbent': row['milp'].update(status=9,optimal=False,bound=10.,mip_gap=.2)
    if kind in ('infeasible','no_incumbent'):
        row.update(accepted=False,replay_valid=False,exact_once=None,service_exact_once=None,
                   day_matches_model=None,plug_overload_minutes=None,acceptance_failures=['replay_invalid'])
        row['milp'].update(status=3 if kind=='infeasible' else 9,optimal=False,sol_count=0,objective=None,day_cost=None,bound=None,mip_gap=None)
        row.pop('total_cost');row.pop('day_cost_replay')
    if kind == 'rejected': row.update(accepted=False,replay_valid=False,acceptance_failures=['replay_invalid'])
    if kind == 'wrong_inst': row['inst']='wrong'
    if kind == 'wrong_price': row['price_id']='wrong'
    if kind == 'wrong_plan': row['source_sha256']='0'*64
    if kind == 'wrong_physics': row['physics']['depot_kw']=240.
    if kind == 'wrong_cost': row['total_cost']=11.
    if kind == 'nan': row['total_cost']=float('nan')
    if kind == 'bad_exact_once': row['service_exact_once']=False
    if kind == 'bad_overload': row['plug_overload_minutes']=1
    if kind == 'bad_bill': row['day_matches_model']=False
    if kind == 'bad_optimal': row['milp']['status']=9
    if kind == 'bad_bound': row['milp']['bound']=0.
    if kind == 'bad_start_full': row['physics']['start_full']=1
    if kind == 'wrong_schedule': row['schedule']=[dict(trips=[999])]
    text=json.dumps(row)+'\n'
    out.write_text(text*2 if kind=='duplicate' else text.rstrip('\n') if kind=='truncated' else text)
    if kind == 'mutate_helper':
        with Path(fake_helper.__file__).open('a') as f:f.write('\n# changed during execution\n')
    if kind == 'mutate_price':
        with (root/'prices'/f'{a.prices}.csv').open('a') as f:f.write('\n')
    if kind == 'process_failed': raise SystemExit(17)

if __name__=='__main__':main()
'''


class CostPlanTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for directory in ('inputs/instances', 'inputs/prices', 'data', 'wcp', 'judge'):
            (self.root / directory).mkdir(parents=True)
        self.plan = self.root / 'plan.json'
        self.plan.write_text(json.dumps([dict(trips=[1,2],route_nodes=['PARX_0',1,2,'PARX_0'],
                                             charging_stops={'stations':[],'cst':[],'cet':[],'kwh':[]})]))
        (self.root/'inputs/instances/toy.csv').write_text('instance\n')
        (self.root/'data/Ref_dict.csv').write_text('reference\n')
        (self.root/'data/par_ref_dhd.csv').write_text('deadhead\n')
        self.judge=self.root/'judge/judge.py'; self.judge.write_text(FAKE_JUDGE)
        self.helper=self.root/'judge/fake_helper.py'
        self.mode('ok')
        self.counter=self.root/'calls.txt'
        self.env=dict(PR_ROOT=str(self.root/'inputs'),PR_DATA=str(self.root/'data'),
                      PR_WCP=str(self.root/'wcp'),COST_TEST_COUNTER=str(self.counter))
        self.out=self.root/'result'
        self.prices=[]
        self.add_price('p0')

    def mode(self, kind, **cases):
        self.helper.write_text('KIND='+repr(kind)+'\nCASES='+repr(cases)+'\n')

    def add_price(self, name):
        path=self.root/'inputs/prices'/f'{name}.csv';path.write_text('tariff,'+name+'\n')
        path.with_suffix('.shape.json').write_text('{"family":"fixture","theta":0,"shape":{}}\n')
        self.prices.append(dict(id=name,sha256=worker.sha(path)))

    def cost(self, **kwargs):
        return worker.cost_plan(judge=self.judge,inst='toy',plan_path=self.plan,prices=self.prices,
                                out_dir=self.out,env=self.env,**kwargs)

    def accepted(self):
        return [json.loads(line) for line in (self.out/'accepted_rows.jsonl').read_text().splitlines()]

    def test_optimal_incumbent_and_authenticated_resume(self):
        self.mode('ok',p1='incumbent');self.add_price('p1')
        first=self.cost()
        self.assertTrue(first['complete_accepted']);self.assertFalse(first['complete_optimal'])
        self.assertFalse(first['comparison_ready']);self.assertFalse(first['technical_failure'])
        self.assertEqual([c['solution_class'] for c in first['cells']],['fixed_sequence_optimum','accepted_milp_incumbent'])
        self.assertEqual(first['cells'][1]['native_bound'],10.)
        self.assertEqual(first['cells'][1]['native_mip_gap'],.2)
        self.assertEqual(len(self.accepted()),2)
        second=self.cost()
        self.assertTrue(all(c['reused'] for c in second['cells']))
        self.assertEqual(self.counter.read_text(),'2')
        for cell in second['cells']:
            self.assertTrue(Path(cell['receipt_path']).is_file());self.assertTrue(Path(cell['raw_path']).is_file())

    def test_complete_fifteen_cell_grid(self):
        for i in range(1,15):self.add_price('p'+str(i))
        got=self.cost(charge_curve='none')
        self.assertTrue(got['comparison_ready']);self.assertTrue(got['complete_optimal'])
        self.assertFalse(got['global_optimality_claim']);self.assertEqual(len(self.accepted()),15)

    def test_wrong_rows_fail_and_raw_is_retained(self):
        for kind in ('wrong_inst','wrong_price','wrong_plan','wrong_physics','wrong_cost','nan','bad_exact_once',
                     'bad_overload','bad_bill','bad_optimal','bad_bound','bad_start_full','wrong_schedule','duplicate','truncated','process_failed','missing'):
            with self.subTest(kind=kind):
                self.mode(kind)
                got=self.cost()
                self.assertFalse(got['complete_accepted']);self.assertTrue(got['technical_failure'])
                self.assertEqual(self.accepted(),[])
                cell=got['cells'][0]
                self.assertTrue(Path(cell['receipt_path']).is_file())
                if kind!='missing':self.assertTrue(Path(cell['raw_path']).is_file())

    def test_raw_and_receipt_tampering_never_reuses(self):
        first=self.cost();cell=first['cells'][0]
        Path(cell['raw_path']).write_text('{"tampered":true}\n')
        second=self.cost()
        self.assertFalse(second['cells'][0]['reused']);self.assertEqual(self.counter.read_text(),'2')
        receipt=Path(second['cells'][0]['receipt_path']);doc=json.loads(receipt.read_text());doc['ended_unix']=0
        receipt.write_text(json.dumps(doc))
        third=self.cost()
        self.assertFalse(third['cells'][0]['reused']);self.assertEqual(self.counter.read_text(),'3')
        self.assertEqual(len(list((self.out/'cells').rglob('raw_rows.jsonl'))),3)

    def test_aggregate_tampering_rebuilds_from_authenticated_cells(self):
        self.cost();(self.out/'accepted_rows.jsonl').write_text('tampered\n')
        got=self.cost()
        self.assertTrue(got['cells'][0]['reused']);self.assertEqual(self.counter.read_text(),'1')
        self.assertEqual(self.accepted()[0]['price_id'],'p0')

    def test_stale_sources_and_stale_supplied_provenance(self):
        snapshot=worker.source_snapshot(self.judge,self.env,None)
        self.cost(judge_provenance=snapshot)
        with self.helper.open('a') as stream:stream.write('# changed\n')
        refused=self.cost(judge_provenance=snapshot)
        self.assertEqual(refused['status'],'preflight_failed');self.assertTrue(refused['technical_failure'])
        self.assertEqual(self.accepted(),[]);self.assertEqual(self.counter.read_text(),'1')
        current=self.cost()
        self.assertFalse(current['cells'][0]['reused']);self.assertEqual(self.counter.read_text(),'2')

    def test_sources_and_inputs_changed_during_judge_fail(self):
        for kind in ('mutate_helper','mutate_price'):
            with self.subTest(kind=kind):
                self.mode(kind)
                got=self.cost()
                self.assertTrue(got['technical_failure']);self.assertEqual(self.accepted(),[])
                self.assertEqual(got['cells'][0]['status'],'invalid')

    def test_timeout_partial_is_not_reused_and_child_reaped(self):
        self.mode('partial_once')
        first=self.cost(wall_seconds=.15)
        cell=first['cells'][0]
        self.assertEqual(cell['status'],'timeout');self.assertEqual(self.accepted(),[])
        self.assertEqual(Path(cell['raw_path']).read_text(),'{"partial":')
        pid=int((Path(cell['raw_path']).parent/'pid.txt').read_text())
        with self.assertRaises(ProcessLookupError):os.kill(pid,0)
        second=self.cost(wall_seconds=.15)
        self.assertTrue(second['complete_accepted']);self.assertFalse(second['cells'][0]['reused'])
        self.assertEqual(cell['fingerprint_sha256'],second['cells'][0]['fingerprint_sha256'])
        self.assertEqual(self.counter.read_text(),'2')

    def test_sigterm_preserves_partial_and_stops_next_cell(self):
        self.mode('signal');self.add_price('p1')
        got=self.cost()
        self.assertEqual(got['status'],'interrupted')
        self.assertEqual([c['status'] for c in got['cells']],['timeout','not_run'])
        self.assertEqual(self.accepted(),[])
        pid=int((Path(got['cells'][0]['raw_path']).parent/'pid.txt').read_text())
        with self.assertRaises(ProcessLookupError):os.kill(pid,0)

    def test_infeasible_accepted_contradiction_suppresses_joins(self):
        self.mode('ok',p1='infeasible');self.add_price('p1')
        got=self.cost()
        self.assertEqual(got['status'],'consistency_failed');self.assertTrue(got['consistency_failure'])
        self.assertTrue(got['technical_failure']);self.assertEqual(self.accepted(),[])
        self.assertTrue(all(c['join_eligible'] is False for c in got['cells']))
        self.assertTrue(all(Path(c['raw_path']).exists() for c in got['cells']))

    def test_infeasible_is_explicit_and_no_incumbent_retries(self):
        self.mode('infeasible')
        got=self.cost();self.assertEqual(got['cells'][0]['status'],'infeasible')
        self.assertNotIn('total_cost',got['cells'][0]);self.assertEqual(self.accepted(),[])
        self.assertTrue(self.cost()['cells'][0]['reused'])
        self.mode('no_incumbent')
        got=self.cost();self.assertEqual(got['cells'][0]['status'],'no_incumbent')
        self.assertFalse(self.cost()['cells'][0]['reused'])

    def test_rejected_incumbent_is_technical_failure_and_not_reused(self):
        self.mode('rejected')
        first=self.cost()
        self.assertEqual(first['cells'][0]['status'],'rejected')
        self.assertTrue(first['technical_failure']);self.assertEqual(self.accepted(),[])
        self.assertTrue(Path(first['cells'][0]['raw_path']).is_file())
        second=self.cost()
        self.assertFalse(second['cells'][0]['reused']);self.assertEqual(self.counter.read_text(),'2')

    def test_missing_price_and_budget_changes(self):
        self.add_price('p1');(self.root/'inputs/prices/p1.csv').unlink()
        first=self.cost()
        self.assertEqual([c['status'] for c in first['cells']],['accepted','input_failed'])
        self.assertFalse(first['comparison_ready']);self.assertNotIn('total_cost',first['cells'][1])
        second=self.cost(seconds=301)
        self.assertFalse(second['cells'][0]['reused'])

    def test_threaded_shutdown_reaps_active_judges_and_blocks_new_launches(self):
        # Fresh module gives this test an isolated permanent shutdown latch.
        spec=importlib.util.spec_from_file_location('shutdown_worker',WORKER)
        isolated=importlib.util.module_from_spec(spec);spec.loader.exec_module(isolated)
        self.mode('partial_all')
        snapshot=isolated.source_snapshot(self.judge,self.env,None)
        def run(index):
            env=dict(self.env,COST_TEST_COUNTER=str(self.root/f'counter{index}.txt'))
            return isolated.cost_plan(judge=self.judge,inst='toy',plan_path=self.plan,prices=self.prices,
                out_dir=self.root/f'thread{index}',env=env,judge_provenance=snapshot)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(run,i) for i in range(2)]
            deadline=time.monotonic()+5
            while len([p for p in self.root.glob('thread*/cells/*/attempt_*/raw_rows.jsonl') if p.read_text() == '{"partial":']) < 2:
                self.assertLess(time.monotonic(),deadline,'fake judges did not start')
                time.sleep(.01)
            killed=isolated.terminate_active_judges()
            results=[f.result(timeout=3) for f in futures]
        self.assertEqual(len(killed),2)
        for got in results:
            self.assertEqual(got['status'],'interrupted')
            self.assertEqual(got['cells'][0]['status'],'timeout')
            self.assertEqual(Path(got['cells'][0]['raw_path']).read_text(),'{"partial":')
        for pid in killed:
            with self.assertRaises(ProcessLookupError):os.kill(pid,0)
        blocked=run(2)
        self.assertEqual(blocked['status'],'interrupted')
        self.assertFalse((self.root/'counter2.txt').exists())

    def test_existing_python_environment_options_are_overridden_safely(self):
        self.env.update(PYTHONDONTWRITEBYTECODE='0',PYTHONNOUSERSITE='0')
        got=self.cost()
        self.assertTrue(got['complete_accepted']);self.assertFalse(got['technical_failure'])

    def test_judge_import_failure_has_durable_failure_summary(self):
        self.helper.unlink()
        got=self.cost()
        self.assertEqual(got['status'],'preflight_failed')
        self.assertTrue(got['technical_failure']);self.assertEqual(self.accepted(),[])
        self.assertIn('judge provenance probe failed',got['reason'])
        self.assertEqual(json.loads((self.out/'summary.json').read_text()),got)
        self.assertFalse(self.counter.exists())

    def test_duplicate_requested_price_refuses(self):
        self.prices.append(self.prices[0])
        got=self.cost()
        self.assertEqual(got['status'],'preflight_failed');self.assertEqual(self.accepted(),[])
        self.assertFalse(self.counter.exists())

    def test_plan_lock_does_not_overwrite_active_owner(self):
        self.out.mkdir()
        (self.out/'summary.json').write_text('{"owner":1}\n')
        with worker.exclusive(self.out):
            with self.assertRaises(BlockingIOError):self.cost()
        self.assertEqual(json.loads((self.out/'summary.json').read_text()),{'owner':1})


if __name__=='__main__':
    unittest.main(argv=[sys.argv[0]],verbosity=2)
