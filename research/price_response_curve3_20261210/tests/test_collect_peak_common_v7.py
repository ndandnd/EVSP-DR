"""Peak-grid and common-pool driver checks; underlying v7 worker is tested separately."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

CODE=Path(__file__).resolve().parents[1]/'code'
sys.path.insert(0,str(CODE))
import collect_peak_common_v7 as P


class PeakTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.wave=Path(self.tmp.name);self.inst='toy_k05';self.out=self.wave/'collection'
        self.out.mkdir()
        csv_path=self.wave/'root/instances'/f'{self.inst}.csv';csv_path.parent.mkdir(parents=True)
        csv_path.write_text('count_trip_id\n1\n2\n3\n')
        self.records=[{'trips':[1,2]},{'trips':[3]}]
        seed=self.wave/'root/seeds'/f'giro_{self.inst}.json';P.C.atomic_json(seed,self.records)
        self.manifests={};self.tasks={}
        for group,families in [('footprint',['fpC']),('peak',list(P.WINDOWS))]:
            tasks=[]
            for family in families:
                task=dict(id=f'{group}/{family}',inst=self.inst,k=5,runs_dir='runs',csv_sha256=P.C.sha(csv_path),
                    seeds_sha256=P.C.sha(seed),charge_curve='giro',price_id=f'{family}-{self.inst}_100',max_trip2trip=57)
                tasks.append(task);self.tasks[family]=task
            path=self.wave/f'{group}.json'
            P.C.atomic_json(path,dict(tasks=tasks,solver_tree_sha256='solver',runner_sha256='runner'))
            self.manifests[group]=path
            for task in tasks:self.attempt(task,path)
        self.price_dir=self.wave/'root/prices';self.price_dir.mkdir()
        base=[dict(station=s,time_block=h,cost=2.) for s in sorted(P.STATIONS) for h in range(25)]
        self.write_price('fpC-'+self.inst+'_000',base)
        for family,(start,end) in P.WINDOWS.items():
            shape={s:[float(start<=h<end) for h in range(25)] for s in P.STATIONS}
            for level in P.LEVELS:
                pid=f'{family}-{self.inst}_{level:03d}'
                rows=[dict(r,cost=r['cost']*(1+level/100*shape[r['station']][r['time_block']])) for r in base]
                self.write_price(pid,rows)
                P.C.atomic_json(self.price_dir/(pid+'.shape.json'),dict(family=family+'-'+self.inst,theta=level/100,shape=shape))
        self.args=argparse.Namespace(out=self.out,wave=self.wave,judge=self.wave/'judge.py',
            footprint_manifest=[self.manifests['footprint']],peak_manifest=[self.manifests['peak']],
            inst=[self.inst],max_variants=64,seconds=1,workers=1)
        self.calls=[]

    def write_price(self,pid,rows):
        with (self.price_dir/(pid+'.csv')).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=['time_block','station','cost']);writer.writeheader();writer.writerows(rows)

    def attempt(self,task,manifest,name='a',stamp=1,status='verified',records=None):
        ap=self.wave/'runs'/task['id']/f'attempt_{name}'
        P.C.atomic_json(ap/'solve/summary.json',{'fixture':True})
        records=self.records if records is None else records
        selected=ap/'solve/selected_routes.json';P.C.atomic_json(selected,records)
        verification=ap/'validate_mip/verification.json'
        P.C.atomic_json(verification,dict(summary_sha256=P.C.sha(ap/'solve/summary.json')))
        P.C.atomic_json(ap/'receipt.json',dict(started_unix=stamp,status=status,task=task,
            manifest_sha256=P.C.sha(manifest),solver_tree_sha256='solver',source='runner',
            validation=dict(mip=dict(selection_sha256=P.C.sha(selected),verification_sha256=P.C.sha(verification),outcome='validated'))))
        return ap

    def fake_cost(self,**kw):
        self.calls.append(kw)
        cells=[dict(price_id=p['id'],status='accepted',join_eligible=True,optimal=i!=0,
                    accepted_row=dict(inst=kw['inst'],price_id=p['id'],accepted=True)) for i,p in enumerate(kw['prices'])]
        return dict(cells=cells,complete_accepted=True,complete_optimal=False,technical_failure=False,comparison_ready=False)

    def run_driver(self):
        judge=SimpleNamespace(context=lambda *a:({},None),ctp=None,EB=SimpleNamespace(DEPOT='PARX'))
        with patch.dict(os.environ,PR_DATA=str(self.wave),PR_WCP=str(self.wave)), \
             patch.object(P,'source_snapshot',return_value={'fixture':True}), \
             patch.object(P.C,'load_judge',return_value=judge), \
             patch.object(P.C,'materialize_records',side_effect=lambda seq,*a:[{'trips':s} for s in seq]), \
             patch.object(P,'cost_plan',side_effect=self.fake_cost):
            return P.execute(self.args)

    def test_grid_exactly_eighteen_and_documented_windows(self):
        grid=P.peak_prices(self.wave,self.inst)
        self.assertEqual(len(grid),18);self.assertEqual(len({p['id'] for p in grid}),18)
        self.assertEqual({(p['family'],p['surcharge_percent']) for p in grid},
                         {(f,l) for f in P.WINDOWS for l in P.LEVELS})
        for p in grid:self.assertEqual(p['sha256'],P.C.sha(self.price_dir/(p['id']+'.csv')))
        P.check_grid_files(self.wave,self.inst,grid)
        shape=self.price_dir/(grid[0]['id']+'.shape.json')
        shape.write_text(shape.read_text()+' ')
        with self.assertRaises(ValueError):P.check_grid_files(self.wave,self.inst,grid)

    def test_missing_price_and_wrong_shape_fail(self):
        path=self.price_dir/f'pk08-{self.inst}_010.shape.json'
        doc=json.loads(path.read_text());doc['shape']['PARX'][6]=0;P.C.atomic_json(path,doc)
        with self.assertRaises(ValueError):P.peak_prices(self.wave,self.inst)
        path.unlink()
        with self.assertRaises(FileNotFoundError):P.peak_prices(self.wave,self.inst)

    def test_wrong_price_multiplier_fails(self):
        path=self.price_dir/f'pk12-{self.inst}_100.csv'
        path.write_text(path.read_text().replace('4.0','3.0'))
        with self.assertRaises(ValueError):P.peak_prices(self.wave,self.inst)

    def test_all_family_origins_merge_in_one_common_pool(self):
        sources,instances,_=P.common_sources([self.manifests['footprint']],[self.manifests['peak']],self.wave,{self.inst})
        plans,_=P.C.merge_variants(sources,instances,64)
        self.assertEqual(len(plans),1)
        self.assertEqual({o['build_family'] for o in plans[0]['origins']},{'fpC','pk08','pk12','pk18'})
        self.assertEqual({o['candidate_group'] for o in plans[0]['origins']},{'footprint','peak'})

    def test_missing_family_registration_fails(self):
        path=self.manifests['peak'];doc=json.loads(path.read_text());doc['tasks']=doc['tasks'][:-1];P.C.atomic_json(path,doc)
        with self.assertRaises(ValueError):P.common_sources([self.manifests['footprint']],[path],self.wave,{self.inst})

    def test_new_running_attempt_blocks_old_selection(self):
        self.attempt(self.tasks['pk18'],self.manifests['peak'],'new',2,'running')
        self.assertEqual(self.run_driver(),75);self.assertEqual(self.calls,[])
        self.assertEqual((self.out/'accepted_rows.jsonl').read_text(),'')

    def test_failed_attempt_does_not_fall_back(self):
        self.attempt(self.tasks['pk18'],self.manifests['peak'],'new',2,'timeout')
        self.assertEqual(self.run_driver(),2);self.assertEqual(self.calls,[])
        self.assertEqual(json.loads((self.out/'collection_receipt.json').read_text())['status'],'build_authentication_failed')

    def test_tampered_selection_blocks_common_pool(self):
        path=self.wave/'runs/peak/pk18/attempt_a/solve/selected_routes.json'
        P.C.atomic_json(path,[{'trips':[1,2,3]}])
        self.assertEqual(self.run_driver(),2);self.assertEqual(self.calls,[])

    def test_full_driver_costs_every_unique_plan_at_same_eighteen_cells(self):
        self.attempt(self.tasks['pk18'],self.manifests['peak'],'new',2,records=[{'trips':[1]},{'trips':[2,3]}])
        self.assertEqual(self.run_driver(),0);self.assertEqual(len(self.calls),2)
        self.assertEqual([p['id'] for p in self.calls[0]['prices']],[p['id'] for p in self.calls[1]['prices']])
        self.assertTrue(all(c['charge_curve']=='giro' and c['threads']==1 for c in self.calls))
        rows=[json.loads(x) for x in (self.out/'accepted_rows.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows),36)
        self.assertTrue(all(r['collection']['comparison_ready'] for r in rows))
        self.assertTrue(all(r['collection']['fleet_scope']=='fleet_2' and not r['collection']['matches_target_fleet'] for r in rows))
        self.assertEqual(len((self.out/'exact_cost_rows.jsonl').read_text().splitlines()),34)
        snapshot=json.loads((self.out/'pool_snapshot.json').read_text())
        self.assertEqual(len(snapshot['plans']),2)
        self.assertTrue(any(o['candidate_group']=='giro_comparator' for p in snapshot['plans'] for o in p['origins']))

    def test_fifteen_cell_subset_is_not_complete_peak_grid(self):
        grid=P.peak_prices(self.wave,self.inst)
        result=self.fake_cost(inst=self.inst,prices=grid[:15])
        outcome=dict(inst=self.inst,plan_id='plan',fleet=5,target_k=5,origins=[],costing=result)
        rows,_=P.joined_rows([outcome],{self.inst:grid},True)
        self.assertEqual(len(rows),15);self.assertFalse(outcome['complete_accepted_grid'])
        self.assertTrue(all(not r['collection']['comparison_ready'] for r in rows))

    def test_consistency_failure_rows_are_not_joined(self):
        grid=P.peak_prices(self.wave,self.inst);result=self.fake_cost(inst=self.inst,prices=grid)
        result.update(complete_accepted=False,technical_failure=True)
        for cell in result['cells']:cell['join_eligible']=False
        outcome=dict(inst=self.inst,plan_id='plan',fleet=5,target_k=5,origins=[],costing=result)
        self.assertEqual(P.joined_rows([outcome],{self.inst:grid},True),([],[]))

    def test_duplicate_worker_cells_rejected(self):
        grid=P.peak_prices(self.wave,self.inst);result=self.fake_cost(inst=self.inst,prices=grid)
        result['cells'].append(result['cells'][0])
        outcome=dict(inst=self.inst,plan_id='plan',fleet=5,target_k=5,origins=[],costing=result)
        with self.assertRaises(ValueError):P.joined_rows([outcome],{self.inst:grid},True)


if __name__=='__main__':unittest.main(verbosity=2)
