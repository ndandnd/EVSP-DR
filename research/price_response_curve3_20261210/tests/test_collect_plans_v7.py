"""Collector source authentication and provenance tests; no solver calls."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

CODE=Path(__file__).resolve().parents[1]/'code'
sys.path.insert(0,str(CODE))
spec=importlib.util.spec_from_file_location('collector',CODE/'collect_plans_v7.py')
C=importlib.util.module_from_spec(spec);spec.loader.exec_module(C)


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.wave=Path(self.tmp.name);self.inst='toy_k02'
        csv=self.wave/'root/instances'/f'{self.inst}.csv';csv.parent.mkdir(parents=True)
        csv.write_text('count_trip_id\n1\n2\n3\n')
        self.task=dict(id='test/task',inst=self.inst,k=2,runs_dir='runs',csv_sha256=C.sha(csv),
                       charge_curve='giro',price_id='fp_000')
        self.man=self.wave/'manifest.json'
        C.atomic_json(self.man,dict(tasks=[self.task],solver_tree_sha256='solver',runner_sha256='runner'))

    def attempt(self,name='a',stamp=1,status='verified',records=None):
        ap=self.wave/'runs/test/task'/f'attempt_{name}'
        C.atomic_json(ap/'solve/summary.json',{'test':'summary'})
        records=records or [{'trips':[1,2]},{'trips':[2,3]}]
        sel=ap/'solve/selected_routes.json';C.atomic_json(sel,records)
        vp=ap/'validate_mip/verification.json';C.atomic_json(vp,dict(summary_sha256=C.sha(ap/'solve/summary.json')))
        receipt=dict(started_unix=stamp,status=status,task=self.task,manifest_sha256=C.sha(self.man),
            solver_tree_sha256='solver',source='runner',validation={'mip':dict(
                selection_sha256=C.sha(sel),verification_sha256=C.sha(vp),outcome='rejected')})
        C.atomic_json(ap/'receipt.json',receipt)
        return ap

    def read(self):return C.read_sources([self.man],self.wave)

    def test_latest_running_blocks_stale_success(self):
        self.attempt('old',1);self.attempt('new',2,'running')
        sources,_,events=self.read()
        self.assertEqual(sources,[]);self.assertEqual(events[0]['state'],'not_ready')

    def test_rejected_cover_is_candidate_not_dispatch(self):
        self.attempt(status='selection_rejected')
        sources,instances,events=self.read()
        self.assertEqual(len(sources),1)
        plans,reports=C.merge_variants(sources,instances,64)
        self.assertEqual(len(plans),2)
        self.assertTrue(all(sorted(t for s in p['sequences'] for t in s)==[1,2,3] for p in plans))
        self.assertEqual(sources[0]['origin']['generation_status'],'selection_rejected')

    def test_tampered_selection_not_admitted(self):
        ap=self.attempt();C.atomic_json(ap/'solve/selected_routes.json',[{'trips':[1,2,3]}])
        sources,_,events=self.read();self.assertFalse(sources)
        self.assertEqual(events[0]['state'],'authentication_failed')

    def test_changed_manifest_rejected(self):
        self.attempt();doc=json.loads(self.man.read_text());doc['note']='changed';C.atomic_json(self.man,doc)
        sources,_,events=self.read();self.assertFalse(sources)
        self.assertEqual(events[0]['state'],'authentication_failed')

    def test_failed_attempt_does_not_fall_back(self):
        self.attempt('old',1);self.attempt('new',2,'timeout')
        sources,_,events=self.read();self.assertFalse(sources)
        self.assertEqual(events[0]['state'],'technical_build_failure')

    def test_equivalent_plans_keep_origins_and_canonical_order(self):
        sources=[dict(inst=self.inst,records=[{'trips':[1,2]},{'trips':[3]}],origin={'kind':'mip'}),
                 dict(inst=self.inst,records=[{'trips':[3]},{'trips':[1,2]}],origin={'kind':'dive'})]
        plans,_=C.merge_variants(sources,{self.inst:{'target_trips':[1,2,3],'target_k':2}},64)
        self.assertEqual(len(plans),1);self.assertEqual(len(plans[0]['origins']),2)
        self.assertEqual(plans[0]['sequences'],[[1,2],[3]])

    def test_price_grid(self):
        self.assertEqual(C.LEVELS,(0,2,5,10,15,20,25,30,35,40,50,75,100,150,200))

    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError):C.inside(self.wave,'../other_project')


if __name__=='__main__':unittest.main()
