"""Own-mask preparation and four-cell diagnostic gates; real masks, mocked costing."""
import copy
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

CODE=Path(__file__).resolve().parents[1]/'code'
sys.path.insert(0,str(CODE))
import prepare_curve_own as PREP
import run_curve_go_nogo as GO
from curve_tariff_masks import sha


class OwnPipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.inst='C_c2_k05'
        self.wave=self.root/'wave';self.adapter=self.root/'adapter';self.out=self.root/'prepared';self.diag=self.root/'diagnostic'
        self.price_dir=self.wave/'root/prices';self.price_dir.mkdir(parents=True)
        self.rows_dir=self.adapter/'rows_sweep_curve'/self.inst;self.rows_dir.mkdir(parents=True)
        self.stations=['2190L','4808','7880C','JON_A','3127L','PARX']
        self.flat=f'fpC-{self.inst}_000'
        with (self.price_dir/(self.flat+'.csv')).open('w') as stream:
            writer=csv.DictWriter(stream,fieldnames=['time_block','station','cost']);writer.writeheader()
            writer.writerows(dict(time_block=h,station=s,cost=.1) for s in self.stations for h in range(25))
        shape={s:[float(s=='2190L' and h==3) for h in range(25)] for s in self.stations}
        (self.price_dir/f'fpC-{self.inst}_100.shape.json').write_text(json.dumps({'shape':shape}))
        (self.price_dir/f'ofC-{self.inst}_005.csv').write_text('historical own tariff; preserve\n')
        (self.price_dir/f'ugC-{self.inst}_005.csv').write_text('historical union tariff; preserve\n')
        self.original_prices={p.name:p.read_bytes() for p in self.price_dir.iterdir()}
        self.gen=self.make_row('1'*64,10.,'mip',59.8,60.2,'JON_A_0',5.)
        self.giro=self.make_row('2'*64,20.,'giro_fixed_duties',180.,181.,'2190L_0',8.)
        self.rows={'generated':self.gen,'giro':self.giro}
        self.ready=self.root/'pipeline_receipt.json';self.sync_inputs()
        self.calls=[];self.mode='optimal'

    def make_row(self,pid,cost,kind,start,end,station,kwh):
        plan=self.root/(pid+'.json')
        records=[dict(trips=[i],charging_stops=dict(stations=[station] if i==0 else [],
            cst=[start] if i==0 else [],cet=[end] if i==0 else [],kwh=[kwh] if i==0 else [])) for i in range(5)]
        plan.write_text(json.dumps(records))
        return dict(v=7,inst=self.inst,price_id=self.flat,source=str(plan),source_sha256=sha(plan),
            accepted=True,replay_valid=True,exact_once=True,service_exact_once=True,day_matches_model=True,
            plug_overload_minutes=0,acceptance_failures=[],fee=0,reserve=36,buses=5,schedule=records,charged_kwh=kwh,
            physics=dict(charge_curve='giro',depot_kw=60,battery_kwh=240,max_trip2trip=57,start_full=True),
            milp=dict(optimal=True,status=2,day_cost=cost),collection=dict(plan_id=pid,
            origins=[dict(source_kind=kind,build_price=f'fpC-{self.inst}_050')]))

    def sync_inputs(self):
        outputs={}
        for name,row in self.rows.items():
            path=self.rows_dir/(name+'.jsonl');path.write_text(json.dumps(row)+'\n')
            outputs[str(path.relative_to(self.adapter))]=sha(path)
        report=self.adapter/'adapter_report.json'
        report.write_text(json.dumps(dict(publication_ready=True,output_sha256=outputs)))
        self.ready.write_text(json.dumps(dict(status='verified',adapter_report_sha256=sha(report))))

    def prepare(self):
        return PREP.prepare(self.adapter,self.ready,self.wave,self.out,[self.inst])

    def fake_cost(self,**kw):
        self.calls.append(kw)
        cells=[]
        for p in kw['prices']:
            accepted=self.mode not in {'unaccepted','timeout'}
            cells.append(dict(price_id=p['id'],status='accepted' if accepted else 'rejected' if self.mode=='unaccepted' else 'timeout',
                join_eligible=accepted,optimal=self.mode=='optimal',receipt_path=str(self.root/'cell.json'),
                accepted_row=dict(price_id=p['id'],accepted=accepted,milp=dict(exposure=2.,day_cost=11.,deadhead_kwh=4.))))
        return dict(cells=cells,complete_accepted=self.mode in {'optimal','incumbent'},
            complete_optimal=self.mode=='optimal',technical_failure=self.mode in {'unaccepted','timeout'})

    def diagnose(self):
        self.diag.mkdir(exist_ok=True)
        with patch.object(GO,'source_snapshot',return_value={'fixture':True}),patch.object(GO,'cost_plan',side_effect=self.fake_cost):
            return GO.run(self.out/'design_own_curve.json',self.inst,self.wave,self.root/'judge.py',self.diag)

    def assert_no_new_prices(self):
        self.assertFalse(list(self.price_dir.glob('ofG7-*')))
        self.assertFalse(list(self.price_dir.glob('ugG7-*')))

    def test_verified_pipeline_and_adapter_hash_required(self):
        for mode in ('pipeline_not_verified','adapter_not_ready','adapter_hash_wrong'):
            with self.subTest(mode=mode):
                self.sync_inputs()
                ready=json.loads(self.ready.read_text());report=self.adapter/'adapter_report.json'
                if mode=='pipeline_not_verified':ready['status']='incomplete'
                elif mode=='adapter_not_ready':
                    doc=json.loads(report.read_text());doc['publication_ready']=False;report.write_text(json.dumps(doc))
                    ready['adapter_report_sha256']=sha(report)
                else:ready['adapter_report_sha256']='0'*64
                self.ready.write_text(json.dumps(ready))
                with self.assertRaises(ValueError):self.prepare()
                self.assert_no_new_prices()

    def test_output_hash_and_unregistered_rows_rejected(self):
        path=self.rows_dir/'generated.jsonl';path.write_text(path.read_text()+' ')
        with self.assertRaises(ValueError):self.prepare()
        self.assert_no_new_prices();self.sync_inputs()
        (self.rows_dir/'extra.jsonl').write_text(json.dumps(self.gen)+'\n')
        with self.assertRaises(ValueError):self.prepare()
        self.assert_no_new_prices()

    def test_current_curve_winner_never_historical_or_constant(self):
        old=copy.deepcopy(self.gen);old['milp']['day_cost']=.01;old['physics']['charge_curve']='none'
        old['collection']['plan_id']='3'*64;self.rows['constant_control']=old;self.sync_inputs()
        historical=self.adapter/'rows_sweep_giro'/self.inst;historical.mkdir(parents=True)
        (historical/'cheap_old.jsonl').write_text(json.dumps(old)+'\n')
        design=self.prepare();case=design['instances'][self.inst]
        self.assertEqual(case['winner']['plan_id'],self.gen['collection']['plan_id'])
        self.assertEqual([list(c) for c in case['own_cells']],[['JON_A',0],['JON_A',1]])
        self.assertEqual(case['own_flat_charged_kwh'],5.)
        for name,contents in self.original_prices.items():self.assertEqual((self.price_dir/name).read_bytes(),contents)

    def test_real_own_union_masks_and_exact_four_diagnostic_tariffs(self):
        case=self.prepare()['instances'][self.inst]
        self.assertEqual(case['diagnostic_prices'],[f'{f}-{self.inst}_{l:03d}' for f in ('ofG7','ugG7') for l in (5,100)])
        own=json.loads((self.price_dir/f'ofG7-{self.inst}_005.shape.json').read_text())['shape']
        union=json.loads((self.price_dir/f'ugG7-{self.inst}_005.shape.json').read_text())['shape']
        self.assertEqual(sum(map(sum,own.values())),2.)
        self.assertEqual(sum(map(sum,union.values())),3.)
        self.assertEqual(union['2190L'][3],1.)
        self.assertEqual(self.diagnose(),0)
        self.assertEqual(len(self.calls),2)
        self.assertTrue(all([p['id'] for p in c['prices']]==case['diagnostic_prices'] for c in self.calls))
        report=json.loads((self.diag/'go_nogo.json').read_text())
        self.assertEqual(report['status'],'measured');self.assertEqual(len(report['rows']),8)
        self.assertTrue(all(r['fraction_of_flat_best_energy']==.4 for r in report['rows']))
        self.assertIn('no arbitrary numeric threshold',report['decision'])

    def test_same_plan_labels_deduplicated(self):
        self.gen['collection']['origins'].append(dict(source_kind='giro_fixed_duties'))
        self.sync_inputs();self.prepare()
        self.assertEqual(self.diagnose(),0);self.assertEqual(len(self.calls),1)
        report=json.loads((self.diag/'go_nogo.json').read_text())
        self.assertEqual(len(report['rows']),4)
        self.assertTrue(all(set(r['labels'])=={'flat_best','giro_fixed_duties'} for r in report['rows']))

    def test_unaccepted_and_timed_results_do_not_complete_measurement(self):
        self.prepare()
        for mode in ('unaccepted','timeout','incumbent'):
            with self.subTest(mode=mode):
                self.mode=mode
                self.assertEqual(self.diagnose(),2)
                report=json.loads((self.diag/'go_nogo.json').read_text())
                self.assertEqual(report['status'],'incomplete')
                if mode!='incumbent':self.assertEqual(report['rows'],[])
                else:self.assertTrue(all(r['optimal'] is False for r in report['rows']))

    def test_preparation_resume_preserves_prices_and_same_design(self):
        first=self.prepare()
        before={p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in self.price_dir.iterdir()}
        second=self.prepare()
        self.assertEqual(first,second)
        self.assertEqual(before,{p.name:(p.read_bytes(),p.stat().st_mtime_ns) for p in self.price_dir.iterdir()})
        self.assertEqual(self.diagnose(),0)
        first_report=(self.diag/'go_nogo.json').read_bytes()
        self.assertEqual(self.diagnose(),0)
        self.assertEqual(first_report,(self.diag/'go_nogo.json').read_bytes())
        self.assertEqual({c['out_dir'] for c in self.calls[:2]},{c['out_dir'] for c in self.calls[2:]})

    def test_stale_plan_rejected_before_any_new_prices(self):
        Path(self.gen['source']).write_text('changed source\n')
        with self.assertRaises(ValueError):self.prepare()
        self.assert_no_new_prices()

    def test_all_instance_sources_checked_before_any_price_creation(self):
        other='C_c4_k05';directory=self.adapter/'rows_sweep_curve'/other;directory.mkdir()
        report=self.adapter/'adapter_report.json';doc=json.loads(report.read_text())
        for name,original in self.rows.items():
            row=copy.deepcopy(original);row['inst']=other;row['price_id']=f'fpC-{other}_000'
            if name=='generated':row['source_sha256']='0'*64
            path=directory/(name+'.jsonl');path.write_text(json.dumps(row)+'\n')
            doc['output_sha256'][str(path.relative_to(self.adapter))]=sha(path)
        report.write_text(json.dumps(doc));self.ready.write_text(json.dumps(dict(status='verified',adapter_report_sha256=sha(report))))
        for suffix in ('000.csv','100.shape.json'):
            (self.price_dir/f'fpC-{other}_{suffix}').write_bytes((self.price_dir/f'fpC-{self.inst}_{suffix}').read_bytes())
        with self.assertRaises(ValueError):PREP.prepare(self.adapter,self.ready,self.wave,self.out,[self.inst,other])
        self.assert_no_new_prices()

    def test_stale_comparator_and_tariff_rejected_before_costing(self):
        self.prepare();path=Path(self.giro['source']);before=path.read_text();path.write_text('changed\n')
        with self.assertRaises(ValueError):self.diagnose()
        self.assertEqual(self.calls,[]);path.write_text(before)
        tariff=self.price_dir/f'ofG7-{self.inst}_005.csv';tariff.write_text(tariff.read_text()+'\n')
        with self.assertRaises(ValueError):self.diagnose()
        self.assertEqual(self.calls,[])

    def test_missing_or_wrong_diagnostic_tariff_identity_rejected(self):
        self.prepare();path=self.out/'design_own_curve.json';original=json.loads(path.read_text())
        for kind in ('missing','duplicate','wrong_level'):
            with self.subTest(kind=kind):
                doc=copy.deepcopy(original);prices=doc['instances'][self.inst]['diagnostic_prices']
                if kind=='missing':prices.pop()
                elif kind=='duplicate':prices[-1]=prices[0]
                else:prices[0]=f'ofG7-{self.inst}_010'
                path.write_text(json.dumps(doc));self.calls=[]
                with self.assertRaises(ValueError):self.diagnose()
                self.assertEqual(self.calls,[])

    def test_conflicting_same_id_alias_rejected(self):
        self.prepare();path=self.out/'design_own_curve.json';doc=json.loads(path.read_text())
        comps=doc['instances'][self.inst]['comparators']
        comps['giro_fixed_duties']['plan_id']=comps['flat_best']['plan_id']
        path.write_text(json.dumps(doc))
        with self.assertRaises(ValueError):self.diagnose()
        self.assertEqual(self.calls,[])


if __name__=='__main__':unittest.main(verbosity=2)
