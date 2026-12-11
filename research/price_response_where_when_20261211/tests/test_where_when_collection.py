"""Common-pool and restart tests with authentic durable worker-cell schemas."""
import argparse
from collections import Counter
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

CODE=Path(__file__).resolve().parents[1]/'code'
sys.path.insert(0,str(CODE))
import where_when_common as U
import collect_where_when_v7 as P
import adapt_where_when as A
FROZEN=Path(os.environ.get('WHERE_WHEN_FROZEN_RELEASE',Path(__file__).resolve().parents[2]/'price_response_curve3_20261210'))
C,W=U.frozen(FROZEN)

class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.wave=Path(self.tmp.name)/'wave';self.inst='E_a7_k05';self.collections=Path(self.tmp.name)/'collections'
        self.out=self.collections/self.inst;self.out.mkdir(parents=True)
        self.judge=Path(self.tmp.name)/'judge.py';self.judge.write_text('VERSION=7\n')
        self.helper=Path(self.tmp.name)/'helper.py';self.helper.write_text('FROZEN=True\n')
        self.data=Path(self.tmp.name)/'data';self.data.mkdir()
        for n in U.DATA_SHA:(self.data/n).write_text(n+'\n')
        self.data_sha={n:U.sha(self.data/n) for n in U.DATA_SHA}
        ip=self.wave/'root/instances'/f'{self.inst}.csv';ip.parent.mkdir(parents=True);ip.write_text('count_trip_id\n'+''.join(f'{i}\n' for i in range(10)))
        self.records=[dict(trips=[i,i+1]) for i in range(0,10,2)]
        self.records[0]['charging_stops']=dict(stations=['2190L_0','4808_0','PARX_1'],kwh=[100.,80.,1000.])
        self.seed=self.wave/'root/seeds'/f'giro_{self.inst}.json';C.atomic_json(self.seed,self.records)
        self.price_dir=self.wave/'root/prices';self.price_dir.mkdir();prices=[]
        footprint={s:[float(s=='2190L' and h==6) for h in range(25)] for s in U.STATIONS}
        masks={'fpC':footprint,'fpS':{s:[float(s=='2190L')]*25 for s in U.STATIONS},'fpH':{s:[float(h==6) for h in range(25)] for s in U.STATIONS}}
        masks.update({f:{s:[float(lo<=h<hi) for h in range(25)] for s in U.STATIONS} for f,(lo,hi) in {'pk08':(6,11),'pk12':(10,15),'pk18':(16,21)}.items()})
        masks.update({f:{s:[float(s in selected)]*25 for s in U.STATIONS} for f,selected in [('pS1',['2190L']),('pS2',['2190L','4808'])]})
        for f,levels in U.FAMILIES.items():
            for level in levels:
                pid=f'{f}-{self.inst}_{level:03d}';p=self.price_dir/(pid+'.csv');sp=p.with_suffix('.shape.json')
                with p.open('w') as stream:
                    writer=csv.DictWriter(stream,fieldnames=['time_block','station','cost']);writer.writeheader()
                    writer.writerows(dict(time_block=h,station=s,cost=.0992*(1+level/100*masks[f][s][h])) for s in U.STATIONS for h in range(25))
                C.atomic_json(sp,dict(family=f'{f}-{self.inst}',theta=level/100,shape=masks[f]))
                prices.append(dict(id=pid,family=f,level_pct=level,sha256=U.sha(p),shape_sha256=U.sha(sp),path=str(p),shape_path=str(sp)))
        self.provenance=dict(judge=str(self.judge),judge_sha256=U.sha(self.judge),judge_version=7,python=sys.version.split()[0],
            helpers={'helper':dict(path=str(self.helper),sha256=U.sha(self.helper))},env=dict(PR_ROOT=str(self.wave/'root'),PR_DATA=str(self.data),PR_WCP=str(self.data)))
        self.tasks={};self.manifests=[]
        for group,families in {'footprint':['fpC'],'place_time':['fpS','fpH'],'peak':['pk08','pk12','pk18'],'ranked_station':['pS1','pS2']}.items():
            tasks=[]
            for f in families:
                for level in U.build_levels(self.inst)[f]:
                    task=dict(id=f'{f}/{level}',inst=self.inst,k=5,fleet_cap=7,runs_dir='runs',csv_sha256=U.sha(ip),seeds_sha256=U.sha(self.seed),
                        charge_curve='giro',price_id=f'{f}-{self.inst}_{level:03d}',prices_sha256=U.sha(self.price_dir/f'{f}-{self.inst}_{level:03d}.csv'),max_trip2trip=57,seed=True,seed_joint=True,giro_seconds=0,
                        arm='simple',master='cover',limits={'cg':10800,'dive':5400,'mip':1800})
                    tasks.append(task);self.tasks[f,level]=task
            mp=Path(self.tmp.name)/(group+'.json');C.atomic_json(mp,dict(tasks=tasks,runner_sha256=U.FROZEN['run_gen_curve3.py'],solver_tree_sha256='solver'))
            self.manifests.append(dict(path=str(mp),sha256=U.sha(mp),group=group))
            for task in tasks:self.attempt(task,mp)
        self.design=Path(self.tmp.name)/'design.json'
        totals={s:0. for s in U.STATIONS};totals.update({'2190L':100.,'4808':80.,'PARX':1000.})
        ranking=dict(source=dict(path=str(self.seed),sha256=U.sha(self.seed),fields=['charging_stops.stations','charging_stops.kwh'],method='sum_recorded_kwh',tie_break='ascending_station_id'),
            ranked_terminals=[dict(station=s,recorded_kwh=totals[s],terminal_share=totals[s]/180,all_charging_share=totals[s]/1180) for s in sorted((s for s in U.STATIONS if s!='PARX'),key=lambda s:(-totals[s],s))],
            terminal_recorded_kwh=180.,total_recorded_kwh=1180.,selected={'pS1':['2190L'],'pS2':['2190L','4808']})
        self.grid_size=len(prices)
        C.atomic_json(self.design,dict(schema='where-when-design-v2',evaluation_levels=U.FAMILIES,required_build_levels={self.inst:U.build_levels(self.inst)},manifests=self.manifests,
            frozen_sources=dict(runner_sha256=U.FROZEN['run_gen_curve3.py'],judge_sha256=U.sha(self.judge),solver_tree_sha256='solver'),
            judge_provenance=self.provenance,instances={self.inst:dict(k=5,max_trip2trip=57,physics_label='giro',csv_sha256=U.sha(ip),seeds_sha256=U.sha(self.seed),prices=prices,station_ranking=ranking,masks={f:dict(stations=ranking['selected'][f]) for f in ('pS1','pS2')})}))
        self.args=argparse.Namespace(out=self.out,wave=self.wave,judge=self.judge,design=self.design,inst=self.inst,
            frozen_release=FROZEN,workers=2,max_variants=64,seconds=1.,collection_seconds=None)
        self.calls=[];self.launched=0;self.force_status={};self.nonoptimal=set()

    def attempt(self,task,manifest,name='first',stamp=1,status='verified',records=None):
        ap=self.wave/'runs'/task['id']/('attempt_'+name)
        C.atomic_json(ap/'solve/summary.json',{'fixture':True});selected=ap/'solve/selected_routes.json'
        C.atomic_json(selected,self.records if records is None else records)
        vp=ap/'validate_mip/verification.json';C.atomic_json(vp,dict(summary_sha256=U.sha(ap/'solve/summary.json')))
        C.atomic_json(ap/'receipt.json',dict(started_unix=stamp,status=status,task=task,manifest_sha256=U.sha(manifest),solver_tree_sha256='solver',source=U.FROZEN['run_gen_curve3.py'],
            validation={'mip':dict(selection_sha256=U.sha(selected),verification_sha256=U.sha(vp),outcome='verified')}))
        return ap

    def fake_cost(self,**kw):
        self.calls.append(kw);records=json.loads(Path(kw['plan_path']).read_text());seqs=sorted(r['trips'] for r in records);cells=[]
        for p in kw['prices']:
            base=dict(sources=self.provenance,worker_sha256=U.FROZEN['cost_plan_v7.py'],physics=W.physics('giro',57),limits={'seconds':kw['seconds'],'threads':1,'wall_seconds':kw['seconds']+120},
                inputs={k:dict(path=str(path),sha256=U.sha(path)) for k,path in {'instance':self.wave/'root/instances'/f'{self.inst}.csv','plan':Path(kw['plan_path']),'reference':self.data/'Ref_dict.csv','deadhead':self.data/'par_ref_dhd.csv'}.items()})
            fp=dict(base,case=dict(inst=self.inst,plan_path=str(kw['plan_path']),plan_sha256=U.sha(kw['plan_path']),sequences_key=hashlib.sha256(json.dumps([tuple(s) for s in seqs]).encode()).hexdigest()[:16],sequences=seqs,buses=len(records),price_id=p['id'],price_sha256=p['sha256'],shape_sha256=p['shape_sha256']))
            cell_path=Path(kw['out_dir'])/'cells'/U.identity(p['id'])[:20];cached=W.cached_cell(cell_path,fp)
            if cached:rec,row=cached;reused=True
            else:
                self.launched+=1;reused=False;ap=cell_path/f'attempt_{self.launched}';ap.mkdir(parents=True)
                status=self.force_status.get(p['id'],'accepted');opt=p['id'] not in self.nonoptimal
                row=dict(v=7,inst=self.inst,blocks=str(kw['plan_path']),source=str(kw['plan_path']),source_sha256=fp['case']['plan_sha256'],sequences_key=fp['case']['sequences_key'],buses=len(records),price_id=p['id'],prices_sha256=p['sha256'],choice='all',fee=0.,reserve=36.,dh_scale=1.,trip_scale=1.,night='none',physics=fp['physics'],accepted=status=='accepted',
                    milp=dict(status=2 if opt else 9,sol_count=1,optimal=opt,objective=1.,day_cost=1.,bound=1.,mip_gap=0.),
                    replay_valid=True,exact_once=True,service_exact_once=True,plug_overload_minutes=0,day_matches_model=True,acceptance_failures=[],total_cost=1.,day_cost_replay=1.,schedule=records)
                if status=='infeasible':row.update(accepted=False,milp=dict(status=3,sol_count=0,optimal=False))
                raw=ap/'raw_rows.jsonl';W.atomic_text(raw,json.dumps(row)+'\n')
                proof='fixed_sequence_optimum' if opt else 'accepted_milp_incumbent'
                if status=='infeasible':proof='fixed_sequence_infeasible'
                rec=dict(status=status,solution_class=proof,attempt=str(ap),fingerprint=fp,fingerprint_sha256=U.identity(fp),returncode=0,raw_sha256=U.sha(raw))
                C.atomic_json(ap/'receipt.json',rec)
                if status in {'accepted','infeasible'}:C.atomic_json(ap/'complete.json',dict(receipt_sha256=U.sha(ap/'receipt.json')))
            ap=Path(rec['attempt']);cell=dict(price_id=p['id'],status=rec['status'],attempt=str(ap),reused=reused,receipt_path=str(ap/'receipt.json'),receipt_sha256=U.sha(ap/'receipt.json'),raw_path=str(ap/'raw_rows.jsonl'),raw_sha256=U.sha(ap/'raw_rows.jsonl'),join_eligible=rec['status']=='accepted',optimal=row['milp']['optimal'])
            if rec['status']=='accepted':cell['accepted_row']=dict(row,costing_cell={'fingerprint_sha256':U.identity(fp),'attempt':str(ap),'solution_class':rec['solution_class']})
            cells.append(cell)
        good=all(c['status']=='accepted' for c in cells);technical=any(c['status']=='timeout' for c in cells)
        return dict(cells=cells,complete_accepted=good,complete_optimal=good and all(c['optimal'] for c in cells),technical_failure=technical)

    def patches(self):
        judge=SimpleNamespace(context=lambda *x:({},None),ctp=None,EB=SimpleNamespace(DEPOT='PARX'))
        def authenticate(s,*args):
            for r in s['helpers'].values():U.require(U.sha(r['path'])==r['sha256'],'helper source changed')
        return [patch.dict(os.environ,PR_DATA=str(self.data),PR_WCP=str(self.data)),patch.object(U,'DATA_SHA',self.data_sha),patch.object(U,'JUDGE_SHA',U.sha(self.judge)),
            patch.object(W,'source_snapshot',return_value=self.provenance),patch.object(C,'load_judge',return_value=judge),
            patch.object(C,'materialize_records',side_effect=lambda seq,*args:[dict(trips=s) for s in seq]),patch.object(W,'cost_plan',side_effect=self.fake_cost),patch.object(W,'authenticate_sources',side_effect=authenticate)]

    def run_collector(self):
        from contextlib import ExitStack
        with ExitStack() as stack:
            for p in self.patches():stack.enter_context(p)
            return P.execute(self.args,C,W)

    def run_adapter(self):
        from contextlib import ExitStack
        args=argparse.Namespace(design=self.design,wave=self.wave,collections_root=self.collections,out=Path(self.tmp.name)/'adapter',instances=[self.inst])
        args.out.mkdir(exist_ok=True)
        with ExitStack() as stack:
            for p in self.patches():stack.enter_context(p)
            rc=A.adapt(args,C,W)
        return rc,json.loads((args.out/'analysis_manifest.json').read_text()),args.out

    def test_union_identity_deduplicates_all_eight_family_origins_and_giro(self):
        self.assertEqual(self.run_collector(),0);self.assertEqual(len(self.calls),1)
        snap=json.loads((self.out/'pool_snapshot.json').read_text());orig=snap['plans'][0]['origins']
        self.assertEqual({o.get('build_family') for o in orig},{None,*U.FAMILIES})
        self.assertEqual(len(orig),33);self.assertEqual(len(self.calls[0]['prices']),93)
        self.assertEqual({(p['family'],p['level_pct']) for p in self.calls[0]['prices']},{(f,l) for f,ls in U.FAMILIES.items() for l in ls})

    def test_distinct_plan_costed_at_same_all_family_grid(self):
        t=self.tasks['fpS',100];mp=Path(self.manifests[1]['path']);records=copy.deepcopy(self.records);records[0]['trips']=[0,2];records[1]['trips']=[1,3]
        self.attempt(t,mp,'new',2,records=records);self.assertEqual(self.run_collector(),0)
        self.assertEqual(len(self.calls),2);self.assertEqual(self.calls[0]['prices'],self.calls[1]['prices'])
        _,m,_=self.run_adapter();self.assertTrue(m['instances'][self.inst]['publication_ready']);self.assertEqual(len(m['instances'][self.inst]['eligible_plans']),2)

    def test_new_running_attempt_never_falls_back_to_old_success(self):
        self.attempt(self.tasks['fpH',200],Path(self.manifests[1]['path']),'new',2,'running')
        self.assertEqual(self.run_collector(),75);self.assertEqual(self.calls,[])
    def test_tampered_source_selection_blocks_pool(self):
        p=self.wave/'runs/fpS/100/attempt_first/solve/selected_routes.json';p.write_text('[]')
        self.assertEqual(self.run_collector(),2);self.assertEqual(self.calls,[])
    def test_missing_build_family_or_design_price_fails(self):
        d=json.loads(self.design.read_text());d['instances'][self.inst]['prices'].pop();C.atomic_json(self.design,d)
        with self.assertRaisesRegex(ValueError,'missing design'):self.run_collector()
    def test_wrong_projection_rejected_even_with_new_hashes(self):
        d=json.loads(self.design.read_text());p=next(p for p in d['instances'][self.inst]['prices'] if p['family']=='fpS' and p['level_pct']==0)
        sp=Path(p['shape_path']);shape=json.loads(sp.read_text());shape['shape']['PARX']=[1.]*25;C.atomic_json(sp,shape);p['shape_sha256']=U.sha(sp);C.atomic_json(self.design,d)
        with self.assertRaisesRegex(ValueError,'projection'):self.run_collector()
    def test_same_output_restart_reuses_all_authenticated_cells(self):
        self.assertEqual(self.run_collector(),0);n=self.launched;self.assertEqual(n,self.grid_size)
        self.assertEqual(self.run_collector(),0);self.assertEqual(self.launched,n)
        receipt=json.loads((self.out/'collection_receipt.json').read_text());self.assertEqual(receipt['reused_cells'],self.grid_size)
    def test_partial_restart_retries_only_unfinished_cell(self):
        pid=f'fpH-{self.inst}_200';self.force_status[pid]='timeout';self.assertEqual(self.run_collector(),2);self.assertEqual(self.launched,self.grid_size)
        _,m,_=self.run_adapter();self.assertFalse(m['publication_ready']);self.assertFalse(m['instances'][self.inst]['publication_ready'])
        self.force_status.clear();self.assertEqual(self.run_collector(),0);self.assertEqual(self.launched,self.grid_size+1)
    def test_changed_limits_do_not_reuse_old_cells(self):
        self.assertEqual(self.run_collector(),0);self.args.seconds=2.;self.assertEqual(self.run_collector(),0);self.assertEqual(self.launched,2*self.grid_size)
    def test_adapter_same_aliases_per_family_and_full_ids_preserved(self):
        self.run_collector();rc,m,out=self.run_adapter();self.assertEqual(rc,2);self.assertFalse(m['publication_ready'])
        self.assertTrue(m['instances'][self.inst]['publication_ready']);self.assertEqual(m['instances'][self.inst]['eligible_plans'],['giro'])
        for f,levels in U.FAMILIES.items():
            rows=A.lines(out/('rows_'+f)/self.inst/'giro.jsonl');self.assertEqual(len(rows),len(levels));self.assertTrue(all(len(r['collection']['plan_id'])==64 for r in rows))
        self.assertEqual(m['instances'][self.inst]['station_ranking'],json.loads(self.design.read_text())['instances'][self.inst]['station_ranking'])

    def test_uniform_fps_builds_are_excluded_but_all_control_prices_remain(self):
        # Independently exercise manifest registration for a uniform fpS instance.
        d=json.loads(self.design.read_text());inst='C_c2_k05';case=copy.deepcopy(d['instances'][self.inst])
        for p in case['prices']:p['id']=p['id'].replace(self.inst,inst)
        d['instances'][inst]=case;d['required_build_levels'][inst]=dict(d['required_build_levels'][self.inst],fpS=[])
        held=None
        for item in d['manifests']:
            path=Path(item['path']);manifest=json.loads(path.read_text());tasks=[]
            for t in manifest['tasks']:
                t['inst']=inst;t['price_id']=t['price_id'].replace(self.inst,inst)
                if t['price_id'].startswith('fpS-'):held=t;continue
                tasks.append(t)
            manifest['tasks']=tasks;C.atomic_json(path,manifest);item['sha256']=U.sha(path)
        fake=SimpleNamespace(read_sources=lambda *_:([],{inst:{}},[]))
        U.common_sources(fake,d,self.wave,inst)
        self.assertEqual(sum(len(json.loads(Path(m['path']).read_text())['tasks']) for m in d['manifests']),27)
        self.assertEqual(sum(p['family']=='fpS' for p in case['prices']),15)
        item=next(m for m in d['manifests'] if m['group']=='place_time');path=Path(item['path']);manifest=json.loads(path.read_text())
        manifest['tasks'].append(held);C.atomic_json(path,manifest);item['sha256']=U.sha(path)
        with self.assertRaisesRegex(ValueError,'held uniform fpS'):U.common_sources(fake,d,self.wave,inst)

    def test_ranked_stations_are_authenticated_from_energy_not_depot_or_duration(self):
        # PARX has 1000 recorded kWh; terminal leaders have 100 and80.
        self.assertEqual(self.run_collector(),0)
        d=json.loads(self.design.read_text());ranking=d['instances'][self.inst]['station_ranking']
        ranking['ranked_terminals'][0],ranking['ranked_terminals'][1]=ranking['ranked_terminals'][1],ranking['ranked_terminals'][0]
        C.atomic_json(self.design,d)
        with self.assertRaisesRegex(ValueError,'ranking differs from recorded'):self.run_collector()

    def test_registered_build_tariff_hash_must_match_evaluation_design(self):
        d=json.loads(self.design.read_text());item=d['manifests'][3];path=Path(item['path']);manifest=json.loads(path.read_text())
        manifest['tasks'][0]['prices_sha256']='0'*64;C.atomic_json(path,manifest);item['sha256']=U.sha(path);C.atomic_json(self.design,d)
        with self.assertRaisesRegex(ValueError,'build tariff differs'):self.run_collector()
    def test_one_unproved_incumbent_blocks_all_shapes(self):
        self.nonoptimal.add(f'pk18-{self.inst}_200');self.assertEqual(self.run_collector(),2)
        _,m,_=self.run_adapter();self.assertFalse(m['instances'][self.inst]['publication_ready']);self.assertEqual(m['instances'][self.inst]['eligible_plans'],[])
    def test_adapter_rejects_tampered_raw_and_stale_helpers(self):
        self.run_collector();outcomes=json.loads((self.out/'plan_outcomes.json').read_text());raw=Path(outcomes[0]['costing']['cells'][0]['raw_path']);raw.write_text(raw.read_text()+' ')
        _,m,_=self.run_adapter();self.assertIn('collection_audit_failed',{x['kind'] for x in m['issues']})
        self.run_collector();self.helper.write_text('CHANGED=True\n');_,m,_=self.run_adapter();self.assertFalse(m['instances'][self.inst]['publication_ready'])
    def test_all_infeasible_plan_is_explicitly_excluded_not_zero_filled(self):
        for f,ls in U.FAMILIES.items():
            for l in ls:self.force_status[f'{f}-{self.inst}_{l:03d}']='infeasible'
        self.assertEqual(self.run_collector(),0);_,m,out=self.run_adapter();self.assertEqual(m['instances'][self.inst]['plans'][0]['status'],'proved_infeasible_grid')
        self.assertEqual(m['instances'][self.inst]['eligible_plans'],[]);self.assertFalse(m['publication_ready'])

    def test_fifteen_cell_subgrid_cannot_be_complete_common_grid(self):
        original=self.fake_cost
        def partial(**kw):return original(**dict(kw,prices=kw['prices'][:15]))
        with patch.object(self,'fake_cost',side_effect=partial):self.assertEqual(self.run_collector(),2)
        outcomes=json.loads((self.out/'plan_outcomes.json').read_text());self.assertFalse(outcomes[0]['complete_accepted_grid'])
        self.assertEqual(outcomes[0]['family_completeness']['fpS']['accepted'],0)
        _,m,_=self.run_adapter();self.assertFalse(m['instances'][self.inst]['publication_ready'])

    def test_duplicate_worker_cell_fails_without_publishing(self):
        original=self.fake_cost
        def duplicate(**kw):
            result=original(**kw);result['cells'].append(result['cells'][0]);return result
        with patch.object(self,'fake_cost',side_effect=duplicate):
            with self.assertRaisesRegex(ValueError,'duplicate'):self.run_collector()
        self.assertEqual((self.out/'accepted_rows.jsonl').read_text(),'')

    def test_checkpoint_deadline_preserves_prior_complete_cells_for_resume(self):
        self.assertEqual(self.run_collector(),0);n=self.launched
        self.args.collection_seconds=.01
        def interrupted(**kw):
            time.sleep(.03);return dict(cells=[],complete_accepted=False,complete_optimal=False,technical_failure=True)
        with patch.object(self,'fake_cost',side_effect=interrupted),patch.object(W,'terminate_active_judges') as stop:
            self.assertEqual(self.run_collector(),75);stop.assert_called_once()
        self.assertEqual(json.loads((self.out/'collection_receipt.json').read_text())['status'],'incomplete_budget')
        self.args.collection_seconds=None;self.assertEqual(self.run_collector(),0);self.assertEqual(self.launched,n)

    def test_changed_frozen_worker_is_refused_before_import(self):
        import shutil
        folder=Path(self.tmp.name)/'changed/code';folder.mkdir(parents=True)
        for name in U.FROZEN:shutil.copyfile(FROZEN/'code'/name,folder/name)
        (folder/'cost_plan_v7.py').write_text('changed\n')
        with self.assertRaisesRegex(ValueError,'frozen helper differs'):U.frozen(folder.parent)

    def test_foreign_collection_output_is_never_replaced(self):
        path=self.out/'collection_receipt.json';path.write_text('{"status":"historical"}\n');before=path.read_bytes()
        with self.assertRaisesRegex(ValueError,'foreign collection'):self.run_collector()
        self.assertEqual(path.read_bytes(),before);self.assertEqual(self.calls,[])

    def test_nonfive_candidate_keeps_provenance_without_costing_or_blocking(self):
        records=[dict(trips=[0]),dict(trips=[1]),*copy.deepcopy(self.records[1:])]
        self.attempt(self.tasks['fpS',100],Path(self.manifests[1]['path']),'sixbus',2,records=records)
        self.assertEqual(self.run_collector(),0);self.assertEqual(len(self.calls),1)
        rec=json.loads((self.out/'collection_receipt.json').read_text());self.assertEqual(rec['plan_count'],2);self.assertEqual(rec['cost_plan_count'],1);self.assertEqual(rec['expected_cells'],self.grid_size)
        _,manifest,_=self.run_adapter();state=manifest['instances'][self.inst]
        self.assertTrue(state['publication_ready']);self.assertIn('excluded_nonfive_fleet',{p['status'] for p in state['plans']})

    def test_proved_infeasible_giro_can_be_excluded_when_alternative_is_complete(self):
        records=copy.deepcopy(self.records);records[0]['trips']=[0,2];records[1]['trips']=[1,3]
        self.attempt(self.tasks['fpS',100],Path(self.manifests[1]['path']),'alternative',2,records=records)
        self.args.workers=1;original=self.fake_cost
        def costing(**kw):
            seqs=sorted(r['trips'] for r in json.loads(Path(kw['plan_path']).read_text()))
            self.force_status={p['id']:'infeasible' for p in kw['prices']} if seqs==[r['trips'] for r in self.records] else {}
            return original(**kw)
        with patch.object(self,'fake_cost',side_effect=costing):self.assertEqual(self.run_collector(),0)
        _,manifest,_=self.run_adapter();state=manifest['instances'][self.inst]
        self.assertTrue(state['publication_ready']);self.assertEqual(len(state['eligible_plans']),1);self.assertNotIn('giro',state['eligible_plans'])
        self.assertEqual(next(p['status'] for p in state['plans'] if p['alias']=='giro'),'proved_infeasible_grid')

if __name__=='__main__':unittest.main(verbosity=2)
