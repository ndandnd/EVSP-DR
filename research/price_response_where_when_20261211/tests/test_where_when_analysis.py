"""Synthetic arithmetic and failure gates; fixtures never render research figures."""
import argparse
import copy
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
import where_when_core as C
import analyze_where_when as A
import recount_where_when as R


def fixture():
    pools={};masks={}
    sequences={'giro':[[0,1],[2],[3],[4],[5]],'other':[[0],[1,2],[3],[4],[5]]}
    for inst in C.INSTANCES:
        footprint={s:[int(s=='2190L' and h==8) for h in range(25)] for s in C.STATIONS}
        # One synthetic all-station footprint creates an exact uniform control.
        if inst==C.INSTANCES[0]:footprint={s:[int(h==8) for h in range(25)] for s in C.STATIONS}
        masks[inst]={'fpC':footprint,'fpS':{s:[int(any(footprint[s]))]*25 for s in C.STATIONS},
            'fpH':{s:[int(any(footprint[t][h] for t in C.STATIONS)) for h in range(25)] for s in C.STATIONS}}
        masks[inst].update({f:{s:[int(a<=h<b) for h in range(25)] for s in C.STATIONS} for f,(a,b) in {'pk08':(6,11),'pk12':(10,15),'pk18':(16,21)}.items()})
        masks[inst].update({f:{s:[int(s in chosen)]*25 for s in C.STATIONS} for f,chosen in [('pS1',['2190L']),('pS2',['2190L','4808'])]})
        pools[inst]={}
        for family,grid in C.GRIDS.items():
            pool=pools[inst][family]={}
            for alias,seqs in sequences.items():
                profile=[dict(station='2190L',hour=8,kwh=500.),dict(station='3127L',hour=18,kwh=500.)] if alias=='giro' else [dict(station='4808',hour=12,kwh=1020.)]
                q=sum(x['kwh'] for x in profile);dh=200 if alias=='giro' else 220
                exp=sum(x['kwh']*masks[inst][family][x['station']][x['hour']] for x in profile)
                pool[alias]={}
                for level in grid:
                    cost=C.P0*(q+level/100*exp)
                    pool[alias][level]=dict(inst=inst,price_id=f'{family}-{inst}_{level:03d}',theta=level/100,
                        collection=dict(plan_id=C.canonical(seqs),origins=[dict(source_kind='giro_fixed_duties' if alias=='giro' else 'mip',build_price=f'fpC-{inst}_100')]),
                        milp=dict(day_cost=cost,exposure=exp,deadhead_kwh=dh,status=2,sol_count=1,optimal=True,bound=cost,mip_gap=0.),
                        charged_kwh=q,consumption_kwh=1820+dh,terminal_kwh=180.,total_cost=cost,
                        v=7,buses=5,accepted=True,replay_valid=True,exact_once=True,service_exact_once=True,day_matches_model=True,
                        acceptance_failures=[],plug_overload_minutes=0,fee=0,reserve=36,night='none',choice='all',dh_scale=1,trip_scale=1,
                        physics=dict(charge_curve='giro',battery_kwh=240,depot_kw=60,max_trip2trip=57,start_full=True,curve_kw=C.KW,curve_kw_3127L=C.KW3127),
                        schedule=[dict(trips=s,route_nodes=['PARX',*s,'PARX']) for s in seqs],_synthetic_profile=profile)
    return pools,masks


def provider(row,shape):return row['_synthetic_profile']


def export_fixture(root,pools,masks):
    """Complete structural contract, explicitly labelled synthetic in its manifest."""
    manifest=dict(schema='where-when-analysis-input-v1',publication_ready=True,synthetic_fixture=True,
        fleet=5,max_trip2trip=57,evaluation_curve='giro',families=C.GRIDS,instances={},tariffs={},source_hashes={})
    for inst in pools:
        manifest['instances'][inst]=dict(eligible_plans=list(pools[inst]['fpC']),plan_ids={p:x[0]['collection']['plan_id'] for p,x in pools[inst]['fpC'].items()})
        source=root/(inst+'_rank_source.json');C.write_json(source,{'synthetic':True})
        order=['2190L','4808','3127L','7880C','JON_A']
        manifest['instances'][inst]['station_ranking']=dict(source=dict(path=str(source),sha256=C.sha(source)),
            ranked_terminals=[dict(station=s,recorded_kwh=500-j) for j,s in enumerate(order)],selected=dict(pS1=order[:1],pS2=order[:2]))
        manifest['tariffs'][inst]={}
        for family,grid in C.GRIDS.items():
            manifest['tariffs'][inst][family]={}
            for level in grid:
                p=root/'tariffs'/f'{family}-{inst}_{level:03d}.csv';p.parent.mkdir(exist_ok=True)
                C.write_csv(p,[dict(station=s,time_block=h,cost=C.P0*(1+level/100*masks[inst][family][s][h])) for s in C.STATIONS for h in range(25)])
                sp=p.with_suffix('.shape.json');C.write_json(sp,dict(family=f'{family}-{inst}',theta=level/100,shape=masks[inst][family]))
                manifest['tariffs'][inst][family][str(level)]=dict(price_path=str(p),price_sha256=C.sha(p),shape_path=str(sp),shape_sha256=C.sha(sp))
                for rows in pools[inst][family].values():rows[level]['prices_sha256']=C.sha(p)
            folder=root/('rows_'+family)/inst;folder.mkdir(parents=True)
            for alias,rows in pools[inst][family].items():
                (folder/(alias+'.jsonl')).write_text(''.join(json.dumps(rows[l])+'\n' for l in grid))
    manifest['output_sha256']={str(p.relative_to(root)):C.sha(p) for p in root.glob('rows_*/*/*.jsonl')}
    C.write_json(root/'analysis_manifest.json',manifest)
    return manifest


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pools,cls.masks=fixture();cls.tables=A.derive(cls.pools,cls.masks,provider)

    def test_full_recount_and_null_support(self):
        result=R.recount(self.pools,self.masks,self.tables)
        self.assertEqual(result['selection']['checks'],837)
        self.assertEqual(result['intervals']['checks'],765)
        self.assertEqual(result['allocation']['checks'],144)
        self.assertTrue(all(not r['positive_common_support'] for r in self.tables['common_shock_support']))

    def test_common_zero_schedule_and_uniform_negative_control(self):
        for inst in C.INSTANCES:
            zero=[r for r in self.tables['curves'] if r['inst']==inst and r['level_pct']==0]
            self.assertEqual({r['extra_empty_km'] for r in zero},{0})
            self.assertEqual(len({r['common_baseline'] for r in zero}),1)
        uniform=[r for r in self.tables['curves'] if r['uniform_price_negative_control']]
        self.assertTrue(uniform);self.assertEqual({r['extra_empty_km'] for r in uniform},{0})

    def test_old_rule_differs_without_changing_common_rule(self):
        pool=copy.deepcopy(self.pools[C.INSTANCES[1]]['fpC'])
        for rows in pool.values():rows[0]['milp']['day_cost']=100
        pool['other'][2]['milp']['day_cost']=99
        pool['giro'][0]['collection']['plan_id']='0'*64;pool['other'][0]['collection']['plan_id']='f'*64
        self.assertEqual(C.neutral_baseline(pool),'giro')
        self.assertEqual(C.old_baseline(pool,C.LEVELS),'other')

    def test_interval_not_cumulative_or_midpoint_and_denominator_sign(self):
        rows=[dict(inst='case',family='fpC',level_pct=l,empty_km=d,extra_empty_km=d-100,
            baseline_empty_km=100,fixed_bill_shock_usd=v,uniform_price_negative_control=False) for l,d,v in [(25,110,5),(50,110,5),(100,100,3)]]
        a,b=C.interval_rows(rows)
        self.assertEqual(a['baseline_normalized_interval_sensitivity'],0)
        self.assertIsNone(a['km_per_fixed_bill_usd'])
        self.assertEqual(b['km_per_fixed_bill_usd'],5)
        self.assertEqual(b['bill_denominator_status'],'negative')
        self.assertAlmostEqual(b['arc_slope_km_per_usd_per_kwh'],-10/(.0992*.5))
        self.assertAlmostEqual(b['baseline_normalized_interval_sensitivity'],-.2)
        self.assertNotEqual(b['baseline_normalized_interval_sensitivity'],b['midpoint_arc_elasticity'])

    def test_allocation_both_residuals_and_uniform_mass(self):
        mask={s:[1]*25 for s in C.STATIONS}
        a=C.allocation([dict(station='2190L',hour=1,kwh=100)], [dict(station='4808',hour=2,kwh=105)],mask)
        self.assertEqual(a['retained_other_charger_kwh'],100)
        self.assertEqual(a['selected_unallocated_kwh'],5)
        self.assertEqual(a['same_charger_offmask_kwh']+a['other_charger_offmask_kwh'],0)
        b=C.allocation([dict(station='2190L',hour=1,kwh=100)],[],mask)
        self.assertEqual(b['unmatched_baseline_target_kwh'],100)
        self.assertEqual(b['net_charged_change_kwh'],-100)

    def test_free_exposure_change_and_detour_event_are_separate(self):
        rows=[dict(inst='case',family='pS1',common_baseline='a',selected=p,level_pct=l,empty_km=d,extra_empty_km=d-100,
            exposure_kwh=q,fixed_bill_shock_usd=l) for p,l,d,q in [('a',0,100,80),('a',2,100,40),('b',5,110,10),('a',10,100,20)]]
        out=C.first_observed_switch(rows)
        self.assertEqual(out['exposure_reduction_without_extra_distance_right_pct'],2)
        self.assertEqual(out['positive_extra_distance_right_pct'],5)
        self.assertEqual(out['plan_left_pct'],2)
        self.assertEqual(out['plan_target_energy_reduction_from_flat_kwh'],70)
        self.assertEqual(out['plan_delta_empty_km'],10)

    def test_recount_catches_mutated_tables(self):
        for table,field in [('curves','extra_empty_km'),('intervals','baseline_normalized_interval_sensitivity'),('allocation','selected_unallocated_kwh'),('station_hour_deltas','signed_delta_kwh')]:
            with self.subTest(table=table):
                bad=copy.deepcopy(self.tables);bad[table][0][field]+=1
                with self.assertRaises(C.Blocked):R.recount(self.pools,self.masks,bad)

    def test_native_physics_and_gap_rejected(self):
        row=copy.deepcopy(self.pools[C.INSTANCES[0]]['fpC']['giro'][0]);pid=row['collection']['plan_id']
        C.validate_row(row,row['inst'],'fpC',0,pid)
        for edit in ('curve','gap','duplicates'):
            r=copy.deepcopy(row)
            if edit=='curve':r['physics']['charge_curve']='none'
            elif edit=='gap':r['milp']['mip_gap']=.1
            else:r['schedule'][0]['trips']=[0,0]
            with self.assertRaises(C.Blocked):C.validate_row(r,r['inst'],'fpC',0,pid)

    def test_complete_fixture_never_publishes_or_renders(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'input';root.mkdir();pools,masks=fixture();export_fixture(root,pools,masks)
            args=argparse.Namespace(input_root=root,out=Path(tmp)/'analysis')
            with patch.object(A,'render_figures',side_effect=AssertionError('synthetic figure forbidden')):
                result=A.rebuild(args,provider)
            self.assertEqual(result['status'],'verified_fixture',result['reasons'])
            self.assertFalse(result['publication_ready'])
            self.assertTrue(all(x['status']=='OK' for x in result['recounts'].values()))
            # Changed export invalidates the entire gate, including prior output.
            row=next(root.glob('rows_*/*/*.jsonl'));row.write_text(row.read_text()+'{}\n')
            result=A.rebuild(args,provider)
            self.assertEqual(result['status'],'blocked');self.assertFalse(result['publication_ready'])
            self.assertTrue((args.out/'history').exists())

    def test_missing_unready_manifest_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            C.write_json(Path(tmp)/'analysis_manifest.json',dict(schema='where-when-analysis-input-v1',publication_ready=False))
            with self.assertRaisesRegex(C.Blocked,'not publication-ready'):C.load_inputs(tmp)

    def test_one_plan_null_response_remains_valid(self):
        for alias in ('giro','other'):
            pools={i:{f:{alias:pool[alias]} for f,pool in families.items()} for i,families in self.pools.items()}
            tables=A.derive(pools,self.masks,provider)
            self.assertEqual({r['extra_empty_km'] for r in tables['curves']},{0})
            self.assertEqual(R.recount(pools,self.masks,tables)['selection']['status'],'OK')

    def test_changed_native_source_and_missing_cell_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);pools,masks=fixture();manifest=export_fixture(root,pools,masks)
            native=root/'native';native.write_text('authenticated')
            manifest['source_hashes'][str(native)]=C.sha(native);C.write_json(root/'analysis_manifest.json',manifest)
            native.write_text('changed')
            with self.assertRaisesRegex(C.Blocked,'native adapter source'):C.load_inputs(root)
            native.write_text('authenticated')
            row=next(root.glob('rows_*/*/*.jsonl'));row.write_text('\n'.join(row.read_text().splitlines()[1:])+'\n')
            manifest['output_sha256'][str(row.relative_to(root))]=C.sha(row);C.write_json(root/'analysis_manifest.json',manifest)
            with self.assertRaisesRegex(C.Blocked,'missing plan-price cell'):C.load_inputs(root)

    def test_curve_session_soc_hour_boundary_and_depot(self):
        frozen=Path(os.environ.get('WHERE_WHEN_FROZEN_RELEASE',CODE.parents[1]/'price_response_curve3_20261210'))
        path=frozen/'code/curve_analysis_core.py'
        spec=importlib.util.spec_from_file_location('fixture_curve_core',path);core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
        physics=self.pools[C.INSTANCES[0]]['fpC']['giro'][0]['physics']
        pieces=core.session_segments(190,30,59,'2190L',physics)
        self.assertAlmostEqual(sum(p[3] for p in pieces),30)
        self.assertEqual({p[2] for p in pieces},{0,1})
        self.assertAlmostEqual(pieces[-1][1],59+2/270*60+24/150*60+4/120*60)
        depot=core.session_segments(190,30,59,'PARX',physics)
        self.assertAlmostEqual(depot[-1][1],89)


if __name__=='__main__':unittest.main()
