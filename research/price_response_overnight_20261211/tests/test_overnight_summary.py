"""Pure synthetic checks and optional private historical arithmetic integration."""
import argparse
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

CODE=Path(__file__).resolve().parents[1]/'code';sys.path.insert(0,str(CODE))
import summarize_curve_vs_constant as S
FROZEN=Path(os.environ.get('WHERE_WHEN_FROZEN_RELEASE',CODE.parents[1]/'price_response_curve3_20261210'))
C=S.import_core(FROZEN/'code/curve_analysis_core.py')


def fixture():
    instances=list(C.INSTANCES[:2]);pools={};prov={}
    for mode in ('historical','curve'):
        pools[mode]={};prov[mode]={}
        for index,inst in enumerate(instances):
            pools[mode][inst]={}
            for name in ('giro','other'):
                cells=pools[mode][inst][name]={};prov[mode][inst,name]='GIRO' if name=='giro' else '25'
                for level in C.LEVELS:
                    target=10 if name=='giro' else 2
                    if inst==instances[1] and mode=='curve':target=0.5 if name=='giro' else 0.1
                    cost=(10+level/100*target) if name=='giro' else (11+level/100*target)
                    cells[level]=dict(milp=dict(day_cost=cost,deadhead_kwh=200 if name=='giro' else 220,exposure=target),
                        charged_kwh=100,physics={'max_trip2trip':57} if mode=='curve' else {})
    return pools,prov,instances


class SummaryTests(unittest.TestCase):
    def test_exact_pairs_and_retention_common_denominator_cases(self):
        pools,prov,instances=fixture();tables=S.derive(pools,prov,C,instances)
        self.assertEqual(len(tables['points']),60)
        self.assertEqual(tables['retained_cases'],instances[:1])
        row=next(r for r in tables['medians'] if r['level_pct']==25)
        self.assertEqual(row['n_cases'],2);self.assertEqual(row['retention_paired_n'],1)
        self.assertEqual(row['historical_median_retention_pct'],20)
        self.assertEqual(row['curve_median_retention_pct'],20)
        self.assertNotEqual(row['curve_median_retention_pct'],row['curve_median_literal_share_pct'])

    def test_adjacent_sensitivity_not_cumulative(self):
        pools,prov,instances=fixture();tables=S.derive(pools,prov,C,instances)
        curve=[r for r in tables['points'] if r['physics']=='historical' and r['inst']==instances[0]]
        at25=next(r for r in curve if r['level_pct']==25)
        arc=next(r for r in tables['intervals'] if r['physics']=='historical' and r['inst']==instances[0] and r['right_pct']==25)
        self.assertAlmostEqual(at25['baseline_to_theta_average'],.4)
        self.assertEqual(arc['baseline_normalized_interval_sensitivity'],0)
        changed=next(r for r in tables['intervals'] if r['physics']=='historical' and r['inst']==instances[0] and r['delta_empty_km'])
        self.assertAlmostEqual(changed['adjacent_slope_km_per_usd_per_kwh'],10/(.0992*changed['delta_theta']))

    def test_switch_and_no_switch_are_observed_events(self):
        pools,prov,instances=fixture();tables=S.derive(pools,prov,C,instances)
        switches={(r['physics'],r['inst']):r for r in tables['switches']}
        self.assertEqual(switches['historical',instances[0]]['plan_right_pct'],15)
        self.assertFalse(switches['curve',instances[1]]['first_observed_plan_switch'])
        self.assertIsNone(switches['curve',instances[1]]['plan_right_pct'])

    def test_recount_rejects_changed_selected_distance(self):
        pools,prov,instances=fixture();tables=S.derive(pools,prov,C,instances)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);rows=[dict(inst=r['inst'],level_pct=r['level_pct'],sel_plan=r['plan'],fixed_plan=r['baseline_plan'],sel_empty_km=r['empty_km'],sel_extra_empty_km=r['extra_empty_km'],sel_surcharged_kwh=r['surcharge_kwh'],sel_bill=r['bill_usd']) for r in tables['points'] if r['physics']=='curve']
            S.csv_write(root/'sweep_table.csv',rows);S.verify_tables(tables,root,'curve',instances)
            rows[0]['sel_empty_km']+=1;S.csv_write(root/'sweep_table.csv',rows)
            with self.assertRaises(S.Blocked):S.verify_tables(tables,root,'curve',instances)

    def test_run_certificate_counts_accept_numeric_and_boolean_csv(self):
        _,_,instances=fixture()
        labels={m:dict(solver_version='fixture',initialization='fixture',convergence='fixture') for m in ('historical','curve')}
        runs={m:[dict(inst=instances[0],family='fpC',arm='simple',base='runs_fp',finished='1',converged='True'),dict(inst=instances[1],family='fpC',arm='simple',base='runs_fpdose',finished='True',converged='0')] for m in labels}
        result=S.metadata(labels,runs,instances)
        self.assertEqual(result['curve']['pricing_certified_builds'],1)
        self.assertEqual(result['historical']['finished_builds'],2)

    def test_midpoint_arc_is_aggregated_separately(self):
        pools,prov,instances=fixture();tables=S.derive(pools,prov,C,instances)
        row=next(r for r in tables['slopes'] if r['right_pct']==15)
        expected=(10/105)/(.05/1.125)
        self.assertAlmostEqual(row['historical_midpoint_arc_elasticity_median'],expected)
        self.assertNotEqual(expected,row['historical_baseline_normalized_interval_sensitivity_median'])

    def test_source_hash_conflict_cannot_be_overwritten(self):
        records={str(Path('/tmp/native_row').resolve()):'old'}
        with self.assertRaisesRegex(S.Blocked,'conflicting source hash'):S.merge_hashes(records,{'/tmp/native_row':'new'})
        self.assertEqual(records[str(Path('/tmp/native_row').resolve())],'old')

    def test_unreviewed_analysis_core_rejected_before_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'core.py';path.write_text('raise RuntimeError("must never import")\n')
            with self.assertRaisesRegex(S.Blocked,'unreviewed frozen'):S.import_core(path)

    def test_new_running_attempt_invalidates_previous_verified_snapshot(self):
        sys.path.insert(0,str(Path(__file__).parent))
        from test_curve_interim import Fixture,consistent_metrics,write
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);f=Fixture(root);consistent_metrics(f);ar=f.adapt()
            self.assertEqual(S.fresh_native_audit(ar,f.out,FROZEN/'code/curve_analysis_core.py')['status'],'verified')
            old=json.loads((f.attempts[0]/'receipt.json').read_text())
            write(f.attempts[0].parent/'attempt_new/receipt.json',dict(old,status='running',started_unix=999.))
            with self.assertRaisesRegex(S.Blocked,'latest native attempts'):S.fresh_native_audit(ar,f.out,FROZEN/'code/curve_analysis_core.py')

    @unittest.skipUnless(importlib.util.find_spec('reportlab'),'reportlab available in bundled/native analysis runtime')
    def test_one_page_pdf_synthetic_layout(self):
        pools,prov,instances=fixture();tables=S.derive(pools,prov,C,instances)
        labels={m:dict(pricing_certified_builds=0,recorded_builds=11,solver_version='fixture',initialization='fixture',convergence='fixture') for m in ('historical','curve')}
        # Exercise the maximum nine-case layout without claiming empirical data.
        nine=list(C.INSTANCES)
        for i in nine[2:]:
            for mode in ('historical','curve'):
                tables['switches'].append(dict(next(r for r in tables['switches'] if r['physics']==mode and r['inst']==instances[0]),inst=i))
        with tempfile.TemporaryDirectory() as tmp:
            result=S.render_pdf(Path(tmp),tables,nine,False,labels,fixture=True)
            self.assertEqual(result['pages'],1);self.assertGreaterEqual(result['minimum_content_y'],35)

    def test_interim_authentication_does_not_promote_full_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);adapter=root/'adapter';analysis=root/'analysis';adapter.mkdir();analysis.mkdir()
            inst=C.INSTANCES[0];folder=adapter/'rows_sweep_curve'/inst;folder.mkdir(parents=True);p=folder/'giro.jsonl';p.write_text('{}\n')
            ar=dict(schema='curve-collection-adapter-v1',evaluation_curve='giro',family='fpC',fixed_fleet=5,evaluation_max_trip2trip=57,price_levels=list(C.LEVELS),
                scope_ready=True,publication_ready=False,requested_instances=[inst],instances={inst:{'publication_ready':True}},
                output_sha256={str(p.relative_to(adapter)):S.sha(p)})
            S.dump(adapter/'adapter_report.json',ar)
            hashes={}
            for name in ('sweep_table.csv','sweep_switch.csv','response_curve_table.csv'):
                (analysis/name).write_text('synthetic\n');hashes[name]=S.sha(analysis/name)
            pr=dict(schema='curve-interim-pipeline-v1',status='verified',interim=True,instances=[inst],adapter_report_sha256=S.sha(adapter/'adapter_report.json'),output_sha256=hashes)
            S.dump(analysis/'pipeline_receipt.json',pr)
            result=S.authenticate(adapter,analysis,C);self.assertEqual(result[2],[inst]);self.assertTrue(result[3]);self.assertFalse(result[0]['publication_ready'])
            p.write_text('changed\n')
            with self.assertRaisesRegex(S.Blocked,'changed authenticated output'):S.authenticate(adapter,analysis,C)

    def test_incomplete_pipeline_produces_no_numeric_summary_or_figure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);adapter=root/'adapter';analysis=root/'analysis';historical=root/'historical'
            for p in (adapter,analysis,historical):p.mkdir()
            S.dump(adapter/'adapter_report.json',{});S.dump(analysis/'pipeline_receipt.json',{'status':'blocked'})
            args=argparse.Namespace(out=root/'summary',adapter_root=adapter,analysis_root=analysis,historical_root=historical,
                frozen_core=FROZEN/'code/curve_analysis_core.py',comparison_metadata=None,no_render=True)
            result=S.summarize(args);self.assertEqual(result['status'],'blocked')
            self.assertFalse((args.out/'summary.md').exists());self.assertFalse(list(args.out.glob('*.png')))

    @unittest.skipUnless(os.environ.get('OVERNIGHT_HISTORICAL_WAVE'),'private historical --wave fixture not supplied')
    def test_private_historical_pair_recount(self):
        root=Path(os.environ['OVERNIGHT_HISTORICAL_WAVE']);instances=list(C.INSTANCES)
        pool,diag=C.load_pools(root/'rows_sweep_giro',instances=instances)
        self.assertTrue(diag['ready']);prov=C.provenance(root/'sweep_provenance.csv')
        tables=S.derive({'historical':pool,'curve':pool},{'historical':prov,'curve':prov},C,instances)
        S.verify_tables(tables,root,'historical',instances)
        at100=next(r for r in tables['medians'] if r['level_pct']==100)
        self.assertAlmostEqual(at100['historical_median_extra_empty_km'],41.3)
        self.assertAlmostEqual(at100['historical_median_cumulative_normalized_average'],.4265734265734266)


if __name__=='__main__':unittest.main()
