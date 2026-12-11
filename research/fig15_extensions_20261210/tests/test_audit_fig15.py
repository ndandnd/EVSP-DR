"""Solver-free tests for provenance ablation, baseline changes and native recount."""
import csv
from pathlib import Path
import tempfile
import unittest
import argparse
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import audit_fig15 as A

PRIVATE_WAVE=None


def plan(intercept, exposure, km=0):
    return {l:dict(bill=intercept+l/100*exposure,exposure=exposure,dh_km=km,charged=100) for l in A.LEVELS}


class AuditTests(unittest.TestCase):
    def test_multiply_sourced_plan_survives_one_source_deletion(self):
        pool={'giro':plan(100,20),'a':plan(100,15),'b':plan(101,1)}
        reduced,origins=A.omit_level(pool,{'a':{10,20},'b':{10}},10)
        self.assertEqual(set(reduced),{'giro','a'})
        self.assertEqual(origins,{'a':{20}})

    def test_giro_cannot_be_deleted(self):
        p={'giro':plan(100,20),'a':plan(100,10)}
        r,o=A.omit_level(p,{'a':{0}},0)
        self.assertEqual(set(r),{'giro'})
        base,selected,switch=A.choose(r,o)
        self.assertEqual(base,'giro');self.assertEqual(set(selected.values()),{'giro'});self.assertIsNone(switch)

    def test_new_baseline_can_remove_apparent_switch(self):
        pool={'giro':plan(120,10),'flat':plan(100,10),'switch':plan(100.8,0)}
        base,selected,switch=A.choose(pool,{'flat':{0},'switch':{100}})
        self.assertEqual((base,switch),('flat',(5,10)))
        reduced,origins=A.omit_level(pool,{'flat':{0},'switch':{100}},0)
        self.assertEqual(A.choose(reduced,origins)[0],'switch')
        self.assertIsNone(A.choose(reduced,origins)[2])

    def test_incumbent_policy_and_stored_minimum_are_distinct(self):
        pool={'giro':plan(100,10),'a':plan(101,10)}
        pool['a'][5]['bill']=pool['giro'][5]['bill']-.001
        b,s,_=A.choose(pool,{'a':{5}})
        _,point,_=A.choose(pool,{'a':{5}},pointwise=True)
        self.assertEqual(b,'giro');self.assertEqual(s[5],'giro');self.assertEqual(point[5],'a')

    def test_deletion_pointwise_bill_cannot_improve(self):
        pool={'giro':plan(100,20),'a':plan(101,10),'b':plan(103,0)}
        for removed in (0,5):
            reduced,_=A.omit_level(pool,{'a':{0},'b':{5}},removed)
            for level in A.LEVELS:
                self.assertGreaterEqual(min(p[level]['bill'] for p in reduced.values()),min(p[level]['bill'] for p in pool.values()))

    def test_rebased_and_anchored_denominators_remain_separate(self):
        original={'giro':plan(100,40,2),'a':plan(100,20,5)}
        reduced={'giro':original['giro']}
        rows=A.metrics(reduced,'giro',{l:'giro' for l in A.LEVELS},original,'a','I','delete',0)
        r=next(x for x in rows if x['level_pct']==100)
        self.assertEqual(r['retention_pct'],100);self.assertEqual(r['anchored_retention_pct'],200)
        self.assertEqual(r['extra_empty_km'],0);self.assertEqual(r['anchored_extra_empty_km'],-3)

    def test_unmapped_provenance_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'runs_table.csv').write_text('inst,family,arm,base,plan_ids,level_pct\nI,fpC,simple,runs_fp,,100\n')
            with self.assertRaisesRegex(ValueError,'unmapped'):
                A.origins_for({'I':{'giro':{},'unknown':{}}},root)

    def test_actual_historical_recount_and_all_deletion_cases(self):
        if PRIVATE_WAVE is None:
            self.skipTest('Private dataset integration requires --wave; no dataset is bundled')
        wave=PRIVATE_WAVE
        with tempfile.TemporaryDirectory() as d:
            result=A.audit(wave,Path(d),render=False)
            self.assertEqual(result['status'],'verified')
            self.assertEqual(result['complete_plans'],251)
            self.assertEqual(result['complete_cells'],3765)
            self.assertEqual(result['deletions'],99)
            self.assertEqual(result['deletions_same_switch'],93)
            self.assertEqual(result['nontrivial_deletions'],88)
            self.assertEqual(result['nontrivial_deletions_same_switch'],82)
            self.assertEqual(result['selected_plan_deletions'],24)
            self.assertEqual(result['selected_plan_deletions_same_switch'],18)
            self.assertEqual(result['multi_origin_plan_count'],4)
            self.assertLess(result['max_full_policy_regret_usd'],1e-5)
            rows=A.read_csv(Path(d)/'median_sensitivity.csv')
            self.assertEqual(len(rows),15*(2+11))
            self.assertTrue(all(float(r['min_removed_pool_regret_pct'])>=-1e-8 for r in rows))
            self.assertEqual(set(result['instances']),{f'Case {n:02d}' for n in range(1,10)})
            self.assertNotIn('source_hashes',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--wave',type=Path,help='Private historical input; integration is skipped if omitted')
    opts,remaining=parser.parse_known_args()
    PRIVATE_WAVE=opts.wave
    unittest.main(argv=[sys.argv[0],*remaining],verbosity=2)
