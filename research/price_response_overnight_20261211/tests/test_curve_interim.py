"""Complete-instance gates and real reviewed Figure15/recount integration."""
import argparse
from copy import deepcopy
import json
import os
import shutil
import subprocess
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
import rebuild_curve_interim as P
FROZEN=Path(os.environ.get('WHERE_WHEN_FROZEN_RELEASE',Path(__file__).resolve().parents[2]/'price_response_curve3_20261210'))
A,C,R=P.frozen(FROZEN)
sys.path.insert(0,str(FROZEN/'tests'))
from test_adapt_curve_collection import Fixture,write


def consistent_metrics(f):
    """Give the native-artifact fixture a consistent analytic electricity bill."""
    for outcome in f.outcomes:
        for cell in outcome['costing']['cells']:
            raw=Path(cell['raw_path']);row=C.json_read(raw)
            if row['accepted']:
                total=.0992*(row['charged_kwh']+row['theta']*row['milp']['exposure'])
                row.update(total_cost=total,day_cost_replay=total)
                row['milp'].update(day_cost=total,objective=total,bound=total if row['milp']['optimal'] else total-1)
                cell['accepted_row'].update(total_cost=total,day_cost_replay=total,milp=row['milp'])
            raw.write_text(json.dumps(row)+'\n');cell['raw_sha256']=P.sha(raw)
            rp=Path(cell['receipt_path']);rec=C.json_read(rp);rec['raw_sha256']=P.sha(raw);write(rp,rec)
            cell['receipt_sha256']=P.sha(rp);write(rp.parent/'complete.json',dict(receipt_sha256=P.sha(rp)))
    by={(o['plan_id'],c['price_id']):c for o in f.outcomes for c in o['costing']['cells']}
    for row in [*f.accepted,*f.exact]:
        c=by[row['collection']['plan_id'],row['price_id']]
        row.update(c['accepted_row'])
    write(f.directory/'plan_outcomes.json',f.outcomes);f.save_rows()


class InterimTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def fixture(self,**kw):
        f=Fixture(self.root,**kw);consistent_metrics(f);return f
    def args(self,f,**kw):
        labels={mode:dict(solver_version='fixture',initialization='fixture',convergence='fixture') for mode in ('historical','curve')}
        metadata=write(self.root/'metadata.json',labels)
        a=argparse.Namespace(collections_root=f.collections,wave=f.wave,manifest=[f.manifest],frozen_release=FROZEN,
            historical_root=Path(os.environ.get('LEGACY_ANALYSIS_ROOT',self.root/'historical')),out=self.root/'interim_output',private_dir=self.root/'private',
            comparison_metadata=metadata,instances=[f.inst],discover_complete=False,python=sys.executable)
        for k,v in kw.items():setattr(a,k,v)
        return a
    def test_complete_subset_stays_subset_and_keeps_whole_plan_union(self):
        f=self.fixture();f.adapt();report,pools,diag=P.authenticate_subset(C,f.out,[f.inst])
        self.assertTrue(report['scope_ready']);self.assertFalse(report['publication_ready'])
        self.assertEqual(set(pools[f.inst]),{'giro',f.ids['candidate']});self.assertEqual(diag['complete_cells'],30)
    def test_timed_candidate_blocks_whole_instance_even_if_giro_complete(self):
        f=self.fixture(timed={('candidate',200)});f.adapt()
        with self.assertRaisesRegex(ValueError,'not scope_ready'):P.authenticate_subset(C,f.out,[f.inst])
    def test_missing_candidate_cell_cannot_shrink_comparison(self):
        f=self.fixture(missing={('candidate',200)});f.adapt()
        with self.assertRaisesRegex(ValueError,'not scope_ready'):P.authenticate_subset(C,f.out,[f.inst])
    def test_selected_plan_inventory_cannot_be_relabelled_to_hide_candidate(self):
        f=self.fixture();f.adapt();report=C.json_read(f.out/'adapter_report.json');report['instances'][f.inst]['eligible_plans']=['giro'];write(f.out/'adapter_report.json',report)
        with self.assertRaisesRegex(ValueError,'union differs'):P.authenticate_subset(C,f.out,[f.inst])
    def test_changed_export_cannot_pass_subset_gate(self):
        f=self.fixture();f.adapt();p=f.out/'rows_sweep_curve'/f.inst/'giro.jsonl';p.write_text(p.read_text()+' ')
        with self.assertRaisesRegex(ValueError,'export changed'):P.authenticate_subset(C,f.out,[f.inst])
    def test_auto_discovery_reports_omissions_and_keeps_only_whole_complete_instance(self):
        f=self.fixture();a=self.args(f,instances=None);chosen,omitted=P.choose_instances(a,A,C,self.root/'discovery')
        self.assertEqual(chosen,[f.inst]);self.assertEqual(len(omitted),8)
        self.assertTrue(all(x['reason'] and x['adapter_report'] for x in omitted))
    def test_all_partial_discovery_produces_no_figure(self):
        f=self.fixture(timed={('candidate',200)});a=self.args(f,instances=None)
        with self.assertRaisesRegex(ValueError,'No complete costed'):P.choose_instances(a,A,C,self.root/'discovery')
        self.assertFalse(a.out.exists())
    def test_sources_and_full_result_directories_are_protected(self):
        f=self.fixture();a=self.args(f,out=f.wave/'figs_curve_interim')
        with self.assertRaisesRegex(ValueError,'outside source'):P.isolation(a,R)
        a=self.args(f);a.out.mkdir();write(a.out/'pipeline_receipt.json',dict(schema='curve-analysis-pipeline-v1',status='verified'))
        before=(a.out/'pipeline_receipt.json').read_bytes()
        with self.assertRaisesRegex(ValueError,'foreign/full-curve'):P.rebuild(a,A,C,R)
        self.assertEqual((a.out/'pipeline_receipt.json').read_bytes(),before)
    def test_unknown_or_duplicate_explicit_instance_rejected(self):
        f=self.fixture();a=self.args(f,instances=[f.inst,f.inst])
        with self.assertRaisesRegex(ValueError,'duplicate'):P.choose_instances(a,A,C,self.root/'private')
    def test_unreviewed_frozen_source_refused(self):
        p=self.root/'frozen/code';p.mkdir(parents=True)
        (p/'adapt_curve_collection.py').write_text('changed\n')
        with self.assertRaisesRegex(ValueError,'frozen source differs'):P.frozen(p.parent)
    @unittest.skipUnless(os.environ.get('LEGACY_ANALYSIS_ROOT'),'Set LEGACY_ANALYSIS_ROOT to audited legacy source view')
    def test_real_legacy_chain_recounts_subset_and_titles_figure(self):
        f=self.fixture();a=self.args(f);before={str(p):P.sha(p) for p in f.wave.rglob('*') if p.is_file()}
        report=P.rebuild(a,A,C,R)
        self.assertEqual(report['status'],'verified',report['reasons']);self.assertEqual(report['instances'],[f.inst])
        self.assertTrue(report['interim']);self.assertFalse(report['full_campaign_publication_ready']);self.assertFalse(report['adapter_publication_ready'])
        self.assertEqual(report['independent_selection_recount']['cells'],15)
        self.assertEqual([s['sentinel'] for s in report['stages'] if s['sentinel']],['RECOUNT OK','RECOUNT15 OK'])
        caption=(a.out/'fig15_response_curve_caption.md').read_text()
        self.assertIn('Interim, 1 of 9 instances',caption);self.assertIn('reporting materiality tolerance',caption)
        self.assertNotIn('every plan costed exactly',caption);self.assertIn('not bounds on the globally optimal response',caption)
        self.assertEqual({r['inst'] for r in C.csv_read(a.out/'sweep_table.csv')},{f.inst})
        for name,h in report['output_sha256'].items():self.assertEqual(P.sha(a.out/name),h)
        self.assertEqual(before,{p:P.sha(p) for p in before})
        if shutil.which('pdftotext'):
            pdftext=subprocess.check_output(['pdftotext',str(a.out/'fig15_response_curve.pdf'),'-'],text=True)
        else:
            try:
                from pypdf import PdfReader
                pdftext=''.join(page.extract_text() for page in PdfReader(a.out/'fig15_response_curve.pdf').pages)
            except ImportError:
                try:import pymupdf as fitz
                except ImportError:import fitz
                with fitz.open(a.out/'fig15_response_curve.pdf') as pdf:pdftext=''.join(page.get_text() for page in pdf)
        self.assertIn('Interim, 1 of 9 instances',pdftext)
    @unittest.skipUnless(os.environ.get('LEGACY_ANALYSIS_ROOT'),'Set LEGACY_ANALYSIS_ROOT to audited legacy source view')
    def test_recount_failure_prevents_verified_receipt(self):
        f=self.fixture();a=self.args(f)
        with patch.object(R,'execute',side_effect=ValueError('independent recount failed')):report=P.rebuild(a,A,C,R)
        self.assertEqual(report['status'],'blocked');self.assertIn('recount failed',report['reasons'][0]);self.assertFalse((a.out/'fig15_response_curve.pdf').exists())

if __name__=='__main__':unittest.main()
