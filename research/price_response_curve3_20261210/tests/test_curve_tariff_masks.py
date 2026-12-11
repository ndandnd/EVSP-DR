import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('masks', Path(__file__).resolve().parents[1]/'code/curve_tariff_masks.py')
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def schedule(start, end, energy=1, station='JON_A_0'):
    return [{'charging_stops': {'stations':[station], 'cst':[start], 'cet':[end], 'kwh':[energy]}}]


class MasksTests(unittest.TestCase):
    def test_fractional_hour_crossing(self):
        cells, energy = M.charging_cells(schedule(59.8,60.2), ['JON_A'])
        self.assertEqual(cells,{('JON_A',0),('JON_A',1)});self.assertEqual(energy,1)

    def test_half_open_boundaries(self):
        self.assertEqual(M.charging_cells(schedule(59,60),['JON_A'])[0],{('JON_A',0)})
        self.assertEqual(M.charging_cells(schedule(60,120),['JON_A'])[0],{('JON_A',1)})

    def test_zero_energy_and_day_end(self):
        self.assertEqual(M.charging_cells(schedule(40,45,0),['JON_A'])[0],set())
        self.assertEqual(M.charging_cells(schedule(1439,1560),['JON_A'])[0],{('JON_A',23),('JON_A',24)})

    def test_invalid_session_and_mismatched_arrays(self):
        for s in [schedule(60,60),schedule(-1,1),schedule(1,float('nan')),schedule(1,2,station='UNKNOWN')]:
            with self.assertRaises(ValueError):M.charging_cells(s,['JON_A'])
        s=schedule(1,2);s[0]['charging_stops']['kwh']=[]
        with self.assertRaises(ValueError):M.charging_cells(s,['JON_A'])

    def test_ties_and_unaccepted_rows(self):
        r={'accepted':True,'replay_valid':True,'exact_once':True,'buses':5,'schedule':schedule(1,2),
           'service_exact_once':True,'day_matches_model':True,'plug_overload_minutes':0,'acceptance_failures':[],
           'v':7,'fee':0,'reserve':36,'physics':{'charge_curve':'giro','depot_kw':60,'battery_kwh':240,'max_trip2trip':57,'start_full':True},
           'price_id':'flat_000','milp':{'optimal':True,'status':2,'day_cost':10.},
           'collection':{'plan_id':'giro','origins':[{'source_kind':'giro_fixed_duties'}]}}
        g=copy.deepcopy(r);g['collection']={'plan_id':'gen','origins':[{'source_kind':'mip','build_price':'fp_050'}]}
        bad=copy.deepcopy(g);bad['accepted']=False;bad['milp']['day_cost']=1
        chosen,ties=M.choose_winner([r,g,bad],'flat_000',True)
        self.assertEqual(chosen['collection']['plan_id'],'gen');self.assertEqual(len(ties),2)
        timed=copy.deepcopy(g);timed['milp']['optimal']=False
        with self.assertRaises(ValueError):M.choose_winner([timed],'flat_000')
        for field,value in [('service_exact_once',False),('plug_overload_minutes',1),('day_matches_model',False)]:
            bad=copy.deepcopy(r);bad[field]=value
            with self.assertRaises(ValueError):M.choose_winner([bad],'flat_000')
        bad=copy.deepcopy(r);bad['physics']['charge_curve']='none'
        with self.assertRaises(ValueError):M.choose_winner([bad],'flat_000')

    def test_union_has_previous_cells(self):
        a={'A':[1,0,0]};b={'A':[0,0,1]}
        self.assertEqual(M.union_mask(a,b),{'A':[1.,0.,1.]})

    def test_new_price_family_is_idempotent_and_preserves_old(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);base=d/'flat.csv';base.write_text('time_block,station,cost\n0,A,0.1\n1,A,0.1\n')
            out=d/'prices';shape={'A':[0,1]}
            hashes=M.write_prices(base,shape,'ownCurve-X',out,[0,5,100])
            self.assertEqual(len(hashes),6)
            self.assertEqual(hashes,M.write_prices(base,shape,'ownCurve-X',out,[0,5,100]))
            before={p.name:p.read_bytes() for p in out.iterdir()}
            with self.assertRaises(ValueError):M.write_prices(base,{'A':[1,1]},'ownCurve-X',out,[0,5,100])
            self.assertEqual(before,{p.name:p.read_bytes() for p in out.iterdir()})
            self.assertIn('1,A,0.2', (out/'ownCurve-X_100.csv').read_text())


if __name__=='__main__':unittest.main()
