"""Synthetic accounting and isolation checks; no production inputs or solves."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
import neighbor_tariffs as T
import neighbor_cells as N
import weighted_replay as R
FROZEN=Path(os.environ.get('NEIGHBOR_FROZEN_RELEASE',ROOT.parent/'price_response_curve3_20261210'))
W,C,REPAIR=N.frozen(FROZEN)

def toy(theta=1.,weights=None):
    weights=weights or T.neighbor_weights('2190L','4808',.5);phys=W.physics('giro',57)
    schedule=[];sessions=[];arcs={};stations=['2190L','4808','PARX','7880C','3127L']
    for i,s in enumerate(stations):
        node='PARX_1' if s=='PARX' else s+'_0'
        start=59.5+10*i;parts=C.session_segments(215.,3.,start,s,phys);end=parts[-1][1]
        schedule.append(dict(trips=[i],route_nodes=['PARX_0',i,node,'PARX_0'],charging_stops=dict(stations=[node],cst=[start],cet=[end],kwh=[3.])))
        arcs.update({('PARX_0',i):(0.,0.),(i,node):(0.,0.),(node,'PARX_0'):(0.,0.),(i,'PARX_0'):(0.,0.)})
        sessions.append(dict(station=s,start_min=start,arrival_soc_kwh=215.,kwh=3.))
    account=R.integrate_sessions(sessions,weights,phys,C,'2190L','4808');q=account['weighted_exposure_kwh'];cost=T.P0*(15+theta*q)
    row=dict(v=7,inst='synthetic',buses=5,accepted=True,replay_valid=True,exact_once=True,service_exact_once=True,day_matches_model=True,
        acceptance_failures=[],plug_overload_minutes=0,fee=0,reserve=36,dh_scale=1,trip_scale=1,night='none',theta=theta,physics=phys,
        schedule=schedule,charged_kwh=15.,terminal_kwh=1090.,consumption_kwh=125.,station_kwh={s:3. for s in stations},total_cost=cost,
        curve_replay=dict(exposure=q),milp=dict(optimal=True,status=2,sol_count=1,mip_gap=0,bound=cost,objective=cost,day_cost=cost,exposure=q,deadhead_kwh=0.))
    problem=SimpleNamespace(trip_energy={i:25. for i in range(5)},start_min={i:0. for i in range(5)},end_min={i:50. for i in range(5)})
    return row,problem,arcs,weights

def preparation_fixture(root):
    rank={'instances':{'caseA':{'station_ranking':{'selected':{'pS1':['3127L'],'pS2':['3127L','2190L']}}},'caseB':{'station_ranking':{'selected':{'pS1':['4808'],'pS2':['4808','2190L']}}}}}
    cases=[dict(inst='caseA',target='3127L',neighbor_terminal='7880C',direct_time_min=11.,direct_energy_kwh=13.,same_surcharge_equals_existing_pS2=False,new_build_arms=[.5,1.],build_level_pct=100),
           dict(inst='caseB',target='4808',neighbor_terminal='2190L',direct_time_min=22.,direct_energy_kwh=37.6,same_surcharge_equals_existing_pS2=True,new_build_arms=[.5],build_level_pct=100)]
    context=dict(status='OK',instances=[dict(inst=c['inst'],family='pS1',targets=[c['target']],nearest_unsurcharged_terminal=dict(from_station=c['target'],to_station=c['neighbor_terminal'],direct_time_min=c['direct_time_min'],direct_energy_kwh=c['direct_energy_kwh'])) for c in cases])
    rp=root/'rank.json';cp=root/'context.json';pp=root/'prereg.json';T.write(rp,rank);T.write(cp,context)
    T.write(pp,dict(schema='overnight-priority2-preregistration-v1',spillover=dict(cases=cases,evaluation_levels_pct=list(T.LEVELS),new_builds_max=3),
        source_sha256={str(p.resolve()):T.sha(p) for p in (rp,cp)},physics={'fixture':True},generator={'fixture':True},source_frozen={},gate={'submission_authorized':False}))
    return pp,rp,cp

class WeightedTests(unittest.TestCase):
    def test_weighted_vs_literal_manual_energy_oracle(self):
        sessions=[dict(station=s,start_min=0.,arrival_soc_kwh=50.,kwh=q) for s,q in [('2190L',12.),('4808',8.),('PARX',5.)]]
        r=R.integrate_sessions(sessions,T.neighbor_weights('2190L','4808',.5),W.physics('giro',57),C,'2190L','4808')
        self.assertEqual((r['weighted_exposure_kwh'],r['literal_support_kwh'],r['charged_kwh']),(16.,20.,25.))
        self.assertAlmostEqual(T.P0*(25+1.25*16),4.464)

    def test_curve_band_hour_and_half_weight_oracle(self):
        shape={s:[0.]*25 for s in T.STATIONS};shape['2190L'][0]=1.;shape['2190L'][1]=.5
        r=R.integrate_sessions([dict(station='2190L',start_min=59.5,arrival_soc_kwh=215.,kwh=3.)],shape,W.physics('giro',57),C)
        self.assertAlmostEqual(sum(x['kwh'] for x in r['hourly'] if x['hour']==0),1.2)
        self.assertAlmostEqual(r['weighted_exposure_kwh'],2.1)
        self.assertAlmostEqual(r['hourly'][-1]['end_min'],60.9)
        self.assertAlmostEqual(T.P0*(3+2.1),.50592)

    def test_five_bus_accounting_both_exposures_and_source_unchanged(self):
        row,p,arcs,weights=toy();original=copy.deepcopy(row)
        r=R.audit_schedule(row,p,arcs,weights,C,'2190L','4808')
        self.assertEqual(r['weighted_exposure_kwh'],4.5);self.assertEqual(r['literal_support_kwh'],6.)
        self.assertEqual((r['target_kwh'],r['neighbor_kwh']),(3.,3.));self.assertEqual(r['energy_balance_residual_kwh'],0)
        self.assertEqual(row,original)

    def test_theta0_exposure_tampering_detected_even_with_unchanged_bill(self):
        for field in ('milp','curve_replay'):
            row,p,arcs,weights=toy(0);row[field]['exposure']+=1
            with self.assertRaisesRegex(ValueError,'exposure'):R.audit_schedule(row,p,arcs,weights,C)

    def test_binary_core_remains_strict_and_binary_reduction_matches(self):
        row,p,arcs,weights=toy()
        with self.assertRaisesRegex(C.Blocked,'binary surcharge'):C.audit_schedule(row,p,arcs,weights)
        binary=T.neighbor_weights('2190L','4808',1.);row,p,arcs,_=toy(weights=binary)
        old=C.audit_schedule(row,p,arcs,binary);new=R.audit_schedule(row,p,arcs,binary,C)
        self.assertEqual(old['surcharge_kwh'],new['literal_support_kwh']);self.assertEqual(old['bill_usd'],new['bill_usd'])

    def test_joint_plug_overlap_rejected(self):
        row,p,arcs,weights=toy();bus=row['schedule'][1];bus['route_nodes'][2]='2190L_0';bus['charging_stops']=copy.deepcopy(row['schedule'][0]['charging_stops']);arcs[1,'2190L_0']=(0.,0.)
        with self.assertRaisesRegex(ValueError,'joint plug overload'):R.audit_schedule(row,p,arcs,weights,C)

    def test_zero_charging_dispatch_supported(self):
        row,p,arcs,weights=toy();row.update(charged_kwh=0.,terminal_kwh=1075.,total_cost=0.,station_kwh={})
        row['milp'].update(day_cost=0.,exposure=0.);row['curve_replay']['exposure']=0.
        for i,bus in enumerate(row['schedule']):bus.update(route_nodes=['PARX_0',i,'PARX_0'],charging_stops={k:[] for k in ('stations','cst','cet','kwh')})
        self.assertEqual(R.audit_schedule(row,p,arcs,weights,C)['weighted_exposure_kwh'],0.)

    def test_three_arms_prepare45_cells_reuse_equal_pS2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=preparation_fixture(root);before={str(p):T.sha(p) for p in inputs};out=root/'prepared';r=T.prepare(*inputs,out)
            self.assertEqual(len(r['new_build_requests']),3);self.assertEqual(len(r['prices']),45);self.assertFalse(r['submission_authorized'])
            equal=next(a for a in r['comparison_arms'] if a['inst']=='caseB' and a['alpha']==1)
            self.assertEqual(equal['family'],'pS2');self.assertTrue(equal['reuse_existing'])
            self.assertFalse(any(p['inst']=='caseB' and p['family']=='nbE' for p in r['prices']))
            self.assertEqual(before,{str(p):T.sha(p) for p in inputs})
            with self.assertRaisesRegex(ValueError,'overwrite'):T.prepare(*inputs,out)

    def test_sidecar_changed_at_flat_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r=T.prepare(*preparation_fixture(root),root/'prepared');p=next(x for x in r['prices'] if x['alpha']==.5 and x['level_pct']==0)
            folder=root/'prepared/prices';side=folder/(p['id']+'.shape.json');d=T.read(side);d['shape'][p['neighbor']]=[1.]*25;T.write(side,d)
            with self.assertRaisesRegex(ValueError,'sidecar changed'):T.authenticate_tariff(p,folder)

    def test_nonfinite_negative_other_weights_and_PARX_target_rejected(self):
        for value in (-.5,.25,2.,float('nan'),True):
            weights=T.neighbor_weights('2190L','4808',.5);weights['2190L'][0]=value
            with self.assertRaises(ValueError):T.validate_weights(weights)
        with self.assertRaises(ValueError):T.neighbor_weights('2190L','PARX',.5)

    def test_missing_timed_and_partial_native_grids_never_become_optimal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r=T.prepare(*preparation_fixture(root),root/'prepared');prices=[x for x in r['prices'] if x['inst']=='caseA' and x['family']=='nbH'];folder=root/'prepared/prices'
            row,p,arcs,weights=toy();cells=[dict(price_id=x['id'],status='timeout') for x in prices]
            result=N.admit_grid({'cells':cells},prices,folder,'caseA','unused',p,arcs,W,C,REPAIR)
            self.assertFalse(result['report']['complete_optimal']);self.assertFalse(result['report']['publication_ready']);self.assertEqual(result['accepted_rows'],[])
            result=N.admit_grid({'cells':cells[:-1]},prices,folder,'caseA','unused',p,arcs,W,C,REPAIR)
            self.assertEqual(len(result['report']['missing_cells']),1)

    def test_row_family_theta_bound_even_when_zero_exposure(self):
        price=dict(id='nbH-caseA_000',family='nbH',level_pct=0)
        N.authenticate_row_tariff(dict(family='nbH-caseA',theta=0.),price)
        for row in [dict(family='foreign',theta=0.),dict(family='nbH-caseA',theta=2.),dict(family='nbH-caseA',theta=False)]:
            with self.assertRaisesRegex(ValueError,'family/theta'):N.authenticate_row_tariff(row,price)

    def test_changed_self_consistent_helper_provenance_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);helper=folder/'synthetic_helper.py';helper.write_text('VALUE=1\n')
            inventory={'synthetic_helper':dict(file=helper.name,sha256=T.sha(helper))}
            with patch.dict(N.HELPERS,inventory,clear=True):
                expected=N.authenticate_helpers(folder/'judge.py',{'PR_WCP':str(folder)})
                N.authenticate_helpers(folder/'judge.py',{'PR_WCP':str(folder)},{'helpers':expected})
                helper.write_text('VALUE=2\n');expected['synthetic_helper']['sha256']=T.sha(helper)
                with self.assertRaisesRegex(ValueError,'unreviewed native helper'):
                    N.authenticate_helpers(folder/'judge.py',{'PR_WCP':str(folder)},{'helpers':expected})

    def test_accepted_incumbents_kept_separate_from_complete_optima(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);r=T.prepare(*preparation_fixture(root),root/'prepared');prices=[x for x in r['prices'] if x['inst']=='caseA' and x['family']=='nbH'];folder=root/'prepared/prices'
            row,problem,arcs,_=toy();cells=[dict(price_id=p['id'],status='accepted',receipt_sha256='synthetic',raw_sha256='synthetic') for p in prices]
            def native(cell,p,*args):
                weights=T.authenticate_tariff(p,folder);row,_,_,_=toy(theta=p['level_pct']/100,weights=weights)
                row['milp'].update(optimal=False,status=9,mip_gap=.1)
                return row,'accepted','accepted_milp_incumbent',weights
            with patch.object(N,'authenticate_cell',side_effect=native):
                r=N.admit_grid({'cells':cells},prices,folder,'caseA','synthetic',problem,arcs,W,C,REPAIR)
            self.assertTrue(r['report']['complete_accepted']);self.assertFalse(r['report']['complete_optimal'])
            self.assertEqual(len(r['accepted_rows']),15);self.assertEqual(r['exact_cost_rows'],[])
            self.assertFalse(r['report']['publication_ready'])

if __name__=='__main__':unittest.main()
