"""Four tiny local synthetic native-v7 MILPs; never reads campaign routes."""
import copy
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
import neighbor_cells as N
import neighbor_tariffs as T
import weighted_replay as R

@unittest.skipUnless(os.environ.get('PR_WCP'),'native test requires explicit frozen PR_WCP and local Gurobi license')
class NativeWeightedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.release=Path(os.environ.get('NEIGHBOR_FROZEN_RELEASE',ROOT.parent/'price_response_curve3_20261210'))
        cls.W,cls.core,_=N.frozen(cls.release);path=cls.release/'code_judge/evaluate_blocks_v7.py'
        if T.sha(path)!=N.JUDGE_SHA:raise RuntimeError('unreviewed native judge')
        N.authenticate_helpers(path,{'PR_WCP':os.environ['PR_WCP']})
        spec=importlib.util.spec_from_file_location('neighbor_native_judge',path);cls.J=importlib.util.module_from_spec(spec);spec.loader.exec_module(cls.J)

    def solve(self,weights,theta=1.,station='2190L'):
        J=self.J;ctp=J.ctp;dep=J.EB.DEPOT;node='PARX_1' if station=='PARX' else station+'_0';start=59.5
        duration=3. if station=='PARX' else 1/150*60+2/120*60
        departure=start+duration+.05
        arcs={(dep,1):(0.,0.),(1,node):(0.,0.),(node,2):(0.,0.),(2,dep):(0.,0.)}
        ctx=SimpleNamespace(g=240.,reserve=36.,fee=0.,target=0.,horizon=180.,fleet_cap=None,
            plugs=dict(ctp.DEFAULT_PLUGS),arc=arcs,prices={s:{h:T.P0*(1+theta*weights[s][h]) for h in range(25)} for s in weights},
            power=J.StationPower.from_mapping({'charge_kw':240.,'station_kw':{'PARX':60.}}),
            problem=SimpleNamespace(trips=[1,2],start_min={1:0.,2:departure},end_min={1:start,2:departure+2},trip_energy={1:25.,2:182.}))
        ctx.capacitated=lambda s:ctx.plugs.get(J.base_station_name(s)) is not None
        records=[dict(trips=[1,2],route_nodes=[dep,1,node,2,dep],charging_stops=ctp.stops_dict([]))];original=copy.deepcopy(records)
        curves=J.curves_for('giro',240.)
        with ctp.start_fee(0.):
            routes,info=J.reopt(ctx,records,choice='all',shape=weights,theta=theta,tie=False,seconds=10,threads=1,curves=curves)
            self.assertTrue(routes,info);self.assertTrue(info['optimal'],info)
            replay=J.replay_schedule(ctx,curves,routes,weights)
        self.assertEqual(records,original);self.assertTrue(replay['valid']);self.assertTrue(J.acceptance(replay,info,abs(replay['continuous_cost']-info['day_cost'])<1e-6)['accepted'])
        self.assertAlmostEqual(replay['charged_kwh'],3.,places=6)
        station_id,a,b,q=ctp.stop_list(routes[0])[0]
        account=R.integrate_sessions([dict(station=station,start_min=a,arrival_soc_kwh=215.,kwh=q)],weights,self.W.physics('giro',57),self.core,'3127L','2190L')
        self.assertAlmostEqual(b-a,duration,places=6)
        self.assertAlmostEqual(info['exposure'],account['weighted_exposure_kwh'],places=6)
        self.assertAlmostEqual(replay['exposure'],account['weighted_exposure_kwh'],places=6)
        self.assertAlmostEqual(info['day_cost'],T.P0*(3+theta*account['weighted_exposure_kwh']),places=6)
        return info,replay,account

    def test_native_half_weight_all_day(self):
        info,_,a=self.solve(T.neighbor_weights('3127L','2190L',.5))
        self.assertAlmostEqual(info['exposure'],1.5,places=6);self.assertAlmostEqual(info['day_cost'],.4464,places=6)
        self.assertAlmostEqual(a['literal_support_kwh'],3.,places=6)

    def test_native_half_weight_soc_and_hour_boundary(self):
        weights=T.neighbor_weights('3127L','2190L',.5);weights['2190L'][1]=1.
        info,_,a=self.solve(weights)
        self.assertAlmostEqual(sum(x['kwh'] for x in a['hourly'] if x['hour']==0),1.2,places=6)
        self.assertAlmostEqual(info['exposure'],2.4,places=6);self.assertAlmostEqual(info['day_cost'],.53568,places=6)

    def test_native_flat_still_reports_weighted_exposure(self):
        info,_,a=self.solve(T.neighbor_weights('3127L','2190L',.5),theta=0)
        self.assertAlmostEqual(info['exposure'],1.5,places=6);self.assertAlmostEqual(info['day_cost'],.2976,places=6)

    def test_native_PARX_remains60_and_unsurcharged(self):
        info,_,a=self.solve(T.neighbor_weights('3127L','2190L',.5),station='PARX')
        self.assertAlmostEqual(info['exposure'],0.,places=6);self.assertAlmostEqual(info['day_cost'],.2976,places=6)
        self.assertAlmostEqual(a['literal_support_kwh'],0.,places=6)

if __name__=='__main__':unittest.main()
