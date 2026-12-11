"""Solver-free tariff and manifest authentication tests; synthetic inputs only."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'code/prepare_where_when.py'
SPEC = importlib.util.spec_from_file_location('prepare_where_when', SCRIPT)
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


class PreparationTests(unittest.TestCase):
    def setUp(self, uniform_count=1):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.wave, self.release, self.data = [self.root / x for x in ('historical', 'frozen', 'reference')]
        self.inputs = {}
        self.stations = ['A', 'B', 'C', 'D', 'E', 'PARX']
        self.base = 0.09920000000000001
        refs = {}
        for name in ('Ref_dict.csv', 'par_ref_dhd.csv'):
            refs[name] = m.digest(self.write(self.data / name, (name + '\n').encode()))
        hashes = {}
        for key, relative in [('runner_sha256', 'code/run_gen_curve3.py'),
                              ('validator_sha256', 'code/validate_selection_curve3.py'),
                              ('judge_sha256', 'code_judge/evaluate_blocks_v7.py')]:
            hashes[key] = m.digest(self.write(self.release / relative, relative.encode()))
        common = dict(hashes, solver_tree_sha256='a' * 64, schema='price-response-curve3-private-manifest-v1')
        fp, pk = dict(common, tasks=[]), dict(common, tasks=[])
        for index in range(9):
            inst = f'case{index}'
            # Case 0 has a whole-grid place closure; others have two stations.
            active = self.stations if index < uniform_count else self.stations[:2]
            footprint = {s: [float(s in active and hour == 8) for hour in range(25)] for s in self.stations}
            place, time = m.projections(footprint)
            shapes = dict(fpC=footprint, fpS=place, fpH=time)
            shapes.update({f: {s: [float(h in range(6 + j, 11 + j)) for h in range(25)]
                               for s in self.stations} for j, f in enumerate(m.FAMILIES[3:])})
            seeds = [dict(charging_stops=dict(stations=[s + '_0' for s in active],
                cst=[480.5] * len(active), cet=[481.5] * len(active), kwh=[1.5] * len(active)))]
            csv_sha = m.digest(self.write(self.wave / f'root/instances/{inst}.csv', b'instance\n'))
            seed_sha = m.digest(self.write(self.wave / f'root/seeds/giro_{inst}.json', m.encoded(seeds)))
            rows = []
            for family, shape in shapes.items():
                for level in m.LEVELS if family.startswith('fp') else m.PEAK_LEVELS:
                    pid = f'{family}-{inst}_{level:03d}'
                    raw = m.price_bytes(self.base, shape, level)
                    # Simulate incomplete mirror: footprint/intermediate prices absent locally.
                    if family.startswith('pk') or level in (0, 100):
                        self.write(self.wave / f'root/prices/{pid}.csv', raw)
                        self.write(self.wave / f'root/prices/{pid}.shape.json', m.shape_bytes(family, inst, shape, level))
                    if family == 'fpC':
                        rows.append(dict(price_id=pid, prices_sha256=m.digest(raw)))
            self.write(self.wave / f'rows_sweep_giro/{inst}/giro.jsonl',
                       b''.join(json.dumps(r).encode() + b'\n' for r in rows))
            template = dict(m.SETTINGS, inst=inst, csv_sha256=csv_sha, seeds_sha256=seed_sha)
            for level in [0, 5, 10, 15, 20, 25, 35, 50, 75, 100, 200]:
                pid = f'fpC-{inst}_{level:03d}'
                fp['tasks'].append(dict(template, id=pid, price_id=pid,
                                      prices_sha256=m.digest(m.price_bytes(self.base, footprint, level))))
            for family in m.FAMILIES[3:]:
                pid = f'{family}-{inst}_100'
                pk['tasks'].append(dict(template, id=pid, price_id=pid,
                                      prices_sha256=m.digest(m.price_bytes(self.base, shapes[family], 100))))
        judge = dict(judge_version=7, judge_sha256=hashes['judge_sha256'],
                     helpers={'one': {'sha256': 'b' * 64, 'path': '/native/one.py'}})
        preflight = dict(status='verified', builds=[dict(judge=judge, fingerprint=dict(
            solver_tree_sha256='a' * 64, ref_dict_sha256=refs['Ref_dict.csv'], dhd_sha256=refs['par_ref_dhd.csv'],
            charge_curve='giro', station_kw={'PARX':60}, battery_kwh=240, reserve_kwh=36,
            max_trip2trip_min=57.0, start_fee=0))])
        for name, value in [('fp.json', fp), ('pk.json', pk), ('preflight.json', preflight)]:
            self.write(self.root / name, m.encoded(value))
        self.args = dict(wave=self.wave, footprint_manifest=self.root/'fp.json', peak_manifest=self.root/'pk.json',
                         judge_preflight=self.root/'preflight.json', frozen_release=self.release, data=self.data,
                         out=self.root/'prepared', remote_wave='/native/wave', runtime_release='/native/frozen',
                         runtime_design_root='/native/new/private/prepared', footprint_runtime_manifest='/native/fp.json',
                         peak_runtime_manifest='/native/pk.json')

    def write(self, path, raw):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        self.inputs[path] = m.digest(raw)
        return raw

    def mutate(self, path, change):
        obj = json.loads(path.read_text()); change(obj); path.write_bytes(m.encoded(obj))

    def refuse(self):
        with self.assertRaises(m.Refused):
            m.prepare(**self.args)
        self.assertFalse(self.args['out'].exists())

    def test_complete90_and567_preserve_inputs_and_authenticate_outputs(self):
        receipt = m.prepare(**self.args)
        self.assertEqual(receipt['counts']['new_builds'], 90)
        self.assertEqual(receipt['uniform_place_instances'], ['case0'])
        out = self.args['out']; design = json.loads((out/'design.json').read_text())
        manifest = json.loads((out/'manifest_where_when_curve_giro_g0.json').read_text())
        self.assertEqual(len(manifest['tasks']), len({t['id'] for t in manifest['tasks']}))
        self.assertEqual(sum(len(v['prices']) for v in design['instances'].values()), 567)
        for t in manifest['tasks']:
            for k, expected in m.SETTINGS.items(): self.assertEqual(t[k], expected)
            self.assertIn('data_where_when_curve_20261211', t['data_dir'])
        for path, sha in self.inputs.items(): self.assertEqual(m.digest(path.read_bytes()), sha)
        for path, sha in receipt['output_sha256'].items(): self.assertEqual(m.digest((out/path).read_bytes()), sha)
        self.assertEqual(design['instances']['case0']['source_baseline_exposures']['total_recorded_kwh'], 9.0)
        for f in m.FAMILIES[:3]:
            self.assertEqual(design['instances']['case0']['source_baseline_exposures']['by_family_kwh'][f], 9.0)
        self.assertEqual(design['instances']['case1']['masks']['fpS']['n_cells'], 50)
        self.assertEqual(design['instances']['case1']['neutral_curve_baseline_exposure']['status'], 'pending_common_pool_costing')

    def test_existing_output_refuses_without_modification(self):
        self.args['out'].mkdir(); p=self.args['out']/'sentinel'; p.write_text('keep')
        with self.assertRaises(m.Refused): m.prepare(**self.args)
        self.assertEqual(p.read_text(), 'keep')

    def test_changed_price_anchor_refuses(self):
        p=self.wave/'root/prices/fpS-case0_100.csv'
        p.write_bytes(p.read_bytes().replace(b'0.19840000000000002', b'0.2', 1)); self.refuse()

    def test_numeric_equal_different_price_bytes_refuse(self):
        p=self.wave/'root/prices/fpS-case0_000.csv'
        p.write_bytes(p.read_bytes().replace(b'0.09920000000000001', b'0.0992', 1)); self.refuse()

    def test_nonbinary_shape_refuses(self):
        self.mutate(self.wave/'root/prices/fpS-case0_100.shape.json',lambda d:d['shape']['A'].__setitem__(0,.5)); self.refuse()

    def test_incorrect_projection_refuses(self):
        self.mutate(self.wave/'root/prices/fpS-case0_100.shape.json',lambda d:d['shape']['A'].__setitem__(0,0.)); self.refuse()

    def test_wrong_historical_hash_refuses_missing_price(self):
        p=self.wave/'rows_sweep_giro/case0/giro.jsonl'; rows=[json.loads(x) for x in p.read_text().splitlines()]
        rows[1]['prices_sha256']='f'*64; p.write_text('\n'.join(json.dumps(r) for r in rows)+'\n'); self.refuse()

    def test_changed_scientific_setting_refuses(self):
        self.mutate(self.root/'fp.json',lambda d:d['tasks'][0].__setitem__('seed_joint',False)); self.refuse()

    def test_template_price_hash_mismatch_refuses(self):
        self.mutate(self.root/'fp.json',lambda d:d['tasks'][0].__setitem__('prices_sha256','z'*64)); self.refuse()

    def test_native_physics_mismatch_refuses(self):
        self.mutate(self.root/'preflight.json',lambda d:d['builds'][0]['fingerprint'].__setitem__('station_kw',{'PARX':240})); self.refuse()

    def test_changed_frozen_judge_refuses(self):
        (self.release/'code_judge/evaluate_blocks_v7.py').write_text('different'); self.refuse()

    def test_changed_native_helper_refuses(self):
        def change(d):
            d['builds'].append(copy.deepcopy(d['builds'][0])); d['builds'][1]['judge']['helpers']['one']['sha256']='x'*64
        self.mutate(self.root/'preflight.json',change); self.refuse()

    def test_reference_hash_mismatch_refuses(self):
        (self.data/'Ref_dict.csv').write_text('different'); self.refuse()

    def test_new_level_existing_conflict_refuses(self):
        self.write(self.wave/'root/prices/fpS-case0_025.csv', b'time_block,station,cost\n'); self.refuse()

    def test_seed_profile_array_truncation_refuses(self):
        with self.assertRaises(m.Refused): m.seed_profile([dict(charging_stops=dict(stations=['A_0'],cst=[],cet=[],kwh=[]))],['A'])

    def test_profile_reproduces_integer_minute_and_24_cap(self):
        load, mask, sessions=m.seed_profile([dict(charging_stops=dict(stations=['A_0','A_1'],cst=[59.9,1500.2],cet=[61.9,1500.4],kwh=[4,3]))],['A'])
        self.assertEqual(mask,{('A',0),('A',1),('A',24)})
        self.assertEqual(load['A'][0],2); self.assertEqual(load['A'][1],2);self.assertEqual(load['A'][24],3)
        self.assertEqual(sessions,2)

    def test_empty_and_full_projection_degeneracies(self):
        for value in (0.,1.):
            shape={s:[value]*25 for s in self.stations};self.assertEqual(m.projections(shape),(shape,shape))

    def test_duplicate_price_cell_refuses(self):
        shape={s:[0.]*25 for s in self.stations}; raw=m.price_bytes(self.base,shape,0)
        with self.assertRaises(m.Refused): m.validate_prices(raw+raw.splitlines()[1]+b'\n',self.base,shape,0)

    def overlay(self, mutation=None, wrong_hash=False):
        original=json.loads((self.wave/'root/prices/fpC-case0_100.shape.json').read_text())
        original['theta']=.02; original['note']='native serialization retained'
        if mutation: mutation(original)
        raw=json.dumps(original,sort_keys=True).encode()+b'\n'
        self.write(self.root/'overlay/fpC-case0_002.shape.json',raw)
        audit=dict(status='failed',errors=[dict(kind='hash',target='/native/wave/root/prices/fpC-case0_002.shape.json',
                                              actual='x'*64 if wrong_hash else m.digest(raw))])
        self.write(self.root/'native_audit.json',m.encoded(audit))
        self.args.update(native_reference_prices=self.root/'overlay',native_reference_audit=self.root/'native_audit.json')
        return raw

    def test_authenticated_native_metadata_and_bytes_preserved(self):
        raw=self.overlay();m.prepare(**self.args)
        self.assertEqual((self.args['out']/'staged_prices/fpC-case0_002.shape.json').read_bytes(),raw)
        design=json.loads((self.args['out']/'design.json').read_text())
        self.assertEqual(design['authenticated_native_reference_differences'][0]['difference'],'nonphysical_metadata_only')

    def test_native_overlay_physics_difference_refuses(self):
        self.overlay(lambda d:d['shape']['A'].__setitem__(0,1.));self.refuse()

    def test_native_overlay_hash_difference_refuses(self):
        self.overlay(wrong_hash=True);self.refuse()

    def test_native_overlay_level_difference_refuses(self):
        self.overlay(lambda d:d.__setitem__('theta',.03));self.refuse()

    def enable_revised(self):
        source=self.root/'original_recorded.csv';self.write(source,b'synthetic source for test only\n')
        audit=dict(status='OK',source=str(source),source_sha256=m.digest(source.read_bytes()),instances=[])
        for index in range(9):
            inst=f'case{index}';path=self.wave/f'root/seeds/giro_{inst}.json';seeds=json.loads(path.read_text())
            rank=m.rank_recorded_station_energy(seeds,self.stations)
            audit['instances'].append(dict(inst=inst,seed_sha256=m.digest(path.read_bytes()),
                sessions=len(seeds[0]['charging_stops']['stations']),station_kwh=rank['station_recorded_kwh_decimal'],
                terminal_rank=[r['station'] for r in rank['ranked_terminals']],
                pS1=dict(stations=rank['selected']['pS1']),pS2=dict(stations=rank['selected']['pS2'])))
        self.write(self.root/'energy_audit.json',m.encoded(audit))
        self.args.update(revised_station_study=True,recorded_energy_audit=self.root/'energy_audit.json')

    def test_revised50_plus72_and93_cells_retains_uniform_controls(self):
        self.setUp(uniform_count=8);self.enable_revised();receipt=m.prepare(**self.args)
        self.assertEqual(receipt['counts']['initial_builds'],50)
        self.assertEqual(receipt['counts']['station_builds'],72)
        self.assertEqual(receipt['counts']['evaluation_prices'],837)
        out=self.args['out'];d=json.loads((out/'design.json').read_text())
        self.assertEqual(d['schema'],'where-when-design-v2')
        initial=json.loads((out/'manifest_where_when_curve_giro_g0.json').read_text())['tasks']
        station=json.loads((out/'manifest_ranked_station_curve_giro_g0.json').read_text())['tasks']
        self.assertEqual(sum(t['price_id'].startswith('fpH-') for t in initial),45)
        self.assertEqual({t['inst'] for t in initial if t['price_id'].startswith('fpS-')},{'case8'})
        self.assertEqual({int(t['price_id'].rsplit('_',1)[1]) for t in station},{25,50,100,200})
        self.assertEqual({x['group'] for x in d['manifests']},{'footprint','place_time','peak','ranked_station'})
        for inst,info in d['instances'].items():
            self.assertEqual(len(info['prices']),93)
            self.assertEqual(sum(p['family']=='fpS' for p in info['prices']),15)
            self.assertEqual(info['masks']['pS1']['n_cells'],25);self.assertEqual(info['masks']['pS2']['n_cells'],50)
            self.assertNotIn('PARX',info['masks']['pS2']['stations'])
            self.assertEqual(info['masks']['pS1']['stations'],['A'])
            self.assertEqual(info['masks']['pS2']['stations'],['A','B'])
            self.assertEqual(d['expected_builds_per_instance'][inst],32 if inst=='case8' else 27)

    def test_recorded_energy_rank_excludes_depot_breaks_decimal_tie_by_id(self):
        seeds=[dict(charging_stops=dict(stations=['B_0','A_0','A_1','PARX_0'],
                    kwh=[.3,.1,.2,10000],cst=[0,1,2,3],cet=[999,1,2,3]))]
        rank=m.rank_recorded_station_energy(seeds,['PARX','B','A'])
        self.assertEqual(rank['selected'],dict(pS1=['A'],pS2=['A','B']))
        self.assertAlmostEqual(rank['selected_shares']['pS1']['terminal_share'],.5)
        self.assertLess(rank['selected_shares']['pS2']['all_charging_share'],.001)
        seeds[0]['charging_stops']['cet']=[0,9999,3,4]
        self.assertEqual(rank,m.rank_recorded_station_energy(seeds,['PARX','B','A']))

    def test_revised_requires_original_source_audit(self):
        self.args['revised_station_study']=True;self.refuse()

    def test_revised_rejects_wrong_original_station_totals(self):
        self.enable_revised();self.mutate(self.root/'energy_audit.json',lambda d:d['instances'][0]['station_kwh'].__setitem__('A','99'));self.refuse()

    def test_revised_rejects_changed_original_source(self):
        self.enable_revised();(self.root/'original_recorded.csv').write_text('changed');self.refuse()


if __name__ == '__main__':
    unittest.main()
