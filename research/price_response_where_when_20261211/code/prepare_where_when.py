#!/usr/bin/env python3
"""Prepare private where/when tariffs and manifests without modifying inputs.

Only Python's standard library is required. This module does not submit jobs,
invoke a solver, install prices, or overwrite an existing preparation directory.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
from decimal import Decimal
from pathlib import Path

LEVELS = [0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100, 150, 200]
BUILD_LEVELS = [10, 25, 50, 100, 200]
FOOTPRINT_BUILD_LEVELS = [0, 5, 10, 15, 20, 25, 35, 50, 75, 100, 200]
PEAK_LEVELS = [0, 10, 25, 50, 100, 200]
FAMILIES = ['fpC', 'fpS', 'fpH', 'pk08', 'pk12', 'pk18']
STATION_BUILD_LEVELS = [25, 50, 100, 200]
SETTINGS = dict(arm='simple', charge_curve='giro', fleet_cap=7,
                giro_seconds=0, k=5, keep_pool=True, master='cover',
                max_trip2trip=57.0, seed=True, seed_joint=True,
                limits=dict(cg=10800, dive=5400, mip=1800))


class Refused(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Refused(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, indent=2, sort_keys=True) + '\n').encode()


def price_bytes(base, shape, level, station_order=None):
    lines = ['time_block,station,cost']
    for hour in range(25):
        for station in station_order or shape:
            values = shape[station]
            lines.append(f'{hour},{station},{base * (1 + level / 100.0 * values[hour])!r}')
    return ('\n'.join(lines) + '\n').encode()


def shape_bytes(family, inst, shape, level):
    return (json.dumps(dict(family=f'{family}-{inst}', theta=level / 100.0,
                            shape=shape)) + '\n').encode()


def validate_shape(document, family, inst, level):
    require(document.get('family') == f'{family}-{inst}' and
            document.get('theta') == level / 100.0, 'shape identity/level mismatch')
    shape = document.get('shape', {})
    require(len(shape) == 6, 'expected six charging stations')
    for station, values in shape.items():
        require(isinstance(station, str) and len(values) == 25 and
                all(type(v) in (int, float) and v in (0, 1) for v in values),
                'expected binary shape on all 25 hours')
    return shape


def validate_prices(data, base, shape, level, station_order=None):
    rows = list(csv.DictReader(io.StringIO(data.decode())))
    expected = {(h, s) for h in range(25) for s in shape}
    seen = set()
    for row in rows:
        cell = int(row['time_block']), row['station']
        require(cell in expected and cell not in seen, 'duplicate or unknown price cell')
        seen.add(cell)
        value = float(row['cost'])
        wanted = base * (1 + level / 100.0 * shape[cell[1]][cell[0]])
        require(math.isfinite(value) and value > 0 and
                math.isclose(value, wanted, rel_tol=0, abs_tol=1e-14),
                'price numeric rule mismatch')
    require(seen == expected, 'incomplete price grid')
    require(data == price_bytes(base, shape, level, station_order), 'price bytes differ from original rule')


def cells(shape):
    return {(s, h) for s, values in shape.items() for h, v in enumerate(values) if v}


def projections(shape):
    footprint = cells(shape)
    stations = {s for s, _ in footprint}
    hours = {h for _, h in footprint}
    return ({s: [float(s in stations)] * 25 for s in shape},
            {s: [float(h in hours) for h in range(25)] for s in shape})


def seed_profile(seeds, stations):
    """Reproduce the original integer-minute mask rule, not curve physics."""
    load = {s: [0.0] * 25 for s in stations}
    footprint = set()
    sessions = 0
    for route in seeds:
        cs = route.get('charging_stops') or {}
        arrays = [cs.get(k, []) for k in ('stations', 'cst', 'cet', 'kwh')]
        require(len({len(a) for a in arrays}) == 1, 'seed charging arrays differ in length')
        for station, start, end, energy in zip(*arrays):
            station = station.rsplit('_', 1)[0]
            require(station in load and all(math.isfinite(float(v)) for v in (start, end, energy))
                    and start >= 0 and end >= start and energy >= 0,
                    'invalid source charging record')
            start, end = int(start), int(end)
            sessions += 1
            minutes = range(start, end) if end > start else [start]
            for minute in minutes:
                hour = min(minute // 60, 24)
                load[station][hour] += energy / max(1, end - start)
                footprint.add((station, hour))
    return load, footprint, sessions


def judge_signature(judge):
    return (judge.get('judge_version'), judge.get('judge_sha256'),
            {name: x.get('sha256') for name, x in judge.get('helpers', {}).items()})


def rank_recorded_station_energy(seeds, stations):
    """Direct source-energy ranking; no duration, power or reoptimized schedule."""
    totals = {station: Decimal(0) for station in stations}
    for route in seeds:
        cs = route.get('charging_stops') or {}
        names, energies = cs.get('stations', []), cs.get('kwh', [])
        require(len(names) == len(energies), 'station ranking source arrays differ')
        for name, energy in zip(names, energies):
            station = name.rsplit('_', 1)[0]
            value = Decimal(str(energy))
            require(station in totals and value.is_finite() and value >= 0, 'invalid recorded station energy')
            totals[station] += value
    terminals = [s for s in stations if s != 'PARX']
    terminal_total = sum((totals[s] for s in terminals), Decimal(0))
    total = sum(totals.values(), Decimal(0))
    require(len(terminals) >= 2 and terminal_total > 0, 'station-targeting needs at least two terminals and positive recorded energy')
    ranked = sorted(terminals, key=lambda s: (-totals[s], s))
    return dict(ranked_terminals=[dict(station=s, recorded_kwh=float(totals[s]), recorded_kwh_decimal=str(totals[s]),
                    terminal_share=float(totals[s] / terminal_total), all_charging_share=float(totals[s] / total)) for s in ranked],
                terminal_recorded_kwh=float(terminal_total), total_recorded_kwh=float(total),
                station_recorded_kwh={s: float(v) for s, v in totals.items()},
                station_recorded_kwh_decimal={s: str(v) for s, v in totals.items()},
                selected=dict(pS1=ranked[:1], pS2=ranked[:2]),
                selected_shares={f:dict(recorded_kwh=float(sum((totals[s] for s in ranked[:n]),Decimal(0))),
                    terminal_share=float(sum((totals[s] for s in ranked[:n]),Decimal(0))/terminal_total),
                    all_charging_share=float(sum((totals[s] for s in ranked[:n]),Decimal(0))/total)) for f,n in [('pS1',1),('pS2',2)]},
                share_denominators=dict(terminal_share='all terminal recorded kWh, excluding PARX',
                                        all_charging_share='all recorded charging kWh, including PARX'))


def prepare(*, wave, footprint_manifest, peak_manifest, judge_preflight,
            frozen_release, data, out, remote_wave, runtime_release,
            runtime_design_root, footprint_runtime_manifest, peak_runtime_manifest,
            native_reference_prices=None, native_reference_audit=None,
            revised_station_study=False, recorded_energy_audit=None):
    paths = [wave, footprint_manifest, peak_manifest, judge_preflight, frozen_release, data, out]
    wave, fp_path, pk_path, preflight_path, release, data, out = map(lambda p: Path(p).resolve(), paths)
    require(not out.exists(), 'output already exists; refuse overwrite')
    require(not out.is_relative_to(wave) and not out.is_relative_to(release),
            'private output must be separate from historical inputs and frozen release')
    sources = {}

    def read(path):
        path = Path(path).resolve()
        raw = path.read_bytes()
        sources[str(path)] = digest(raw)
        return raw

    fp, pk, preflight = [json.loads(read(p)) for p in (fp_path, pk_path, preflight_path)]
    require(bool(native_reference_prices) == bool(native_reference_audit),
            'native reference directory and audit must be supplied together')
    reference_hashes, reference_differences = {}, []
    if native_reference_audit:
        audit = json.loads(read(native_reference_audit))
        # Actual hashes from a read-only native comparison remain evidence even
        # when that comparison failed against our guessed serialization.
        for entry in audit.get('errors', []):
            require(entry.get('kind') == 'hash' and entry.get('actual'), 'unsupported native reference audit entry')
            require(entry['target'] not in reference_hashes, 'duplicate native reference hash')
            reference_hashes[entry['target']] = entry['actual']
    require(preflight.get('status') == 'verified' and preflight.get('builds'),
            'native judge preflight is not verified')
    judge = preflight['builds'][0]['judge']
    require(judge.get('judge_version') == 7 and judge.get('helpers'), 'missing reviewed v7 helpers')
    for build in preflight['builds']:
        require(judge_signature(build['judge']) == judge_signature(judge), 'inconsistent native judge helpers')
    for key, relative in [('runner_sha256', 'code/run_gen_curve3.py'),
                          ('validator_sha256', 'code/validate_selection_curve3.py'),
                          ('judge_sha256', 'code_judge/evaluate_blocks_v7.py')]:
        require(fp[key] == pk[key] == digest(read(release / relative)), 'frozen source mismatch: ' + key)
    require(fp['judge_sha256'] == judge['judge_sha256'], 'preflight judge mismatch')
    require(fp['solver_tree_sha256'] == pk['solver_tree_sha256'], 'solver tree mismatch')
    templates = {}
    for manifest in (fp, pk):
        seen = set()
        for task in manifest['tasks']:
            require(task['id'] not in seen, 'duplicate template task')
            seen.add(task['id'])
            require(all(task.get(k) == v for k, v in SETTINGS.items()), 'template scientific settings mismatch')
            inst = task['inst']
            require('/' not in inst and inst not in ('.', '..'), 'unsafe instance id')
            if inst in templates:
                require(all(task[k] == templates[inst][k] for k in ('csv_sha256', 'seeds_sha256')),
                        'inconsistent instance/seed hashes')
            else:
                templates[inst] = task
    instances = sorted(templates)
    require(len(instances) == 9, 'expected exactly nine authenticated instances')
    for inst in instances:
        require({t['price_id'] for t in fp['tasks'] if t['inst'] == inst} ==
                {f'fpC-{inst}_{v:03d}' for v in FOOTPRINT_BUILD_LEVELS} and
                sum(t['inst'] == inst for t in fp['tasks']) == 11,
                'expected eleven footprint builds per instance')
        require({t['price_id'] for t in pk['tasks'] if t['inst'] == inst} ==
                {f'{fam}-{inst}_100' for fam in FAMILIES[3:]}, 'expected three peak builds per instance')
    refs = {name: digest(read(data / name)) for name in ('Ref_dict.csv', 'par_ref_dhd.csv')}
    for b in preflight['builds']:
        f = b['fingerprint']
        require(f['solver_tree_sha256'] == fp['solver_tree_sha256'] and
                f['ref_dict_sha256'] == refs['Ref_dict.csv'] and f['dhd_sha256'] == refs['par_ref_dhd.csv'],
                'native reference/solver identity mismatch')
        require(f.get('charge_curve') == 'giro' and f.get('station_kw') == {'PARX': 60}
                and f.get('battery_kwh') == 240 and f.get('reserve_kwh') == 36
                and f.get('max_trip2trip_min') == 57 and f.get('start_fee') == 0,
                'native preflight physics mismatch')

    payloads, bindings, task_list, details, native_verify = {}, [], [], {}, []
    station_tasks, required_build_levels = [], {}
    raw_energy_audit = json.loads(read(recorded_energy_audit)) if recorded_energy_audit else None
    audited_instances = {}
    if revised_station_study:
        require(raw_energy_audit and raw_energy_audit.get('status')=='OK', 'revised study requires a successful original recorded-energy audit')
        require(digest(read(raw_energy_audit['source']))==raw_energy_audit['source_sha256'], 'original recorded-energy source hash changed')
        audited_instances={entry['inst']:entry for entry in raw_energy_audit['instances']}
        require(set(audited_instances)==set(instances) and len(raw_energy_audit['instances'])==len(instances), 'recorded-energy audit instance scope mismatch')
    remote_wave, runtime_release = Path(remote_wave), Path(runtime_release)
    for inst in instances:
        template = templates[inst]
        require(digest(read(wave / 'root/instances' / f'{inst}.csv')) == template['csv_sha256'],
                'instance hash mismatch')
        seed_raw = read(wave / 'root/seeds' / f'giro_{inst}.json')
        require(digest(seed_raw) == template['seeds_sha256'], 'seed hash mismatch')
        shapes = {}
        for family in FAMILIES:
            anchor = wave / 'root/prices' / f'{family}-{inst}_100.shape.json'
            shapes[family] = validate_shape(json.loads(read(anchor)), family, inst, 100)
        station_order = list(shapes['fpC'])
        require(all(set(s) == set(station_order) for s in shapes.values()), 'station axis mismatch')
        require(all(list(shapes[f]) == station_order for f in FAMILIES[:3]), 'footprint station order mismatch')
        s, h = projections(shapes['fpC'])
        require(shapes['fpS'] == s and shapes['fpH'] == h, 'place/time projection mismatch')
        base_rows = list(csv.DictReader(io.StringIO(read(wave / 'root/prices' / f'fpC-{inst}_000.csv').decode())))
        base = float(base_rows[0]['cost'])
        require(math.isclose(base, 0.0992, rel_tol=0, abs_tol=1e-14), 'unexpected flat price')
        recorded = {}
        historical = wave / 'rows_sweep_giro' / inst / 'giro.jsonl'
        for line in read(historical).splitlines():
            row = json.loads(line)
            pid = row['price_id']
            require(pid not in recorded or recorded[pid] == row['prices_sha256'], 'conflicting historical price hashes')
            recorded[pid] = row['prices_sha256']
        load, footprint, sessions = seed_profile(json.loads(seed_raw), station_order)
        require(footprint == cells(shapes['fpC']), 'source seed footprint does not match fpC')
        ranking = None
        if revised_station_study:
            ranking = rank_recorded_station_energy(json.loads(seed_raw, parse_float=Decimal), station_order)
            ranking['source'] = dict(path=str(remote_wave/'root/seeds'/f'giro_{inst}.json'),
                sha256=template['seeds_sha256'], fields=['charging_stops.stations', 'charging_stops.kwh'],
                method='sum_recorded_kwh', tie_break='ascending_station_id')
            audited=audited_instances[inst]
            require(audited['seed_sha256']==template['seeds_sha256'] and audited['sessions']==sessions,
                    'recorded-energy audit seed/session mismatch')
            require(set(audited['station_kwh'])<=set(station_order) and
                    {s:Decimal(audited['station_kwh'].get(s,'0')) for s in station_order} ==
                    {s:Decimal(v) for s,v in ranking['station_recorded_kwh_decimal'].items()},
                    'original recorded-energy station totals disagree with seed')
            require(all(audited[f]['stations']==ranking['selected'][f] for f in ('pS1','pS2')),
                    'original recorded-energy selected stations disagree with seed')
            for family, selected in ranking['selected'].items():
                shapes[family] = {s: [float(s in selected)] * 25 for s in station_order}
        masks, entries = {}, []
        for family, shape in shapes.items():
            mask = cells(shape)
            masks[family] = dict(n_cells=len(mask), n_stations=len({s for s, _ in mask}),
                                 stations=ranking['selected'][family] if ranking and family in ranking['selected'] else sorted({s for s, _ in mask}),
                                 n_hours=len({h for _, h in mask}), cells=[list(x) for x in sorted(mask)],
                                 uniform_all_cells=len(mask) == 150, empty=not mask,
                                 footprint_subset=cells(shapes['fpC']) <= mask,
                                 equals_footprint=mask == cells(shapes['fpC']))
            for level in PEAK_LEVELS if family.startswith('pk') else LEVELS:
                pid = f'{family}-{inst}_{level:03d}'
                csv_raw = price_bytes(base, shape, level, station_order)
                shape_raw = shape_bytes(family, inst, shape, level)
                overlay = Path(native_reference_prices) / f'{pid}.shape.json' if native_reference_prices else None
                if overlay is not None and overlay.exists():
                    require(family == 'fpC' and level not in (0, 100) and
                            not (wave / 'root/prices' / overlay.name).exists(),
                            'native overlay may only fill missing intermediate fpC shape references')
                    native_raw = read(overlay)
                    native_path = str(remote_wave / 'root/prices' / overlay.name)
                    require(reference_hashes.get(native_path) == digest(native_raw),
                            'native overlay bytes do not match recorded native hash')
                    native_doc = json.loads(native_raw)
                    require(validate_shape(native_doc, family, inst, level) == shape,
                            'native overlay changes tariff shape')
                    reference_differences.append(dict(path=native_path, sha256=digest(native_raw),
                        difference='serialization_only' if native_doc == json.loads(shape_raw) else 'nonphysical_metadata_only',
                        extra_keys=sorted(set(native_doc) - {'family', 'theta', 'shape'})))
                    shape_raw = native_raw
                if family.startswith('pk'):
                    # Historical peak sidecars use a different JSON key order.
                    shape_raw = read(wave / 'root/prices' / f'{pid}.shape.json')
                    require(validate_shape(json.loads(shape_raw), family, inst, level) == shape,
                            'peak shape changes with level')
                states = {}
                for suffix, raw in [('.csv', csv_raw), ('.shape.json', shape_raw)]:
                    source = wave / 'root/prices' / f'{pid}{suffix}'
                    if source.exists():
                        existing = read(source)
                        if suffix == '.csv':
                            validate_prices(existing, base, shape, level, station_order)
                        else:
                            validate_shape(json.loads(existing), family, inst, level)
                        require(existing == raw, 'existing tariff differs: ' + source.name)
                        action = 'verify_existing'
                    elif family in ('pS1', 'pS2') or (family in ('fpS', 'fpH') and level not in (0, 100)):
                        action = 'create_if_absent_else_verify'
                    else:
                        require(family == 'fpC' and level not in (0, 100), 'missing required source tariff: ' + source.name)
                        if suffix == '.csv':
                            require(recorded.get(pid) == digest(raw), 'reconstructed fpC price lacks matching native row hash')
                        action = 'verify_native_existing'
                        native_verify.append(dict(path=str(remote_wave / 'root/prices' / source.name), sha256=digest(raw)))
                    relative = f'staged_prices/{pid}{suffix}'
                    payloads[relative] = raw
                    bindings.append(dict(staged_path=relative, target=str(remote_wave / 'root/prices' / source.name),
                                         sha256=digest(raw), action=action))
                    states[suffix] = action
                entries.append(dict(id=pid, family=family, level_pct=level, sha256=digest(csv_raw),
                                    shape_sha256=digest(shape_raw), path=str(remote_wave / 'root/prices' / f'{pid}.csv'),
                                    shape_path=str(remote_wave / 'root/prices' / f'{pid}.shape.json'),
                                    staging=states))
        exposure = {family: sum(load[s][h] for s, h in cells(shape)) for family, shape in shapes.items()}
        details[inst] = dict(csv_sha256=template['csv_sha256'], seeds_sha256=template['seeds_sha256'],
                             k=5, max_trip2trip=57.0, physics_label='giro', prices=entries, masks=masks,
                             flat_price_usd_per_kwh=base,
                             source_baseline_exposures=dict(status='historical_source_profile_only', sessions=sessions,
                                 total_recorded_kwh=sum(map(sum, load.values())), by_family_kwh=exposure,
                                 rule='Original integer-minute seed profile; not a curve-reoptimized flat baseline.'),
                             neutral_curve_baseline_exposure=dict(status='pending_common_pool_costing'))
        if ranking:
            details[inst]['station_ranking'] = ranking
        prices_by_id = {p['id']: p for p in entries}
        for source_manifest in (fp, pk):
            for source_task in source_manifest['tasks']:
                if source_task['inst'] == inst:
                    require(prices_by_id[source_task['price_id']]['sha256'] == source_task['prices_sha256'],
                            'template tariff hash mismatch')
        build_levels = dict(fpS=[] if revised_station_study and masks['fpS']['uniform_all_cells'] else BUILD_LEVELS,
                            fpH=BUILD_LEVELS)
        if revised_station_study:
            build_levels.update(pS1=STATION_BUILD_LEVELS, pS2=STATION_BUILD_LEVELS)
        required_build_levels[inst] = dict(fpC=FOOTPRINT_BUILD_LEVELS, pk08=[100], pk12=[100], pk18=[100], **build_levels)
        for family, levels in build_levels.items():
            for level in levels:
                pid = f'{family}-{inst}_{level:03d}'
                task = copy.deepcopy(template)
                station_task = family in ('pS1', 'pS2')
                group = 'ranked_station' if station_task else 'where_when'
                task.update(id=f'curve3/{group}/giro/{inst}/{pid}/simple', price_id=pid,
                            prices_sha256=prices_by_id[pid]['sha256'],
                            data_dir=str(remote_wave / 'data_where_when_curve_20261211' / pid),
                            runs_dir='runs_ranked_station_curve_20261211' if station_task else 'runs_where_when_curve_20261211',
                            source_template=dict(manifest_sha256=sources[str(fp_path)], task_id=template['id']))
                (station_tasks if station_task else task_list).append(task)
                for name, target, sha in [('hourly_prices_flat.csv', remote_wave / 'root/prices' / f'{pid}.csv', task['prices_sha256']),
                                           *[(name, remote_wave / 'data/flat_copy' / name, sha) for name, sha in refs.items()]]:
                    bindings.append(dict(target=str(Path(task['data_dir']) / name), link_target=str(target),
                                         sha256=sha, action='create_link_if_absent_else_verify'))
    manifest = copy.deepcopy(fp)
    manifest.update(campaign='where_when_curve_20261211', tasks=task_list,
                    preparation_status='prepared_only_not_submitted',
                    remote_input_verification='pending_native_hash_preflight',
                    runner=str(runtime_release / 'code/run_gen_curve3.py'),
                    validator=str(runtime_release / 'code/validate_selection_curve3.py'),
                    judge=str(runtime_release / 'code_judge/evaluate_blocks_v7.py'),
                    source_templates=[dict(path=str(fp_path), sha256=sources[str(fp_path)])])
    manifest.pop('note_20261210', None)
    manifest_name = 'manifest_where_when_curve_giro_g0.json'
    payloads[manifest_name] = encoded(manifest)
    families = FAMILIES + (['pS1', 'pS2'] if revised_station_study else [])
    design = dict(schema='where-when-design-v2' if revised_station_study else 'where-when-design-v1', status='prepared_not_submitted', currency='USD',
                  instances=details, evaluation_levels={f: PEAK_LEVELS if f.startswith('pk') else LEVELS for f in families},
                  build_levels=BUILD_LEVELS, expected_new_builds=len(task_list)+len(station_tasks),
                  expected_initial_builds=len(task_list), expected_station_builds=len(station_tasks),
                  required_build_levels=required_build_levels,
                  expected_builds_per_instance={i:sum(map(len,v.values())) for i,v in required_build_levels.items()} if revised_station_study else 24,
                  expected_evaluation_cells_per_plan=93 if revised_station_study else 63, judge_provenance=judge,
                  frozen_sources={k: fp[k] for k in ('runner_sha256', 'validator_sha256', 'judge_sha256', 'solver_tree_sha256')},
                  physics=dict(charge_curve='giro', battery_kwh=240, reserve_kwh=36, station_kw={'PARX': 60},
                               start_fee=0, full_start=True, setup_minutes=0, minimum_session_minutes=0,
                               max_trip2trip=57.0, target_k=5),
                  manifests=[dict(path=footprint_runtime_manifest, sha256=sources[str(fp_path)], group='footprint'),
                             dict(path=str(Path(runtime_design_root) / manifest_name), sha256=digest(payloads[manifest_name]), group='place_time'),
                             dict(path=peak_runtime_manifest, sha256=sources[str(pk_path)], group='peak')],
                  native_verification_required=native_verify,
                  authenticated_native_reference_differences=reference_differences,
                  interpretation='Uniform whole-grid surcharges scale the electricity objective; schedule changes can reflect ties. No response pattern is assumed.')
    if revised_station_study:
        station_manifest=copy.deepcopy(manifest)
        station_manifest.update(campaign='ranked_station_curve_20261211', tasks=station_tasks)
        station_name='manifest_ranked_station_curve_giro_g0.json'
        payloads[station_name]=encoded(station_manifest)
        design['manifests'].append(dict(path=str(Path(runtime_design_root)/station_name),
            sha256=digest(payloads[station_name]),group='ranked_station'))
        design['uniform_place_builds']='held_by_user; full-grid fpS tariffs remain evaluation-only controls'
        if recorded_energy_audit:
            design['recorded_energy_audit']=dict(path=str(Path(recorded_energy_audit).resolve()),sha256=sources[str(Path(recorded_energy_audit).resolve())],report=raw_energy_audit)
        require(len(station_tasks)==72,'station build manifest incomplete')
    expected_initial=sum(len(v['fpS'])+len(v['fpH']) for v in required_build_levels.values())
    require(len(task_list)==expected_initial and len({t['id'] for t in task_list+station_tasks})==len(task_list)+len(station_tasks),
            'build manifest is not unique/complete')
    payloads['design.json'] = encoded(design)
    payloads['deployment_bindings.json'] = encoded(dict(schema='where-when-deployment-v1', bindings=bindings,
        instructions='Verify existing targets byte-for-byte. Create missing new tariffs/links exclusively. Never replace a target. Native preflight is mandatory before running.'))
    for name, sha in sources.items():
        require(digest(Path(name).read_bytes()) == sha, 'source changed during preparation: ' + name)
    receipt = dict(schema='where-when-preparation-v1', status='prepared_native_verification_pending',
                   source_sha256=sources, output_sha256={k: digest(v) for k, v in payloads.items()},
                   counts=dict(instances=9, new_builds=len(task_list)+len(station_tasks), initial_builds=len(task_list), station_builds=len(station_tasks),
                               evaluation_prices=sum(len(v['prices']) for v in details.values()),
                               staged_files=sum(name.startswith('staged_prices/') for name in payloads)),
                   uniform_place_instances=[inst for inst in instances if details[inst]['masks']['fpS']['uniform_all_cells']],
                   missing_local_native_reference_files=len(native_verify),
                   no_solver_or_submission=True)
    payloads['preparation_receipt.json'] = encoded(receipt)
    out.mkdir(parents=True, exist_ok=False)
    for name, raw in payloads.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open('xb') as stream:
            stream.write(raw)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('wave', 'footprint-manifest', 'peak-manifest', 'judge-preflight',
                'frozen-release', 'data', 'out', 'remote-wave', 'runtime-release',
                'runtime-design-root', 'footprint-runtime-manifest', 'peak-runtime-manifest'):
        parser.add_argument('--' + arg, required=True)
    parser.add_argument('--native-reference-prices')
    parser.add_argument('--native-reference-audit')
    parser.add_argument('--revised-station-study', action='store_true')
    parser.add_argument('--recorded-energy-audit')
    args = vars(parser.parse_args())
    try:
        receipt = prepare(**args)
    except (Refused, OSError, KeyError, ValueError) as exc:
        parser.exit(2, f'PREPARATION REFUSED: {exc}\n')
    print(json.dumps({k: receipt[k] for k in ('status', 'counts', 'uniform_place_instances', 'missing_local_native_reference_files')}, indent=2))


if __name__ == '__main__':
    main()
