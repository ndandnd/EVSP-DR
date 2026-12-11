"""Prepare new own-plan masks and go/no-go tasks after the curve analysis passes.

No generator is submitted here. The diagnostic reports energy retained at +5%
before any decision about the own-plan generation campaign. Original families,
rows and figures are never overwritten.
"""
import argparse
import json
from pathlib import Path

from curve_tariff_masks import charging_cells, choose_winner, mask_from_cells, sha, union_mask, write_prices
from collect_plans_v7 import atomic_json

INSTANCES = ('C_c2_k05','C_c4_k05','C_c5_k05','C_c6_k05','E_b2_k05','E_b7_k05')


def checked_inputs(adapter, pipeline_receipt):
    ready = json.loads(Path(pipeline_receipt).read_text())
    report_path = adapter/'adapter_report.json'
    report = json.loads(report_path.read_text())
    if (ready.get('status') != 'verified' or ready.get('adapter_report_sha256') != sha(report_path)
            or report.get('publication_ready') is not True):
        raise ValueError('curve analysis and adapter have not both passed')
    for name, digest in report['output_sha256'].items():
        path = (adapter/name).resolve()
        if not path.is_relative_to(adapter.resolve()) or sha(path) != digest:
            raise ValueError(f'adapted input changed: {name}')
    return report


def prepare(adapter, pipeline_receipt, wave, out, instances=INSTANCES):
    adapter, wave, out = map(Path, (adapter, wave, out))
    report = checked_inputs(adapter,pipeline_receipt)
    design = dict(schema='curve-own-plan-mask-v1', currency='USD',
        adapter_report_sha256=sha(adapter/'adapter_report.json'),
        pipeline_receipt_sha256=sha(pipeline_receipt),
        choice_rule='Lowest flat bill rounded to6 decimals; generated origin, lowest build level, plan ID on ties.',
        interpretation='One chosen cost-optimal charging schedule; its footprint need not be unique.',
        cell_rule='Positive-energy sessions mark every overlapping half-open hourly cell, including fractional minutes.',
        generation_authorization='Go/no-go measurements must be reviewed before own-plan generation.',instances={})
    pending_prices=[]
    for inst in instances:
        rows=[]
        for path in sorted((adapter/'rows_sweep_curve'/inst).glob('*.jsonl')):
            if str(path.relative_to(adapter)) not in report['output_sha256']:
                raise ValueError(f'unregistered adapted row file: {path}')
            rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
        flat = f'fpC-{inst}_000'
        winner,ties = choose_winner(rows,flat,prefer_generated=True)
        giro_rows=[r for r in rows if any(o.get('source_kind')=='giro_fixed_duties'
            for o in r.get('collection',{}).get('origins',[]))]
        giro,_ = choose_winner(giro_rows,flat)
        reference = wave/'root/prices'/f'fpC-{inst}_100.shape.json'
        giro_shape = json.loads(reference.read_text())['shape']
        cells,energy = charging_cells(winner['schedule'],giro_shape)
        own = mask_from_cells(cells,giro_shape)
        masks={'ofG7':own,'ugG7':union_mask(own,giro_shape)}
        selected={}
        for label,row in [('flat_best',winner),('giro_fixed_duties',giro)]:
            plan=Path(row['source'])
            if sha(plan)!=row['source_sha256']:
                raise ValueError(f'costed trip-sequence input changed: {plan}')
            selected[label]=dict(plan_id=row['collection']['plan_id'],plan_path=str(plan),
                plan_sha256=sha(plan),flat_day_cost=row['milp']['day_cost'],flat_charged_kwh=row.get('charged_kwh'),
                original_row_sha256=__import__('hashlib').sha256(json.dumps(row,sort_keys=True).encode()).hexdigest())
        design['instances'][inst]=dict(winner=selected['flat_best'],comparators=selected,
            tied_plan_ids=[r['collection']['plan_id'] for r in ties],own_cells=[list(c) for c in sorted(cells)],
            own_flat_charged_kwh=energy,price_files={},giro_shape_sha256=sha(reference),
            diagnostic_prices=[f'{f}-{inst}_{level:03d}' for f in masks for level in (5,100)])
        pending_prices.append((inst,flat,masks))
    # Authenticate every selected source before creating any new price family.
    for inst,flat,masks in pending_prices:
        for family,shape in masks.items():
            design['instances'][inst]['price_files'].update(write_prices(
                wave/'root/prices'/(flat+'.csv'),shape,f'{family}-{inst}',wave/'root/prices'))
    out.mkdir(parents=True,exist_ok=True)
    path=out/'design_own_curve.json'
    if path.exists() and json.loads(path.read_text())!=design:
        raise ValueError('existing design differs; use a new output and price-family version')
    atomic_json(path,design)
    return design


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('adapter','pipeline-receipt','wave','out'):p.add_argument('--'+arg,type=Path,required=True)
    p.add_argument('--instances',nargs='+',default=INSTANCES)
    a=p.parse_args()
    prepare(a.adapter,a.pipeline_receipt,a.wave,a.out,a.instances)
