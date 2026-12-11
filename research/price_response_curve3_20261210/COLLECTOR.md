# Accepted-only collection after the builds

The collector takes whole-fleet MIP and dive selections from authenticated terminal curve3 receipts. It also includes the GIRO fixed-duty baseline, clearly identified separately from generated plans. Individual CG columns are not fleet plans.

## Processing

1. Read the registered manifest and latest attempt for each task. A running/requeued attempt blocks collection; an old successful attempt is not silently substituted. Missing or failed builds remain visible in the inventory.
2. Give each passenger trip exactly one owner among its original serving buses. Preserve each retained bus's trip order and physically remove the other occurrences. Remove empty buses and record the resulting fleet size separately from the source fleet and GIRO target.
3. Enumerate every ownership assignment when there are at most 64. Otherwise use at most 64 deterministic alternatives and label the search nonexhaustive. Not finding a repair does not prove infeasibility.
4. Rebuild the intervening connections. These are candidate trip sequences, not feasible charging schedules. The joint v7 MILP chooses charging sites, times and energy for all buses together, including plug limits.
5. Cost each unique plan at all 15 footprint surcharge percentages: **0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75, 100, 150, 200**. There is no preliminary flat-price-optimality filter. Default evaluation uses the GIRO terminal curve, PARX 60 kW, 240 kWh batteries, 36 kWh reserve, full start, no start fee, 57-minute direct trip-to-trip limit and daytime electricity accounting.

Generation physics and evaluation physics are separate fields. A constant-power-built plan evaluated with the GIRO curve is a common-physics comparison; it is not a constant-power cost result. Keep the zero-GIRO-window-budget sweep separate from the earlier pilot's initialization treatment.

## Outputs and interpretation

- `build_inventory.json`: every registered task, selected attempt and collection/refusal reason.
- `repair_report.json`: duplicates, ownership alternatives, dropped buses and exhaustive/nonexhaustive status.
- `pool_snapshot.json`: unique whole-fleet plans, all origins, input hashes and evaluation grid.
- `costs/<instance>/<plan>/cells/`: immutable per-price attempts, raw judge rows, logs, fingerprints and terminal receipts.
- `accepted_rows.jsonl`: only identity-checked v7 rows with `accepted=true`, valid replay, exactly-once service, no plug overload and matching replay/model bill.
- `exact_cost_rows.jsonl`: the accepted subset whose fixed-sequence MILP reached native optimal status and gap tolerance. These are not global routing optima.
- `collection_receipt.json`: coverage of the grid, unresolved cells and failures. A task finishing is distinct from every price cell being accepted or optimal.

Accepted time-limit incumbents are feasible cost upper bounds. They do not certify exact switch prices. Rejected rows stay in the audit files, never become zero costs, and do not enter result joins. Different fleet sizes remain labelled; fixed-fleet comparisons use `matches_target_fleet=true`.

Per-cell reuse checks the instance, plan, price CSV, shape sidecar, judge/helpers, physics and budgets. Partial output or line count is never sufficient. A valid result at one price and a proven-infeasible result at another triggers a consistency failure because finite prices do not change this feasible set. Output locks prevent concurrent writers; interrupted cells can be retried without deleting prior evidence.

## Command

```sh
export PR_WCP=/path/to/frozen/wcp_source
export PR_DATA=/path/to/wave/data/flat_copy
python3 -B code/collect_plans_v7.py \
  --manifest /path/to/registered_generation_manifest.json \
  --wave /path/to/wave2_20261207 \
  --judge /path/to/evaluate_blocks_v7.py \
  --out /path/to/new_private_collection_folder \
  --inst C_c2_k05 --eval-curve giro --workers 4 --seconds 300
```

The 300-second limit is per fixed-plan/price charging MILP; the process allows additional construction/replay time. All 15 cases are attempted even if one fails. The collector never changes old generation files, old figures or old costing directories. Native inputs, routes and logs remain private.
