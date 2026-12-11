# Curve collection adapter

`code/adapt_curve_collection.py` implements step 1 of `NEXT_FOR_GPT.md`. It reads native collector artifacts and writes a separate compatibility layer for the historical analysis. It never changes the collector, generation runs, judge results, or the historical constant-240-kW folders. Monetary values are labelled **USD**; values are not converted or rescaled.

## Invocation

```bash
python -B code/adapt_curve_collection.py \
  --collections-root /home/nc437/ladder-lite/price_response_20261201/wave2_20261207/collections_curve3_footprint_giro_v7_20261210 \
  --manifest /home/nc437/ladder-lite/price_response_20261201/curve3_review_release_20261210/relaunch/manifest_curve3_footprint_giro_g0.json \
  --wave /home/nc437/ladder-lite/price_response_20261201/wave2_20261207 \
  --out-root /path/to/separate/curve_analysis_inputs
```

The default scope is the nine registered instances, fixed fleet **5**, `fpC`, GIRO curve/PARX60, and a 57-minute inter-trip waiting limit. The price grid is exactly `0,2,5,10,15,20,25,30,35,40,50,75,100,150,200` percent. `--instances` is for explicit diagnostic subsets; a subset can have `scope_ready=true` but never full-campaign `publication_ready=true`. `--path-map NATIVE_PREFIX=LOCAL_PREFIX` optionally reads a frozen local mirror while retaining the original native paths in provenance. This is not a general peak/own-price adapter: those families need an explicit future mode.

Exit **0** means `adapter_report.json` has `publication_ready=true`. Exit **2** means partial, unauthenticated, incomplete, timed, or diagnostic-only scope. Accepted diagnostic rows are still written where authenticated. Malformed CLI arguments or an unsafe/unowned output destination fail without replacing an existing dataset. The downstream pipeline must require the final report, verify its exported hashes, and refuse figures when `publication_ready` is false; the presence of JSONL files is not a publication gate.

## Outputs and compatibility decisions

| Output | Meaning |
|---|---|
| `rows_sweep_curve/<inst>/<plan>.jsonl` | Authenticated accepted **five-bus** rows only; one native row per evaluated price. Native `milp.optimal`, costs, schedules, physics, `sequences_key`, and `collection` are preserved. |
| `sweep_provenance_curve.csv` | Legacy columns `inst,set,build_pct,source`, plus `plan_id,fleet,origin_count,origins_json`. Exactly one display row per plan; the lowest generation level is only a display/tie label. |
| `provenance_origins_curve.jsonl` | One lossless record per origin; no MIP/dive/build-price origin is discarded when the same sequences occur more than once. |
| `runs_table_curve.csv` | Legacy run columns plus latest attempt, generation status, native hashes, initialization, budgets, repair-plan identities, and explicit certificate metadata. Includes registered misses and failed/nonterminal attempts. |
| `adapter_report.json` | The publication gate, per-plan exclusions/completeness, all input hashes, output hashes, tariff and shape hashes, actual judge/helper provenance, and generation settings/convergence summaries. |

The canonical full SHA256 remains in `row.collection.plan_id` and `row.adapter.plan_id`. The uniquely identified GIRO-origin sequence set uses the compatibility filename **`giro.jsonl`**; other filenames use the full SHA256. The native 16-character `sequences_key` is unchanged. A plan shared by GIRO and generated runs retains every origin, even though its display alias is `giro`.

The added `row.adapter` object contains `schema`, full `plan_id`, display `set`, `currency`, `fixed_fleet`, native `solution_class`, `complete_accepted_grid`, and `complete_optimal_grid`. `row.collection` is copied without modification.

`runs_table_curve.csv` keeps the original selected fleet in `buses`; it does not disguise a six-bus generator output as five buses if repair drops a bus. `repaired_fleet5_plans` and `in_pool` list repaired, complete, proved five-bus candidates. `exact_once` refers to the original MIP validator. `converged=1` requires both `cg_stop=pricing_certified` and the native `cg_pricing_certified=true`; an absent certificate stays unknown. These are generation diagnostics, independent of the fixed-sequence charging proofs.

## Publication and authentication

For publication, all nine instances must have a terminal, consistent collection representing the **latest** registered build attempts, with a complete proved GIRO baseline. Every feasible five-bus candidate must have all 15 accepted, natively optimal charging cells. A complete campaign containing only the GIRO plan is a valid null result for observed routing response; `instances[inst].no_alternative_plan_found` records it without blocking publication or bypassing any registered build audit. A candidate proved infeasible at all 15 prices may be excluded explicitly. A timed incumbent, missing price, no incumbent, rejected row, inconsistent infeasibility, or technical/authentication error blocks publication; the adapter never silently narrows the common pool or grid. Four/six-bus plans are reported and excluded from the fixed-five-bus comparison. No result is described as a global routing optimum or a global infeasibility proof.

Checks include manifest/task/execution hashes; latest attempt selection by native start time (never fallback to an older success); selection and generation-verification hashes; ownership reconstruction from each original selection; canonical plan identity and exact target service; native per-cell receipt, completion and raw-row checksums; matching price/shape/plan/source fingerprints; judge/helper hashes; unchanged native accepted/optimal membership; and grid flags re-derived from the cells. Input hashes are checked again before export. Running or interrupted collection roots cannot reuse stale joined rows.

`adapter_report.output_sha256` maps **relative exported path -> full SHA256**, including JSONL and CSV outputs, excluding the report itself. Downstream tools should also hash the report and record that hash in their own receipts. `source_hashes` maps original native input paths to hashes. `instances[inst].evaluation_prices` records all 15 tariff/shape hashes. `judge_sources` records the judge, helper, and costing-worker hashes. `generation_summary` records source-code hashes, curves, seeding, waiting limits, statuses and CG stops. `scope_ready` is the requested-scope audit; `full_campaign_scope` and `publication_ready` additionally require the nine-instance scope.

Existing outputs owned by this adapter are archived under `adapter_history/<timestamp>/` before replacement. The final report is installed last. Old `rows_sweep_giro` and other unrelated files are preserved, including when new evidence turns a previously ready export into a partial export.

## Validation and current limit

`python -B tests/test_adapt_curve_collection.py` exercises a complete nine-instance export; accepted but timed costs; missing levels; entirely infeasible and non-five-bus candidates; full provenance retention; stale latest attempts; changed raw rows, shapes and code; inconsistent exact-row membership; running collections; output hashes; and history protection. Fixtures contain native per-cell receipts and checksums and pass the worker's independent row contract, without a solver launch.

The historical local `rows_sweep_giro`, `sweep_provenance.csv`, `runs_table.csv` and actual analysis readers were inspected for compatibility. At the implementation-time read-only native check, neither the footprint nor pilot collection root yet contained a `collection_receipt.json`; therefore no completed native curve row was available for an end-to-end adapter spotcheck. The adapter must still be run against the finished native collection before scientific figures are released. No cluster submission or deployment is part of this change.
