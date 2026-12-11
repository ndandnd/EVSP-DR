# 09:30 interim Figure15 fallback

This path consumes only the original curve footprint collector809664 and its15-level fpC grid. It does not consume the later93-cell where/when study. It makes no solver calls and changes no native source, collection, historical240kW figure, or full-curve result.

The reviewed adapter already distinguishes complete requested scope (`scope_ready`) from the full nine-instance campaign (`publication_ready`). The new wrapper preserves that distinction. A selected instance must retain its complete recorded candidate union, with every five-bus feasible plan accepted and native-optimal at all15levels. A partial, timed, unproved, unauthenticated, or newly superseded build/cell prevents that whole instance from entering the interim figure. Explicitly proved-infeasible and non-five-bus exclusions retain the reviewed adapter policy. The original GIRO comparator must have its complete proved grid.

`--discover-complete` audits allnine instances and records every omission before selecting the complete instances. Alternatively, `--instances C_c2_k05 ...` requests an exact subset and fails if any selected instance is not ready. Empty discovery creates a blocked receipt and no figure. There is no fallback to an older build attempt or partial candidate pool.

## Deployment and run

Deploy this new overnight release separately. `NEW` below is the deployment owner's chosen release path; `B`, the collection, frozen release, historical view, manifest and comparison metadata are existing authenticated mappings. The tools Python has matplotlib, Pillow and PyMuPDF; the active solver environment is untouched.

```sh
B=/home/nc437/ladder-lite/price_response_20261201
W=$B/wave2_20261207
FROZEN=$B/curve_analysis_release_20261210
PY=$B/curve_analysis_tools_20261210/bin/python
OUT=$B/curve_analysis_outputs_20261210/figs_curve_interim_20261211_0930
PRIVATE=$B/curve_analysis_outputs_20261210/private_interim_20261211_0930
"$PY" -B "$NEW/code/rebuild_curve_interim.py" \
  --collections-root "$W/collections_curve3_footprint_giro_v7_20261210" \
  --manifest "$B/curve3_review_release_20261210/relaunch/manifest_curve3_footprint_giro_g0.json" \
  --wave "$W" --historical-root "$B/curve_historical_view_20261210" \
  --frozen-release "$FROZEN" --private-dir "$PRIVATE" --out "$OUT" \
  --comparison-metadata "$FROZEN/pipeline/comparison_metadata.json" --discover-complete
```

Exit0 means the interim receipt is verified; exit2 means blocked. The output folder is owned by schema `curve-interim-pipeline-v1` and refuses historical/full-pipeline outputs. Its prior interim files are archived on rerun. Source trees, private staging and public output must be separate. The new output path is a sibling of the actual full pipeline output `B/curve_analysis_outputs_20261210/figs_curve_20261210`.

After a verified interim receipt, invoke `summarize_curve_vs_constant.py` using the receipt's `adapter_root`, this `OUT` as `--analysis-root`, and the same historical view. See SUMMARY.md for that script's full CLI. It independently authenticates exactly the selected instance IDs in both archives and produces the paired two-panel historical/curve figure, medians, switch brackets and adjacent elasticities. Never compare interim curve medians against the historical allnine aggregate.

## Outputs and evidence

- `pipeline_receipt.json`: verified/blocked, exact instance IDs, interim flag, n/9, omissions, private adapter path/hash, complete-plan counts, independent grid and selection checks, four stage logs, metadata labels, source hashes and output hashes.
- `fig15_response_curve.pdf/.png`: two panels, explicit “Interim, n of9 instances” title. The caption lists exact instances and availability-selection caveat.
- `sweep_table.csv`, `sweep_switch.csv`, `response_curve_table.csv`, Figure15 per-instance data, and provenance/run tables retain the reviewed field definitions.

The response ratio divides surcharge energy by the baseline trip plan's surcharge energy at+2%, and excludes that ratio when its baseline is below1kWh. It is not the literal share of total charged energy. The paired summary reports both measures separately. Routing plans remain heuristic; fixed-sequence optimality is not a full routing certificate, and switch brackets can move as the pool grows. The interim wrapper does not authorize own-plan masks or full-campaign publication.

## Tests

```sh
WHERE_WHEN_FROZEN_RELEASE="$FROZEN" \
LEGACY_ANALYSIS_ROOT="$B/curve_historical_view_20261210" \
"$PY" -B -m unittest discover -s "$NEW/tests" -p test_curve_interim.py -v
```

All12local tests passed with the legacy integration enabled: complete subset/whole-pool identity, timed/missing candidate rejection, discovery omissions, empty readiness, source/export mutation, duplicate instance guards, output preservation, true legacy analysis/recounts, independent selection recount, nonblank PDF rendering and PDF title extraction. The retained smoke folder is explicitly synthetic software-test evidence; it is not a native experiment endpoint. Frozen code is pinned by SHA256 and unchanged. Final native source/availability checks remain the deployment owner's responsibility.
