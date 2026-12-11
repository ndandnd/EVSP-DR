# Common-pool where/when collection

The new collector uses the frozen curve3/v7 helpers without changing them. It registers 248 build cases: 99 footprint, 27 peak, 50 initial place/time (45 fpH and five fpS for E_a7), and 72 ranked-station cases. The other 40 uniform fpS builds are held and cannot enter the registered pool. Their tariffs remain evaluation controls. Each instance has 27 registered builds, except E_a7 with 32; GIRO fixed duties are an additional source. Full sequence SHA256 IDs deduplicate repaired variants while retaining every origin and initialization record. Non-five-bus candidates remain recorded but are not costed for this five-bus comparison.

Every unique five-bus candidate receives the same 93-cell grid: fpC, fpS, fpH, pS1 and pS2 at 15 levels, plus pk08, pk12 and pk18 at six levels. Ranked-station masks are checked against direct recorded GIRO kWh, excluding PARX and breaking ties by ascending station ID. Decimal summation reproduces the design ranking. Original seeds, tariffs, manifests and running generation sources are never modified.

## Commands

The deployment owner supplies the fresh COLLECTIONS and ADAPTER output paths. B and W are the existing native roots; PR_DATA and PR_WCP must explicitly name the authenticated sources from the native preflight.

```sh
B=/path/to/private/price_response_campaign
W=$B/wave2_20261207
RELEASE=$B/where_when_release_20261211
FROZEN=$B/curve_analysis_release_20261210
python -B "$RELEASE/code/collect_where_when_v7.py" \
  --design "$RELEASE/private/prepared/design.json" --wave "$W" \
  --judge "$FROZEN/code_judge/evaluate_blocks_v7.py" --frozen-release "$FROZEN" \
  --inst "$INST" --out "$COLLECTIONS/$INST" --workers 4 --seconds 300 \
  --max-variants 64 --collection-seconds 82800
python -B "$RELEASE/code/adapt_where_when.py" \
  --design "$RELEASE/private/prepared/design.json" --wave "$W" \
  --frozen-release "$FROZEN" --collections-root "$COLLECTIONS" --out "$ADAPTER"
```

The collector returns 0 when all target plans have complete optimal grids or complete native-infeasible grids, 75 for unfinished builds or a costing checkpoint deadline, 2 for incomplete/unproved or technical evidence, and 1 for an unexpected exception. A concurrent same-output process returns 73. The adapter returns 0 only for all nine publication-ready instances; diagnostic/partial output returns 2. An instance needs at least one complete optimal five-bus plan. A plan can be excluded for infeasibility only with all 93 native infeasibility proofs; a feasible partial or unproved plan blocks comparisons. An infeasible GIRO comparator is explicitly recorded and may be excluded if another complete candidate exists.

## Work and restart bounds

For P unique target plans, the workload is 93P MILPs; with four one-thread workers the conservative process-time bound is ceil(P/4) × 93 × (300+120) seconds, plus preparation and I/O. This is 10.85 hours per four-plan wave at the per-cell timeout bound, so a 24-hour allocation is not a completion guarantee. The 82,800-second checkpoint applies to the costing phase, leaving nominal room for preparation and receipt writing. The deployment owner handles bounded Slurm requeue; restart in a new process at exactly the same output path.

Same-output restarts reuse only authenticated complete worker receipts with identical inputs, actual judge/helper/worker sources, physics and limits. There is no cross-folder cache import. Preempted, malformed and timed-out cells are retried, with raw attempts retained. Native accepted but nonoptimal incumbents remain distinct from certified fixed-sequence optima; reusing those receipts does not make the grid publication-ready. Changing a solve limit changes the fingerprint and requires new cells. No global routing optimum is claimed; bounded ownership enumeration and the heuristic source union remain explicit limitations.

## Adapter contract and validation

The adapter writes rows_<family>/<instance>/<alias>.jsonl, family-specific legacy provenance/runs tables, provenance_origins.jsonl, and analysis_manifest.json (schema where-when-analysis-input-v1). Only genuine GIRO-origin plans receive alias giro. Full plan IDs, all origins, station_ranking, mask metadata, tariff hashes, source hashes and output hashes remain available. The final manifest is the commit marker; old adapter artifacts are archived. Foreign collector/adapter outputs are refused.

Local validation: 23 tests pass, covering union identity, conditional build scope, all-family grids, ranking provenance, tariff/source authentication, timeout/checkpoint reuse, duplicate/malformed/stale evidence, nonoptimal proof gates, non-five-bus exclusion and all-grid infeasibility. The actual prepared_v2 design passed all nine local contract checks (837 CSV tariffs and 837 sidecars) using authenticated local seed/instance bytes and temporary path relocation. Tests use fake solver outputs with real frozen cache/native-row validation helpers; they do not claim new native MILP evidence. Native verification must set WHERE_WHEN_FROZEN_RELEASE to the deployed frozen release.
