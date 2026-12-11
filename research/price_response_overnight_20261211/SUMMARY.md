# Paired overnight Figure 15 summary

This package summarizes authenticated full or explicitly interim curve results against the historical constant-power archive. It does not submit jobs or solve models. Historical input files remain unchanged. No curve outcome is included in this source package.

```sh
python -B code/summarize_curve_vs_constant.py \
  --adapter-root VERIFIED_ADAPTER --analysis-root VERIFIED_REBUILD \
  --historical-root HISTORICAL_WAVE \
  --frozen-core FROZEN_RELEASE/code/curve_analysis_core.py \
  --comparison-metadata COMPARISON_METADATA_JSON --out NEW_SUMMARY_FOLDER
```

Metadata can be omitted when the rebuild receipt includes its historical/curve labels. It must describe source version, initialization and convergence for each archive. Native waiting limits and pricing-certificate counts are reported separately; missing historical waiting metadata is explicit. These different pools do not isolate charging physics.

The full rebuild contract is `pipeline_receipt.json` with schema `curve-analysis-pipeline-v1`, status `verified`, the current adapter-report hash and authenticated `output_hashes`. The interim contract is `curve-interim-pipeline-v1`, status `verified`, `interim: true`, explicit case IDs and `output_sha256`. Both require the same current adapter snapshot and all selected cases ready. An interim adapter's full-campaign `publication_ready` flag remains false. A summary never upgrades that claim.

The tool pins the reviewed core, adapter and helper hashes, and reruns the frozen adapter before and after reporting. These read-only native audits re-enumerate latest build attempts, so a newly appended running or failed attempt invalidates an old verified snapshot. Conflicting source hashes cannot overwrite their original expected values. The audits write only temporary local exports; they do not solve, resubmit or modify native inputs.

The tool independently reloads accepted native-optimal curve rows and the historical published complete pools, repeats baseline and stable-selection rules, and verifies both sweep tables. Exactly the same case IDs are used in the two archives. Historical incomplete plans retain the original published exclusion rule; every curve candidate is covered by the stricter adapter audit. The flat materiality tolerance is 1e-4 times the sum of compared costs; baseline ties use the original +2% rule. This footprint-only comparison does not use the separate where/when price-neutral baseline.

Outputs are `summary.md`, a readable one-page `summary.pdf`, a two-panel paired PNG/PDF, a caption, case-price points, adjacent intervals, observed switch brackets, medians, descriptive slope ranges, a recount log and `summary_receipt.json`. Summary rows highlight +10%,25%,50%,100%,200%. Only a verified gate creates numerical summaries or figures. An incomplete gate returns exit2 and a blocked receipt. Reruns archive this tool's preceding output before processing. External figure publication still requires visual inspection. PDF generation uses ReportLab; production code does not require pypdf.

The Figure 15 retention ratio divides selected exposure by the same physics model's flat-best plan exposure at +2%. At least 1 kWh is required in both denominators, and retained medians use the same eligible case intersection. This is distinct from exposure divided by all charged energy; the literal share is exported alongside it. Each model's own flat distance is its distance comparator.

Adjacent dimensional sensitivity is delta km / (0.0992 USD/kWh × delta surcharge-fraction). Baseline-normalized interval sensitivity divides delta km by flat empty km × delta surcharge-fraction. Midpoint arc elasticity divides distance change relative to midpoint distance by price change relative to midpoint total targeted price. All three interval metrics have separate case statistics, medians and descriptive ranges; the PDF and Markdown include their aggregate medians. The old flat-to-price average is separately named in the CSVs. Undefined ratios stay missing. No single slope is fitted to the step response. Switch intervals are first-observed grid events; they may move with the pool or reverse. Case spread is descriptive, not a confidence interval.

Native fixed-sequence optimality, accepted physical replay, heuristic route generation, reported finite-pool selection and global routing optimality are different proof scopes. Observed finite-pool distance or energy response is not generally a bound on true response. A feasible cost is an upper bound; savings relative to a certified fixed comparator can be a lower bound under the corresponding assumptions. Neither fact makes the physical response a bound.

Run synthetic tests with `python -B -m unittest discover -s tests -p test_overnight_summary.py -v`. Set `WHERE_WHEN_FROZEN_RELEASE` to the frozen analysis release when deployed. Optional private archive integration uses `OVERNIGHT_HISTORICAL_WAVE`; without it, that integration test is explicitly skipped. Thirteen tests passed locally, including the historical archive, stale-new-attempt refusal and the maximum nine-case PDF layout. Joint interim-to-summary software smoke passed; its PDF and two-panel plot were visually inspected. These are software checks, not native curve findings. `--synthetic-fixture` permanently marks validation artifacts as synthetic and prevents research readiness. No raw plans or private archives are embedded in the tests.
