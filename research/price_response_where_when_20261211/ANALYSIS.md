# Where and when: analysis and recount contract

This module prepares two figures for the future common-pool curve results. No native curve outcome is reported here. Historical and synthetic checks establish the implementation, not a research finding. Original results and figures remain unchanged.

The adapter must authenticate all current build attempts, candidate origins and native v7 rows. Every five-bus candidate must have all 93 accepted, native-optimal cells, or all 93 cells proved infeasible. Partial, timed or unproved grids block analysis. Non-five-bus candidates remain explicit exclusions. A complete pool with only one feasible plan is a valid null finding. A proved-infeasible GIRO candidate can be excluded; a partial GIRO grid cannot.

Run the adapter first, then:

```sh
python -B code/analyze_where_when.py \
  --input-root ADAPTER_OUTPUT --out ANALYSIS_OUTPUT \
  --pr-root WAVE_ROOT --data PARTILLE_DATA --wcp-src GRAPH_HELPERS \
  --curve-core FROZEN_ANALYSIS_RELEASE/code/curve_analysis_core.py
```

`WAVE_ROOT` contains `instances/`; graph inputs and helper files must match native receipt hashes. Output and input directories must be separate. A rerun archives this tool's preceding outputs and revokes their ready marker before processing. The command exits 0 only after native checks and every independent recount pass; otherwise it exits 2. Synthetic dependency injection always marks the result nonpublishable and never renders figures. `analysis_receipt.json` records input/output hashes, proof scope and recount status. Its `publication_ready` means numerical analysis passed; `external_publication_ready` stays false until figure inspection and editorial approval.

## One baseline across all shapes

The flat materiality set uses the historical tolerance: cost difference no greater than `1e-4 × (|cost| + |minimum|)`. Choose its smallest canonical full plan ID without consulting a positive-price tariff. Freeze that plan and its `fpC` zero-price schedule across every shape. This price-neutral choice prevents a different +2% tie-break from creating a different flat comparator for each shape. Numerical/native flat-schedule differences remain explicit diagnostics.

At positive levels, retain the incumbent unless a challenger improves cost beyond that same tolerance. Exact challenger ties within 1e-6 USD prefer GIRO, then lowest build level, then canonical plan ID. `old_rule.csv` separately exports the historical shape-specific first-positive-level tie-break. These reporting tolerances differ from a native fixed-sequence MILP proof gap.

## Slopes and denominators

Let theta be surcharge as a fraction and p0 = 0.0992 USD/kWh. For each adjacent tested interval, `intervals.csv` contains:

- `arc_slope_km_per_usd_per_kwh`: delta empty km / (p0 × delta theta), a dimensional slope.
- `baseline_normalized_interval_sensitivity`: delta empty km / (common flat empty km × delta theta).
- `midpoint_arc_elasticity`: percentage change relative to midpoint distance divided by percentage change relative to midpoint total targeted price.
- `km_per_fixed_bill_usd`: delta empty km / the adjacent change in the same fixed-plan, reoptimized daily bill. Zero denominators are missing, and negative denominators retain their sign and a flag.

The old table's `baseline_to_theta_average` divides the total change from flat by theta; it is not an adjacent sensitivity. Neither a single fitted slope nor a confidence interval is produced. Summary CSVs provide medians and descriptive min/max across the nine selected cases.

Figure I shows median extra distance against surcharge and actual case-price observations against the fixed-plan bill increase. Its second panel marks observations outside each case's common eight-shape bill-shock range in gray. Range overlap alone does not identify an equal-shock optimum between tested points; there is no interpolation. All-cell uniform price masks are negative controls: uniform scaling preserves the exact optimum set. Any apparent physical change there is a schedule tie, tolerance or numerical artifact, not evidence of spatial substitution.

The `pS1` and `pS2` families surcharge the top one/two terminals ranked by recorded GIRO charging kWh, with ascending station ID for ties and PARX excluded. Their rank and mask metadata are authenticated. The main figures include `fpC`, `fpH`, `pS1`, `pS2` and the three peak families. The `fpS` cases are exported individually in `fpS_controls.csv`: eight uniform controls and one proper station mask, without a pooled spatial-effect summary. Held uniform generation runs do not remove their evaluation cells from the common grid.

`first_observed_switches.csv` separates first plan selection change, first distance change, first positive extra distance, and targeted-energy reduction without extra distance. It records tested-grid intervals, changes in km and exposed kWh, and exposure reduction from the common flat schedule. These are observed finite-pool events, not proved continuous thresholds; switches may reverse. Zero-price schedule ties affect the baseline exposure. No near/far geographic or causal interpretation is inferred from these nine overlapping cases.

## Energy allocation and closure

Figure II compares the selected +100% schedule with the same canonical flat schedule. The fixed-plan +100% control is also exported. Historical Figure 9 instead compared against GIRO trip chains reoptimized at +100%; that is a different reference question.

The declared allocation order matches same-charger targeted overlap, same-charger off-mask increases, other-charger targeted increases, then other-charger off-mask increases. This bookkeeping is schedule- and tie-dependent, not identified causal transport. Other-charger avoidance can also change time. Both unmatched baseline mass and unallocated selected energy remain explicit. Raw station-hour signed differences, gross increases and gross decreases are exported. Stacked bars use means of per-case fractions with positive baseline exposure; zero-exposure cases are excluded with counts, so components sum to 100%.

The second panel checks signed charged-energy change = deadhead-energy change + passenger-energy change + terminal-SOC change. Passenger-energy equality is checked independently. All five buses start full. Native charging is integrated through SOC and hourly boundaries using the independent curve replay, never a constant 240 kW duration approximation. PARX remains 60 kW.

The independent recount module reconstructs selection, old-rule sensitivity, all interval ratios, common bill-shock support, allocation and station-hour closure. Native fixed-sequence optimality, physical replay, finite-pool selection and global routing optimality remain separate. Observed finite-pool distance or energy response is not generally a bound on the true response.

## Checks and historical audit

```sh
python -B -m unittest discover -s tests -p test_where_when_analysis.py -v
python -B code/audit_historical_definitions.py --wave HISTORICAL_WAVE --out NEW_AUDIT_OUTPUT
```

Thirteen local tests pass, covering all nine synthetic cases and 93 cells, zero/negative denominators, a valid one-plan null result, changed native sources, incomplete grids, old/common baseline differences, all-cell uniform controls, SOC/hour boundaries and deliberate recount corruption. The historical audit reads existing CSVs without solving: it reproduces the quoted cumulative values and separately reports adjacent intervals. Its rounded Figure 9 check verifies the bookkeeping definition only; it does not claim independent native physical replay. Native cluster and figure inspection gates remain pending.
