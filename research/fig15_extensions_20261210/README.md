# Figure 15 reproducibility companion

Reproducibility companion to the unchanged original Figure 15. This compact package covers **nine selected five-bus cases**, historical **constant 240 kW terminal charging / 60 kW PARX depot charging**, 251 saved trip plans and 15 surcharge levels. It contains no private dataset, trip plans, routes, native logs or input fingerprints. Case aliases have no mapping bundled here.

The sensitivity analysis deletes each recorded generation-price level in turn, preserving GIRO and plans produced by another level. **82/88** deletions that remove a candidate preserve the first-observed grid switch interval, including **18/24** that remove an originally selected plan. Of the six changed intervals, **five** move one tested interval; one becomes no observed grid switch after baseline replacement. Continuous switching need not be monotone, and the grid does not identify a unique threshold. At +100%, median extra deadhead ranges from **38.3–41.3 km**. Retained exposure remains **43.15%** with original denominators; reselected baselines give **38.70–45.17%** over eight or nine eligible ratios. These deterministic ranges are **not confidence intervals** or bounds on a global routing optimum.

Retained exposure divides surcharge-cell energy by the baseline's exposure at +2%, not by total charged energy. Distance is relative to that baseline at flat price. The value companion instead subtracts the lowest saved-pool charging bill from the fixed-baseline-plan charging bill **at the same tariff**, allowing charger and timing changes in both. Bills are USD; reported cost bounds retain native solver tolerances and apply only to the saved finite pool. Any reported non-electric cost threshold describes the selected pair of schedules, not a newly optimized operating-cost model.

| Surcharge | Median electricity-bill advantage (USD) | Median advantage / fixed-plan bill |
|---|---:|---:|
| +25% | 2.60 | 1.42% |
| +50% | 8.76 | 4.06% |
| +100% | 21.07 | 11.21% |
| +200% | 48.06 | 21.40% |

Percentages are calculated within each case before taking the median; they are not ratios of median bills.

`data/` contains aggregates and aliased case summaries. `figures/` contains three optional two-panel companions and captions. The observed-frontier companion uses separate aliases A/B and reports maximum surcharge-energy avoidance among saved schedules under a distance budget; it is an attainable saved-library staircase, not the full-model frontier. Its private mapping and generator are excluded. `data/tie_pilot_summary.json` summarizes a previously completed six-cell pilot: secondary exposure extrema have native optimality flags, **but no independently replayed secondary schedules**. It establishes neither a whole-pool nor a nine-case exposure envelope. Its solver-dependent source and private inputs are not included.

## Run

Python 3.10+ is required; plotting also needs Matplotlib 3.8+. Set `PRIVATE_WAVE` to the private historical wave directory and `REPRO_OUT` to a separate output directory. Inputs include `rows_sweep_giro`, the sweep/provenance/run tables, response table, robustness table and original Figure 15 caption. The selected cases are read from `sweep_switch.csv`.

```bash
python3 -B code/audit_fig15.py --wave "$PRIVATE_WAVE" --out "$REPRO_OUT/sensitivity"
python3 -B code/compute_value_flexibility.py --wave "$PRIVATE_WAVE" --out "$REPRO_OUT/value"
python3 -B tests/test_audit_fig15.py
python3 -B tests/test_value_flexibility.py
```

Without private data, **seven unit tests pass and two integrations explicitly skip**. Supply `--wave "$PRIVATE_WAVE"` to each test script to enable integration; all **nine tests passed** during preparation. The value integration independently checks 405 archived bill values, 135 saving identities and 252 midpoint envelopes. No new optimization was run while preparing this package. See [PRIVACY.md](PRIVACY.md) and [FILE_CANDIDATES.txt](FILE_CANDIDATES.txt) before staging.
