# Weighted-neighbor prerequisite

Local preparation and validation support for the registered neighboring-terminal experiment. This package does not submit jobs, assemble the campaign common pool, select a baseline, or certify research results. Existing binary validators, solver, judge, and collectors are unchanged.

For a target terminal and its registered neighbor, the tariff is

`price(s,h) = 0.0992 × [1 + theta × (1[target] + alpha × 1[neighbor])]`.

The registered neighbor weights are `alpha = 0, 0.5, 1`, for all 25 tariff hours. Preparation creates the three new registered arms (`nbH` for half weight, `nbE` for equal weight), each at the original 15 evaluation levels. It records three prospective builds at +100%. Existing `pS1` and a matching `pS2` arm are reused by identity; they are not relabeled or rebuilt here. Target rankings and the direct-travel neighbor lookup are checked against the hashed preregistration inputs. A nearest terminal in that lookup is not a shortest-path or feasible-charging-detour claim.

## Interfaces

Tariff preparation has no optimization side effects and refuses to overwrite an output directory:

```sh
python -B code/neighbor_tariffs.py \
  --preregistration PRIVATE/preregistration.json \
  --rank-design PRIVATE/design.json \
  --station-context PRIVATE/station_alternative_context.json \
  --out PRIVATE/weighted_neighbor_prepared
```

`neighbor_cells.cost_neighbor_grid(...)` is an explicit, opt-in future collector API for one already repaired five-bus plan and one complete 15-cell arm. The caller supplies the frozen release, native judge, environment, authenticated tariff descriptors, and graph objects constructed from the authenticated instance/reference/deadhead inputs. It retains the frozen worker's original attempts and raw rows. It adds `weighted_accepted_rows.jsonl`, `weighted_exact_cost_rows.jsonl`, and `weighted_grid_report.json` after independent accounting. Downstream weighted analysis must use these added exports, not the worker's less restrictive original accepted export.

The judge, worker, graph-accounting helper, and 25 native helper modules are pinned to reviewed source hashes. The helper inventory is checked before the native source probe or solve and again on receipt admission. Tariff CSV and shape-sidecar hashes are authenticated before and after costing. Original row identity, native proof class, family, surcharge, input hashes, fixed sequences, and durable completion markers are checked; original rows are not rewritten as another tariff.

## Accounting and proof scopes

The independent recount splits charging at both SOC-band and hourly boundaries. It retains full-start energy, terminal SOC, passenger consumption, deadhead energy, station totals, timing, exactly-once service, and shared plug capacity. Physics remains GIRO terminal curves, PARX 60 kW, 240 kWh battery, 36 kWh reserve, zero start fee, and the 57-minute trip-to-trip limit.

The outputs distinguish:

- **Weighted exposure:** `sum(weight × charged kWh)`, the native `milp.exposure` and `curve_replay.exposure` convention.
- **Literal support energy:** all kWh charged in cells with positive weight.
- Target, neighbor, off-support, and total charged kWh.

Both native exposure fields must match the independent weighted recount, including at zero surcharge. The bill must satisfy `0.0992 × (charged kWh + theta × weighted exposure)`. Weighted exposure is not a literal energy share. Existing binary-only analysis continues to reject a visited half-weight cell.

Accepted timed incumbents remain feasible-cost observations. Only the native optimal flag with the frozen worker's bound/gap checks enters the exact-cost export. Missing, timed, rejected, or inconsistent cells cannot become a complete optimal grid. All-15-cell proved infeasibility is recorded separately. Every per-plan report has `publication_ready: false`: neither this gate nor a fixed-sequence optimum proves global routing optimality or a bound on physical distance/energy response.

## Tests

From the package directory, run:

```sh
python -B -m unittest discover -s tests -v
```

Set `NEIGHBOR_FROZEN_RELEASE` if the reviewed curve3 release is not the sibling package. The default suite needs that reviewed release and runs 14 tests without optimization. Four additional, tiny synthetic native MILPs run only when `PR_WCP` explicitly identifies the reviewed helper source and a local Gurobi license is available. No campaign routes are read. All 18 tests passed locally, including native half-weight billing, a SOC-band/hour boundary, flat-price weighted exposure, and PARX 60 kW. Other checks cover source/sidecar tampering, zero-surcharge exposure and identity errors, binary reduction, shared-plug overload, zero-session dispatch, and incomplete/unproved grids.

## Remaining before execution

The parent campaign must authenticate the P1, where/when, and peak prerequisite receipts; freeze the same neutral baseline and old-plus-expanded candidate pool across all neighbor weights; prepare matched generator manifests; connect this per-plan API to the existing repair/latest-attempt inventory; and enforce complete-grid/common-pool analysis and independent selection recounts. Reused cells must retain their native identity and full provenance. No baseline, pool, budgets, or existing results were changed by this preparation. No weighted-neighbor research outcomes exist yet.
