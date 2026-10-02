# Optimistic ("dual network") lower bound for the plug-capacity EVSP

Branch `codex/cap-optimistic-bound-20261002` (base `40c531a1`).
Code: `src/optimistic_event_pricer.py` (graph and pricing), `src/run_optimistic_bound.py` (runner and
gap report). Hooks: a few lines in `src/run_capacity_terminal_cg.py` and one line in
`src/capacity_event_pricer.py`. Tests: `tests/test_optimistic_event_pricer.py`.

## 1. What this adds

Column generation (CG) on the conservative event graph certifies the LP of a *discretized* model. The
2.5 kWh state-of-charge (SOC) grid is rounded down, every charging visit buys whole grid steps, and
plug rows occupy every minute a charging window touches. That LP value is not a lower bound on the
real (continuous) problem. So when the pool MIP is 6.8 % above the LP, or is infeasible, we cannot
tell how much of the gap comes from the discretization and how much from integrality.

This feature builds the "dual network" of de Vos, van Lieshout & Dollevoet (TS 2024, Section 4.2.3)
on our event graph. It uses the same nodes and the same packed arrays, but it rounds optimistically.
It then runs the unchanged capacity CG on that graph. The certified LP value of the optimistic graph,
or its Lagrangian bound, is a **true lower bound on the continuous-time, continuous-SOC model**,
whatever discretization is used. The runner reports

    optimistic LB  <=  continuous optimum  <=  UB (conservative pool MIP or integral dive)

and the de Vos Table 10 split of the gap:

    discretization part = conservative LP - optimistic LB
    integer part        = UB - conservative LP

## 2. Why

* de Vos et al. use exactly this two-part split to decide where effort should go. In their
  816-trip instance, about two thirds of the 2.7 % gap was discretization and one third was the
  heuristic (de_vos_vor.txt lines 1465-1470: "roughly two-thirds of the optimality gap can be
  explained by the discretization and one-third by the heuristic"; Table 10 at lines 1512-1514).
* On k5 our integer side looks weak: the pool MIP is 6.8 % above the LP in one cell and has no
  5-bus plug-feasible selection in two cells. The integer part says whether diving or branching can
  still help. The discretization part says whether a finer or adaptive grid is needed first. The
  second is the dynamic-discretization direction that de Vos name as future work (lines 1579-1582).
* The bound is also the right denominator for every optimality-gap claim. A gap measured against the
  conservative LP understates the true gap whenever the discretization part is positive.

## 3. The model the bound is for (model C)

The bound holds for the following continuous model C. It is the model the conservative graph
approximates, with the rounding removed.

* **Routes.** Depot -> trip_1 -> ... -> trip_n -> depot over the same adjacency
  (`depot_trip`, `trip_trip`, `trip_station`, `station_trip`, `trip_depot`, `station_depot`), with
  the same travel times and deadhead energies. Between consecutive trips, and after the last trip,
  a route may make **at most one station visit** (no station->station chains). A visit holds **one
  contiguous charging window** `[s, e)` with `arrival <= s <= e <= latest`, where
  `arrival = end_i + inbound_min` and `latest = start_j - outbound_min`
  (or `HORIZON_MIN - outbound_min` for the depot). The window length may be 0, which means passing
  through without charging.
* **Energy.** SOC is continuous. It starts at `g` (battery_kwh) at the depot, falls by the exact
  trip and deadhead energies, and rises linearly at `charge_kw` during the window, so
  `E = (e - s) * charge_kw / 60`. SOC stays at or below `g`, is at least `reserve` on arrival at a
  station and at the depot, and is at least `e_j + reserve` at the start of trip j.
* **Cost.** `BUS_COST_KX` per route, plus for each window with `E > 0` the start fee plus
  `premium * charge_kw/60 * integral of price_s(t) over [s, e)`. Tariffs are hourly, piecewise
  constant and **nonnegative**. Negative prices are rejected at construction.
* **Master.** Cover every trip at least once, aggregate return energy at least `target`, at most
  `fleet_cap` routes, and for every capacitated station s and **every instant t**, the number of
  routes charging at s at time t (`s_r <= t < e_r`) is at most `plugs[s]`.

`z_C_LP` is the LP relaxation of this set-cover formulation over all C-columns, with the
semi-infinite instantaneous plug rows. `z_C_IP` is its integer optimum. **The bound is
`LB <= z_C_LP <= z_C_IP`.**

Time is not discretized in our graph: arrival times are exact and windows are placed continuously
by an exact window search. De Vos's optimistic rounding has two parts: SOC "rounded up", and
"charging to start in the last time block before the vehicle arrives" (lines 797-799). For us only
the first part, the SOC rounding, carries over directly. The time-block part has no counterpart
here. What we relax in the time dimension is the **plug occupancy** (Section 4.4).

## 4. Construction (conservative vs optimistic)

| | conservative (`event_pricer_network`) | optimistic (`optimistic_event_pricer`) |
|---|---|---|
| node (j, L) means | SOC at the start of j is at least `grid[L]` | SOC at the start of j is at most `grid[L]` |
| source | `floor(g - dh)` | `ceil(g - dh)` |
| direct arc | `floor(grid[L] - e_i - dh)` | `ceil(grid[L] - e_i - dh)` |
| charge arc to (j, L') | buys `grid[exit] - grid[floor(arrival SOC)]`, at least one step; `L' = floor(grid[exit] - out)` | buys `E_opt(L') = max(0, grid[L'-1] + out - a_hat)`, with `a_hat = grid[L] - e_i - in`; `L'` runs from the largest zero-energy level to `ceil(g - out)` |
| terminal charge arc | exit level `P`, credit `grid[P] - out` | post-charge level `P`, buys `max(0, grid[P-1] - a_hat)`, credit `grid[P] - out`; `P` runs from the largest zero-energy level to the top |
| start fee | always | only when `E_opt > 0` |
| window | cheapest window of the bought energy inside `[arrival, latest]` (exact) | same search for `E_opt` (exact) |
| plug row (s, m) | minute m: window touches `[m, m+1)` | instant `t_m = m + 0.5`: `s < t_m - TOL` and `e > t_m + TOL` (strict) |

### 4.1 Arc rules

These follow de Vos's rule "rounds SoC values up" (line 797).

* **Node invariant.** Along the image of a continuous route, `grid[L_k] >= sigma_k`, where
  `sigma_k` is the true SOC at the start of trip k. This is an inequality only. The excess can build
  up along direct arcs, just as the conservative floors build up a deficit (de Vos lines
  1482-1486: "the SoC is rounded down ... adds up to 64 percentage points"). The proof does not
  assume the excess stays below one grid step.
* **Minimum landing energy.** `E_opt(L')` is the least energy with which *any* continuous duty
  that arrives with SOC at most `a_hat` could end up in level `L'`, that is, with
  `sigma_j > grid[L'-1]`. This is the tightest charge consistent with the node semantics.
* **Lower end of the range.** Emitting `L'` only from `L0 = min(floor_index(a_hat - out) + 1, ceil(g - out))`
  upward is enough. Every level below `L0` has `E_opt = 0` and is dominated, and the mapping in
  Section 5 sends such duties to `L0`.

### 4.2 Implementation

* `OptimisticArcsMixin` overrides only the methods that do SOC arithmetic: `_source_candidates`,
  `_direct_candidates`, `_charge_candidates`, `_edge_action` (charge recipe), `_charge_action` and
  `_record`. `_record` replays the optimistic arithmetic and never runs physical realization.
  `OptimisticCapacityNetwork = mixin + CapacityTerminalNetwork`, so the packed arcs, the capacitated
  alternatives, the segment minima, the shortest path and the terminal options are inherited
  unchanged. `OptimisticTerminalNetwork` (mixin + `TerminalEnergyNetwork`, explicit mode) is used
  only for brute-force enumeration in the tests.
* `_is_cap` treats zero-energy charge actions as capacity-free. They occupy nothing and their cost
  is 0 under any dual, so they join the capacity-free floor.
* `OptimisticCapacityNetwork._finalize_source` keeps capacitated alternatives that **tie** the
  capacity-free floor (`c <= floor`; the base keeps only `c < floor`). Without this, a cost tie
  breaks badly. Example: a capacitated station and PARX at the same tariff. The packed arc stores
  the capacitated action (JSON tie-break), but the arc is never re-costed under plug duals. Pricing
  is then off by the surcharge, and the rc check raises `capacity pricing cost mismatch`. The
  conservative class has this bug at `40c531a1` (Section 10.1). Here it is fixed only in the
  subclass, so that conservative behaviour is unchanged.
* Records carry `optimistic_relaxation: True`, `optimistic_terminal_credit_kwh`,
  `occupancy_rule: strict_midpoint` and `physical_realization.status = optimistic_relaxation_not_a_schedule`.
  They are bound certificates, never schedules.

### 4.3 Hooks

All hooks are `getattr` with the old behaviour as the default, so a conservative network takes the
exact old code path. A test checks this bit-identity against the base commit (Section 9).

* `capacity_event_pricer.capacity_terminal_batch`: the rc recomputation reads
  `getattr(self, 'column_occupancy', record_occupancy)`.
* `run_capacity_terminal_cg.run`:
  * `occupancy = getattr(net, 'column_occupancy', record_occupancy)`, used in `add()` and `true_rc()`;
  * `audit = getattr(net, 'audit_column', None) or audit_energy`, which replaces physical replay for
    optimistic columns;
  * `mip_seconds=None` skips the pool MIP (the optimistic columns are not schedules). Any numeric
    budget, including 0, runs the MIP exactly as before. (Review fix: the first version used
    `mip_seconds <= 0`, which silently changed what a numeric 0 did in the conservative runner.)

### 4.4 Occupancy relaxation (strict midpoint)

The task suggested "occupy only fully covered minutes". We use something strictly tighter that is
still valid. Plug row m is read as the instant `t_m = m + 0.5`, and a window occupies it only if it
contains `t_m` strictly.

* *Valid.* The optimistic occupancy of a window is a subset of the instants
  `{t_m : s <= t_m < e}`. A C-feasible solution satisfies the plug limit at those instants.
* *Tighter than full cover.* If `s <= m` and `m + 1 <= e`, then `s < m + 0.5 < e`. A full-cover
  minute is always a midpoint row, so full cover is a subset of strict midpoint, which is a subset of
  the instants. The unit test `test_strict_midpoint_rule_is_subset_of_instants` checks both
  inclusions.
* *Why strict.* With strict containment the surcharge `S(start)` is **lower semicontinuous**. At
  `start = m + 0.5` row m has just left, and at `start = m + 0.5 - dur` it has not yet entered. So
  the minimum over window starts is *attained* on the finite candidate set
  `{arrival, latest - dur, 60h, 60h - dur, m + 0.5, m + 0.5 - dur : m active}`. The vectorised
  `_window_search` and the scalar reference `best_window` use exactly this set. The conservative
  rule uses `m + 1` and `m - dur`.

## 5. Validity argument

### Lemma 1 (column map)

For every C-column r there is an optimistic column `r_hat` with:

* the same trip set;
* `cost(r_hat) <= cost(r)`;
* return energy `credit(r_hat) >= energy(r)`;
* for every row (s, m), `occ_hat(s, m) <= [r charges at s at instant m + 0.5]`.

*Proof.* Walk along r and keep the invariant `grid[L] >= sigma`, where `sigma` is r's SOC at the
start of the current trip.

* **Source.** `L = ceil(g - dh) >= g - dh = sigma`. The node exists because
  `grid[L] >= sigma >= e + reserve`.
* **Direct arc i -> j.** The time check is identical. The optimistic remaining SOC is
  `grid[L] - e_i - dh >= sigma - e_i - dh >= reserve`, so the reserve test passes, and the target
  `ceil(grid[L] - e_i - dh) >= sigma_j` keeps the invariant. The depot credit is
  `grid[L] - e_i - dh >= sigma - e_i - dh`.
* **Charge visit i -> station -> j, energy E, window `[s, s + d)`.** The true arrival SOC is
  `a = sigma - e_i - in <= a_hat`. Map to `L' = max(ceil(sigma_j), L0)` with `sigma_j = a + E - out`.
  * `L' <= ceil(g - out)`, because `sigma_j <= g - out`.
  * The node exists, because `grid[L'] >= sigma_j >= e_j + reserve`.
  * If `L' = ceil(sigma_j)`, then `sigma_j > grid[L'-1]`, so
    `E = sigma_j + out - a >= sigma_j + out - a_hat > grid[L'-1] + out - a_hat`, and therefore
    `E >= E_opt(L')`.
  * If `L' = L0 > ceil(sigma_j)`, then `E_opt(L0) = 0 <= E`, because `grid[L0-1] <= a_hat - out`.
  * The sub-window `[s, s + d_opt)` with `d_opt = E_opt * 60 / charge_kw <= d` lies inside the dwell.
    Its energy cost is at most that of `[s, s + d)` because prices are nonnegative. The fee is
    charged only if `E_opt > 0`, which implies `E > 0`. Its strict-midpoint rows are instants inside
    `[s, s + d)`.
  * The optimistic arc's cost under any duals `lambda >= 0` is the *minimum over windows* (exact
    search, Section 4.4), so it is at most the sub-window's cost plus surcharge, which is at most the
    true window's cost plus surcharge.
* **Terminal visit.** Map to `P = max(ceil(a + E), P0)`. The same algebra with `out = 0` in
  `E_opt` gives `E >= E_opt(P)`, and the credit is `grid[P] - out >= a + E - out`.

By induction, `r_hat` exists in the optimistic graph with the stated data. ∎

### Lemma 2 (exact optimistic pricing)

For any sign-feasible duals (`pi >= 0` on trips, `beta >= 0` on energy, `gamma <= 0` on fleet,
`lambda >= 0` on plugs), `capacity_terminal_batch` returns the minimum reduced cost over all
optimistic columns. This is inherited from the conservative design:

* The packed graph keeps the cheapest arc per (source, target).
* A capacitated alternative is dropped only if its dual-free cost already reaches the capacity-free
  floor. Duals only add cost, so it can never win.
* Terminal options are pruned by (cost, energy) dominance.
* The window search is exact by the lower-semicontinuity argument in Section 4.4.

Pricing exactness is a *validity* requirement here. An under-search would overstate the "lower"
bound. Tests check it directly (Section 9).

### Theorem

Let `x` be feasible for C-LP. Moving each `x_r` onto `r_hat` gives a solution of the optimistic LP
with the same trip coverage, at least the same return energy and the same fleet. For every row,
`sum occ_hat * x <= sum_r [r charges at s at t_m] * x_r <= plugs[s]`. The cost is no higher. Hence
`z_opt_LP <= z_C_LP <= z_C_IP`.

The runner reports the **weighted Lagrangian bound** `z_RMP + K * min(0, min_rc)` with
`K = fleet_cap`. This is valid because the fleet row bounds the sum of `x`, and it is the bound in
de Vos Section 4.2.3, lines 776-785 (Desrosiers and Lübbecke). It does not depend on `rc_eps`, so
it is at most `z_opt_LP` up to LP floating-point tolerances. If the CG is not certified, the runner
uses the best `lagrangian_bound` from `iterations.json`. That is `L(pi)` at sign-feasible duals,
where rows not yet generated have dual 0 (any nonnegative multipliers are valid), and no dive
surcharges are used in the optimistic run. The report labels this source.

**Which stops count as certificates** (`_exact_certificate` in `run_optimistic_bound.py`). The
weighted bound needs `min_rc` to be the minimum over *all* columns at the final true duals. The
base `cg_loop` (40c531a1, `run_capacity_terminal_cg.py` lines 194-247) has one stop where that is
not so. With Wentges smoothing on, it prices only the smoothed point unless that point misprices.
If every smoothed column with true rc below `-rc_eps` is already in the RMP (LP reduced costs a
hair below `-1e-6` within Gurobi's tolerance), it stops with `pricing_certified_within_tolerance`.
The true duals were then never priced, and `last_iteration.min_reduced_cost` is the minimum of the
smoothed batch only. The report therefore accepts a certificate only if one of these holds:

* the stop is plain `pricing_certified`, which always follows exact pricing, because a non-empty
  smoothed batch has `rc < -rc_eps` and cannot stop;
* the run had `smoothing == 0`;
* the last iteration was a mispricing fallback (`smoothing_mispriced`).

Otherwise the optimistic side falls back to the best Lagrangian bound
(`best_lagrangian_bound_tolerance_stop_at_smoothed_duals`). Each smoothed-point Lagrangian value
is computed before the batch's rc are overwritten with true rc, so it is valid. The conservative
side is reported as not certified (`rmp_objective_unverified`, split unavailable). A summary
without a `smoothing` field counts as smoothed. `run_capacity_terminal_cg.py main()` writes the
field, and this runner writes it for both of its own runs.

### Interpreting the split

The **conservative LP is at least `z_C_LP`**. Every conservative column is a C-schedule that
`_record` validates physically (`realize_expanded_path` and `validate_injected_route`). Charging the
realized kWh from `cst` uses a sub-window of the expanded window. Its continuous cost is at most the
expanded-grid master cost (nonnegative prices). Its continuous return energy is at least the grid
return energy. Its instantaneous occupancy is a subset of the 1-minute conservative occupancy,
because an instant t lies in minute `floor(t)`. So any conservative LP solution is C-LP-feasible at
no higher cost.

The same argument makes the conservative **UB** (pool MIP or integral dive, with
`selected_plug_violations == {}`) C-feasible. Therefore

    discretization part = (cons_LP - z_C_LP) + (z_C_LP - LB)

is the true discretization loss plus the slack of our own relaxation. It is an upper estimate, as in
de Vos. The integer part, `UB - cons_LP`, is exact for the conservative pool.

## 6. Literature mapping

| idea | source anchor | implemented as |
|---|---|---|
| Primal network rounds SOC down (conservative) | de_vos_vor.txt 645-666 ("we round down the actual SoC value") | the base `EventExpandedNetwork` (unchanged) |
| Dual network: same nodes, optimistic rounding, gives a true LB valid irrespective of the discretization | de_vos_vor.txt 186-201, 794-806 (Section 4.2.3) | `OptimisticArcsMixin`: ceil levels, minimum landing energy, fee only if charging |
| "allows charging to start in the last time block before the vehicle arrives" | de_vos_vor.txt 797-799 | no time blocks in our graph (exact arrivals and windows). The analogue is the plug-occupancy relaxation (strict midpoint) |
| LB from the RMP value plus kappa times the min reduced cost | de_vos_vor.txt 776-785 | `weighted_full_graph_capacity_lp_lower_bound` with kappa = fleet_cap |
| Gap bounds computed with the optimistic LB | de_vos_vor.txt 1184-1188, 1284-1287 | `bound_report()` |
| Two-part gap split (discretization 2/3, heuristic 1/3) | de_vos_vor.txt 1465-1470; Table 10 at 1512-1514 | `gap_split.discretization_part / integer_part / shares` |
| Discretization interplay (finer time can worsen conservative rounding) | de_vos_vor.txt 1268-1310 | motivates measuring the discretization part instead of guessing a grid |
| Lagrangian bound at smoothed or any sign-feasible duals | pessoa_stabilization_preprint_v4.txt 60-66, 420-430 | uncertified fallback: best `lagrangian_bound` in `iterations.json` |
| Time-discretized station capacity rows | ricard2025/paper.txt 69-70, 145-153 | conservative minute rows; our relaxed instant rows sample the same per-minute grid |
| DDD direction (refine where the optimistic and conservative graphs disagree) | de_vos_vor.txt 1579-1582 | not implemented (Section 10) |

## 7. Flags

`src/run_optimistic_bound.py`. Exactly one of `--conservative-summary` or `--run-conservative` is
required.

| flag | meaning |
|---|---|
| `--conservative-summary PATH` | `summary.json` of a finished `run_capacity_terminal_cg.py` run (recommended) |
| `--run-conservative` | run the conservative CG, dive and MIP in this process first, then free that graph |
| `--optimistic-cg-seconds` | CG budget for the optimistic graph (default 14400) |
| `--smoothing` | Wentges alpha for the optimistic CG. The bound stays valid: mispricing fallback, and a tolerance stop at smoothed duals falls back to the Lagrangian bound (Section 5) |
| `--cg-seconds --mip-seconds --dive-seconds --dive-theta --conservative-smoothing` | used only with `--run-conservative` |
| `--data-dir --csv --prices --target --fleet-cap --plugs --charge-kw --battery-kwh --start-fee --non-strict-tariff --batch-size` | as in `run_capacity_terminal_cg.py`; they must match the conservative run |
| `--allow-mismatch` | report even if target, fleet, plugs, physics or input hashes differ (otherwise exit) |

`run_capacity_terminal_cg.run(..., mip_seconds=None)` skips the pool MIP and writes
`summary['mip'] = 'skipped'`. Numeric budgets behave exactly as at 40c531a1.

Outputs:

* `OUT/optimistic/` (run directory: `columns.jsonl`, `iterations.json`, `summary.json`);
* `OUT/conservative/` with `--run-conservative`;
* `OUT/bound_report.json` with
  `optimistic_lower_bound{value, source}`, `conservative_lp{value, weighted_lower_bound, route_weight}`,
  `upper_bound{value, source, fleet, charging_cost}`,
  `gap_split{discretization_part, integer_part, total, total_pct_of_ub, total_pct_of_ub_charging_cost, discretization_share, integer_share}`
  and the proof scope.

## 8. Cluster pilot

Use the same inputs and physics as the conservative cell. The conservative run (for example the
existing k5 route-21 cells) already exists, so only the optimistic CG is needed:

```bash
cd $REPO && python3 src/run_optimistic_bound.py \
  --data-dir <DATA_DIR> --csv <INSTANCE.csv> --prices <TARIFF.csv> \
  --target 280.7833253 --fleet-cap 5 --charge-kw 350 --battery-kwh 240 --start-fee 0 \
  --conservative-summary <CONSERVATIVE_RUN>/summary.json \
  --optimistic-cg-seconds 14400 --smoothing 0.5 \
  --out <RUN_ROOT>/optimistic_bound_k5_r21
```

Fresh cells with both runs in one job (sequential, so peak memory is about one graph):

```bash
python3 src/run_optimistic_bound.py ... --run-conservative --cg-seconds 14400 --mip-seconds 3600 \
  --dive-seconds 3600 --dive-theta 0.7 --optimistic-cg-seconds 14400 --smoothing 0.5 --out <RUN_ROOT>/...
```

Expectations and checks:

* The optimistic graph has about the same number of arcs and alternatives as the conservative one
  (one extra zero-energy target per station visit), so expect a similar build time and similar
  pricing seconds per call. Review measurement: the first 16 trips of `Practice_2bus.csv`, duck
  tariff, 2.5 kWh grid, 350 kW, default plugs.

  | graph | packed arcs | alternatives | units | window keys | terminal cap. alternatives | window cache | build | peak RSS |
  |---|---|---|---|---|---|---|---|---|
  | conservative | 578,454 | 432,221 | 312,918 | 13,809 | 8,742 | 44,043 | 10.6 s | 385 MB |
  | optimistic | 584,090 | 434,325 | 317,796 | 13,612 | 24,395 | 43,649 | 10.5 s | 392 MB |

  The per-arc and per-alternative arrays grow by about 1 %. Terminal capacitated alternatives
  grow about 2.8x, but they live in a few flat arrays (about 40 bytes each), so tens of MB at
  most even at k5 scale. So at k5
  (8.7M arcs, 5.4M alternatives) expect the conservative footprint plus about 1-2 %. Use
  `--conservative-summary` so that only one graph is resident.
* If the cell was run with `--smoothing` and the conservative summary stops with
  `pricing_certified_within_tolerance` without a mispricing fallback, the report marks the
  conservative LP unverified (Section 5). Rerun that cell's CG with `--smoothing 0` (or simply
  longer) if the split is needed. A cell whose `summary.json` predates the `smoothing` field counts
  as smoothed. Plain `pricing_certified` stops are unaffected. For a tolerance stop, check alpha in
  the job script. If it was 0, pass a copy of the summary with `"smoothing": 0` added.
* Read `bound_report.json`:
  * `optimistic_lower_bound.source` must be `certified_weighted_lp_bound` for a clean bound.
  * Any `gap_split.warning` means the inputs differ or there is a bug.
  * Compare `route_weight` of both LPs with `upper_bound.fleet` before reading
    `total_pct_of_ub_charging_cost`. `BUS_COST_KX = 1e5` dominates the combined objective.
* A large discretization part points to grid refinement or DDD work. A large integer part points to
  diving or branching.

## 9. Tests (`tests/test_optimistic_event_pricer.py`)

The continuous reference model is enumerated *independently* of the graph code (`continuous_columns`).
It uses continuous SOC; energies 0, the exact minimum, full, and an `e_step` grid; window starts at
the dwell ends, hour breakpoints, a `t_step` grid, and points just past or just before dual
instants. Plug occupancy is the true per-instant one.

| test | checks |
|---|---|
| `HelperTests` | ceil and floor maps; strict-midpoint rule equals its definition and contains full cover; negative tariffs rejected; a battery size that is not a multiple of `soc_step` is rejected (the top level must reach `g`, otherwise the start-of-day SOC breaks the node invariant) |
| `test_vectorised_window_search_matches_scalar_and_dense_grid` | vectorised search equals the scalar candidate search and is never beaten by a dense 0.05-min start grid (the lower-semicontinuity claim) |
| `test_capacity_pricing_matches_bruteforce_on_optimistic_graph` | packed capacity pricing equals brute force over every explicit optimistic path and dense window starts, for random duals |
| `OptimisticRelaxationTests` (problem, contested, 2.5 kWh grid, 5 random instances) | **Lemma 1 at the pricing level**: min optimistic rc is at most min continuous rc for random sign-feasible duals |
| `test_tight_randomized_instances_and_mutant` | added in review: the same pricing-level check on `tight_random_problem` (energies on, just above or just below grid points; deadheads 0, one step or 0.001 kWh), where the slack is often exactly 0. The real graph has no violation in 100 trials, and about 1,200 further seeded trials were clean during review. The `OverstatedLanding` mutant (+0.01 kWh per charge) is caught |
| `test_check_discriminates_conservative_network` | the same check *fails* for the conservative graph, so it can detect an overstated graph |
| `test_optimistic_lp_below_conservative_lp` | certified optimistic LB is at most the conservative LP on `problem()`, `contested_problem()` and contested with an energy target; strictly below on contested |
| `test_optimistic_lp_below_continuous_bruteforce_lp` | optimistic LP is at most the enumerated continuous **LP** with exact instant rows (rows at midpoints between consecutive window endpoints) on contested, problem and 4 random instances |
| `test_bound_is_tight_and_catches_an_overstated_landing_energy` | **discriminating test** (added in review): on `tight_problem()` the continuous LP (100004.0001) exceeds the bound (100004.0) by only 1e-4. The `OverstatedLanding` subclass, which overstates `E_opt` by 0.01 kWh, must violate LB <= continuous LP, and it does. The pricing-level relaxation check above lets this mutant through on contested, because its per-route slack is 0.1-0.7 |
| `test_contested_continuous_schedule_is_cheaper_than_conservative` | fixture sanity: in continuous time both buses share plug A (2 x 12.5 min within 30 min); conservative LP > continuous LP >= optimistic LP |
| `CostTieTests` | tie fixture (capacitated A vs PARX at equal tariffs): the optimistic pricer rebuilds the capacity-free action; the base conservative pricer's crash is recorded as `expectedFailure` (Section 10.1) |
| `BoundReportTests` | report fields and split arithmetic; uncertified fallback to the best Lagrangian bound; a tolerance stop at smoothed duals is not accepted as a certificate on either side, while the same stop after exact pricing is; compatibility check of the conservative summary (target, fleet, plugs, input hashes by file name, physics) |
| `ConservativeBitIdentityTests` | `git show 40c531a1` versions of the runner and pricer and the current ones give byte-identical `columns.jsonl`, `selected_routes.json`, iterations, dive log and summary (minus timings) on contested, with smoothing, dive and MIP |

Run:

```bash
python3 -m pytest -q tests/test_optimistic_event_pricer.py tests/test_capacity_event_pricer.py
```

Local CLI smoke on real data structures: the first 8 trips of `data/Practice_2bus.csv` with
`data/hourly_prices.csv`, `--run-conservative`, target 0, fleet 4.

* Both CGs certified: optimistic LB 100000.0, conservative LP 100002.5, pool MIP 100002.5.
* Split: discretization part 2.5, integer part 0.
* The same report came out of `--conservative-summary`.
* A mismatched `--fleet-cap` is refused before the optimistic CG starts.
* On the first 16 trips the optimistic graph has 584k packed arcs and 417k alternatives, and it
  certifies in under 100 s locally.

## 10. Limitations

* **Model scope.** The bound is for model C: one contiguous window per station visit and no
  station->station chains. It is not for split charging inside one dwell. Relaxing that would need
  cost equal to the cheapest `E_opt` energy-minutes in the dwell (fractional knapsack) and a
  different occupancy argument.
* **Prices.** Nonnegative and hourly piecewise constant. Negative prices raise `ValueError`.
* **Grid.** `battery_kwh` must be a multiple of `soc_step` (240 / 2.5 in the campaign). Otherwise the
  top level is below `g`, and the full start-of-day SOC cannot be represented. This raises
  `ValueError` before any arcs are built.
* **Start fee.** As in the conservative modules, `CHARGE_START_COST` is read at import. The runner
  imports `run_capacity_terminal_cg` first so that `--start-fee` applies.
* **Slack of the relaxation.**
  * Ceil rounding accumulates along direct arcs.
  * Each charge undercounts by up to `(sigma_j - grid[L'-1]) + (a_hat - a)`.
  * Each window loses up to about one plug minute at each end (strict midpoint).
  * Terminal charges are the loosest part. A visit that ends in level `P` buys only
    `grid[P-1] - a_hat` but is credited `grid[P] - out`, which is up to one grid step of free return
    energy per route. A tighter valid variant would credit `a_hat + E - out` for a continuous `E`.
    The LP can mix the two neighbouring full-step options, but the occupancy then has to be
    dominated by a convex combination of windows rather than by a single window, so Lemma 1 would
    need re-proving. Not implemented.
  * The discretization part therefore also contains the relaxation's own slack. On the 2.5 kWh
    fixture grid (soc_step 2.5) the pricing-level slack observed in the tests is about 0.1-0.7
    cost units per route; the conservative graph's excess over the continuous rc is about
    0.15-0.95 at soc_step 2.5 and 2-8 at soc_step 30.
* **Numerics.**
  * Window candidates are evaluated at `m + 0.5` inside the excluded `TOL = 1e-9` band, so the
    computed minimum can exceed the exact infimum by at most `TOL * price * charge_kw / 60`, about
    1e-9.
  * Levels use a 1e-9 kWh tolerance.
  * The LP bound is subject to the usual floating-point LP tolerances. Use the weighted bound, not
    `rmp_objective`.
* **Not a solution method.** Optimistic columns are never physical schedules and never enter a MIP.
  This is a bound only. A DDD loop that refines the grid where the optimistic and conservative
  graphs disagree (de Vos lines 1579-1582) is future work.
* **Memory.** `--run-conservative` builds the two graphs one after the other in one process (the
  conservative one is deleted first). With an existing conservative summary, only one graph is
  built.
* **Iterations.** The optimistic CG starts from scratch (seeds are conservative records and are not
  reused). Expect a similar number of iterations to the conservative CG, possibly fewer because
  plug rows bind less.

### 10.1 Base-code bug found while piloting (conservative pricer, not changed here)

`CapacityTerminalNetwork._finalize_source` (capacity_event_pricer.py, base `40c531a1`) retains a
capacitated alternative only if `c < floor - 1e-12`. Suppose a capacitated charge ties a
capacity-free option for the same (source, target):

* the packed arc can store the capacitated action, because the action-JSON tie-break prefers
  `'7880C_0' < 'PARX_1'`;
* the arc has no capacity unit, so it is never re-costed;
* `_edge_action` still rebuilds the capacitated window.

When a plug dual hits that window, `capacity_terminal_batch` raises
`RuntimeError: capacity pricing cost mismatch`. The arc cost itself, the floor, is correct.

This was reproduced with the unmodified base code on the first 16 trips of `Practice_2bus.csv`
under a time-only tariff, target 150, fleet 3, with a single dual on `(7880C, 601)`. Ties are
systematic whenever a capacitated station and PARX share a tariff (time-only tariff files).

One-line fix: `keep = [... if cap and c <= floor + 1e-12]`. `_action_for` already gives ties to
the floor (`not seg[j] < floor - 1e-12`). The subclass here applies that fix.
`tests/test_optimistic_event_pricer.py::CostTieTests::test_base_conservative_pricer_tie_bug` is an
`expectedFailure` that documents the bug. Remove the decorator when the base is fixed.

### 10.2 Base-code certificate gap with smoothing (runner, not changed here)

Found in review. In `run_capacity_terminal_cg.cg_loop` (40c531a1, lines 194-247), the smoothed
branch prices only the Wentges point. It falls back to the true duals only when no smoothed column
has true `rc < -rc_eps`. If the surviving columns are all already in the RMP, the `not added`
branch can certify `pricing_certified_within_tolerance` with `min_rc` taken from that smoothed
batch. The true duals were never priced. In that case `weighted_full_graph_capacity_lp_lower_bound`
and the claim "LP certified" are not proven, for the conservative runs as well. This needs LP
reduced costs a hair below `-1e-6` (Gurobi tolerance), so it should be rare.

* The fix belongs in the runner. In the `not added` branch, when the batch did not come from the
  true duals, price the true duals before certifying.
* It is left to the lead because sibling branches rewrite this section.
* `run_optimistic_bound.bound_report` already refuses such stops (Section 5).
