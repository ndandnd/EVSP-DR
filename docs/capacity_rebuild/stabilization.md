# Automatic dual stabilization and partial pricing for the capacity CG

Branch `codex/cap-stabilization-20261002` (base `40c531a1`). Module: `src/stabilization.py`.
Driver hook: `src/run_capacity_terminal_cg.py`. Tests: `tests/test_stabilization.py`.

## What

1. **Self-adjusting Wentges smoothing** (`--smoothing auto`). This follows Pessoa, Sadykov, Uchoa
   and Vanderbeck (IJOC 2018). Each CG iteration prices a separation point
   `pi_sep = alpha_t * pi_in + (1 - alpha_t) * pi_out`. Here `pi_in` is the stability centre: the
   dual point with the best exact Lagrangian bound found so far. `pi_out` is the dual of the
   current restricted LP.
   - `alpha_0 = 0.5`.
   - After each iteration, `alpha` changes according to the sign of `g_sep . (pi_out - pi_in)`:
     - Positive (angle under 90 degrees): `alpha <- max(0, alpha - 0.1)`.
     - Otherwise: `alpha <- alpha + 0.1 (1 - alpha)`.
   - On a mis-pricing (none of the smoothed columns has a negative true reduced cost), the paper's
     mis-pricing schedule applies. The k-th pricing call of the sequence uses
     `alpha~_k = [1 - k (1 - alpha_t)]^+` with `pi_in` held fixed, so after `ceil(1/(1-alpha_t))`
     calls the true duals are priced.
   - Deadline guard (not in the paper): once the CG deadline (`--cg-seconds`) has passed, a
     mis-pricing sequence skips the rest of the alpha~ walk and prices the true duals on its next
     call. Without it, a sequence at `alpha_t` close to 1 (`f_incr` approaches 1 asymptotically)
     could overrun the budget by `ceil(1/(1-alpha_t))` pricing calls, i.e. minutes at 1.5-4 s per
     call. The iteration still ends on an exact pass; the history records
     `smoothing_deadline_exact`.
2. **Directional smoothing** (`--directional-smoothing`, only with `auto`). This is Pessoa et al.
   Table 2. The in-out direction is rotated toward the ascent direction `g_in`, the supergradient at
   the centre, with weight `beta = cos(angle(g_in, pi_out - pi_in))`. The step length is the Wentges
   one, and the result is projected onto the sign-feasible orthant. It is switched off for the rest
   of a mis-pricing sequence.
3. **Partial pricing** (`--partial-pricing [N|auto]`). Each iteration adds at most `N` new columns,
   taken from the rc-sorted pricing batch, most negative first. Duplicates do not count. A bare flag
   or `auto` sets `N` = the minimum finite plug count; with `DEFAULT_PLUGS` that is 1. The pricing
   problem (the shortest path and the batch extraction) is unchanged and exact; only the number of
   columns *added* changes. Strictly, this is a cap on the columns added per iteration. It is not
   partial pricing in the usual CG sense (pricing only some subproblems, or stopping the pricing
   algorithm early), and it does not reduce the time per pricing call. On the toy fixtures, the
   bare-flag default (`N = 1`) is the slowest arm (see the table below), so pilots should state
   `N` explicitly.
4. **Refactor.** The fixed-alpha Wentges code (`mix`, `lagrangian`, `true_rc`, centre update and
   exact fallback) moved from the driver into `Stabilizer._price_fixed`. It is unchanged for numeric
   `alpha`, including `0` (off). A frozen copy of the pre-refactor driver,
   `tests/legacy_capacity_cg_40c531a1.py`, is the reference for a bit-identity test.

## Why

The k5 route-21 pilots (array 846172) certify capacity LPs in 5-35 min, at 1.5-4 s per pricing call
with plug duals. The fixed-alpha smoothing from `ddaef72b` needs a hand-tuned alpha. Pessoa et al.
show that the automatic schedule reproduces instance-wise tuned alpha on most of their test
applications. The plug rows make the master highly degenerate: many 1-minute rows with
alternative dual optima, and plugs = 1 at four stations. Degeneracy causes dual oscillation, which is
the textbook target of in-out smoothing. Partial pricing addresses a separate effect. With one plug,
the negative columns of one batch often compete for the same plug minutes, so adding all 30 mostly
adds columns that the next LP rejects. Capping the additions keeps the restricted master small.

## Literature mapping

Line numbers refer to the local full texts under `outputs/literature_walkthrough_20260924/`.

| Idea | Source anchor | Implemented as |
|---|---|---|
| Subgradient of the Lagrangian from the oracle solution, `g = a - A z_pi` | Pessoa v4 `guide_parts/integer/pessoa_stabilization_preprint_v4.txt` l.270-272, Obs. 1(iii.c), eq. (21) | `Stabilizer.subgradient` (derivation below) |
| Wentges rule `pi~ = alpha pi_hat + (1 - alpha) pi_t`; incumbent centre updated when L improves | Pessoa v4 l.342-354, eq. (24) | `Stabilizer.mix`; centre = best-bound point (`improved` in `_price_auto`) |
| Mis-separation convergence; global convergence of Wentges | Pessoa v4 l.428-447 (Prop. 1), l.503-508 (Cor. 1) | Exactness argument below |
| Finite convergence for any alpha-schedule in [0, 1) | Pessoa v4 l.530-537 (Prop. 2) | Exactness argument below |
| Mis-pricing schedule `alpha~ = [1 - k (1 - alpha)]^+` | Pessoa v4 l.560-589, Table 1 left | `misprice_alpha`, loop in `_price_auto` |
| Auto alpha from the angle between `g_sep` and `pi_out - pi_in`; `f_incr`, `f_decr` | Pessoa v4 l.583-606 (Table 1 right, Section 4 text) | `alpha_update`, `f_incr`, `f_decr` |
| `alpha_0 = 0.5` for the auto schedule | Pessoa v4 l.1068 | `ALPHA0_AUTO` |
| Directional smoothing (Table 2), `beta = cos gamma`, switched off during mis-pricing | Pessoa v4 l.660-696 | `Stabilizer.directional_point` |
| Directional smoothing *not* recommended for vehicle routing | Pessoa v4 l.1226-1229 | Off by default; separate flag |
| Smoothed (denser) duals can make pricing harder | Pessoa v4 l.363-366, l.1121-1122 | Limitation (union of plug-dual minutes) |
| Fixed-alpha decreasing schedule in EVSP CG (alpha 0.9, minus 0.1 on failure) | Parmentier et al. `guide_parts/cg/fulltexts/parmentier_v2.txt` l.814-817 | Context; `auto` generalises it |
| Degeneracy remedy in GERAD EVSP CG: Charnes constraint perturbation | Ricard et al. `ricard2025/paper.txt` l.714-735 | Not implemented (different remedy, see limitations) |
| Partial pricing ("Klein & Schiffer style": stop after N negative columns) | Requested by the lead. **Source not available locally; anchor unverified.** | `add_columns(limit=N)`; `resolve_partial_pricing` |

### Sign of the alpha update: discrepancy in the preprint

The two places in the preprint that state the rule disagree:

- Table 1 right, Step 4 (l.586-587): "If `g_sep (pi_out - pi_in) > 0`, `alpha <- f_incr`".
- Section 4 text (l.597-600) and Figure 4 left: decrease alpha when the angle between `g_sep` and
  `pi_out - pi_in` is under 90 degrees, because a larger step from the in-point would increase the
  bound further.

We follow the text. A mis-pricing settles the question. In a mis-pricing, the smoothed column `z`
has no negative reduced cost at `pi_out`. So its affine piece `l_z` satisfies

    l_z(pi_out) >= eta_out >= L(pi_sep) = l_z(pi_sep),

which gives `g_sep . (pi_out - pi_sep) >= 0`. Since `pi_out - pi_sep = alpha (pi_out - pi_in)`, the
inner product is non-negative. A mis-pricing means alpha was too large, so the rule must *decrease*
alpha when the product is positive. The test
`test_auto_smoothing_adapts_alpha_on_contested_instances` checks this on every mis-pricing
iteration.

We take `g_sep` at the `alpha_t` separation point, the first call of the iteration, not at the end
of a mis-pricing sequence. That is the point whose position along the segment is being judged
(Figure 4 left). If the sequence ends at `pi_out`, the sign of the end-point subgradient tells us
nothing about alpha.

## Subgradient for this master

Rows and Gurobi duals: trip `t` (`>= 1`, `alpha_t >= 0`), energy (`>= E`, `beta >= 0`), fleet
(`<= K`, `gamma <= 0`), plug row `k` (`<= P_k`, `lambda_k = -Pi_k >= 0`). The reduced cost is
`rc(z) = c_z - sum_{t in z} alpha_t - beta e_z - gamma + sum_k lambda_k occ_zk`. Because
`sum x <= K` and pricing is exact over all routes,

    L(pi) = sum_t alpha_t + beta E + gamma K - sum_k lambda_k P_k + K min(0, min_z rc(z))

is a valid lower bound on the full capacity LP for every sign-feasible `pi`. This is the existing
`lagrangian()`, unchanged. Its minimiser is `x = K e_{z*}` if `rc(z*) < 0` and `x = 0` otherwise.
Differentiating the active affine piece gives:

| component | `rc(z*) < 0` | `rc(z*) >= 0` |
|---|---|---|
| `alpha_t` | `1 - K [t in z*]` | `1` |
| `beta` | `E - K e_{z*}` | `E` |
| `gamma` | `K - K = 0` | `K` |
| `lambda_k` | `K occ_{z*k} - P_k` | `-P_k` |

Plug components are restricted to the generated plug rows, which form the current master's dual
space. Rows not yet generated have `lambda = 0` in both `pi_in` and `pi_out`, so they do not change
`g . (pi_out - pi_in)`.

`test_subgradient_is_supergradient_of_exact_lagrangian` checks
`L(pi') <= L(pi) + g(pi) . (pi' - pi)` with `L` evaluated by the exact capacity pricer at random
dual points, on `problem()` and on `contested_problem()`. The hand-computed example
(`AlphaRuleTests`) has `K = 2`, `E = 100`, and a column covering trip 0 with `e = 50` kWh that
charges at A on `[10, 12)`. It gives `g = (-1, 1 | 0 | 0 | A10: 1, A11: 1, A12: -1)`. Two direction
vectors give `g . d = -1` (so `alpha` goes 0.5 -> 0.55) and `g . d = +1` (so `alpha` goes 0.5 -> 0.4).

## Exactness and validity

- **Certificates come only from a true-dual pass.**
  - `Stabilizer.price` returns `exact = True` only when its last pricing call used the LP's own dual
    tuple `true` (the same object; `alpha~ = 0` is not recomputed as a mix).
  - Smoothed batches are re-scored with the true reduced cost and filtered at `rc < -rc_eps`.
  - The `auto` loop ends either with a true-negative column or after the true pass.
  - The driver's stop rule now also requires `exact_pass` (`certified = ... and exact_pass`). This
    is a no-op for the legacy modes, where an empty batch always comes from the true pass.
  - `weighted_full_graph_capacity_lp_lower_bound` uses the `min_reduced_cost` of that exact pass.
- **Duplicate-only smoothed pass (an exactness fix that also applies to numeric alpha).** Before
  this change, a smoothed pass could return negative columns that all already existed in the master
  (Gurobi tolerance noise). The driver then reached the "tolerance certificate" branch without ever
  pricing the true duals. Now, when `added == 0` and the pass was not exact, the next iteration is
  forced to price the true duals (`forced_exact_pass` in the history) before any certificate. This
  changes behaviour only in that previously unsound case. Test:
  `test_duplicate_only_smoothed_pass_forces_exact_pass`.
- **Deadline guard.** Past the deadline, the guard only replaces the remaining smoothed calls of a
  mis-pricing sequence by the true-dual call that would have ended it anyway, so the exact-pass
  guarantee and the certificate are unchanged. Test:
  `test_deadline_ends_mispricing_sequence_on_true_duals`.
- **Convergence.** Every alpha in the schedule lies in `[0, 1)` (`f_incr` never reaches 1), and the
  mis-pricing schedule reaches `alpha~ = 0` in at most `ceil(1/(1-alpha_t))` calls. Pessoa Prop. 2
  (l.530-537) therefore gives finite convergence. Directional smoothing is switched off inside a
  mis-pricing sequence, so it inherits the same bound.
- **Partial pricing.** The shortest path is exact. The batch is sorted, and `batch[0]` is the global
  minimum reduced cost, so termination (`min_rc >= -rc_eps`) and the certificate are unchanged.
  Adding fewer columns cannot make the CG stop early, because it stops only when no negative column
  exists. Duplicates do not count toward `N`, so `added == 0` still means "no new column in the
  whole batch".
- **Bit-identity.** With `--smoothing 0` (off) or numeric `alpha`, and with the new flags absent,
  `test_off_and_fixed_alpha_bit_identical_to_40c531a1` compares the refactored driver with the
  frozen pre-refactor copy. It covers `contested_problem`, `problem()` with target 150 kWh, and a
  4-bus staggered fixture, at alpha 0 and 0.5, plus the dive on `contested`. It compares:
  - `columns.jsonl` byte for byte;
  - `iterations.json`, `summary.json`, `dive.json` and `selected_routes.json`, field by field
    (wall-clock fields excluded);
  - the returned summaries.

  The adversarial review repeated this check against the driver taken straight from git
  (`git show 40c531a1:src/run_capacity_terminal_cg.py`), not the frozen copy. It used 9 further
  configurations, all identical: staggered fixtures with 6 buses (targets 0 and 300 kWh) and 8 buses,
  alpha in {0, 0.3, 0.8}, each with the dive.
- **Bound validity.** `L(pi)` is a valid lower bound at any sign-feasible point, including smoothed
  and directional ones. `mix` keeps the signs, and `project` restores them after the directional
  rotation. `test_auto_smoothing_reaches_same_certified_lp` asserts that every recorded
  `lagrangian_bound` is at most the certified LP value and never decreases. The
  `DirectionalSmoothingTests` recompute Table 2 by hand. One of their cases has `beta = 0.7`, so a
  swap of `pi_g` and `pi_out` in Step 3 is detected; another checks that a positive fleet dual is
  clipped to 0. `test_smoothed_success_is_not_reported_exact` checks that a smoothed pass that finds
  a column is reported as non-exact and returns the true reduced cost. The duplicate-only rule
  depends on that flag.
- **Heuristic labels.** The alpha and beta schedules are heuristic search controls (Pessoa l.601:
  "The functions that we use for increasing and decreasing alpha are heuristic"). They decide only
  where columns are searched for, never what is certified.

## Flags

| flag | default | effect |
|---|---|---|
| `--smoothing auto` | `0` (off) | Pessoa automatic Wentges smoothing with the mis-pricing schedule |
| `--smoothing <alpha>` | | Legacy fixed alpha in `[0, 1)`, unchanged (single smoothed pass, immediate exact fallback) |
| `--directional-smoothing` | off | Table 2 directional smoothing; requires `--smoothing auto` |
| `--partial-pricing [N\|auto]` | off | Add at most N new columns per iteration; bare flag or `auto` = minimum finite plug count |

`run(...)` gains the keyword arguments `partial_pricing=None` and `directional=False`. The
`smoothing` argument also accepts `'auto'`. `run(directional=True)` with a numeric `smoothing`
raises `ValueError`, matching the CLI check.

New history fields in `iterations.json`:

- With `auto`: `smoothing_alpha` (the `alpha_t` used), `smoothing_alpha_next`, `smoothing_passes`
  (pricing calls this iteration), `smoothing_exact_pass`, `smoothing_subgradient_inner`,
  `smoothing_first_point_exact`, `smoothing_deadline_exact` (only when the deadline guard fired),
  and `directional_beta` (directional only).
- With partial pricing: `columns_added`.
- `forced_exact_pass` when the duplicate-only rule fires.

`summary.json` gains `stabilization_settings` when either new flag is used.

## Local evidence (toy instances only)

All variants certify the same LP as no smoothing on every test fixture. On the staggered fixtures
(4, 6 and 8 buses, three stations with 1, 1 and 2 plugs), iteration counts are mixed:

| buses | off | fixed 0.5 | auto | auto + directional | partial N=1 | partial N=3 |
|---|---|---|---|---|---|---|
| 4 | 15 | 15 | 15 (19 calls) | 19 | 36 | 15 |
| 6 | 32 | 34 | 28 (30 calls) | 28 | 85 | 34 |
| 8 | 18 | 36 | 40 (43 calls) | 28 | 77 | 49 |

These fixtures have under 100 plug rows and sub-second pricing, so they say nothing about speed on
k5. They show that the mechanics work: alpha moves, mis-pricing sequences occur, and certificates
come from exact passes. They also show that `N = 1` partial pricing multiplies pricing calls. That
trade-off only pays when LP re-solves dominate pricing, which is not the case at 1.5-4 s per pricing
call. Decide on the cluster.

## Cluster pilot (do not launch from here)

Use the same seven k5 route-21 cells and inputs as array 842902/846172
(`/home/nc437/ladder-lite/capacity_packed_20261001`). Run a 2 x 3 grid, smoothing {0, auto} x
partial pricing {off, 1, 5}, from the singleton start. Example for one cell:

    python3 src/run_capacity_terminal_cg.py \
      --data-dir "$DATA" --csv "$CSV" --prices "$TARIFF" \
      --out "$ROOT/stab_auto_pp5/$CELL" \
      --cg-seconds 14400 --mip-seconds 3600 --fleet-cap 5 \
      --smoothing auto --partial-pricing 5

Add `--directional-smoothing` as a seventh arm only if `auto` helps. Pessoa et al. advise against it
for routing (l.1226-1229).

Metrics to compare, all of them in `iterations.json`:

- time to `pricing_certified`;
- the number of pricing calls (the sum of `smoothing_passes`);
- the number of columns;
- the trajectory of `lagrangian_bound` against `rmp_objective`.

The certified LP values must agree to 1e-5 relative across arms. Any disagreement is a bug.

## Limitations

- **Mixed units.** Euclidean angles and norms mix trip duals (~1e5, because `BUS_COST_KX = 100000`),
  kWh-scaled `beta` and per-minute `lambda`. The trip components dominate the inner product, as in
  the unscaled scheme of the paper. Directional smoothing is especially sensitive to this, which is
  one reason it is off by default.
- **Big-M phase.** While the big-M slacks are re-admitted (after new plug rows make the LP
  infeasible), duals reach ~1e8. The alpha update then sees huge inner products and usually raises
  alpha early. This affects speed only.
- **Denser plug duals.** Smoothed plug duals are the union of the centre's and the LP's active
  minutes, so the capacity re-costing touches more window keys per call (Pessoa l.363-366).
- **Partial pricing.** `N` counts columns and ignores which plug minutes they occupy. A smarter rule
  would skip columns that share a saturated minute. The "Klein & Schiffer" attribution could not be
  checked against a local full text.
- **No penalty-function stabilization.** Pessoa Section 6 (piecewise-linear penalties) and Ricard's
  Charnes perturbation (l.714-735) are not implemented. Both change the master, so they need a
  separate exactness treatment (the perturbation must be removed before certifying).
- **Dive bound field.** `lagrangian_bound` values recorded during dive iterations, which have
  blocked surcharges and LB-fixed columns, are a pre-existing quantity and not a certificate. They
  are kept unchanged for bit-identity. The dive always uses `smoothing = 0`.
