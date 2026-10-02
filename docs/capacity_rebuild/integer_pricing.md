# Integer-aware column generation for the plug-capacity master (`--integer-pricing-seconds`)

Branch `codex/cap-ipcolgen-20261002` (base `40c531a1`). Module `src/integer_pricing.py`; driver hook in
`src/run_capacity_terminal_cg.py`; tests in `tests/test_integer_pricing.py`.

**Status: heuristic.** This feature only looks for integer solutions. It never changes the capacity-LP
certificate, the lower bound or the certified column pool hash recorded by CG.

## 1. What problem it addresses

On the real k5 cells (route-21, 62 trips, 5 buses, single-plug stations), CG certifies the
capacity LP. The price-and-branch step that follows (the two-stage pool MIP over the certified
columns) is weak:

* in two cells the pool MIP is **INFEASIBLE**: no 5-bus selection in the pool is plug-feasible. The
  LP reaches its value by splitting plugs fractionally between routes, and the routes needed for an
  integer timetable have no negative reduced cost at the final duals, so CG never generates them;
* in one cell the pool MIP is **6.8 % above the LP**.

Sadykov et al. describe the same failure of restricted-master heuristics ("the resulting restricted
master integer problem may be infeasible in many cases ... an ad-hoc recourse can be designed to
'repair' infeasibility", `sadykov_diving_preprint.txt` l.296-305). de Vos et al. use the same price-and-branch plus
diving design and attribute about a third of their final gap to the integer heuristic (`de_vos_vor.txt`
l.176-185, Table 10 discussion l.1466-1471).

The GERAD/de Vos dive (`--dive-seconds`, commit `1c655033`) already re-prices around fixed columns.
It fixes greedily and never revises a fixing, so a single bad fix can leave the remaining LP with no
plug-feasible completion. This feature adds the missing component, **pricing aimed at an integer
incumbent**: an IPColGen-style large-neighbourhood search that generates columns to repair or
improve a concrete integer selection.

## 2. Algorithm (what runs)

The master after CG is

```
min  Σ_r c_r x_r
s.t. Σ_{r∋t} x_r ≥ 1                 trips          (covering, I_c)
     Σ_r e_r x_r ≥ target             return energy  (covering, RHS target)
     Σ_r x_r ≤ fleet_cap              identical buses (the paper's implicit set L, |K| = fleet_cap, |Q| = 1)
     Σ_r occ_r(s,m) x_r ≤ plugs[s]    plug minutes   (packing, RHS plugs[s])
```

The hook runs after CG and after the optional dive, and before the final two-stage pool MIP.
Within its time budget it does the following.

1. **Incumbent.** Candidates are the dive's integral solution, if there is one, and an *elastic*
   pool MIP. The elastic MIP prices every uncovered trip, overbooked plug-minute unit and `g` kWh of
   energy shortfall at `1e7`, so it always returns a selection. The incumbent is the best candidate
   by lexicographic order (violation, cost). An infeasible incumbent is Zhao et al.'s
   "current, not necessarily feasible, integer solution" (M&R l.400-404).
2. **Destroy** (neighbourhood schedule, smallest first):
   * if the incumbent uses fewer than `fleet_cap` buses: D = ∅ first. All incumbent routes are kept
     and routes are priced for the trips that are still uncovered (S = fleet_cap − |J_IP|). This
     also covers an empty incumbent (Ĵ = ∅);
   * each single route |D| = 1 (**route replacement**). Routes on overbooked minutes come first,
     then routes in order of decreasing cost. With 5 buses, |D| = 1 equals the paper's default 20 %
     destroy rate (l.1432-1437);
   * pairs, ranked by shared overbooked minutes and then shared capacitated stations (at most
     `max_per_size`);
   * random sets of size 3 … n−1, sampled without enumerating all C(n, k);
   * D = whole incumbent, i.e. Ĵ = ∅. This is the paper's local-optimum test (l.773-784).

   D is enlarged greedily until the partial solution Ĵ = J_IP \ D overbooks no plug minute.
   Otherwise no repair could satisfy the hard plug rows.
3. **Repair pricing** ([REP-CG_ql], M&R l.1193), with S = fleet_cap − |Ĵ| slots. The pricer is
   unchanged. It is the exact `CapacityTerminalNetwork.capacity_terminal_batch`, called with
   modified duals:

   | master row | modified dual passed to the pricer |
   |---|---|
   | trip t | γ·ū_t, + β_t if Ĵ leaves t uncovered (Î_c0) |
   | plug minute k, Ĵ saturates it (Î_p1) | M = 1e7 (static, Theorem 1) |
   | plug minute k, free (Î_p0) | γ·λ̄_k + β_k (β_k created when a repair column first touches k) |
   | return energy | γ·β̄ + β_E (β_E only while Ĵ is short of the target) |
   | fleet | γ·μ̄ |

   **β caps** (review fix, `BETA_SHARE = 0.5`). While Ĵ saturates at least one minute, each trip β is
   capped at 0.5·M / T and β_E at 0.5·M / (T·g), where T is the number of uncovered trips plus one if
   there is an energy gap. A single route covers each uncovered trip at most once and returns at most
   g kWh, so the trip and energy β it can collect is at most 0.5·M. That is less than the M charged
   for one saturated minute, so these β can never pay for a saturated minute. Every plug-minute β is
   capped at 0.5·M. A heavily penalised free minute can still make some saturated-free routes
   expensive, so the explicit Theorem-1 filter below remains the actual guarantee.

   Each round does the following:
   * The pricer is called with these duals.
   * Every returned column that uses no saturated minute is kept. Theorem 1, l.1056-1067: other
     columns "must not be generated", and they are also discarded explicitly, not only penalised.
   * Kept columns are added to the RMP (driver `add`) and to the repair pool.
   * The RMP-LP is re-solved for fresh duals (Alg. 2 l.13). The re-solve uses the same lazy plug-row
     loop as the driver.
   * The **Theorem-2 average-column inequalities** (l.1073-1183) are evaluated on the round columns
     (the best admissible column of each round). With N round columns and S slots, the columns must:
     * cover each uncovered trip at least N/S times in total;
     * use each free plug minute at most residual·N/S times;
     * bring at least energy_gap·N/S kWh.

     Each violated β is multiplied by α = 3 and each satisfied β is divided by 3 (§4.2, l.1466-1474).
   * Pricing for the neighbourhood stops when no inequality is violated (Alg. 2 lines 15-16), or
     after `rounds·S` calls. The `rounds·S` limit (default 3·S) is the paper's worked example: S
     columns per pass, repeated 3 times (Appendix A, l.1838-1843).
4. **Repair problem** ([REP], l.742). The pool MIP is solved with:
   * Ĵ fixed to 1;
   * every column that would break Theorem 1 given Ĵ's residual plugs fixed to 0;
   * elastic slacks;
   * the incumbent as MIP start;
   * a cap of `rep_seconds`.
5. **Accept** a REP solution if it is lexicographically better in (violation, cost) (l.766-769).
   The schedule then restarts from the new incumbent (Alg. 2 lines 20-24). The search **stops**
   when the schedule, including Ĵ = ∅, finishes without an improvement (local optimum, l.773-784),
   or when the budget runs out.
6. **Hand-off.** If the final incumbent is plug-feasible, it replaces `dive_start` as the MIP start
   of the driver's two-stage pool MIP. That MIP runs over the enlarged pool (CG, dive and repair
   columns) with every touchable plug row.

   Its result is at least as good as the incumbent lexicographically in (buses, charging cost),
   provided Gurobi accepts the start. Stage one starts from the incumbent. Unless it finds strictly
   fewer buses, it keeps the incumbent, and stage two starts from stage one's solution. If stage one
   does find fewer buses, the charging cost may be higher than the incumbent's, but the selection is
   still better lexicographically.

## 3. Literature mapping: what follows the paper and what is adapted

Main source: Maher & Rönnberg, *Math. Prog. Comp.* 2023, local text
`outputs/literature_walkthrough_20260924/guide_parts/integer/maher_ronnberg_2023.txt`. Line numbers below refer to that file.

| idea | anchor | here | faithful / adapted |
|---|---|---|---|
| LNS destroy and repair around an integer incumbent | Alg. 1 l.696-708; §3.1 l.715-772 | `IntegerPricer.run` | faithful |
| GIP-CG: remove one column and add one tailored column to a not-necessarily-feasible solution | §2.2 l.400-404, Prop. 1 l.454 | singleton destroy sweep (route replacement); elastic start | faithful to the setting. **Adapted**: the paper picks D at random; we sweep every route deterministically first |
| Partial-solution row sets Î_c0, Î_c1, Î_p0, Î_p1 | l.880-927 | `uncovered`, `saturated`, residual plugs | **adapted**: plug rows have RHS `plugs[s]`, not 1, so "filled" means residual ≤ 0, and Theorem 2 uses residual·N/S. The energy row is a covering row with RHS `target`. The fleet row is ≤, not =, so the slot count is S = fleet_cap − |Ĵ| (Remark 1, l.817-821) |
| Theorem 1 static property: no unit on Î_p1; Î_c1 needs no restriction | l.1056-1067 | M = 1e7 on saturated minutes, explicit discard of violating columns, REP fixes them to 0 | faithful. Covered trips are not penalised, as the paper says for covering rows |
| Theorem 2 dynamic penalties and the α = 3 update | l.1073-1183, §4.2 l.1466-1474 | `repair_pricing` | faithful in form. **Adapted**: β is kept only for plug minutes some repair column has touched (lazy sparsity, so pricing re-costs only the touched windows). This differs from the paper in two ways. In round 0, the paper puts β_i0 = β0 on *every* free packing row (l.1468), whereas here free minutes start at 0. After that, minutes no column touches satisfy the inequality trivially, so the paper would only decay their β by α per round |
| Static M dominates the dynamic penalties | Theorem 1 discussion l.1063-1066 ("a large static penalty M to force a_i = 0") | β caps (§2.3), `BETA_SHARE` | **adapted**: the paper assumes M is large enough. With α = 3 over up to 3·S rounds, an uncapped trip β can reach 3^(3S−1)·β0 and outbid M = 1e7 for S ≥ 3. M is not raised per call, because the pricer adds plug surcharges in per-station prefix sums and asserts each rc to 2e-5 (`capacity_terminal_batch`). The dynamic side is capped instead |
| Repair-pricing calls per neighbourhood | Appendix A l.1838-1843 (S columns per pass, 3 passes); Alg. 2 l.8-18 | `rounds·S`, default rounds = 3 | faithful to the worked example |
| [REP-CG_ql] objective: γ-weighted LP duals + static M + dynamic β | l.1193-1222 | modified duals table above | faithful; pricing constraints are unchanged, as in the paper (l.1331-1333) |
| (γ, β0) recommended pairs (0.25, 0.1) and (0.9, 0.5) | l.1677 | defaults γ = 0.9, β0 = 0.5 | **adapted**: β0 is *relative*. Trip β starts at β0 × the mean positive trip dual, plug β at β0 × max(max λ̄, charge_kw/60 × max tariff), energy β at β0 × max(β̄, max tariff). Our duals are about 1e5 per route |
| Add each repair column to RMP-LP and REP; re-solve RMP-LP | Alg. 2 l.12-13 | `add_column`, `resolve_lp` | faithful (the whole priced batch is added, not only one column) |
| Stop repair pricing when no penalty must grow | Alg. 2 l.15-16 | `theorem2_satisfied` | interpretation: the multiplicative rule updates every β each round, so "no dynamic penalty is updated" is read as "no Theorem-2 inequality violated" |
| Free-slot neighbourhood D = ∅ when \|J_IP\| < fleet_cap | n/a (the paper assumes a full feasible J_IP) | first entry of `neighbourhoods` | **adaptation**: an elastic incumbent often leaves trips uncovered instead of using another bus or overbooking |
| [REP] over repair columns J^R only | l.742-760 | `--integer-pricing-rep-columns repair` | faithful option |
| [REP] over J^R ∪ the Theorem-1-admissible pool | n/a | default `pool` | **adaptation**: a superset of the paper's REP, so its optimum is never worse. Our pool is in memory, and this is the "neighbourhood" sub-MIP of Sadykov et al. l.302-307 |
| Elastic REP with lexicographic acceptance | n/a (paper assumes a feasible J_IP) | `PoolMIP` slacks, `_better` | **adaptation** for infeasible pools (the task's "repair pricing for infeasible fixings") |
| Run once duals are stable (tailing off) and a primal solution exists | l.1350-1367 | runs after CG terminates (certified or time-limited) | **adapted**: there is no B&P tree. We run once, after CG and the dive. The elastic start replaces the "primal feasible solution available" condition |
| maxIter = 10, maxNoImprove = 3; sub-MIP node limits | l.1461-1464, l.1369-1381 | wall-clock budget, `rep_seconds` per REP | **adapted**: time-based |

Related literature (context only; no code changes from these):

* de Vos, van Lieshout & Dollevoet (TS 2024), `de_vos_vor.txt`. Price-and-branch and diving for the
  E-VSP with capacitated chargers (l.176-185). The saturated-minute block is the same device as their
  saturated-block removal and our dive's `blocked` dict. They report the split of the gap between
  discretisation and the integer heuristic (l.1466-1471).
* Ricard, Desaulniers, Lodi & Rousseau (GERAD), `ricard2025/paper.txt` l.694-707. Their dive branches
  on vehicle count first and then fixes schedules ≥ 0.99, up to three at a time. Our search keeps the
  fleet as a hard row and works on the timetable.
* Parmentier, Martinelli & Vidal (TS 2023), `parmentier_v2.txt` l.1151-1173: strong diving to a
  limited depth. Sadykov et al. (IJOC 2019) l.296-307 and l.467-480: price-and-branch infeasibility
  and diving variants. These are complementary heuristics (see `--dive-seconds`); this module is the
  sub-MIP / LNS member of that family.

## 4. Exactness and validity argument

* **The LP certificate is not touched.** The driver writes `cg_stop`, `cg_pricing_certified`,
  `last_iteration`, `weighted_full_graph_capacity_lp_lower_bound`, `columns` and `columns_sha256` to
  `summary.json` **before** the hook runs. The hook does not modify these fields.
  `tests/test_integer_pricing.py::assert_certificate_equal` checks that they are identical with the
  flag on and off. The hook keeps appending to `columns.jsonl`, so the file's hash after the hook is
  recorded separately as `integer_pricing.columns_sha256_after`. `columns_sha256` keeps describing
  the certified pool. `columns.jsonl` is append-only, so its first `columns` lines still hash to
  `columns_sha256`; the test checks this. The whole file no longer does, as is already the case
  after a dive. A guard that compares the hash of the whole file, such as
  `run_terminal_pool_fallback.py:231`, would reject the run directory. Verify the certified prefix
  instead.
* **Repair columns are genuine routes.** They come out of the exact capacity pricer and pass the
  driver's `add` (physical replay `audit_energy`, repeated-trip check). They are stored at their true
  cost. The modified duals only decide *which* routes are generated.
* **Adding routes to a certified RMP cannot change its LP optimum.** Certification means no column
  of the full graph has negative reduced cost, so the full-LP optimum equals the RMP-LP optimum.
  The duals read during the hook are those of the enlarged RMP. They feed heuristic pricing only.
* **Integer validity.** Selections are checked by `selection_status` (cover, energy, fleet and
  1-minute plug load). Only a selection with zero violation is passed on, and only as a MIP start.
  The final pool MIP enforces every touchable plug row, as before, and `selected_plug_violations`
  is still audited independently.
* **Failures are contained.** An exception inside the search, for example a pricer consistency
  check, is caught in `IntegerPricer.run`. The traceback is recorded as `integer_pricing.error`, the
  best-so-far incumbent is kept (and used only if it is feasible), and the driver's pool MIP still
  runs. The end-to-end tests assert that no `error` is recorded, so bugs still surface in tests.
* **Off-flag behaviour is bit-identical.** The hook is guarded by `integer_pricing_seconds > 0`.
  `OffFlagRegressionTests` loads the driver from base commit `40c531a1` through `git show`. It runs
  base, new-default and new-with-`0.0` on `contested_problem`, with and without the infeasible-pool
  seeds. It compares `columns.jsonl` byte for byte, plus the certificate fields, the selected routes
  and the MIP stages.

## 5. Flags

| flag | default | meaning |
|---|---|---|
| `--integer-pricing-seconds S` | 0 (off) | wall-clock budget of the LNS, including the initial elastic pool MIP (at most max(rep_seconds, S/4)) |
| `--integer-pricing-gamma` | 0.9 | complementarity weight γ on the LP duals (paper pairs: 0.9 with β0 = 0.5, 0.25 with β0 = 0.1) |
| `--integer-pricing-beta0` | 0.5 | initial dynamic penalty, relative to the dual and price scales of §3 |
| `--integer-pricing-rep-seconds` | 10 | time cap for each [REP] MIP |
| `--integer-pricing-rep-columns` | `pool` | `pool` = Theorem-1-admissible pool ∪ repair columns; `repair` = the paper's J^R only |

`run(...)` also accepts `integer_pricing_options=dict(rounds=3, batch_size=10, max_per_size=10, seed=0, ...)`.

Outputs in the run directory:
* `integer_pricing.json`: summary. It holds the initial and final (violation, cost, buses),
  improvements, neighbourhoods, pricing calls and seconds, LP re-solves, REP solves and seconds,
  columns offered, new and rejected by Theorem 1, and `local_optimum`.
* `integer_pricing_log.json`: one record per neighbourhood. Each record holds the destroyed and
  partial sets, uncovered trips, saturated minutes, rounds (column trips and number of violated
  Theorem-2 inequalities), the stop reason, the REP selection, its violation and cost, and whether
  it was accepted.
* `integer_pricing_routes.json`: the plug-feasible incumbent, when one is found.
* `summary.json` → `integer_pricing` (the same summary, plus `columns_sha256_after`) and, from the
  CLI, `integer_pricing_settings`.

## 6. Cluster pilot

Use the same cell and flags as the failing k5 runs and add the integer-pricing flags. Keep the dive
on, so the comparison is dive vs dive + IPColGen:

```
python3 src/run_capacity_terminal_cg.py \
  --data-dir <DATA_DIR> --csv <route-21 k5 instance csv> --prices <tariff csv> \
  --out <OUT>/k5_ipcolgen_<cell> \
  --cg-seconds 14400 --mip-seconds 3600 --fleet-cap 5 \
  --dive-seconds 1800 --dive-theta 0.7 \
  --integer-pricing-seconds 1800 --integer-pricing-rep-seconds 20
```

What to compare against the existing cells:
* `fleet_stage.status` (3 = INFEASIBLE before);
* `charging_stage.cost` against the certified LP value (`last_iteration.rmp_objective` minus
  5·BUS_COST_KX). This is the 6.8 % cell;
* `integer_pricing.initial` against `integer_pricing.final`, plus `improvements` and `local_optimum`;
* `pricing_calls` × seconds per call (expect 1.5-4 s per call on k5);
* `rep_seconds`, which shows whether the REP cap binds.

Suggested 2×2 on the three problem cells: `--integer-pricing-rep-columns {pool, repair}` ×
`(γ, β0) ∈ {(0.9, 0.5), (0.25, 0.1)}`.

## 7. Tests

`python3 -m pytest -q tests/test_integer_pricing.py` (about 4 s; the full four-file suite takes about 9 min because of the existing enumeration tests):

* `SelectionStatusTests`: violation vector (cover, plug overbooking, energy shortfall), and the
  greedy removal that makes Ĵ plug-feasible.
* `OffFlagRegressionTests`: bit-identical to `40c531a1` when the flag is off (see §4).
* `IntegerInfeasiblePoolTests`: uses a **constructed certified-LP pool with no plug-feasible selection**.
  * Construction: on `contested_problem`, every 2-trip route must charge 22.5 min inside
    [10, 40), so two buses at one single-plug station always collide. The seeds are
    (0,1)@A, (2,3)@A, (0,3)@B and (2,1)@B. x = ½ on each is LP-optimal at 2·BUS + 13.5, so CG
    certifies, but every 2-route cover in the pool puts both buses on the same plug.
  * Flag off: the fleet MIP status is 3 (INFEASIBLE).
  * Flag on: the LNS starts from the elastic incumbent and destroys a route. Route-replacement
    pricing with Ĵ = {(0,1)@A} returns (2,3)@B. REP then gives the optimal 2-bus schedule (charging
    cost 13.5, which equals the LP bound).
  * The certificate fields are equal with the flag on and off.
  * The paper-only REP variant (`rep_columns='repair'`) also repairs the pool.
  * `test_heuristic_failure_is_contained`: a failing repair pricer leaves `error` in the summary,
    and the driver still runs its pool MIP and keeps the certificate.
* `RepairPricingDualsTests` (white box). The hook is replaced by a probe that runs `repair_pricing`
  on the real driver context and records every pricer call and RMP re-solve.
  * The probe checks the modified duals against the [REP-CG_ql] table, using Ĵ = {(0,1)@A}:
    * M on every minute Ĵ saturates;
    * γ·λ̄ on free minutes;
    * γ·ū on the covered trips 0 and 1;
    * γ·ū + β0·s_trip on the uncovered trips 2 and 3;
    * γ·ū_E for the energy row and γ·μ̄ for the fleet row.
  * Every kept column respects Theorem 1.
  * The α update is checked from Ĵ = ∅ with S = 2: β/3 on the trips covered by the round-0 column,
    β·3 on the others, and β·3 on that column's plug minutes.
  * The incrementally synchronised [REP] model is compared row by row with one built from scratch.
  * A second test sets β0 = 1e5, which would give about 1e9 per trip without the caps. It checks the
    caps, and that pricing still finds an admissible column.
  * Mutations that broke each of these (no cap, inverted α, no M, β on covered trips, γ = 1,
    duplicated or missing [REP] coefficients) each made a test fail.
* `ContestedProblemTests`:
  * The incumbent on `contested_problem` is plug-feasible, covers every trip and is no worse than the
    flag-off MIP; the certificate is unchanged.
  * The dive solution is used as the starting incumbent.
  * The energy-gap path (target 60 kWh on the infeasible-pool seeds) yields a feasible selection that
    meets the target.

## 8. Limitations

* **Heuristic.** It gives no optimality claim and no bound. With a budget it may end without a
  feasible incumbent; then `incumbent` is None and the driver behaves exactly as without the flag,
  apart from the extra columns in the pool.
* "Local optimum" is relative to the **sampled** schedule: all singletons, the top `max_per_size`
  pairs, sampled larger sets and Ĵ = ∅. It is not every subset.
* Each repair-pricing call is a full capacity-pricing call, about 1.5-4 s on k5. A neighbourhood
  costs 1 to `rounds·S` calls, plus RMP re-solves, plus a REP of up to `rep_seconds`. With 5 buses
  one full schedule is about 21 neighbourhoods.
* The elastic pool MIP and REP use `ELASTIC_PENALTY = 1e7` per violation unit. On instances whose
  total cost approaches 1e7, raise it. With `BUS_COST_KX = 1e5` and fleets of at most about 50 this
  is safe.
* The β caps (§2.3) keep M dominant, but they also stop β from growing further once a cap is
  reached. At k5 scales (trip duals around 1e4), the caps should bind only in neighbourhoods with
  S ≥ 2, after several consecutive violations.
* β scaling (§3) is our choice. The paper's absolute β0 values do not carry over to duals of about
  1e5. Pilot both (γ, β0) pairs.
* The elastic weights charge one uncovered trip the same as one overbooked plug-minute unit, so an
  elastic start usually leaves trips uncovered rather than overbooking a window. Ordering conflict
  routes first is therefore mostly a tiebreak. The free-slot neighbourhood (D = ∅) handles the common
  case.
* Ĵ is made plug-feasible by greedy removal (`feasible_partial`, unit-tested), not by an optimal minimum removal.
* The RMP-LP is re-solved with the dive's fixings released (LB = 0). If an earlier step re-admitted
  big-M artificials to the basis, the hook can do the same, exactly as `cg_loop` does.
* No new information reaches the LP bound. Closing the integrality gap from below needs branching or
  cuts, for example a branch-and-price on fleet and plug minutes.
