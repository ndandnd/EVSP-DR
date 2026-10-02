# Diving strategies for the plug-capacity CG (`--dive-mode`)

Branch `codex/cap-dive-strategies-20261002` (base `40c531a1`). Module `src/dive_strategies.py`; a
one-call hook in `src/run_capacity_terminal_cg.py`; tests in `tests/test_dive_strategies.py`; golden
regression data in `tests/data/dive_simple_golden_40c531a1.json`.

**Status: primal heuristic.** Every dive here only looks for an integer, plug-feasible selection
that becomes the start of the pool MIP. The capacity-LP certificate (`cg_pricing_certified`,
`weighted_full_graph_capacity_lp_lower_bound`, `columns_sha256` of the certified pool) is computed and
written to `summary.json` **before** any dive starts, and no dive code reads or rewrites it. The dive
summary has `heuristic: true`.

## 1. What problem it addresses

On the real k5 cells (route-21, 62 trips, 5 buses, single-plug stations), CG certifies the capacity
LP, but the integer side is weak. The pool MIP is 6.8 % above the LP in one cell and **INFEASIBLE**
in two others, where no 5-bus plug-feasible selection exists in the pool. The dive at `40c531a1` (de
Vos theta rule) never revisits a decision. If it fixes a column that is in no plug-feasible
completion, it ends with `infeasible_artificials` or `no_fixable_column`, and the pool it leaves
behind is just as bad.

The fixtures reproduce this failure. `multi_problem(4, gap=56, a_only=(0,2))` has 4 buses, one plug
at A and one at B, and two buses that can only use A. With `theta=0.5` the LP puts 0.5 on many
columns. The simple dive fixes three of them at once, the residual has no completion, and the dive
ends `infeasible_artificials`. All three new modes find the LP-optimal integer schedule (4 buses,
charging cost 27):

| mode   | state                 | nodes | backtracks | strong evals | result         |
|--------|-----------------------|-------|------------|--------------|----------------|
| simple | infeasible_artificials | 1 step | n/a       | n/a          | no start       |
| lds    | integral              | 5     | 2          | 0            | 4 buses, 27.0  |
| strong | integral              | 3     | 0          | 6            | 4 buses, 27.0  |
| strong, `--dive-strong-cg-seconds 30` | integral | 3 | 0 | 6        | 4 buses, 27.0  |
| strong, `--dive-strong-depth 1` | integral | 4  | 1          | 3            | 4 buses, 27.0  |
| ricard | integral              | 3     | 0          | 0            | 4 buses, 27.0  |

LDS needed two discrepancies. The first is the failed 3-column fixing, retried as a 1-column fixing.
The second is the same pattern one level deeper (`dive.json` of the test).

**What the fixture shows and what it does not.** It shows the dive *mechanism*: the simple dive
ends without a start, and the new modes reach an integral, audited leaf. It does not show an
end-to-end gain: on this small pool the two-stage pool MIP already finds 4 buses and 27 when it
starts from the simple dive's failure, because the MIP sees every column. Whether a better dive
start (and the columns the dive adds) changes `fleet_stage` and `charging_stage` on the 62-trip k5
cells is the question for the cluster pilot (§7).

## 2. Modes

`--dive-mode simple` (default) is the de Vos / GERAD dive. It moved verbatim from the driver into
`dive_strategies.simple_dive` and is bit-identical (see §5).

All other modes share one engine, `Diver`. It runs a recursive depth-first search that implements
Sadykov et al.'s Tables 1–3, with exact state snapshot and restore:

* **`lds`: diving with limited discrepancy search** (Sadykov §5.2, Table 2). The rounding rule is
  the de Vos theta rule: fix every column with x ≥ θ, always at least the largest, skipping columns
  whose plug occupancy conflicts with the fixed load, within the fleet bound. A node *fails* when
  any of these holds after CG:
  * big-M artificials remain;
  * the LP is not optimal;
  * no rounding candidate exists;
  * an integral leaf fails the independent audit (§4).

  On failure the search backtracks. It restores the node state and tries the next branch. Columns
  of failed branches go into a tabu list, which is inherited by the sibling subtree (Sadykov's `T`).
  The search stops when it reaches `max_discrepancy` backtracks on a root-to-leaf path, and it
  backtracks only at depth ≤ `max_depth`. Default: stop at the first integral leaf. This is the
  Sadykov "diving for feasibility" setting (§5.2, maxDepth = ∞). `--dive-explore` continues the
  limited-discrepancy tree and keeps the best leaf. In that case nodes whose LP value is ≥ the
  incumbent are pruned (heuristic pruning, since node LPs carry the blocked-minute surcharges).
* **`strong`: strong diving** (Sadykov §5.3, Table 3; Parmentier et al. §4.4). At each node the
  `--dive-candidates` (default 3) plug-compatible columns with the largest LP values are each fixed
  tentatively. The restricted LP is then re-solved. With `--dive-strong-cg-seconds` > 0, a short CG
  runs instead (the same `cg_loop`, with the blocked minutes). Each candidate is scored by its LP
  objective, or `inf` if infeasible or if artificials remain. The best one is fixed, and the
  remaining candidates become the LDS siblings. One column is fixed per node, as in Sadykov.
  `--dive-strong-depth d` limits strong evaluation to depth ≤ d and uses the theta rule below that
  depth. This is Parmentier's best fleet configuration: strong diving to depth 2, then regular
  diving.
* **`ricard`: GERAD diving** (Ricard et al. §3.2). If the LP route weight Σx is fractional, the
  first decision is the vehicle count. The fleet row `Σx ≤ cap` becomes the equality `Σx = ⌈Σx⌉`
  (the sense and rhs of the existing row are mutated, so every column priced later is in it). The
  LDS siblings are `⌈Σx⌉+1, …, cap`. After that, up to 3 schedules with x ≥ 0.99 are fixed;
  otherwise the schedule with the largest value. Pure Ricard has no backtracking; use
  `--dive-max-discrepancy 0`.

  *Deviation.* Ricard branches with "one or two child nodes with upper and lower bounds on the
  depot capacity" (l.694–696), that is `Σx ≤ ⌊Σx⌋` and/or `Σx ≥ ⌈Σx⌉`. Here the dive takes the
  `≥ ⌈Σx⌉` child as an equality and never the `≤ ⌊Σx⌋` child. In this master every route costs
  `BUS_COST_KX = 1e5` plus its charging cost, which is far below 1e5. So the LP route weight is
  essentially the minimum fractional fleet, and `≤ ⌊Σx⌋` is usually LP-infeasible. Under
  `≥ ⌈Σx⌉`, each extra unit of route weight costs 1e5 and saves at most one route's charging cost,
  so the LP sits at `⌈Σx⌉` anyway. If `≤ ⌊Σx⌋` were feasible, this dive would not try it; that
  case is a heuristic loss, not an error. Ricard's rounding strategies (ii) connection arcs and
  (iii) any arc are not implemented (§8).

### Multi-column fixing and backtracking (deviation from Table 2)

Sadykov rounds one column per node, so `|T|` equals the number of discrepancies. The de Vos rule
(θ) and the Ricard rule (≥ 0.99, up to 3) fix several columns per node, so this implementation
handles them differently:

* The discrepancy budget counts **backtracks on the path**, not `|T|`.
* When a multi-column fixing `R` fails, the first discrepancy at that node retries the node with
  **one column at a time** (Sadykov's rule), and nothing becomes tabu yet. A failed single-column
  fixing puts that column in the tabu list. Without this rule, tabu-listing all of `R` excluded the
  good columns, and LDS also failed on the fixture above (`no_fixable_column` after 2 backtracks).

### Extras (non-simple modes)

* **Diving with restarts** (Sadykov §5.4, Table 4): `--dive-restarts N --dive-fix-ratio r`. After
  the first incumbent, this restores the root N times. Each time it re-fixes a random ⌈r·|incumbent|⌉
  subset of the incumbent's columns, then runs a pure dive (no backtracking) and keeps the best
  leaf. Seed: `--dive-seed`.
* **Charnes perturbation** (Ricard §3.3): `--dive-perturb ε` changes the covering rows `≥ 1` to
  `≥ 1 − ε·u_t`, with u_t ~ U(0.5, 1), during the dive only. The rhs is lowered, not raised, so
  every integer cover stays feasible. A `1 + ε` rhs would forbid covering a trip exactly once.
  Off by default. Use it only if dive-node CG shows degenerate stalling.

  *Deviation.* Ricard perturbs a set-partitioning master (eq. 20–24, l.714–750) with bounded,
  penalised under- and over-cover variables `0 ≤ η⁺ ≤ ξ⁺`, `0 ≤ η⁻ ≤ ξ⁻` (costs δ⁺, δ⁻), during the
  whole solve. This master is a covering one, so over-covering is already free and only the
  under-cover side matters. The rhs form used here is the plain Charnes perturbation, which is
  Ricard's `η⁺` with `ξ⁺ = ε·u_t` and `δ⁺ = 0`. It is applied during the dive only. Side effect:
  with `ε·u_t` above the integrality tolerance (1e-6), every column in the LP support sits at about
  `1 − ε·u`, not at 1, so it counts as fractional and is a rounding candidate. With θ < 1 the theta
  rule then fixes all near-1 columns at once (a near-1 multi-fix), which is why perturbed dives
  take few nodes.

## 3. Literature mapping

| idea | source anchor | implemented as |
|---|---|---|
| pure diving template, residual master, rounding = lower bound on column | Sadykov et al. 2019 preprint §5.1, Table 1 (`sadykov_diving_preprint.txt` l.469–523) | `Diver.node` + `apply(('fix', R))` (LB = 1) |
| round one column, closest to integer | Sadykov §5.1 l.534–540 | single-column fallback; `theta > 1` gives pure Sadykov rounding in `lds` |
| LDS with tabu list, maxDiscrepancy, maxDepth | Sadykov §5.2, Table 2 (l.545–602) | `Diver.node` loop, `tabu` frozenset passed to children, `--dive-max-discrepancy`, `--dive-max-depth` |
| diving for feasibility (maxDepth = ∞, stop at first feasible) | Sadykov l.593–602; parameters l.781 | default `lds` behaviour (`explore=False`) |
| strong diving: candidates, tentative fixing + CG, smallest dual bound | Sadykov §5.3, Table 3 (l.603–656), maxCandidates l.785 | `Diver.strong_rank`, `--dive-candidates`, `--dive-strong-cg-seconds` |
| strong diving only to a fixed depth, then regular diving | Parmentier, Martinelli & Vidal TS 2023 §4.4 (`parmentier_v2.txt` l.1151–1175); calibration (SDDL, SDMS, DMR, SR) l.1290–1310; best fleet config (2,2,1,T) l.1337–1346 | `--dive-strong-depth` (SDDL), `--dive-candidates` (SDMS), `--dive-theta > 1` for one route per regular step (DMR = 1) |
| diving with restarts (fixRatio, numIterations) | Sadykov §5.4, Table 4 (l.657–689; fixRatio = 0.5, 10 iterations l.782) | `--dive-restarts`, `--dive-fix-ratio` |
| vehicle-count branching first; ≥ 0.99 schedules, up to 3; else largest | Ricard, Desaulniers, Lodi & Rousseau §3.2 (`ricard2025/paper.txt` l.692–707) | `mode='ricard'`, fleet-row sense/rhs mutation (equality, deviation in §2), `ricard_threshold=0.99`, `ricard_max_fix=3` |
| Charnes constraint perturbation against degeneracy | Ricard §3.3, eq. 20–24 (l.714–750) | `--dive-perturb` (rhs 1 − ε·u; deviation in §2) |
| θ = 0.7 multi-fixing, saturated station/time nodes removed | de Vos, van Lieshout & Dollevoet TS 2024 §4.2.4.2 (`de_vos_vor.txt` l.878–916), θ choice l.1138–1176, node removal Table 10 l.1465–1512 | `simple` (unchanged) and the theta rule in `lds`; `blocked` surcharge map `BLOCK_SURCHARGE = 1e7` |

Considered but not used here: Pessoa et al. (automatic and directional smoothing) belong to
the CG loop, not the dive (`--smoothing` already exists). Maher & Rönnberg IPColGen / repair pricing
is a separate branch (`cap-ipcolgen`) and works with any dive start produced here.

## 4. Exactness and validity argument

1. **Certificate untouched.** `run()` writes the certified LP value and lower bound to
   `summary.json` before the hook is called. The dive changes only bounds, the fleet row and the
   trip rhs, and §2 shows that every change is undone. It adds columns and plug rows, and both are
   valid for the full master. The Lagrangian bound and certificate fields are never recomputed after
   the dive. `test_certificate_identical_across_modes_and_dive_rows_tagged` runs `simple`,
   `lds --dive-explore --dive-restarts 2`, `strong` and `ricard --dive-perturb 1e-4` on the same
   cell. It checks that `cg_stop`, `cg_pricing_certified`,
   `weighted_full_graph_capacity_lp_lower_bound`, `certificate_tolerance`, `columns`,
   `columns_sha256`, `plug_rows_generated` and `last_iteration` are identical, both in the returned
   summary and in `summary.json`. `columns_sha256` is the hash of the first `columns` lines of
   `columns.jsonl`: the file keeps growing during the dive (as at `40c531a1`), so verify the hash on
   that prefix, not on the whole file.
2. **Pricing stays exact for the dive LP's real rows.** The `blocked` surcharge is a pricing-only
   penalty on minutes already saturated by fixed columns. Any new column that uses such a minute
   would violate an existing plug row, because the fixed columns already fill it, so the column
   could never take a positive value. Equality fleet rows have a free-sign dual, and the pricer
   uses `route_dual` only as a constant (`capacity_event_pricer.py` l.336/491), so it handles them
   correctly.
3. **State restoration is exact.** The snapshot holds four things: the fixed set, which is
   restored through `LB` (0 for columns fixed after the snapshot, 1 for those fixed before); the
   `blocked` map; the fleet row `(Sense, RHS)`; and the `UB` of every big-M artificial (`cg_loop`
   switches them between 0 and ∞). The trip rhs is restored at the end of the dive.
   `test_backtrack_restores_state_exactly` applies a fleet fixing and a column fixing, runs the
   infeasible child (artificials re-admitted), restores, and checks the following:
   * every variable bound, artificial UB, fleet sense/rhs, trip rhs and the constraint count are
     equal to before;
   * the re-optimised parent LP value is equal to within 1e-9.

   The columns and plug rows that a subtree generates are kept, as in Sadykov (the pool G is never
   shrunk). After a backtrack, the next sibling is chosen from the parent's stored LP solution, as
   in Table 2.
4. **Every incumbent is independently audited** (`audit_selection`): all trips covered, fleet ≤ cap,
   return energy ≥ target, and plug load ≤ plugs at every minute of every recorded occupancy. A leaf
   reached by a time-limited CG can be integral while violating a plug row that has not been
   generated yet. Such a leaf counts as a failed node and is not recorded.
5. **Dive-time `iterations.json` rows are not bounds.** `cg_loop` keeps appending
   `lagrangian_bound` while it runs inside the dive. Those values price a node LP (fixed columns,
   blocked surcharges, in `ricard` an equality fleet row while `lagrangian()` still multiplies by
   `fleet_cap`, and a perturbed rhs). They are not valid lower bounds of the master. In the
   non-simple modes every row appended during the dive carries `in_dive: true`, so a reader can
   drop them. The tags are written when the dive ends. `simple` stays bit-identical and does not
   tag them, as at `40c531a1`. In `simple` mode, and in a run killed during the dive, every row
   after `summary.last_iteration` belongs to the dive. The certificate is the one written to
   `summary.json` before the dive.
6. **The MIP keeps its own feasibility.** The dive selection is only a MIP `Start`. The pool MIP
   still adds every touchable plug row and decides by itself. The summary also includes the
   independent audit of the dive selection (`dive.audit`, empty when the selection is feasible).

## 5. Bit-identical `simple`

`simple_dive` is the 40c531a1 block with its free names rebound to `ctx` attributes. The order of
statements, the writes (`dive.json`, `dive_selected_routes.json`, `summary.json`) and the trailing
`LB = 0` loop are unchanged. When the mode is `simple`, `main()` adds no keys to `dive_settings`.
`test_simple_mode_bit_identical_to_40c531a1` reruns four cases, with the default arguments and with
an explicit `dive_mode='simple'`. It compares, after stripping timing keys:

* the returned summary;
* `dive.json`;
* the SHA-256 of `columns.jsonl`, `dive_selected_routes.json` and `selected_routes.json`.

The comparison target is a golden file captured by running the unmodified `40c531a1` code
(Gurobi 12.0.1, Method = 1, Threads = 1, macOS arm64). A different Gurobi build can choose a
different LP vertex, and that alone can make the test fail. In that case, regenerate the golden
before treating the failure as a code change. Check out `40c531a1`, run its `run()` on the four
`GOLDEN_CASES` of the test, strip the timing keys with `_strip`, and hash the three JSON files with
`_sha`. The four
cases are:

* contested, steps 0;
* `multi4_gap50_a02`, 2 steps;
* `multi3_gap56_a0`, 1 step;
* `multi4_gap56_a02` with θ = 0.5, which fails.

## 6. Flags

| flag | default | meaning |
|---|---|---|
| `--dive-mode {simple,lds,strong,ricard}` | `simple` | strategy |
| `--dive-seconds`, `--dive-theta` | 0, 0.7 | budget and θ (unchanged flags; θ is used by `lds`, and by `strong` beyond `--dive-strong-depth`) |
| `--dive-max-discrepancy` | 2 | backtracks per root-to-leaf path (0 = pure dive) |
| `--dive-max-depth` | 0 (= ∞) | backtrack only at depth ≤ this |
| `--dive-candidates` | 3 | strong diving candidates per node |
| `--dive-strong-cg-seconds` | 0 | CG seconds per candidate (0 = restricted-LP re-solve only) |
| `--dive-strong-depth` | 0 (= every node) | strong diving to this depth, theta rule below |
| `--dive-restarts`, `--dive-fix-ratio` | 0, 0.5 | Sadykov restarts |
| `--dive-perturb` | 0 | Charnes ε on covering rhs during the dive |
| `--dive-explore` | off | explore the whole LDS tree (best leaf) instead of stopping at the first |
| `--dive-seed` | 0 | RNG for restarts / perturbation |

### Outputs

`summary.dive` contains:

* `state`, `mode`;
* search statistics: `nodes`, `steps` (fixing nodes), `backtracks`, `strong_evaluations`,
  `restarts`, `improvements`, `max_depth_reached`, `cg_iterations`, `seconds`, `last_failure`;
* the root: `root_lp_state`, `root_rmp_objective`;
* the incumbent: `found_at` (node, depth, backtracks, elapsed time), `buses`, `charging_cost`,
  `rmp_objective` (the incumbent's combined cost), `audit`;
* `settings`, `heuristic: true`.

Two keys differ in meaning from `simple`. `last_failure` is the reason the most recent failed
node failed; it stays set when a later branch succeeds, so read it with `state`. The non-simple
summary has no `fixed` key: in `simple`, `fixed` counts LB-fixed columns, and the number of
selected columns is `buses`.

`dive.json` has one entry per event, of kind `node`, `strong_eval`, `restart` or `backtrack`. Each
entry records:

* depth and decision;
* `node_stop`, `rmp_objective`, `cg_iterations` (pricing rounds in that node), `seconds`;
* `fixed`, `blocked_minutes`, `fleet_fixed`, `columns`, `elapsed_s`.

Backtrack entries carry the tabu list, the discrepancy count, the failure reason and whether the
node switched to single-column fixing.

## 7. Cluster pilot

Do not submit from this branch. These are suggested runs for the lead, on the k5 cells where the
pool MIP was INFEASIBLE or 6.8 % above the LP:

```
python3 src/run_capacity_terminal_cg.py \
  --data-dir <DATA_DIR> --csv <route-21 k5 instance csv> --prices <tariff csv> \
  --out <OUT>/k5_dive_<mode>_<cell> \
  --cg-seconds 14400 --mip-seconds 3600 --fleet-cap 5 \
  --dive-seconds 3600 --dive-theta 0.7 \
  --dive-mode lds --dive-max-discrepancy 3
```

Suggested arms per cell, with everything else equal:

1. `--dive-mode simple` (control);
2. `--dive-mode lds --dive-max-discrepancy 3`;
3. `--dive-mode strong --dive-candidates 2 --dive-strong-depth 2 --dive-theta 1.01
   --dive-strong-cg-seconds 60`. This is Parmentier's best fleet configuration (2, 2, 1, ·): strong
   diving to depth 2 with 2 candidates, then one route per regular step (θ > 1 fixes only the
   largest column). The singleton-route part (SR = T) holds already, because without
   `--seed-routes` the CG starts from the single-trip direct routes. A variant with
   `--dive-candidates 3 --dive-theta 0.7` keeps the de Vos multi-fix below depth 2;
4. `--dive-mode ricard --dive-max-discrepancy 2`;
5. the best of 2–4 plus `--dive-restarts 5 --dive-explore`.

Each pricing call takes 1.5–4 s with plug duals, so a 60 s CG budget per strong candidate is about
15–40 pricing rounds. The depth is at most 5 because every fixed column is a bus. With strong
diving to depth 2 and 2 candidates, a dive costs 4 candidate evaluations (at most 4 minutes at
60 s each) before the regular steps. Strong diving at every node with 3 candidates costs up to
15. What to compare:

* `dive.state`;
* `fleet_stage.status` (3 = INFEASIBLE before);
* `charging_stage.cost` against the certified LP (`last_iteration.rmp_objective − 5·BUS_COST_KX`);
* `dive.charging_cost`, `dive.nodes`, `dive.backtracks`, `dive.seconds`;
* the `cg_iterations` per node in `dive.json`;
* `iterations.json` rows with `in_dive: true` (dive-time pricing effort; not bounds).

The dive also enriches the column pool (`columns_after_dive`). That enrichment can help the MIP
even when the dive itself fails.

## 8. Limitations

* These are heuristics, and the LDS/strong/ricard trees are truncated. No integer optimality claim
  is made. The only bound is the CG LP bound.
* Node LPs are re-solved with the dive-time CG. When `cg_loop` hits the dive deadline, a node may
  be judged on a partially priced LP. Integral leaves are still audited, but a "failed" node might
  have been feasible with more pricing.
* Strong-diving scores from a plain LP re-solve (the default, `strong_cg_seconds = 0`) see only
  the current pool. A candidate that looks infeasible (`inf`) may be feasible after pricing.
  Infinite-score candidates stay in the sibling list and are tried last.
* In `--dive-explore` mode (and during restarts), a node is pruned when its LP value is at least
  the incumbent cost. When the node's CG stopped on the time limit, that value is a restricted-LP
  value, which can lie above the node's true LP value, so the pruning can cut a subtree that holds
  a better leaf. The pruning is therefore heuristic, and no bound is reported from it. (A lowered
  covering rhs only makes node values smaller, so `--dive-perturb` makes pruning weaker, not
  wrong.)
* Memory and time at the k5 scale: the dive never touches the packed-arc arrays. Per node it keeps
  the LP vector `xs` and the sorted fractional list (one float per column, a few MB for 10⁴–10⁵
  columns). The recursion depth is at most `fleet_cap + 1`. A snapshot is the fixed set, the
  blocked-minute map and about 63 artificial bounds. The cost is the CG work per node, as in
  `simple`.
* Restart subsets come from a seeded RNG, so repeated cells with the same seed are reproducible.
  Different seeds give different restarts.
* The Ricard fleet-count branch is tested only on the synthetic odd-cycle pool. Every fixture with
  real pricing has an integral LP route weight.
* All local tests use small synthetic instances: the contested 2-bus fixture, 3- and 4-bus
  multi-pair fixtures, and fixed-pool masters. Performance on the 62-trip k5 cells is untested
  until the cluster pilot runs.
* The connection-arc and arc rounding strategies (ii)/(iii) of Ricard are not implemented. They
  would need arc fixing inside the packed pricer network.
