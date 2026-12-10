# Charging-curve review fixes — 10 December 2026

This isolated release fixes experiment acceptance and provenance. It does not change the chosen charging physics or claim new research outcomes. Existing running jobs retain their original sources.

| Review item | Change |
|---|---|
| R1 | Explicit terminal statuses; technical failures exit nonzero; only verified attempts write `done`; failed pools are retained in verified gzip archives. |
| R2 | Compare each MIP/dive selection with its own summary. Physical feasibility and summary agreement are separate. |
| R3 | The solver is a byte-identical copy of curve2, which already tries GIRO windows before the matched-seed shortcut and retains partial successes. Tests reproduce the earlier GIROWIN omission. |
| R4 | The curve-off comparison requires nonempty outputs, expected counts, matching cases, valid independently replayed schedules and matching objectives. Different optimal schedules at equal cost are allowed; strict identity is optional. |
| R5 | Authenticate the solver tree before and after execution; record runner, validator, judge and imported helper hashes. |
| R6 | Charging times, electricity cost and plug occupancy must describe one schedule. Final acceptance requires exactly-once passenger service, physical feasibility and bill agreement. |
| R7 | Refuse resume requests, including authenticated same-physics requests, until resume is supported and tested. |
| R8 | Document only: positive aggregate terminal-energy fallback remains unvalidated. These runs use target zero with a 36 kWh per-bus reserve. |

## Physics and interpretation

`charge_curve=giro` uses GIRO's terminal step curve and constant 60 kW at PARX. `charge_curve=none` uses constant 240 kW terminals with the same 60 kW PARX. Both use 240 kWh batteries, 36 kWh reserve, full start, zero session-start charge, no setup/minimum charging duration, and a default 57-minute direct trip-to-trip waiting limit. The separately labelled variant uses 90 minutes. Bills remain daytime electricity bills; overnight refill is not added.

Covering remains an allowed generation master. Duplicate passenger service makes a selection a candidate for repair, not an accepted dispatch. Retain its pool and diagnostics. Any subsequent trip-deletion/charging repair must pass v7's exactly-once acceptance gate before its costs enter a table. `accepted` and `validated` do not assert global optimality: keep MILP status, finite-pool scope and pricing certificates separate.

## Files and deployment

Run `python3 -B materialize_solver.py` to reconstruct `solver_src_curve3_20261210/`, the frozen curve2 Python/shell snapshot. Git stores only the 15 changed/new files in `solver_overlay/`; the other 142 come from pinned base commit `88b88b98b0b534606c614ed075acbacb89025ba2`. Every reconstructed file is hash-checked. `code/` has the runner, validator and comparator. `code_judge/` has v7 and unchanged base/v3 helpers. Tests use synthetic schedules and small physical MILPs. No private inputs, actual routes, native research logs or credentials belong in this release.

Deploy to new paths only: `solver_src_curve3_20261210`, `wave2_20261207/code/run_gen_curve3.py`, `validate_selection_curve3.py`, `test_v7_curve_off.py`, and `code_judge/evaluate_blocks_v7.py`. Existing curve2/v6 files must remain unchanged. Environment overrides: `PR_GEN_ROOT`, `PR_SOLVER`, `PR_VALIDATOR`, `PR_EV`, `PR_WCP`, `PR_ROOT`, `PR_DATA`.

Manifests explicitly set `charge_curve`, `solver_tree_recipe=sha256sum-paths-c-v1` and `solver_tree_sha256`. The recipe hashes the UTF-8 listing `<file-sha256>  ./<relative-path>\n`, sorted by path bytes, for each `.py`/`.sh` regular file outside `__pycache__`. Use the runner's `tree_digest()`. All new research campaigns should set `keep_pool=true`.

## Reproducible checks

With numerical packages and a Gurobi license available:

```sh
PR_WCP=/path/to/wcp_src python3 -B tests/run_fix_tests.py \
  --old-code /path/to/original/code \
  --old-judge /path/to/original/code_judge \
  --old-girowin /path/to/solver_src_girowin_20261210 \
  --output /path/to/new-evidence-directory
```

The old tests must fail for the intended defects and fixed versions pass. Additional checks cover subprocess termination, actual graph/repricing replay, and tiny MILPs checked against independent charging calculations. Logs are hashed. These tests support the listed fixes; they do not guarantee that the entire solver is bug-free.

## Relaunch gates

1. Pass local checks and cluster verification before large submissions.
2. Read recovery endpoints; distinguish incomplete GIRO seeds from losing an admitted feasible incumbent.
3. Match curve/constant seeds, prices, waiting limits and budgets.
4. Build own-plan/adaptive surcharge patterns from the intended baseline. Historical patterns are a separately labelled fixed-pattern comparison.
5. Collect by v7 acceptance and explicit case identity, not old success markers or line counts.

Every new CPU job excludes `scaglione-compute-01,scaglione-cpu-[01-05]`, uses nice 1000, and respects the handoff's total-running cap of 50. Preserve held and running historical jobs.
