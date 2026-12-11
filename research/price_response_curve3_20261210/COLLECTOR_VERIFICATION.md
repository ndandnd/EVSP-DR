# Collector verification — 10 December 2026

All 46 tests passed locally: 17 trip-ownership/materialization tests, 18 costing-worker tests, 8 collection/provenance tests and 3 joint-physics tests. The latter exercise six real Gurobi MILPs with the unchanged v7 judge.

The joint tests independently verify energy balance, SOC-band charging duration and a price change within a charging session. Each bus is feasible alone but their pair is infeasible with one plug in a tight window; two plugs restore feasibility. With a longer window, the one-plug model schedules both buses and its bill matches the independently calculated amount.

Subprocess tests check all 15 prices, malformed or rejected rows, wrong identities or physics, input/source changes, tampered caches, incomplete attempts, process-group termination and restart. Rejected incumbents are errors, never accepted cost rows. Accepted time-limited incumbents and proved fixed-sequence optima have separate outputs.

An independent code review identified the rejected-incumbent reporting issue; it was corrected and the final suite rerun. No further critical deployment blockers were identified. These synthetic checks validate collection mechanics; they do not validate any newly generated Partille plan in advance. Cluster verification gates the dependent collection jobs. Native campaign inputs, schedules and solver logs remain private.

The same four suites subsequently passed on Unicorn: all 46 tests passed, including the six joint-physics MILPs. The verification allocation completed with exit code 0 in 29 seconds. Both collection jobs satisfied this gate and remain dependent on the corresponding generation arrays. No new Partille costing result is claimed by this verification.
