# GERAD MDEVSP instances as an external benchmark for capacity CG

Branch `codex/cap-gerad-bench-20261002` (base `40c531a1`). Module `src/gerad_mdevsp.py`, data
`data/external/gerad_mdevsp/` (provenance in its `README.md`), tests `tests/test_gerad_mdevsp.py`, one
driver flag `--max-trip2trip-min` in `src/run_capacity_terminal_cg.py`.

## 1. What

* **Fetched** GERAD's public MDEVSP set (2,750 instances, 7 subsets A-G; sha256-pinned zip) and the two
  open documents that hold the parameters the zip's readme omits (Gerbaux's 2023 thesis, the CPAIOR 2025
  chapter). Six raw Test instances are committed; `fetch_gerad_mdevsp.sh` re-downloads the rest.
* **Documented** the file format exactly (verified on all 2,750 instances: complete symmetric `hlp`,
  departures 120 min to arrivals 1474 min, `depots.txt` always 200 buses).
* **Converter** (`gerad_mdevsp.py convert`): one GERAD instance, a line subset, and one depot ->
  `trips.csv`, `Ref_dict.csv`, `par_ref_dhd.csv`, `prices_gerad_flat.csv`, `plugs.json`,
  `manifest.json`. `build_problem` and `run_capacity_terminal_cg.py` read the output unchanged.
* **Local validation** (`gerad_mdevsp.py validate`): network build + two `capacity_terminal_batch`
  calls; and three complete local CG + dive + MIP runs (Sec. 8).
* **GERAD replay audit** (`gerad_mdevsp.py audit`): replays our selected routes under GERAD's own rules
  (concave charging, 15-minute charger periods, beta, exactly-once trip coverage, GERAD cost) and, on
  subset D, reports a GERAD-rule fleet lower bound (`fleet_lower_bound`). Diagnostic only.
* **Pilot list** for the cluster (Sec. 9).

## 2. Why

Every result so far is on one Partille network (route-21, k5). GERAD's set is the public benchmark of
the group whose methods we copy (Ricard et al. dive, station-period capacity rows; Gerbaux / Sabatier
Montanaro CG heuristics), has capacitated chargers, a different topology (central vs. decentralised
stations), a different battery/charger regime (100 kWh, ~92 kW, concave curve) and 2,750 instances with
train/validation/test splits. Running the same code on it tests whether the capacity CG, the dive and the
pool MIP behave the same away from our home instance.

## 3. Source and format (summary; details in `data/external/gerad_mdevsp/README.md`)

* Page <http://www.gerad.ca/~guyd/mdevsp.html> credits Gerbaux, Cappart, Desaulniers, C&OR 173 (2025)
  106848. Sabatier Montanaro et al. (CPAIOR 2025) reuse it (their Sec. 4, printed p.113). **No licence or
  terms are stated anywhere.** The task brief's "Gerbaux/Sabatier Montanaro/Desaulniers" attribution
  mixes the two papers.
* Files (readme.md lines 6-12): `depots.txt` `{node};{buses};`, `recharge.txt` `{node};{chargers};`,
  `voyages.txt` `{id};{dep node};{dep min};{arr node};{arr min};{line};`, `hlp.txt`
  `{from};{to};{minutes};0;`. Energy (readme.md lines 26-28): trip kWh = hlp(dep,arr)*0.3*1.05 +
  (arr - dep - hlp)*11/60; deadhead kWh = minutes*0.315.
* Parameters not in the zip: thesis Tableau 5.2 (printed p.39): battery 100 kWh, sigma_min 0, delta 15,
  beta 45, costs 1000/2/4/2/30/30; charging curve (printed p.37-38): 1539.7 Wh/min for the first 55 min,
  716.0 to 69 min, 240.5 to 91 min (from empty). CPAIOR Sec. 2 (printed p.105) and Tables 1-2 (p.114)
  agree and give v_d per subset (60/60/30/60/50/70/200), which differs from `depots.txt` (200).

## 4. Mapping onto our pipeline

| GERAD | ours | how |
|---|---|---|
| depot node (e.g. `n601`) | `PARX_0` | `Ref_dict`: `PARX`, `PARX_0` -> depot node |
| station `nr1` / `nr2` | `2190L_0` / `4808_0` | `Ref_dict`: `2190L` -> `nr1`, `4808` -> `nr2` (`--station-map` to change) |
| (no depot charger) | `PARX_1` disabled | `PARX_1` -> `NO_CHARGER_PARX_1`, a ref with no deadhead pair, so `build_problem` creates no arc (test: zero arcs into it) |
| (absent) | `3127L`, `7880C`, `JON_A` | not in `Ref_dict` -> `resolve_ref` is `None` -> no arcs |
| terminals | Locations = Refs = GERAD node ids | verbatim strings (no numeric parsing) |
| `hlp` | `par_ref_dhd.csv` | one row per unordered pair of used nodes (lossless: hlp symmetric); kWh = min*0.315 |
| trips | `trips.csv` | `From1/Start1/End1/To1/Usage kWh/Ordered_Trip_ID` (HH:MM, hours may exceed 24), sorted by departure; GERAD id/line/minutes kept as extra columns |
| u_h chargers | `plugs.json` | mapped stations get u_h; the others `null`; `--plug-override` / `--plug-scale-by-trips` produce labelled NON-faithful variants |
| battery 100 kWh, start full | `--battery-kwh 100` | initial SOC = battery in our network |
| charger curve | `--charge-kw 92.382` | first segment (1.5397 kWh/min) |
| sigma_min = 0, no end-of-day energy rule | `--target 0`, reserve 0 | |
| beta = 45 | `--max-trip2trip-min 45` | new flag (default unchanged 57) |
| v_d | `--fleet-cap` | paper value (60 for A, B, D) |
| no electricity price | `prices_gerad_flat.csv` | flat 2/1.5397 = 1.299 per kWh, a proxy: GERAD's c^H_V = 2 is per minute *spent at the station* (CPAIOR p.106), which at the first-segment rate is 1.299 per kWh only while actually charging; any of our tariffs can be passed instead |

Conversion guards: hlp symmetric; every selected trip can return to the depot before 1560 min; no
terminal is more than 61 min from a mapped station (the hard-coded `max_trip2charge=61` in
`build_problem` would otherwise silently cut arcs); multi-depot instances require `--depot`.

## 5. Faithfulness ledger (direction of every gap)

| item | GERAD | ours | effect on our optimum vs. GERAD's (same trips) |
|---|---|---|---|
| charging curve | concave, 92.4 kW to 84.68 kWh, then 43.0 kW, then 14.4 kW; full in 91 min | linear 92.382 kW to 100 kWh (full in 65 min) | exact below 84.68 kWh, **relaxation** above; the audit counts stops that GERAD's curve cannot deliver |
| charging time grid | whole 15-min periods; a bus holds the charger for whole periods | any window on the event grid; 1-minute plug rows | different (not nested): ours allows short charges and two buses in one period; GERAD allows over-holding. The audit counts stops that are not realisable in whole periods and periods whose touched-load exceeds u_h |
| SOC | continuous | floored to a 2.5 kWh grid | **restriction** (conservative) |
| trips per route connection | beta = 45 on trip->trip | 57 by default; 45 with the new flag | with the flag: same rule |
| trip coverage | exactly once (CPAIOR eq. (2); thesis (3.2)) | at least once (`coverage='cover'` master) | **relaxation**. The LP bound stays valid (cover LP <= partition LP over any column set), but an integer selection may ride a trip a second time to bridge a gap > beta, which GERAD forbids; the audit counts it (`overcovered_trips`, `extra_trip_visits`). Every committed local selection does this (Sec. 8) |
| mid-day depot returns | allowed in A-C, E-G (stay >= 30 min, cost 30) | not modelled | **restriction** on A-C, E-G; **D is faithful** ("Retour: Non", thesis Tableau 5.1) |
| station visit | must charge; unlimited wait at the station | must charge (>= one 2.5 kWh grid step); unlimited wait (`max_station_to_trip_wait_min = HORIZON`) | same; long idle periods in D are only possible through a station in both models |
| multi-depot | buses choose any depot | one depot per run | **restriction** for C, E-G |
| trip subset | whole timetable (568-3115 trips) | one line pair (55-208 trips) | different instance; GERAD publishes no per-line optimum |
| objective | 1000/bus + 4/min deadhead + 2/min waiting outside depot + 30/depot return + 30/recharge + 2/min at charger | 100000/bus + kWh x price | **not comparable**. Only the fleet size and plug-feasibility are comparable; the audit reports a GERAD-rule cost estimate of our routes for information |
| recharge fixed cost 30 | yes | not passed | at base `40c531a1` any non-zero `--start-fee` crashes the driver (Sec. 11) |
| electricity price | none | flat 1.299 or a TOU tariff | ours adds demand-response pricing; the flat price is a proxy for GERAD's 2 per minute at the station (Sec. 4) |

Bottom line: on subset D the physics differences are the concave tail of the curve, the 15-minute
period grid and our SOC grid, and the master differs in covering (>= 1) instead of partitioning (= 1);
the audit measures the curve, the period grid and the coverage on every solution we produce.

## 6. Subset strategy

A real line n appears as GERAD lines 2n and 2n+1, so a line pair is a self-contained full-day
timetable: lines 814/815 give 55-75 trips (the direct analogue of our 62-trip route-21 k5 instance),
412/413 ~170-210 trips, 410/411 ~200-245, 416/417 ~200-235 (network 1); network 2 lines are smaller per
pair (26/27+38/39 = 55 trips). Multi-depot subsets are converted one depot at a time (C: `n601` or `n601b`;
note `n601b` is 0 min from `nr1`, i.e. a depot with an on-site charger). `--start-min/--end-min/--max-trips`
exist for time-window cuts but truncate duties (less charging), so they are only for debugging.

Committed conversions (`data/external/gerad_mdevsp/converted/`):

| name | trips | depot | plugs | note |
|---|---|---|---|---|
| D_Network9a_10_150_L814 | 55 | n601 | 2190L: 4 | faithful (D) |
| D_Network9a_10_120_L814 | 75 | n601 | 2190L: 4 | faithful (D) |
| D_Network9a_10_120_L412 | 208 | n601 | 2190L: 4 | faithful (D), stretch |
| A_Network9a_22_100_L814 | 62 | n601 | 2190L: 4 | restriction: no depot returns |
| B_Network9b_22_1_L814 | 55 | n601 | 2190L: 2, 4808: 2 | two stations; restriction |
| C_Network9c_22_101_L814_n601 / _n601b | 60 | one of two | 2190L: 2, 4808: 2 | one-depot restriction |
| E_Network6a_16_10_L26-38_n551 / _n581 | 55 | one of two | 2190L: 2, 4808: 2 | network 2, one-depot restriction |
| D_Network9a_10_150_L814_plugs1_STRESS | 55 | n601 | 2190L: 1 | NOT faithful |
| D_Network9a_10_120_L412_plugscaled_STRESS | 208 | n601 | 2190L: 1 | NOT faithful (u_h x 208/760 -> 1) |

## 7. Exactness / validity argument

* The converter only writes input files. Each file is a deterministic function of the GERAD files and
  the documented formulas; `manifest.json` stores sha256 of every input and output. Nothing in the
  solver changes, so every certificate produced by `run_capacity_terminal_cg.py` on a converted instance
  is exactly what it is on Partille data: a certified capacity-LP bound **for the converted instance under
  our physics** (Sec. 5), plus a finite-pool MIP. It is not a bound for GERAD's original problem, because
  our physics relaxes the charging curve above 84.68 kWh and differs in the period grid.
* `--max-trip2trip-min` only filters `trip_trip` arcs inside `build_problem` (`build_dag(max_trip2trip=...)`).
  Without the flag the call is byte-for-byte the historical one (`problem_kwargs(None) ==
  {max_station_to_trip_wait_min: HORIZON_MIN}`; regression tests compare the adjacency and pin the CLI
  default to `None`) and the summary gains no key. With the flag the graph is a sub-graph, so CG
  certification remains exact for that sub-graph.
* Disabled stations are absent from the adjacency (tested), so their `null` plug entries never create rows.
* The replay audit reads finished `selected_routes.json` / `dive_selected_routes.json` files; it is never
  called by the driver and never feeds pricing, duals, bounds or the MIP. Its checks are labelled
  "diagnostic"; its GERAD cost is an estimate (it charges 2/min for every non-driving minute between the
  first trip start and the last trip end and for charger dwell; pull-in from a charger leaves at `cet`).
* Trip coverage: our master covers (>= 1); GERAD partitions (= 1). For any fixed column set the cover LP
  value is <= the partition LP value, so the certified LP bound is still a valid lower bound for the
  partition problem on our physics. The integer side is different: a covering selection may contain a
  trip twice, and dropping the duplicate can break beta (or need a station visit), so the fleet of a
  covering selection is NOT a GERAD-feasible fleet until duplicates are removed. The audit reports
  `uncovered_trips`, `overcovered_trips`, `extra_trip_visits`.
* `fleet_lower_bound` (audit, subset D only): minimum path cover of the trips where i -> j is allowed
  directly (build_problem arc and start_j - end_i <= beta) or through a station with at least one whole
  15-min period between arrival and the latest departure. Every GERAD schedule without mid-day depot
  returns covers its trips exactly once along such connections, so the value is a valid lower bound on
  GERAD's fleet for the trip subset (energy, plugs and v_d relaxed). It is not a bound on A-C, E-G, where
  GERAD can bridge a gap by a depot wait; the CLI then writes `null`.

## 8. Local validation (MacBook, Gurobi 12, 1 thread)

`python3 src/gerad_mdevsp.py validate <converted>` (SOC step 2.5, block 5, 41 SOC levels, beta 45,
start fee 0 as in the driver; one process per instance, wall time and peak RSS from `/usr/bin/time -l`).
Rows are generated from the committed `validation.json` files:

| instance | trips | packed arcs | capacity alternatives | build s | price, no duals s | price, 100 plug duals s | wall s | peak RSS GB |
|---|---|---|---|---|---|---|---|---|
| D_Network9a_10_150_L814 | 55 | 732,408 | 722,840 | 8 | 0.03 | 0.79 | 11 | 0.80 |
| A_Network9a_22_100_L814 | 62 | 993,571 | 982,605 | 11 | 0.05 | 0.78 | 13 | 0.81 |
| B_Network9b_22_1_L814 | 55 | 861,758 | 1,556,691 | 37 | 0.07 | 2.21 | 41 | 0.58 |
| C_Network9c_22_101_L814_n601b | 60 | 1,091,946 | 1,978,594 | 45 | 0.04 | 0.96 | 48 | 0.66 |
| E_Network6a_16_10_L26-38_n551 | 55 | 1,213,376 | 2,037,676 | 25 | 0.04 | 0.55 | 27 | 0.66 |
| D_Network9a_10_120_L814 | 75 | 1,464,615 | 1,448,543 | 21 | 0.05 | 1.76 | 24 | 0.73 |
| D_Network9a_10_120_L412 | 208 | 15,638,561 | 15,577,904 | 1522 | 1.69 | 5.86 | 1531 | 2.64 |

The 208-trip L412 subset has 15.6 M packed arcs (1.8x route-21 k5's 8.7 M), builds in 25 min on one
local core with 2.6 GB peak RSS, and prices in 1.7 s without and 5.9 s with 100 active plug-dual minutes
(451,555 window keys re-costed, 9.3 M arcs touched) -- the same regime as k5, so it is the right
stress instance for the integer side. Build time grows ~190x from 55 to 208 trips.

Three full local runs of the driver (`local_pilots/`, `--cg-seconds 1200 --dive-seconds 600 --mip-seconds 300`,
flat price, beta 45, fleet cap 60):

| run | CG | LP bound | dive | MIP | plug rows | GERAD audit (MIP selection) |
|---|---|---|---|---|---|---|
| D_Network9a_10_150_L814 (4 plugs) | certified in 12.5 s, 895 columns | 900,029.23 | integral in 4 steps, 9 buses | 9 buses, charging 29.23 = LP (gap 0) | 2 generated, 72 in MIP | 0 curve / 0 period-realisability / 0 SOC / 0 beta violations; no period-plug excess; **9 trips over-covered, 11 extra trip visits** (dive: 11); fleet LB 9; GERAD-cost est. 19,950 |
| ..._plugs1_STRESS (1 plug) | certified in 31.8 s, 1,135 columns | 900,029.23 | integral, 9 buses | 9 buses, gap 0 | 21 generated, 144 in MIP | as left, but **5 extra trip visits** (dive: 1) and one 15-min period (2190L:56) touched by 2 buses *as timed* (see (iii)) |
| D_Network9a_10_150_L814, TOU tariff `hourly_prices_transdev_sek.csv` | certified in 6.1 s, 655 columns | 900,011.25 | integral in 5 steps, 9 buses | 9 buses, charging 11.25 = LP (gap 0) | 2 generated | 0 curve / period / SOC / beta / plug findings; **11 extra trip visits** (trip 24 ridden 4 times); GERAD-cost est. 19,702 |

Observations: (i) on L814 subsets energy is not the binding resource -- every route has exactly one
charging stop, and the stops exist because in subset D a wait longer than beta = 45 min is only possible
through a station (GERAD has the same rule). Verified from the audits: every one of the 27 stops of the
three MIP selections sits in a station dwell of 340-477 min (the midday gap of line 814/815; dive
selections 318-466 min), each window is one 2.5 kWh grid step (1.62 min at 92.4 kW), and the realised
energy is 0-0.44 kWh per stop. Under GERAD's rules such a visit would hold a charger for at least one
whole 15-min period; our 1-minute rows charge it for 2 minutes -- the audit's period count is the place
to see this. (ii) Plugs do not bind even with one plug, so these subsets do not reproduce the integer
weakness seen on k5; the 208-trip L412 subset and the scaled-plug variant are the candidates for that
(cluster). (iii) Minute-level plug rows allow two buses inside one 15-minute GERAD period; the p1 audit
shows it for the windows *as timed*. With 340-477-min dwells the two stops can trivially be moved to
distinct periods, so this is a timing artefact, not evidence that the selection is GERAD-infeasible.
(iv) **Coverage (found in review).** All three MIP selections, and the dive selections, cover some trips
2-4 times: with route cost = 100,000 per bus + charging, riding an already-covered trip costs nothing
(it only uses energy, which does not bind here), so neither the LP nor the MIP has a reason to avoid it,
and it can replace a gap > beta that would otherwise need a station visit. GERAD's eq. (2) forbids it, so
the "9 buses" are not yet a GERAD-feasible fleet. Review checks (scripts not committed; re-runs of `pilot_local.sh` reproduced
the committed selections byte for byte): the GERAD-rule fleet lower bound (`fleet_lower_bound`, energy and
plugs relaxed) is **9** for D150-L814 and D120-L814 and **7** for D120-L412; an exactly-once MIP (`= 1`
rows, all plug rows) over the final column pool gives **10** buses for the 4-plug run (985 columns) and
**9** for the 1-plug run (1,855 columns, the dive added partition-friendly columns), against 9 for the
cover MIP on both. So 9 is GERAD-achievable on D150-L814 at least with the 1-plug pool, but the cover
master does not steer the pool or the MIP towards it. Use `extra_trip_visits == 0` as a precondition
before comparing fleets with GERAD.

## 9. Cluster pilots

Run from `src/` of this branch; `G=../data/external/gerad_mdevsp/converted`. After each run, audit:
`python3 gerad_mdevsp.py audit $G/<name> <out> --max-trip2trip-min 45` (and `--routes
dive_selected_routes.json`). Plugs are passed verbatim from each `plugs.json`. Read
`extra_trip_visits` (must be 0 before a fleet is compared with GERAD) and, on subset D,
`gerad_fleet_lower_bound` next to the selected fleet.

```bash
G=../data/external/gerad_mdevsp/converted
COMMON="--csv trips.csv --target 0 --fleet-cap 60 --charge-kw 92.382 --battery-kwh 100 --max-trip2trip-min 45"
# P1 faithful D, 55/75 trips, flat GERAD price, dive on (expected: minutes, gap 0 -- sanity / timing)
for N in D_Network9a_10_150_L814 D_Network9a_10_120_L814; do
  python3 run_capacity_terminal_cg.py --data-dir $G/$N --prices $G/$N/prices_gerad_flat.csv $COMMON \
    --plugs "$(cat $G/$N/plugs.json)" --cg-seconds 3600 --dive-seconds 1800 --mip-seconds 1800 --out out/gerad/$N
done
# P2 same instances under a TOU tariff (demand response; 27-hour curve, strict coverage holds)
N=D_Network9a_10_120_L814
python3 run_capacity_terminal_cg.py --data-dir $G/$N --prices ../data/hourly_prices_transdev_sek.csv $COMMON \
  --plugs "$(cat $G/$N/plugs.json)" --cg-seconds 3600 --dive-seconds 1800 --mip-seconds 1800 --out out/gerad/${N}_tou
# P3 stretch: 208 trips, faithful 4 plugs and scaled 1 plug (does the integer side weaken as on k5?)
for N in D_Network9a_10_120_L412 D_Network9a_10_120_L412_plugscaled_STRESS; do
  python3 run_capacity_terminal_cg.py --data-dir $G/$N --prices $G/$N/prices_gerad_flat.csv $COMMON \
    --plugs "$(cat $G/$N/plugs.json)" --cg-seconds 14400 --dive-seconds 3600 --mip-seconds 3600 --out out/gerad/$N
done
# P4 other subsets (restrictions: no depot returns / one depot): A, B (two stations), C (both depots), E
for N in A_Network9a_22_100_L814 B_Network9b_22_1_L814 C_Network9c_22_101_L814_n601 \
         C_Network9c_22_101_L814_n601b E_Network6a_16_10_L26-38_n551 E_Network6a_16_10_L26-38_n581; do
  FC=60; case $N in C_*) FC=30;; E_*) FC=50;; esac
  python3 run_capacity_terminal_cg.py --data-dir $G/$N --prices $G/$N/prices_gerad_flat.csv \
    --csv trips.csv --target 0 --fleet-cap $FC --charge-kw 92.382 --battery-kwh 100 --max-trip2trip-min 45 \
    --plugs "$(cat $G/$N/plugs.json)" --cg-seconds 3600 --dive-seconds 1800 --mip-seconds 1800 --out out/gerad/$N
done
```

Memory / build time: see Sec. 8 (local, single thread); request at least 2x the local peak RSS.
More instances: `./data/external/gerad_mdevsp/fetch_gerad_mdevsp.sh` then e.g.
`python3 src/gerad_mdevsp.py convert data/external/gerad_mdevsp/full/dataArticleJuliette/D/Test/<inst> <out> --lines 814,815`
(all 75 D Test instances x line pair 814/815 is a natural 75-instance sweep).

## 10. Literature mapping

| idea | source anchor | implemented as |
|---|---|---|
| instance set, splits, v_d, u_h | CPAIOR 2025 Table 1 (printed p.114); thesis Tableau 5.1 (p.37; its F = CPAIOR's G, CPAIOR's F is not in the thesis) | README table; `PAPER_FLEET_PER_DEPOT`, manifest `paper_fleet_per_depot`, `--fleet-cap` |
| file format and energy model | zip `readme.md` lines 6-12, 26-28 | `read_instance`, `trip_energy_kwh`, `deadhead_kwh` |
| 100 kWh, sigma_min 0, beta 45, delta 15, costs | thesis Tableau 5.2 (p.39); CPAIOR Table 2 (p.114) | module constants; `--battery-kwh 100 --target 0 --max-trip2trip-min 45` |
| concave piecewise-linear charging f(sigma_I, Lambda) | thesis p.37-38 (rates), Sec. 3.1 Fig. 3.1 (p.14-15); CPAIOR Sec. 2 (p.105, Montoya et al. 2017) | `curve_energy/curve_time/curve_deliverable`; first segment -> `--charge-kw 92.382`; audit `curve_ok` |
| station-period capacity rows sum g^{p,h}_s x_s <= u_h | CPAIOR (4) (p.106); thesis (3.3) (p.16); Ricard et al. 2025 paper.txt lines 144, 336 | our 1-minute plug rows (unchanged); audit `period_plug_violations` replays the 15-min version |
| single-depot / single-station subsets of Montreal lines | Ricard et al. 2025 paper.txt lines 753-763 (one line, 60/150/250 trips, `|D| = |H| = 1`), lines 788-793 (piecewise charger, 15-min intervals) | line-pair subsets, one depot at a time |
| random sub-instances of a real timetable | de Vos et al. TS 2024, de_vos_vor.txt lines 203-207 | line-pair subsets (structured rather than random, to keep full-day duties) |
| exactly-once trip coverage | CPAIOR eq. (2) (p.106); thesis (3.2) (p.16) | audit `uncovered_trips` / `overcovered_trips` / `extra_trip_visits` (our master only covers) |
| connection rules: trip->trip iff rho <= q^D_j - q^E_i <= beta; station visit must recharge over whole delta-periods | CPAIOR Sec. 2 (p.105) and Sec. 2.2 item 2; thesis Sec. 3.1 (p.14-15), Sec. 3.3 (p.16-17) | converter + `--max-trip2trip-min 45` (test: graph equals a raw-file oracle); `fleet_lower_bound` (subset D) |
| diving after CG (vehicle count first, fix columns) | Ricard et al. 2025 lines 696 ff.; CPAIOR Sec. 2.2 (p.106, Gerbaux's dive fixes the largest x_s) | existing `--dive-seconds/--dive-theta` used in the pilots |

## 11. Limitations and open items

* Not a comparison of objective values: GERAD's cost has deadhead/waiting terms our route cost lacks,
  and GERAD publishes subset averages only (e.g. 41.9 buses on ~687-trip D instances, thesis Tableau 5.3),
  never per-line results. Fleet size on full instances would need full-instance runs (687+ trips), which
  is beyond the current event network (Sec. 8 scaling).
* Coverage: the master covers (>= 1), GERAD partitions (= 1), and every committed selection rides some
  trips more than once (Sec. 8 (iv)). Fleet comparisons with GERAD need `extra_trip_visits == 0`. Two
  cheap follow-ups for the lead (driver changes, not made here): a third pool-MIP stage that minimises
  extra trip visits at the optimal fleet and charging cost (selection only; bounds and certificates
  unaffected; it would not have helped the 4-plug pool, whose best exactly-once selection needs 10
  buses), or an opt-in partition mode (`= 1` trip rows; trip duals then free in sign, so the
  pricer's handling of negative trip duals must be checked first).
* Our physics is optimistic above 84.68 kWh and uses a different charger time grid; the audit measures
  both, it does not repair them. A faithful concave charger would need SOC-dependent window lengths in
  `event_pricer_network` (`_best_charge_window` assumes constant kW) -- a pricer change, out of scope.
* Mid-day depot returns (A-C, E-G) and multi-depot choice are not modelled; those conversions are
  restrictions. Only subset D is structurally faithful.
* `--start-fee` bug at base `40c531a1`: `run_capacity_terminal_cg.py` sets
  `config.CHARGE_START_COST` from argv, then imports `run_terminal_energy_cg`, which resets it to 0, so
  the guard `if config.CHARGE_START_COST != args.start_fee: raise RuntimeError('start fee was not applied
  before imports')` fires for every non-zero fee (observed locally with `--start-fee 30`). The pricer
  modules have already bound the requested fee by then, so the guard, not the pricing, is wrong. Not
  fixed here (lead-owned driver); GERAD's 30 per recharge is therefore not applied.
* On the L814 subsets energy and plugs do not bind (Sec. 8); they validate the pipeline, not the
  integer-side improvements. Use P3 (L412) for that.
