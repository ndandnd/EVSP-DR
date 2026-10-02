# GERAD MDEVSP instances (external benchmark) -- provenance

Fetched 2026-10-02 by Claude (Opus) for the EVSP-DR capacity-CG project. Converter, validation and
replay audit: `src/gerad_mdevsp.py`; full write-up: `docs/capacity_rebuild/gerad_mdevsp_bench.md`.

## Source

| item | value |
|---|---|
| landing page | <http://www.gerad.ca/~guyd/mdevsp.html> (redirects to https; a frameset -- the text is in `mdevsp-text.html`) |
| archive | <https://www.gerad.ca/~guyd/MDEVSP/dataArticleJuliette.zip> |
| archive size / sha256 | 22,391,800 bytes / `f825786c4939b12734dfe9c73fa213e0d03d9653f5fa5bb43653c6ddd3b47bfb` |
| archive content | 13,780 zip entries, 2,750 instances, 117 MB extracted; `readme.md` + 7 subsets A-G, each split Training / Validation / Test |
| page snapshot | `source_snapshot/` (`mdevsp.html` 8ac7a018..., `mdevsp-text.html` 041311db..., `mdevsp-head-en.html` 6b45808..., `menu-en2.html` b25b7dbd...) |
| format readme | `source_snapshot/readme.md` (verbatim from the zip) |

The page credits the instances to **Gerbaux, J., Cappart, Q., Desaulniers, G.**, "A machine-learning-based
column generation heuristic for electric bus scheduling", *Computers & Operations Research* 173 (2025)
106848, doi:10.1016/j.cor.2024.106848 (GERAD report G-2024-13; the report PDF is no longer served).
**Sabatier Montanaro, Jacquet, Cappart, Desaulniers**, "A Column Generation Heuristic for Multi-depot
Electric Bus Scheduling", CPAIOR 2025, LNCS 15763, pp. 103-118, doi:10.1007/978-3-031-95976-9_7, reuse
the same instances (their Sec. 4: "publicly available at https://www.gerad.ca/~guyd/mdevsp.html").
The project brief attributed the set to Gerbaux / Sabatier Montanaro / Desaulniers; the page itself names
only the Gerbaux et al. paper.

## Licence / terms

**None stated.** Neither the landing page, its frames, nor the zip's `readme.md` contains a licence,
terms of use or citation request beyond naming the paper. Treat as "publicly available research data,
cite Gerbaux et al. (2025)"; do not redistribute the full archive from this repository (we keep only the
six raw instances we convert, plus `fetch_gerad_mdevsp.sh` to re-download and sha256-verify the rest).

## Parameters not in the zip (where they come from)

The zip's readme gives the file format, the deadhead cost (4 per minute) and the energy model (speed
18/60 km/min, 1050 Wh/km moving, 11000/60 Wh/min idle inside a scheduled trip). Everything else was
taken from two openly available documents (not committed; URLs + hashes):

* J. Gerbaux, *Resolution heuristique par generation de colonnes et apprentissage automatique du probleme
  d'horaires d'autobus electriques*, master thesis, Polytechnique Montreal, 2023,
  <https://publications.polymtl.ca/53409/1/2023_JulietteGerbaux.pdf> (sha256
  `f8c0e11ce2a32f78aabe5ee0e7862480f99f9637bd7f1ff2204000c1176ff87a`).
  Tableau 5.1 (printed p.37): subsets A-F (the thesis's F, 2600 trips, is CPAIOR's G; CPAIOR's F is new); Tableau 5.2 (printed p.39): 18 km/h, **battery 100 kWh**,
  sigma_min = 0, 1050 Wh/km, 11000 Wh/h, **delta = 15 min**, **beta = 45 min**, costs 1000 / 2 / 4 / 2 / 30 / 30;
  printed p.37-38: **charging rate 1539.7 Wh/min for 0-55 min, 716.0 for 55-69 min, 240.5 for 69-91 min**
  (time measured from an empty battery); Sec. 3.1 (p.14-15): buses start full, charging durations are
  whole multiples of delta, gamma = 30 min minimum depot stay, a station visit must charge.
* CPAIOR 2025 proceedings volume via UCLouvain DIAL,
  <https://research.dial.uclouvain.be/bitstreams/c2a27adb-c2db-4241-8dea-1250f7be0b5a/download>
  (whole LNCS 15763 volume, sha256
  `4d6177c6e8b1de1d131ce517c51699156bddbee6f308416a21dd1b181672263e`; chapter on printed pp.103-118). Sec. 2 (p.105):
  piecewise-linear concave charging, delta-periods, beta, gamma; model (1)-(5) with station-period rows
  (4); Table 1 (p.114): subset sizes, v_d, u_h, splits; Table 2 (p.114): cF = 1000, cW = 2, cT = 4,
  cR = 30, cH_F = 30, cH_V = 2, sigma in [0, 100], beta = 45, gamma = 30, delta = 15.

| subset | network | depots | stations | trips avg (min-max) | v_d (paper) | u_h | depot returns | instances (train/val/test) |
|---|---|---|---|---|---|---|---|---|
| A | 1 | 1 | 1 | 687 (568-893) | 60 | 4 | yes | 500 (350/75/75) |
| B | 1 | 1 | 2 | 687 | 60 | 2 | yes | 500 |
| C | 1 | 2 | 2 | 687 | 30 | 2 | yes | 500 |
| D | 1 | 1 | 1 | 687 | 60 | 4 | **no** | 500 |
| E | 2 | 2 | 2 | 787 (669-880) | 50 | 2 | yes | 500 |
| F | 2 | 2 | 2 | 1336 (1152-1474) | 70 | 3 | yes | 200 (140/30/30) |
| G | 2 | 2 | 2 | 2600 (2374-3115) | 200 | 5 | yes | 50 (35/7/8) |

`depots.txt` lists **200** buses for every depot of every subset ("default number of available buses");
the papers' v_d column above is what the experiments used. `recharge.txt` charger counts match u_h.

## Exact file format (verified on all 2,750 instances, 2026-10-02)

All times are integer minutes from midnight; every line ends with `;`.

* `depots.txt`: `{depot node};{buses};` -- e.g. `n601;200;`
* `recharge.txt`: `{station node};{chargers};` -- e.g. `nr1;4;`
* `voyages.txt`: `{trip id};{departure node};{departure min};{arrival node};{arrival min};{line};` --
  e.g. `B0;n3300440;120;n3102204;151;410;`. Real line n appears as lines 2n and 2n+1 (one per direction).
* `hlp.txt`: `{from node};{to node};{minutes};0;` -- complete square matrix over depots, stations and
  terminals (9-24 nodes); complete and **symmetric** in all 2,750 instances; zero entries occur between distinct nodes
  (co-located terminals; in C the second depot `n601b` is 0 min from station `nr1`).
* Network 1 (A-D): 7 terminals, lines 410-413, 416, 417, 814, 815 (four real lines; there is no 414/415);
  trip durations 25-41 min, of which 12-28 min
  are "idle" (arrival - departure - hlp). Network 2 (E-G): 20 terminals, 20 line directions; durations
  6-47 min; in-trip idle >= 2 min everywhere. Over all 2,750 instances: first departure 120 min, last
  arrival 1474 min (< our 1560-minute horizon); every depot line says 200 buses.
* Energy (readme): trip kWh = hlp(dep, arr) * 0.3 * 1.05 + (arr - dep - hlp(dep, arr)) * 11/60;
  deadhead kWh = minutes * 0.315.

## What is in this directory

* `source_snapshot/` -- landing-page frames and the zip's `readme.md`.
* `raw/<subset>/Test/<instance>/` -- unmodified files of six Test instances: D/Network9a_10_120,
  D/Network9a_10_150, A/Network9a_22_100, B/Network9b_22_1, C/Network9c_22_101, E/Network6a_16_10.
* `converted/<name>/` -- outputs of `python3 src/gerad_mdevsp.py convert ...` (trips.csv, Ref_dict.csv,
  par_ref_dhd.csv, prices_gerad_flat.csv, plugs.json, manifest.json with the full mapping, sha256s and
  recommended driver flags; `validation.json` where the local build/price check was run).
  `*_STRESS` directories override GERAD's charger counts and are **not faithful**.
* `fetch_gerad_mdevsp.sh` -- re-download + sha256 check + extract into `full/` (git-ignored).
