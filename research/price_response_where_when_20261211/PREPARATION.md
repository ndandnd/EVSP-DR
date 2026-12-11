# Tariff and build preparation

`code/prepare_where_when.py` prepares a new private directory without submitting
jobs, invoking solvers, installing tariffs or modifying historical inputs. Run
`python3 code/prepare_where_when.py --help` for its path arguments. Local mirrors
and eventual native paths are separate inputs. Output must not already exist or
be inside the historical wave or frozen release.

The current experiment uses `--revised-station-study --recorded-energy-audit
<verified-audit.json>`. This creates schema `where-when-design-v2`: 50 initial
builds (all 45 time projections and five nonuniform place projections), followed
by 72 builds targeting ranked terminals. The 40 whole-grid place builds are held;
their tariffs remain evaluation-only controls. The legacy option without the
revision flag reproduces the superseded 90-build preparation for audit purposes.

The outputs are:

- `manifest_where_when_curve_giro_g0.json`: 50 initial builds, preserving the footprint
  template's scientific settings.
- `manifest_ranked_station_curve_giro_g0.json`: 72 subsequent builds, targeting
  the top one or two terminals at 25, 50, 100 and 200 percent.
- `design.json`: the `where-when-design-v2` collector contract with 93 tariffs per
  instance, four manifests, reviewed judge/helper hashes and mask metadata.
- `staged_prices/`: 837 CSVs and 837 shape sidecars, including reference tariffs.
- `deployment_bindings.json`: exclusive-create/verify instructions for prices
  and new data directories. Existing native targets may never be replaced.
- `preparation_receipt.json`: input/output hashes and native-check requirements.
  This receipt certifies preparation, not deployment or an experiment result.

The footprint/place/time grid is 0, 2, 5, 10, 15, 20, 25, 30, 35, 40, 50, 75,
100, 150 and 200 percent. Peaks retain 0, 10, 25, 50, 100 and 200 percent. New
place/time builds use 10, 25, 50, 100 and 200 percent. Ranked-terminal tariffs
use the full 15-level grid for evaluation. Existing flat and +100% anchors must
match numeric prices and original byte serialization. Missing intermediate
footprint CSVs can be reconstructed only against stored native judge price
hashes. Their native files must still be verified before use.

For missing intermediate footprint sidecars, `--native-reference-prices` and
`--native-reference-audit` accept an authenticated native overlay. The audit's
`errors` entries provide native `target` and `actual` hashes from a read-only
comparison; a failed comparison is not represented as a successful preflight.
Overlay bytes must match those hashes and their parsed family, level and shape
must equal the expected tariff. The output preserves native bytes and records
serialization-only versus nonphysical metadata differences. Anchors cannot be
overridden. A new native preflight remains required.

Place/time masks are exact projections of the existing footprint. The design
records subset/equality relations and empty or whole-grid masks. A whole-grid
place surcharge multiplies all electricity costs by one positive factor. With
unchanged feasibility and an electricity-only objective, the optimal schedule
set is unchanged; a different returned schedule may reflect ties or incomplete
optimization. No response pattern is assumed.

Ranked-terminal families `pS1` and `pS2` surcharge the top one or two terminal
chargers for all 25 hours. Rank is the exact Decimal sum of recorded GIRO seed
`charging_stops.kwh`, excluding PARX; equal totals are ordered by station ID.
Duration and power are not used. The original-data audit must match the seed
hashes, session counts, direct station totals and selected terminals. Each
selection records its share of terminal energy and, separately, its share of all
charging energy including PARX. These masks are nested and are not evidence of
geographic proximity or an optimal station intervention.

`source_baseline_exposures` is recorded GIRO source energy allocated by the
original integer-minute mask rule. It is not a curve-reoptimized neutral flat
baseline. The latter is explicitly pending common-pool costing. This
preparation establishes neither pool optimality nor whole-model optimality.

The producer checks frozen runner/validator/v7 source hashes, native judge/helper
consistency, input/seed/reference identities, native GIRO/PARX60 physics, and all
source-build tariff hashes. Scheduler dependencies/resources and deployment are
outside this program.

```sh
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s tests -p test_prepare_where_when.py -v
```

The 27 synthetic, solver-free tests cover both the retained legacy fixture and
the revised 50+72-build/837-price preparation,
input preservation, byte and numeric anchors, projection degeneracies, malformed
profiles, source/physics/helper/hash failures, native overlay semantics and
exclusive output creation, direct recorded-energy ranks, deterministic ties,
depot exclusion, distinct share denominators and original-source authentication.
