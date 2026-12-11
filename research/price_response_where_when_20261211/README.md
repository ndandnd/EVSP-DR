# Where and when charging prices change

This pipeline compares six electricity-price patterns on nine fixed five-bus instances, using a common collection of trip plans and the same charging physics. It leaves the historical constant-power study and the ongoing footprint study unchanged. Native inputs, schedules, manifests, solver logs and deployment records are private; this directory contains the reproducible collection and analysis code.

The station-hour footprint is projected onto stations (all hours at those stations) or hours (all stations at those hours), and compared with morning, midday and evening price windows. The first stage has 45 hour-projection builds and five non-uniform station-projection builds; 40 uniform station-projection builds are omitted. A second stage has 72 builds targeting the top one or two terminal chargers by recorded charging energy, at four surcharge levels. The depot is excluded from that ranking. All plans are evaluated on 93 price-pattern/level combinations per instance. Only exactly-once, five-bus, physically accepted plans with proved fixed-sequence charging costs across the entire grid enter the released comparison. A missing or unresolved candidate remains visible and blocks release; it is not silently dropped.

The terminal charging curve follows the reviewed GIRO step curve. The depot remains at constant 60 kW. Other settings are 240 kWh batteries, 36 kWh reserve, full initial charge, no charging-session fee or setup time, and a 57-minute waiting limit. Generation uses the frozen curve3 runner; joint charging uses the frozen v7 judge. These are finite collections of heuristic trip plans, not globally optimal vehicle schedules.

## Interpretation

- A station projection covering every charger is a uniform-price control. Uniform scaling preserves the exact minimum-electricity schedule set. Search and tie differences are not evidence of station substitution.
- The main comparison uses one price-neutral flat plan and one canonical flat schedule across price patterns. The historical price-pattern-specific tie rule is retained as a sensitivity check.
- Adjacent-interval distance/price slopes, normalized interval sensitivity, and changes from the flat baseline divided by the total price increase are separate measurements. A declining baseline average does not establish saturation.
- The bill-normalized slope uses the bill increase of the same fixed trip plan with charging reoptimized. Plotting against that bill increase compares observed points; it does not create an exact equal-bill-shock experiment between grid points.
- The charging-location figure accounts for changes between selected schedules. It is not a unique causal allocation of energy when charging solutions tie. Energy balance includes changed deadhead and terminal energy.

## Execution and verification

1. Prepare and authenticate price files and the private design using `code/prepare_where_when.py`; see `PREPARATION.md`.
2. After all registered generation attempts end, run `code/collect_where_when_v7.py` per instance. It repairs repeated service, retains origins, and checkpoints authenticated native costing cells.
3. Run `code/adapt_where_when.py`. It independently authenticates the common plan collection, physical acceptance and complete price grid before exporting the analysis format.
4. Run `code/analyze_where_when.py`. Figures are released only after its independent recount passes. Synthetic test outputs are not research results.

Run portable tests with `python -B -m unittest discover -s tests -p 'test_*.py' -v`. The collector tests use the frozen sibling release by default; `WHERE_WHEN_FROZEN_RELEASE` supplies its authenticated native location.
