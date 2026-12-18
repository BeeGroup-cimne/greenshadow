# greenshadow manual: PV and agrivoltaics

This manual is about what greenshadow computes for photovoltaics on roofs and
on rural parcels, and, beside it, for wind (chapter 15). That covers the systems it lays out, the losses and costs
it applies, how it values each scenario, the light the crop keeps and the
rules it is checked against, and the grid connection it precomputes. It
describes what the code does. Where the code departs from the
[plan](../pv_systems_costs_agrivoltaics_plan.md), the code is right and the
manual says so.

| Chapter | Contents |
|---|---|
| [01 Overview](01_overview.md) | The chain, scenario names, the outputs and how to read them |
| [02 Modules](02_modules.md) | Module technologies (opaque, bifacial, semi-transparent) and formats |
| [03 Rooftop systems](03_rooftop_systems.md) | One card per roof system |
| [04 Parcel systems](04_parcel_systems.md) | One card per PV-field and agrivoltaic system |
| [05 Irradiance](05_irradiance.md) | The irradiance bases and the shading between rows |
| [06 Losses](06_losses.md) | The loss chain, from the plane of array to the connection point |
| [07 Costs](07_costs.md) | Capex and opex items, ranges, economies of scale |
| [08 Grid connection](08_grid_connection.md) | Grid data, levels, connection points, capacity; precomputed only |
| [09 Crop light and yield](09_crop_light_and_yield.md) | Light traced on the crop, crop calendars, shade response, `R`, the 40 % rule |
| [10 Compliance and selection](10_compliance_and_selection.md) | Frameworks, choosing the scenario, Pareto front, win rate |
| [11 Economics](11_economics.md) | Cash flows, NPV, IRR, LCOE, LER |
| [12 Worked examples](12_worked_examples.md) | A building and a parcel of Alpicat, start to finish |
| [13 Regions and data](13_regions_and_data.md) | Parcel, crop and grid sources of the four pilots |
| [14 Limitations](14_limitations.md) | What it does not do, what is provisional |
| [15 Wind potential](15_wind_potential.md) | The Global Wind Atlas per parcel, the reference turbine placed and valued over the area, its visibility, the pilots |
| [Appendix: parameters](appendix_parameters.md) | Every value of the PV and crop catalogues |

## How it is built

`python helpers/build_manual.py` generates every figure (in
[`docs/images/manual/`](../images/manual/)) and every table between
`<!-- BEGIN GENERATED: name -->` and `<!-- END GENERATED: name -->` markers.
It works from the catalogues and the library's functions. The text around the
tables is written by hand.

- **From the Alpicat run.** Figures and tables whose name ends in `_alpicat`
  are built from the outputs of the Alpicat run
  ([example_run_alpicat.md](../example_run_alpicat.md)). They are left as they
  are when that run is not on disk (`--alpicat DIR` says where it is).
- **The check.** `python helpers/build_manual.py --check` writes nothing. It
  fails when:
  - a chapter links a missing figure or a function that no longer exists;
  - a generated table differs from what the catalogues and the code give
    today;
  - a PV system of the library has no card.

  `tests/test_manual.py` runs the check.

Figures share one style:
- one colour per kind of system, from a palette safe for colour blindness:
  <span style="color:#0072B2">roof</span>, <span style="color:#D55E00">PV
  field</span>, <span style="color:#009E73">agrivoltaic</span>;
- units on the axes;
- 150 dpi PNG for plots and maps, SVG for the drawings.
