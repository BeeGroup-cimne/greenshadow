# Rooftop PV: modules and strings on the roof planes

How `greenshadow.dimensionate.plan_pv_strings_in_buildings` fills each
detected roof plane with modules, values each module against the annual
irradiation, wires the survivors into strings and sums them per building -
once per mounting scenario, so the scenarios can be compared side by side.

```python
modules, summary = gs.plan_pv_strings_in_buildings(
    roof_planes,                                   # detect_roof_planes(_tiled)
    poa_basis_path=".../annual_solar_exposure_fourier_poa.tif",
    annual_energy_path=".../annual_solar_exposure_total.tif",
    dsm_path="dsm_no_vegetation_roofs.tif",        # refined roof DSM
    latitude_deg=41.67,
    output_path="pv_modules.gpkg",
    output_summary_path="pv_building_summary.csv")
best = summary[summary.scenario == "best"]
```

Inputs: the roof planes of [roof_inference.md](roof_inference.md) and the
irradiation rasters of [solar_energy.md](solar_energy.md), both built on the
DSM **with** vegetation, since the trees around a roof stay.

## 1. Mounting regimes: ICAEN's criteria

The mountings and the rules for which faces take modules follow ICAEN's
*Criteris per al màxim aprofitament fotovoltaic de les cobertes dels
edificis* (2023) and its 2025 update: the most energy per m² of roof, not
the most per module. The planner's defaults apply them:

| ICAEN criterion | In the planner |
|---|---|
| Pitched roofs (over 5°): modules flush with the roof, never a rack that tilts or turns them towards the South | `coplanar` on every plane over `flat_slope_threshold_deg` (5°) |
| North-facing pitched roofs are worth equipping up to 20-25° (over 1,000 equivalent hours in Catalonia) | planes facing outside `allowed_azimuth_range` (90-270°) are kept up to `north_max_tilt_deg` (25°) |
| Flat roofs: double orientation first, up to 20° without shading gaps, standard structures at 10-15° | `tent_10`, `tent_15` (`tent_tilts`) |
| Modules aligned with the roof, not due South (up to 10 % more modules, +9 % energy) | racks face the side of the building nearest the South; tent ridges follow either axis of the building, the one that fits more wins |
| Single orientation: low tilt, ideally about 10°, at least 5° to wash clean | `rack_05`, `rack_10`, `rack_15` (`flat_tilts`); 0° is no longer swept |
| Rows free of shade four hours at the winter solstice | rack pitch from `row_shadow_factor` (`row_shading_hours`=4) |
| 5-10 % of the roof clear along the facades (wind) | a band of even width, `facade_clear_fraction` (5 %) of the building's roof |
| 5-8 % of the array in maintenance aisles | a `tent_aisle_m` (0.6 m) aisle every `tents_per_aisle` (4) tents, about 7 %; the rack spacing is wider |
| Smaller modules fill a roof better | the three module sizes, one per building, the one yielding most |
| Fill the roof even when the export is limited, oversizing the field | the roof's whole capacity is planned; the 100 kW export cap is precomputed beside it (§5) |

| Regime | Planes | Orientation | Irradiation read from | Rows |
|---|---|---|---|---|
| **Coplanar** | inclined | the roof's own tilt and azimuth | `total` raster: it already measures direct + diffuse on that surface (Wh per pixel → Wh/m²) | edge to edge; never self-shade |
| **Racks** (single orientation) | flat | the side of the building nearest the South (both sides of a building turned 45°), at each tilt of `flat_tilts` (5, 10, 15°) | `fourier_poa` basis, reconstructed at the rack's tilt and azimuth | spaced so that no row shades the next in the `row_shading_hours` (4) around winter-solstice noon |
| **Tents** (double orientation) | flat | two modules back to back on a ridge along either axis of the building, at each tilt of `tent_tilts` (10, 15°) | `fourier_poa` basis, each face at its own azimuth | tents side by side; a `tent_aisle_m` (0.6 m) aisle every `tents_per_aisle` (4) tents, laid as an even gap |

The building's axis is the side of the minimum rotated rectangle of all its
planes (`building_axis_deg`). `flat_azimuth_deg` fixes every rack's azimuth
and ridge instead - 180 gives the racks due South and East-West tents of
before 2026-11.

The rack spacing is the longest shadow a row casts behind it, across the
rows, between 10:00 and 14:00 solar time on 21 December. At Alpicat
(41.7° N) a South row needs 2.51 m per metre of height (2.16 at noon, the
rule before 2026-11, still available as `row_shading_altitude_deg`); the
share of a flat roof the spacing takes comes out at 18, 30, 47 and 63 % at
5, 10, 20 and 35°, where ICAEN's table 4.2 has 20, 33, 49 and 62 %. A row
turned towards the morning or the afternoon sun needs more (2.76 facing
South-East). `allowed_azimuth_range=None` keeps every face, North ones of
any slope too.

## 2. Packing

* **What may be packed.** With `buildable_areas` - the `usable_area` of
  [roof_obstacles.md](roof_obstacles.md), which the pipeline passes - each
  plane's usable area is packed as it is: obstacles found in the LiDAR
  returns and the sky view factor, their setback, the roof-edge setback and
  the fragments too small for a module are already out. Without it the
  plane polygon is shrunk by `setback_m` (access, wind uplift), and DSM
  pixels more than `obstacle_residual_m` (0.15 m; None skips this) off the
  fitted plane are cut out as clutter when `dsm_path` is given - on the
  refined roof DSM, which has flattened most of it.
* **Facade band.** Either way, the building's roof - its planes fused - is
  shrunk until `facade_clear_fraction` (5 %) of it is a band along the
  facades, and the planes keep what lies inside: about 0.1 m on a house,
  1 m on a large warehouse, ICAEN's 5-10 % against the wind at the edge.
* A grid of module cells, oriented along the plane's aspect (coplanar) or
  the building's axis (racks and tents), is laid fully inside the polygon. Its origin is swept
  over `phase_steps × phase_steps` sub-pitch offsets and the arrangement with
  the most modules wins - a half-cell shift is often worth a row.
* Each candidate size of `modules` (`DEFAULT_MODULES`: the standard 2382,
  2278 and 1762 × 1134 mm formats, at the catalogue's TOPCon efficiency of
  0.23 - 621, 594 and 460 Wp) is tried, and **one size per building** is
  kept, the one yielding most, so a building is not fitted with three
  models. Until 2026-11 they were 2.30, 2.20 and 1.78 × 1.14 m at 0.21.
* Cells are ordered in serpentine, so consecutive modules of a string are
  neighbours.

## 3. Valuing, filtering, wiring

* Each module's annual POA is sampled under its footprint;
  energy = POA × area × `module_efficiency` (0.21) × the loss chain of its
  orientation ([pv_losses.md](pv_losses.md): coplanar modules
  semi-integrated, racks free-standing, small string inverters; transformer
  and line only on a building over 100 kW AC); peak power from the spec or
  from area × efficiency at STC. The summary reports `p_ac_kw`,
  `pr_equivalent` and every `loss_*`. The old single `performance_ratio`
  (0.80) is still accepted, deprecated.
* **Shade filter.** A module is dropped when its POA is below `min_poa_ratio`
  (0.7) of the best module **on the whole building**, not of its own plane:
  one threshold per building removes the skirt a chimney darkens and the
  faces a neighbour overshadows all winter, instead of keeping the least bad
  modules of a hopeless plane.
* **Strings** of `string_size` (18) modules, the last one as short as
  `min_string_size` (1) allows. `string_size=None` wires each plane as one
  string, dropping the electrical grouping.
* `objective="energy"` (default) maximises annual kWh off the roof -
  ICAEN's objective - which on a flat roof usually means tents or the
  lowest rack; `"specific_yield"` maximises kWh/kWp, for when modules or the
  inverter are the constraint.

The Catalan pipeline asks for **roof capacity**, not a wiring design:
`string_size=None`, `min_poa_ratio=None`, `setback_m=0.05`,
`phase_steps=5`, and the usable area of the roof obstacle stage as
`buildable_areas` (its setbacks then replace `setback_m`); the mountings and
which faces take modules are ICAEN's, the planner's defaults. Until 2026-11
it also passed `allowed_azimuth_range=None`, equipping North faces of any
slope. Override them with `PipelineConfig.roof_pv_options`.

## 4. Scenarios and outputs

Every mounting costed survives as a **scenario**: `coplanar` (inclined
planes), `rack_05`, `rack_10`, `rack_15` (racks on flat planes), `tent_10`
and `tent_15` (tents on flat planes), and `best`, the per-plane optimum -
the only scenario that covers a whole roof that has both kinds of plane.
Racks and tents are keyed by tilt alone: their azimuth follows each building
and is in the modules' `azimuth_deg`. Before 2026-11 they were
`south_00` ... `south_35` and `ew_10`, `ew_15`.

* `pv_modules.gpkg`: one layer per scenario (`poa_coplanar`, `poa_rack_05`,
  ..., `poa_best`), one polygon per module with its plane, string,
  `poa_kwh_m2`, `energy_kwh` and `peak_kw`. The file is rewritten from
  scratch, so a scenario that disappears leaves no stale layer.
* `pv_building_summary.csv`: per building and scenario - `module_name`,
  `n_modules`, `n_strings`, `peak_kw`, `energy_kwh`,
  `specific_yield_kwh_kwp`, `roof_area_m2`, `buildable_area_m2`,
  `module_area_m2`, `coverage_ratio`, the loss chain (`p_ac_kw`,
  `pr_equivalent`, `loss_*`), and in the pipeline the costs of §5. Areas
  are measured on the roof surface, so pitched roofs are not
  under-reported.

Both frames are long: a building appears once per scenario. **Filter to one
scenario** (usually `best`) before summing.

Alpicat, 2023 weather with the loss chain, the pipeline's capacity
settings and ICAEN's criteria (full run of 2026-11-25): 112,695 modules on
1,338 buildings in `best`, 53.1 MWp, 67.4 GWh/year (1,270 kWh/kWp); 90 %
of it in 1762 mm modules. Central capex 34.4 M€ (0.65 €/Wp): homes
0.73 €/Wp with a median LCOE of 66 €/MWh, farm buildings 0.58 and 56,
industrial 0.50 and 53. Flat roofs alone: `tent_15` 14.5 GWh on 489
buildings, `rack_05` 14.0 GWh on 546, both at a median LCOE of about
80 €/MWh. Before ICAEN's criteria (2026-11-09): 116,658 modules,
54.5 MWp, 69.3 GWh/year, 35.3 M€ - flat 0° modules won most flat roofs;
the facade band takes about 0.9 GWh of the difference and the North faces
over 25° 0.2 GWh.

`n_workers` plans buildings in forked processes; the output does not
depend on it.

## 5. Costs

`greenshadow.rooftop_economics.value_rooftop_scenarios(modules, summary,
building_uses=..., economics=...)` costs every building scenario from the PV
catalogue; the pipeline writes the result as `pv_building_summary.csv`.

* **Rooftop systems** (`ROOFTOP_SYSTEMS`): `roof_coplanar_tile`,
  `roof_coplanar_sheet` (coplanar modules on a tiled or a sheet roof),
  `roof_flat_south` (racks) and `roof_flat_ew` (tents), each with its
  structure cost. A `best` roof mixing mountings is costed by the share of
  its kWp on each (`rooftop_systems` lists them).
* **Building use** (`building_uses`, the cadastre's `building_use`; the
  Catalonia pipeline takes it from hypercadaster_ES, the cadastral building
  each roof overlaps most): homes and services are tiled, farm and
  industrial buildings sheeted; homes take all-black modules and the
  residential labour rate, the rest plain modules and the commercial rate.
  Without a use a roof is tiled and residential up to 30 kWp.
* **Items**: modules with the installer's margin, inverters by size (small
  strings up to 30 kW AC), structure, electrical BOS, work at height and
  labour, soft costs; O&M, insurance and the inverters' replacement in year
  13. Margin, labour and soft costs grow per Wp on a small roof.
* **Outputs**: `use_class`, `roof_cover`, `rooftop_systems`, `capex_*_eur` by
  item, `capex_eur`, `capex_eur_wp`, `opex_*_eur_year`,
  `inverter_replacement_eur`, `lcoe_eur_mwh`, and `capex_eur_low` / `_high`,
  `lcoe_eur_mwh_low` / `_high` at the ends of every cost range.

There is no self-consumption in this iteration - no load profiles, no
avoided purchases, no NPV: capacity, cost and LCOE. The LCOE uses the
discount rate, life and degradation of `parcel_pv.Economics`.

With a grid (`grid=`; the pipeline passes its own) each scenario's
connection is precomputed as a building ([grid_connection.md](grid_connection.md)):
through the building's supply up to 15 kW AC, then a low-voltage run to the
network, and above 100 kW a step-up substation and a buried 25 kV line -
and, beside it, the export capped at 100 kW (`cap_*`). The columns are
information for whoever assesses a selection of buildings; the costs and
the LCOE stay the plant's.

## 6. Limitations

* Coplanar modules take the plane's irradiation as sampled from the `total`
  raster; temperature, incidence angle and clipping are those of an unshaded
  module of the same orientation class, not of each module's own hours.
* Racks and tents follow the building's minimum rotated rectangle, which
  on an L-shaped or irregular building may follow one wing only; ballast
  loads are not checked.
* No consumption profile: ICAEN turns a building at 45° towards the South-
  East or the South-West by when it uses its energy; the planner tries both
  and keeps the one yielding most. Rooftop oversizing against an export
  limit (ICAEN §5) is not planned: the roof is filled, and the cap is
  reported beside it.
* Costs without self-consumption: LCOE, not NPV. Without a grid the
  connection is not costed.
* Without `buildable_areas`, clutter removal depends on the refined roof
  DSM, which has flattened most of it; regularized facets
  (`regularize_roof_planes`) are optional and not used by the pipeline.
