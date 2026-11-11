# PV fields and agrivoltaics on rural parcels

How `greenshadow.parcel_pv.plan_parcel_pv_scenarios` lays out every PV and
agrivoltaic scenario on every agricultural parcel, costs it over the
project's life against what the parcel earns today, and picks each parcel's
best.

```python
scenarios, best, tables = gs.plan_parcel_pv_scenarios(
    sigpac_parcels,
    poa_basis_path=".../annual_solar_exposure_no_vegetation_fourier_poa.tif",
    vertical_basis_path=".../..._no_vegetation_vertical_basis.tif",
    tracking_basis_path=".../..._no_vegetation_tracking_basis.tif",
    crop_rows=crop_row_lines,                       # detect_crop_rows
    vegetated_basis_path=".../annual_solar_exposure_fourier_poa.tif",
    economics=gs.Economics(), criterion="npv", latitude_deg=41.67,
    output_path="parcel_pv.gpkg", output_summary_path="parcel_pv_scenarios.csv")
```

The module docstring of `greenshadow/parcel_pv.py` explains the reasoning in
full. The irradiation of trackers and vertical fences, and the shading
between their rows, are in
[pv_tracking_irradiance_plan.md](pv_tracking_irradiance_plan.md).

## 1. Inputs and which basis for what

| Input | Built on | Used for |
|---|---|---|
| `poa_basis_path` (`fourier_poa`) | DSM **without vegetation** | Every new layout: a field clears the parcel, so today's trees will not shade it |
| `vertical_basis_path`, `tracking_basis_path` | same hillshades | Vertical fences, single- and dual-axis trackers; a system whose basis is missing is skipped, never costed on the wrong one |
| `vegetated_basis_path` (`fourier_poa`) | DSM **with** vegetation | Tables down the alleys of an existing plantation, which stand among its trees |
| `crop_rows` | `detect_crop_rows` | Agrivoltaics built into the rows already planted |

Parcels are filtered to agricultural SIGPAC uses, identified by the SIGPAC
7-tuple (or `parcel_id_column`) and reprojected to the basis CRS. Parcels
under `min_parcel_area_m2` (2,000 m²) are not laid out.

## 2. Scenarios

A scenario is a mounting system, a row direction and a pitch - and, for
agrivoltaics, the crop that sets the pitch. Its name is the same on every
parcel (`pv_fixed_EW_8.9m`, `apv_overhead_NS_6.0m_forage`,
`pv_dual_axis_points_21x23m`, `apv_rows_overhead_k1` ...), so one layer
compares all parcels.

### Mounting systems (`DEFAULT_SYSTEMS`)

| Key | Kind | Mounting | Clearance | Structure (catalogue) | Module | Flat capex €/Wp | Flat opex €/kWp·yr |
|---|---|---|---|---|---|---|---|
| `pv_fixed` | PV field | fixed, 2 portrait across; S 30° on E-W rows, E/W tent 10° on N-S rows | 0.8 m | `structure_ground_fixed` | mono | 0.55 | 12 |
| `apv_grazing` | agrivoltaic | as `pv_fixed`, sheep under the panels | 1.2 m | `structure_grazing` | mono | 0.58 | 10 |
| `apv_overhead` | agrivoltaic | overhead, 1 across, S 20°, crop underneath, bifacial gain 7 % | 4.5 m | `structure_overhead_high` | bifacial | 0.95 | 15 |
| `apv_interspace` | agrivoltaic | fixed, 1 across, crops between rows | 0.8 m | `structure_ground_fixed` | mono | 0.62 | 13 |
| `pv_single_axis` | PV field | horizontal N-S tracker, GCR 0.35, backtracking | 1.5 m | `structure_single_axis` | mono | 0.62 | 14 |
| `pv_dual_axis` | PV field | 5 × 6 landscape per tracker, on a lattice ≥ 21 × 23 m | 1.0 m | `structure_dual_axis` | mono | 0.78 | 18 |
| `apv_single_axis` | agrivoltaic | N-S tracker over wide rows, pitch set by the crop | 2.4 m | `structure_single_axis` | mono | 0.70 | 15 |
| `apv_vertical_bifacial` | agrivoltaic | vertical fence, 2 landscape high, bifaciality 0.75 | 0.8 m | `structure_vertical_bifacial` | bifacial | 0.75 | 13 |
| `apv_rows_overhead` | agrivoltaic | overhead over every existing crop row | 4.5 m | `structure_overhead_high` | bifacial | 0.95 | 15 |
| `apv_rows_alley` | agrivoltaic | tables down every existing alley | 0.8 m | `structure_ground_fixed` | mono | 0.62 | 13 |
| `apv_overhead_st` | agrivoltaic | as `apv_overhead`, semi-transparent modules (30 % between the cells) | 4.5 m | `structure_overhead_high` | semi-transparent 30 | 1.25 | 15 |
| `apv_overhead_low` | agrivoltaic | overhead for low permanent crops and vegetables | 2.75 m | `structure_overhead_low` | bifacial | 0.75 | 14 |
| `apv_overhead_tracking` | agrivoltaic | overhead N-S tracker, agricultural priority ([crop_light.md](crop_light.md) §7) | 5.0 m | `structure_overhead_tracking` | bifacial | 1.10 | 16 |
| `apv_rows_overhead_st` | agrivoltaic | semi-transparent overhead over every existing crop row (in place of the hail net) | 4.5 m | `structure_overhead_high` | semi-transparent 30 | 1.25 | 15 |

The costs are the PV catalogue's, item by item (§5); the flat €/Wp and
€/kWp·yr are what `cost_model="flat"` uses instead, the costs before the
catalogue. Each system at a reference size, with its costs by item:
[pv_catalogue_table.md](pv_catalogue_table.md). The module is the 2382 ×
1134 mm standard format (`DEFAULT_MODULES[0]`) at the catalogue's TOPCon
efficiency (0.23); a semi-transparent module makes that times its opaque
share (0.7 at 30 % transmittance) and the crop gets the light it lets
through. The last four systems (phase F5) are laid out only with the traced
agronomy (`traced_only`).

* **Directions.** Synthetic rows run North-South (modules split East/West)
  and East-West (modules facing South), on the basis raster's own grid
  (grid North differs from true North by under 2° in Catalonia).
  Single-axis trackers are laid on N-S rows only. Dual-axis trackers stand
  on lattice points spaced until their neighbours cost them at most
  `tracker_max_shading_loss` (2 %) of the beam.
* **Pitch.** A PV field takes the closest pitch at which no row shades the
  next at winter-solstice noon; an agrivoltaic system takes the pitches its
  crop allows (machinery width, or light for overhead structures).
* **Existing rows.** On a parcel with detected rows, `rows_*` systems follow
  each block's own direction and spacing: over every crop row, or down every
  alley that still leaves `tractor_lane_m` (2 m) beside the table, its
  buffers and the canopy. The table is narrowed, turned to landscape and
  laid flatter until it fits.
* Rows stop `setback_m` (5 m) inside the parcel and pieces shorter than
  `min_row_length_m` (20 m) are dropped.

### Crops

The crop catalogue `greenshadow/data/crops.yaml` ([crop_light.md](crop_light.md)
§2) by default; with `agronomy="legacy"`, `DEFAULT_CROPS`:

| Crop | Margin €/ha·yr | Shade threshold | Slope | Pitches (m) |
|---|---|---|---|---|
| Rainfed cereal | 300 | 0.10 | 0.9 | interspace, single axis, vertical 10-12; overhead 7 |
| Forage | 500 | 0.15 | 0.6 | interspace, single axis, vertical 8-10; overhead 6-8 |
| Leafy vegetables | 3,000 | 0.25 | 0.5 | interspace 6-8; overhead 5-7; single axis 8-10 |
| Berries | 6,000 | 0.30 | 0.4 | overhead 5-7 |
| Vineyard | 1,500 | 0.25 | 0.4 | interspace 7.5-9 |
| Sheep grazing | 80 | 0.30 | 0.3 | grazing under a field |

## 3. Energy

Each table's annual POA is reconstructed from the basis under it, for its
orientation; energy = POA × module area × `module_efficiency` (0.21) ×
the loss chain, × (1 + bifacial gain), × the layout's row-shading factor for
trackers and fences. Albedo 0.2. The loss chain - soiling, incidence angle,
temperature, LID, mismatch, cables, inverter, clipping, availability, and
the transformer and medium-voltage line of a plant over 100 kW AC - is
described in [pv_losses.md](pv_losses.md); every scenario reports its
`p_ac_kw`, `pr_equivalent` and `loss_*`. The old single
`performance_ratio` (0.80) is still accepted, deprecated.

## 4. What the farm keeps

By default (`agronomy="traced"`, [crop_light.md](crop_light.md)) the light
each layout leaves the crop is traced across the rows over the crop's
months, the crop is the one the parcel's land use declares
(`crop_assignment="declared"`, from `greenshadow/data/crops.yaml`), its yield
answers to the light strip by strip in a central and a pessimistic
response, and the parcel's relative production `R` - over the whole parcel -
decides the 40 % rule (`agri_loss_limit_ok`), the frameworks'
`compliant_*` flags and `best_compliant`, the best scenario that keeps the
farm (layer `ppv_best_compliant`).

With `agronomy="legacy"`, as before: the crop's response to shade is
piecewise linear (Laub et al. 2022): no
loss up to `shade_threshold` of radiation reduction, then `shade_slope` of
relative yield per unit beyond it. The reduction is a first-order estimate
from the share of ground under panels, not a ray trace:

| Layout | Cropped share of the rows' ground | Radiation reduction |
|---|---|---|
| Overhead, grazing | `1 − land_loss_frac` (posts) | ground cover of the panels |
| Interspace, trackers | strip between tables and their buffers | half the ground cover |
| Vertical fence | strip between fences and their buffers | `0.6 · height / pitch` (≈ 75 % light kept at 8 m) |

The crop keeps the parcel outside the buildable area too. The farm's
margin is `gross_margin × relative_yield × cropped area`, and existing-row
scenarios keep the crop already growing, with its shade response by SIGPAC
use (`SIGPAC_USE_SHADE_RESPONSE`).

## 5. Valuation and ranking

`project_cashflows` over `Economics` (real terms):

| Field | Default |
|---|---|
| `electricity_price_eur_mwh` | 40 (Spanish solar capture price, 2025) |
| `price_mode` | `"fixed"`; `"capture"` values each scenario at what its hourly output captures of the day-ahead prices given as `prices=` (`greenshadow.prices`; manual, chapter 11) |
| `price_escalation` | 0 |
| `discount_rate` | 0.06 |
| `lifetime_years` | 30 |
| `degradation_per_year` | 0.004 (n-type TOPCon; 0.005 before the catalogue) |
| `fixed_project_cost_eur` | 0 (a lump sum in `capex_grid_eur`; the connection itself is precomputed apart, never costed into the plant) |

**Costs** (`cost_model="catalogue"`, the default; `pv_catalogue.estimate_capex`,
`estimate_opex`). Each scenario's plant is costed item by item from the PV
catalogue (`greenshadow/data/pv_catalogue_2026.yaml`): modules of the
system's `module_tech` with the installer's margin, inverters by size (small
strings up to 30 kW AC, large above), the system's structure, electrical BOS,
site works and installation (`civil_overhead` under an overhead structure
over a crop, `civil_ground` otherwise), a fence around the buildable area of
PV fields and grazing, soft costs (a fixed part and a share of the rest), and
for agrivoltaics a microclimate station. Margin, labour and soft costs grow
per Wp on a small plant (`scale_factor`). Running costs: O&M by mounting
(ground, tracker; agrivoltaics 13 % less, no weeding), insurance as a share of
the capex, the yearly agronomic report of an agrivoltaic plant, and the
inverters replaced in year 13. Every item comes in a low, central and high
variant: the central one gives the scenario's figures, the ends give
`capex_eur_low` / `_high`, `npv_eur_low` / `_high` and `lcoe_eur_mwh_low` /
`_high`. `cost_model="flat"` costs each system at its flat
`capex_eur_wp` and `opex_eur_kwp_year` instead.

Year 0 is the capex; each later year sells the
degraded energy, pays opex, and adds the farm margin **minus the baseline**
the parcel earns today (`SIGPAC_USE_MARGIN_EUR_HA` by use, e.g. arable 300,
fruit 2,000, vineyard 1,500, olive 800 €/ha). Building over an orchard
therefore pays for the orchard. Results: `npv_eur`, `irr`, `roi`,
`payback_years`, `lcoe_eur_mwh`, and the land-equivalent ratio

    ler = energy / (best PV field's energy on the parcel) + crop yield share

`criterion` picks the best: `"npv"` (default), `"irr"`, `"roi"`,
`"energy"`, `"ler"` maximised; `"lcoe"`, `"payback"` minimised. Ranking by
energy always picks the densest field, which is rarely the best investment
once the displaced crop is counted.

**How robust the winner is** (`monte_carlo`, 200 draws; plan §7.6). Each
draw takes one value of each uncertainty for every scenario and parcel, as
one market would (`monte_carlo_draws`):
- costs: a quantile of every cost range at once;
- the electricity price: triangular 30–40–54 €/MWh by default
  (`price_range_eur_mwh`);
- the crop's response: from central towards pessimistic, mode at central.

NPV is linear in each, so it is moved, not recomputed (`win_rates`):
- between the scenario's NPV at high, central and low costs;
- by the price difference times its discounted energy;
- by the farm margin's move towards its pessimistic value.

`win_rate` is the share of draws in which a scenario has the parcel's
highest NPV, and `win_rate_compliant` the same among the feasible ones;
`parcel_pv_best` carries `best_win_rate` and `best_compliant_win_rate`. In
Alpicat the best wins a median 83 % of the draws (under 30 % on 0.1 % of
the parcels), and the best that keeps the farm a median 100 % among the
feasible ones.

## 6. Outputs

* `scenarios_df` / `parcel_pv_scenarios.csv`: one row per parcel and
  scenario - system, kind, mounting, crop, direction, pitch, `n_rows` /
  `n_trackers`, `n_modules`, `peak_kwp`, `energy_mwh`,
  `specific_yield_kwh_kwp`, `row_shading_factor`, crop area, radiation
  reduction, `relative_crop_yield`, the loss chain (`p_ac_kw`,
  `pr_equivalent`, `loss_*`), `fence_m`, the capex by item
  (`capex_modules_eur`, `capex_inverter_eur`, `capex_structure_eur`,
  `capex_bos_eur`, `capex_civil_eur`, `capex_fence_eur`, `capex_soft_eur`,
  `capex_monitoring_eur`, `capex_grid_eur`), `capex_eur`, `capex_eur_wp`, the
  opex by item, `inverter_replacement_eur`, revenue, farm and baseline
  margins, and the valuation columns with their `_low` / `_high` ends.
* Agronomy (traced): `par_reduction_mean`, `par_reduction_p10`,
  `relative_crop_yield_low`, `relative_agri_production` and `_low`,
  `agri_loss_limit_ok`, `laor`, `land_loss_parcel_frac`, `fv_standard_mwh`,
  `fv_ratio`, `compliant_*`, `cap_eligible`, `feasible`, `pareto`; on
  `parcel_pv_best`, `best_compliant_*`, `npv_sacrificed_eur`, `n_compliant`;
  and `parcel_pv_crop_system_matrix.csv` (`output_matrix_path`).
* `parcels_gdf` / layer `parcel_pv_best`: one row per parcel with the best
  scenario overall (`best_*`) and the best of each kind (`pv_field_*`,
  `agrivoltaic_*`, `existing_rows_*`). **`best_viable`** says whether the best
  actually beats leaving the parcel as it is (NPV > 0): a ranking names a
  winner even among losers.
* With a grid (`grid=`, [grid_connection.md](grid_connection.md)): the
  precomputed connection of every scenario (`grid_level`,
  `connection_node_id`, `connection_distance_m`, `connection_eur` and its
  `_low`/`_high`, `connection_eur_per_kwp`, `node_available_mw`,
  `connected_share`, `grid_capacity_exceeded` ..., and above low voltage the
  export-capped variant `export_cap_kw`, `export_kept`, `cap_*`), the
  best's on `parcel_pv_best` (`best_grid_level` ...) with the node it gets
  claiming capacity in turn (`seq_*`), and the layer `connection_lines`.
  They are information for the assessment of a selection of parcels: none
  changes a scenario's value or the parcel's best.
* `tables_gdf` / layers `ppv_<scenario>`: one polygon per table - each
  continuous stretch of modules down a row, at its plan width - or per
  dual-axis tracker, plus `ppv_best`, `ppv_best_pv_field`,
  `ppv_best_agrivoltaic` and `ppv_best_existing_rows` with each parcel's own
  winner (`tables="all"`; `"best_per_kind"`, `"best"` or None write less).

Like the rooftop planner, the frames are long: filter to one scenario before
summing.

## 7. Validation

`test_parcel_pv.py` runs every system on a synthetic basis. Under a
clear-sky year at Lleida, at parcel level with shading between rows:
fixed South 30° 1,776 kWh/kWp, single axis +11 %, dual axis +35 %; vertical
bifacial fences 1,452-1,489 kWh/kWp, with the crop keeping 77-82 % of its
light. Details in
[pv_tracking_irradiance_plan.md § 8](pv_tracking_irradiance_plan.md#8-validation).

## 8. Limitations

* **Every economic and agronomic default is a placeholder** - the
  catalogue's costs (most are starting estimates; its `source` says which),
  crop margins, `SIGPAC_USE_MARGIN_EUR_HA`, shade responses - to be
  calibrated against regional data; pass your own catalogue, `systems`,
  `crops`, `economics` and `baseline_margin_eur_ha`.
* The grid connection ([grid_connection.md](grid_connection.md)) is
  precomputed, not part of the value: a straight line times a routing
  factor, to published capacities that are indicative.
* The electrical BOS is a cost per Wp: cable lengths and sections are not
  laid out per plant.
* Single-axis trackers are horizontal and North-South only; East-West or
  tilted axes, and trackers or fences over existing crop rows, are not
  implemented.
* Crop shading is estimated from ground cover, not ray-traced; diffuse
  light between dense rows is treated as unobstructed.
* Built for SIGPAC parcels: other parcel data needs `uso_sigpac` (for the
  agricultural filter and the baseline margin) and an id column.
