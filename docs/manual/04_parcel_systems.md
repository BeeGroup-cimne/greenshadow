# 4. Parcel systems

The parcel planner
([`parcel_pv.plan_parcel_pv_scenarios`](../../greenshadow/parcel_pv.py))
lays out every system of `DEFAULT_SYSTEMS` on every agricultural parcel. For
each system it tries:
- both row directions, North-South and East-West, and for agrivoltaics every
  pitch the parcel's declared crop allows;
- three phases of the row origin.

It keeps the layout that fits most modules. Two kinds of system result:
- a **PV field** (`kind = "pv_field"`) ends the farming and keeps only the
  ground outside it;
- an **agrivoltaic** system keeps the crop, under the panels or between the
  rows.

Three systems are built into a plantation that is already there, along the
crop rows `crop_rows.detect_crop_rows` found
([crop_rows.md](../crop_rows.md)). Their tables are fitted to the
plantation's spacing
([`parcel_pv._fit_table`](../../greenshadow/parcel_pv.py)). The energy, the
light and the costs of each layout are in chapters [5](05_irradiance.md),
[6](06_losses.md), [7](07_costs.md) and [9](09_crop_light_and_yield.md);
[parcel_pv.md](../parcel_pv.md) has the planner's details.

Each card has the following parts.

**The section, to scale.** Three rows are drawn across, at the pitch of the
first crop that lists the system, or at the system's own pitch for a PV
field, with:
- **posts;**
- **the crop** in light green;
- **a 2.5 × 3 m tractor**, red where it does not fit;
- **the noon shadows** at both solstices at Alpicat. East-West rows are
  seen from the West, with South to the right. On North-South rows the noon
  shadow falls straight down.

The tables are built by the planner's own functions
([`parcel_pv._cross_section`](../../greenshadow/parcel_pv.py),
[`parcel_pv._section`](../../greenshadow/parcel_pv.py)). The rows systems are
drawn over an orchard planted 4 m apart, or with 6.5 m alleys.

**The plan view.** The system's best scenario by NPV on Alpicat's showcase
parcel, or on the parcel with most of its scenarios where it is not laid out
there (layers `ppv_*` of `parcel_pv.gpkg`).

**The table.** The system's parameters and its capex at the catalogue's
reference size (1 MWp on 2 ha).

**What it yields in Alpicat**, every system together:

<!-- BEGIN GENERATED: parcel_yield_alpicat -->
| System | Scenarios | Parcels | kWh/kWp, median | Capex €/Wp, median | LCOE €/MWh, median | % with NPV > 0 |
|---|---|---|---|---|---|---|
| `pv_fixed` | 1,547 | 801 | 1,392 | 0.457 | 34.0 | 93 |
| `apv_grazing` | 315 | 174 | 1,377 | 0.529 | 38.7 | 57 |
| `apv_overhead` | 568 | 272 | 1,554 | 1.008 | 59.9 | 0 |
| `apv_interspace` | 1,221 | 353 | 1,462 | 0.474 | 34.1 | 91 |
| `pv_single_axis` | 798 | 798 | 1,760 | 0.519 | 32.1 | 90 |
| `pv_dual_axis` | 721 | 721 | 2,176 | 0.770 | 35.8 | 52 |
| `apv_single_axis` | 534 | 268 | 1,833 | 0.538 | 31.3 | 95 |
| `apv_vertical_bifacial` | 1,057 | 269 | 1,451 | 0.546 | 38.2 | 62 |
| `apv_rows_overhead` | 310 | 310 | 1,469 | 0.996 | 60.8 | 0 |
| `apv_rows_alley` | 10 | 10 | 1,072 | 0.519 | 56.8 | 10 |
| `apv_overhead_st` | 568 | 272 | 1,525 | 1.300 | 76.4 | 0 |
| `apv_overhead_low` | 20 | 5 | 1,551 | 0.737 | 45.2 | 0 |
| `apv_overhead_tracking` | 534 | 267 | 1,875 | 1.128 | 55.7 | 0 |
| `apv_rows_overhead_st` | 310 | 310 | 1,443 | 1.281 | 77.4 | 0 |
<!-- END GENERATED: parcel_yield_alpicat -->

## PV fields

### `pv_fixed`

The reference ground-mounted plant. It has two portrait modules across, and
two layouts:
- **East-West rows:** the table faces South at 30°, and the rows clear each
  other's shadow at winter-solstice noon;
- **North-South rows:** East-West "tents" at 10° with a 1 m aisle.

It is fenced. The South-facing layout is also the parcel's reference field of
the Italian guidelines' `fv_ratio` ([chapter 10](10_compliance_and_selection.md)).

![Section](../images/manual/section_pv_fixed.svg)

![Plan](../images/manual/plan_pv_fixed_alpicat.png)

<!-- BEGIN GENERATED: card_pv_fixed -->
| Parameter | Value |
|---|---|
| Key | `pv_fixed` |
| Kind | pv_field |
| Mounting, layout | fixed, synthetic |
| Table | 2P of 2382x1134 |
| Tilt | 30° on East-West rows, 10° tents on North-South rows |
| Clearance (lowest edge or axis base), m | 0.80 |
| Height of the structure, m | 3.18 |
| Pitch without a crop, m | 9.3 |
| Pitches by crop, m | – |
| Ground cover ratio | – |
| Crop under the panels | no |
| Ground lost to posts | 0.00 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `topcon_mono` |
| Bifacial gain / bifaciality | 0 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_ground_fixed`, civil `civil_ground`, O&M `om_ground`, fence |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.452 (0.342–0.592) |
| Capex by item, €/Wp | modules 0.149, inverter 0.020, structure 0.065, bos 0.040, civil 0.150, fence 0.010, soft 0.018 |
| O&M, insurance and monitoring, €/kWp/year | 12.58 |
| PR of the loss chain (constant site factors) | 0.823 |
<!-- END GENERATED: card_pv_fixed -->

### `pv_single_axis`

Horizontal North-South trackers, one portrait module across. They track ±60°
with backtracking at a ground cover ratio of 0.35, so the rows stand at the
table's width over 0.35. The energy is read from the tracking basis
([chapter 5](05_irradiance.md)).

![Section](../images/manual/section_pv_single_axis.svg)

![Plan](../images/manual/plan_pv_single_axis_alpicat.png)

<!-- BEGIN GENERATED: card_pv_single_axis -->
| Parameter | Value |
|---|---|
| Key | `pv_single_axis` |
| Kind | pv_field |
| Mounting, layout | single_axis, synthetic |
| Table | 1P of 2382x1134 |
| Tilt | tracking, ±60° |
| Clearance (lowest edge or axis base), m | 1.50 |
| Height of the structure, m | 2.69 |
| Pitch without a crop, m | 6.8 |
| Pitches by crop, m | – |
| Ground cover ratio | 0.35 |
| Crop under the panels | no |
| Ground lost to posts | 0.00 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `topcon_mono` |
| Bifacial gain / bifaciality | 0 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_single_axis`, civil `civil_ground`, O&M `om_tracker`, fence |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.499 (0.383–0.655) |
| Capex by item, €/Wp | modules 0.149, inverter 0.020, structure 0.110, bos 0.040, civil 0.150, fence 0.010, soft 0.019 |
| O&M, insurance and monitoring, €/kWp/year | 15.75 |
| PR of the loss chain (constant site factors) | 0.819 |
<!-- END GENERATED: card_pv_single_axis -->

### `pv_dual_axis`

Dual-axis trackers of 5 × 6 landscape modules on single poles, standing on
the points of a lattice. The spacing starts at 21 × 23 m and grows until a
tracker's neighbours cost it no more than 2 % of its beam. Under Lleida's
sky, with a tenth of the beam below 10°, that takes 30 × 34 m in Alpicat. The
section shows the panel facing the winter noon sun.

![Section](../images/manual/section_pv_dual_axis.svg)

![Plan](../images/manual/plan_pv_dual_axis_alpicat.png)

<!-- BEGIN GENERATED: card_pv_dual_axis -->
| Parameter | Value |
|---|---|
| Key | `pv_dual_axis` |
| Kind | pv_field |
| Mounting, layout | dual_axis, synthetic |
| Table | 5Lx6 of 2382x1134 |
| Tilt | tracking, ±60° |
| Clearance (lowest edge or axis base), m | 1.00 |
| Height of the structure, m | 6.67 |
| Pitch without a crop, m | 23.0 |
| Pitches by crop, m | – |
| Ground cover ratio | – |
| Crop under the panels | no |
| Ground lost to posts | 0.00 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `topcon_mono` |
| Bifacial gain / bifaciality | 0 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_dual_axis`, civil `civil_ground`, O&M `om_tracker`, fence |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.644 (0.495–0.846) |
| Capex by item, €/Wp | modules 0.149, inverter 0.020, structure 0.250, bos 0.040, civil 0.150, fence 0.010, soft 0.025 |
| O&M, insurance and monitoring, €/kWp/year | 16.26 |
| PR of the loss chain (constant site factors) | 0.819 |
<!-- END GENERATED: card_pv_dual_axis -->

## Agrivoltaics

### `apv_grazing`

The fixed field raised to 1.2 m so that sheep graze under it. The pasture
grows under the panels and the posts take 2 % of the ground. It is fenced
for the flock. No tractor works it.

![Section](../images/manual/section_apv_grazing.svg)

![Plan](../images/manual/plan_apv_grazing_alpicat.png)

<!-- BEGIN GENERATED: card_apv_grazing -->
| Parameter | Value |
|---|---|
| Key | `apv_grazing` |
| Kind | agrivoltaic |
| Mounting, layout | fixed, synthetic |
| Table | 2P of 2382x1134 |
| Tilt | 30° on East-West rows, 10° tents on North-South rows |
| Clearance (lowest edge or axis base), m | 1.20 |
| Height of the structure, m | 3.58 |
| Pitch without a crop, m | 9.3 |
| Pitches by crop, m | grazing own |
| Ground cover ratio | – |
| Crop under the panels | yes |
| Ground lost to posts | 0.02 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `topcon_mono` |
| Bifacial gain / bifaciality | 0 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_grazing`, civil `civil_ground`, O&M `om_ground`, fence, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.475 (0.369–0.620) |
| Capex by item, €/Wp | modules 0.149, inverter 0.020, structure 0.080, bos 0.040, civil 0.150, fence 0.010, soft 0.019, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 11.50 |
| PR of the loss chain (constant site factors) | 0.823 |
<!-- END GENERATED: card_apv_grazing -->

### `apv_interspace`

One portrait module at 30° (South) or in 15° tents, 0.8 m above the ground,
with the crop between the rows. The pitch is the crop's machinery width, for
example 10–12 m for a cereal combine. The crop loses the table's footprint
and a 0.5 m buffer on each side.

![Section](../images/manual/section_apv_interspace.svg)

![Plan](../images/manual/plan_apv_interspace_alpicat.png)

<!-- BEGIN GENERATED: card_apv_interspace -->
| Parameter | Value |
|---|---|
| Key | `apv_interspace` |
| Kind | agrivoltaic |
| Mounting, layout | fixed, synthetic |
| Table | 1P of 2382x1134 |
| Tilt | 30° on East-West rows, 15° tents on North-South rows |
| Clearance (lowest edge or axis base), m | 0.80 |
| Height of the structure, m | 1.99 |
| Pitch without a crop, m | set by the crop |
| Pitches by crop, m | cereal 10, 12; maize 10, 12; grain_legumes 10, 12; forage 8, 10; vegetables 6, 8; almond 7; olive 7; vineyard 7.5, 9; soy 10, 12 |
| Ground cover ratio | – |
| Crop under the panels | no |
| Ground lost to posts | 0.00 |
| Uncropped buffer beside the table, m | 0.50 |
| Module technology | `topcon_mono` |
| Bifacial gain / bifaciality | 0 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_ground_fixed`, civil `civil_ground`, O&M `om_ground`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.449 (0.342–0.584) |
| Capex by item, €/Wp | modules 0.149, inverter 0.020, structure 0.065, bos 0.040, civil 0.150, soft 0.018, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 11.41 |
| PR of the loss chain (constant site factors) | 0.823 |
<!-- END GENERATED: card_apv_interspace -->

### `apv_vertical_bifacial`

Bifacial fences two landscape modules high, from 0.8 m up. The rear face is
worth 0.75 of the front.
- On North-South rows the faces look East and West, and the yield peaks
  morning and evening.
- On East-West rows they look South and North.

The fence takes almost no ground. Its shade moves across the alley through
the day.

![Section](../images/manual/section_apv_vertical_bifacial.svg)

![Plan](../images/manual/plan_apv_vertical_bifacial_alpicat.png)

<!-- BEGIN GENERATED: card_apv_vertical_bifacial -->
| Parameter | Value |
|---|---|
| Key | `apv_vertical_bifacial` |
| Kind | agrivoltaic |
| Mounting, layout | vertical, synthetic |
| Table | 2L of 2382x1134 |
| Tilt | 90° (vertical) |
| Clearance (lowest edge or axis base), m | 0.80 |
| Height of the structure, m | 3.07 |
| Pitch without a crop, m | set by the crop |
| Pitches by crop, m | cereal 10, 12; maize 10, 12; grain_legumes 10, 12; forage 8, 10; soy 10, 12 |
| Ground cover ratio | – |
| Crop under the panels | no |
| Ground lost to posts | 0.00 |
| Uncropped buffer beside the table, m | 0.50 |
| Module technology | `topcon_bifacial` |
| Bifacial gain / bifaciality | 0 / 0.75 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_vertical_bifacial`, civil `civil_ground`, O&M `om_ground`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.505 (0.382–0.656) |
| Capex by item, €/Wp | modules 0.138, inverter 0.020, structure 0.130, bos 0.040, civil 0.150, soft 0.020, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 11.61 |
| PR of the loss chain (constant site factors) | 0.819 |
<!-- END GENERATED: card_apv_vertical_bifacial -->

### `apv_single_axis`

A single-axis tracker over wide crop rows. The axis is high enough that the
lowest edge clears 2.4 m at full rotation, and the tracker backtracks at the
crop's pitch. The crop grows between the rows, outside a 0.75 m buffer.

![Section](../images/manual/section_apv_single_axis.svg)

![Plan](../images/manual/plan_apv_single_axis_alpicat.png)

<!-- BEGIN GENERATED: card_apv_single_axis -->
| Parameter | Value |
|---|---|
| Key | `apv_single_axis` |
| Kind | agrivoltaic |
| Mounting, layout | single_axis, synthetic |
| Table | 1P of 2382x1134 |
| Tilt | tracking, ±60° |
| Clearance (lowest edge or axis base), m | 2.40 |
| Height of the structure, m | 3.59 |
| Pitch without a crop, m | set by the crop |
| Pitches by crop, m | cereal 10, 12; maize 10, 12; grain_legumes 10, 12; forage 8, 10; vegetables 8, 10; soy 10, 12 |
| Ground cover ratio | – |
| Crop under the panels | no |
| Ground lost to posts | 0.00 |
| Uncropped buffer beside the table, m | 0.75 |
| Module technology | `topcon_mono` |
| Bifacial gain / bifaciality | 0 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_single_axis`, civil `civil_ground`, O&M `om_tracker`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.496 (0.383–0.648) |
| Capex by item, €/Wp | modules 0.149, inverter 0.020, structure 0.110, bos 0.040, civil 0.150, soft 0.019, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 14.19 |
| PR of the loss chain (constant site factors) | 0.819 |
<!-- END GENERATED: card_apv_single_axis -->

### `apv_overhead`

The elevated structure: one bifacial module at 20° or in 10° tents, 4.5 m
over the crop, which grows under it. This is category I of DIN SPEC 91434
and an "advanced" system for the Italian guidelines. The machinery passes
underneath, so the pitch (5–8 m) is set by the light the crop needs, not by
the tractor.

![Section](../images/manual/section_apv_overhead.svg)

![Plan](../images/manual/plan_apv_overhead_alpicat.png)

<!-- BEGIN GENERATED: card_apv_overhead -->
| Parameter | Value |
|---|---|
| Key | `apv_overhead` |
| Kind | agrivoltaic |
| Mounting, layout | fixed, synthetic |
| Table | 1P of 2382x1134 |
| Tilt | 20° on East-West rows, 10° tents on North-South rows |
| Clearance (lowest edge or axis base), m | 4.50 |
| Height of the structure, m | 5.31 |
| Pitch without a crop, m | set by the crop |
| Pitches by crop, m | cereal 7; maize 7; grain_legumes 7; forage 6, 8; vegetables 5, 7; berries 5, 7; soy 7 |
| Ground cover ratio | – |
| Crop under the panels | yes |
| Ground lost to posts | 0.02 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `topcon_bifacial` |
| Bifacial gain / bifaciality | 0.07 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_overhead_high`, civil `civil_overhead`, O&M `om_ground`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.992 (0.709–1.302) |
| Capex by item, €/Wp | modules 0.138, inverter 0.020, structure 0.450, bos 0.040, civil 0.300, soft 0.037, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 13.31 |
| PR of the loss chain (constant site factors) | 0.819 |
<!-- END GENERATED: card_apv_overhead -->

### `apv_overhead_st`

The elevated structure with **semi-transparent** modules, which let 30 % of
the light through between their cells. They make 30 % less per module and
cost more per Wp. In exchange the crop loses less light at the same pitch.
It is laid out only with the traced agronomy.

![Section](../images/manual/section_apv_overhead_st.svg)

![Plan](../images/manual/plan_apv_overhead_st_alpicat.png)

<!-- BEGIN GENERATED: card_apv_overhead_st -->
| Parameter | Value |
|---|---|
| Key | `apv_overhead_st` |
| Kind | agrivoltaic |
| Mounting, layout | fixed, synthetic |
| Table | 1P of 2382x1134 |
| Tilt | 20° on East-West rows, 10° tents on North-South rows |
| Clearance (lowest edge or axis base), m | 4.50 |
| Height of the structure, m | 5.31 |
| Pitch without a crop, m | set by the crop |
| Pitches by crop, m | cereal 7; maize 7; grain_legumes 7; forage 6, 8; vegetables 5, 7; berries 5, 7; soy 7 |
| Ground cover ratio | – |
| Crop under the panels | yes |
| Ground lost to posts | 0.02 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `semi_transparent_30` |
| Bifacial gain / bifaciality | 0.05 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | yes |
| Cost keys | structure `structure_overhead_high`, civil `civil_overhead`, O&M `om_ground`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 1.267 (0.863–1.784) |
| Capex by item, €/Wp | modules 0.402, inverter 0.020, structure 0.450, bos 0.040, civil 0.300, soft 0.047, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 14.27 |
| PR of the loss chain (constant site factors) | 0.819 |
<!-- END GENERATED: card_apv_overhead_st -->

### `apv_overhead_low`

The Italian guidelines' low structure (2.75 m) for low permanent crops,
vineyards, berries and vegetables. It costs far less than the 4.5 m one
(130–220 €/kW against 320–600). The 3 m tractor does not fit under it, so
the crop is worked with low machinery. It is laid out only with the traced
agronomy; in Alpicat it goes only on vegetable parcels.

![Section](../images/manual/section_apv_overhead_low.svg)

![Plan](../images/manual/plan_apv_overhead_low_alpicat.png)

<!-- BEGIN GENERATED: card_apv_overhead_low -->
| Parameter | Value |
|---|---|
| Key | `apv_overhead_low` |
| Kind | agrivoltaic |
| Mounting, layout | fixed, synthetic |
| Table | 1P of 2382x1134 |
| Tilt | 20° on East-West rows, 10° tents on North-South rows |
| Clearance (lowest edge or axis base), m | 2.75 |
| Height of the structure, m | 3.56 |
| Pitch without a crop, m | set by the crop |
| Pitches by crop, m | vegetables 5, 7; vineyard 6, 8; berries 5, 7 |
| Ground cover ratio | – |
| Crop under the panels | yes |
| Ground lost to posts | 0.02 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `topcon_bifacial` |
| Bifacial gain / bifaciality | 0.05 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | yes |
| Cost keys | structure `structure_overhead_low`, civil `civil_overhead`, O&M `om_ground`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.707 (0.515–0.899) |
| Capex by item, €/Wp | modules 0.138, inverter 0.020, structure 0.175, bos 0.040, civil 0.300, soft 0.027, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 12.31 |
| PR of the loss chain (constant site factors) | 0.819 |
<!-- END GENERATED: card_apv_overhead_low -->

### `apv_overhead_tracking`

A horizontal North-South tracker 5 m over the crop, of the type the IRTA
Mollerussa pilot uses, with **agricultural-priority tracking**. It follows
the sun, except in the share of the crop's hours it must turn edge-on to keep
the 40 % rule ([chapter 9](09_crop_light_and_yield.md)).

![Section](../images/manual/section_apv_overhead_tracking.svg)

![Plan](../images/manual/plan_apv_overhead_tracking_alpicat.png)

<!-- BEGIN GENERATED: card_apv_overhead_tracking -->
| Parameter | Value |
|---|---|
| Key | `apv_overhead_tracking` |
| Kind | agrivoltaic |
| Mounting, layout | single_axis, synthetic |
| Table | 1P of 2382x1134 |
| Tilt | tracking, ±60° |
| Clearance (lowest edge or axis base), m | 5.00 |
| Height of the structure, m | 6.19 |
| Pitch without a crop, m | set by the crop |
| Pitches by crop, m | cereal 7, 9; maize 7, 9; grain_legumes 7, 9; forage 7, 9; vegetables 6, 8; berries 6, 8; soy 7, 9 |
| Ground cover ratio | – |
| Crop under the panels | yes |
| Ground lost to posts | 0.02 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `topcon_bifacial` |
| Bifacial gain / bifaciality | 0.05 / 0 |
| Agricultural-priority tracking | yes |
| Traced agronomy only | yes |
| Cost keys | structure `structure_overhead_tracking`, civil `civil_overhead`, O&M `om_tracker`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 1.096 (0.791–1.461) |
| Capex by item, €/Wp | modules 0.138, inverter 0.020, structure 0.550, bos 0.040, civil 0.300, soft 0.041, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 16.29 |
| PR of the loss chain (constant site factors) | 0.815 |
<!-- END GENERATED: card_apv_overhead_tracking -->

## Over an existing plantation

### `apv_rows_overhead`

The elevated structure over every row of an existing orchard or vineyard,
posts in the tree line. The table is narrowed, turned to landscape and laid
flatter until it fits the plantation's spacing, with a 0.5 m gap between
neighbouring tables. It keeps the crop already growing.

![Section](../images/manual/section_apv_rows_overhead.svg)

![Plan](../images/manual/plan_apv_rows_overhead_alpicat.png)

<!-- BEGIN GENERATED: card_apv_rows_overhead -->
| Parameter | Value |
|---|---|
| Key | `apv_rows_overhead` |
| Kind | agrivoltaic |
| Mounting, layout | fixed, rows_overhead |
| Table | 1P of 2382x1134 |
| Tilt | 20° on East-West rows, 10° tents on North-South rows |
| Clearance (lowest edge or axis base), m | 4.50 |
| Height of the structure, m | 5.31 |
| Pitch without a crop, m | 4.0 |
| Pitches by crop, m | the plantation's |
| Ground cover ratio | – |
| Crop under the panels | yes |
| Ground lost to posts | 0.02 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `topcon_bifacial` |
| Bifacial gain / bifaciality | 0.07 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_overhead_high`, civil `civil_overhead`, O&M `om_ground`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.992 (0.709–1.302) |
| Capex by item, €/Wp | modules 0.138, inverter 0.020, structure 0.450, bos 0.040, civil 0.300, soft 0.037, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 13.31 |
| PR of the loss chain (constant site factors) | 0.819 |
<!-- END GENERATED: card_apv_rows_overhead -->

### `apv_rows_overhead_st`

The same over the rows with semi-transparent modules, which take the place of
the orchard's hail net. It is laid out only with the traced agronomy.

![Section](../images/manual/section_apv_rows_overhead_st.svg)

![Plan](../images/manual/plan_apv_rows_overhead_st_alpicat.png)

<!-- BEGIN GENERATED: card_apv_rows_overhead_st -->
| Parameter | Value |
|---|---|
| Key | `apv_rows_overhead_st` |
| Kind | agrivoltaic |
| Mounting, layout | fixed, rows_overhead |
| Table | 1P of 2382x1134 |
| Tilt | 20° on East-West rows, 10° tents on North-South rows |
| Clearance (lowest edge or axis base), m | 4.50 |
| Height of the structure, m | 5.31 |
| Pitch without a crop, m | 4.0 |
| Pitches by crop, m | the plantation's |
| Ground cover ratio | – |
| Crop under the panels | yes |
| Ground lost to posts | 0.02 |
| Uncropped buffer beside the table, m | 0.00 |
| Module technology | `semi_transparent_30` |
| Bifacial gain / bifaciality | 0.05 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | yes |
| Cost keys | structure `structure_overhead_high`, civil `civil_overhead`, O&M `om_ground`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 1.267 (0.863–1.784) |
| Capex by item, €/Wp | modules 0.402, inverter 0.020, structure 0.450, bos 0.040, civil 0.300, soft 0.047, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 14.27 |
| PR of the loss chain (constant site factors) | 0.819 |
<!-- END GENERATED: card_apv_rows_overhead_st -->

### `apv_rows_alley`

Interspace tables down the middle of every alley of an existing plantation
that still leaves a 2 m tractor lane, the table's buffers and the canopy. The
alleys of Alpicat's orchards are rarely that wide.

![Section](../images/manual/section_apv_rows_alley.svg)

![Plan](../images/manual/plan_apv_rows_alley_alpicat.png)

<!-- BEGIN GENERATED: card_apv_rows_alley -->
| Parameter | Value |
|---|---|
| Key | `apv_rows_alley` |
| Kind | agrivoltaic |
| Mounting, layout | fixed, rows_alley |
| Table | 1P of 2382x1134 |
| Tilt | 25° on East-West rows, 15° tents on North-South rows |
| Clearance (lowest edge or axis base), m | 0.80 |
| Height of the structure, m | 1.81 |
| Pitch without a crop, m | 4.3 |
| Pitches by crop, m | the plantation's |
| Ground cover ratio | – |
| Crop under the panels | no |
| Ground lost to posts | 0.00 |
| Uncropped buffer beside the table, m | 0.50 |
| Module technology | `topcon_mono` |
| Bifacial gain / bifaciality | 0 / 0 |
| Agricultural-priority tracking | no |
| Traced agronomy only | no |
| Cost keys | structure `structure_ground_fixed`, civil `civil_ground`, O&M `om_ground`, microclimate station |
| Reference size | 1,000 kWp |
| Capex, €/Wp | 0.449 (0.342–0.584) |
| Capex by item, €/Wp | modules 0.149, inverter 0.020, structure 0.065, bos 0.040, civil 0.150, soft 0.018, monitoring 0.007 |
| O&M, insurance and monitoring, €/kWp/year | 11.41 |
| PR of the loss chain (constant site factors) | 0.823 |
<!-- END GENERATED: card_apv_rows_alley -->

*Figures of this chapter: sections drawn from the planner's own geometry at
Alpicat's latitude (41.67° N); plan views from `parcel_pv.gpkg` (2023 weather,
F6 code), with the parcel outline, its crop rows where used, and the tables
in the system's kind colour. Tables: catalogue and planner defaults.*
