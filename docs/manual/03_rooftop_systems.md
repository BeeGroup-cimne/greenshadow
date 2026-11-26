# 3. Rooftop systems

The roof planner
([`dimensionate.plan_pv_strings_in_buildings`](../../greenshadow/dimensionate.py))
packs modules on the usable area of every roof plane, by ICAEN's criteria
for the most PV a roof can take (*Criteris per al màxim aprofitament
fotovoltaic de les cobertes dels edificis*, 2023-2025):
- **inclined planes** take modules flush with the roof (`coplanar`), the
  faces towards the North too up to 25° of slope;
- **flat planes** take single-orientation racks at 5, 10 and 15° (`rack_*`),
  facing the side of the building nearest the South, or double-orientation
  tents at 10° and 15° (`tent_*`) along either axis of the building;
- a band along the facades, 5 % of the roof, stays clear of modules.

The criteria, one by one, and the packing details are in
[rooftop_pv.md](../rooftop_pv.md) §1–§3.

[`rooftop_economics.value_rooftop_scenarios`](../../greenshadow/rooftop_economics.py)
costs each scenario from the catalogue, building by building. It gives each
mounting a **rooftop system** (`ROOFTOP_SYSTEMS`), chosen by the planner's
mount and the roof's cover:
- homes and services have tiled roofs, farm and industrial buildings sheeted
  ones;
- homes take all-black modules and the residential labour rate.

A `best` roof that mixes mountings is costed by the share of its kWp on each.
Roofs are valued without self-consumption, a decision of 2026-11-09: they
give capacity, cost and LCOE, not NPV.

Each card has:
- a section to scale (illustrative tilts; the planner sweeps its own);
- the plan of a real Alpicat roof in that scenario: the best-yielding
  building of its kind and size;
- the parameters and the capex at the catalogue's reference size.

The grey outline is the plane's usable area and the grey patches are the
obstacles found on it ([roof_obstacles.md](../roof_obstacles.md)).

### `roof_coplanar_tile`

Flush with a tiled roof, on hooks under the tiles and rails. The modules sit
about 10 cm off the roof and are poorly ventilated, so they run on the
semi-integrated thermal class
([chapter 6](06_losses.md)). It is the dearest structure per Wp, and
residential labour and margins weigh most on a small roof.

![Section](../images/manual/section_roof_coplanar_tile.svg)

![Plan](../images/manual/plan_roof_coplanar_tile_alpicat.png)

*Figures: the system across a 30° roof; a house of Alpicat in the `coplanar`
scenario. Sources: catalogue, `pv_modules.gpkg`, `roof_obstacles.gpkg`.*

<!-- BEGIN GENERATED: card_roof_coplanar_tile -->
| Parameter | Value |
|---|---|
| Key | `roof_coplanar_tile` |
| Planner mount | `coplanar` |
| Roof cover | tile |
| Structure cost key | `structure_roof_coplanar_tile` |
| Module | topcon_mono, all-black |
| Notes | Poorly ventilated (semi-integrated) |
| Reference size | 5 kWp |
| Capex, €/Wp | 1.106 (0.731–1.771) |
| Capex by item, €/Wp | modules 0.187, inverter 0.044, structure 0.070, bos 0.080, civil 0.370, soft 0.355 |
| O&M, insurance and monitoring, €/kWp/year | 18.87 |
| PR of the loss chain (constant site factors) | 0.838 |
<!-- END GENERATED: card_roof_coplanar_tile -->

### `roof_coplanar_sheet`

Flush with a sheet or sandwich-panel roof, clamped to its ribs. This is the
cheapest structure, typical of farm and industrial buildings.

![Section](../images/manual/section_roof_coplanar_sheet.svg)

![Plan](../images/manual/plan_roof_coplanar_sheet_alpicat.png)

*Figures: the system across a 10° sheet roof; a farm building of Alpicat in
the `coplanar` scenario. Sources: catalogue, `pv_modules.gpkg`,
`roof_obstacles.gpkg`.*

<!-- BEGIN GENERATED: card_roof_coplanar_sheet -->
| Parameter | Value |
|---|---|
| Key | `roof_coplanar_sheet` |
| Planner mount | `coplanar` |
| Roof cover | sheet |
| Structure cost key | `structure_roof_coplanar_sheet` |
| Module | topcon_mono |
| Notes | Farm and industrial buildings; cheapest |
| Reference size | 100 kWp |
| Capex, €/Wp | 0.536 (0.389–0.780) |
| Capex by item, €/Wp | modules 0.156, inverter 0.020, structure 0.040, bos 0.080, civil 0.200, soft 0.040 |
| O&M, insurance and monitoring, €/kWp/year | 16.88 |
| PR of the loss chain (constant site factors) | 0.838 |
<!-- END GENERATED: card_roof_coplanar_sheet -->

### `roof_flat_south`

Ballasted single-orientation racks on a flat roof, at 5, 10 and 15°, one
scenario per tilt. They face the side of the building nearest the South
rather than due South: aligned with the roof, ICAEN finds, up to 10 % more
modules fit, which more than makes up for the orientation. The rows are
pitched so that none shades the next in the four hours around noon at the
winter solstice
([`dimensionate.row_shadow_factor`](../../greenshadow/dimensionate.py)); at
10° that leaves 30 % of the roof between rows, at 35°, the classic optimum,
63 %. Flat modules (0°) are not planned: they do not wash clean. The ballast
load is not checked.

![Section](../images/manual/section_roof_flat_south.svg)

![Plan](../images/manual/plan_roof_flat_south_alpicat.png)

*Figures: 10° racks at Alpicat's winter-solstice spacing; a flat roof of
Alpicat in the `rack_10` scenario. Sources: catalogue, `pv_modules.gpkg`.*

<!-- BEGIN GENERATED: card_roof_flat_south -->
| Parameter | Value |
|---|---|
| Key | `roof_flat_south` |
| Planner mount | `rack` |
| Roof cover | any (flat roofs) |
| Structure cost key | `structure_roof_flat_south` |
| Module | topcon_mono |
| Notes | 5-15 degrees, facing the side of the building nearest the South; rows clear of each other 4 h at the winter solstice; check the ballast load |
| Reference size | 100 kWp |
| Capex, €/Wp | 0.578 (0.420–0.834) |
| Capex by item, €/Wp | modules 0.156, inverter 0.020, structure 0.080, bos 0.080, civil 0.200, soft 0.042 |
| O&M, insurance and monitoring, €/kWp/year | 17.02 |
| PR of the loss chain (constant site factors) | 0.838 |
<!-- END GENERATED: card_roof_flat_south -->

### `roof_flat_ew`

Ballasted double-orientation tents on a flat roof: two modules back to back
on a ridge along either axis of the building, at 10° or 15°, with a 0.6 m
maintenance aisle every four tents. The low tilt casts little shadow, so the
tents cover the roof almost edge to edge. They yield less per kWp than
racks but more per m², and either axis yields about the same: ICAEN's first
choice for a flat roof.

![Section](../images/manual/section_roof_flat_ew.svg)

![Plan](../images/manual/plan_roof_flat_ew_alpicat.png)

*Figures: 10° tents with their aisles; the same flat roof in the `tent_10`
scenario. Sources: catalogue, `pv_modules.gpkg`.*

<!-- BEGIN GENERATED: card_roof_flat_ew -->
| Parameter | Value |
|---|---|
| Key | `roof_flat_ew` |
| Planner mount | `tent` |
| Roof cover | any (flat roofs) |
| Structure cost key | `structure_roof_flat_ew` |
| Module | topcon_mono |
| Notes | 10-15 degree tents along an axis of the building, a maintenance aisle every few tents |
| Reference size | 100 kWp |
| Capex, €/Wp | 0.557 (0.409–0.802) |
| Capex by item, €/Wp | modules 0.156, inverter 0.020, structure 0.060, bos 0.080, civil 0.200, soft 0.041 |
| O&M, insurance and monitoring, €/kWp/year | 16.95 |
| PR of the loss chain (constant site factors) | 0.838 |
<!-- END GENERATED: card_roof_flat_ew -->
