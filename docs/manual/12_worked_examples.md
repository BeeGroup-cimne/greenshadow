# 12. Worked examples

One building and one parcel of Alpicat, taken through the whole chain. Every
number below is read from the outputs of the Alpicat run
([example_run_alpicat.md](../example_run_alpicat.md)): the tables are
generated from them and checked against them.

## A farm building's roof

Building 1492 is a farm building with a sheet roof. The planner tried the
three module formats on its usable area. It kept the one that yields most and
laid every scenario: `coplanar` on the inclined planes, the racks and tents on
any flat ones, and `best`.

![Building 1492](../images/manual/example_building_alpicat.png)

*Figure: the building's usable roof area (outline), its obstacles (grey) and
its modules in the `best` scenario. Source: `pv_modules.gpkg`,
`roof_obstacles.gpkg`.*

Each scenario of the building, with the precomputed connection:

<!-- BEGIN GENERATED: example_building_alpicat -->
| Scenario | Modules | kWp | kW AC | kWh/kWp | PR | Capex €/Wp | LCOE €/MWh | Level | Via | Line m | Connection € |
|---|---|---|---|---|---|---|---|---|---|---|---|
| coplanar | 161 | 74.0 | 59.2 | 1,449 | 0.831 | 0.549 | 41.2 | LV | assumed | 30 | 4,300 |
| best | 161 | 74.0 | 59.2 | 1,449 | 0.831 | 0.549 | 41.2 | LV | assumed | 30 | 4,300 |
<!-- END GENERATED: example_building_alpicat -->

The steps behind the `best` row:

1. **Energy.** Each module's annual POA comes from the `total` raster under
   its footprint, times its area, the module's efficiency and the loss chain
   of its orientation class. Coplanar modules are semi-integrated, and small
   string inverters are used ([chapter 6](06_losses.md)).
2. **Costs.** A farm building is costed with a sheet roof
   (`roof_coplanar_sheet`), plain modules and the commercial labour rate, at
   its own size ([chapter 7](07_costs.md)).
3. **LCOE.** Capex plus the discounted opex and inverter replacement, over the
   discounted energy ([chapter 11](11_economics.md)).
4. **Connection.** Under 100 kW AC it is LV. No MV/LV transformer is mapped
   within 500 m, so the building is taken to be 30 m from the network
   (`connection_via = assumed`). This is information only
   ([chapter 8](08_grid_connection.md)).

Loss chain and capex by item of `best`:

<!-- BEGIN GENERATED: example_building_losses_alpicat -->
| Term | Value |
|---|---|
| soiling | 2.00% |
| iam | 4.13% |
| temperature | 5.89% |
| lid | 1.00% |
| mismatch | 1.00% |
| dc cable | 0.79% |
| inverter | 1.70% |
| clipping | 0.01% |
| ac cable | 0.63% |
| availability | 1.00% |
| transformer | 0.00% |
| mv line | 0.00% |
| capex modules | 11,616 € |
| capex inverter | 1,480 € |
| capex structure | 2,960 € |
| capex bos | 5,919 € |
| capex civil | 15,224 € |
| capex soft | 3,431 € |
<!-- END GENERATED: example_building_losses_alpicat -->

## An arable parcel

Parcel 25-23-0-0-5-145-1 is SIGPAC arable land (TA) with a declared cereal.
The planner laid out every system its crop allows, in both directions and at
every pitch, and valued each one.

![Parcel](../images/manual/example_parcel_alpicat.png)

*Figure: the parcel's best scenario by NPV and its best scenario that keeps
the farm. Source: layers `ppv_*` of `parcel_pv.gpkg`.*

Its scenarios, by NPV (top 12):

<!-- BEGIN GENERATED: example_parcel_alpicat -->
| Scenario | kWp | kWh/kWp | €/Wp | NPV € | LCOE | Light lost | R low | Feasible | Win rate | Level | Connection € |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pv_fixed_EW_9.3m | 3,528 | 1,654 | 0.441 | 883,083 | 28.4 | – | 0.14 | no | 0.715 | MV | 911,017 |
| pv_fixed_NS_10.4m | 5,860 | 1,377 | 0.437 | 643,925 | 33.8 | – | 0.14 | no | 0.240 | MV | 966,991 |
| pv_single_axis_NS_6.8m | 2,422 | 1,784 | 0.491 | 539,642 | 30.3 | – | 0.14 | no | 0.000 | MV | 884,476 |
| apv_single_axis_NS_10.0m_cereal | 1,650 | 1,833 | 0.490 | 453,089 | 28.5 | 0.28 | 0.52 | no | 0.000 | MV | 865,957 |
| apv_interspace_EW_10.0m_cereal | 1,664 | 1,654 | 0.443 | 441,696 | 27.7 | 0.17 | 0.65 | no | 0.030 | MV | 866,285 |
| apv_single_axis_NS_12.0m_cereal | 1,375 | 1,851 | 0.492 | 386,550 | 28.3 | 0.23 | 0.60 | no | 0.000 | MV | 859,352 |
| apv_interspace_NS_10.0m_cereal | 3,232 | 1,364 | 0.438 | 386,266 | 33.2 | 0.09 | 0.50 | no | 0.000 | MV | 903,919 |
| apv_interspace_EW_12.0m_cereal | 1,383 | 1,654 | 0.445 | 363,856 | 27.8 | 0.14 | 0.70 | no | 0.015 | MV | 859,545 |
| apv_interspace_NS_12.0m_cereal | 2,700 | 1,364 | 0.439 | 318,610 | 33.3 | 0.06 | 0.58 | no | 0.000 | MV | 891,156 |
| apv_vertical_bifacial_EW_10.0m_cereal | 1,613 | 1,457 | 0.499 | 167,507 | 34.5 | 0.22 | 0.73 | yes | 0.000 | MV | 865,062 |
| apv_vertical_bifacial_NS_10.0m_cereal | 1,613 | 1,443 | 0.499 | 156,222 | 34.8 | 0.22 | 0.74 | yes | 0.000 | MV | 865,062 |
| apv_vertical_bifacial_NS_12.0m_cereal | 1,347 | 1,459 | 0.501 | 138,299 | 34.6 | 0.18 | 0.79 | yes | 0.000 | MV | 858,681 |
<!-- END GENERATED: example_parcel_alpicat -->

The parcel's choices:

<!-- BEGIN GENERATED: example_parcel_best_alpicat -->
|  | Value |
|---|---|
| Area | 3.68 ha, SIGPAC TA |
| Best by NPV | `pv_fixed_EW_9.3m`: 3,528 kWp, NPV 883 k€, LCOE 28.4 €/MWh, win rate 0.71 |
| Best that keeps the farm | `apv_vertical_bifacial_EW_10.0m_cereal`: 1,613 kWp, NPV 168 k€, R low 0.73, win rate 0.76 |
| NPV given up to keep the farm | 716 k€ |
| Connection of the best (information) | MV to R1-365:LLEIDA EST@25, 11,482 m, 911 k€ (258 €/kWp) |
| Export cap variant | 100 kW keeps 7% of the energy, LV, 12 k€ |
| Claiming capacity in turn | 0 of 2,822 kW at R1-299:498607@25 |
<!-- END GENERATED: example_parcel_best_alpicat -->

How it gets there:

1. **Layouts** ([chapter 4](04_parcel_systems.md)). Rows stop 5 m inside the
   parcel. Each system takes the direction, pitch and phase that fit most
   modules.
2. **Energy** ([chapters 5](05_irradiance.md) and [6](06_losses.md)). Each
   table's irradiation is read from its basis and corrected for row shading.
   It then goes through the loss chain of a parcel plant (3 % soiling,
   transformer and MV line above 100 kW AC).
3. **The crop** ([chapter 9](09_crop_light_and_yield.md)). The light is
   traced over the cereal's months, and the yield taken in the central and
   pessimistic responses. `R` is computed over the whole parcel.
4. **Value** ([chapter 11](11_economics.md)). The farm keeps today's margin
   on the open ground and on the cropped share times its yield. A PV field
   loses the farm's margin on its built area.
5. **Selection** ([chapter 10](10_compliance_and_selection.md)). The best is
   taken by NPV, and the best feasible scenario under the 40 % rule and
   `cat_2024`'s land-loss limit. The win rates come from 200 draws.
6. **Connection** ([chapter 8](08_grid_connection.md)). The connection of
   every scenario is precomputed beside it, in three ways:
   - at full power;
   - capped at the level below;
   - claiming capacity in turn with the other parcels.

   The best plant's medium-voltage line to Lleida Est, the nearest busbar
   with room, would cost about as much as its whole NPV. The cap at 100 kW
   would keep a few percent of its energy. When the other parcels claim
   Lleida Est's room first, nothing is left for it. None of this changed
   the ranking: weighing the connection is the job of whoever assesses a
   selection of parcels, which can share one line.
