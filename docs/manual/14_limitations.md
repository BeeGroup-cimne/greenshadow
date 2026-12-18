# 14. Limitations

What the PV and agrivoltaic layer does not do, what is provisional, and what
is still to calibrate. Each topic document has its own list:
[pv_losses.md](../pv_losses.md), [rooftop_pv.md](../rooftop_pv.md),
[parcel_pv.md](../parcel_pv.md), [crop_light.md](../crop_light.md),
[grid_connection.md](../grid_connection.md), [grid_data.md](../grid_data.md),
[visibility.md](../visibility.md), [wind.md](../wind.md).

## Not modelled

- **Self-consumption.** Roofs are valued as exporting plants: capacity,
  cost and LCOE, with no load profiles and no NPV.
- **Assessing the connection.** Connections are precomputed per site and
  never chosen or valued. The lines follow OSM's roads, and in the
  sequential mode the parcels' best that connect to one point share them
  ([chapter 8](08_grid_connection.md)); the operator's actual decision is
  left to the assessment of a selection.
- **Visibility weighed.** How visible each scenario is
  (`visible_pct_{r}km`) is reported, not scored: no framework of
  [chapter 10](10_compliance_and_selection.md) limits it.
- **Wind in the parcel's choice.** The reference turbines are placed and
  valued apart ([chapter 15](15_wind_potential.md)); a parcel's best is
  always a PV scenario.
- **High-voltage plants** are flagged `HV_out_of_scope` and not costed.
- **Light along the rows.** The crop-light tracer assumes infinite rows, so
  the light at the rows' ends, reflections and the crop's own canopy are
  left out. The reduction of the whole spectrum is taken as PAR's.
- **Crop quality** (fruit size, colour) and the microclimate's benefits:
  less heat stress, less water lost, hail. Only tonnes respond to light.
- **Storage, curtailment by the operator, prices by hour.** Energy is valued
  at one annual price.

## Provisional

- **Costs.** Most catalogue values are 2026 estimates with wide ranges, to
  calibrate against partner quotes (plan question 4). Reference prices are
  plan question 3.
- **Shade responses** come from the literature (Laub et al. 2022). Their
  ±0.05 / ±30 % variants are placeholders, and a crop without a profile takes
  the pessimistic default.
- **Frameworks.** The thresholds of `crops.yaml` must be checked against the
  texts in force. Spain's CAP eligibility of agrivoltaics is pending
  regulation, so `cap_eligible` equals the 40 % rule.
- **Capacity.** Published capacity is indicative and dated, and the CNMC
  says its map is not binding. Portugal's substations are placed on OSM by
  name.
- **Declared crops** are the previous campaign's, and only the main line of
  each recinto.
- **Grid rules** for Italy, Portugal and Greece are Spain's until they have
  their own (`grid_rules_assumed`).

## Approximations worth knowing

- The loss chain's per-site factors are those of an unshaded reference panel
  of each orientation class, not of each module's own hours.
- Row shading is a per-layout factor, assumed independent of terrain
  shading.
- The Monte Carlo moves NPV linearly with each draw. It does not redraw
  layouts or energy.
- The cash flows have no tax, financing or subsidy, and an agrivoltaic plant
  earns no CAP payment.
