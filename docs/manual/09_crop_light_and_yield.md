# 9. Crop light and yield

An agrivoltaic scenario is judged by the farm it keeps. greenshadow traces
the light that reaches the crop across the rows, weighs it by the months the
crop is in the field, turns it into a yield through the crop's response to
shade, and adds the parcel up into `R`, its relative agricultural production.
Details: [crop_light.md](../crop_light.md).

## Light traced across the rows

PV rows are long and repeat every pitch, so the light on the ground depends
only on where a point lies across the pitch.
[`crop_light.ground_light`](../../greenshadow/crop_light.py) works in that
cross section:

- **The row** is a few segments centred on `u = 0`: a fixed table or a tent
  ([`crop_light.fixed_section`](../../greenshadow/crop_light.py)), a vertical
  fence ([`crop_light.vertical_section`](../../greenshadow/crop_light.py)),
  or a single-axis tracker turning hour by hour
  ([`crop_light.tracker_section`](../../greenshadow/crop_light.py)).
- **The ground** is 50 strips across one pitch.
- **Beam.** Each daylight hour, a ray from each strip towards the sun crosses
  `n` panels of the periodic rows, counted in closed form. The strip gets
  `DNI · sin(altitude) · τⁿ`.
- **Sky diffuse.** 90 directions of the cross-section's half sky, each
  bringing `½ sin θ dθ` of an isotropic sky (crossed strings) times `τⁿ`.
- **Transmittance** `τ` is the module technology's: 0 for opaque modules,
  0.02 for bifacial glass-glass, 0.30 for `semi_transparent_30`.
- **Height.** The light is taken at the crop's `eval_height_m`: the ground
  for field crops, mid-canopy for trees.

![Rays](../images/manual/crop_light_rays.png)

*Figure: the shadow each system casts across three rows at three hours of
21 June. On North-South rows the tracker turns to the sun. Source:
`crop_light` sections, pvlib sun position at Alpicat.*

![Light profile](../images/manual/crop_light_profile.png)

*Figure: light lost on each strip across one pitch over the cereal's months
(November to June). Under interspace tables the loss is that of the
footprint, which is not cropped. Source: `crop_light.ground_light` on a
clear-sky year at Alpicat, which overstates the beam and so the shade.*

## The calendar

Only the hours of the crop's months count, so a winter cereal loses more
under the low winter sun than the yearly mean says. A summer crop under a
vertical fence loses less.

![Light by month](../images/manual/crop_light_months.png)

*Figure: mean light lost by month for the same five layouts. Source: as
above.*

## Response to shade

Each crop's yield follows a piecewise linear response (Laub et al. 2022):
no loss up to a `threshold` of light reduction, then `slope` of relative
yield per unit of reduction beyond it, applied strip by strip
([`crop_light.relative_yield`](../../greenshadow/crop_light.py)). The crop
catalogue (`crops.yaml`,
[`crop_light.load_crop_catalogue`](../../greenshadow/crop_light.py)) gives
each response in three variants, which until calibrated are the central
threshold ±0.05 and slope ±30 %:
- **central**;
- **pessimistic**: the low threshold and the high slope;
- **optimistic**.

The planner uses the central and the pessimistic ones; the 40 % rule always
uses the pessimistic one.

![Response curves](../images/manual/crop_response.png)

*Figure: relative yield against the reduction of light, per crop. Source:
`crops.yaml`.*

## R and the 40 % rule

The parcel's relative agricultural production is taken over the **whole
parcel**:

    R = [ (S_tot − S_build) + S_build · a · y ] / S_tot

The terms are:
- `S_build`, the built area;
- `a`, the cropped share of it: the posts' complement under overhead
  structures, the strip clear of the table and its buffers between rows;
- `y`, the relative yield.

The rule is `R_low ≥ 0.60`, with the pessimistic yield, and it is the
scenario's `agri_loss_limit_ok`. A PV field keeps only the ground outside it
([`parcel_pv._agri_traced`](../../greenshadow/parcel_pv.py)).

Worked through for overhead agrivoltaics over cereal, East-West rows, at the
cereal's pitch, on a parcel 80 % built (clear-sky year at Alpicat):

<!-- BEGIN GENERATED: r_example -->
| Step | What | Value |
|---|---|---|
| 1 | Section | 1P at 20°, 2.24 m across, lowest edge 4.5 m; pitch 7 m (cereal) |
| 2 | Light on 50 strips across the pitch, cereal months 11, 12, 1, 2, 3, 4, 5, 6 | mean reduction 0.396, worst tenth beyond 0.570 (min 0.249, max 0.586) |
| 3 | Yield strip by strip, central response (threshold 0.1, slope 0.9) | y = 0.733 |
| 4 | Same, pessimistic response (threshold 0.05, slope 1.17) | y_low = 0.595 |
| 5 | Cropped share of the built area (posts take 2%) | a = 0.98 |
| 6 | Parcel 80% built, the rest farmed as today | R = (1 − 0.8) + 0.8 · 0.98 · y = 0.775; R_low = 0.666 |
| 7 | 40 % rule: R_low ≥ 0.60 | met |
<!-- END GENERATED: r_example -->

## Two ways of giving the crop its light back

- **Semi-transparent modules** let τ through at every hour, and make τ less
  energy per module.
- **Agricultural-priority tracking** (`apv_overhead_tracking`) tracks the
  sun, except in a share of the daylight hours of the crop's months. In
  those hours it turns edge-on to the sun to let the light through
  ([`crop_light.agri_priority_rotation`](../../greenshadow/crop_light.py)):
  - the hours chosen are those with most beam on the ground;
  - the share is the least that keeps `R_low` at 0.60, found by bisection
    ([`parcel_pv._agri_priority`](../../greenshadow/parcel_pv.py));
  - the energy given up is the plane-of-array irradiation lost turning away
    ([`crop_light.tracker_energy_factor`](../../greenshadow/crop_light.py)),
    reported as `agri_mode_share`.

## The declared crop

Each parcel is laid out with the crop it actually grows. In Spain that is
FEGA's declaration of the previous campaign (`cultivo_declarado`, the
recinto's main product, `PARC_PRODUCTO`, and its second crop,
`CULTSECUN_PRODUCTO`), mapped to the crop catalogue. Elsewhere it is the
fiboa/HCAT crop code ([chapter 13](13_regions_and_data.md)). Where nothing
is declared, the SIGPAC use stands in, and a crop without a profile takes the
pessimistic default. A crop with a declared second crop is traced over each
crop's own months and their yields averaged.
