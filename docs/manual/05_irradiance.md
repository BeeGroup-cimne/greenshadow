# 5. Irradiance

The planners do not trace the sun module by module. They read annual
irradiation rasters that the terrain pipeline builds once per year from the
cast-shadow hillshades, the sky view factor and the hourly weather
([solar_energy.md](../solar_energy.md)):

- **`total`** gives the direct and diffuse irradiation on the surface itself.
  For a module flush with a roof, it *is* the plane of array.
- **`fourier_poa`** is a basis of five bands (`B_z`, `B_east`, `B_north`,
  `D_sky`, `GHI`). It gives the irradiation of any fixed tilt and azimuth,
  shadows included
  ([`shader.reconstruct_poa_from_basis`](../../greenshadow/shader.py)):

      POA = B_z cos β + sin β (B_north cos γ + B_east sin γ) + D_sky (1 + cos β)/2 + GHI · albedo (1 − cos β)/2

- **`vertical_basis`** gives the direct irradiation on vertical faces looking
  to the four cardinal points
  ([`shader.reconstruct_vertical_poa`](../../greenshadow/shader.py)), for the
  bifacial fences.
- **`tracking_basis`** gives the direct, sky and ground irradiation of a
  dual-axis tracker and of a horizontal North-South single-axis one
  ([`shader.reconstruct_tracking_poa`](../../greenshadow/shader.py)).

![Irradiance bases](../images/manual/irradiance_bases_alpicat.png)

*Figure: 2023 irradiation around Alpicat's showcase parcel (600 × 600 m,
without vegetation), from the four bases. Source: `2023/annual_solar_exposure_no_vegetation_*.tif`.*

The weather behind them is ERA5-Land, with the beam and the sky split as
validated against PVGIS-SARAH3 ([irradiance_era5.md](../irradiance_era5.md)).
Cast shadows come from the DSM and the trees, which are treated as a
semi-transparent medium
([hillshades_and_sky_view.md](../hillshades_and_sky_view.md),
[vegetation_canopy.md](../vegetation_canopy.md)).

## Shading between rows

The bases see the terrain, buildings and trees, but not the PV rows the
planner is about to lay. Each layout carries its own correction
([`parcel_pv._layout_factors`](../../greenshadow/parcel_pv.py),
[pv_tracking_irradiance_plan.md](../pv_tracking_irradiance_plan.md)):

The correction is worked out once per layout over the sun table and applied
as a factor:
- **Fixed rows** get none. They are spaced at least to clear the
  winter-solstice noon shadow, or wider where a crop sets the pitch.
- **Single-axis trackers** backtrack, so no row shades the next, but each
  turns less than it would alone. The factors are the direct and sky
  irradiation with backtracking over those without (pvlib `singleaxis`).
- **Dual-axis trackers** take the share of each tracker that the eight
  neighbours sunward of it cover, projected on the plane facing the sun.
  The lattice grows until that loss is at most 2 % of the beam.
- **Vertical fences** take the shadow each fence casts up the face of the
  next, per face.

The result is the scenario's `row_shading_factor`, which multiplies the
irradiation read from the basis before the loss chain
([chapter 6](06_losses.md)). This assumes that row shading and terrain
shading do not favour the same hours much, which holds away from steep
horizons.
