# greenshadow documentation

One document per computation. Each says what goes in, what comes out, how it
is computed, which parameters were tuned and against what, and what it does
not do. The repository [README](../README.md) is the overview;
[CHANGELOG](../CHANGELOG.md) lists what changed and when.

## The processing chain

```mermaid
flowchart TD
    A[Area of interest] --> W[Weather<br/>ERA5-Land + ERA5 fdir]
    A --> L[LiDAR tiles<br/>ICGC]
    A --> P[Parcels<br/>SIGPAC]
    A --> C[Building footprints<br/>cadastre]
    A --> G[Grid<br/>OSM + capacities]
    L --> DM[Digital models<br/>DSM, DSM without vegetation, DEM]
    C --> DM
    DM --> SVF[Sky view factor]
    DM --> CAN[Semi-transparent canopy]
    DM --> CR[Crop rows]
    P --> CR
    DM --> RF[Roof planes]
    RF --> OB[Roof obstacles<br/>usable area]
    L --> OB
    SVF --> OB
    ORT[Orthophoto] -. registered, SAM 3 .-> OB
    W --> SUN[Sun table<br/>positions + DNI/DHI]
    DM --> HS[Hillshades<br/>cast shadows]
    CAN --> HS
    SUN --> HS
    HS --> E[Irradiation rasters<br/>total, fourier_poa, vertical, tracking]
    SVF --> E
    SUN --> E
    E --> RPV[Rooftop PV]
    OB --> RPV
    E --> PPV[PV fields and agrivoltaics]
    CR --> PPV
    P --> PPV
    W --> SF[Site loss factors]
    CAT[(PV catalogue<br/>modules, losses, costs, grid rules)] --> LC[Loss chain and costs]
    SF --> LC
    LC --> RPV
    LC --> PPV
    G --> GD[Grid data<br/>nodes, lines, published capacity]
    CROPS[(Crop catalogue<br/>declared crop, response, frameworks)] --> CL[Crop model<br/>light traced across the rows, R]
    PPV --> CL
    RPV --> EC[Economics<br/>NPV, IRR, LCOE, LER]
    PPV --> EC
    CL --> SEL[Selection<br/>best, best that keeps the farm,<br/>Pareto, win rate]
    EC --> SEL
    GD --> GC[Connection<br/>level, point, cost, capacity]
    RPV -. sites .-> GC
    PPV -. sites .-> GC
    GC -. precomputed beside each scenario,<br/>never selects .-> SEL
```

The [manual](manual/README.md) follows the PV and agrivoltaic half of the
chain from the catalogues down, system by system, with figures.

`greenshadow.pipelines` runs the whole chain in one call per area; every
box above is also a public function that can be called on its own.

## Documents

| Document | Computation | Module |
|---|---|---|
| [pipelines.md](pipelines.md) | The chain in one call; its outputs and the styled QGIS project of each run; adding a region | `greenshadow/pipelines/`, `qgis_project` |
| [example_run_alpicat.md](example_run_alpicat.md) | A full run on one municipality: execution time of each stage, outputs, disk use | `greenshadow/pipelines/` |
| [data_sources.md](data_sources.md) | ICGC LiDAR and orthophoto, cadastre, SIGPAC, protected areas, ERA5, satellite | `lidar`, `orthophoto`, `rural_parcels`, `weather`, `satellite` |
| [pilot_data_sources.md](pilot_data_sources.md) | Every source of each pilot: provider, how it is fetched, what it gives, who may fetch it; what to put in the working directory by hand; credentials | all the region modules |
| [satellite_indices.md](satellite_indices.md) | NDVI (Sentinel-2) and LST (Landsat 8/9, MODIS day/night): masks, formulas, compositions, MODIS times and cache; the hypercadaster_ES LST models built on them | `satellite` |
| [digital_models.md](digital_models.md) | DSM / DEM from LiDAR: classification correction, cranes, gap filling, smoothing, tiling | `dsm_dem_estimation` |
| [hillshades_and_sky_view.md](hillshades_and_sky_view.md) | Sun tables, cast-shadow hillshades (CPU / CUDA), elevated shadows, videos, sky view factor | `shader` |
| [vegetation_canopy.md](vegetation_canopy.md) | Trees as a semi-transparent medium, tree crowns, growth since the flight | `shader` |
| [irradiance_era5.md](irradiance_era5.md) | Weather alignment and the beam/sky split, validated against PVGIS-SARAH3; GHI against the XEMA pyranometers and its station calibration | `shader`, `weather` |
| [solar_energy.md](solar_energy.md) | Irradiation rasters: modes, units, the one-pass reader, the POA bases | `shader` |
| [pv_tracking_irradiance_plan.md](pv_tracking_irradiance_plan.md) | Vertical and tracking bases, shading between rows, validation against pvlib | `shader`, `parcel_pv` |
| [roof_inference.md](roof_inference.md) | Roof planes from LiDAR and regularized facets | `buildings_infer`, `roofs_3d` |
| [roof_obstacles.md](roof_obstacles.md) | Chimneys, parapets, skylights, existing PV, walkable terraces ... from the LiDAR returns, the sky view factor and SAM 3 on the registered orthophoto; the usable area of each plane; validation against labels, debug figures | `roof_obstacles`, `orthophoto`, `sam3_worker`, `roof_obstacles_validation` |
| [rooftop_pv.md](rooftop_pv.md) | Modules and strings on the roof planes, per-building scenarios, their costs and LCOE | `dimensionate`, `rooftop_economics` |
| [crop_rows.md](crop_rows.md) | Plantation rows and working axes of the rural parcels | `crop_rows` |
| [grid_data.md](grid_data.md) | The grid of each pilot's region, built once and clipped per run: OSM substations and lines, the published access capacities for generation and demand, matched; OSM's coverage | `grid_data` |
| [grid_connection.md](grid_connection.md) | Where each roof and parcel connects: level by AC power, connection point (least cost, nearest, Voronoi, service area, feeder), cost, line loss, published capacity independent and sequential | `grid_connection` |
| [crop_light.md](crop_light.md) | Light on the crop traced across the rows, crop catalogue and declared crop, the 40 % rule, agrivoltaic frameworks, the best scenario that keeps the farm | `crop_light` |
| [parcel_sources.md](parcel_sources.md) | Parcels from any region in one schema: SIGPAC with FEGA's declarations, fiboa/HCAT (Portugal's IFAP), the Hellenic Cadastre from data.gov.gr; the Portuguese parcels-and-grid screening | `parcel_sources`, `hellenic_cadastre` |
| [parcel_pv.md](parcel_pv.md) | PV fields and agrivoltaics on the parcels, costed and ranked | `parcel_pv` |
| [pv_catalogue_table.md](pv_catalogue_table.md) | Every PV system costed at a reference size, by item (generated) | `pv_catalogue` |
| [visibility.md](visibility.md) | From how much of the land within 1-20 km a PV structure (1-6 m) or a wind turbine (50-200 m) is seen: GLO-30, the run's DSM and WorldCover, a GPU viewshed, per parcel, scenario and map | `visibility` |
| [wind.md](wind.md) | The Global Wind Atlas' indicators per parcel; the reference turbine placed over the area and valued | `wind` |
| [pv_losses.md](pv_losses.md) | Loss chain from POA to grid: site factors with pvlib (IAM, temperature, clipping, cable I²R) per elevation band, cables, PR equivalent | `site_factors` |
| [manual/](manual/README.md) | The PV and agrivoltaics manual: modules, one card per system, irradiance, losses, costs, grid connection, crop light and the 40 % rule, selection, economics, worked examples, and wind potential (figures and tables generated by `helpers/build_manual.py`) | all of the above |
| [pv_systems_costs_agrivoltaics_plan.md](pv_systems_costs_agrivoltaics_plan.md) | Plan (in Spanish): PV system catalogue, losses, costs, grid connection, 40 % crop-loss rule, prices, Friuli-Venezia Giulia, Portugal with LiDAR, Crete; phases F0-F10 done | `pv_catalogue` |

## Conventions used throughout

* **Azimuths** are degrees from North, clockwise (180 = South), for the sun,
  panels and rows alike. Slope and aspect **rasters** written by the
  digital-model builder are in **radians**; the per-plane `tilt_deg` /
  `azimuth_deg` columns of the roof planes are in degrees.
* **Energy units.** The `total`, `monthly` and `fourier_decomposition`
  irradiation rasters are **Wh per pixel** (Wh/m² × pixel area). The
  `fourier_poa`, `vertical_basis` and `tracking_basis` bases are **Wh/m²**.
  See [solar_energy.md](solar_energy.md#units).
* **Caching.** Every product is written to disk and reused on the next call
  unless an `overwrite` / `update` / `recalculate_*` flag says otherwise. A
  change upstream (e.g. a rebuilt DSM) does not invalidate what was derived
  from it; pass the flag.
* **CUDA** is used when a GPU, its driver and libNVVM are usable
  (`cuda=None`, the default, decides). Install the toolkit with
  `pip install "numba-cuda[cu13]"`. Every CUDA path has a CPU twin.

## Tests and evaluation scripts

All at the repository root, runnable as `python <script>`:

| Script | Checks |
|---|---|
| `test_aoi_masking.py` | AOI masking of the DSM builder |
| `test_crane_removal.py` | Crane / thin-tall-outlier filter on synthetic scenes |
| `test_hillshade_optimization.py` | Hillshade generation |
| `test_sky_view_factor.py`, `test_svf_simple.py`, `test_svf_large.py` | Sky view factor |
| `test_solar_energy_backends.py` | CPU and CUDA energy sums agree; one pass equals one call per mode |
| `test_tracking_basis.py` | Vertical and tracking bases against pvlib |
| `test_crop_rows.py` | Crop-row detection on synthetic canopies |
| `test_parcel_pv.py` | Parcel PV and agrivoltaic scenarios on a synthetic basis |
| `test_pipelines.py` | The region-agnostic pipeline on a synthetic DEM, offline |
| `test_roof_obstacles.py` | Residuals, clusters, raster and SVF detectors, fusion and setbacks, CRS round trip, PV planner on the usable area, walkable terraces |
| `test_orthophoto.py` | Orthophoto reading and reprojection, co-registration on a synthetic village with a known offset, flight dates, pipeline stage (`--network`: one ICGC tile) |
| `test_sam3.py` | SAM 3 windows, shift, filters, cache, fusion and pipeline stage with a stand-in segmenter; the worker protocol with a tiny random SAM 3 (`--sam3-python`; `--network`: gated checkpoint reported) |
| `test_obstacle_validation.py` | Metrics on known polygons, per-detector table, roof types and sample, labelling template, debug figures |
| `eval_irradiance_pvgis.py` | Beam/sky split against PVGIS-SARAH3 for any point and year |
| `eval_crop_rows.py` | Detected crop rows against hand-drawn ones |
| `diagnose_crane.py` | Why each thin tall object was removed or kept |
