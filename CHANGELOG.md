# Changelog

What changed in greenshadow, newest first. Dates are those of the commits;
"Unreleased", when present, is the working tree on top of the last one. The
documents in [docs/](docs/README.md) describe the current behaviour in
detail.

## Unreleased

### Added
- **Visibility** (`visibility`, `PipelineConfig.visibility`, on by
  default): the share of the land within 1, 5, 10 and 20 km from which a
  structure 1-6 m (PV) or 50-200 m (wind turbines) tall is seen by someone
  on the ground (eye 2 m above the DEM), past the terrain, the DSM's trees
  and buildings, WorldCover's cover where the surface lacks it, and the
  Earth's curvature; on a 30 m grid of GLO-30 and the run's own DEM/DSM, a
  CUDA viewshed (CPU twin). Per parcel (`visibility/parcel_visibility.gpkg`),
  per scenario at its own height (`visible_pct_{r}km`, `best_visible_pct_*`;
  scenarios gain `height_m`), as a 100 m map (`visibility/visible_share.tif`)
  and per turbine.
- **Wind** (`wind`, `PipelineConfig.wind`, on by default): the Global Wind
  Atlas 3 (speed and power density at 10-200 m, IEC capacity factors,
  Weibull, air density) per country, on every parcel; the catalogue's new
  reference turbine (`wind` section: 5.6 MW, rotor 160 m, hub 120 m) placed
  best first over eligible land (500 m from buildings, 4 rotors apart,
  slopes to 15°, CF from 0.20) and valued (`wind_price_eur_mwh`);
  `wind.gpkg`. `SolarPipeline.country_code` per region.
- **QGIS:** Wind and Visibility groups (`style_turbines`, `style_visibility`,
  `style_measure`).
- **Grid connections along the roads, shared per connection point**
  (`grid_routes`, `PipelineConfig.grid_routes`, on by default): each
  connection line follows OSM's drivable ways (`load_osm_roads`, kept in
  `grid/roads.parquet`; `RoadRouter`), its length the route's instead of
  the straight line times 1.3, and the least-cost choice weighs candidates
  by it (`connection_routed`). In the sequential mode the medium-voltage
  plants of one connection point share a tree of lines (`shared_routes`):
  each stretch carries the power behind it, in circuits of
  `mv_circuit_max_kw` (new catalogue rule, 10 MW), and its cost and loss
  are split by power (`seq_route_*`, `seq_shared_connection_eur`,
  `seq_shared_loss_grid_line`); the `connection_routes` layer draws them.
- **The Hellenic Cadastre from data.gov.gr** (`hellenic_cadastre`): the
  parcels of the regions where the cadastre is in operation, one zipped
  shapefile per region, found in the dataset's listing, kept in
  `{wd}/greece_cadastre/` and downloaded again when a newer edition is out
  (checked every 7 days). The Crete pipeline takes them by default
  (`cadastre_dir`, `cadastre_region="kritis"`): 1.59 million parcels in
  Crete, Tybakio covered whole, against the Region's WFS with the towns
  only, now the fallback.
- **The grid of the pilot's whole region in each run's QGIS project**: the
  "Grid of {region}" group reads `grid_capacity/regions/<pilot>` (each run
  records it in `grid/region.json`; older runs are found from
  `grid/SOURCES.txt`); the areas served by each node stay the run's.
- **Weather corrections** (`PipelineConfig.weather_corrections`, on by
  default; `--no-weather-corrections`; Catalonia's `--weather-dir` reuses
  another hypercadaster_ES directory's ERA5-Land and station caches), from hypercadaster_ES 1.7.1's
  `weather.point_weather`:
  - **GHI calibrated with the weather stations' pyranometers** by month, in
    Catalonia (XEMA), before the beam / sky split, so every irradiation
    raster, POA basis, site factor and the crop light follow
    (`weather.station_ghi_factors`, `weather.calibrate_ghi`;
    `ghi_station_factors.csv`). ERA5-Land is 12–19 % too bright under the
    Lleida plain's winter fog; Alpicat 2023: 0.91 in January, 0.88 in
    December, the year's total unchanged. No calibration outside Catalonia
    ([irradiance_era5.md](docs/irradiance_era5.md) §1.4).
  - **PV temperature losses per elevation band** of the parcels and roofs
    (`weather_band_m`, 100 m): the site factors of each band on ERA5-Land
    brought to its height, its distance from the sea (Spain's census tracts;
    Crete's outline) and, in Catalonia, the stations' daily extremes
    (`weather.corrected_point_weather`,
    `site_factors.compute_banded_site_loss_factors`, `EnergyFactors.at`;
    the planners' `weather_bands=`, and each parcel's or roof plane's
    `elevation_m`). Tybakio: 23 bands from 54 to 2,220 m, `f_temp` −0.3 to
    +1.8 % against the centroid; Alpicat: +0.3 % from the stations
    ([pv_losses.md](docs/pv_losses.md) §2.1).
  - Region hooks `weather_stations(aoi)` (Catalonia: XEMA, and AEMET with a
    key) and `weather_coast(aoi)` (Catalonia: census tracts; Crete: OSM's
    municipalities); config `weather_grid_dir`, `glo30_dir`, Catalonia's
    `weather_stations_dir`.
- Irradiation rasters record the GHI they were made of
  (`weather_signature.json`) and are made again when it changes.

### Fixed
- **Large areas ran out of memory** (Alcórrego e Maranhão, 12,875 ha at
  0.5 m: killed at 54 GB building the canopy, and its annual irradiation
  would have needed ~90 GB): above 200 million pixels the canopy is built in
  tiles into memory-mapped arrays (`_build_canopy_model_tiled`, the same
  model as whole), each hillshade is written straight from the GPU a band of
  rows at a time, and the irradiation is summed in bands of rows that fit
  the GPU or the host (`_energy_band_rows`, bit for bit the same).
  `detect_tree_crowns` takes `peak_window_px` and `allowed`.
- **Temperature, wind, humidity, pressure and cloud cover read at their own
  hour** (`shader._attach_weather`): ERA5's are values at the stamp, but
  moved half an hour early with the GHI, an hour mean. Only the hour means
  move now (`shader.HOUR_MEAN_COLUMNS`); a frame averaged over the hour
  ending at its stamp moves whole (`_weather_is_averaged`). Alpicat's
  temperature factor: +0.17 %.
- `recalculate_digital_models` rebuilds the hillshades and the irradiation
  too, not only the DSM and DEM they are made of.

### Changed
- **Runs go to `{wd}/results/{country}/{name}`** (`PipelineConfig.results_dir`,
  default `{wd}/results`; `SolarPipeline.country`: `Spain`, `Portugal`,
  `Italy`, `Greece`), apart from the shared downloads in `{wd}`. Runs made
  before are to be moved there to be reused; `qgis_project.run_wd` finds the
  working directory of either layout.
- **Crete's DEM is the Copernicus GLO-30 by default**: the partner's
  contours only with `--contours` (their file when no path is given;
  `contours_path="partner"`); `--no-contours` is gone. The DEM records its
  source (`DEM_SOURCE`, `dem_terrain.dem_source`) and one on disk of the
  other source is built again, with its sky view factor, hillshades and
  irradiation.
- **hypercadaster_ES >= 1.7.2** (the `weather` and `grid` extras; was
  >= 1.2.3). Brings its microclimate corrections (1.6), the ERA5-Land cache
  keyed by mode and averaged rows as the hour ending at the stamp,
  `weather.point_weather`, station factors for GHI / wind / rain / dew point
  and the coastline from any land polygon (1.7.1). greenshadow loads ERA5-Land
  in `instantaneous` mode, so its weather values are unchanged; the cached
  files are renamed once to `..._instantaneous.parquet` on the next load.
- **Docs: results of the Crete reruns of 2026-12-18** on data.gov.gr's
  cadastre with the connection lines along the roads: Tybakio 14,411
  parcels laid out (46,880 plots under 0.2 ha), 10,482 GWh/year against
  17,230 on 100 m cells; Heraklion nearly unchanged (9,751 GWh/year); the
  shared lines of each (`parcel_sources.md`, `grid_connection.md`,
  `pv_losses.md`, manual chapter 13).
- **Docs: results of the reruns of 2026-12-17** with the weather corrections
  and, in Crete, GLO-30: Alpicat (roofs 67.72 GWh/year, +0.5 %; PV fields
  1,271.3 GWh/year, −1.4 %; `example_run_alpicat.md`, `crop_light.md` and
  the manual), Tybakio (17,230 GWh/year, −0.7 %) and Heraklion (9,759
  GWh/year, −3.2 %) in `parcel_sources.md` and the manual's chapter 13, the
  elevation bands of the three in `pv_losses.md` §2.1.

## 1.4.0 - 2026-12-10 - Multi-year MODIS LST with a per-year cache

### Added
- **`get_modis_lst_years`**: several years of `get_modis_lst` with a per-year
  GeoTIFF cache (`{cache_dir}/{name}_{year}.tif`, one band per observation
  described `"{platform} {pass} {UTC ISO time}"`, tagged with the query and
  `missing_days`). A year of MODIS is ~1 400 Planetary Computer requests
  (~3 min) whatever the area's size; a cached year is reused unless
  `update`, a different query, or a smaller area than the one asked for.
  hypercadaster_ES's MODIS day/night LST fusion gathers through it (it
  cached the years itself with 1.3.0, in the same files, which are reused).
  The current year is gathered up to yesterday and kept as cached until
  `update` (live check, Cubells 2024: 801 observations in 2 min 50 s, read
  back identical from the cache).
- `get_modis_lst` and `get_modis_lst_years` are in `greenshadow.__all__`,
  with stubs when the satellite extra is missing.

## 1.3.0 - 2026-12-09 - Landsat LST stack, MODIS LST, SAS tokens renewed

### Added
- **`get_lst(composition="stack")`** (also `get_ndvi`): every day with at
  least one clear pixel, dims `(time, y, x)`, NaN where cloudy, each day
  stamped with its UTC acquisition time (the mean `datetime` of its STAC
  items) instead of odc's group label. hypercadaster_ES's LST model pairs
  each date with the ERA5-Land weather at that minute.
  `get_vegetation_surface_indices` refuses it, as Sentinel-2 and Landsat
  are not acquired on the same days.
- **`get_modis_lst`**: daily MODIS LST at 1 km from Planetary Computer's
  `modis-11A1-061` (Terra and Aqua, day and night passes), the daily cycle
  a single Landsat overpass cannot see. Pixels are kept by their QC
  (produced, error within `max_lst_error_k`); each observation's UTC time
  comes from the per-pixel view times, since the orbits have drifted from
  their nominal hours. Gaps in the archive are reported in `missing_days`.
  Exported from `greenshadow`.

### Fixed
- **Planetary Computer URLs are signed at read time**, so long loads
  survive the ~1 h SAS token. The items were signed once at search time; a
  load that outlived the token had every later read rejected, and with
  `fail_on_error=False` the composite was silently built from what had
  arrived before. Signing a URL that already carries a token is a no-op in
  `planetary_computer`, so the search now returns unsigned items and
  `odc.stac.load` gets `patch_url=planetary_computer.sign`.

Tests: `tests/test_satellite.py` (stack, MODIS QC and UTC time, read-time
signing offline; stack and MODIS over Cubells live with
`GREENSHADOW_LIVE_STAC=1`).

## 1.2.4 - 2026-12-09 - ERA5-Land at a second point of a cached square

### Fixed
- **ERA5-Land at a second point of the same degree square.** hypercadaster_ES
  caches a point's series under its whole-degree box, so the first point
  asked for in a box was the only one kept and another point of it got no
  weather at all (Alcórrego e Maranhão after Ervedal: 0 records).
  `load_ERA5Land_with_direct_radiation` now loads such a point into its own
  directory, `{weather_data_dir}/era5land_point_<lat>_<lon>`
  (`tests/test_weather.py`).

## 1.2.3 - 2026-12-09 - Satellite NDVI and LST fixed

### Fixed
- **`import greenshadow` with the `satellite` extra installed.**
  `satellite.py` annotated its returns with `rioxarray.DataArray`, which
  does not exist; the `AttributeError` got through the `ImportError` guard
  of `__init__.py` and took the whole package down. Tested with the extra
  installed (`tests/test_satellite.py`).
- **`get_lst` works**, from the Landsat Collection 2 Level-2 surface
  temperature (`lwir11`, ST_B10) of Planetary Computer instead of the
  Level-1 band 10 of the USGS STAC, whose asset keys were wrong and whose
  files need an EROS login or a requester-pays bucket. The product is
  already corrected for the atmosphere and emissivity, so the
  Jiménez-Muñoz & Sobrino algorithm, its NDVI emissivity (whose NIR was
  scaled with the offset) and **the `water_vapor` parameter are gone**.
  Clouds, cirrus and shadows are masked per pixel with `qa_pixel`, and the
  clear observations are composited like the NDVI's, instead of taking the
  whole scene with the lowest cloud cover. It returns a DataArray in °C
  clipped to the polygon, not `(ndarray, dict)` cut to the bounding box.
- **`get_ndvi(composition="best_scene")`** ranks the days of the loaded
  stack (most clear pixels over the area, then lower scene cloud cover);
  it took the index of the least cloudy STAC item, which is not the same
  order, and picked another date.
- **Sentinel-2 offset per scene.** `l2a_offset=None` (the new default)
  applies −1000 to processing baseline 04.00 and later and 0 before, so a
  range across 2022-01-25, or before it, is right.
- **Satellite reads on municipality-sized areas.** Loaded in 2048-pixel
  dask tiles (Lleida's NDVI went over 5 GB before); GDAL with odc's cloud
  defaults, a 60 s timeout and 5 retries; `fail_on_error=False`, so a
  truncated tile drops one observation instead of the area, and a
  `ValueError` when nothing could be read. rasterio's
  `NotGeoreferencedWarning` from odc's in-memory reproject is silenced.
- **Pixels outside the polygon are NaN**, not the band's `_FillValue`
  (0 °C for Landsat).
- **Crop rows read back outside Spain.** A second run over a municipality
  whose `crop_rows.gpkg` was already there filtered its parcels by SIGPAC's
  `uso_sigpac` and stopped (FVG, Portugal); the parcels of the common schema
  are now filtered by `is_agricultural` and `pv_excluded`, as on detection
  (`parcel_sources.agricultural_parcels`).

### Changed
- **`get_vegetation_surface_indices` returns an `xarray.Dataset`** with
  `ndvi` and `lst` on one grid, chosen with the new `crs` and `resolution`
  (also on `get_ndvi` and `get_lst`), and `ndvi_*` / `lst_*` attrs with the
  scenes and dates of each; it returned a dict of an NDVI DataArray and an
  LST array on different grids. `water_vapor` is gone here too.
- `satellite` extra: `odc-stac>=0.3.9` (for `fail_on_error`), and `xarray`
  and `dask`, which the module imports.
- The working directory of the examples and defaults is
  `/mnt/data2/greenshadow`.

## 1.2.2 - 2026-12-03 - Published on PyPI

### Added
- **Published on PyPI.** `.github/workflows/publish.yml` builds the package
  and publishes it on PyPI whenever a push to `master` brings a `VERSION`
  in `setup.py` that PyPI does not have yet (or by hand from the Actions
  tab), then tags the commit `v<VERSION>` and creates the GitHub release
  with this file's section as its notes. PyPI trusted publishing: no token.

### Fixed
- **The package carries `data/grid/*.csv`.** `package_data` left out
  `it_reverse_flow_2025.csv`, which `grid_data` reads for FVG's grid, so an
  install from PyPI would have lacked it.
- **Python 3.12 or later** (`python_requires`, classifiers, README).
  `rural_parcels` evaluates `str | None` annotations at import, which
  breaks `import greenshadow` before 3.10, and the `weather` and `grid`
  extras need `hypercadaster_ES`, which asks for 3.12.
- `setup.py`: the licence only as `license='EUPL-1.2'`, without the
  classifier setuptools deprecates; the Documentation link on `master`,
  not `main`.
- **README for PyPI.** Its links to `docs/`, `example/`, `CHANGELOG.md`
  and `usecase.md` are absolute GitHub URLs, so they also work on PyPI's
  page; installation from PyPI, with the GDAL bindings at the system
  library's version first, and from a clone for development; the
  citation's year and version.
- **Authors as in the README**: Jose Manuel Broto and Gerard Mor, with
  their CIMNE addresses, in `setup.py`, `__init__.py` and the citation.

## 1.2.1 - 2026-12-03 - Grid by region with demand capacity, Crete cadastre and buildings, complete requirements

### Added
- **The grid by region, with demand capacity.** Each pilot's grid is built
  once for its whole region (Catalonia, Alto Alentejo, FVG, Crete, and 15 km
  around) in `{grid_data_dir}/regions/<pilot>/`
  (`grid_data.regional_grid`, with `REGION.json`) and each run clips its own
  (`clip_grid`); it is built again after `grid_max_age_days` (31), when its
  inputs change, or with `--grid-refresh`. A Portuguese run outside Alto
  Alentejo gets its own district. Capacity is matched to OSM once for the
  region: in FVG 36 of the 39 listed substations instead of 8 around
  Pradamano. Nodes carry the room for new load beside the generation's
  (`DEMAND_COLUMNS`): e-distribución's demand files and the CNMC's
  `Demanda_en_Distribucion` and `Demanda_en_Transporte_v2`, attached to the
  generation nodes (`attach_demand`); E-REDES's substation load
  (`carga-na-subestacao`); E-REDES's transformer stations with their rating,
  use band, contracted load and connected generation. Connections carry
  `node_demand_available_mw`. `osm_quality` runs in one pass and keeps each
  area's polygon (`osm_quality.gpkg`).
- **Data sources by pilot** (`docs/pilot_data_sources.md`): each source's
  provider, connection, description and access, the files to put in the
  working directory by hand, and the credentials.

### Fixed
- **`setup.py` lists every library the package imports.** Added to the
  requirements: beautifulsoup4, duckdb, imageio, numba, opencv-python,
  psutil, pvlib, pyarrow, pyogrio, pytz, scikit-image, threadpoolctl. New
  `satellite` extra (pystac-client, planetary-computer, odc-stac,
  rioxarray) and `all`; polars and cdsapi in `weather`, astropy in
  `solar`, pyvista in `viz3d`.
- `setup.py` declares the EUPL 1.2, the licence in `LICENSE`, not MIT.
- `dsm_dem_estimation`: `reclassify_unclassified=True` imported its own
  function from a module that does not exist.

## 1.2.0 - 2026-11-26 - PV catalogue and costs, grid, pilots in Portugal, FVG and Crete, ICAEN rooftops

### Added
- **Roofs in Portugal and FVG.** Catalonia's roof stage (detector with its
  tuned settings, obstacle LiDAR, building uses) moved to
  `pipelines/lidar_roofs.LidarRoofs`, which the Portuguese and FVG
  pipelines now share; `--no-roofs`, `--no-roof-obstacles`,
  `--lidar-obstacles` (and, with an orthophoto, `--roof-imagery`) on all
  three. The roofs come from the LiDAR's building class; their use from
  Overture's buildings (`overture.overture_buildings`,
  `overture_building_uses`), where OSM tags one. Portugal registers the DGT
  orthophoto with `--roof-imagery`. The roof detector reads a tile's own
  LAZ path, not only ICGC file names.
- **Portugal from DGT's data centre without the community downloader.**
  `pt_data.CDDClient` signs in to the CDD with the user's account, searches
  its STAC catalogue and fetches each file through a fresh single-use link;
  `download_dgt_lidar` now runs in-process (LAZ and the 50 cm / 2 m models,
  `{name}.part` then renamed, files already there kept) and needs no
  `DGTCD_DOWNER`. `DGT_CDD_USER` is accepted for `DGT_CDD_USERNAME`.
- **DGT orthophotos** (`orthophoto.dgt_orthophoto`): `ORTOS-{year}` of
  mainland Portugal, 25 cm, read a 1 km window at a time from the
  cloud-optimised sheets and cached like the ICGC's, the alpha band as the
  mask; 2025 is dated by its flight window (29 March - 26 July).

### Fixed
- **Portuguese LiDAR flight date.** `pt_data.lidar_survey_dates` took the
  LAZ headers' creation date, the processing's (2025-01-22 in Évora) and
  not the flight's (2024-04-16); it now reads the points' GPS time.
- **Crop rows outside Spain.** `detect_crop_rows` asked for SIGPAC's
  `uso_sigpac` and stopped the FVG pipeline after its terrain. Parcels of
  the common schema now go through `agricultural_parcels`, keep their
  `parcel_id`, and their woody `crop_group` takes a spacing band
  (`CROP_GROUP_SPACING_PRIORS`: SIGPAC's, but vineyards up to 4.5 m, since
  Pradamano's are planted 4.0 m apart).
- **FVG vineyards had no canopy.** The FVG survey leaves low vegetation as
  class 1, which the LiDAR builder drops from every model, so Pradamano's
  vines were in no surface and crop rows found 1 planted parcel of 1,560.
  FVG now reads class 1 as low vegetation
  (`build_digital_model_from_lidar_tiled(class_remap=)`,
  `lidar_terrain.UNCLASSIFIED_AS_LOW_VEGETATION`).
- The FVG and Portuguese pipelines took Madrid's time zone; they now take
  `Europe/Rome` and `Europe/Lisbon` (`tz_local`). Annual sums barely move;
  the days of a daily analysis start at local midnight.

### Changed
- **Rooftop PV by ICAEN's criteria** (*Criteris per al màxim aprofitament
  fotovoltaic de les cobertes dels edificis*, 2023, and its 2025 update;
  `docs/rooftop_pv.md` §1 maps them one by one). Flat roofs: racks face the
  side of the building nearest the South instead of due South, at 5, 10 and
  15° (`rack_05` ... `rack_15`, were `south_00` ... `south_35`: flat modules
  do not wash clean, steep racks waste the roof); tents along either axis of
  the building (`tent_10`, `tent_15`, were `ew_*` on a North-South ridge;
  `ew_tilts`, `ew_aisle_m`, `ew_tents_per_aisle` are now `tent_tilts`,
  `tent_aisle_m`, `tents_per_aisle`); the rack rows clear of each other
  four hours around winter-solstice noon (`row_shadow_factor`,
  `row_shading_hours`), not just at noon. Pitched roofs: North faces are
  equipped up to 25° (`north_max_tilt_deg`), and the pipeline no longer
  passes `allowed_azimuth_range=None`. A band along the facades, 5 % of
  each roof, is kept clear (`facade_clear_fraction`). `flat_azimuth_deg=180`,
  `row_shading_altitude_deg` and the old `flat_tilts` bring the former
  layouts back. Alpicat (full run of 2026-11-25): `best` 112,695
  modules, 53.1 MWp, 67.4 GWh/year, against 116,658, 54.5 and 69.3 - the
  flat 0° modules that won most flat roofs give way to tents (11.4 GWh)
  and 5° racks (2.8 GWh); the facade band takes about 0.9 GWh and the
  steep North faces 0.2. Tents, now aligned, fit on 487 buildings instead
  of 449 and yield 12 % more. Median building unchanged (p10 −6 %,
  p90 +5 %). The rooftop systems keep their keys (`roof_flat_south`,
  `roof_flat_ew`). Alpicat was run again from scratch with them
  (`docs/example_run_alpicat.md`: 2:04 h, the rooftop planner 1:32 against
  0:30 before), and the manual's roof plans and Alpicat tables rebuilt.
- **The grid connection is precomputed, never assessed** (decision of
  2026-11-10): every roof and parcel scenario carries its connection -
  level, node, distance, cost in three variants, line loss, published room,
  `connected_share`, and above low voltage the export-capped variant
  (`export_cap_kw`, `export_kept`, `cap_*`; `grid_connection.connection_columns`)
  - but none of it changes the scenario's costs, energy or value, nor the
  parcel's best: the capex's grid item is `Economics.fixed_project_cost_eur`
  only. The plant is no longer cut to its node's capacity, the
  `grid_sizing` choice is gone (both variants are reported), the sequential
  mode only records the node each parcel's best would get (`seq_*`), and
  feasibility no longer depends on the grid. Assessing a selection of sites
  with its connection is left to the web viewer that selects them.
- **Itemised costs from the PV catalogue** for the parcel scenarios
  (`plan_parcel_pv_scenarios(cost_model="catalogue")`, the default;
  `pv_catalogue.estimate_capex` / `estimate_opex`): modules of each system's
  `module_tech` with the installer's margin, inverters by size, structure
  (`MountingSystem.structure_cost_key`), electrical BOS, site works and
  installation, fence around PV fields and grazing, soft costs, agronomic
  monitoring; O&M, insurance and the inverters' replacement in year 13
  (`project_cashflows(one_off_eur=)`). Margins, labour and soft costs scale
  with the plant's size. Every item in three variants: `capex_*_eur` by
  item, `capex_eur_wp`, `opex_*_eur_year`, and `capex_eur_low` / `_high`,
  `npv_eur_low` / `_high`, `lcoe_eur_mwh_low` / `_high`.
  `cost_model="flat"` keeps the flat €/Wp of each system. Alpicat (2023,
  loss chain): PV field capex 0.55 → 0.44 €/Wp, overhead agrivoltaics 0.95
  → 0.99; the best system changes on 34 % of the 837 parcels, agrivoltaics
  win on 354 instead of 206 (fenceless interspace rows and grazing over
  fenced fields); 801 parcels have a positive NPV (815 before).
- **Standard module formats**: `DEFAULT_MODULES` are 2382, 2278 and 1762 ×
  1134 mm (were 2.30, 2.20 and 1.78 × 1.14 m), and both planners default to
  the catalogue's TOPCon efficiency, 0.23 (was 0.21). Alpicat roofs, `best`:

  | | Before | After |
  |---|---|---|
  | Buildings | 1,333 | 1,338 |
  | Modules | 114,432 | 116,658 |
  | Smallest size | 107,379 × 1.78 m, 45.76 MWp | 110,957 × 1762 mm, 50.99 MWp |
  | Middle size | 4,469 × 2.20 m, 2.35 MWp | 3,227 × 2278 mm, 1.92 MWp |
  | Largest size | 2,584 × 2.30 m, 1.42 MWp | 2,474 × 2382 mm, 1.54 MWp |
  | Total | 49.53 MWp, 62.72 GWh/yr | 54.45 MWp, 69.32 GWh/yr |

  Parcels: the 2382 mm module at 0.23 is 13 % more kWp on the same tables.
- `Economics.degradation_per_year` 0.005 → 0.004 (n-type TOPCon).
- Rooftop inverters by building size (`LossModel(inverter_class="auto")`):
  small string inverters up to 30 kW AC, large ones above.
- **Loss chain instead of a flat performance ratio** in both PV planners
  (`greenshadow.site_factors`, [docs/pv_losses.md](docs/pv_losses.md)):
  soiling, incidence angle, cell temperature, LID, mismatch, DC and AC
  cables, inverter, clipping, availability, and the transformer and
  medium-voltage line of a plant over 100 kW AC. The incidence-angle,
  temperature, clipping and cable I²R factors are worked out per orientation
  class from the run's hourly ERA5-Land weather with pvlib
  (`compute_site_loss_factors`, 3-5 s a year); the constants come from the
  catalogue. Roof summaries and parcel scenarios gain `p_ac_kw`,
  `pr_equivalent` and `loss_*`; modules a `pr_equivalent`. Alpicat: roof PR
  0.81-0.84 (median 0.82), parcel PR 0.82-0.84 by system; energy 2-5 %
  above the old 0.80, best parcel scenario changed on 4.5 % of parcels.
  `performance_ratio=` still works, deprecated: with 0.80 the results are
  identical to before. The pipeline passes the weather and writes
  `site_loss_factors_{roofs,parcels}.csv`.

### Added
- **FVG LiDAR from IRDAT's share.** IRDAT shared the 2017-2020 survey on
  request (all of FVG but the province of Trieste) on the region's
  Nextcloud: the FVG pipeline now downloads the LAZ tiles it misses over
  WebDAV, by name, six at a time (`fvg_data.download_fvg_laz`,
  `irdat_download`; `--no-lidar-download` to skip). The 0.5 m DTM has its
  tile index and downloader too (`fvg_dtm_tiles`, `download_fvg_dtm`), unused
  by the pipeline. The shares' tokens and passwords come from
  `FVG_LAS_SHARE` / `FVG_LAS_PASSWORD` and `FVG_DTM_SHARE` /
  `FVG_DTM_PASSWORD`.
- **A QGIS project per run**, `{wd}/{name}/{name}.qgz`, with every layer the
  run left on disk, grouped and styled: PV results by system and NPV,
  rooftop modules and roof planes, the grid by voltage, crops, regional and
  partner layers, irradiation in kWh/m², shades as one multi-band layer per
  folder, terrain with relief, slope, aspect and LiDAR classes
  (`qgis_project.py`, built under QGIS's Python by `qgis_builder.py`;
  `PipelineConfig.qgis_project`; `python -m greenshadow.qgis_project <run>`
  for runs on disk). [pipelines.md](docs/pipelines.md) §4.
- **Crete, without LiDAR** (plan F10): `python -m greenshadow.pipelines crete
  Tybakio ...` (`pipelines/crete.py`, `CreteAreaPipeline`).
  - **Area:** the municipalities and municipal units of OSM, in Greek or
    English; OSM's genitive Greek names are matched to the closest
    (`crete_data.crete_area`).
  - **Terrain:** a DEM as both surfaces (`pipelines/dem_terrain.py`): the
    Copernicus GLO-30 from AWS, warped to the Greek Grid at 10 m, or contour
    lines interpolated on their triangulation with GLO-30 filling in
    (the partner's by default, `--contours`, `--no-contours`); a contour
    more than 100 m from GLO-30 under it is dropped as mislabelled.
  - **The partner's contours:** `helpers/dwg_contours.py` converts any DWG
    of contour lines to a GeoPackage through Aspose.CAD for Python, mapping
    its free tier's page-scaled DXF back onto the DWG's coordinates with an
    affine fit it checks is exact.
  - **Parcels:** the Hellenic Cadastre's where it is in operation
    (`crete_data.crete_cadastre`: the Region of Crete's WFS, 158,842
    parcels, the towns and Gavdos; `parcel_id` `KAEK-<kaek>`), 100 m cells
    (`parcel_sources.grid_cells`) over the rest, until HMU's parcels come
    (`--parcels-file`; `--no-cadastre`).
  - **Buildings:** Overture's footprints, OSM's and Microsoft's
    (`crete_data.overture_buildings`, DuckDB over its S3 bucket), saved as
    `parcels/buildings.parquet`; `building_share` per parcel, a parcel at
    least half built excluded, the footprints cut out of the rest
    (`--no-buildings`). Styled in the QGIS project by source, greenhouses
    apart.
  - **Crops:** the EU crop map, then CORINE Land Cover 2018 from the EEA's
    map service where the map sees scrub - Crete's olive groves
    (`corine_land_cover`, `corine_crops`, `crop_mappings/corine.csv`) - then
    OSM's orchards, vineyards and meadows.
  - **Exclusions and flags:** greenhouses (OSM), and the partner's
    archaeological sites, lakes and transitional waters, are left out;
    Natura 2000, protected areas, corridors, flood zones and habitats are
    reported as `<layer>_share`; `distance_to_road_m` (`CreteAdapter`,
    `crete_data.partner_layer`, which reads the partner's zip of zips in place).
  - **Grid:** OSM `greece` with an assumed 20 kV busbar, the partner's
    transmission lines OSM lacks, and HEDNO's margins from an export
    (`grid_data.load_crete_grid`, `read_node_capacity_csv`, `--hedno-csv`).
  - **Prices:** bidding zone `GR`.
- **Mainland Portugal with LiDAR** (plan F9b): `python -m greenshadow.pipelines
  portugal Avis --freguesia "Alcórrego e Maranhão" ...` (`pipelines/portugal.py`,
  `PortugalAreaPipeline`).
  - **Area:** a freguesia or a concelho of CAOP 2025 (`pt_data.caop_area`).
  - **Terrain:** DGT's national LiDAR. The tiles come from DGT's data
    centre through the community downloader dgtcd_downer, run as a separate
    program with the user's CDD account from the environment
    (`pt_data.download_dgt_lidar`), and are found on disk by their headers
    (`pt_data.laz_index`).
  - **Parcels, grid and prices:** IFAP's fields, E-REDES and OSM, and
    bidding zone `PT`.
- **Friuli-Venezia Giulia** (plan F9): `python -m greenshadow.pipelines fvg
  Pradamano ...` (`pipelines/fvg.py`, `FVGMunicipalityPipeline`), from open
  regional and national services.
  - **Parcels:** the Italian cadastre, from the Agenzia delle Entrate's
    INSPIRE WFS (`parcel_sources.italian_cadastral_parcels`, tiled, with
    retries and refused boxes split; roads and waters left out).
  - **Crops:** the JRC's EU crop map 2022, read remotely
    (`eucropmap_crops`: majority class and its purity, below 0.6 unknown;
    `crop_mappings/eucropmap.csv`). The regional technical map's vineyards
    and orchards override it.
  - **Exclusions:** natural permanent meadows of LR 9/2005 are left out of
    every plant (`pv_excluded`, which `agricultural_parcels` now honours).
  - **Context per parcel:** the share inside an authorised PV or
    agrivoltaic project, the critical-connection municipalities and the
    primary substation's area (`FVGAdapter`, `fvg_data`).
  - **LiDAR:** the regional survey of 2017–2020, from LAZ tiles downloaded
    by hand from Eagle FVG. A run without them lists the tiles it needs.
  - **Grid:** OSM `nord-est` with an assumed 20 kV busbar on primary
    substations tagged with HV only, plus e-distribuzione's reverse power
    flow 2025 matched by name (`grid_data.load_fvg_grid`,
    `helpers/extract_reverse_flow.py`, `data/grid/it_reverse_flow_2025.csv`).
    Connections carry it as `node_reverse_flow_1pct` / `_5pct` and
    `node_cp_area`.
  - **Prices:** bidding zone `IT_NORD`.
  - **Refactor:** the LiDAR terrain stage moved out of the Catalan pipeline
    (`pipelines/lidar_terrain.py`), unchanged.
- **Electricity prices and capture prices** (`greenshadow.prices`; plan F8):
  the price stays a fixed, configured one by default
  (`Economics.electricity_price_eur_mwh`, `--price`). With
  `Economics(price_mode="capture")` (`--price-mode capture`) each parcel
  scenario is valued at what its own hourly output captures of a bidding
  zone's day-ahead prices (`price_eur_mwh`, `capture_price_eur_mwh`). The
  capture price is worked out per orientation class with the site factors
  (`compute_site_loss_factors(prices=)`, columns `capture_price_eur_mwh`
  and `baseload_price_eur_mwh`). The prices come from the ENTSO-E
  Transparency Platform, with the token in `ENTSOE_API_KEY`
  (`download_entsoe_prices`, cached in `{wd}/prices`), or from a CSV
  exported from its website (`read_price_csv`, `--price-csv`). There are
  zones for Spain, Portugal, Italy North (Friuli-Venezia Giulia) and Greece.
  15-minute periods are averaged to the hour. A price draw of the win rates
  now scales each scenario's own price. With the fixed price, results do
  not change.
- **The PV and agrivoltaics manual** (phase F7, [docs/manual/](docs/manual/README.md)):
  fourteen chapters and an appendix, from module technologies to worked
  examples. There is a card for each of the 18 systems, with a to-scale
  section (solstice shadows, cropped strip, tractor) and its layout on a
  real Alpicat roof or parcel. `helpers/build_manual.py` generates all 62
  figures and the 40 tables between `BEGIN/END GENERATED` markers, from the
  catalogues, the library's functions and the Alpicat run. `--check` (run
  by `tests/test_manual.py`) fails on a missing figure, a stale table, a
  link to a function that no longer exists, or a system without a card.
  `docs/README.md`'s chain diagram now shows the catalogues, the loss
  chain, the crop model, the economics, the selection and the precomputed
  connection.
- **Monte Carlo win rates** (phase F6, [docs/parcel_pv.md](docs/parcel_pv.md)
  §5): `monte_carlo_draws` and `win_rates` give each scenario its
  `win_rate` - the share of 200 joint draws of costs, electricity price and
  crop response in which it has the parcel's highest NPV - and
  `win_rate_compliant` among the feasible ones (`best_win_rate`,
  `best_compliant_win_rate`). Alpicat: the best wins a median 83 % of the draws, the best that keeps the
  farm a median 100 % among the feasible ones. With the grid out of the
  value, 764 parcels have a best with positive NPV and 363 a feasible one.
- **Semi-transparent modules, low overhead and agricultural-priority
  tracking** (phase F5, [docs/crop_light.md](docs/crop_light.md) §7): new
  systems `apv_overhead_st` and `apv_rows_overhead_st` (30 % transmittance;
  efficiency × 0.7, light through to the crop), `apv_overhead_low` (2.75 m,
  `structure_overhead_low`) and `apv_overhead_tracking` (5 m N-S tracker
  that turns edge-on to the sun in the least share of the crop's hours that
  keeps the 40 % rule, by bisection; `agri_mode_share`, energy factor from
  `crop_light.tracker_energy_factor`). `MountingSystem.agri_priority_tracking`,
  `traced_only` (not laid out with `agronomy="legacy"`: the legacy settings
  still reproduce F2). Per-system module efficiency (`efficiency_scale`).
  Alpicat: 1,432 new scenarios; semi-transparent tables over 185 orchards
  become the best that keeps the farm (light lost 0.39 instead of 0.55);
  none of the new systems has a positive NPV at 40 EUR/MWh.
- **Parcels from any region; Portugal** (`greenshadow.parcel_sources`,
  [docs/parcel_sources.md](docs/parcel_sources.md)): a fiboa-aligned parcel
  schema (`PARCEL_COLUMNS`) filled by a `CropSourceAdapter` per source -
  `SigpacAdapter` (SIGPAC + FEGA declarations) and `FiboaAdapter` (any fiboa
  GeoParquet with HCAT, queried in place with DuckDB by bounding box);
  `PortugalAdapter` reads IFAP's declared fields from the Fields of the
  World mirror. HCAT codes map to the crop catalogue by longest prefix
  (`crop_mappings/hcat.csv`; montado oak is grazing). The parcel planner
  takes schema parcels (`agricultural_parcels`, `parcel_id`, `crop_group`,
  the crop's own margin as baseline); Alpicat is identical.
  `grid_data.load_portuguese_grid`: OSM Portugal, E-REDES reception
  capacity placed on OSM substations by name and municipality, E-REDES
  transformer stations as secondary substations.
  `grid_connection.screen_parcels` and `helpers/screen_parcels_grid.py`:
  every parcel's nominal plant connected on its own, in turn and
  unconstrained, without irradiation. Avis: 11,146 agricultural fields,
  8,321 screened; Maranhão's 4 MVA at 30 kV is the only published room,
  and every medium-voltage plant converges on it.
- **Light on the crop and the 40 % rule** (`greenshadow.crop_light`,
  [docs/crop_light.md](docs/crop_light.md); `plan_parcel_pv_scenarios(agronomy="traced")`,
  the default). The light each layout leaves the crop is traced across the
  rows' cross section (beam ray counting through periodic rows, isotropic
  sky by Hottel's crossed strings, module transmittance, trackers turning
  and backtracking) over the crop's months, from the run's hourly weather;
  it matches pvlib's shaded ground fraction within 0.5 %. A crop catalogue,
  `greenshadow/data/crops.yaml` (`load_crop_catalogue`): shade response in
  central and pessimistic variants, calendars, margins, SIGPAC uses,
  pitches, and the frameworks' thresholds. Each parcel is laid out with
  the crop its land use declares (`crop_assignment="declared"`, earning
  today's margin; `"catalogue"` tries every crop). The parcel's relative
  production `R` over the whole parcel decides the 40 % rule on the
  pessimistic response (`agri_loss_limit_ok`). The crop is the one declared
  in the CAP application: `load_spanish_declared_crops` /
  `attach_declared_crops` read FEGA's SIGC declared crops (Atom, CC BY 4.0;
  `PARC_PRODUCTO`, `CULTSECUN_PRODUCTO`, irrigation, purity) and
  `crop_mappings/es_fega_producto.csv` maps 350 product codes to the
  catalogue; a second crop of the year is traced over its own months; the
  land use stands in where nothing is declared (`PipelineConfig.declared_crops`).
  `compliance_flags` for
  `user_40`, `cat_2024`, `it_2022` (and advanced), `din_91434`; `laor`,
  `fv_ratio`, `land_loss_parcel_frac`, `cap_eligible`, `pareto`;
  `best_compliant_*` and `npv_sacrificed_eur` on `parcel_pv_best`, layer
  `ppv_best_compliant`; `crop_system_matrix` written to
  `parcel_pv_crop_system_matrix.csv`. `PipelineConfig.crop_assignment`.
  `agronomy="legacy"` keeps the cover-based estimate: with the legacy
  settings the Alpicat parcels are identical to F2's. Alpicat: 7,081
  scenarios on 823 parcels (39,934 trying every crop), the crop declared on
  372 of them; 728 parcels have a
  scenario that keeps the farm, 69 of them with NPV > 0 (9.4 MWp), at a
  median 124 k EUR of NPV less than their best PV field; parcels whose
  best has NPV > 0 fall from 424 to 297, since a switch to vegetables or
  berries is no longer valued.
- **Grid sizing and unconstrained capacity** (the choice between the two sizings is
  superseded: both are now precomputed, see the first entry) ([docs/grid_connection.md](docs/grid_connection.md) §4-5):
  a plant above a level's limit connects at full power (`max_production`)
  or caps its inverters and export at the level below's limit
  (`export_cap`: 100 kW, or `mv_max_kw` above it), losing the energy above
  the cap (`export_kept`, from the site's hourly AC profile: new
  `export_kept_*` columns of the site factors); `grid_sizing="best"` (the
  default) keeps the better. `grid_capacity_mode="unconstrained"` lets
  capacity limit nothing, and `connection_demand` (layer of
  `parcel_pv.gpkg`) totals each node's demand against its published room:
  where new capacity would be taken up. `--grid-sizing`, and
  `--grid-capacity-mode unconstrained`. Alpicat: parcels whose best has NPV
  > 0, 291 (161 MWp) at full power -> 424 (207 MWp) with `best`; 491
  (412 MWp) unconstrained, asking Segrià 199 MW, Raimat 82 MW and Lleida
  27 MW, all publishing 0.
- **Grid connection** (its effect on the value is superseded: see the first
  entry; `greenshadow.grid_connection`,
  [docs/grid_connection.md](docs/grid_connection.md)): each rooftop and
  parcel scenario gets a level by AC power (`grid_level`: inside the
  building up to 15 kW, LV up to 100 kW, MV up to `mv_max_kw`, HV out of
  scope), a connection point (`GridConnector`, methods `least_cost`,
  `nearest`, `voronoi`, `service_area`, `feeder`), its cost by level and
  distance (`connection_cost`, in `capex_grid_eur`, low/central/high), the
  line's Joule loss (`line_loss`, replacing the constant MV line loss), and
  `connected_share`: the part of the plant its node's published capacity
  takes; the rest of the parcel stays as it is, and a plant at a node
  without capacity is not ranked. `allocate_sequential` lets the parcels'
  best claim capacity in turn (`seq_*` columns of `parcel_pv_best`); no node
  takes more than it publishes. `plan_parcel_pv_scenarios(grid=...,
  grid_assignment=..., grid_capacity_mode=...)` and
  `value_rooftop_scenarios(grid=...)`; layers `connection_lines` and
  `grid/voronoi_cells.gpkg`; `PipelineConfig.grid_assignment`,
  `grid_capacity_mode` (`--grid-assignment`, `--grid-capacity-mode`). New
  `grid.ES` rules: search radii, routing factor, assumed LV lengths, line
  voltages and sections. Without a grid nothing changes.
  Alpicat (parcels, 2023): every MV scenario connects to Lleida Est 25 kV,
  8-13.5 km away (the e-distribución nodes nearer publish 0 MW; median
  0.84 M EUR); parcels whose best has NPV > 0 fall from 801 (795 MWp)
  without grid to 291 (161 MWp) independent and 272 (49 MWp) sequential;
  the best changes on 52 % of parcels. The 87 roofs above 100 kW AC pay a
  buried MV line (median LCOE 48 -> 559 EUR/MWh): export limitation is not
  modelled yet.
- **Grid data** (`greenshadow.grid_data`, [docs/grid_data.md](docs/grid_data.md)):
  OSM substations, transformers and lines from the Geofabrik extract read
  once with pyrosm (`load_subregion_power`, reusing hypercadaster_ES's
  download); the Spanish distributors' capacity files in the CNMC's
  normalised format (`read_capacity_csv`, UTM zone inferred per row against
  the municipal boundaries); the CNMC's capacity map, public FeatureServer
  layers (`fetch_cnmc_capacity`); capacity matched to OSM substations
  (`match_capacity_to_osm`, Hungarian); OSM's MV coverage per municipality
  (`osm_quality`). Sources in `greenshadow/data/grid_sources.yaml`. The
  pipelines get a `load_grid` hook and a grid stage (`grid`, `grid_sources`,
  `grid_buffer_m`, `grid_data_dir`; `--no-grid`, `--grid-source`) writing
  `grid/grid_nodes.gpkg`, `grid_lines.gpkg`, `osm_power.gpkg`,
  `capacity_match_report.csv`, `osm_quality.csv`. Alpicat: 37 nodes within
  15 km, 8 capacity substations all matched; every e-distribución node
  publishes 0 MW available, Lleida Est (Electra Redenergia) 65.5 MW at
  132 kV; no MV line in OSM in Alpicat.
- **Rooftop costs** (`greenshadow.rooftop_economics`,
  `value_rooftop_scenarios`): capex by item, opex and LCOE per building and
  scenario, on four rooftop systems (`ROOFTOP_SYSTEMS`: coplanar on tile or
  sheet, South rack, East-West tent). The building's cadastral use - from
  hypercadaster_ES in the Catalonia pipeline (`building_uses`) - decides the
  roof cover, the modules and the labour rate. No self-consumption and no
  NPV in this iteration. Alpicat `best`: 0.65 €/Wp, 35.3 M€; homes 0.73 €/Wp
  and a median LCOE of 66 €/MWh, industrial roofs 0.51 and 53.
- **East-West tents on flat roofs** (`ew_tilts=(10, 15)`, scenarios
  `ew_10`, `ew_15`): two modules back to back on a North-South ridge, a
  maintenance aisle every four tents. On Alpicat they take 10.4 MWp of
  flat roof against 12.3 for flat-laid modules, so `best` (most energy)
  rarely picks them.
- `describe_catalogue` and `helpers/build_catalogue_table.py`, which writes
  [docs/pv_catalogue_table.md](docs/pv_catalogue_table.md) (`--check` in the
  tests).
- `cable_loss`, `size_cable` (commercial sections in the catalogue) and
  `annual_i2r_ratio`.
- **PV catalogue as data** (`greenshadow.pv_catalogue`, `gs.load_catalogue`;
  `greenshadow/data/pv_catalogue_2026.yaml`): module technologies (TOPCon
  mono and bifacial, semi-transparent 20/30/40 %), the standard 1134 mm wide
  module formats (1762, 2278, 2382 mm), the loss chain, capital and running
  costs and the Spanish grid connection rules, each value a low/central/high
  `Range` with unit, source and date. Phase F0 of
  [docs/pv_systems_costs_agrivoltaics_plan.md](docs/pv_systems_costs_agrivoltaics_plan.md):
  the planners do not read it yet, so no result changes.
- **Tests** (`tests/`, `pytest`): the catalogue loads, its ranges are
  ordered and sourced, format powers agree with module efficiency; the loss
  chain, the cables and the site factors; the plan's capex sanity cases,
  the cost ratios, the rooftop valuation and the East-West tents.
- `PyYAML` is a dependency; `pvlib` joins the `solar` extra; new `grid`
  extra (`hypercadaster_ES`, `pyrosm`).

## 1.1.0 - 2026-11-09 - Roof imagery: orthophoto, SAM 3, shadows and terraces

### Changed
- **LiDAR roof obstacle detector off by default** (`ObstacleConfig.lidar`,
  `--lidar-obstacles` to turn it on): the roof obstacles come from the sky
  view factor, SAM 3 and the terraces; `planes_qc` then has no fit measures
  (`planes_qc_without_lidar`: `fit`/`method` "off", `needs_review` False).
  A `roof_obstacles.gpkg` made with the other setting is recomputed.
- **Cast shadows are no PV; little ones are obstacles**
  (`roof_obstacles.estimate_orthophoto_sun`, `detect_sam3_obstacles(...,
  dsm_path=)`): the sun of the orthophoto is estimated from its shadows per
  flight date (Alpicat 2022: 168 / 56 deg), the shade the DSM casts under it
  predicted, and a PV mask more than half in it is a shadow (8 of the 253
  Alpicat arrays: eave, parapet and dome shadows; no real array lost). A
  little compact shadow cast from the roof itself, or a little dark mask the
  DSM does not explain, becomes a `"shadow"` obstacle widened toward the sun
  over its caster; others are dropped. Dark masks of the other prompts are
  no longer dropped when little. `sun_*` columns in `coreg_log`; a
  `roof_obstacles.gpkg` without them is recomputed.
  ([docs/roof_obstacles.md](docs/roof_obstacles.md) §6)
- **Usable area keeps its corners**: the opening that removes what is
  narrower than a module runs on the pieces simplified by
  `ObstacleConfig.fragment_simplify_m` (0.2 m). On the pixel outlines of the
  planes it acted as an axis-aligned square and cut a triangle out of every
  corner of a roof turned against the grid. Alpicat: +2.5% usable area.
  ([docs/roof_obstacles.md](docs/roof_obstacles.md) §4)
- **SAM 3 prompts**: "roof hatch", "solar PV" (an extensive, array prompt
  with "solar panel(s)"), "HVAC system" and "antenna" added; the SAM 3
  window cache is keyed on the prompts, so every window is inferred again
  once.
- **Log of what is reused**: hillshades, elevated-shadow hillshades,
  videos, solar exposure rasters and SAM 3 windows kept from a previous run
  are logged as `Using existing ...`, with their path or the count kept,
  like the digital models. The roof obstacle detectors log one indented
  block each, and the transformers notes, the weight-loading bar and a
  stray rasterio warning no longer break the SAM 3 output.
  [docs/example_run_alpicat.md](docs/example_run_alpicat.md) times a rerun
  on what is on disk (25 min) and the roof obstacles (12.5 min from scratch).

### Added
- **Roof obstacles by their shadows** (`detect_shadow_obstacles`,
  `ObstacleConfig.shadows`, on with imagery): dark compact patches on each
  plane of the registered orthophoto, measured against the plane's own
  brightness (the darkest plane's along a seam), not cast from off the roof
  by the DSM, become `"shadow"` obstacles widened toward the sun over their
  casters, with the caster's height read from the shadow's length. Vent
  pipes and small chimneys that neither the LiDAR nor SAM 3 found. The sun
  is estimated once for SAM 3 and the shadows (`orthophoto_suns`).
  Alpicat: 6,659 shadows on 1,042 roofs in 10 s, −4.4% usable area.
  `n_shadows` in `coreg_log`; a `roof_obstacles.gpkg` without it is
  recomputed. ([docs/roof_obstacles.md](docs/roof_obstacles.md) §7)
- **Orthophotos** (`greenshadow.orthophoto`): the ICGC 25 cm RGB
  orthophoto of any edition read tile by tile from the territory-wide
  GeoPackages (HTTP range requests, no WMS) into a shared local cache, with
  the flight window of each sheet of the current edition
  (`icgc_orthophoto`, `icgc_orthophoto_sheets`,
  `nearest_icgc_orthophoto_year`); any other GDAL raster, e.g. PNOA sheets,
  through `local_orthophoto`; `read_orthophoto` crops onto the LiDAR's grid
  and CRS, undoing a displacement. ([docs/data_sources.md](docs/data_sources.md))
- **Orthophoto co-registration** (`roof_obstacles.coregister_orthophoto`):
  per roof, the normalised cross-correlation of the orthophoto's edges with
  the LiDAR's (DSM slope and plane boundaries) within +-5 m, steered by the
  consensus of the neighbouring roofs; `coreg_log` layer with the shift,
  score, status and the orthophoto and LiDAR dates (warning past
  `max_date_gap_years`). Pipeline: `ObstacleConfig(imagery=True)`,
  `--roof-imagery`, hook `SolarPipeline.load_orthophoto(aoi, planes)`;
  Catalonia reads the edition closest to the LiDAR flight
  (`CataloniaConfig.orthophoto_year`, `orthophoto_dir`,
  `--orthophoto-year`). ([docs/roof_obstacles.md](docs/roof_obstacles.md) §5)
- **SAM 3 on the orthophoto** (`roof_obstacles.detect_sam3_obstacles`,
  `greenshadow.sam3_worker`): text-prompted segmentation of each registered
  roof (chimney, skylight, roof window, solar panel, AC unit, vent, dormer)
  through the transformers port of Meta's SAM 3, in windows of the model's
  input upsampled 3x; score, area, on-roof, whole-roof and shadow filters,
  duplicates across prompts merged; outputs cached per window. Runs
  in-process or in another interpreter over a pipe
  (`ObstacleConfig.sam3_python`, `--sam3-python`), since torch's CUDA wheels
  would downgrade the CUDA 13 libraries numba-cuda uses. Without torch or
  the gated checkpoint the stage warns and continues on the LiDAR and SVF.
  `class` and `score` in `detections`, `classes` and `score` in `obstacles`,
  `n_sam3` in `coreg_log`. `--no-sam3`.
  ([docs/roof_obstacles.md](docs/roof_obstacles.md) §6)
- **Existing PV out of the usable area**: SAM 3 asks for "solar panel" and
  "solar panels" (the plural outlines whole arrays); their masks skip the
  area and shadow limits but must cover at most 0.8 of the roof and be dark
  (25th percentile of brightness <= 0.55), and are closed over 1 m gaps
  into one array per group (`sam3_extensive_prompts`,
  `sam3_extensive_max_roof_fraction`, `sam3_extensive_max_brightness`,
  `sam3_array_close_m`). First real SAM 3 run on all of Alpicat: 254 PV
  arrays, 8,510 m² on 150 roofs, 29 of 32 checked by eye correct.
- **Walkable terraces, balconies and patios out of the usable area**
  (`roof_obstacles.detect_terraces`, `ObstacleConfig.terraces`): a flat
  plane walled in by parapets, railings or higher floors (guard measured on
  the DSM without vegetation) is a terrace when enclosed (guard >= 0.75,
  <= 60 m²) or, with the registered orthophoto, tiled (guard >= 0.5 and
  half of it ceramic tile, garden or pool water). The whole plane comes
  out; `planes_qc` gains `terrace_guard`, `terrace_finish`, `terrace`.
  Alpicat: 1,605 planes, 31,700 m²; -4.2% modules, -2.7% energy (112,847
  modules, 60.52 GWh/year). ([docs/roof_obstacles.md](docs/roof_obstacles.md) §8)
- **Validation and debug figures** (`greenshadow.roof_obstacles_validation`):
  stratified labelling samples and a QGIS template, object precision/recall
  (IoU or distance matching), hit and area metrics per detector and fused,
  usable area and PV yield per variant, per-roof figures (orthophoto as
  published and registered, detections by source, labels, usable area);
  `ObstacleConfig.debug_pngs` / `debug_part_ids` in the pipeline. First
  Alpicat check against 38 provisional labels on 18 roofs: fused (LiDAR,
  SVF, SAM 3) recall 0.63, precision 0.29 (a lower bound: step walls and
  parapets count against it), yield within 4% of the labels'; SAM 3 alone
  0.80 / 0.21. (§8, §12)
- Tests: `test_orthophoto.py`, `test_sam3.py`, `test_obstacle_validation.py`.

### Changed
- `ObstacleConfig.obstacle_setback_m` and `edge_setback_m` 0.3 -> 0.1 m:
  +11% modules on Alpicat (117,819 modules, 62.23 GWh/year with SAM 3).

### Fixed
- Orthophoto reads over HTTP had no timeout: a stalled range request hung
  its tile download for good (seen on the current ICGC edition). GDAL now
  gives up after 120 s (30 s to connect) and retries.
- The ICGC tile map (`tiles.pdf`) was drawn through pyplot's GUI backend;
  on a desktop the Tcl interpreter it left behind was inherited by the
  forked roof-obstacle workers and aborted the run ("Tcl_AsyncDelete: async
  handler deleted by the wrong thread") on a municipality's first run. It
  is now drawn on a bare matplotlib Figure.

## 2026-10-27 - Roof obstacles: LiDAR residual detector, fusion and usable area (`01090ae`)

### Added
- **Roof obstacles** (`greenshadow.roof_obstacles`): chimneys, vents, AC
  units, parapets, skylights and light wells, found per roof plane in the
  LiDAR returns (signed residual to the plane refitted on them, MAD
  threshold, DBSCAN, concave hulls), in the LiDAR DSM where the returns are
  sparse, and in the sky view factor; fused, then cut out of each plane with
  an obstacle setback, a roof-edge setback and a module-width opening.
  `planes_qc` flags planes that need review. A pipeline stage between the
  roof planes and the rooftop PV, `roof_obstacles.gpkg`, configured by
  `PipelineConfig.roof_obstacles` (`ObstacleConfig`); new hook
  `SolarPipeline.roof_lidar()`. ([docs/roof_obstacles.md](docs/roof_obstacles.md))
- `plan_pv_strings_in_buildings(buildable_areas=...)` packs a usable area
  computed upstream instead of applying its own setback and DSM residual
  cut; `obstacle_residual_m=None` switches that cut off.
- Tests: `test_roof_obstacles.py`.

### Changed
- The Catalan pipeline's rooftop PV packs the usable area of the roof
  obstacle stage: fewer modules than before, where the obstacles and the
  0.3 m roof-edge setback are (`--no-roof-obstacles` restores the previous
  layout).

## 2026-10-27 - Pipelines, CUDA hillshades, one-pass irradiation and documentation (`6584fa3`)

### Added
- **Pipelines** (`greenshadow.pipelines`): the whole chain in one call per
  area. `SolarPipeline` holds the region-agnostic stages and
  `CataloniaMunicipalityPipeline` the Catalan sources and tuned parameters;
  `run_catalonia_municipalities(...)` and
  `python -m greenshadow.pipelines catalonia <code> ...`. A region without
  LiDAR only has to supply an area and a DEM. The example script is now a
  configuration plus one call. ([docs/pipelines.md](docs/pipelines.md))
- **CUDA hillshades**: `generate_multiple_hillshades_gdal(cuda=None)` uses
  the GPU when usable, marching each ray straight towards the sun. Alpicat,
  per sun position: opaque 38 s → 2 s, canopy 113 s → 1.7 s.
- **One-pass irradiation**: `compute_surface_solar_energies(modes=...)` sums
  any set of modes in one read of the hillshades, on CUDA accumulators when
  they fit in GPU memory and on the CPU otherwise, prefetching the next
  hillshade while the current one decodes.
- **Parallel roof detection**: `detect_roof_planes(n_workers=...)` segments
  building parts in forked processes; `plan_pv_strings_in_buildings` takes
  `n_workers` too. Results do not depend on the worker count.
- **Dual-axis trackers on a lattice**: spaced until the neighbours cost each
  tracker at most `tracker_max_shading_loss` (2 %) of its beam, instead of
  a fixed 21 × 23 m.
- **Documentation**: `docs/README.md` (index), `pipelines.md`,
  `data_sources.md`, `digital_models.md`, `hillshades_and_sky_view.md`,
  `vegetation_canopy.md`, `solar_energy.md`, `rooftop_pv.md`,
  `crop_rows.md`, `parcel_pv.md`; this changelog.
- Tests: `test_solar_energy_backends.py` (CPU and CUDA sums agree; one pass
  equals one call per mode), `test_pipelines.py` (DEM-only pipeline,
  offline).

### Changed
- **Hillshade storage**: ZSTD level 6 without predictor
  (`HILLSHADE_COMPRESSION`) instead of DEFLATE + floating-point predictor.
  Lossless; canopy hillshades write in 0.8 s instead of 4.4 s at less than
  half the size. Old hillshades still read.
- **Tiled DSM builder** about 5× faster on Alpicat (13 → 2.6 min, 41 tiles,
  bit-identical): points cropped to the tile window before the AOI test,
  halo strips cut once per LAZ, only X/Y/Z/class decompressed, and
  `n_workers=None` runs as many tiles as free memory allows. Workers decode
  LAZ with the serial `Lazrs` backend, since laspy's parallel backend hangs
  after `fork()`.
- **Irradiation rasters** are compressed with all cores (`num_threads`):
  a 5-band raster in 9 s instead of 40 s.
- **Progress bars** follow the structured logger's indentation, on stderr.
- `icgc_tiles_from_geojson(cache_path=...)` reuses the tiles found and the
  plot of a previous run.
- **CPU sky view factor** rewritten on the CUDA path's horizon model (every
  ray step up to `search_radius`, float32 angles, rays on the same pixels); the
  old one sampled every 2 % of the radius up to a height-angle cap.

### Fixed
- **Tiled roof detection**: every tile failed with "daemonic processes are
  not allowed to have children" once roof parts were detected in parallel;
  tile processes are no longer daemonic, and stopping a tile also stops its
  workers.
- **Incomplete rasters taken as done**: rasterio does not raise when GDAL
  fails to write (e.g. a full disk), so truncated hillshades were renamed
  into place and skipped by every later run. Hillshades, elevated-shadow
  hillshades and irradiation rasters are now checked block by block
  (`geotiff_is_complete`) after writing and before being reused, and the
  shadow videos are written under a temporary name.
  `apply_height_shadow_to_hillshades` raises, listing the files it could
  not process, instead of warning and returning fewer.

### Known issues
- The CPU hillshade path rotates the grid without reshaping it, so it drops
  the grid's corners (about 13 % at azimuth 150°) and truncates long low-sun
  rays. CPU hillshades made without an AOI keep that error until
  regenerated with `overwrite=True`; the CUDA path is not affected.

## 2026-10-19 - Parcel PV and agrivoltaic scenarios, crop rows, roofs and irradiance fixes (`04d08a0`)

### Added
- **Crop rows** (`detect_crop_rows`): row direction, spacing, canopy width
  and alley per block of each planted parcel, read off `dsm −
  dsm_no_vegetation`; working axis for the rest. Blocks of separate trees
  follow the larger planting's direction unless their canopy is flat that
  way (`hedgerow_max_periodicity`); superintensive olive and nut hedgerows
  down to 3 m. ([docs/crop_rows.md](docs/crop_rows.md))
- **Parcel PV and agrivoltaics** (`plan_parcel_pv_scenarios`): fixed,
  single- and dual-axis PV fields; solar grazing, overhead, interspace,
  single-axis and vertical bifacial agrivoltaics, pitch set by the crop;
  agrivoltaics built into existing crop rows; NPV, IRR, ROI, LCOE, payback
  and LER against the current-use margin; best scenario by a selectable
  criterion; one layer per scenario. ([docs/parcel_pv.md](docs/parcel_pv.md))
- **Tracker and vertical bases**: `vertical_basis` and `tracking_basis`
  modes with a sun table for the shading between rows, validated against
  pvlib. ([docs/pv_tracking_irradiance_plan.md](docs/pv_tracking_irradiance_plan.md))
- **`fourier_poa` basis** and `reconstruct_poa_from_basis`: exact annual
  POA for any fixed panel orientation.
- **Rooftop PV** (`plan_pv_strings_in_buildings`, module `dimensionate`,
  formerly `pv`): modules and strings on the roof planes, one layer per
  mounting scenario plus `best`. ([docs/rooftop_pv.md](docs/rooftop_pv.md))
- **Roof inference**: Delaunay-smoothed LiDAR, TIN-refined roof DSM,
  segmentation repairs (recover, coplanar merge, skirt), optional clutter
  removal from the SVF, `detect_roof_planes_tiled` for whole
  municipalities, `filter_roof_planes_by_aoi`, `regularize_roof_planes`
  (wireframe / intersections), `roof_planes_3d` WebGL viewer.
  ([docs/roof_inference.md](docs/roof_inference.md))
- **Semi-transparent vegetation**: tree crowns from the canopy height,
  Beer-Lambert attenuation with path-length bands in the hillshades,
  seasonal leaf table, growth from the LiDAR flight date
  (`icgc_lidar_acquisition_date`, `vegetation_growth`).
  ([docs/vegetation_canopy.md](docs/vegetation_canopy.md))
- **ERA5 direct radiation**: `load_ERA5Land_with_direct_radiation` joins
  ERA5's `fdir` and `tcc` point series to ERA5-Land.
- **Crane removal** in the DSM builder (`crane_removal=True`), with
  `diagnose_crane.py`.
- `filter_agricultural_parcels` and `sigpac_parcel_id` (FEGA use groups,
  stable SIGPAC id).
- Evaluation scripts `eval_irradiance_pvgis.py`, `eval_crop_rows.py`; tests
  for crane removal, crop rows, parcel PV and tracking bases.

### Changed
- **Irradiance split**: ERA5 values are moved to the middle of their hour
  (−30 min) and GHI is split into DNI/DHI at the table's own sun position;
  `irradiance_decomposition` `"disc"` (default), `"dirint"`, `"erbs"` or
  `"era5"`, compared against PVGIS-SARAH3.
  ([docs/irradiance_era5.md](docs/irradiance_era5.md))
- LiDAR coordinates kept in float64 and shifted before triangulating
  (float32 rounded UTM northings to 0.5 m).
- The annual weather download always includes the analysed year.

### Fixed
- **`dt_hours`**: daylight-only tables counted each day's last hour for the
  whole night, overstating annual energy by about a third and leaning it
  West. Energy rasters from before this date must be recomputed; hillshades
  are unaffected.

### Removed
- `greenshadow.pv` (replaced by `dimensionate`), `buildings_infer_v2` and
  the point-native roof detector `detect_roof_planes_v2`.

## 2026-07-01 - Digital models for Barcelona (`ebd0250`)

### Added
- `build_digital_model_from_lidar_tiled`: seam-free tiled DSM/DEM with a
  halo per tile.
- Classification correction from cadastral footprints
  (`"enforce"`, `"strict"`), class-aware smoothing, gap-filling strategies,
  `reclassify_unclassified_points`, `force_raster_value_based_on_geometries`.
- `compute_surface_solar_energy` (`total`, `monthly`,
  `fourier_decomposition`), `pv_potential_from_fourier_raster`,
  `aggregate_pv_by_polygons`, `generate_daily_shadow_mp4`,
  `load_hillshade`, hybrid CUDA sky view factor.
- First roof plane detectors (`buildings_infer`, `buildings_infer_v2`) and a
  PV layout engine (`pv`).
- `rural_parcels`: SIGPAC recintos, Natura 2000 / ENP protected areas.
- `satellite`: Sentinel-2 NDVI and Landsat LST.
- `logging_utils`: structured, indented logging.
- `usecase.md` and the municipality example.

### Removed
- `build_dem_from_dsm_obstacle_fast`, `build_dem_from_dsm_height_disruption`,
  `remove_buildings_from_dsm`, `refine_dem_with_buffered_interpolation`;
  the DEM is built from the LiDAR ground classes instead.

## 2026-01-22 - Weather data ready (`32c7fb4`)

### Added
- ERA5-Land download and loading.
- `calculate_sky_view_factor` (CUDA) and single hillshades
  (`generate_hillshade_gdal`).

## 2026-01-16 - Initial commit (`2c7c22f`)

- ICGC LiDAR tile discovery and download, DSM/DEM from point clouds,
  solar positions by date and by year, batch hillshades with cast shadows
  and QGIS temporal metadata, elevated shadows.
