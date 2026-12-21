# Pipelines: from an area to irradiation and PV layouts in one call

`greenshadow.pipelines` chains every computation of the library for one area
and caches each product, so a call is cheap to repeat and a run that stops
part-way resumes where it stopped.

```python
import datetime as dt
import greenshadow as gs

results = gs.run_catalonia_municipalities(
    {"Alpicat": "25023"},                 # output name: cadastral code
    wd="/mnt/data2/greenshadow",
    year=2023,                            # annual irradiation + PV layouts
    days=[dt.date(2023, 12, 22)],         # daily shadows, videos, irradiation
)
alpicat = results["Alpicat"]
alpicat.parcel_pv_best                    # best scenario per parcel
alpicat.annual["fourier_poa"]             # path of the annual POA basis
```

From the shell:

```bash
python -m greenshadow.pipelines catalonia 25023 --name Alpicat \
    --wd /mnt/data2/greenshadow --year 2023 --day 2023-12-22
```

`--no-roofs`, `--no-roof-obstacles`, `--lidar-obstacles`, `--roof-imagery`, `--no-sam3`,
`--sam3-python` (default `$GREENSHADOW_SAM3_PYTHON`), `--orthophoto-year`,
`--no-parcels`, `--no-weather`, `--no-videos`,
`--opaque-vegetation`, `--recalculate-digital-models` and
`--recalculate-solar-exposure` switch the corresponding parts off or force
them; everything else is a field of the configuration below.

## 1. How it is split

| Part | Where | What it decides |
|---|---|---|
| `SolarPipeline` | `pipelines/base.py` | The region-agnostic stages: weather, sky view factor, crop rows, canopy, daily and annual shadows and irradiation, rooftop and parcel PV |
| `PipelineConfig` | `pipelines/base.py` | Settings shared by every region |
| `CataloniaMunicipalityPipeline` | `pipelines/catalonia.py` | Where a Catalan municipality's area, terrain, buildings, parcels, roofs and grid come from, and the tuned parameters of each |
| `CataloniaConfig` | `pipelines/catalonia.py` | `PipelineConfig` plus the Catalan data directories |
| `FVGMunicipalityPipeline`, `FVGConfig` | `pipelines/fvg.py` | The same for a municipality of Friuli-Venezia Giulia (§5) |
| `PortugalAreaPipeline`, `PortugalConfig` | `pipelines/portugal.py` | The same for a freguesia or concelho of mainland Portugal (§5) |
| `LidarRoofs` | `pipelines/lidar_roofs.py` | The roof stage of the LiDAR regions (Catalonia, FVG, Portugal): roof planes from the LiDAR's building class with the tuned detector, the LAZ for the roof obstacles, each roof's building use (cadastre in Catalonia, Overture elsewhere) |
| `build_lidar_terrain` | `pipelines/lidar_terrain.py` | The DSM, DSM without vegetation and DEM from a classified point cloud, shared by both regions |

A region subclasses `SolarPipeline` and implements its hooks:

| Hook | Returns | Default |
|---|---|---|
| `area()` | AOI, shapely geometry in EPSG:4326 | required |
| `build_terrain(aoi)` | `TerrainModels` (paths of the rasters) | required |
| `load_parcels(aoi)` | parcels for PV fields and agrivoltaics | None |
| `detect_roofs(aoi, terrain)` | `RoofPlanes` (facets + their DSM) | None |
| `roof_lidar(aoi)` | `RoofLidar` (LAZ paths + classes) for the roof obstacles, read when `ObstacleConfig.lidar` | None (DSM residual and SVF only) |
| `load_orthophoto(aoi, planes)` | `Orthophoto` over the roofs, read when `ObstacleConfig.imagery` | None (no imagery) |
| `acquisition_date(aoi)` | survey date, to age the canopy | None |
| `svf_options(class_path)` | extra `calculate_sky_view_factor` arguments | `{}` |
| `load_weather(aoi)` | hourly weather (GHI, DHI, DNI ...) | ERA5-Land + ERA5 `fdir` at the centroid |
| `load_grid(aoi)` | `grid_data.GridData`: grid nodes with their capacity, lines ([grid_data.md](grid_data.md)) | None (no grid data) |
| `load_prices()` | hourly day-ahead prices, when `economics.price_mode="capture"` (manual, chapter 11) | `price_csv`, or ENTSO-E for the region's `price_zone` |

## 2. Stages and their conditions

`run()` executes, in order:

1. **Area** and its centroid.
2. **Weather** (`include_weather`). A failure is reported and the run
   continues without it; the irradiation and PV stages then step aside with
   a warning, since there is nothing to weight the hillshades with. Where
   the region has weather stations (`weather_stations()`: Catalonia), the
   GHI is calibrated with their pyranometers by month before anything is
   computed from it (`weather_corrections`, [irradiance_era5.md](irradiance_era5.md) §1.4);
   the factors go to `ghi_station_factors.csv`.
3. **Parcels** (`parcels`).
4. **Grid data** (`grid`, [grid_data.md](grid_data.md)): `load_grid()`'s
   substations, lines and access capacities within `grid_buffer_m`, written
   to `grid/` with the substations' Voronoi cells. A failure (a download) is
   reported and the run goes on without a grid. With one, the rooftop and
   parcel PV stages precompute every scenario's connection to it
   ([grid_connection.md](grid_connection.md)), without letting it change
   any value.
5. **Terrain** (`build_terrain`), then the **sky view factors**: `svf.tif`
   on the DSM, and `svf_no_vegetation.tif` on the DSM without vegetation
   when the terrain has one.
6. **Crop rows**, when there are parcels, `crop_rows=True` and the terrain
   has a separate surface without vegetation (the canopy is their
   difference).
7. **Roof planes** (`roofs`), then the **roof obstacles** and the usable
   area of each plane (`roof_obstacles`, [roof_obstacles.md](roof_obstacles.md)):
   from the sky view factor and, with `lidar` (off by default), the LAZ
   files of `roof_lidar()` and the LiDAR DSM where the returns are sparse;
   with `imagery`, the orthophoto of
   `load_orthophoto()` registered on the LiDAR roof by roof and segmented by
   SAM 3 (`sam3`, when it can load; existing PV arrays included), and
   searched for shadows of what stands on the roofs (`shadows`); walkable
   terraces, balconies and patios out whole (`terraces`); `debug_pngs`
   draws roofs to `roof_obstacles_debug/`.
8. **Canopy**, when `semitransparent_vegetation` and the terrain carries a
   class raster and a surface without vegetation; aged from
   `acquisition_date()` to the simulated year when
   `grow_vegetation_to_simulated_year`.
9. **Wind** (`wind`, [wind.md](wind.md)), when there are parcels: the
   Global Wind Atlas' indicators on every parcel and the reference turbines
   placed and valued over the area, `wind.gpkg`. A failure is reported and
   the run goes on.
10. **Visibility** (`visibility`, [visibility.md](visibility.md)), when there
   are parcels: the share of the land within 1-20 km from which a 1-6 m PV
   structure on each parcel, and a 50-200 m turbine, is seen; the map over
   the area; the turbines' own. The parcel planner then reports it beside
   every scenario.
11. **Each day in `days`**: sun table, hillshades with the canopy, the same
   without vegetation, elevated shadows at `elevated_height_m` (skipped when
   DSM and DEM are the same raster), videos (`daily_videos`), and the daily
   irradiation.
12. **The `year`**: sun table, hillshades with the canopy, irradiation modes
   `total`, `fourier_poa` and `fourier_decomposition` in one pass, rooftop
   PV, then - when there are parcels - hillshades without vegetation, the
   `fourier_poa`, `vertical_basis` and `tracking_basis` modes on them, and
   the parcel PV and agrivoltaic scenarios. The PV temperature losses of
   the roofs and parcels are worked out per elevation band of them, on the
   weather corrected to each band's height (`weather_corrections`,
   [pv_losses.md](pv_losses.md) §2.1).
13. **Cleanup** of the GDAL `*.xml` side files under the area's directory
    (`cleanup_xml`).

A terrain without a separate surface without vegetation (a bare DEM in both
`dsm` and `dem`) runs one set of hillshades and computes every mode on it.

## 3. Configuration

`PipelineConfig` (all fields have defaults except `wd`; at least one of
`year` and `days` is required):

| Field | Default | Meaning |
|---|---|---|
| `wd` | - | Working directory: the shared downloads and caches |
| `results_dir` | `{wd}/results` | The runs: `{results_dir}/{country}/{name}`, the country the pipeline's (`Spain`, `Portugal`, `Italy`, `Greece`) |
| `year`, `days` | None, `()` | Annual and daily analyses |
| `tz_local` | `Europe/Madrid` | Time zone of the sun tables |
| `include_weather`, `weather_data_dir` | True, `{wd}/weather` | Weather loading and cache |
| `irradiance_decomposition` | `"disc"` | Beam/sky split, see [irradiance_era5.md](irradiance_era5.md) |
| `weather_corrections` | True | hypercadaster_ES' corrections of the weather: the GHI calibrated with the stations' pyranometers where the region has stations, the PV temperature losses per elevation band (`--no-weather-corrections`: ERA5-Land at the centroid for all) |
| `weather_band_m` | 100 | Height of the elevation bands of the parcels and roofs ([pv_losses.md](pv_losses.md) §2.1) |
| `weather_grid_dir` | `{weather_data_dir}/era5land_grid` | ERA5-Land's grid cache for the corrections (hypercadaster_ES' `averaged` mode) |
| `glo30_dir` | `{wd}/copernicus_dem` | The Copernicus GLO-30 tiles the corrections read heights from (shared with Crete's DEM) |
| `resolution` | 0.5 | Raster resolution, m |
| `aoi_buffer_m` | 500 | Terrain beyond the AOI, for shadows cast from outside it |
| `svf_search_radius_m`, `svf_angular_resolution_deg` | 250, 10 | Sky view factor |
| `daily_granularity`, `daily_solar_step_deg` | `PT15M`, 0.1 | Daily sun table |
| `annual_granularity`, `annual_solar_step_deg` | `PT1H`, 3 | Annual sun table |
| `elevated_height_m` | 1.5 | Elevated shadows; None skips them |
| `daily_videos` | True | MP4 per hillshade set |
| `semitransparent_vegetation`, `vegetation_leaf_type` | True, 0 | Canopy model; 0 deciduous, 1 evergreen |
| `grow_vegetation_to_simulated_year`, `vegetation_*_growth_m_per_year` | True, 0.25 / 0.20 | Canopy growth since the survey |
| `roofs`, `parcels`, `crop_rows` | True | Which plans to make |
| `economics`, `criterion` | `Economics()`, `"npv"` | Parcel scenario valuation and ranking |
| `roof_pv_options`, `parcel_pv_options` | `{}` | Passed to the planners over the pipeline's defaults |
| `grid`, `grid_sources`, `grid_buffer_m`, `grid_data_dir` | True, None, 15000, `{wd}/grid_capacity` | Grid data around the area ([grid_data.md](grid_data.md)); the capacity sources (None: the region's defaults) and their download cache |
| `grid_refresh`, `grid_max_age_days` | False, 31 | The grid is built once for the pilot's whole region in `{grid_data_dir}/regions/<pilot>/` and clipped for each run; it is built again when older than this, when its inputs change, or with `grid_refresh` (`--grid-refresh`) ([grid_data.md](grid_data.md) §1.1) |
| `crop_assignment`, `declared_crops` | `"declared"`, True | The crop the agrivoltaic scenarios keep - the declared one, or every crop of the catalogue - and whether to read the CAP declarations (FEGA's declared crops in Spain; the land use stands in without them) ([crop_light.md](crop_light.md) §3) |
| `grid_assignment`, `grid_capacity_mode` | `"least_cost"`, `"sequential"` | How each roof and parcel scenario's connection is precomputed - information, never part of its value: the method that picks the connection point; whether the parcels' best claim capacity in turn, each see all of it, or ignore it (`"unconstrained"`: the demand per node) ([grid_connection.md](grid_connection.md)) |
| `visibility`, `visibility_radii_m`, `visibility_resolution_m`, `visibility_spacing_m` | True, 1/5/10/20 km, 30 m, 100 m | The visibility of each parcel and of a grid over the area at the PV and wind heights ([visibility.md](visibility.md)); WorldCover kept in `worldcover_dir` (`{wd}/worldcover`) |
| `wind`, `wind_price_eur_mwh` | True, None | The Global Wind Atlas (kept per country in `gwa_dir`, `{wd}/global_wind_atlas`) and the reference turbines, valued at this price (None: the PV's fixed price) ([wind.md](wind.md)) |
| `grid_routes` | True | The connection lines follow OSM's roads (`grid/roads.parquet`), and in the sequential mode the plants of one connection point share them, each paying its share by its power ([grid_connection.md](grid_connection.md) §2.1-2.2); False: straight lines times 1.3 |
| `roof_obstacles` | `ObstacleConfig()` | Roof obstacles, setbacks and usable area ([roof_obstacles.md](roof_obstacles.md)); None skips them and the PV planner uses its own setback |
| `recalculate_digital_models` | False | Rebuild DSMs, DEM, SVF, crop rows, roofs, and the hillshades and irradiation made of them |
| `recalculate_solar_exposure` | False | Rebuild the irradiation rasters from the existing hillshades. They are rebuilt anyway when the GHI is not the one they were made of (`weather_signature.json` next to them) |
| `cleanup_xml` | True | Remove `*.xml` side files at the end |

What the weather corrections use, by region (the city's heat island is a
night-time term and does not touch PV):

| Region | Elevation | Sea | Stations (and GHI calibration) |
|---|---|---|---|
| Catalonia (Alpicat, Barcelona) | yes | yes (Spain's census tracts) | XEMA, plus AEMET with `AEMET_API_KEY` |
| FVG (Pradamano) | yes | no (inland) | no |
| Alentejo | yes | no (inland) | no |
| Crete | yes | yes (the island's outline, OSM's municipalities) | no |

`CataloniaConfig` adds `hypercadaster_dir` (`{wd}/hypercadaster_ES`),
`laz_dir` (`{wd}/icgc`, shared by municipalities), `preserved_areas_dir`,
`rural_parcels_year` (2025), `tag_preserved_areas` (False), `epsg` (25831),
`download_workers` (8), `render_roof_3d_view` (False), `orthophoto_dir`
(`{wd}/icgc_orthophoto`, shared) and `orthophoto_year` (None: the edition
closest to the LiDAR flight; a year, or `"current"`). Its
`weather_grid_dir` defaults to hypercadaster_ES' own grid cache
(`{hypercadaster_dir}/weather/era5land`), and `weather_stations_dir`
(`hypercadaster_dir`) holds the stations' caches (`weather/xema`,
`weather/aemet`). `--weather-dir DIR` points both at another hypercadaster_ES
working directory, to reuse its downloads (`--weather-dir
/mnt/data2/hypercadaster_ES`).

## 4. Outputs

Under `{wd}/results/{country}/{name}/` (`results_dir`; `country` is the
pipeline's: `Spain`, `Portugal`, `Italy` or `Greece`):

| Path | Product |
|---|---|
| `dsm.tif`, `dsm_class.tif`, `dsm_slope.tif`, `dsm_aspect.tif` | DSM with everything, its classes, slope and aspect (radians) |
| `dsm_no_vegetation*.tif` | The same without vegetation |
| `dsm_no_vegetation_*_roofs.tif` | Refined roof DSM and its derivatives (roof detector) |
| `dem.tif`, `dem_slope.tif`, `dem_aspect.tif` | Bare ground |
| `svf.tif`, `svf_no_vegetation.tif` | Sky view factors |
| `tiles.geojson`, `tiles.pdf` | LiDAR tiles found, and their map |
| `rural_parcels/` | SIGPAC download cache |
| `crop_rows.gpkg` | Layers `crop_rows` and `crop_row_parcels` |
| `roofs_rasterised.gpkg`, `roofs_3d.html` | Roof facets; optional 3D view |
| `roof_obstacles.gpkg` | Layers `obstacles`, `usable_area`, `planes_qc`, `detections`; `coreg_log` with imagery |
| `sam3_cache/`, `roof_obstacles_debug/` | SAM 3 outputs per window; debug figures per roof (`debug_pngs`) |
| `YYYYMMDD/hillshades*/`, `YYYYMMDD/*.mp4` | Daily hillshades and videos |
| `YYYYMMDD/daily_solar_energy_total.tif` | Daily irradiation |
| `YYYY/hillshades/`, `YYYY/hillshades_no_vegetation/` | Annual hillshades |
| `YYYY/annual_solar_exposure_<mode>.tif` | Annual irradiation per mode |
| `YYYY/annual_solar_exposure_no_vegetation_<mode>.tif` (+ `_sun.csv`) | Bases for the parcel PV |
| `pv_modules.gpkg`, `pv_building_summary.csv` | Rooftop PV, one layer per scenario |
| `parcel_pv.gpkg`, `parcel_pv_scenarios.csv` | Parcel PV and agrivoltaics, one layer per scenario; `ppv_best_compliant` the best that keeps the farm |
| `parcel_pv_crop_system_matrix.csv` | Every crop under every agrivoltaic system on the typical parcel: light, yield, 40 % rule ([crop_light.md](crop_light.md)) |
| `grid/grid_nodes.gpkg`, `grid/grid_lines.gpkg` | Grid nodes with their capacity, and lines ([grid_data.md](grid_data.md)) |
| `grid/osm_power.gpkg`, `grid/capacity_match_report.csv`, `grid/osm_quality.csv`, `grid/SOURCES.txt` | OSM layers with the extract's date, the capacity ↔ OSM matches, OSM's coverage per municipality, sources and attribution |
| `grid/roads.parquet` | OSM's drivable ways the connection lines follow |
| `grid/region.json` | The pilot region's grid it was clipped from (`{grid_data_dir}/regions/<pilot>`), for the QGIS project |
| `grid/voronoi_cells.gpkg` | The medium-voltage substations' Voronoi cells, with their published room ([grid_connection.md](grid_connection.md)) |
| `parcel_pv.gpkg` layers `connection_lines`, `connection_routes`, `connection_demand` | Each parcel's best to its connection point along the roads, independent and sequential; the lines the plants of one point share, by the power they carry; what the parcels ask of each node against what it publishes |
| `wind.gpkg`, `wind/gwa_*.tif` | The turbines placed (`wind_turbines`) and every parcel's wind (`wind_parcels`); the Global Wind Atlas cut to the area ([wind.md](wind.md)) |
| `visibility/parcel_visibility.gpkg`, `visibility/visible_share.tif` | Each parcel's visibility at every height and radius; the 100 m map, a band each ([visibility.md](visibility.md)) |
| `site_loss_factors_roofs.csv`, `site_loss_factors_parcels.csv` | Loss factors per orientation class from the year's weather ([pv_losses.md](pv_losses.md)) |
| `{name}.qgz`, `qgis/` | The QGIS project of the run, and what it reads that QGIS cannot open as it is (below) |

`run()` returns a `PipelineResult` holding those paths and the frames
(`parcels`, `crop_row_lines`, `roofs`, `canopy`, `roof_pv_summary`,
`parcel_pv_scenarios`, `parcel_pv_best`, `parcel_pv_tables` ...).

### The QGIS project

Every run ends by writing `{out_dir}/{name}.qgz`
([`qgis_project.py`](../greenshadow/qgis_project.py)): every layer the run
left on disk, grouped and styled, with paths relative to the project so the
folder can be moved. `PipelineConfig.qgis_project=False` skips it; for a run
already on disk:

```bash
python -m greenshadow.qgis_project /mnt/data2/greenshadow/results/Greece/Tybakio [more run folders]
```

| Group | Layers and their colouring |
|---|---|
| PV fields and agrivoltaics | Best system per parcel and the best that keeps 60 % of the crop (one colour per system: fields in blues, agrivoltaics in warm tones), NPV per hectare (greens, quantiles), the best layout's tables, the shared grid lines along the roads (wider as they carry more MW, labelled), the grid connections and the demand per node; every scenario's layout in a hidden subgroup |
| Rooftop PV | The best layout's modules (POA irradiation, magma), every layout's in a subgroup; roof planes by orientation (the aspect colours, flat roofs grey), obstacles, usable area, planes to review |
| Wind | The turbines placed (blue triangles, their capacity factor), the parcels by mean wind speed at 100 m, the Global Wind Atlas' speed and power density at 100 m and class II capacity factor |
| Visibility | The parcels by the share of the land within 5 km from which a 3 m structure is seen, and the map's bands for PV at 3 and 6 m and the turbines at 100 and 200 m (magma, 0-100 %) |
| Grid of {region} | The grid of the pilot's whole region the run's was clipped from (`grid_capacity/regions/<pilot>`, found from `grid/region.json`, or `grid/SOURCES.txt` for older runs): lines by voltage (HV red, MV orange, LV yellow, unknown dashed grey), substations by kind and named, OSM's power features; the areas served by each node with their free MW are the run's. `Grid`, the run's own, when there is no region |
| Parcels and crops | Crop group (olive, vineyard, cereal ... in fixed colours), excluded parcels hatched by reason, shares in Natura 2000 and flood zones; SIGPAC land use and declared crops; cadastre; CORINE in its official colours; the EU crop map; crop rows |
| Regional layers | FVG's suitable areas, critical municipalities, PV plants, stable meadows, orchards and vineyards; PV projects in permitting; LiDAR tiles; Crete's partner layers, contours (index lines every 100 m, labelled), OSM boundaries and land use, clipped to the run |
| Irradiation, Day | Global, direct and diffuse in kWh/m² (Wh/m² for a day), the POA bases in kWh/m²; the shades of a folder as one layer, a band per sun position, opening on the highest sun |
| Terrain | DSM, DEM and their variants (elevation ramp with a multi-directional relief over it), LiDAR classes, slope (0-45°), aspect (eight sectors, flat grey), sky view factor |
| Basemaps | Esri World Imagery, OpenStreetMap |

It opens on the results over the satellite; the opaque rasters start
hidden. Colour ramps stretch between the 2nd and 98th percentiles of the
layer and hold their end colours out to its min and max, read over every
pixel, so no pixel is left undrawn and the layer's min and max are the
data's (classes of integer rasters, too, come from every pixel, not a
sample). Rasters show the legend's units when clicked: the POA bases are
VRTs in kWh/m² as well.

Two halves, because PyQGIS lives in QGIS's own Python, not greenshadow's
venv:
- `qgis_project.py`, in the venv, finds the layers, their value ranges and
  classes, and writes into `qgis/` what QGIS cannot read as it is:
  - the parquet layers (GeoParquet; QGIS's GDAL may lack the driver), and
    the partner's layers clipped to the run, into `qgis/layers.gpkg`;
  - the `total` irradiation, in Wh per pixel, as VRTs per m²;
  - each folder of hillshades as one VRT, a band per sun position.
- `qgis_builder.py` builds the project from `qgis/manifest.json` under the
  Python that imports `qgis.core` (`GREENSHADOW_QGIS_PYTHON`, else the
  system's `python3`). Without one the run warns and goes on.

Two QGIS quirks it avoids: a second copy of a GeoPackage layer with a
subset filter makes the file's later layers fail to open, so filtered views
(excluded parcels, shares) are layers of their own; and GDAL's `sum` pixel
function does not carry NoData through, so the global irradiation sums in a
VRT of its own whose NoData is twice the source's.

A region adds its own layers by overriding `SolarPipeline.qgis_groups()`
(Crete: `crete_qgis_groups`).

## 5. Adding a region

**Friuli-Venezia Giulia** (`pipelines/fvg.py`, plan F9) is the second region
with LiDAR:

```bash
python -m greenshadow.pipelines fvg Pradamano --wd /mnt/data2/greenshadow --year 2023
```

The pieces:
- **Area:** the municipal boundary, by name or ISTAT code.
- **Terrain:** built with `build_lidar_terrain`, like Catalonia's, from the
  regional LiDAR of 2017–2020: IRDAT dataset 11647, 16 points/m², EPSG:6708.
  The survey leaves low vegetation unclassified: over Pradamano's vineyards
  70-77 % of the points are class 1, which the builder drops, so the vines
  were in no model. FVG reads class 1 as low vegetation (class 3). The DEM
  from the ground points matches IRDAT's own 0.5 m DTM to a median of
  0.00 m (5th-95th percentiles ±0.15 m) on the tile checked.
- **Parcels:** `parcel_sources.FVGAdapter` ([parcel_sources.md](parcel_sources.md) §5).
- **Grid:** `grid_data.load_fvg_grid` ([grid_data.md](grid_data.md) §4c).
- **Prices:** bidding zone `IT_NORD`.
- **Roofs:** from the LiDAR's building class (6), with Catalonia's detector
  (`LidarRoofs`). Class 1, the survey's vegetation, is left out of the
  returns the planes are refined with. Each roof's use comes from Overture's
  buildings where OSM tags one; otherwise pitched roofs are costed as tiled.
  No roof imagery: the regional true orthophoto is a WMS only. `--no-roofs`
  skips them.

**Getting the LiDAR tiles.** IRDAT shares the survey on request (November
2026), all of FVG but the province of Trieste, on the region's Nextcloud
(`irdatcloud.regione.fvg.it`): one password-protected public share holds the
LAZ tiles (`Ort_{code}.laz`, orthometric heights, about 30 MB each), another
the 0.5 m DTM (`Ort_DTM_{code}.asc`, ESRI ASCII grids of 900 x 840 m without a
CRS, EPSG:6708). Both are read over WebDAV with the share's token as user
name, and files are asked for by name: the WebDAV listing stops after some
12,000 of the 38,000 tiles. The tokens and passwords are not public; they are
read from `FVG_LAS_SHARE` / `FVG_LAS_PASSWORD` and `FVG_DTM_SHARE` /
`FVG_DTM_PASSWORD` (kept in `~/.bash_secrets` on this machine).
1. A run looks the tiles up in the regional index
   (`GRIGLIEGEO:QU_LAS_LIDAR_FVG`) and writes them to `lidar_tiles.gpkg`.
2. The ones not yet in `laz_dir` (default `{wd}/lidar_fvg`, shared by
   municipalities) are downloaded from the share, six at a time
   (`fvg_data.download_fvg_laz`); about 2 MB/s per file. `--no-lidar-download`
   skips this.
3. If some are still missing (no credentials, or not on the share), it writes
   them to `lidar_tiles_missing.csv` and stops at the terrain, after the
   parcels and the grid. Put them in `laz_dir` by hand (Eagle FVG, "Rilievo
   LIDAR RAFVG 2017-2020"; any file whose name contains the tile's code is
   found) and run again.

The DTM is not used by the pipeline, which builds its DEM from the LAZ ground
points like the other LiDAR regions; `fvg_data.fvg_dtm_tiles`
(`GRIGLIEGEO:QU_DTM_LIDAR_FVG`) and `download_fvg_dtm` fetch it.

Pradamano with its 500 m buffer needs 160 tiles, all flown on 2020-06-23:
3.9 GB, downloaded in 6 minutes.

**Mainland Portugal** (`pipelines/portugal.py`, plan F9b) runs a freguesia
or a whole concelho:

```bash
export DGT_CDD_USERNAME=me@mail.pt DGT_CDD_PASSWORD=...
python -m greenshadow.pipelines portugal Avis --freguesia "Alcórrego e Maranhão" \
    --wd /mnt/data2/greenshadow --year 2023
```

The pieces:
- **Area:** CAOP 2025, from DGT's public ArcGIS service (`pt_data.caop_area`),
  cached once read. `--area-file` takes any polygon file instead; the
  service is sometimes down.
- **Terrain:** the national LiDAR survey of DGT, as LAZ in PT-TM06
  (EPSG:3763), through `build_lidar_terrain`.
- **Parcels:** IFAP's declared fields ([parcel_sources.md](parcel_sources.md) §4).
- **Grid:** E-REDES and OSM ([grid_data.md](grid_data.md) §4b).
- **Prices:** bidding zone `PT`.
- **Roofs:** from the LiDAR's building class (6), with Catalonia's detector
  (`LidarRoofs`); each roof's use from Overture's buildings where OSM tags
  one (9 of Ervedal's 809 buildings), otherwise pitched roofs are costed as
  tiled. `--roof-imagery` registers the DGT 2025 orthophoto on them
  (`dgt_orthophoto`, cached in `{wd}/dgt_orthophoto`). `--no-roofs` skips
  them.

**Getting the LiDAR.** DGT's data centre (CDD) needs a free account and
has no API key yet. When the LAZ in `laz_dir` (default `{wd}/lidar_dgt`)
cover less than 98 % of the AOI and its buffer, the pipeline downloads the
missing tiles itself (`pt_data.download_dgt_lidar`, into `laz_dir/LAZ/`):
- **Account:** `DGT_CDD_USERNAME` (or `DGT_CDD_USER`) and
  `DGT_CDD_PASSWORD`. `pt_data.CDDClient` signs in through the web site's
  login form, as a browser would, then queries the CDD's STAC search.
- **Links:** every download link the search returns works once, and
  redirects to an object-store URL valid for an hour, so each file is
  searched for again by its id just before it is fetched. Files go to
  `{name}.part` and are renamed once complete; those already there are
  kept.
- **Other collections:** `collections=` also takes the 50 cm and 2 m
  surface and terrain models (`MDS-50cm`, `MDT-50cm` ...).
- **Without the account:** put the tiles in `laz_dir` by hand, or pass
  `--no-lidar-download`.

The endpoints and the login were learnt from the community downloader
[dgtcd_downer](https://github.com/qgispt/dgtcd_downer) (GPL-2.0); none of
its code is used. The same account gives the orthophotos
(`orthophoto.dgt_orthophoto`, [data_sources.md](data_sources.md)).

The files are found by their headers (`pt_data.laz_index`), whatever their
names. Ervedal (Avis) with its 500 m buffer needs 79 tiles, flown on 11-13
April 2024: 12 GB, downloaded in 6 minutes.

**Size.** The Alentejo's concelhos are large. Avis is 606 km², fifteen times
Alpicat, so start with a freguesia: Avis's run from 38 km² (Ervedal) to
151 km² (Benavila e Valongo).

**Crete** (`pipelines/crete.py`, plan F10) is the first region without
LiDAR. It runs a municipality or a municipal unit:

```bash
python -m greenshadow.pipelines crete Tybakio --wd /mnt/data2/greenshadow --year 2023 \
    [--contours [isolines.gpkg]] [--parcels-file hmu_parcels.gpkg] \
    [--no-cadastre] [--no-buildings] [--hedno-csv margins.csv]
```

The pieces:
- **Area:** the municipalities and municipal units of OSM, in Greek or
  English (`crete_data.crete_area`). OSM's Greek names are in the genitive
  and the closest one is taken, so `Τυμπάκι` finds `Δημοτική Ενότητα
  Τυμπακίου`; its English names are its own (`Festos`, `Tybakio`). OSM has
  the municipal units of Heraklion and Lasithi only. `--area-file` takes
  any polygon file.
- **Terrain:** a DEM in both `dsm` and `dem` (`dem_terrain.build_dem_terrain`),
  at 10 m by default:
  - by default, the Copernicus DEM GLO-30, read from the AWS open data
    bucket and warped to the Greek Grid (EPSG:2100). It is the better of
    the two: the partner's contours leave flat terraces between equal
    lines and wrong heights where a line is mislabelled;
  - with `--contours`, contour lines interpolated linearly on the
    triangulation of their vertices, GLO-30 filling in outside them: the
    partner's (`crete_files/Crete_Isolines.gpkg`) when no path is given, or
    the file given. Their height is the geometry's Z or an attribute
    (`--contours-field`, or the first of `elevation`, `height`, `z` ...
    holding numbers). A line more than 100 m from GLO-30 under it is taken
    as mislabelled and dropped.
  The DEM records its source (`DEM_SOURCE` tag, `dem_terrain.dem_source`);
  one on disk of the other source is built again, and the sky view factor,
  hillshades and irradiation with it. The buffer is 5 km and the sky view
  factor searches 1 km, for the mountains' horizon.
- **Parcels:** the Hellenic Cadastre's where it is in operation, downloaded
  from data.gov.gr (`hellenic_cadastre`; the region's file kept in
  `{wd}/greece_cadastre/`, `cadastre_dir`, `cadastre_region="kritis"`; the
  Region of Crete's WFS, the towns only, when that fails), square cells of
  100 m (`--cell`) over the rest (`--no-cadastre`: cells everywhere), or HMU's parcels when
  they come (`--parcels-file`); crops and exclusions by `CreteAdapter`
  ([parcel_sources.md](parcel_sources.md) §6).
- **Buildings:** Overture's footprints (OSM's and Microsoft's), saved as
  `parcels/buildings.parquet` and cut out of the parcels (`--no-buildings`
  to skip).
- **Grid:** OSM, the partner's transmission lines, HEDNO's margins when an
  export is given ([grid_data.md](grid_data.md) §4d).
- **Prices:** bidding zone `GR`.
- **Roofs, canopy, crop rows:** none, the DEM has no vegetation to tell apart.

**The partner's contours** (`Crete_Isolines.dwg`, used only with
`--contours` since December 2026) are 20,970 lines every 20 m over the whole
island, in the Greek Grid, in an AutoCAD 2018 DWG that
GDAL's CAD driver (DWG R2000 only) cannot open. `helpers/dwg_contours.py`
turns them into `Crete_Isolines.gpkg` through Aspose.CAD for Python, in a
venv of its own (the steps are in its docstring):
- the free tier of Aspose exports a DXF scaled and shifted to fit a page, so
  the script maps it back with the affine transform onto the first entities
  of the DWG, which its object model does show, and refuses unless that fit
  is exact (it was: residuals below a micrometre, scale 25.53);
- against GLO-30, the median line is 2.6 m above it (GLO-30 is a surface
  model, olive trees included) and 90 % are within 16 m. 82 lines (0.4 %)
  are more than 100 m off: inland lines left at 0 m, and 3,000-3,020 m
  lines on Dikti, which is 2,148 m high.

**Any other region with a DEM** can reuse `dem_terrain` the same way.

**Any other region** needs an area and a terrain; the rest is optional:

```python
from greenshadow.pipelines import SolarPipeline, PipelineConfig, TerrainModels

class MyDEMPipeline(SolarPipeline):
    def area(self):
        return my_polygon_wgs84

    def build_terrain(self, aoi):
        dem = self.path("dem.tif")
        ...                                  # write or fetch the DEM there
        return TerrainModels(dsm=dem, dem=dem)

MyDEMPipeline("site", PipelineConfig(wd="/data", year=2023)).run()
```

With a bare DEM in both `dsm` and `dem`, the canopy, crop rows, roofs,
elevated shadows and the hillshades without vegetation are skipped on their
own; `test_pipelines.py` runs exactly that case. Two things are still
needed for PV fields on such a region:

* **Parcels without SIGPAC.** Parcels in the common schema
  (`parcel_sources.PARCEL_COLUMNS`: `parcel_id`, `is_agricultural` ...)
  are planned as they are; `parcel_sources.grid_cells` makes stand-in
  parcels where a region has none.
* **Units at coarse resolution.** The `total` raster is Wh per pixel, so its
  values scale with the pixel area: a 30 m DEM gives values 3,600 times
  those of a 0.5 m one for the same irradiation. The `fourier_poa` and
  tracking bases are per m² and do not.

## 6. Limitations

* The weather is one point, the AOI centroid. Large or mountainous areas
  vary more than that.
* A rebuilt digital model does not invalidate the products derived from it;
  pass `recalculate_digital_models` and `recalculate_solar_exposure`.
* Roofs are detected over the whole municipality even for a days-only run;
  pass `roofs=False` when only the shadows are wanted.
* **Large areas.** A freguesia of 12,875 ha at 0.5 m is a grid of 1.1
  billion pixels. The canopy is then built in tiles, the hillshades are
  written straight from the GPU and the irradiation is summed in bands of
  rows ([vegetation_canopy.md](vegetation_canopy.md),
  [hillshades_and_sky_view.md](hillshades_and_sky_view.md),
  [solar_energy.md](solar_energy.md)), but the GPU still holds the whole
  DSM and canopy (~40 GB): run such an area alone, and in its own memory
  limit (`systemd-run --user -p MemoryMax=...`), so an overrun stops the
  run and not the desktop.
* The grid is built once per region (under a minute, once the OSM extract
  is parsed) and reused for 31 days; its capacities are those of the month
  it was built in until it is built again (`--grid-refresh`).
