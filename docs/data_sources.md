# Data sources

Where each input comes from, how it is fetched and cached, and what the
library assumes about it. Everything is downloaded on first use and kept on
disk; repeat calls are offline. The sources of each pilot, their access and
the files to place by hand are summed up in
[pilot_data_sources.md](pilot_data_sources.md).

| Input | Provider | Coverage | Function | Cache |
|---|---|---|---|---|
| Classified LiDAR (LAZ) | ICGC, territorial LiDAR | Catalonia | `icgc_tiles_from_geojson`, `icgc_download_from_geojson` | `laz_dir` |
| LiDAR flight dates | ICGC metadata | Catalonia | `icgc_lidar_metadata`, `icgc_lidar_acquisition_date` | `laz_dir` |
| Orthophoto, RGB 25 cm (roof imagery) | ICGC, territorial orthophoto | Catalonia | `icgc_orthophoto`, `icgc_orthophoto_sheets` | `orthophoto_dir` |
| Orthophoto, RGB 25 cm (roof imagery) | DGT data centre (CDD), `ORTOS-{year}` | mainland Portugal | `dgt_orthophoto` | `out_dir` |
| Orthophoto, any GDAL raster (e.g. PNOA) | at hand | any | `local_orthophoto` | none |
| Classified LiDAR (LAZ), 50 cm / 2 m DSM and DTM | DGT data centre (CDD), national survey 2024 | mainland Portugal | `pt_data.download_dgt_lidar`, `pt_data.CDDClient` | `laz_dir` |
| Municipal boundary, buildings | Spanish cadastre and INE census tracts, via `hypercadaster_ES` | Spain | `hc.download`, `hc.mergers.*` | `hypercadaster_dir` |
| Building footprints and their OSM use | Overture Maps (OSM + Microsoft ML buildings), GeoParquet on S3 read with DuckDB | Global | `overture.overture_buildings`, `overture_building_uses` | `pt_data_dir`, `fvg_data_dir` |
| Agricultural parcels | SIGPAC recintos (FEGA) | Spain | `load_spanish_sigpac_parcels` | `{area}/rural_parcels` |
| Declared crops | SIGC "cultivo declarado" (FEGA, CC BY 4.0) | Spain | `load_spanish_declared_crops` | `{area}/rural_parcels` |
| Agricultural parcels and crops | IFAP iSIP, via Fields of the World (fiboa, HCAT) | Portugal | `parcel_sources.PortugalAdapter` | `--out/parcels` |
| Grid capacity (generation and demand), transformer stations | E-REDES open data (CC BY 4.0) | Portugal | `grid_data.load_portuguese_grid` | `grid_data_dir`, `regions/ALT` |
| Grid capacity (generation and demand) | e-distribución's files, the CNMC map | Spain | `grid_data.load_spanish_capacity` | `grid_data_dir`, `regions/CAT` |
| Protected areas | Natura 2000 and ENP (MITECO) | Spain | `load_spanish_preserved_regions` | `preserved_areas_dir` |
| Hourly weather | ERA5-Land (Copernicus), via `hypercadaster_ES` | Global | `load_ERA5Land` | `weather_data_dir` |
| Direct radiation, cloud cover | ERA5 single levels (Copernicus) | Global | `load_ERA5_radiation` | `weather_data_dir` |
| NDVI, land surface temperature | Sentinel-2 L2A, Landsat 8/9, MODIS Terra/Aqua (Planetary Computer) | Global | `get_ndvi`, `get_lst`, `get_modis_lst` | none |

## 1. ICGC LiDAR (`greenshadow.lidar`)

The ICGC territorial LiDAR is published as 1 km tiles of classified LAZ
(index: `datacloud.icgc.cat/.../lidar-territorial-tall.json`).

* `icgc_tiles_from_geojson(aoi, aoi_epsg, aoi_buffer_in_meters=...)` returns
  the tiles intersecting the buffered AOI. `cache_path` keeps them in a
  GeoJSON reused while the AOI, buffer and `centroid_only` match, so a
  re-run neither fetches the index nor redraws `pdf_plot_path`.
* `icgc_download_from_geojson(out_dir, tiles, ...)` downloads in parallel
  (`max_workers`) and skips files already present. Keep one `laz_dir` for
  every area: neighbouring municipalities share tiles.
* The classes follow the ICGC specification
  (`lidar-territorial-v3r1`): 1 unclassified, 2 ground, 3/4/5 low, medium
  and high vegetation, 6 building, 8 key points, 9 water, 17 bridge, 77
  other constructions, among others. The tuned class sets of each digital
  model are in [digital_models.md](digital_models.md).
* `icgc_lidar_metadata(cache_dir)` downloads the per-tile metadata once
  (flight window `DATA_INICI`/`DATA_FI`, density `DENSITAT`, class list).
  `icgc_lidar_acquisition_date(aoi, cache_dir)` reduces each tile to the
  midpoint of its flight window and combines the tiles covering the AOI,
  area-weighted (`statistic="mean"`, or `"median"`, `"min"`, `"max"`). It
  feeds the canopy growth ([vegetation_canopy.md](vegetation_canopy.md)).

LAZ decoding: laspy's default backend decodes in a rayon thread pool, which
does not survive `fork()`. A forked worker that decodes LAZ after its parent
did hangs. The tiled DSM builder therefore switches its workers to the
serial `Lazrs` backend; any new fork-based worker that reads LAZ must do the
same.

### Orthophoto (`greenshadow.orthophoto`)

For the roof obstacles ([roof_obstacles.md](roof_obstacles.md) §5). The ICGC
territorial orthophoto (RGB, 25 cm, EPSG:25831, CC BY 4.0) is one
GeoPackage per year for the whole of Catalonia, 2009 onwards, ~210 GB each,
at `datacloud.icgc.cat/datacloud/orto-territorial/gpkg_unzip/`; the current
edition is also under `vigent/`.

* `icgc_orthophoto(footprints, out_dir, year=...)` reads only the 1 km tiles
  within `buffer_m` of the footprints, through HTTP range requests (GDAL
  `/vsicurl/`), and keeps them as GeoTIFFs (JPEG q90 with the coverage as a
  mask, ~6 MB a tile) under `out_dir/ortofoto-rgb-25cm-{year}/`; tiles are
  written beside and renamed, so a cache shared by several runs never holds
  half a tile. Alpicat: 25 tiles in 44 s.
* `icgc_orthophoto_sheets(cache_dir)`: flight window of every sheet,
  published for the current edition only
  (`metadades/ortofoto-25cm-v4r0-metadades.zip`). Older editions are dated
  1 July of their year. `icgc_orthophoto_years()` lists the editions online;
  `nearest_icgc_orthophoto_year(date)` picks the one closest to a LiDAR
  flight.
* `dgt_orthophoto(footprints, out_dir, year=2025)`: the same for mainland
  Portugal, from the DGT's data centre (CDD, needs a free account, see
  [pipelines.md](pipelines.md)). Each edition (`ORTOS-1995` to `ORTOS-2025`,
  25 cm from 2018, 50 cm before; not every year covers the whole country)
  is a set of 8 x 5 km cloud-optimised GeoTIFFs in EPSG:3763 (red, green,
  blue, NIR, alpha). The 1 km tiles are read through range requests on each
  sheet's presigned URL and kept under `out_dir/ortos-{year}/`, the alpha
  band as their mask. 2025 is dated by its flight window (29 March - 26 July
  2025, SNIG metadata); older editions by 1 July of their year. Évora: two
  tiles in 6 s.
* Outside Catalonia and Portugal, PNOA comes from the CNIG download centre,
  which has no scriptable download: fetch the sheets and pass them to
  `local_orthophoto(path_or_dir, date=...)`, in whatever CRS they are in.

## 2. Cadastre and census tracts (`hypercadaster_ES`)

The Catalan pipeline uses `hypercadaster_ES` for two things:

* **The municipality boundary**: the union of its INE census tracts,
  selected by cadastral code (`hc.utils.cadaster_to_ine_codes`).
* **Building footprints** (`hc.mergers.join_cadaster_building`), which
  correct the LiDAR building class before the DSM is rasterised
  ([digital_models.md](digital_models.md#3-classification-correction)).
  They are fetched only when a digital model has to be built.

`hc.download` refreshes its DEM and postal-code layers on every call.

## 3. SIGPAC parcels (`greenshadow.rural_parcels`)

`load_spanish_sigpac_parcels(municipality_codes, year, workdir, target_crs)`
downloads the year's recintos from the FEGA ATOM service
(`fega.gob.es/atom/<year>/rec_<year>/`) for the given 5-digit codes.
`harmonize_fields=True` adds English translations of the use and incidence
codes (`harmonize_sigpac_fields`).

* **Identity.** SIGPAC has no single key: a recinto is the 7-tuple
  provincia/municipio/agregado/zona/poligono/parcela/recinto.
  `sigpac_parcel_id` joins it into strings like `"25-23-0-0-12-45-3"`; every
  downstream join uses it.
* **Agricultural uses.** `filter_agricultural_parcels` keeps the uses FEGA
  counts as agricultural - arable (`IV`, `TA`, `TH`), permanent crops
  (fruit, nuts, olive, citrus, vineyard and their associations) and pasture
  (`PA`, `PR`, `PS`) - and drops water, roads, buildings, forest, scrub,
  unproductive land, urban zones, landscape elements, the "other" zones
  (`ZC`, `ZV`) and parcels with no use. A missing `uso_sigpac` column raises
  rather than letting roads reach the planners. Crop rows and parcel PV both
  apply it.

**Declared crops.** `load_spanish_declared_crops(municipality_codes, year,
workdir, target_crs)` downloads, from the same service
(`fega.gob.es/atom/<year>/cd_<year>/`), the crops farmers declared in their
CAP application: one line per declared crop, with its own geometry and
SIGPAC reference, the product code `PARC_PRODUCTO` (and its name from
`cod_producto`), `PARC_SISTEXP` (S rainfed, R irrigated) and, from 2025,
`CULTSECUN_PRODUCTO`, a second crop of the year. FEGA publishes the
campaign before the current one, so `year` falls back to `year - 1`
(`declaration_year`). Field reference: FEGA, *Especificaciones técnicas y
datos a descarga SIGPAC-SIGC* (February 2026).
`attach_declared_crops(parcels, declared)` gives each recinto the line
covering most of it: `declared_product` / `_name`,
`declared_secondary_product` / `_name`, `declared_irrigated` and
`declared_purity` (its share of the recinto's declared area). The Catalonia
pipeline attaches them (`declared_crops=True`); the parcel planner maps the
product to a crop of the catalogue ([crop_light.md](crop_light.md) §3).
Alpicat, 2025: 1,579 lines over 854 ha; 905 of the 2,077 agricultural
recintos declared, the dominant line covering the whole recinto in most.

## 4. Protected areas

`load_spanish_preserved_regions(data_dir, datasets=["natura2000", "enp"])`
downloads the MITECO layers, optionally dissolved per resource.
`tag_parcels_with_preserved_areas(parcels, preserved, min_intersection_ratio)`
adds `is_preserved`, `preserved_resource`, `preserved_area_m2` and
`preserved_area_ratio`. Protected parcels are **flagged, never removed**:
protection constrains a project rather than ruling it out. The Catalan
pipeline does this only with `tag_preserved_areas=True`.

## 5. Weather (`greenshadow.weather`)

* **ERA5-Land** (0.1°, hourly): loaded by `hypercadaster_ES` at one point
  (`use_point_location=True`), through the ARCO Zarr store when the
  `weather` extra is installed and the CDS queue otherwise. Its `ssrd` is
  the all-sky global horizontal irradiance.
* **ERA5 single levels** (0.25°): `ssrd`, `fdir` (all-sky direct) and `tcc`
  (cloud cover) as a point time series
  (`reanalysis-era5-single-levels-timeseries`), snapped to the 0.25° grid
  and cached as `era5_radiation_<start>_<end>_<lat>_<lon>.csv`. ERA5 runs
  about five days behind real time.
* `load_ERA5Land_with_direct_radiation` joins the two; if the ERA5 download
  fails it returns ERA5-Land alone with a warning.

Both need a Copernicus CDS account and `~/.cdsapirc`. How the stamps are
aligned and the global split into beam and diffuse is
[irradiance_era5.md](irradiance_era5.md).

## 6. Satellite indices (`greenshadow.satellite`)

Optional (`pip install greenshadow[satellite]`: `pystac-client`,
`planetary-computer`, `odc-stac`, `rioxarray`). Everything is read from the
Planetary Computer STAC; no account is needed. How each value is computed,
what it is not, and the LST models built on it:
[satellite_indices.md](satellite_indices.md).

* `get_ndvi(polygon, start_date, end_date, composition, resolution=10,
  crs="utm")` from Sentinel-2 L2A. Clouds and shadows are masked per pixel
  with the scene classification (kept: vegetation, bare soil, water,
  unclassified, snow). The −1000 reflectance offset is applied per scene
  from its processing baseline (04.00 and later, from 2022-01-25), so a date
  range across that day is right; `l2a_offset` forces one.
* `get_lst(polygon, start_date, end_date, composition, resolution=30,
  crs="utm")` from the Landsat 8/9 Collection 2 Level-2 surface temperature
  (`lwir11`, ST_B10), which USGS already corrects for the atmosphere
  (MODTRAN profiles) and emissivity (ASTER GED). Fill, cloud, dilated cloud,
  cirrus and cloud shadow are masked per pixel with `qa_pixel`. TIRS samples
  at 100 m; the product is on a 30 m grid and finer resolutions are
  resampled bilinearly. In °C.
* `composition="median"` is the per-pixel median of the clear observations;
  `"best_scene"` the day with the most clear pixels over the area, ties
  broken by the lower scene cloud cover; `"stack"` every day with at least
  one clear pixel, dims `(time, y, x)`, NaN where cloudy. The stack's `time`
  is the UTC acquisition time (the mean `datetime` of the day's STAC items,
  naive `datetime64[s]`), so hourly weather can be interpolated at it; over
  Catalonia the Landsat 8/9 overpass is at 10:35-10:43 UTC.
* `get_modis_lst(polygon, start_date, end_date, platforms=("terra", "aqua"),
  passes=("day", "night"), max_lst_error_k=2, resolution=1000, crs="utm")`
  from the daily MOD11A1 / MYD11A1 collection 6.1 (`modis-11A1-061`), 1 km:
  up to four observations a day, the daily cycle a single Landsat overpass
  cannot see. A pixel is kept when its QC says the LST was produced (good or
  other quality, bits 0-1) with an error of at most `max_lst_error_k` K
  (bits 6-7). Returns `LST` in °C with dims `(obs, y, x)`, one `obs` per
  platform, pass and day with a valid pixel, sorted by `time` (UTC: the day
  plus the median per-pixel view time minus longitude / 15), with coords
  `platform`, `pass`, `view_time` (local solar hour) and attrs `n_obs`,
  `scene_ids`, `missing_days`. The view times are read, not assumed,
  because the orbits have drifted: Terra passes at ~11:00 and ~21:10 local
  solar time, Aqua at ~13:30 and ~03:00. Planetary Computer's archive has
  gaps (tile h18v04, NE Spain, has no item from July to at least October
  2025); the function warns, reports them in `missing_days` and fills
  nothing in.
* `get_modis_lst_years(polygon, years, cache_dir, name=None, ...,
  update=False)` gathers several years of `get_modis_lst` with a per-year
  GeoTIFF cache, `{cache_dir}/{name}_{year}.tif` (one band per observation,
  described `"{platform} {pass} {UTC ISO time}"`, tagged with the query and
  `missing_days`). A year of MODIS is ~1 400 requests (~3 min) whatever the
  area's size, so a cached year is read back unless `update` is set, its
  query differs, or it does not cover the polygon. Returns the years as one
  `(obs, y, x)` `LST` array sorted by time, attrs `years`, `missing_days`,
  `files`; a year without data is skipped with a warning.
* `get_vegetation_surface_indices` returns one `xarray.Dataset` with `ndvi`
  and `lst` on the same grid (`crs`, `resolution`), NaN where there is no
  clear observation or outside the polygon, and `ndvi_*` / `lst_*` attrs
  (`n_scenes`, `scene_ids`, `start_date`, `end_date`). It takes `"median"`
  or `"best_scene"`, not `"stack"`.
* `search_sentinel2_scenes` / `search_landsat_scenes` list scenes.

The loads stream in 2048-pixel tiles, so a municipality fits in memory; GDAL
retries and times out stalled reads, and a read that still fails leaves that
one observation out of the composite instead of failing the area. The STAC
items are searched unsigned and each URL is signed when it is read
(`patch_url=planetary_computer.sign`): a Planetary Computer SAS token lasts
about an hour, and a load that outlived a token signed at search time would
silently lose every later read. `planetary_computer` caches the token per
storage container and renews it when less than a minute is left.

They are not used by the solar chain.
