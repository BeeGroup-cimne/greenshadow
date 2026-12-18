# Satellite indices: NDVI and land surface temperature

How `greenshadow.satellite` gathers NDVI and land surface temperature (LST),
and what each number is. The API is listed in
[data_sources.md §6](data_sources.md#6-satellite-indices-greenshadowsatellite);
this page is the method. The LST models built on these data (the per-pixel
weather model and the MODIS day/night fusion) live in hypercadaster_ES and
are summarised in §8.

| Product | Source (Planetary Computer collection) | Native pixel | Function |
|---|---|---|---|
| NDVI | Sentinel-2 L2A (`sentinel-2-l2a`), B04, B08, SCL | 10 m | `get_ndvi` |
| LST at ~10:40 UTC | Landsat 8/9 Collection 2 Level-2 (`landsat-c2-l2`), `lwir11`, `qa_pixel` | 30 m grid (100 m thermal) | `get_lst` |
| LST up to 4 times a day | MODIS MOD11A1 / MYD11A1 v6.1 (`modis-11A1-061`) | ~1 km | `get_modis_lst`, `get_modis_lst_years` |
| NDVI + LST on one grid | the first two | as asked | `get_vegetation_surface_indices` |

## 1. Reading the scenes

Every function follows the same steps:

1. **Search** the Planetary Computer STAC (no account) for the polygon's
   bounding box and the date range. Sentinel-2 and Landsat scenes are
   filtered on the scene cloud cover (`max_cloud_cover`, default 20 %); the
   pixels are masked one by one afterwards, so a partly cloudy scene still
   adds its clear pixels.
2. **Load** the bands with `odc.stac.load` on one output grid: the bounding
   box, `resolution`, and `crs` (`"utm"` picks the UTM zone of the area).
   Scenes of the same solar day are mosaicked into one time step
   (`groupby="solar_day"`), so an area across two tiles or two orbits of the
   same day counts once.
3. **Mask, compute, compose** (sections 2 to 5).
4. **Clip** to the polygon (`all_touched`): NaN outside it.

The loads are lazy and stream in 2048 × 2048 pixel tiles, so a municipality
fits in memory. GDAL times out (60 s) and retries (5×) stalled reads; a read
that still fails leaves that one observation out instead of failing the area
(`fail_on_error=False`). The items are searched **unsigned** and each URL is
signed when it is read: a Planetary Computer SAS token lasts about an hour,
and a long load with URLs signed at search time would silently lose every
read after the expiry.

## 2. NDVI (Sentinel-2 L2A)

Per pixel and day:

```
ρ_red = (B04 + offset) / 10 000          ρ_nir = (B08 + offset) / 10 000
NDVI  = (ρ_nir − ρ_red) / (ρ_nir + ρ_red), clipped to [−1, 1]
```

* **Offset.** From processing baseline 04.00 (25 January 2022) the L2A
  digital numbers carry +1000, so `offset` = −1000; before, 0. It is read per
  scene from `s2:processing_baseline`, so a range across that date is right.
  `l2a_offset` forces one value for every scene.
* **Clear pixels.** The pixel is kept when its Scene Classification (SCL) is
  4 vegetation, 5 not vegetated (bare soil), 6 water, 7 unclassified or 11
  snow, and B04 and B08 are both > 0. Dropped: 0 no data, 1 saturated or
  defective, 2 dark area / topographic shadow, 3 cloud shadow, 8-9 cloud
  medium and high probability, 10 thin cirrus.
* B04 and B08 are both native 10 m, so NDVI at 10 m is not resampled.

## 3. Landsat LST (Collection 2 Level-2 surface temperature)

The USGS Level-2 product is already a surface temperature: a single-channel
algorithm on TIRS band 10, with the atmosphere from reanalysis profiles run
through MODTRAN and the emissivity from ASTER GED adjusted by the scene's
NDVI. greenshadow does no atmospheric or emissivity correction of its own.
Per pixel and day:

```
LST [°C] = lwir11 × 0.00341802 + 149.0 − 273.15
```

* **Clear pixels.** `qa_pixel` bits 0 fill, 1 dilated cloud, 2 cirrus, 3
  cloud and 4 cloud shadow must all be 0, and `lwir11` > 0. Snow and water
  are kept.
* **Platforms.** Landsat 8 and 9 (`platforms`), 8 days apart together.
  Both pass at ~10:30 local solar time; over Catalonia the scene times are
  10:35-10:43 UTC.
* **Resolution.** TIRS samples at 100 m and USGS delivers it on the 30 m
  grid. A finer `resolution` (e.g. the 10 m of the combined dataset) is a
  bilinear resampling, not detail: a Landsat LST is a block-scale value.
  `qa_pixel` is resampled nearest.

## 4. Composing the days (NDVI and Landsat LST)

`composition` turns the `(time, y, x)` masked stack into the result:

| `composition` | Result | `n_scenes` |
|---|---|---|
| `"median"` (default) | per pixel, the median of its clear days | days with a clear pixel |
| `"best_scene"` | the one day with the most clear pixels over the area; ties go to the lower scene cloud cover | 1 |
| `"stack"` | every day with at least one clear pixel, dims `(time, y, x)`, NaN where cloudy | days kept |

The stack's `time` is the **UTC acquisition time**: the mean STAC `datetime`
of that day's scenes, as naive `datetime64[s]`. Hourly weather can then be
interpolated at the minute of each observation, which is what the LST model
of §8 does.

A median composite is a **fair-weather** value: only clear days enter, and in
summer they are the sunny, hot ones. It also depends on which days happened
to be clear in that range.

## 5. MODIS LST (Terra and Aqua, day and night)

MOD11A1 (Terra) and MYD11A1 (Aqua) give one daily LST per pass, from the
generalised split-window algorithm on MODIS bands 31-32 with emissivity from
the land cover. Four passes a day, so they see the daily cycle a single
Landsat overpass cannot. Per pixel, platform and pass (`Day` / `Night`):

```
LST [°C]           = LST_{Day|Night}_1km × 0.02 − 273.15
view time [h, LST] = {Day|Night}_view_time × 0.1      (local solar time)
```

* **Quality.** A pixel is kept when `QC` bits 0-1 are 0 (good) or 1 (other
  quality: produced but less certain), and bits 6-7, the estimated LST error,
  are within `max_lst_error_k`: 1 → ≤ 1 K, 2 (default) → ≤ 2 K, 3 → ≤ 3 K.
  Larger errors are never kept. Clouds are not flagged separately: a cloudy
  pixel has no LST.
* **Grid.** Loaded nearest from the MODIS sinusoidal grid (~926 m) onto the
  `resolution` (default 1000 m) grid in `crs`.
* **Time.** The orbits have drifted (Terra now ~11:00 and ~21:10, Aqua
  ~13:30 and ~03:00 local solar time), so the time is read, not assumed. Each
  observation gets the median view time of its valid pixels; the UTC time
  is the day + that hour − longitude / 15, using the longitude of the
  bounding-box centre.
* **Output.** `LST` (°C), dims `(obs, y, x)`, one `obs` per platform, pass
  and day with a valid pixel, sorted by `time` (UTC), coords `platform`,
  `pass`, `view_time` (median local solar hour).
* **Archive gaps.** Planetary Computer's MODIS archive has holes (tile
  h18v04, NE Spain, has no item from July to at least October 2025). The
  days without an item are counted per platform in `missing_days`, with a
  warning; nothing is filled in.

### 5.1 Several years, cached

`get_modis_lst_years` calls `get_modis_lst` per calendar year and keeps each
year as a GeoTIFF, `{cache_dir}/{name}_{year}.tif`: one band per
observation, described `"{platform} {pass} {UTC ISO time}"`, tagged with the
query (platforms, passes, error class, resolution, CRS) and `missing_days`.
A year of MODIS is ~1 400 requests, ~3 min, whatever the area's size. A
cached year is downloaded again only when `update` is set, its query
differs, or it does not cover the polygon. The current year is gathered up
to yesterday and then kept as it is; pass `update` to extend it. The years
are concatenated on `obs` and sorted by time.

## 6. NDVI and LST on one grid

`get_vegetation_surface_indices` runs `get_ndvi` and `get_lst` with the same
bounding box, `crs` and `resolution`, so the pixel edges coincide: NDVI at
its native 10 m, LST bilinear from the 30 m product. A one-pixel difference
from the polygon clip (or, in theory, a different UTM zone) is absorbed by
`reproject_match`. Returns an `xarray.Dataset` with `ndvi` and `lst` (°C),
the CRS written, and the `ndvi_*` / `lst_*` attrs (`n_scenes`, `scene_ids`,
`start_date`, `end_date`). It takes `"median"` or `"best_scene"`; a `"stack"`
is refused because the two satellites are not over the area on the same
days. hypercadaster_ES depends on this contract (§8).

## 7. What these numbers are not

* **Not air temperature.** LST is the radiometric skin temperature of what
  the satellite sees: roofs, canopy tops, asphalt. At midday a dark roof
  can be 20-30 °C above the air.
* **Not 10 m thermal detail.** Landsat's thermal pixel is 100 m and MODIS's
  1 km; any finer grid is resampling.
* **Not every hour.** Landsat is one late-morning time; MODIS adds early
  afternoon, late evening and the small hours, at 1 km.
* **Emissivity is not ours.** Landsat uses ASTER GED (a 2000-2008 climatology
  adjusted by NDVI), MODIS a land-cover lookup. New buildings or surfaces
  are not in them; there is no own-emissivity option.

## 8. The LST models built on these data (hypercadaster_ES)

`greenshadow.satellite` only gathers. Two models that use it are in
[hypercadaster_ES](https://github.com/BeeGroup-cimne/hypercadaster_ES) and
are described in full in its
[docs/lst-model.md](https://github.com/BeeGroup-cimne/hypercadaster_ES/blob/main/docs/lst-model.md):

* **`hc.lst_model`, the LST at the Landsat overpass on any day.** Every clear
  Landsat observation of five years (`get_lst(composition="stack")`, ~40
  days a year, all seasons) is paired with the ERA5-Land weather at its
  acquisition minute. Each pixel gets a ridge regression of
  `LST − T_air` on standardised air temperature, GHI, wind and relative
  humidity, its slopes pulled towards the area-wide fit; dates whose whole
  scene departs from the model (haze the QA missed) are dropped first. It
  then predicts every day of a season, clear or not: the season mean, the
  heatwave-day mean and the hottest day. Needs greenshadow ≥ 1.3.0.
* **`hc.lst_fusion`, afternoon, evening and night.** The same model fitted
  per 1 km MODIS cell on the Aqua day, Terra night and Aqua night passes
  (`get_modis_lst_years`), then sharpened to 10 m by a regression across the
  1 km cells on the overpass LST, NDVI and the cadastral built fraction (both
  averaged within 200 m), with the residual of each cell added back. Needs
  greenshadow ≥ 1.4.0.

If a change here alters what those models read (the stack's `time`, the
`(obs, y, x)` MODIS layout, the per-year file format, the combined
dataset's variables and attrs), the version hypercadaster_ES pins must
follow.

## 9. Tests

`tests/test_satellite.py` checks offline, against fake STAC items: the
per-baseline NDVI offset, the Landsat QA masking and NaN outside the polygon,
`best_scene` ranking time steps (not the STAC order) and its tie-break, the
stack's acquisition times, URL signing at read time, MODIS QC and UTC
times, and the per-year MODIS cache. Two live tests read Planetary Computer:

```bash
GREENSHADOW_LIVE_STAC=1 pytest tests/test_satellite.py -k live
```
