# Example run: Alpicat, execution times

Runs of the Catalan pipeline on the municipality of Alpicat (Lleida,
cadastral code 25023): digital models, sky view factors, crop rows, roof
planes and roof obstacles, the semi-transparent canopy, two daily analyses
(the solstices), the annual irradiation of 2023, rooftop PV, PV fields and
agrivoltaics on the parcels, and the QGIS project. It shows how long each
stage takes and what it produces, for a mid-size rural municipality on a
single workstation, from scratch and when rerun on what is already on disk.

## 1. Setup

**Machine.** AMD Ryzen 9 3950X (16 cores / 32 threads), 64 GB RAM, NVIDIA
RTX PRO 5000 Blackwell (48 GB). Working directory on a SATA SSD (Samsung
850 EVO).

**Configuration.** [`example/get_solar_energy_from_municipality.py`](../example/get_solar_energy_from_municipality.py)
as shipped:

```python
config = gs.CataloniaConfig(
    wd="/mnt/data2/greenshadow",
    year=2023,
    days=[dt.date(2023, 12, 22), dt.date(2023, 6, 21)],
    rural_parcels_year=2025,
    irradiance_decomposition="disc",
    semitransparent_vegetation=True,
    vegetation_leaf_type=0,
    recalculate_digital_models=False,
    recalculate_solar_exposure=False,
    render_roof_3d_view=False,
    roof_obstacles=gs.ObstacleConfig(
        imagery=True,
        sam3=True,
        sam3_python="/home/gmor/PyVenvs/sam3/bin/python",
        lidar=False,
    ),
    economics=gs.Economics(),
    criterion="npv",
)
results = gs.run_catalonia_municipalities({"Alpicat": "25023"}, config)
```

**Area.** 41 ICGC LiDAR tiles. Every raster is 12264 × 13167 px at 0.5 m
(161 Mpx, 6.1 × 6.6 km). The area holds 1891 cadastral buildings and 2077
agricultural parcels.

**Runs.** The times come from the full run of 2026-11-25, with the
rooftop PV following ICAEN's criteria ([rooftop_pv.md](rooftop_pv.md) §1).
The 41 LAZ tiles, the cadastre, the census tracts, the Copernicus DEM used by
`hypercadaster_ES`, the ICGC orthophoto, the ERA5 weather and the grid of
Catalonia were already on disk; every greenshadow product was computed from
scratch, the SAM 3 inference included (its cache was empty). Downloading
the LiDAR the first time adds the transfer of the 41 tiles from the ICGC.

An unrelated process ran the machine out of memory at 14:55 and the run
was killed as the second day began. It was resumed at 16:10 on what was
already on disk, with the half-written day removed so it was computed
whole. The run is timed in two parts:

* **Part 1** (13:56–14:55): everything up to and including the day
  2023-12-22.
* **Part 2** (16:10–17:17): the day 2023-06-21 and everything after it.
  The 1:18 it spent reusing part 1 at its start is left out.

The memory pressure before the kill slowed the end of part 1: the elevated
shadows of 2023-12-22 and their video took 6:37 and 3:07, against 3:57 and
0:59 in the run of 2026-10-26.

The wall-clock times come from the timestamped log and the progress bars.

## 2. Times from scratch

| Stage | Wall clock | Share | Notes |
|---|---:|---:|---|
| Weather, boundary, parcels, grid | 0:17 | 0.2 % | ERA5-Land + ERA5 direct radiation (8760 h), SIGPAC parcels of province 25, FEGA crops, grid clipped from Catalonia's |
| LiDAR tiles (cached) | 0:19 | 0.3 % | 41 tiles found, already downloaded |
| DSM | 2:01 | 1.6 % | Halo strips 0:30, tiles 1:14, 12 workers; slope, aspect, classes |
| DSM without vegetation | 2:06 | 1.7 % | Halo strips 0:29, tiles 1:21 |
| DEM | 1:40 | 1.3 % | Halo strips 0:29, tiles 0:56 |
| Sky view factor | 3:33 | 2.9 % | CUDA hybrid: coarse 0:07, full resolution on 62 % of pixels 3:07 |
| Sky view factor without vegetation | 3:04 | 2.5 % | Full resolution on 53 % of pixels 2:38 |
| Crop rows | 4:25 | 3.6 % | 2077 parcels at 7.8 parcels/s |
| Roof planes | 11:13 | 9.0 % | 914 building clusters in 24 tiles of 1 km: 10:43 with 7 workers, 6.0 GB peak per tile |
| Roof obstacles | 12:50 | 10.3 % | SAM 3 inference 9:59; see below |
| Canopy | 1:02 | 0.8 % | 15645 tree crowns, grown 1.1 years since the flight |
| **Day 2023-12-22** (36 sun positions) | 16:27 | 13.3 % | slowed by the memory pressure; see below |
| **Day 2023-06-21** (61 sun positions) | 17:52 | 14.4 % | see below |
| Annual hillshades (462 sun positions) | 14:49 | 11.9 % | sun positions 0:27; 1.86 s per position on the GPU |
| Annual irradiation | 15:58 | 12.9 % | `total`, `fourier_poa`, `fourier_decomposition` in one pass, 1.99 s per position |
| Rooftop PV | 2:18 | 1.9 % | planner 1:32 over 1449 buildings at 15.7 buildings/s; building uses and costs |
| Annual hillshades without vegetation | 6:08 | 4.9 % | 0.79 s per position |
| Vertical and tracking bases | 3:49 | 3.1 % | `fourier_poa`, `vertical_basis`, `tracking_basis` in one pass |
| Parcel PV and agrivoltaics | 2:19 | 1.9 % | 876 parcels at 7.7 parcels/s |
| QGIS project | 1:51 | 1.5 % | 227 layers |
| **Total** | **2:04:01** | 100 % | |

By group:

| Group | Wall clock | Share |
|---|---:|---:|
| Inputs, LiDAR, QGIS project | 2:27 | 2 % |
| Digital models (DSM, DSM without vegetation, DEM) | 5:47 | 5 % |
| Sky view factors | 6:37 | 5 % |
| Crop rows, roof planes, roof obstacles, canopy | 29:30 | 24 % |
| Daily analyses (2 days) | 34:19 | 28 % |
| Annual analysis and PV | 45:21 | 37 % |

The rooftop planner is about three times slower than before ICAEN's
criteria (1:32 against 0:30 in the run of 2026-11-05). It now tries racks
facing one or two sides of each building and tents along both of its axes,
and it cuts the facade band out of every roof.

### Inside the roof obstacles

| Step | Wall clock | Result |
|---|---:|---|
| Sky view factor | 0:09 | 1879 obstacles |
| Orthophoto co-registration | 0:13 | 1528 of 1528 roofs registered on `ortofoto-rgb-25cm-2022` (1126 on their own edges, 402 by their neighbours), median shift 0.61 m |
| Orthophoto sun | 0:35 | azimuth 168°, altitude 56° |
| SAM 3 | 10:55 | 1600 windows at 2.7 windows/s (9:59); 1725 obstacles on 508 roofs |
| Shadows | 0:11 | 6659 obstacles on 1042 roofs |
| Terraces | 0:06 | 1605 planes, 31,737 m² |
| Fusion, usable area, writing | 0:40 | 7461 obstacles; usable area 382,984 of 481,391 m² |
| **Total** | **12:50** | |

The SAM 3 cache saves less than it seems. Its key is the pixels of each
window, so a rerun with the cache warm still reads and resamples all 1600
windows from the orthophoto, on one reader thread. Only the inference,
about 4–5 minutes, is saved: the same windows took 6:05 with the cache warm
in the rerun of 2026-11-05.

### Inside a daily analysis

| Step | 2023-12-22 (36 positions) | 2023-06-21 (61 positions) |
|---|---:|---:|
| Hillshades with canopy (CUDA) | 1:12 | 1:56 |
| Video | 2:13 | 3:20 |
| Hillshades without vegetation (CUDA) | 0:32 | 0:35 |
| Video | 0:39 | 0:52 |
| Elevated shadows at 1.5 m | 6:37 | 7:35 |
| Video | 3:07 | 1:24 |
| Daily irradiation (CUDA) | 2:07 | 2:09 |

The optional products dominate the daily analyses. The six videos took
11:35 over both days and the elevated shadows 14:12, against 4:15 for the
hillshades themselves.

## 3. Times of a rerun

These reruns were made with earlier code, before ICAEN's criteria; their
outputs were replaced by the run above.

With the digital models, the hillshades and the irradiation on disk, the
rerun of 2026-11-05 took **25:20**. 90 % of it went to three stages it
computed again: the roof planes, the roof obstacles and the parcel PV.

| Stage | Wall clock | Notes |
|---|---:|---|
| Weather, boundary, parcels | not timed | before 16:17:17 |
| LiDAR, DSM, DEM, sky view factors, crop rows (reused) | 0:14 | |
| Roof planes | 10:49 | computed again |
| Roof obstacles | 8:45 | computed again, SAM 3 cache warm |
| Canopy, both days, annual hillshades and irradiation (reused) | 1:41 | the canopy is rebuilt on every run (about 1 min) |
| Rooftop PV | 0:30 | computed again |
| Annual bases without vegetation (reused) | 0:05 | |
| Parcel PV and agrivoltaics | 3:16 | computed again |
| **Total** | **25:20** | |

Every reused product says so in the log, as `Using existing ...` with its
path, or with the count of files kept for a set such as the hillshades of a
day. The resumed part of the run of 2026-11-25 spent 1:18 on them, most of
it on the canopy.

### Rerun of 2026-11-10 (phases F0–F6)

With everything above on disk, the roof planes and obstacles included, the
same script ran in **5:39** (16:06–16:11). These were computed again:
- the grid data (OSM, e-distribución, CNMC), in under a minute;
- the FEGA crop declarations;
- the rooftop PV and its costs;
- the parcel PV with the traced crop light, the declared crops, the 40 %
  rule, the Monte Carlo win rates and the precomputed grid connections.

Everything else was `Using existing ...`.

### Rerun of 2026-12-17 (weather corrections)

With hypercadaster_ES' corrections of the weather
([irradiance_era5.md](irradiance_era5.md) §1.4, [pv_losses.md](pv_losses.md)
§2.1), reusing the ERA5-Land and XEMA caches of another hypercadaster_ES
directory:

```bash
python -m greenshadow.pipelines catalonia 25023 --name Alpicat \
    --wd /mnt/data2/greenshadow --year 2023 --day 2023-06-21 --day 2023-12-22 \
    --weather-dir /mnt/data2/hypercadaster_ES
```

It took **32:43** (15:22–15:55). These were computed again:
- the GHI calibration with the XEMA pyranometers: 0.90 0.97 1.01 1.02 1.01
  0.98 1.02 1.03 0.99 1.00 1.01 0.87 from January to December, −0.2 % over
  the year (`ghi_station_factors.csv`);
- the irradiation of both days and of the year, since the GHI they were
  made from had changed (`weather_signature.json`); the hillshades were
  reused;
- the weather per elevation band: two for the roofs (249 m, 80 %; 341 m)
  and two for the parcels (257 m, 73 %; 326 m);
- the rooftop and parcel PV, as in the rerun above.

## 4. What it produced

| Product | Result |
|---|---|
| Crop rows | 8866 rows over 345 planted parcels; median spacing 4.41 m, canopy 2.16 m tall and 2.27 m wide |
| Roof planes | 10976 facets on 1528 roofs |
| Roof obstacles | 7461 obstacles; usable area 382,984 of 481,391 m² (80 %) |
| Rooftop PV (best per building) | 112,634 modules, 53.09 MWp, 67.72 GWh/year over 1,338 buildings; median LCOE 65 €/MWh |
| Rooftop scenarios | `coplanar` 52.7 GWh/year on 1,133 buildings; flat roofs `rack_05` 14.0, `rack_10` 12.6, `rack_15` 11.5, `tent_10` 14.4, `tent_15` 14.5 GWh/year on 486–546 buildings |
| Parcel scenarios | 8,513 scenarios over 823 parcels (declared crops); 762 parcels with a positive-NPV best |
| Best is a PV field | 756 viable parcels, 787.5 MWp, 1,271.3 GWh/year |
| Best is agrivoltaic | 6 viable parcels, 25.6 MWp, 35.4 GWh/year |
| Keeping the farm (40 % rule) | 730 parcels with a feasible scenario, 360 with positive NPV (241.5 MWp) |
| Grid (precomputed) | 37 nodes, 14 with capacity; the parcels' best ask 654.5 MW, 24.9 MW fit claiming capacity in turn; 538.7 MW asked beyond the published room, most at Segrià (354.9 MW) |
| QGIS project | `Alpicat.qgz`, 227 layers |

The table is the rerun of 2026-12-17, with the weather corrections. Before
them (2026-11-25): 112,695 modules and 67.41 GWh/year on the roofs; a PV
field best on 758 parcels, 787.7 MWp and 1,289.8 GWh/year; agrivoltaics
35.8 GWh/year; 764 parcels with a positive-NPV best and 363 keeping the farm
with a positive NPV (242.1 MWp). The roofs gain 0.5 %, about what the
cooler air at XEMA's minima and the temperature read at its own stamp add to
`f_temp` ([pv_losses.md](pv_losses.md) §2.1); the PV fields lose 1.4 %.

Earlier rooftop figures:
- before ICAEN's criteria (2026-11-10): 116,658 modules, 54.45 MWp and
  69.32 GWh/year, mostly flat 0° modules on the flat roofs
  ([rooftop_pv.md](rooftop_pv.md) §4);
- before the catalogue, the crop light and the declared crops (2026-11-05):
  114,443 modules, 49.53 MWp and 61.38 GWh/year on roofs, and 39,941 parcel
  scenarios with 803 parcels having a positive-NPV scenario.

The parcel results did not change between the runs of 2026-11-10 and
2026-11-25.

Disk use under `{wd}/results/Spain/Alpicat/`: **112 GB**. Most of it is hillshades:

| Directory | Size |
|---|---:|
| `2023/hillshades` (462 files) | 68 GB |
| `2023/hillshades_no_vegetation` (462 files) | 18 GB |
| `2023/` annual rasters | 4.1 GB |
| `20230621/` | 11 GB |
| `20231222/` | 6.7 GB |
| Digital models, SVF, slope and aspect | 4.5 GB |
| `sam3_cache/` (1600 windows) | 30 MB |

Hillshades with the semi-transparent canopy hold fractional values, so they
compress about 4× worse than the opaque ones without vegetation.

## 5. Reading the numbers

* **The annual analysis is the largest part.** Its cost scales with the
  number of distinct sun positions (462 for a year at the default
  sampling), not with the 8760 weather hours.
* **Irradiation is bound by disk reads, not by the GPU.** Summing the 462
  annual hillshades takes about as long as generating them (1.99 s against
  1.86 s per position), and most of that time goes to reading and decoding
  the ZSTD tiles. A faster disk shortens it; a faster GPU does not. Each
  pass sums every mode it is given, so adding a mode costs almost nothing.
* **The canopy costs 2–2.5×.** Hillshades without vegetation run at 0.79 s
  per position against 1.86 s with the semi-transparent canopy, and take a
  quarter of the disk. Use `semitransparent_vegetation=False` when trees
  do not matter.
* **The digital models are cheap.** All three models take 6 minutes. The
  roof planes (11 min) and the roof obstacles (13 min, of which SAM 3
  takes 11) are the most expensive geometric steps.
* **The daily options are costly.** The videos take a third of the daily
  analyses and the elevated shadows two fifths. Turn them off when you
  don't need them: `daily_videos=False` (`--no-videos`) and
  `elevated_height_m=None`. With both off, a solstice day takes about
  4–5 minutes.
* **The planners are cheap.** The rooftop and parcel PV take under 5
  minutes together, costs included, against 41 minutes for the irradiation
  they read.
* **Rerunning costs what is computed again.** Every product is cached:
  the reused ones took 2 minutes of the 25-minute rerun, and the rest went
  to the roof planes, roof obstacles and PV planners it recomputed. A second
  call with the same configuration only loads the results, and a new day
  computes only that day. A change upstream does not invalidate what was
  derived from it; force it with the `recalculate_*` flags. See
  [pipelines.md](pipelines.md).
