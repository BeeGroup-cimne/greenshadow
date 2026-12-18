# Visibility: from how much of the land around a plant is seen

[`greenshadow/visibility.py`](../greenshadow/visibility.py) gives every parcel, and a 100 m grid over the run's area, the **share of the land within 1, 5, 10 and 20 km from which a structure standing there is seen** by someone on the ground, at the PV systems' heights (1-6 m) and the wind turbines' (50-200 m). The pipelines run it as their visibility stage ([pipelines.md](pipelines.md) §2), and the parcel planner reports it beside every scenario. Like the grid connection, it is precomputed information: it never enters a scenario's value or the choice of the best.

## 1. What is seen, by whom, past what

- **The structure:** its top, `height` above the ground at the point. The PV heights are 1, 2, 3, 4, 5 and 6 m (`PV_HEIGHTS_M`); each scenario takes its own, the top of its tables (`height_m`: clearance plus the tilted table, the tracker at stow, the fence's height), interpolated between them. The wind heights are 50, 100, 150 and 200 m (`WIND_HEIGHTS_M`), the hub and the tip of turbines of several sizes.
- **The observer:** someone standing on every land cell around, the eye 2 m above the ground (the DEM; `observer_height_m`). Water is not land: the sea counts in neither the top nor the bottom of the share.
- **What hides it:** the terrain and the surface on it - the DSM, with its trees and buildings - of every cell in between.
  - Where the surface model does not show them (GLO-30 sees little of an olive grove, nothing of a village's houses), ESA WorldCover's tree cover and built-up cells stand 3 m and 6 m above the ground (`COVER_HEIGHTS_M`). Someone among trees or houses sees over them only at a steep enough angle.
  - The Earth's curvature with standard refraction (k = 0.13) lowers everything with the distance: 27 m at 20 km. A 1 m structure is below the horizon of a 2 m eye beyond about 9 km on flat ground.
- **The share** is of land area: every sample weighs the area it stands for.

## 2. The grid

`build_visibility_grid` lays a 30 m grid (`visibility_resolution_m`) over the area and the largest radius around it:

| Layer | Source |
|---|---|
| Ground (the observers' feet) | The run's DEM where it reaches, averaged onto the grid; the Copernicus GLO-30 beyond (a surface model: over forests it stands on the canopy) |
| Surface (what hides) | The run's DSM where it reaches (in Catalonia, FVG and Portugal the LiDAR's, with trees and buildings); GLO-30 beyond; raised by WorldCover's cover where lower |
| Land and water, cover | ESA WorldCover 2021 v200 (10 m, CC BY 4.0), 3 x 3 degree tiles from AWS, kept in `{wd}/worldcover/`; the mode onto the grid |

The run's own models matter where it matters most, near the parcels; 20 km away, 30 m of GLO-30 is what there is.

## 3. The viewshed

`visible_share(grid, points, heights, radii)`:
- From each point, rays at every angle - as many as there are cells along the 20 km circle (4,189 at 30 m) - march out a cell at a time.
- Along a ray, an observer at distance d is seen when the line from the structure's top to the eye clears the steepest obstacle so far: (z_eye − z_top)/d ≥ max over x < d of (z_surface(x) − z_top)/x. That is the exact line of sight along the ray.
- All heights go in one pass. On the GPU (CUDA), a block of threads per point, the rays shared among them; 1,000 points to 20 km at ten heights take under 2 s. Without a GPU, the same on the CPU, a point per thread (for tests and small areas).

## 4. Parcels, map and turbines

- **Parcels** (`parcel_visibility`): each parcel that can be laid out (0.2 ha or more, not excluded) is looked at from its representative point and every 100 m grid centre inside it, and keeps the largest share: the plant is seen where its most exposed part is. Columns `visible_pct_{h}m_{r}km` (e.g. `visible_pct_3m_5km`), written to `visibility/parcel_visibility.gpkg`.
- **Scenarios** (`scenario_visibility`): in `parcel_pv_scenarios.csv` each scenario gets `visible_pct_{r}km` at its own `height_m`, and `parcel_pv_best` the best's (`best_visible_pct_{r}km`).
- **Map** (`visibility_map`): a 100 m grid over the area (`visibility_spacing_m`), `visibility/visible_share.tif`, a band per height and radius named like the columns.
- **Turbines**: each turbine placed ([wind.md](wind.md)) gets its own shares at 50-200 m in `wind.gpkg`.

The QGIS project ([pipelines.md](pipelines.md) §4) has a **Visibility** group: the parcels at 3 m within 5 km, and the map's bands for PV at 3 and 6 m and the turbines at 100 and 200 m.

## 5. Tybakio (December 2026)

On the cadastre's 16,752 parcels that can be laid out, GLO-30 and WorldCover (no LiDAR in Crete), 70 s with the grid's downloads:

| Height | 1 km | 5 km | 10 km | 20 km |
|---|---|---|---|---|
| PV 3 m, median | 15.6 % | 5.5 % | 5.2 % | 4.5 % |
| PV 6 m, median | 21.6 % | 7.7 % | 6.7 % | 5.7 % |
| Turbine tip 200 m, median | 95.4 % | 53.8 % | 35.6 % | 20.0 % |

The Messara is a plain between mountains: from beyond the ridges nothing on it is seen, and the olive groves hide a low plant from most of the plain itself. The most exposed parcels, on the slopes, are seen from over half the land within 5 km.

## 6. Limitations

- **30 m beyond the run's own models:** a hedge or a single house is not on the grid; WorldCover's cover heights are a typical canopy and a typical house, not the real ones.
- **GLO-30 is a surface model:** beyond the LiDAR, the observers in a forest stand on its canopy, and see more than they would.
- **Seen is not noticed:** a structure counts as seen when any of its top is in line of sight, however small it looks; neither the distance's blur nor the background is weighed.
- **One point per 100 m:** a long parcel's most exposed point may lie between them.
