# -*- coding: utf-8 -*-
"""
greenshadow.visibility

How visible a structure would be: the share of the land within 1, 5, 10
and 20 km of a point from which a structure of a given height standing
there can be seen by someone on the ground, with the terrain, the trees
and the buildings in between hiding it.

* **Who looks:** an observer on every land cell around, the eye
  ``observer_height_m`` (2 m) above the ground (the DEM). Water is not
  land and counts in neither the share's top nor its bottom.
* **What hides:** the surface - the DSM with its trees and buildings - of
  every cell in between, lowered by the Earth's curvature with standard
  refraction (k = 0.13: 27 m at 20 km). Where the surface model does not
  show them (GLO-30 sees little of an olive grove, nothing of a village's
  houses), ESA WorldCover's tree cover and built-up cells stand
  ``cover_heights_m`` above the ground (3 m, 6 m): someone among trees or
  houses sees over them only at a steep enough angle.
* **What is seen:** the top of the structure, ``height`` above the ground
  at the point: 1-6 m for the PV systems, 50-200 m for wind turbines
  (``PV_HEIGHTS_M``, ``WIND_HEIGHTS_M``).

The grid (``build_visibility_grid``) is 30 m over the area and the largest
radius around it: the Copernicus GLO-30 (a surface model) with the run's
own DEM and DSM where they reach, and ESA WorldCover 2021 (10 m, CC BY 4.0)
for the cover. From each point, rays every ``resolution`` at 20 km march
out a cell at a time; an observer is seen when the line to the top of the
structure clears the highest obstacle slope so far (an exact line of sight
along the ray). Every sample weighs the area it stands for, so the share is
of land area. All heights go in one pass, on the GPU (CUDA) or, without
one, on the CPU.
"""

from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numba import cuda, float32, float64, njit, prange

from .logging_utils import info, warning

DEFAULT_RADII_M = (1000.0, 5000.0, 10000.0, 20000.0)
PV_HEIGHTS_M = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
WIND_HEIGHTS_M = (50.0, 100.0, 150.0, 200.0)
EARTH_RADIUS_M = 6_371_000.0
REFRACTION = 0.13

#: ESA WorldCover 2021 v200, 3 x 3 degree tiles on AWS (CC BY 4.0).
WORLDCOVER_URL = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
                  "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif")
WATER_CLASSES = (0, 80)         # no data (the open sea), permanent water bodies

#: Observer cells: water (not land), land that does not look (none from
#: ``build_visibility_grid``; for callers of ``visible_share``), land.
WATER, COVERED, OPEN = 0, 1, 2

_MAX_HEIGHTS = 16
_MAX_RADII = 8
_TARGETS_PER_LAUNCH = 256
_THREADS = 256


def column(height_m, radius_m):
    """The column of the share seen at ``height_m`` within ``radius_m``."""
    return f"visible_pct_{height_m:g}m_{radius_m / 1000:g}km"


# ============================================================
# THE GRID
# ============================================================

def worldcover_tiles(bounds):
    """The WorldCover tiles over ``bounds`` (lon0, lat0, lon1, lat1)."""
    lon0, lat0, lon1, lat1 = bounds
    tiles = []
    for lat in range(int(math.floor(lat0 / 3) * 3), int(math.floor(lat1 / 3) * 3) + 1, 3):
        for lon in range(int(math.floor(lon0 / 3) * 3), int(math.floor(lon1 / 3) * 3) + 1, 3):
            tiles.append(f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
                         f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}")
    return tiles


def download_worldcover(bounds, cache_dir, *, session=None, timeout=600):
    """The WorldCover tiles over ``bounds``, downloaded once into ``cache_dir``."""
    import requests

    session = session or requests.Session()
    cache_dir = pathlib.Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for tile in worldcover_tiles(bounds):
        url = WORLDCOVER_URL.format(tile=tile)
        path = cache_dir / url.rsplit("/", 1)[1]
        if not path.exists():
            info(f"Downloading ESA WorldCover {tile}...")
            partial = path.with_suffix(".tif.part")
            with session.get(url, stream=True, timeout=timeout) as response:
                if response.status_code == 404:  # all sea
                    continue
                response.raise_for_status()
                with open(partial, "wb") as fh:
                    for chunk in response.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
            partial.rename(path)
        paths.append(path)
    return paths


@dataclass
class VisibilityGrid:
    """Ground, surface and observer cells on one grid, in a metric CRS."""
    ground: np.ndarray      # float32, m
    surface: np.ndarray     # float32, m
    observer: np.ndarray    # uint8: WATER, COVERED or OPEN
    transform: object       # affine.Affine, north up
    crs: object
    resolution: float

    def pixel(self, x, y):
        """Fractional (column, row) of map coordinates, cell centres on integers."""
        col = (np.asarray(x) - self.transform.c) / self.resolution - 0.5
        row = (self.transform.f - np.asarray(y)) / self.resolution - 0.5
        return col, row


def _reproject_into(paths, shape, transform, crs, resampling, dtype, nodata):
    import rasterio
    from rasterio.warp import reproject

    out = np.full(shape, nodata, dtype=dtype)
    for path in paths:
        with rasterio.open(path) as src:
            part = np.full(shape, nodata, dtype=dtype)
            reproject(rasterio.band(src, 1), part, dst_transform=transform, dst_crs=crs,
                      resampling=resampling, dst_nodata=nodata,
                      src_nodata=src.nodata if src.nodata is not None else None)
            fill = (part != nodata) if not np.isnan(nodata) else np.isfinite(part)
            out[fill] = part[fill]
    return out


#: Height of WorldCover's cover above the ground, where the surface lacks it.
COVER_HEIGHTS_M = {10: 3.0, 50: 6.0}


def build_visibility_grid(area, crs, *, radius_m, glo30_dir, worldcover_dir,
                          resolution_m=30.0, dem=None, dsm=None,
                          cover_heights_m=COVER_HEIGHTS_M):
    """
    The ``VisibilityGrid`` over ``area`` (a shapely geometry in ``crs``) and
    ``radius_m`` around: GLO-30 for ground and surface, the run's ``dem``
    and ``dsm`` (raster paths) where they reach, averaged onto the grid,
    and WorldCover for the water and, where the surface lacks it, the
    cover (``cover_heights_m`` by class).
    """
    from affine import Affine
    from rasterio.enums import Resampling

    from .pipelines.dem_terrain import download_copernicus_tiles

    x0, y0, x1, y1 = shapely.buffer(area, radius_m + 2 * resolution_m).bounds
    x0 = math.floor(x0 / resolution_m) * resolution_m
    y1 = math.ceil(y1 / resolution_m) * resolution_m
    width = int(math.ceil((x1 - x0) / resolution_m))
    height = int(math.ceil((y1 - y0) / resolution_m))
    transform = Affine(resolution_m, 0.0, x0, 0.0, -resolution_m, y1)
    shape = (height, width)
    bounds_4326 = tuple(gpd.GeoSeries([shapely.box(x0, y1 - height * resolution_m,
                                                   x0 + width * resolution_m, y1)],
                                      crs=crs).to_crs(4326).total_bounds)

    tiles = download_copernicus_tiles(bounds_4326, glo30_dir)
    glo30 = _reproject_into(tiles, shape, transform, crs, Resampling.bilinear,
                            np.float32, np.nan)
    ground = glo30.copy()
    surface = glo30.copy()
    for path, target in ((dem, ground), (dsm, surface)):
        if path is not None:
            own = _reproject_into([path], shape, transform, crs, Resampling.average,
                                  np.float32, np.nan)
            target[np.isfinite(own)] = own[np.isfinite(own)]
    if dsm is None:
        surface = np.where(np.isfinite(surface), np.maximum(surface, ground), ground)

    cover_paths = download_worldcover(bounds_4326, worldcover_dir)
    cover = _reproject_into(cover_paths, shape, transform, crs, Resampling.mode, np.uint8, 0)

    observer = np.full(shape, OPEN, dtype=np.uint8)
    water = np.isin(cover, WATER_CLASSES) | ~np.isfinite(ground)
    observer[water] = WATER
    ground = np.where(np.isfinite(ground), ground, 0.0).astype(np.float32)
    surface = np.where(np.isfinite(surface), surface, ground).astype(np.float32)
    for cls, height_m in cover_heights_m.items():
        where = cover == cls
        surface[where] = np.maximum(surface[where], ground[where] + height_m)
    return VisibilityGrid(ground, surface, observer, transform, crs, float(resolution_m))


# ============================================================
# THE VIEWSHED
# ============================================================

@cuda.jit(cache=True)
def _viewshed_kernel(ground, surface, observer, cols, rows, base, heights, radius_steps,
                     n_rays, n_steps, eye, curvature, step_m, t0, out_seen, out_land):
    """One block per point, its threads over the rays; shares summed in shared memory."""
    t = t0 + cuda.blockIdx.x
    if t >= cols.shape[0]:
        return
    n_h = heights.shape[0]
    n_r = radius_steps.shape[0]
    seen_s = cuda.shared.array((_MAX_HEIGHTS, _MAX_RADII), float64)
    land_s = cuda.shared.array(_MAX_RADII, float64)
    tid = cuda.threadIdx.x
    if tid < _MAX_RADII:
        land_s[tid] = 0.0
        for h in range(_MAX_HEIGHTS):
            seen_s[h, tid] = 0.0
    cuda.syncthreads()

    seen = cuda.local.array((_MAX_HEIGHTS, _MAX_RADII), float64)
    land = cuda.local.array(_MAX_RADII, float64)
    slope = cuda.local.array(_MAX_HEIGHTS, float32)
    for r in range(n_r):
        land[r] = 0.0
        for h in range(n_h):
            seen[h, r] = 0.0
    n_rows, n_cols = ground.shape
    c0 = cols[t]
    r0 = rows[t]
    z0 = base[t]
    for ray in range(tid, n_rays, cuda.blockDim.x):
        theta = 2.0 * math.pi * ray / n_rays
        dc = math.cos(theta)
        dr = -math.sin(theta)
        for h in range(n_h):
            slope[h] = -1e30
        b = 0
        for k in range(1, n_steps + 1):
            i = int(math.floor(r0 + k * dr + 0.5))
            j = int(math.floor(c0 + k * dc + 0.5))
            if i < 0 or i >= n_rows or j < 0 or j >= n_cols:
                break
            while b < n_r - 1 and k > radius_steps[b]:
                b += 1
            if k > radius_steps[n_r - 1]:
                break
            d = k * step_m
            drop = curvature * d * d
            cls = observer[i, j]
            if cls != 0:
                land[b] += d
            z_eye = ground[i, j] + eye - drop
            z_top = surface[i, j] - drop
            for h in range(n_h):
                rise = z0 + heights[h]
                if cls == 2 and (z_eye - rise) >= slope[h] * d:
                    seen[h, b] += d
                s = (z_top - rise) / d
                if s > slope[h]:
                    slope[h] = s
    for r in range(n_r):
        cuda.atomic.add(land_s, r, land[r])
        for h in range(n_h):
            cuda.atomic.add(seen_s, (h, r), seen[h, r])
    cuda.syncthreads()
    if tid < n_r:
        out_land[t, tid] = land_s[tid]
        for h in range(n_h):
            out_seen[t, h, tid] = seen_s[h, tid]


@njit(parallel=True, cache=True)
def _viewshed_cpu(ground, surface, observer, cols, rows, base, heights, radius_steps,
                  n_rays, n_steps, eye, curvature, step_m, out_seen, out_land):
    """The kernel's twin on the CPU, a point per thread."""
    n_h = heights.shape[0]
    n_r = radius_steps.shape[0]
    n_rows, n_cols = ground.shape
    for t in prange(cols.shape[0]):
        slope = np.empty(n_h, dtype=np.float32)
        for ray in range(n_rays):
            theta = 2.0 * math.pi * ray / n_rays
            dc = math.cos(theta)
            dr = -math.sin(theta)
            slope[:] = -1e30
            b = 0
            for k in range(1, n_steps + 1):
                i = int(math.floor(rows[t] + k * dr + 0.5))
                j = int(math.floor(cols[t] + k * dc + 0.5))
                if i < 0 or i >= n_rows or j < 0 or j >= n_cols:
                    break
                while b < n_r - 1 and k > radius_steps[b]:
                    b += 1
                if k > radius_steps[n_r - 1]:
                    break
                d = k * step_m
                drop = curvature * d * d
                cls = observer[i, j]
                if cls != 0:
                    out_land[t, b] += d
                z_eye = ground[i, j] + eye - drop
                z_top = surface[i, j] - drop
                for h in range(n_h):
                    rise = base[t] + heights[h]
                    if cls == 2 and (z_eye - rise) >= slope[h] * d:
                        out_seen[t, h, b] += d
                    s = (z_top - rise) / d
                    if s > slope[h]:
                        slope[h] = s


def visible_share(grid, points, heights=PV_HEIGHTS_M + WIND_HEIGHTS_M,
                  radii_m=DEFAULT_RADII_M, *, observer_height_m=2.0, gpu=None):
    """
    The share (%) of the land within each of ``radii_m`` of each of
    ``points`` (an ``(n, 2)`` array of map coordinates in the grid's CRS)
    from which a structure of each of ``heights`` above the ground there
    is seen: an array ``(n, len(heights), len(radii_m))``; NaN where the
    point is off the grid or no land lies within a radius.
    """
    heights = np.asarray(heights, dtype=np.float32)
    radii = np.sort(np.asarray(radii_m, dtype=float))
    if len(heights) > _MAX_HEIGHTS or len(radii) > _MAX_RADII:
        raise ValueError(f"at most {_MAX_HEIGHTS} heights and {_MAX_RADII} radii")
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    step = grid.resolution
    radius_steps = np.floor(radii / step).astype(np.int32)
    n_steps = int(radius_steps[-1])
    n_rays = int(math.ceil(2.0 * math.pi * radii[-1] / step))
    col, row = grid.pixel(points[:, 0], points[:, 1])
    with np.errstate(invalid="ignore"):
        inside = np.isfinite(col) & np.isfinite(row) & (col >= 0) & (row >= 0) & \
            (col <= grid.ground.shape[1] - 1) & (row <= grid.ground.shape[0] - 1)
    result = np.full((len(points), len(heights), len(radii)), np.nan)
    col, row = col[inside], row[inside]
    ic = np.round(col).astype(int)
    ir = np.round(row).astype(int)
    base = grid.ground[ir, ic].astype(np.float32)
    cols = col.astype(np.float32)
    rows = row.astype(np.float32)
    curvature = np.float32((1.0 - REFRACTION) / (2.0 * EARTH_RADIUS_M))
    n = len(cols)
    seen = np.zeros((n, len(heights), len(radii)), dtype=np.float64)
    land = np.zeros((n, len(radii)), dtype=np.float64)
    if gpu is None:
        gpu = cuda.is_available()
    args = (np.float32(observer_height_m), curvature, np.float32(step))
    if n and gpu:
        d_ground = cuda.to_device(grid.ground)
        d_surface = cuda.to_device(grid.surface)
        d_observer = cuda.to_device(grid.observer)
        d_cols, d_rows, d_base = (cuda.to_device(a) for a in (cols, rows, base))
        d_heights = cuda.to_device(heights)
        d_steps = cuda.to_device(radius_steps)
        d_seen = cuda.to_device(seen)
        d_land = cuda.to_device(land)
        for t0 in range(0, n, _TARGETS_PER_LAUNCH):
            blocks = min(_TARGETS_PER_LAUNCH, n - t0)
            _viewshed_kernel[blocks, _THREADS](
                d_ground, d_surface, d_observer, d_cols, d_rows, d_base, d_heights, d_steps,
                n_rays, n_steps, *args, t0, d_seen, d_land)
            cuda.synchronize()
        seen = d_seen.copy_to_host()
        land = d_land.copy_to_host()
    elif n:
        _viewshed_cpu(grid.ground, grid.surface, grid.observer, cols, rows, base, heights,
                      radius_steps, n_rays, n_steps, *args, seen, land)
    seen = np.cumsum(seen, axis=2)
    land = np.cumsum(land, axis=1)[:, None, :]
    with np.errstate(invalid="ignore", divide="ignore"):
        result[inside] = np.where(land > 0, 100.0 * seen / land, np.nan)
    return result


# ============================================================
# POINTS, PARCELS AND MAPS
# ============================================================

def point_xy(points):
    """``(n, 2)`` coordinates of shapely points, NaN for an empty or missing one."""
    points = np.asarray(points, dtype=object)
    out = np.full((len(points), 2), np.nan)
    ok = ~shapely.is_missing(points)
    ok[ok] = ~shapely.is_empty(points[ok])
    if ok.any():
        out[ok] = shapely.get_coordinates(points[ok])
    return out


def grid_points(area, spacing_m=100.0):
    """The centres of a ``spacing_m`` grid inside ``area`` (a shapely polygon)."""
    x0, y0, x1, y1 = area.bounds
    xs = np.arange(math.floor(x0 / spacing_m) * spacing_m + spacing_m / 2, x1, spacing_m)
    ys = np.arange(math.floor(y0 / spacing_m) * spacing_m + spacing_m / 2, y1, spacing_m)
    xx, yy = np.meshgrid(xs, ys)
    xx, yy = xx.ravel(), yy.ravel()
    shapely.prepare(area)
    keep = shapely.contains_xy(area, xx, yy)
    return np.column_stack([xx[keep], yy[keep]])


def parcel_points(parcels, spacing_m=100.0):
    """
    The points a parcel is seen from: its representative point and the
    ``spacing_m`` grid's centres inside it. ``(points, owner)``, ``owner``
    the parcel's row for each point.
    """
    geoms = parcels.geometry.values
    rep = point_xy(shapely.point_on_surface(geoms))
    owners = [np.arange(len(geoms))]
    points = [rep]
    grid = None
    if len(geoms):
        x0, y0, x1, y1 = shapely.total_bounds(geoms)
        grid = grid_points(shapely.box(x0, y0, x1, y1), spacing_m)
    if grid is not None and len(grid):
        tree = shapely.STRtree(geoms)
        hit_point, hit_parcel = tree.query(shapely.points(grid), predicate="within")
        points.append(grid[hit_point])
        owners.append(hit_parcel)
    return np.concatenate(points), np.concatenate(owners)


def parcel_visibility(parcels, grid, *, id_column, heights=PV_HEIGHTS_M + WIND_HEIGHTS_M,
                      radii_m=DEFAULT_RADII_M, spacing_m=100.0, **options):
    """
    Each parcel's visibility: the share of the land within each radius
    from which a structure of each height on it is seen, the largest over
    its points (``parcel_points``) - the plant is seen where its most
    exposed part is. A frame indexed by ``id_column``, a ``column(h, r)``
    each.
    """
    points, owner = parcel_points(parcels.to_crs(grid.crs), spacing_m)
    share = visible_share(grid, points, heights, radii_m, **options)
    columns = [column(h, r) for h in heights for r in sorted(radii_m)]
    frame = pd.DataFrame(share.reshape(len(points), -1), columns=columns)
    frame["_owner"] = owner
    best = frame.groupby("_owner").max()
    best.index = parcels[id_column].to_numpy()[best.index.to_numpy()]
    best.index.name = id_column
    return best


def _columns(frame):
    """``{radius_m: [(height_m, column), ...]}`` of the ``column(h, r)`` in ``frame``."""
    import re

    out = {}
    for name in frame.columns:
        match = re.fullmatch(r"visible_pct_([\d.]+)m_([\d.]+)km", str(name))
        if match:
            out.setdefault(float(match.group(2)) * 1000.0, []).append(
                (float(match.group(1)), name))
    return {r: sorted(v) for r, v in sorted(out.items())}


def scenario_visibility(table, visibility, *, id_column, max_height_m=20.0):
    """
    ``visible_pct_{r}km`` of each scenario of ``table`` (``height_m``, its
    structure's top): its parcel's share in ``visibility`` at that height,
    interpolated between the heights up to ``max_height_m`` (the PV's) and
    held at their ends.
    """
    out = pd.DataFrame(index=table.index)
    for radius, pairs in _columns(visibility).items():
        pairs = [(h, name) for h, name in pairs if h <= max_height_m]
        if not pairs:
            continue
        heights = [h for h, _ in pairs]
        values = np.full(len(table), np.nan)
        for i, (parcel_id, height) in enumerate(zip(table[id_column], table["height_m"])):
            if parcel_id in visibility.index and np.isfinite(height):
                row = visibility.loc[parcel_id]
                values[i] = np.interp(height, heights, [row[name] for _, name in pairs])
        out[f"visible_pct_{radius / 1000:g}km"] = values
    return out


def write_visibility_raster(path, grid_crs, points, share, spacing_m, heights, radii_m):
    """
    The shares at the grid points (``grid_points``) as a GeoTIFF of
    ``spacing_m`` cells, a band per height and radius (``column``).
    """
    import rasterio
    from affine import Affine

    x0 = points[:, 0].min() - spacing_m / 2
    y1 = points[:, 1].max() + spacing_m / 2
    width = int(round((points[:, 0].max() + spacing_m / 2 - x0) / spacing_m))
    height = int(round((y1 - points[:, 1].min() + spacing_m / 2) / spacing_m))
    cols = np.round((points[:, 0] - x0) / spacing_m - 0.5).astype(int)
    rows = np.round((y1 - points[:, 1]) / spacing_m - 0.5).astype(int)
    names = [column(h, r) for h in heights for r in sorted(radii_m)]
    data = np.full((len(names), height, width), np.nan, dtype=np.float32)
    flat = share.reshape(len(points), -1)
    for b in range(len(names)):
        data[b, rows, cols] = flat[:, b]
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height,
                       count=len(names), dtype="float32", crs=grid_crs, nodata=np.nan,
                       transform=Affine(spacing_m, 0, x0, 0, -spacing_m, y1),
                       compress="deflate") as dst:
        dst.write(data)
        for b, name in enumerate(names, start=1):
            dst.set_band_description(b, name)
    return path


def visibility_map(area, grid, path, *, spacing_m=100.0, heights=PV_HEIGHTS_M + WIND_HEIGHTS_M,
                   radii_m=DEFAULT_RADII_M, **options):
    """The shares on a ``spacing_m`` grid over ``area``, written to ``path``."""
    points = grid_points(area, spacing_m)
    if not len(points):
        warning("No point of the visibility map falls inside the area")
        return None
    share = visible_share(grid, points, heights, radii_m, **options)
    return write_visibility_raster(path, grid.crs, points, share, spacing_m, heights, radii_m)
