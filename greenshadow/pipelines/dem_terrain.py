# -*- coding: utf-8 -*-
"""
The terrain stage of a pipeline without LiDAR: a bare elevation model, as
both the DSM and the DEM - from contour lines where a region has them
(``contours_to_dem``), the Copernicus DEM GLO-30 elsewhere.

GLO-30 (Copernicus DEM, 30 m, ESA/Airbus, free licence) is read from the AWS
open data bucket, one Cloud-Optimised GeoTIFF per 1° tile, cached locally,
then warped (cubic) to the pipeline's CRS and resolution over the AOI and its
buffer. Below its 30 m it adds no detail; the finer grid only lets the parcel
planner lay rows and tables on parcels of a hectare or two. It is a surface
model of the TanDEM-X years (2011-2015): trees and buildings blur into it
and cannot be taken out, so the base pipeline runs without vegetation, crop
rows, elevated shadows or roofs (``pipelines/base.py``).

Contours (a DXF, GeoPackage or shapefile of lines carrying their height as
Z or in an attribute) are interpolated linearly on the triangulation of
their vertices: a bare-earth model, finer than GLO-30 where the interval is
close, with the flat terraces between equal contours that interpolation
leaves. Outside them GLO-30 fills in.
"""

from __future__ import annotations

import math
import os
import pathlib

import numpy as np

from ..logging_utils import indent, info, success, warning
from .base import TerrainModels

COPERNICUS_DEM_URL = ("https://copernicus-dem-30m.s3.amazonaws.com/"
                      "Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM/"
                      "Copernicus_DSM_COG_10_{lat}_00_{lon}_00_DEM.tif")

NODATA = -9999.0


def dem_terrain_models(path) -> TerrainModels:
    """The rasters of the stage, at ``path(name)``: one DEM, standing in for the DSM."""
    dem = path("dem.tif")
    return TerrainModels(dsm=dem, dem=dem, dsm_slope=path("dem_slope.tif"),
                         dsm_aspect=path("dem_aspect.tif"), dem_slope=path("dem_slope.tif"),
                         dem_aspect=path("dem_aspect.tif"), svf=path("svf.tif"))


def copernicus_tile_urls(bounds):
    """The GLO-30 tiles over ``bounds`` (lon0, lat0, lon1, lat1, EPSG:4326)."""
    lon0, lat0, lon1, lat1 = bounds
    urls = []
    for lat in range(math.floor(lat0), math.floor(lat1) + 1):
        for lon in range(math.floor(lon0), math.floor(lon1) + 1):
            urls.append(COPERNICUS_DEM_URL.format(
                lat=f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}",
                lon=f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"))
    return urls


def download_copernicus_tiles(bounds, cache_dir, *, session=None, timeout=300):
    """
    The local paths of the GLO-30 tiles over ``bounds``, downloaded once into
    ``cache_dir``. Tiles over the sea do not exist and are skipped.
    """
    import requests

    session = session or requests.Session()
    cache_dir = pathlib.Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for url in copernicus_tile_urls(bounds):
        path = cache_dir / url.rsplit("/", 1)[1]
        if not path.exists():
            response = session.get(url, timeout=timeout, stream=True)
            if response.status_code in (403, 404):      # sea: no tile
                continue
            response.raise_for_status()
            part = path.with_suffix(".tif.part")
            with open(part, "wb") as fh:
                for chunk in response.iter_content(1 << 20):
                    fh.write(chunk)
            os.replace(part, path)
        paths.append(str(path))
    return paths


def warp_dem(tile_paths, area, out_path, *, epsg, resolution, buffer_m=0.0):
    """
    The tiles mosaicked and warped (cubic) onto a ``resolution`` grid in
    EPSG ``epsg`` over ``area`` (a polygon in that CRS) and ``buffer_m``
    around it, aligned to multiples of the resolution; written to ``out_path``.
    """
    from osgeo import gdal

    x0, y0, x1, y1 = area.buffer(buffer_m).bounds
    x0, y0 = math.floor(x0 / resolution) * resolution, math.floor(y0 / resolution) * resolution
    x1, y1 = math.ceil(x1 / resolution) * resolution, math.ceil(y1 / resolution) * resolution
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    options = gdal.WarpOptions(
        dstSRS=f"EPSG:{epsg}", outputBounds=(x0, y0, x1, y1), xRes=resolution,
        yRes=resolution, resampleAlg="cubic", dstNodata=NODATA, outputType=gdal.GDT_Float32,
        creationOptions=["COMPRESS=DEFLATE", "TILED=YES", "BIGTIFF=IF_SAFER"], multithread=True)
    gdal.Warp(str(out_path), [str(p) for p in tile_paths], options=options)
    return str(out_path)


def write_slope_aspect(dem_path, slope_path, aspect_path):
    """Slope and aspect (radians, aspect 0 = North, clockwise), as the LiDAR terrain's."""
    import rasterio

    from ..dsm_dem_estimation import _compute_slope_aspect

    with rasterio.open(dem_path) as src:
        dem = src.read(1).astype(np.float32)
        profile = src.profile
        nodata = src.nodata if src.nodata is not None else NODATA
        pixel = abs(src.transform.a)
    slope = np.full_like(dem, nodata)
    aspect = np.full_like(dem, nodata)
    _compute_slope_aspect(dem, slope, aspect, np.float32(nodata), pixel)
    profile.update(dtype="float32", nodata=nodata)
    for path, values in ((slope_path, slope), (aspect_path, aspect)):
        with rasterio.open(path, "w", **profile) as dst:
            dst.write(values, 1)


#: Attribute names a contour's height may be in, when its geometry has no Z.
ELEVATION_FIELDS = ("elevation", "elev", "height", "z", "quota", "altitude", "text")


def read_contours(path, *, crs, elevation_field=None, layer=None):
    """
    Contour lines with their height in ``elevation`` (from ``elevation_field``,
    the first of ``ELEVATION_FIELDS`` that holds numbers, or the geometry's Z),
    in ``crs``. A file without a CRS (a DXF) is taken to be in ``crs``.
    """
    import geopandas as gpd
    import pandas as pd
    import shapely

    lines = gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
    lines = lines[lines.geometry.notna() & ~lines.geometry.is_empty]
    lines = lines[lines.geometry.geom_type.isin(["LineString", "MultiLineString", "Polygon",
                                                  "MultiPolygon"])]
    lines = lines.set_crs(crs) if lines.crs is None else lines.to_crs(crs)
    columns = {c.lower(): c for c in lines.columns if c != "geometry"}
    candidates = [elevation_field] if elevation_field else \
        [columns[f] for f in ELEVATION_FIELDS if f in columns]
    elevation = None
    for column in candidates:
        values = pd.to_numeric(lines[column], errors="coerce")
        if values.notna().mean() > 0.9:
            elevation = values
            break
    if elevation is None:
        coords = [shapely.get_coordinates(g, include_z=True) for g in lines.geometry]
        elevation = pd.Series([float(np.nanmedian(c[:, 2])) if len(c) and c.shape[1] == 3
                               else np.nan for c in coords], index=lines.index)
    if elevation.isna().all():
        raise ValueError(f"{path}: no height on the contours (no Z, no {ELEVATION_FIELDS})")
    geometry = lines.geometry.to_numpy()
    polygons = lines.geometry.geom_type.str.contains("Polygon").to_numpy()
    geometry[polygons] = shapely.boundary(geometry[polygons])   # closed contours as rings
    out = gpd.GeoDataFrame({"elevation": elevation.to_numpy()},
                           geometry=shapely.force_2d(geometry), crs=crs)
    return out[out["elevation"].notna()].reset_index(drop=True)


def contours_to_dem(contours, grid_path, out_path, *, max_vertex_spacing=None,
                    max_disagreement_m=100.0):
    """
    The ``contours`` (``read_contours``) interpolated linearly on the
    triangulation of their vertices onto the grid of ``grid_path`` (a GLO-30
    warp), whose values fill the cells outside the contours' hull; written to
    ``out_path``. Returns the share of the cells the contours gave.

    A contour whose median height differs from GLO-30 under it by more than
    ``max_disagreement_m`` is mislabelled (a 0 left on an inland line, a
    3,000 m line on a 2,100 m summit) and dropped; ``None`` keeps them all.
    """
    import rasterio
    import shapely
    from scipy.interpolate import LinearNDInterpolator

    with rasterio.open(grid_path) as src:
        fill = src.read(1).astype(np.float32)
        profile = src.profile
        transform = src.transform
        bounds = src.bounds
    spacing = max_vertex_spacing or 2 * abs(transform.a)
    window = shapely.box(*bounds).buffer(10 * spacing)
    lines = contours[contours.intersects(window)]
    if not len(lines):
        raise ValueError("no contour over the area")
    rows, cols = fill.shape
    xs, ys, zs = [], [], []
    dropped = 0
    for geom, z in zip(shapely.segmentize(lines.geometry.intersection(window).to_numpy(),
                                          spacing), lines["elevation"].to_numpy()):
        xy = shapely.get_coordinates(geom)
        if max_disagreement_m is not None and len(xy):
            r, c = rasterio.transform.rowcol(transform, xy[:, 0], xy[:, 1])
            r, c = np.asarray(r), np.asarray(c)
            inside = (r >= 0) & (r < rows) & (c >= 0) & (c < cols)
            under = fill[r[inside], c[inside]]
            under = under[np.isfinite(under) & (under != profile.get("nodata"))]
            if len(under) and abs(z - np.median(under)) > max_disagreement_m:
                dropped += 1
                continue
        xs.append(xy[:, 0])
        ys.append(xy[:, 1])
        zs.append(np.full(len(xy), z))
    if dropped:
        warning(f"{dropped} of {len(lines)} contours dropped: more than "
                f"{max_disagreement_m:g} m from GLO-30 under them")
    if not xs:
        raise ValueError("no contour over the area agrees with GLO-30")
    points = np.column_stack([np.concatenate(xs), np.concatenate(ys)])
    points, unique = np.unique(points, axis=0, return_index=True)
    heights = np.concatenate(zs)[unique]
    cx = transform.c + (np.arange(cols) + 0.5) * transform.a
    cy = transform.f + (np.arange(rows) + 0.5) * transform.e
    interpolate = LinearNDInterpolator(points, heights)
    dem = np.empty_like(fill)
    for r0 in range(0, rows, 512):           # by bands: the query grid can be large
        gx, gy = np.meshgrid(cx, cy[r0:r0 + 512])
        dem[r0:r0 + 512] = interpolate(gx, gy)
    given = np.isfinite(dem)
    dem = np.where(given, dem, fill).astype(np.float32)
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(dem, 1)
    return float(given.mean())


def dem_source(dem_path):
    """
    What a DEM of ``build_dem_terrain`` was made of: ``"glo30"``,
    ``"contours"``, or None when there is none. Its ``DEM_SOURCE`` tag says;
    one written before the tag was made of contours when the GLO-30 warp it
    was filled from (``dem_glo30.tif``) is next to it.
    """
    import rasterio

    if not os.path.exists(dem_path):
        return None
    with rasterio.open(dem_path) as src:
        tag = src.tags().get("DEM_SOURCE")
    if tag:
        return tag
    beside = os.path.join(os.path.dirname(dem_path), "dem_glo30.tif")
    return "contours" if os.path.exists(beside) else "glo30"


def _tag_source(dem_path, source):
    import rasterio

    with rasterio.open(dem_path, "r+") as dst:
        dst.update_tags(DEM_SOURCE=source)


def build_dem_terrain(t: TerrainModels, area, *, epsg, resolution, aoi_buffer_m, cache_dir,
                      contours=None, rebuild=False, session=None) -> TerrainModels:
    """
    The DEM of ``t`` over ``area`` (a polygon in EPSG ``epsg``) and
    ``aoi_buffer_m`` around it, at ``resolution`` metres, with its slope and
    aspect: the Copernicus GLO-30, or the ``contours`` (``read_contours``)
    where they are, GLO-30 filling in. Reused when on disk unless ``rebuild``
    (``dem_source`` tells a caller whether the one on disk is of the source
    it asks for).
    """
    import geopandas as gpd

    if os.path.exists(t.dem) and not rebuild:
        info(f"Using existing DEM ({dem_source(t.dem)}): {t.dem}")
        return t
    glo30 = t.dem if contours is None else \
        os.path.join(os.path.dirname(t.dem), "dem_glo30.tif")
    with indent("Copernicus DEM GLO-30"):
        bounds = gpd.GeoSeries([area.buffer(aoi_buffer_m)], crs=epsg).to_crs(4326).total_bounds
        tiles = download_copernicus_tiles(bounds, cache_dir, session=session)
        if not tiles:
            raise FileNotFoundError(f"no Copernicus DEM tile over {bounds}")
        info(f"{len(tiles)} GLO-30 tiles in {cache_dir}")
        warp_dem(tiles, area, glo30, epsg=epsg, resolution=resolution, buffer_m=aoi_buffer_m)
    if contours is not None:
        with indent("DEM from the contours"):
            share = contours_to_dem(contours, glo30, t.dem)
            info(f"the contours give {share:.0%} of the cells; GLO-30 the rest")
    elif resolution < 30:
        warning(f"GLO-30 resampled to {resolution:g} m: no detail below 30 m")
    _tag_source(t.dem, "glo30" if contours is None else "contours")
    write_slope_aspect(t.dem, t.dem_slope, t.dem_aspect)
    success(f"DEM generated: {t.dem}")
    return t
