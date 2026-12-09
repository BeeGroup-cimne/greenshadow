# -*- coding: utf-8 -*-
"""
Satellite data processing for vegetation indices and surface temperature.

This module provides functions to:
- Calculate the Normalized Difference Vegetation Index (NDVI) from Sentinel-2 L2A
- Read the Land Surface Temperature (LST) from the Landsat 8/9 Collection 2
  Level-2 surface-temperature product (band 10, ``lwir11``)
- Put both on one grid as an ``xarray.Dataset``
- Query the scenes via the Planetary Computer STAC catalogue

Requirements:
    pip install greenshadow[satellite]

Described in docs/data_sources.md, section 6.
"""

import warnings

import dask
import numpy as np
import xarray as xr
import planetary_computer
import pystac_client
import odc.stac
import rioxarray  # noqa: F401  (registers the .rio accessor)
from rasterio.errors import NotGeoreferencedWarning
from shapely import wkt as shapely_wkt
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from typing import List, Union, Optional, Tuple, Dict, Sequence

from .logging_utils import info, warning, section, subsection

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"

# Sentinel-2 L2A Scene Classification classes kept as clear observations:
# 4 vegetation, 5 bare soil, 6 water, 7 unclassified, 11 snow.
S2_CLEAR_SCL = (4, 5, 6, 7, 11)
# From processing baseline 04.00 (2022-01-25) on, L2A DNs carry a +1000 offset.
S2_OFFSET_BASELINE = 4.0
S2_BOA_OFFSET = -1000

# Landsat Collection 2 Level-2 surface temperature (ST_B10): K = DN * scale + offset
LANDSAT_ST_SCALE = 0.00341802
LANDSAT_ST_OFFSET = 149.0
# Spatial dask chunks of the loads: the per-pixel median streams tile by tile
# instead of materialising the whole time stack of a municipality.
LOAD_CHUNKS = {"x": 2048, "y": 2048}

# QA_PIXEL bits that make an observation unusable: fill, dilated cloud, cirrus,
# cloud, cloud shadow.
LANDSAT_QA_BAD_BITS = (0, 1, 2, 3, 4)


def _to_geometry(polygon: Union[str, dict, BaseGeometry]) -> BaseGeometry:
    if isinstance(polygon, str):
        return shapely_wkt.loads(polygon)
    if isinstance(polygon, dict):
        return shape(polygon)
    return polygon


_RIO_CONFIGURED = False


def _configure_rio():
    """GDAL settings for remote COGs: no directory listing on open, and HTTP
    timeouts/retries so a dead connection is retried instead of hanging."""
    global _RIO_CONFIGURED
    if not _RIO_CONFIGURED:
        odc.stac.configure_rio(cloud_defaults=True, GDAL_HTTP_TIMEOUT=60,
                               GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=2)
        _RIO_CONFIGURED = True


def _compute(*objs):
    """dask.compute without rasterio's NotGeoreferencedWarning, which
    odc-loader's in-memory reproject raises although the output is georeferenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        return dask.compute(*objs)


def _catalog():
    _configure_rio()
    return pystac_client.Client.open(PC_STAC, modifier=planetary_computer.sign_inplace)


def _clip(da: xr.DataArray, geom: BaseGeometry, crs) -> xr.DataArray:
    # NaN outside the polygon: the source band's _FillValue (0 for Landsat ST)
    # must not travel through the float conversion into the clip.
    da = da.copy()
    da.attrs = {}
    da.encoding = {}
    da = da.rio.write_crs(crs).rio.write_nodata(np.nan, encoded=False)
    return da.rio.clip([mapping(geom)], crs="EPSG:4326", drop=True, all_touched=True)


def _composite(da: xr.DataArray, valid: xr.DataArray, composition: str,
               items) -> Tuple[xr.DataArray, int]:
    """Median of the clear observations, or the single time step with the most
    clear pixels over the area (ties broken by the lower scene cloud cover).
    Returns the composite and the number of time steps it draws from."""
    if composition == "median":
        if da.chunks is not None:
            da = da.chunk({"time": -1})
        # One dask pass for both, so the scenes are read once.
        med, used = _compute(da.median(dim="time", skipna=True),
                             valid.any(dim=["x", "y"]))
        return med, int(used.sum())
    if composition == "best_scene":
        # Time steps are solar days in ascending order, NOT the STAC item order.
        cloud_by_day = {}
        for it in items:
            day = np.datetime64(it.datetime.date(), "D")
            cc = float(it.properties.get("eo:cloud_cover", 100.0))
            cloud_by_day[day] = min(cc, cloud_by_day.get(day, 100.0))
        clouds = np.array([cloud_by_day.get(np.datetime64(t, "D"), 100.0)
                           for t in da.time.values])
        n_clear, = _compute(valid.sum(dim=["x", "y"]))
        n_clear = np.asarray(n_clear).astype(float)
        best = int(np.lexsort((clouds, -n_clear))[0])
        return da.isel(time=best), 1
    raise ValueError("composition must be 'median' or 'best_scene'")


# ============================================================
# NDVI FUNCTIONS
# ============================================================


def get_ndvi(
    polygon: Union[str, dict, BaseGeometry],
    start_date: str = "2024-06-01",
    end_date: str = "2024-09-30",
    max_cloud_cover: int = 20,
    composition: str = "median",
    l2a_offset: Optional[int] = None,
    resolution: float = 10,
    crs: str = "utm",
    output_geotiff: Optional[str] = None,
) -> xr.DataArray:
    """
    Calculate NDVI from Sentinel-2 L2A data (10 m resolution).

    Args:
        polygon: Area of interest as WKT string, GeoJSON dict, or Shapely geometry (EPSG:4326)
        start_date: Start date for imagery search (YYYY-MM-DD)
        end_date: End date for imagery search (YYYY-MM-DD)
        max_cloud_cover: Maximum scene cloud cover percentage (0-100)
        composition: 'median' (per-pixel median of the clear observations) or
            'best_scene' (the date with the most clear pixels over the area)
        l2a_offset: DN to reflectance offset. None (default) applies it per scene
            from its processing baseline (-1000 from baseline 04.00, 0 before);
            an integer forces it for every scene.
        resolution: Output pixel size, in units of ``crs``
        crs: Output CRS ('utm' picks the UTM zone of the area, or e.g. 'EPSG:25831')
        output_geotiff: Optional path to save output as GeoTIFF

    Returns:
        xarray.DataArray named 'NDVI' (-1 to 1, NaN where no clear observation),
        clipped to the polygon, with the CRS written and attrs ``n_scenes``,
        ``scene_ids``, ``start_date``, ``end_date``.

    Raises:
        ValueError: If no scenes found with the given criteria

    Example:
        >>> from shapely.geometry import Polygon
        >>> aoi = Polygon([(2.15, 41.38), (2.16, 41.38), (2.16, 41.39), (2.15, 41.39)])
        >>> ndvi = get_ndvi(aoi, start_date="2024-06-01", end_date="2024-08-31")
        >>> print(f"Mean NDVI: {float(ndvi.mean()):.3f}")
    """
    section("NDVI Calculation")

    geom = _to_geometry(polygon)
    bbox = geom.bounds
    subsection(f"Area bounds: {bbox}")

    info("Searching Sentinel-2 L2A scenes...")
    items = list(_catalog().search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
    ).items())

    if not items:
        raise ValueError(
            "No scenes found for criteria. Try extending date range or increasing max_cloud_cover."
        )
    info(f"Found {len(items)} scenes")

    info("Loading Sentinel-2 bands...")
    data = odc.stac.load(
        items,
        bands=["B04", "B08", "SCL"],
        bbox=bbox,
        resolution=resolution,
        crs=crs,
        chunks=LOAD_CHUNKS,
        # A truncated COG read (seen on municipality-sized areas) drops that one
        # observation from the composite instead of failing the whole load.
        fail_on_error=False,
        groupby="solar_day",
    )

    # The reflectance offset depends on each scene's processing baseline, so a
    # date range across 2022-01-25 mixes both; resolve it per solar day.
    if l2a_offset is None:
        offset_by_day = {}
        for it in items:
            day = np.datetime64(it.datetime.date(), "D")
            baseline = float(it.properties.get("s2:processing_baseline", "99"))
            offset_by_day[day] = S2_BOA_OFFSET if baseline >= S2_OFFSET_BASELINE else 0
        offsets = [offset_by_day.get(np.datetime64(t, "D"), S2_BOA_OFFSET)
                   for t in data.time.values]
        offset = xr.DataArray(np.asarray(offsets, dtype="float32"), dims="time",
                              coords={"time": data.time})
    else:
        offset = float(l2a_offset)

    subsection("Applying cloud mask...")
    valid = data["SCL"].isin(list(S2_CLEAR_SCL)) & (data["B04"] > 0) & (data["B08"] > 0)

    info("Computing NDVI...")
    red = (data["B04"].astype("float32") + offset) / 10000.0
    nir = (data["B08"].astype("float32") + offset) / 10000.0
    ndvi = ((nir - red) / (nir + red)).where(valid)
    ndvi = ndvi.where(np.isfinite(ndvi)).clip(-1, 1)

    subsection(f"Applying {composition} composition...")
    ndvi, n_used = _composite(ndvi, valid, composition, items)
    ndvi, = _compute(ndvi)
    if not np.isfinite(ndvi.values).any():
        raise ValueError("No clear Sentinel-2 observation could be read over the area.")

    info("Clipping to area of interest...")
    ndvi = _clip(ndvi, geom, data.odc.crs)
    ndvi.name = "NDVI"
    ndvi.attrs.update({
        "n_scenes": n_used,
        "scene_ids": ",".join(it.id for it in items),
        "start_date": start_date,
        "end_date": end_date,
    })

    if output_geotiff:
        info(f"Saving to {output_geotiff}...")
        ndvi.rio.to_raster(output_geotiff, compress="deflate")
        info("Saved successfully")

    return ndvi


# ============================================================
# LST FUNCTIONS
# ============================================================


def get_lst(
    polygon: Union[str, dict, BaseGeometry],
    start_date: str = "2024-07-01",
    end_date: str = "2024-07-31",
    max_cloud_cover: int = 20,
    composition: str = "median",
    resolution: float = 30,
    crs: str = "utm",
    platforms: Sequence[str] = ("landsat-8", "landsat-9"),
    output_geotiff: Optional[str] = None,
) -> xr.DataArray:
    """
    Land Surface Temperature from the Landsat 8/9 Collection 2 Level-2
    surface-temperature product (band 10).

    The USGS product is already atmospherically corrected (single-channel
    algorithm with MODTRAN atmospheric profiles and ASTER GED emissivity), so no
    Level-1 data, water vapour or emissivity model is needed. Clouds, cirrus and
    cloud shadows are masked per pixel with QA_PIXEL before the composition.
    TIRS samples at 100 m; the product is delivered on the 30 m grid.

    Args:
        polygon: Area of interest as WKT string, GeoJSON dict, or Shapely geometry (EPSG:4326)
        start_date: Start date for imagery search (YYYY-MM-DD)
        end_date: End date for imagery search (YYYY-MM-DD)
        max_cloud_cover: Maximum scene cloud cover percentage (0-100)
        composition: 'median' (per-pixel median of the clear observations) or
            'best_scene' (the date with the most clear pixels over the area)
        resolution: Output pixel size, in units of ``crs`` (30 = native grid;
            finer values are resampled bilinearly)
        crs: Output CRS ('utm' picks the UTM zone of the area, or e.g. 'EPSG:25831')
        platforms: Landsat platforms to use
        output_geotiff: Optional path to save output as GeoTIFF

    Returns:
        xarray.DataArray named 'LST' in degrees Celsius (NaN where no clear
        observation), clipped to the polygon, with the CRS written and attrs
        ``n_scenes``, ``scene_ids``, ``start_date``, ``end_date``.

    Raises:
        ValueError: If no suitable Landsat scenes found

    Example:
        >>> from shapely.geometry import Polygon
        >>> aoi = Polygon([(0.55, 41.58), (0.72, 41.58), (0.72, 41.67), (0.55, 41.67)])
        >>> lst = get_lst(aoi, start_date="2024-07-01", end_date="2024-07-31")
        >>> print(f"Mean LST: {float(lst.mean()):.1f}°C")
    """
    section("LST Calculation")

    geom = _to_geometry(polygon)
    bbox = geom.bounds
    subsection(f"Area bounds: {bbox}")

    info("Searching Landsat scenes...")
    items = list(_catalog().search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={
            "eo:cloud_cover": {"lt": max_cloud_cover},
            "platform": {"in": list(platforms)},
        },
    ).items())

    if not items:
        raise ValueError(
            "No Landsat scenes found for criteria. Try extending date range or increasing max_cloud_cover."
        )
    info(f"Found {len(items)} scenes")

    subsection("Loading surface temperature and QA bands...")
    data = odc.stac.load(
        items,
        bands=["lwir11", "qa_pixel"],
        bbox=bbox,
        resolution=resolution,
        crs=crs,
        chunks=LOAD_CHUNKS,
        # A truncated COG read (seen on municipality-sized areas) drops that one
        # observation from the composite instead of failing the whole load.
        fail_on_error=False,
        groupby="solar_day",
        resampling={"lwir11": "bilinear", "qa_pixel": "nearest"},
    )

    qa = data["qa_pixel"].astype("uint16")
    bad = xr.zeros_like(qa, dtype=bool)
    for bit in LANDSAT_QA_BAD_BITS:
        bad = bad | ((qa & (1 << bit)) > 0)
    dn = data["lwir11"]
    valid = (~bad) & (dn > 0)

    info("Computing surface temperature...")
    lst = (dn.astype("float32") * LANDSAT_ST_SCALE + LANDSAT_ST_OFFSET - 273.15).where(valid)

    subsection(f"Applying {composition} composition...")
    lst, n_used = _composite(lst, valid, composition, items)
    lst, = _compute(lst)
    if not np.isfinite(lst.values).any():
        raise ValueError("No clear Landsat observation could be read over the area.")

    lst = _clip(lst, geom, data.odc.crs)
    lst.name = "LST"
    lst.attrs.update({
        "units": "degC",
        "n_scenes": n_used,
        "scene_ids": ",".join(it.id for it in items),
        "start_date": start_date,
        "end_date": end_date,
    })

    subsection("Results")
    if np.isfinite(lst.values).any():
        info(f"Min LST: {float(lst.min()):.1f}°C")
        info(f"Mean LST: {float(lst.mean()):.1f}°C")
        info(f"Max LST: {float(lst.max()):.1f}°C")
    else:
        warning("No clear Landsat observation over the area")

    if output_geotiff:
        info(f"Saving to {output_geotiff}...")
        lst.rio.to_raster(output_geotiff, compress="deflate")
        info("Saved successfully")

    return lst


# ============================================================
# COMBINED ANALYSIS
# ============================================================


def get_vegetation_surface_indices(
    polygon: Union[str, dict, BaseGeometry],
    ndvi_start_date: str = "2024-06-01",
    ndvi_end_date: str = "2024-09-30",
    lst_start_date: str = "2024-07-01",
    lst_end_date: str = "2024-07-31",
    max_cloud_cover: int = 20,
    composition: str = "median",
    resolution: float = 10,
    crs: str = "utm",
) -> xr.Dataset:
    """
    NDVI (Sentinel-2) and LST (Landsat 8/9) for an area, on one grid.

    Both are loaded on the same grid (same CRS, resolution and bounding box,
    so the same pixel edges): NDVI at its native 10 m, LST resampled
    bilinearly from the 30 m product.

    Args:
        polygon: Area of interest as WKT string, GeoJSON dict, or Shapely geometry (EPSG:4326)
        ndvi_start_date: Start date for NDVI calculation (YYYY-MM-DD)
        ndvi_end_date: End date for NDVI calculation (YYYY-MM-DD)
        lst_start_date: Start date for LST calculation (YYYY-MM-DD)
        lst_end_date: End date for LST calculation (YYYY-MM-DD)
        max_cloud_cover: Maximum scene cloud cover percentage for both products
        composition: 'median' or 'best_scene', for both products
        resolution: Common pixel size, in units of ``crs``
        crs: Common CRS ('utm' or e.g. 'EPSG:25831'). With 'utm' both products
            pick the same zone, as they share the bounding box.

    Returns:
        xarray.Dataset with variables 'ndvi' and 'lst' (°C) on the same x/y
        coordinates, the CRS written, and attrs ``ndvi_*`` / ``lst_*`` with the
        scene ids, counts and dates of each product.

    Example:
        >>> from shapely.geometry import Polygon
        >>> aoi = Polygon([(2.15, 41.38), (2.16, 41.38), (2.16, 41.39), (2.15, 41.39)])
        >>> ds = get_vegetation_surface_indices(aoi, crs="EPSG:25831")
        >>> print(f"NDVI: {float(ds.ndvi.mean()):.3f}  LST: {float(ds.lst.mean()):.1f}°C")
    """
    section("Vegetation-Surface Temperature Analysis")

    ndvi = get_ndvi(
        polygon=polygon,
        start_date=ndvi_start_date,
        end_date=ndvi_end_date,
        max_cloud_cover=max_cloud_cover,
        composition=composition,
        resolution=resolution,
        crs=crs,
    )

    lst = get_lst(
        polygon=polygon,
        start_date=lst_start_date,
        end_date=lst_end_date,
        max_cloud_cover=max_cloud_cover,
        composition=composition,
        resolution=resolution,
        crs=crs,
    )
    # Same grid by construction; reproject_match only absorbs an off-by-one
    # edge from the polygon clip (and a different UTM zone, should it happen).
    if lst.shape != ndvi.shape or not (
            np.allclose(lst.x.values, ndvi.x.values) and np.allclose(lst.y.values, ndvi.y.values)):
        from rasterio.enums import Resampling
        lst = lst.rio.reproject_match(ndvi, resampling=Resampling.bilinear)

    attrs = {f"ndvi_{k}": v for k, v in ndvi.attrs.items()}
    attrs.update({f"lst_{k}": v for k, v in lst.attrs.items()})
    lst = lst.assign_coords(x=ndvi.x, y=ndvi.y)
    ndvi.attrs, lst.attrs = {}, {"units": "degC"}
    ds = xr.Dataset({"ndvi": ndvi, "lst": lst}, attrs=attrs)
    ds = ds.rio.write_crs(ndvi.rio.crs)
    return ds


# ============================================================
# UTILITY FUNCTIONS
# ============================================================


def search_sentinel2_scenes(
    bbox: Tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    max_cloud_cover: int = 20,
) -> List[Dict]:
    """
    Search for available Sentinel-2 scenes covering a bounding box.

    Args:
        bbox: Bounding box as (minx, miny, maxx, maxy) in WGS84
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        max_cloud_cover: Maximum cloud cover percentage

    Returns:
        List of scene dictionaries with metadata
    """
    items = list(_catalog().search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": max_cloud_cover}},
    ).items())

    return [
        {
            "id": item.id,
            "datetime": item.properties["datetime"],
            "cloud_cover": item.properties["eo:cloud_cover"],
            "processing_baseline": item.properties.get("s2:processing_baseline"),
            "bbox": item.bbox,
        }
        for item in items
    ]


def search_landsat_scenes(
    bbox: Tuple[float, float, float, float],
    start_date: str,
    end_date: str,
    max_cloud_cover: int = 20,
) -> List[Dict]:
    """
    Search for available Landsat scenes covering a bounding box.

    Args:
        bbox: Bounding box as (minx, miny, maxx, maxy) in WGS84
        start_date: Start date (YYYY-MM-DD)
        end_date: End date (YYYY-MM-DD)
        max_cloud_cover: Maximum cloud cover percentage

    Returns:
        List of scene dictionaries with metadata
    """
    items = list(_catalog().search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={
            "eo:cloud_cover": {"lt": max_cloud_cover},
            "platform": {"in": ["landsat-8", "landsat-9"]},
        },
    ).items())

    return [
        {
            "id": item.id,
            "datetime": item.properties["datetime"],
            "cloud_cover": item.properties["eo:cloud_cover"],
            "platform": item.properties["platform"],
            "bbox": item.bbox,
        }
        for item in items
    ]
