# -*- coding: utf-8 -*-
"""
LiDAR data access and processing functions for the ICGC (Institut Cartogràfic i Geològic de Catalunya).

This module provides functions to:
- Find and filter LiDAR tiles based on area of interest
- Download LAZ files from ICGC data cloud
- Basic tile management and plotting utilities

For DSM/DEM estimation functions, see dsm_dem_estimation.py
For hillshade and shading functions, see shader.py
For utility functions, see utils.py
"""

import os
import json
import hashlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import geopandas as gpd
import pandas as pd
import contextily as ctx
from typing import List, Union, Dict, Optional, Tuple
from shapely.geometry.base import BaseGeometry
import laspy
import numpy as np

# Import utilities from the new modules
from .utils import (
    _session, _reproject_geom, _to_shapely, _resolve_existing_url,
    _download_many, _load_featurecollection, _filter_tiles,
    _candidate_urls, _target_paths_for_url
)
from .logging_utils import info, warning



def _read_laz(path, bounds=None, classes=None, chunk_size=2_000_000):
    """
    Read LAZ file and return Nx4 numpy array (x, y, z, classification).
    Returns None if file cannot be read.

    ``bounds`` (minx, miny, maxx, maxy, inclusive) and ``classes`` keep only
    the returns inside that box and of those classes. Either one switches to
    a chunked read that filters as it goes, so the full tile - ~21M returns,
    about 2 GB once decoded - is never held in memory at once. Without them
    the whole tile is returned, as before.
    """

    if bounds is not None or classes is not None:
        return _read_laz_filtered(path, bounds, classes, chunk_size)

    with laspy.open(path) as reader:
        las = reader.read()

    if las is None:
        return None

    if len(las.points) == 0:
        return np.empty((0, 4))

    # Extract coordinates
    x = np.asarray(las.x, dtype=np.float64)
    y = np.asarray(las.y, dtype=np.float64)
    z = np.asarray(las.z, dtype=np.float64)

    # Extract classification safely
    if hasattr(las, "classification"):
        classification = np.asarray(las.classification, dtype=np.uint8)
    else:
        # If classification not present, fill zeros
        classification = np.zeros_like(x, dtype=np.uint8)

    return np.column_stack((x, y, z, classification))


def _read_laz_filtered(path, bounds, classes, chunk_size):
    """Chunked ``_read_laz`` keeping only the returns in ``bounds`` and ``classes``."""

    parts = []

    with laspy.open(path) as reader:

        if bounds is not None:
            minx, miny, maxx, maxy = bounds
            hmin, hmax = reader.header.mins, reader.header.maxs
            if hmax[0] < minx or hmin[0] > maxx or hmax[1] < miny or hmin[1] > maxy:
                return np.empty((0, 4))

        for chunk in reader.chunk_iterator(chunk_size):

            x = np.asarray(chunk.x, dtype=np.float64)
            y = np.asarray(chunk.y, dtype=np.float64)

            if "classification" in chunk.point_format.dimension_names:
                classification = np.asarray(chunk.classification, dtype=np.uint8)
            else:
                classification = np.zeros(len(x), dtype=np.uint8)

            keep = np.ones(len(x), dtype=bool)
            if classes is not None:
                keep &= np.isin(classification, classes)
            if bounds is not None:
                keep &= (x >= minx) & (x <= maxx) & (y >= miny) & (y <= maxy)

            if not np.any(keep):
                continue

            z = np.asarray(chunk.z, dtype=np.float64)[keep]
            parts.append(np.column_stack((x[keep], y[keep], z, classification[keep])))

    if not parts:
        return np.empty((0, 4))

    return np.vstack(parts)


def icgc_tiles_from_geojson(
    aoi: Union[str, dict, BaseGeometry],
    aoi_epsg: int = 4326,
    aoi_buffer_in_meters: float = 0.0,
    centroid_only: bool = False,
    *,
    pdf_plot_path: Optional[str] = None,
    show_plot: bool = False,
    cache_path: Optional[str] = None,
) -> List[Dict]:
    """
    Find ICGC LiDAR tiles that intersect with an area of interest (AOI).
    
    Args:
        aoi: Area of interest as Shapely geometry, WKT string, or GeoJSON dict/str
        aoi_epsg: EPSG code of the AOI coordinate system  
        aoi_buffer_in_meters: Buffer distance to apply to AOI (in meters)
        centroid_only: If True, return only the tile containing AOI centroid
        pdf_plot_path: Optional path to save plot as PDF. Kept as is when
            the tiles come from ``cache_path`` and the file exists.
        show_plot: Whether to display the plot
        cache_path: Optional GeoJSON file holding the tiles found for this
            AOI, buffer and ``centroid_only``. Reused when they match, so a
            re-run neither downloads the ICGC tile index nor redraws the
            plot; rewritten otherwise.
    
    Returns:
        List of tile feature dictionaries that intersect the AOI
    
    Example:
        >>> from shapely.geometry import Point
        >>> aoi = Point(2.154, 41.390).buffer(0.01)  # Barcelona area
        >>> tiles = icgc_tiles_from_geojson(aoi, aoi_epsg=4326)
        >>> print(f"Found {len(tiles)} tiles")
    """
    from .utils import BASE_JSON
    
    # Convert AOI to Shapely geometry
    aoi_geom = _to_shapely(aoi)

    # The selection depends on nothing else, so it identifies the cache.
    key = hashlib.sha1(json.dumps([
        BASE_JSON, aoi_geom.wkb_hex, aoi_epsg, float(aoi_buffer_in_meters), bool(centroid_only)
    ]).encode()).hexdigest()

    matching = None
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path) as f:
                cached = json.load(f)
            if cached.get("greenshadow_key") == key:
                matching, tiles_epsg = cached["features"], cached["epsg"]
        except (OSError, ValueError, KeyError):
            pass  # unreadable cache: compute again

    from_cache = matching is not None
    if from_cache:
        info(f"Using cached tile selection: {cache_path}")
    else:
        # Load tiles from ICGC
        features, tiles_epsg = _load_featurecollection(BASE_JSON)

        # Filter tiles
        matching = _filter_tiles(
            features=features,
            aoi=aoi_geom,
            aoi_epsg=aoi_epsg,
            target_epsg=tiles_epsg,
            aoi_buffer_in_meters=aoi_buffer_in_meters,
            centroid_only=centroid_only
        )

        if cache_path:
            os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
            tmp = cache_path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({
                    "type": "FeatureCollection",
                    "crs": {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{tiles_epsg}"}},
                    "features": matching,
                    "epsg": tiles_epsg,
                    "greenshadow_key": key,
                }, f)
            os.replace(tmp, cache_path)

    # The plot only changes with the selection
    if from_cache and pdf_plot_path and os.path.exists(pdf_plot_path):
        pdf_plot_path = None

    # Create plot if requested
    if pdf_plot_path or show_plot:
        _plot_tiles_and_aoi(
            tiles=matching,
            tiles_epsg=tiles_epsg,
            aoi=aoi_geom,
            aoi_epsg=aoi_epsg,
            aoi_buffer_in_meters=aoi_buffer_in_meters,
            pdf_path=pdf_plot_path,
            show=show_plot
        )
    
    return matching


def icgc_download_from_geojson(
    out_dir: str,
    tiles: List[Dict],
    aoi: Union[str, dict, BaseGeometry],
    aoi_epsg: int = 4326,
    aoi_buffer_in_meters: float = 0.0,
    max_workers: int = 8,
) -> List[str]:
    """
    Download LAZ files for given tiles.
    
    Args:
        out_dir: Output directory for downloaded files
        tiles: List of tile dictionaries (from icgc_tiles_from_geojson)
        aoi: Area of interest (used for logging/validation)
        aoi_epsg: EPSG code of AOI
        aoi_buffer_in_meters: Buffer applied to AOI
        centroid_only: Whether only centroid tile was requested
        max_workers: Number of parallel download workers
    
    Returns:
        List of paths to downloaded LAZ files
    
    Example:
        >>> tiles = icgc_tiles_from_geojson(aoi, aoi_epsg=4326)
        >>> paths = icgc_download_from_geojson("./data", tiles, aoi, aoi_epsg=4326)
        >>> print(f"Downloaded {len(paths)} files")
    """
    if not tiles:
        tiles = icgc_tiles_from_geojson(
            aoi=aoi,
            aoi_epsg=aoi_epsg,
            aoi_buffer_in_meters=aoi_buffer_in_meters,
            centroid_only=False,
        )
    
    urls = []
    s = _session()
    
    for tile in tiles:
        props = tile.get("properties", {})
        id1k = props.get("ID1K", "")
        id10k = props.get("ID10K", "")
        
        if not id1k and not id10k:
            warning(f"Tile missing IDs: {props}")
            continue

        # Already downloaded: no need to ask the server whether it exists.
        local = [
            u for u in _candidate_urls(id1k, id10k)
            if os.path.exists(_target_paths_for_url(u, out_dir)[0])
        ]
        if local:
            urls.append(local[0])
            continue

        url = _resolve_existing_url(s, id1k, id10k)
        if url:
            urls.append(url)
        else:
            warning(f"No accessible URL found for tile {id1k}/{id10k}")
    
    if not urls:
        warning("No downloadable URLs found")
        return []
        
    # Download files
    return _download_many(urls, out_dir, max_workers=max_workers)


def _plot_tiles_and_aoi(
    tiles: List[Dict],
    tiles_epsg: int,
    aoi: BaseGeometry,
    aoi_epsg: int,
    aoi_buffer_in_meters: float,
    pdf_path: Optional[str] = None,
    show: bool = False
):
    """Plot tiles and AOI for visualization."""
    
    if not tiles:
        warning("No tiles to plot")
        return
    
    # Convert tiles to GeoDataFrame
    tiles_gdf = gpd.GeoDataFrame.from_features(tiles, crs=f"EPSG:{tiles_epsg}")
    
    # Reproject AOI to tiles CRS if needed
    if aoi_epsg != tiles_epsg:
        aoi_tiles_crs = _reproject_geom(aoi, f"EPSG:{aoi_epsg}", f"EPSG:{tiles_epsg}")
    else:
        aoi_tiles_crs = aoi
    
    # Apply buffer for visualization
    if aoi_buffer_in_meters > 0:
        aoi_buffered = aoi_tiles_crs.buffer(aoi_buffer_in_meters)
    else:
        aoi_buffered = aoi_tiles_crs
    
    # Create AOI GeoDataFrame
    aoi_gdf = gpd.GeoDataFrame([1], geometry=[aoi_tiles_crs], crs=f"EPSG:{tiles_epsg}")
    aoi_buf_gdf = gpd.GeoDataFrame([1], geometry=[aoi_buffered], crs=f"EPSG:{tiles_epsg}")
    
    # Create plot. Only a plot to show goes through pyplot: its GUI backend
    # (Tk on a desktop) leaves a Tcl interpreter behind that forked workers
    # inherit, and that aborts the run when collected from another thread.
    if show:
        fig, ax = plt.subplots(1, 1, figsize=(12, 10))
    else:
        from matplotlib.figure import Figure
        fig = Figure(figsize=(12, 10))
        ax = fig.subplots(1, 1)
    
    # Plot tiles
    tiles_gdf.plot(ax=ax, facecolor='lightblue', edgecolor='blue', alpha=0.7, linewidth=1)
    
    # Plot AOI (translucent, so the basemap shows through)
    aoi_gdf.plot(ax=ax, facecolor='red', edgecolor='red', alpha=0.35, linewidth=1.5, label='AOI')
    if aoi_buffer_in_meters > 0:
        aoi_buf_gdf.plot(ax=ax, facecolor='none', edgecolor='red', 
                        linestyle='--', alpha=0.8, label=f'AOI + {aoi_buffer_in_meters}m buffer')
    
    # Add basemap: open, keyless tile servers. openstreetmap.org's own tiles
    # come back as "Access blocked" images to contextily, and CARTO's now
    # want an API key; HOT is the light one, OpenTopoMap the fallback.
    for source in (ctx.providers.OpenStreetMap.HOT, ctx.providers.OpenTopoMap):
        try:
            ctx.add_basemap(ax, crs=tiles_gdf.crs.to_string(), source=source)
            break
        except Exception as e:
            warning(f"Could not add basemap {source.name}: {e}")
    
    # Formatting
    ax.set_title(f'ICGC LiDAR Tiles and AOI\n{len(tiles)} tiles found', fontsize=14, fontweight='bold')
    legend_elements = [
        Patch(facecolor='red', edgecolor='red', alpha=0.35, label='AOI'),
        Patch(facecolor='lightblue', edgecolor='blue', alpha=0.7, label='Tiles')
    ]
    ax.legend(handles=legend_elements)
    ax.grid(True, alpha=0.3)
    
    # Add tile labels
    for idx, row in tiles_gdf.iterrows():
        centroid = row.geometry.centroid
        tile_id = row.get('ID1K') or row.get('ID10K') or f'tile_{idx}'
        ax.annotate(tile_id, (centroid.x, centroid.y), 
                   ha='center', va='center', fontsize=8, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
    fig.tight_layout()
    
    # Save PDF if requested
    if pdf_path:
        os.makedirs(os.path.dirname(os.path.abspath(pdf_path)), exist_ok=True)
        fig.savefig(pdf_path, format='pdf', dpi=300, bbox_inches='tight')
        info(f"Plot saved to {pdf_path}")
    
    # Show plot if requested
    if show:
        plt.show()


def list_available_tiles(
    bbox: Optional[Tuple[float, float, float, float]] = None,
    epsg: int = 4326
) -> pd.DataFrame:
    """
    List all available ICGC LiDAR tiles, optionally filtered by bounding box.
    
    Args:
        bbox: Optional bounding box (minx, miny, maxx, maxy) to filter tiles
        epsg: EPSG code of the bounding box coordinates
    
    Returns:
        DataFrame with tile information
    
    Example:
        >>> # List all tiles
        >>> all_tiles = list_available_tiles()
        >>> print(f"Total tiles: {len(all_tiles)}")
        >>> 
        >>> # Filter by Barcelona area
        >>> bbox = (2.0, 41.3, 2.3, 41.5)  # minx, miny, maxx, maxy
        >>> bcn_tiles = list_available_tiles(bbox, epsg=4326)
        >>> print(f"Barcelona area tiles: {len(bcn_tiles)}")
    """
    from shapely.geometry import box
    from .utils import BASE_JSON
    
    info("Loading ICGC tile index...")
    features, tiles_epsg = _load_featurecollection(BASE_JSON)
    
    # Convert features to GeoDataFrame
    tiles_gdf = gpd.GeoDataFrame.from_features(features, crs=f"EPSG:{tiles_epsg}")
    
    # Filter by bounding box if provided
    if bbox is not None:
        bbox_geom = box(*bbox)
        filtered_tiles = _filter_tiles(
            features=features,
            aoi=bbox_geom,
            aoi_epsg=epsg,
            target_epsg=tiles_epsg,
            aoi_buffer_in_meters=0.0,
            centroid_only=False
        )
        tiles_gdf = gpd.GeoDataFrame.from_features(filtered_tiles, crs=f"EPSG:{tiles_epsg}")
    
    # Convert to regular DataFrame for easier viewing
    result_df = pd.DataFrame(tiles_gdf.drop(columns='geometry'))
    
    # Add geometry bounds as separate columns
    bounds = tiles_gdf.bounds
    result_df['minx'] = bounds['minx']
    result_df['miny'] = bounds['miny'] 
    result_df['maxx'] = bounds['maxx']
    result_df['maxy'] = bounds['maxy']
    result_df['tile_crs'] = f'EPSG:{tiles_epsg}'
    
    info(f"Found {len(result_df)} tiles")
    
    return result_df


def get_tile_info(tile_id: str) -> Optional[Dict]:
    """
    Get detailed information about a specific tile.
    
    Args:
        tile_id: Tile identifier (id1k or id10k)
    
    Returns:
        Dictionary with tile information, or None if not found
    
    Example:
        >>> info = get_tile_info("some_tile_id")
        >>> if info:
        >>>     print(f"Tile area: {info['geometry'].area} sq meters")
    """
    from .utils import BASE_JSON
    
    features, tiles_epsg = _load_featurecollection(BASE_JSON)
    
    for feature in features:
        props = feature.get("properties", {})
        if props.get("id1k") == tile_id or props.get("id10k") == tile_id:
            return {
                'properties': props,
                'geometry': feature.get("geometry"),
                'crs': f'EPSG:{tiles_epsg}',
                'bounds': gpd.GeoSeries([feature.get("geometry")]).bounds.iloc[0].to_dict() if feature.get("geometry") else None
            }
    
    return None


# ======================================================================================
# ACQUISITION DATES
# ======================================================================================

ICGC_LIDAR_METADATA_URL = (
    "https://datacloud.ide.cat/metadades/lidar-territorial-metadades.zip"
)


def icgc_lidar_metadata(
    cache_dir: str,
    *,
    url: str = ICGC_LIDAR_METADATA_URL,
    refresh: bool = False,
) -> gpd.GeoDataFrame:
    """
    Load the ICGC territorial LiDAR metadata: one polygon per 1 km tile carrying
    the flight window, point density and class list.

    The archive is downloaded once and cached, so repeat calls are offline.

    Args:
        cache_dir: Where to keep the downloaded archive and its extraction.
        url: Override the source archive.
        refresh: Download again even if the cache is populated.

    Returns:
        GeoDataFrame with CODI_UNIT, NOM_FITXER, DATA_INICI, DATA_FI (as dates),
        DENSITAT, CLASSES and the tile geometry.

    Example:
        >>> meta = icgc_lidar_metadata("/mnt/data2/greenshadow/icgc")
        >>> meta[["CODI_UNIT", "DATA_INICI", "DATA_FI", "DENSITAT"]].head(2)
    """
    import zipfile

    cache = os.path.join(cache_dir, "lidar_metadata")
    os.makedirs(cache, exist_ok=True)
    archive = os.path.join(cache, os.path.basename(url))

    if refresh or not os.path.exists(archive) or os.path.getsize(archive) == 0:
        info(f"Downloading ICGC LiDAR metadata from {url}")
        with _session().get(url, stream=True, timeout=300) as response:
            response.raise_for_status()
            with open(archive, "wb") as fh:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)

    with zipfile.ZipFile(archive) as zf:
        zf.extractall(cache)

    shapefiles = sorted(
        os.path.join(cache, name)
        for name in os.listdir(cache)
        if name.lower().endswith(".shp")
    )
    if not shapefiles:
        raise FileNotFoundError(f"No shapefile inside {archive}")

    gdf = gpd.read_file(shapefiles[-1])
    for column in ("DATA_INICI", "DATA_FI"):
        if column in gdf.columns:
            gdf[column] = pd.to_datetime(gdf[column], errors="coerce")

    return gdf


def icgc_lidar_acquisition_date(
    aoi: Union[str, dict, BaseGeometry],
    cache_dir: str,
    *,
    aoi_epsg: int = 4326,
    statistic: str = "mean",
    **kwargs,
) -> Optional[pd.Timestamp]:
    """
    Representative LiDAR flight date over an area of interest.

    Each tile is reduced to the midpoint of its flight window, then the tiles
    covering the AOI are combined, weighted by how much of the AOI each one
    covers. Feed the result to ``greenshadow.shader.vegetation_growth`` to age
    the canopy from the flight to the year being simulated.

    Args:
        aoi: Area of interest (WKT, GeoJSON mapping or shapely geometry).
        cache_dir: Metadata cache directory, see ``icgc_lidar_metadata``.
        aoi_epsg: CRS of the AOI.
        statistic: "mean" (area-weighted), "median", "min" or "max".
        **kwargs: Forwarded to ``icgc_lidar_metadata``.

    Returns:
        A pandas Timestamp, or None when no tile intersects the AOI.

    Example:
        >>> flown = icgc_lidar_acquisition_date(aoi, "/mnt/data2/greenshadow/icgc")
        >>> growth = gs.shader.vegetation_growth(flown, 2030)
    """
    meta = icgc_lidar_metadata(cache_dir, **kwargs)

    geom = _to_shapely(aoi)
    if str(aoi_epsg) not in str(meta.crs):
        geom = gpd.GeoSeries([geom], crs=f"EPSG:{aoi_epsg}").to_crs(meta.crs).iloc[0]

    hit = meta[meta.intersects(geom)].copy()
    if hit.empty:
        warning("No ICGC LiDAR metadata tile intersects the AOI")
        return None

    midpoint = hit.DATA_INICI + (hit.DATA_FI - hit.DATA_INICI) / 2
    midpoint = midpoint.fillna(hit.DATA_INICI).fillna(hit.DATA_FI)
    valid = midpoint.notna()
    if not valid.any():
        warning("ICGC LiDAR metadata has no usable flight dates over the AOI")
        return None

    midpoint = midpoint[valid]

    if statistic == "median":
        return pd.Timestamp(midpoint.median())
    if statistic == "min":
        return pd.Timestamp(midpoint.min())
    if statistic == "max":
        return pd.Timestamp(midpoint.max())
    if statistic != "mean":
        raise ValueError(f"statistic must be mean, median, min or max; got {statistic!r}")

    weight = hit[valid].geometry.intersection(geom).area.to_numpy(dtype=float)
    if weight.sum() <= 0:
        weight = np.ones(len(midpoint))

    epoch = midpoint.astype("int64").to_numpy()
    return pd.Timestamp(int(np.average(epoch, weights=weight)))
