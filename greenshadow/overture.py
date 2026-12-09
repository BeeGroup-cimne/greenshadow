# -*- coding: utf-8 -*-
"""
greenshadow.overture

Building footprints from Overture Maps (ODbL, CDLA Permissive 2.0 for the
Microsoft ML part), for the regions without a building cadastre: OSM's
buildings and Microsoft's machine-learnt ones where OSM has none, read
straight from the release's GeoParquet on S3 (``OVERTURE_BUCKET``) with
DuckDB, only the row groups whose bounding box meets the area.

    buildings = overture_buildings(area, "/mnt/data2/greenshadow/pt_data", crs="EPSG:3763")
    buildings["building_use"] = overture_building_uses(buildings)

``overture_building_uses`` turns the OSM tags into the use classes of the
rooftop costs (``rooftop_economics.use_class``). Most footprints carry none:
in Évora 92 % have neither ``subtype`` nor ``class``.
"""

import hashlib
import pathlib
import re

import geopandas as gpd
import pandas as pd

OVERTURE_BUCKET = "overturemaps-us-west-2"

#: OSM ``building=*`` (Overture ``class``) -> use class; read before the
#: subtype, which files warehouses as commercial and barns as agricultural
#: or outbuildings.
CLASS_USES = {
    **dict.fromkeys(("industrial", "warehouse", "factory", "manufacture", "hangar",
                     "storage_tank", "digester", "service"), "industrial"),
    **dict.fromkeys(("barn", "cowshed", "stable", "sty", "farm_auxiliary", "greenhouse",
                     "agricultural", "silo", "glasshouse", "slurry_tank"), "agriculture"),
    **dict.fromkeys(("house", "detached", "semidetached_house", "terrace", "apartments",
                     "residential", "bungalow", "farm", "dormitory", "garage", "garages",
                     "cabin", "static_caravan"), "residential"),
}

#: Overture ``subtype`` -> use class.
SUBTYPE_USES = {
    "residential": "residential", "agricultural": "agriculture", "industrial": "industrial",
    **dict.fromkeys(("commercial", "civic", "education", "entertainment", "medical",
                     "military", "religious", "service", "transportation"), "services"),
}


def overture_release(session=None):
    """The latest Overture release in the bucket, e.g. ``"2026-11-18.0"``."""
    import requests

    from .utils import http_get

    session = session or requests.Session()
    response = http_get(session, f"https://{OVERTURE_BUCKET}.s3.amazonaws.com/", timeout=60,
                        params={"list-type": "2", "prefix": "release/", "delimiter": "/"})
    releases = re.findall(r"<Prefix>release/([^/<]+)/</Prefix>", response.text)
    if not releases:
        raise RuntimeError("no Overture release listed")
    return max(releases)


def overture_buildings(area, cache_dir, *, crs, release=None):
    """
    Overture's buildings over ``area`` (a polygon in ``crs``): ``building_id``,
    ``source`` (``OpenStreetMap``, ``Microsoft ML Buildings`` ...),
    ``subtype`` and ``class`` (OSM's tags, mostly empty), ``height``,
    ``num_floors``, ``roof_shape`` and the footprint, in ``crs``; cached per
    release and area under ``cache_dir`` (about a minute for a freguesia).
    """
    import duckdb
    import shapely

    release = release or overture_release()
    area_ll = gpd.GeoSeries([area], crs=crs).to_crs(4326).iloc[0]
    digest = hashlib.sha1(f"{release}|{area_ll.wkb_hex}".encode()).hexdigest()[:12]
    cache = pathlib.Path(cache_dir) / f"overture_buildings_{release}_{digest}.parquet"
    if cache.exists():
        return gpd.read_parquet(cache).to_crs(crs)
    x0, y0, x1, y1 = area_ll.bounds
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs; "
                "SET s3_region='us-west-2';")
    frame = con.execute(f"""
        SELECT id AS building_id, sources[1].dataset AS source, subtype, class, height,
               num_floors, roof_shape, ST_AsWKB(geometry) AS wkb
        FROM read_parquet('s3://{OVERTURE_BUCKET}/release/{release}/theme=buildings/type=building/*',
                          hive_partitioning=1)
        WHERE bbox.xmin <= {x1} AND bbox.xmax >= {x0}
          AND bbox.ymin <= {y1} AND bbox.ymax >= {y0}""").fetchdf()
    geometry = shapely.from_wkb(frame.pop("wkb").apply(bytes).to_numpy())
    out = gpd.GeoDataFrame(frame, geometry=geometry, crs=4326)
    out = out[out.intersects(area_ll)
              & out.geometry.geom_type.isin(["Polygon", "MultiPolygon"])].to_crs(crs)
    out["release"] = release
    out = out.reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


def overture_building_uses(buildings):
    """
    The use class of each building (``residential``, ``agriculture``,
    ``industrial``, ``services``) from its OSM ``class``, else its
    ``subtype``; None where it has neither, or one that says nothing of the
    roof (a shed, a roof).
    """
    by_class = buildings["class"].map(CLASS_USES)
    by_subtype = buildings["subtype"].map(SUBTYPE_USES)
    return by_class.fillna(by_subtype).astype(object).where(lambda s: s.notna(), None)
