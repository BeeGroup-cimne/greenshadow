# -*- coding: utf-8 -*-
"""
greenshadow.crete_data

Crete's sources, as the Cretan pipeline reads them (``pipelines/crete.py``,
phase F10 of ``docs/pv_systems_costs_agrivoltaics_plan.md``, §14.2):

* ``partner_layer``: the partner's GIS package
  (``GIS_Data_Crete_October_2026.zip``), read in place - a zip of zipped
  shapefiles, each in an East and a West half - in GGRS87 / Greek Grid
  (EPSG:2100);
* ``crete_boundaries``: the municipalities (OSM ``admin_level`` 7) and
  municipal units (8) of the Kleisthenis reform, from the Geofabrik extract
  of Greece; ``crete_area`` picks one by its Greek or English name;
* ``crete_landuse``: OSM's farmland, orchards, vineyards and greenhouses,
  which tell the olive groves from the scrub where the EU crop map cannot;
* ``crete_cadastre``: the Hellenic Cadastre's parcels, from the Region of
  Crete's WFS, where the cadastre is in operation;
* ``overture_buildings``: building footprints, OSM's and those Microsoft
  learnt from imagery, from Overture Maps.

Each OSM read is parsed once over the island and cached as parquet.
"""

from __future__ import annotations

import pathlib
import re
import unicodedata
import zipfile
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd

CRETE_CRS = "EPSG:2100"

#: Crete and its islets, lon0, lat0, lon1, lat1.
CRETE_BBOX = (23.3, 34.7, 26.5, 35.8)

PARTNER_ZIP_NAME = "GIS_Data_Crete_October_2026.zip"

#: The partner's contour lines (``Crete_Isolines.dwg``) as a GeoPackage, from
#: ``helpers/dwg_contours.py``, next to their package.
CONTOURS_NAME = "Crete_Isolines.gpkg"

#: The partner's layers by name: the normalised key of their zip (the
#: name before ``_Crete``, without ``_``, spaces or case).
PARTNER_LAYERS = {
    "hv_lines": "operatingpowernetwork",
    "roads": "roads",
    "natura2000": "natura",
    "protected_areas": "protectareas",
    "designated_areas": "designpas",
    "protected_area_zones": "pazones",
    "peripheral_zones": "perifareas",
    "ecological_corridors": "ecolcorr",
    "archaeological_sites": "archeologicalplaces",
    "monuments": "monumentshistoricalsites",
    "flood_zones": "floodzone",
    "lakes": "lakes",
    "rivers": "riverstream",
    "transitional_waters": "transwater",
    "coastal_waters": "coastwater",
    "bird_habitats": "birdshab",
    "critical_bird_habitats": "birdcrhab",
    "habitat_types": "habtypes",
    "species_habitats": "specieshab",
}

#: OSM land uses read for the parcels: what grows, and greenhouses.
OSM_LANDUSES = ("farmland", "orchard", "vineyard", "greenhouse_horticulture", "meadow",
                "plant_nursery", "allotments", "farmyard")


def _normalise(text):
    # The East halves are named with a Greek capital epsilon.
    text = str(text).replace("Ε", "E")
    return re.sub(r"[\s_]+", "", text).lower()


def partner_zip(path):
    """The partner package: ``path`` itself, or ``PARTNER_ZIP_NAME`` inside it."""
    path = pathlib.Path(path)
    if path.is_dir():
        path = path / PARTNER_ZIP_NAME
    if not path.exists():
        raise FileNotFoundError(f"the Crete partner package is not at {path}")
    return path


@lru_cache(maxsize=4)
def _partner_index(path):
    """{normalised key: [(inner zip, shapefile)]} of the partner package."""
    index = {}
    with zipfile.ZipFile(path) as outer:
        for name in outer.namelist():
            if not name.lower().endswith(".zip"):
                continue
            stem = pathlib.PurePosixPath(name).stem
            key = _normalise(stem.split("_Crete")[0] if "_Crete" in stem else stem)
            with zipfile.ZipFile(outer.open(name)) as inner:
                shapefiles = [m for m in inner.namelist() if m.lower().endswith(".shp")]
            for shp in shapefiles:
                index.setdefault(key, []).append((name, shp))
    return index


def partner_layer(path, layer, *, crs=CRETE_CRS):
    """
    One of the partner's layers (a key of ``PARTNER_LAYERS``, or a zip's
    normalised name): its East and West halves in one GeoDataFrame, with
    ``half`` (``"E"``/``"W"``) and 2D geometries, in ``crs``.
    """
    path = partner_zip(path)
    key = PARTNER_LAYERS.get(layer, layer)
    found = _partner_index(str(path)).get(key)
    if not found:
        raise KeyError(f"no layer {layer!r} in {path.name}")
    frames = []
    for inner, shp in found:
        frame = gpd.read_file(f"/vsizip//vsizip/{path}/{inner}/{shp}")
        frame["half"] = "W" if "_W" in pathlib.PurePosixPath(inner).stem else "E"
        frames.append(frame)
    out = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    out = out[out.geometry.notna() & ~out.geometry.is_empty]
    out = out.set_geometry(gpd.GeoSeries(
        [g if not g.has_z else _drop_z(g) for g in out.geometry], crs=out.crs))
    # 26 polygons of seven layers cross themselves, which makes GEOS fail on
    # any clip or overlay ("side location conflict"); repaired, areas kept.
    invalid = ~out.geometry.is_valid
    if invalid.any():
        import shapely

        out.loc[invalid, "geometry"] = shapely.make_valid(
            out.geometry[invalid].to_numpy(), method="structure", keep_collapsed=False)
    return out.to_crs(crs)


def _drop_z(geom):
    import shapely
    return shapely.force_2d(geom)


# ------------------------------------------------------------------ OSM

def _greece_pbf(osm_dir):
    from .grid_data import _hypercadaster, load_grid_sources, osm_subregion

    slug = osm_subregion(pilot="CRE", sources=load_grid_sources())
    pbf = pathlib.Path(osm_dir) / "pbf" / f"{slug.split('/')[-1]}-latest.osm.pbf"
    if not pbf.exists():
        pbf = _hypercadaster().downloaders.download_osm_pbf(str(osm_dir), slug,
                                                            skip_if_exists=True)
    return pathlib.Path(pbf)


def _crete_osm(osm_dir):
    from pyrosm import OSM
    return OSM(str(_greece_pbf(osm_dir)), bounding_box=list(CRETE_BBOX))


def simplify_name(name):
    """A name without accents, case, ``Δήμος``/``Δημοτική Ενότητα``/``Municipality of``."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    text = unicodedata.normalize("NFD", str(name))
    text = "".join(c for c in text if unicodedata.category(c) != "Mn").lower()
    text = re.sub(r"^(δημος|δημοτικη ενοτητα|municipality of|municipal unit of)\s+", "", text)
    text = re.sub(r"\s+(municipality|municipal unit)$", "", text)
    return re.sub(r"[\s\-]+", " ", text).strip()


def crete_boundaries(osm_dir, cache_dir):
    """
    The municipalities (``admin_level`` 7) and municipal units (8) of Crete
    in OSM, with ``name``, ``name_en``, ``admin_level`` and ``area_km2``, in
    EPSG:2100; cached as ``crete_boundaries.parquet``.
    """
    cache = pathlib.Path(cache_dir) / "crete_boundaries.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    boundaries = _crete_osm(osm_dir).get_boundaries(boundary_type="administrative",
                                                    extra_attributes=["name:en", "name:el"])
    boundaries = boundaries[boundaries["admin_level"].astype(str).isin(["7", "8"])]
    out = gpd.GeoDataFrame({
        "osm_id": boundaries["id"].astype(str).to_numpy(),
        "name": boundaries["name"].to_numpy(),
        "name_en": (boundaries["name:en"] if "name:en" in boundaries else
                    pd.Series([None] * len(boundaries))).to_numpy(),
        "admin_level": boundaries["admin_level"].astype(int).to_numpy(),
    }, geometry=boundaries.geometry.to_numpy(), crs="EPSG:4326").to_crs(CRETE_CRS)
    # Only those on the island (Greek Grid northings 3,800-3,980 km): the
    # box reaches Kythira and the Peloponnese's capes.
    out = out[out.geometry.representative_point().y.between(3_800_000, 3_980_000)]
    out["area_km2"] = out.geometry.area / 1e6
    out = out.sort_values(["admin_level", "name"]).reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


def crete_area(name, osm_dir, cache_dir, *, admin_level=None, min_similarity=0.8):
    """
    The boundary of a Cretan municipality or municipal unit by its name, in
    Greek or English, with or without accents (``"Φαιστός"``, ``"Phaistos"``,
    ``"Tympaki"``): a one-row GeoDataFrame. ``admin_level`` (7 or 8) settles a
    name both carry; the municipal unit is preferred otherwise only when no
    municipality has it.
    """
    from difflib import SequenceMatcher

    boundaries = crete_boundaries(osm_dir, cache_dir)
    if admin_level is not None:
        boundaries = boundaries[boundaries["admin_level"] == int(admin_level)]
    key = simplify_name(name)
    names = [(simplify_name(a), simplify_name(b)) for a, b in
             zip(boundaries["name"], boundaries["name_en"])]
    hit = boundaries[[key in pair for pair in names]]
    if hit.empty:
        # OSM's Greek names are genitive (Τυμπακίου for Τυμπάκι): the closest.
        score = np.array([max(SequenceMatcher(None, key, n).ratio() for n in pair)
                          for pair in names])
        if len(score) and score.max() >= min_similarity:
            hit = boundaries[score == score.max()]
    if hit.empty:
        known = ", ".join(sorted(boundaries["name_en"].dropna().astype(str))[:60])
        raise KeyError(f"no Cretan municipality or municipal unit named {name!r}; "
                       f"some known: {known}")
    return hit.sort_values("admin_level").iloc[[0]].reset_index(drop=True)


def crete_landuse(osm_dir, cache_dir):
    """
    OSM's agricultural land uses over Crete (``OSM_LANDUSES``) with
    ``landuse``, ``crop`` and ``trees`` tags, plus the buildings tagged
    ``greenhouse`` (as ``landuse="greenhouse_horticulture"``), in EPSG:2100;
    cached as ``crete_landuse.parquet``.
    """
    cache = pathlib.Path(cache_dir) / "crete_landuse.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    osm = _crete_osm(osm_dir)
    landuse = osm.get_landuse(custom_filter={"landuse": list(OSM_LANDUSES)},
                              extra_attributes=["trees", "crop", "produce"])
    frames = []
    if landuse is not None and len(landuse):
        frames.append(pd.DataFrame({
            "osm_id": landuse["id"].astype(str).to_numpy(),
            "landuse": landuse["landuse"].to_numpy(),
            "trees": landuse["trees"].to_numpy() if "trees" in landuse else None,
            "crop": landuse["crop"].to_numpy() if "crop" in landuse else None,
            "geometry": landuse.geometry.to_numpy()}))
    greenhouses = osm.get_buildings(custom_filter={"building": ["greenhouse"]})
    if greenhouses is not None and len(greenhouses):
        frames.append(pd.DataFrame({
            "osm_id": greenhouses["id"].astype(str).to_numpy(),
            "landuse": "greenhouse_horticulture", "trees": None, "crop": None,
            "geometry": greenhouses.geometry.to_numpy()}))
    if frames:
        out = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), geometry="geometry",
                               crs="EPSG:4326").to_crs(CRETE_CRS)
        out = out[out.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    else:
        out = gpd.GeoDataFrame({"osm_id": [], "landuse": [], "trees": [], "crop": []},
                               geometry=[], crs=CRETE_CRS)
    for column in ("trees", "crop"):
        out[column] = out[column].astype(object).where(out[column].notna(), None)
    out = out.reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


# ------------------------------------------------------------------ cadastre

#: The Region of Crete's GeoServer (gis.crete.gov.gr). Its WFS republishes the
#: Hellenic Cadastre's parcels where the cadastre is in operation - the cores
#: of Heraklion, Chania, Rethymno and Agios Nikolaos, and Gavdos in 2024 -
#: with no access constraints or fees; without legal force, as their
#: abstract says. The cadastre's own INSPIRE services (gis.ktimanet.gr) answer
#: 404 since at least November 2026.
CRETE_WFS = "https://gis.crete.gov.gr/geoserver/wfs"
CADASTRE_LAYER = "gisvec:tsp_pol_kaek_geotemachia_202405"


def crete_cadastre(cache_dir, *, layer=CADASTRE_LAYER, page=40_000, session=None,
                   timeout=600):
    """
    The cadastral parcels of Crete (``layer`` of ``CRETE_WFS``), the whole
    island in pages of ``page``: ``kaek`` (the parcel's 12-digit code) and
    the polygon, in EPSG:2100; cached as ``crete_cadastre_<layer>.parquet``
    (160,000 parcels, 15 s).
    """
    import io

    import requests

    from .utils import http_get

    cache = pathlib.Path(cache_dir) / f"crete_cadastre_{layer.split(':')[-1]}.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    session = session or requests.Session()
    pages = []
    start = 0
    while True:
        response = http_get(session, CRETE_WFS, timeout=timeout, params=dict(
            service="WFS", version="2.0.0", request="GetFeature", typeNames=layer,
            outputFormat="application/json", srsName=CRETE_CRS, sortBy="gid",
            count=page, startIndex=start))
        frame = gpd.read_file(io.BytesIO(response.content))
        pages.append(frame)
        if len(frame) < page:
            break
        start += page
    frame = pd.concat(pages, ignore_index=True)
    out = gpd.GeoDataFrame({"kaek": frame["kaek"].astype(str).to_numpy()},
                           geometry=frame.geometry.to_numpy(), crs=CRETE_CRS)
    out = out[out.geometry.notna() & ~out.geometry.is_empty].reset_index(drop=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache)
    return out


# ------------------------------------------------------------------ buildings

#: Overture Maps' public bucket: buildings merged from OSM and Microsoft's
#: footprints learnt from imagery (and others), as GeoParquet with a bbox
#: column read in place by DuckDB (ODbL / CDLA Permissive 2.0).
OVERTURE_BUCKET = "overturemaps-us-west-2"


def overture_release(session=None):
    """The latest Overture release in the bucket, e.g. ``"2026-10-21.0"``."""
    import requests

    from .utils import http_get

    session = session or requests.Session()
    response = http_get(session, f"https://{OVERTURE_BUCKET}.s3.amazonaws.com/", timeout=60,
                        params={"list-type": "2", "prefix": "release/", "delimiter": "/"})
    releases = re.findall(r"<Prefix>release/([^/<]+)/</Prefix>", response.text)
    if not releases:
        raise RuntimeError("no Overture release listed")
    return max(releases)


def overture_buildings(area, cache_dir, *, crs=CRETE_CRS, release=None):
    """
    Overture's buildings over ``area`` (a polygon in ``crs``): ``building_id``,
    ``source`` (``OpenStreetMap``, ``Microsoft ML Buildings`` ...), ``class``
    (``greenhouse``, ``house`` ... as OSM tags it), ``height``,
    ``num_floors``, ``roof_shape`` and the footprint, in ``crs``; cached per
    release and area under ``cache_dir`` (a minute for a municipality).
    """
    import hashlib

    import duckdb
    import shapely

    release = release or overture_release()
    area_ll = gpd.GeoSeries([area], crs=crs).to_crs(4326).iloc[0]
    digest = hashlib.sha1(f"{release}|{area_ll.wkb_hex}".encode()).hexdigest()[:12]
    cache = pathlib.Path(cache_dir) / f"overture_buildings_{release}_{digest}.parquet"
    if cache.exists():
        return gpd.read_parquet(cache)
    x0, y0, x1, y1 = area_ll.bounds
    con = duckdb.connect()
    con.execute("INSTALL spatial; LOAD spatial; INSTALL httpfs; LOAD httpfs; "
                "SET s3_region='us-west-2';")
    frame = con.execute(f"""
        SELECT id AS building_id, sources[1].dataset AS source, class, height, num_floors,
               roof_shape, ST_AsWKB(geometry) AS wkb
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
