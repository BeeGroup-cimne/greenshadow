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
  which tell the olive groves from the scrub where the EU crop map cannot.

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
