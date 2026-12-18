# -*- coding: utf-8 -*-
"""
greenshadow.hellenic_cadastre

The Hellenic Cadastre's parcels where the cadastre is in operation
(«Γεωτεμάχια, όρια και ΚΑΕΚ των περιοχών του λειτουργούντος
Κτηματολογίου»), from data.gov.gr: one zipped shapefile per region, in the
Greek Grid (EPSG:2100), with each parcel's ``KAEK`` (its 12-digit code) and
the date it was last updated. The edition of 14 December 2026 holds 1.59
million parcels in Crete, the farmland included; the Region of Crete's WFS
(``crete_data.crete_cadastre``) had 160,000, the towns only.

Terms (https://www.ktimatologio.gr/oroi-xrisis): free to reproduce citing
«Πηγή δεδομένων: Ν.Π.Δ.Δ. ΕΛΛΗΝΙΚΟ ΚΤΗΜΑΤΟΛΟΓΙΟ»; not to be altered or
resold.

    from greenshadow import hellenic_cadastre
    parcels = hellenic_cadastre.cadastre_parcels(area, "/mnt/data2/greenshadow/greece_cadastre",
                                                 region="kritis", area_crs="EPSG:2100")
"""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import zipfile

import geopandas as gpd
import shapely

from .logging_utils import info, warning

#: The data.gov.gr dataset (CKAN) and its API.
DATASET = "17226281-9e0f-431f-b1a3-c9e807cdd3cd"
CKAN_API = "https://data.gov.gr/api/3/action/package_show"
GREEK_GRID = "EPSG:2100"

#: The dataset's regions: the key of each file (``periferia_<key>.zip``) and
#: its English name.
REGIONS = {
    "anatolikis_makedonias_kai_thrakis": "Eastern Macedonia and Thrace",
    "attikis": "Attica",
    "ditikis_elladas": "Western Greece",
    "ditikis_makedonias": "Western Macedonia",
    "ionion_nison": "Ionian Islands",
    "ipirou": "Epirus",
    "kentrikis_makedonias": "Central Macedonia",
    "kritis": "Crete",
    "notiou_egaiou": "South Aegean",
    "peloponnisou": "Peloponnese",
    "stereas_elladas": "Central Greece",
    "thessalias": "Thessaly",
    "voriou_egaiou": "North Aegean",
}


def cadastre_resources(session=None, timeout=60):
    """
    The dataset's files by region key: ``{key: {"url", "last_modified",
    "size", "name"}}``, as data.gov.gr lists them now.
    """
    import requests

    from .utils import http_get

    session = session or requests.Session()
    response = http_get(session, CKAN_API, params={"id": DATASET}, timeout=timeout)
    out = {}
    for resource in response.json()["result"]["resources"]:
        stem = resource["url"].rsplit("/", 1)[-1]
        if stem.startswith("periferia_") and stem.endswith(".zip"):
            out[stem[len("periferia_"):-len(".zip")]] = {
                "url": resource["url"], "last_modified": resource.get("last_modified"),
                "size": resource.get("size"), "name": resource.get("name")}
    return out


def download_region(region, cache_dir, *, session=None, check_days=7.0, timeout=1800):
    """
    The region's zip, ``{cache_dir}/periferia_<region>.zip``, downloaded
    again when data.gov.gr has a newer edition; the listing is asked at most
    every ``check_days``. Offline, the zip on disk is used.
    """
    import requests

    if region not in REGIONS:
        raise ValueError(f"Unknown region {region!r}: one of {', '.join(REGIONS)}")
    cache_dir = pathlib.Path(cache_dir)
    path = cache_dir / f"periferia_{region}.zip"
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    now = dt.datetime.now(dt.timezone.utc)
    if path.exists() and meta.get("checked"):
        age = now - dt.datetime.fromisoformat(meta["checked"])
        if age.total_seconds() < check_days * 86400:
            return path
    session = session or requests.Session()
    try:
        resource = cadastre_resources(session)[region]
    except Exception as exc:
        if path.exists():
            warning(f"Hellenic Cadastre: no listing from data.gov.gr ({exc}); "
                    f"using {path.name} on disk")
            return path
        raise
    if not (path.exists() and meta.get("last_modified") == resource["last_modified"]):
        size = f", {resource['size'] / 1e6:,.0f} MB" if resource.get("size") else ""
        info(f"Downloading the Hellenic Cadastre's parcels of {REGIONS[region]}{size}...")
        cache_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".zip.part")
        with session.get(resource["url"], stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with open(partial, "wb") as fh:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    fh.write(chunk)
        os.replace(partial, path)
        meta = {"last_modified": resource["last_modified"], "url": resource["url"],
                "name": resource["name"]}
    meta["checked"] = now.isoformat()
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return path


def cadastre_parcels(area, cache_dir, *, region, area_crs="EPSG:4326", crs=GREEK_GRID,
                     session=None, check_days=7.0):
    """
    The cadastral parcels that touch ``area`` (a shapely geometry in
    ``area_crs``), in ``crs``: ``kaek``, ``updated`` (the date of the
    parcel's last update) and the polygon. The region's zip is downloaded
    (``download_region``) and read in place, by the area's bounding box
    (about 12 s for a municipal unit of Crete).
    """
    import pyogrio

    path = download_region(region, cache_dir, session=session, check_days=check_days)
    with zipfile.ZipFile(path) as archive:
        shp = next(n for n in archive.namelist() if n.lower().endswith(".shp"))
    source = f"/vsizip/{path}/{shp}"
    area = gpd.GeoSeries([area], crs=area_crs).to_crs(GREEK_GRID).iloc[0]
    frame = pyogrio.read_dataframe(source, bbox=tuple(area.bounds))
    if frame.crs is None:
        frame = frame.set_crs(GREEK_GRID)
    frame = frame[frame.geometry.notna() & ~frame.geometry.is_empty]
    # A few rings cross themselves (37 of Heraklion's 49,125): repaired into
    # polygons, or no overlay with them would run.
    invalid = (~frame.geometry.is_valid).to_numpy()
    if invalid.any():
        geometry = frame.geometry.values.copy()
        geometry[invalid] = shapely.make_valid(geometry[invalid], method="structure",
                                               keep_collapsed=False)
        frame = frame.set_geometry(geometry)
        frame = frame[~frame.geometry.is_empty]
    frame = frame[frame.intersects(area)]
    columns = {c.lower(): c for c in frame.columns}
    dates = [c for c in frame.columns if c not in (columns.get("kaek"), frame.geometry.name)]
    out = gpd.GeoDataFrame(
        {"kaek": frame[columns["kaek"]].astype(str).to_numpy(),
         "updated": frame[dates[0]].to_numpy() if dates else None},
        geometry=frame.geometry.to_numpy(), crs=frame.crs)
    return out.to_crs(crs).reset_index(drop=True)

