# -*- coding: utf-8 -*-
"""
greenshadow.pt_data

Mainland Portugal's area and terrain sources, as the Portuguese pipeline
reads them (``pipelines/portugal.py``):

* ``caop_area``: a freguesia or a concelho of the official administrative
  map (CAOP 2025), from DGT's public ArcGIS service;
* ``download_dgt_lidar``: the national LiDAR survey's LAZ tiles over an area,
  from DGT's data centre (CDD, https://cdd.dgterritorio.gov.pt). The CDD
  has no public API yet; this runs the community downloader ``dgtcd_downer``
  (https://github.com/qgispt/dgtcd_downer, GPL-2.0, not part of greenshadow)
  as a separate program, with the user's CDD account;
* ``laz_index`` / ``laz_paths_over``: the LAZ files on disk and the ones
  over an area, from their headers - whatever their names.

Everything is in PT-TM06 / ETRS89 (EPSG:3763), the LiDAR's own system.
"""

import json
import os
import pathlib
import subprocess
import sys

import geopandas as gpd
import pandas as pd
import shapely

from .utils import http_get

PT_CRS = "EPSG:3763"

#: CAOP 2025 on DGT's ArcGIS: freguesias (layer 7) and municipalities.
CAOP_FREGUESIAS = ("https://infogeo.dgterritorio.gov.pt/arcgis/rest/services/Hosted/"
                   "FreguesiaCAOP2025/FeatureServer/7/query")

#: Where the user's copy of dgtcd_downer.py is, and their CDD account.
DOWNER_VARIABLE = "DGTCD_DOWNER"
USERNAME_VARIABLE = "DGT_CDD_USERNAME"
PASSWORD_VARIABLE = "DGT_CDD_PASSWORD"
DOWNER_URL = "https://github.com/qgispt/dgtcd_downer"


def _quote(text):
    return "'" + str(text).replace("'", "''") + "'"


def caop_area(municipality, freguesia=None, *, crs=PT_CRS, cache_dir=None, session=None,
              timeout=120):
    """
    The area of a concelho (``municipality``, e.g. ``"Avis"``) or of one of
    its freguesias (``freguesia``: its simplified name, ``"Ervedal"``, or its
    DTMNFR code, ``"120305"``), from CAOP 2025: a one-row GeoDataFrame with
    ``municipality``, ``freguesia`` (None for a whole concelho), ``code`` and
    ``area_ha``, in ``crs``.
    """
    cache = None
    if cache_dir is not None:
        key = f"{municipality}_{freguesia or 'all'}".replace(" ", "_")
        cache = pathlib.Path(cache_dir) / f"caop2025_{key}.gpkg"
        if cache.exists():
            return gpd.read_file(cache).to_crs(crs)

    import requests
    session = session or requests.Session()
    where = f"municipio={_quote(municipality)}"
    if freguesia is not None:
        field = "dtmnfr" if str(freguesia).isdigit() else "designacao_simplificada"
        where += f" AND {field}={_quote(freguesia)}"
    response = http_get(session, CAOP_FREGUESIAS, {
        "where": where, "outFields": "dtmnfr,freguesia,designacao_simplificada,municipio,area_ha",
        "outSR": 3763, "f": "geojson"}, timeout)
    frame = gpd.read_file(response.text)
    if frame.empty:
        raise KeyError(f"CAOP 2025 has no {freguesia + ' in ' if freguesia else ''}"
                       f"{municipality!r}")
    frame = frame.set_crs(PT_CRS, allow_override=True)
    if freguesia is None:
        out = gpd.GeoDataFrame({"municipality": [municipality], "freguesia": [None],
                                "code": [str(frame["dtmnfr"].iloc[0])[:4]],
                                "area_ha": [float(frame["area_ha"].sum())]},
                               geometry=[frame.union_all()], crs=PT_CRS)
    else:
        row = frame.iloc[[0]]
        out = gpd.GeoDataFrame({"municipality": [municipality],
                                "freguesia": row["designacao_simplificada"].to_numpy(),
                                "code": row["dtmnfr"].astype(str).to_numpy(),
                                "area_ha": row["area_ha"].astype(float).to_numpy()},
                               geometry=row.geometry.to_numpy(), crs=PT_CRS)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_file(cache, driver="GPKG")
    return out.to_crs(crs)


# ------------------------------------------------------------------ LAZ on disk

def laz_index(laz_dir, *, cache_name="laz_index.json"):
    """
    Every LAZ/LAS file under ``laz_dir`` with its extent (from its header) and
    point count, as a GeoDataFrame of boxes in the files' own CRS - read once
    per file and kept in ``laz_dir/laz_index.json``; ``laz_crs`` is the CRS
    the header declares, if any.
    """
    import laspy

    laz_dir = pathlib.Path(laz_dir)
    cache_path = laz_dir / cache_name
    cached = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    rows, changed = [], False
    for path in sorted(laz_dir.rglob("*")):
        if path.suffix.lower() not in (".laz", ".las"):
            continue
        key = str(path.relative_to(laz_dir))
        stat = path.stat()
        entry = cached.get(key)
        if entry is None or entry.get("size") != stat.st_size:
            with laspy.open(path) as reader:
                header = reader.header
                crs = header.parse_crs()
                entry = {"size": stat.st_size, "bounds": [header.mins[0], header.mins[1],
                                                          header.maxs[0], header.maxs[1]],
                         "points": int(header.point_count),
                         "crs": crs.to_string() if crs is not None else None}
            cached[key] = entry
            changed = True
        rows.append({"path": str(path), "points": entry["points"], "laz_crs": entry["crs"],
                     "geometry": shapely.box(*entry["bounds"])})
    if changed:
        cache_path.write_text(json.dumps(cached))
    return gpd.GeoDataFrame(rows, geometry="geometry") if rows else \
        gpd.GeoDataFrame({"path": [], "points": [], "laz_crs": []}, geometry=[])


def laz_paths_over(area, laz_dir, *, buffer_m=0.0, crs=PT_CRS):
    """
    The LAZ files under ``laz_dir`` whose extent meets ``area`` (a polygon in
    ``crs``) and ``buffer_m`` around it, and the share of that region they
    cover: ``(paths, coverage)``.
    """
    index = laz_index(laz_dir)
    if index.empty:
        return [], 0.0
    index = index.set_crs(crs, allow_override=True)
    region = area.buffer(buffer_m)
    over = index[index.intersects(region)]
    covered = over.union_all().intersection(region).area / region.area if len(over) else 0.0
    return list(over["path"]), float(covered)


# ------------------------------------------------------------------ download

def download_dgt_lidar(area, laz_dir, *, buffer_m=0.0, crs=PT_CRS, collections=("LAZ",),
                       downer=None, delay_s=5.0, workers=1):
    """
    Download the CDD's ``collections`` (``"LAZ"``; also ``"MDS-50cm"``,
    ``"MDT-50cm"`` ...) over ``area`` (a polygon in ``crs``) and ``buffer_m``
    around it into ``laz_dir``, with the community downloader
    ``dgtcd_downer`` run as a separate program. Files already there are
    skipped by it.

    ``downer`` is the path of ``dgtcd_downer.py`` (default: the
    ``DGTCD_DOWNER`` environment variable); the CDD account comes from
    ``DGT_CDD_USERNAME`` and ``DGT_CDD_PASSWORD``, handed to the program in
    its environment, never on its command line. The program downloads every
    tile in the bounding box of the region, not only those touching it.
    Returns the downloader's summary (``downloaded``, ``skipped``,
    ``failed``).
    """
    downer = downer or os.environ.get(DOWNER_VARIABLE)
    if not downer or not os.path.exists(downer):
        raise FileNotFoundError(
            f"the DGT LiDAR is downloaded with dgtcd_downer ({DOWNER_URL}): clone it and put "
            f"the path of dgtcd_downer.py in {DOWNER_VARIABLE}, or put the LAZ tiles in "
            f"{laz_dir} by hand")
    missing = [v for v in (USERNAME_VARIABLE, PASSWORD_VARIABLE) if not os.environ.get(v)]
    if missing:
        raise RuntimeError(f"the CDD needs an account (https://cdd.dgterritorio.gov.pt): "
                           f"set {' and '.join(missing)}")
    region = gpd.GeoSeries([area.buffer(buffer_m)], crs=crs).to_crs(4326)
    bbox = [round(float(v), 6) for v in region.total_bounds]
    os.makedirs(laz_dir, exist_ok=True)
    # The downloader's own Python entry point, in a child process: its
    # licence keeps it a separate program, and the password stays out of argv.
    script = (
        "import json, os, sys\n"
        f"sys.path.insert(0, {str(pathlib.Path(downer).resolve().parent)!r})\n"
        "from dgtcd_downer import download\n"
        f"result = download(bbox={bbox!r}, username=os.environ[{USERNAME_VARIABLE!r}],\n"
        f"                  password=os.environ[{PASSWORD_VARIABLE!r}],\n"
        f"                  collections={list(collections)!r}, output_dir={str(laz_dir)!r},\n"
        f"                  delay={float(delay_s)!r}, workers={int(workers)!r})\n"
        "print('RESULT ' + json.dumps(result))\n")
    process = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                             env=os.environ.copy())
    lines = [line for line in process.stdout.splitlines() if line.startswith("RESULT ")]
    if process.returncode != 0 or not lines:
        tail = (process.stderr or process.stdout).strip().splitlines()[-5:]
        raise RuntimeError("dgtcd_downer failed: " + " | ".join(tail))
    return json.loads(lines[-1][len("RESULT "):])


def lidar_survey_dates(paths):
    """The creation dates in the LAZ headers of ``paths`` (``pd.Series``), when they carry one."""
    import laspy

    dates = []
    for path in paths:
        with laspy.open(path) as reader:
            date = reader.header.creation_date
        if date is not None:
            dates.append(pd.Timestamp(date))
    return pd.Series(dates, dtype="datetime64[ns]")
