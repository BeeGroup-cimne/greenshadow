# -*- coding: utf-8 -*-
"""
greenshadow.fvg_data

Friuli-Venezia Giulia's open territorial data, as the FVG pipeline reads it:
phase F9 of ``docs/pv_systems_costs_agrivoltaics_plan.md`` (§14.1).

Everything but the cadastre (``parcel_sources.italian_cadastral_parcels``)
comes from the region's GeoServer (IRDAT, ``serviziogc.regione.fvg.it``),
whose WFS serves GeoJSON in RDN2008 / UTM 33N (EPSG:6708):

* ``fvg_municipality``: the municipal boundary (``UNITA_AMM:COMUNI_FVG_2020``);
* ``fvg_lidar_tiles``: the tiles of the 2017-2020 LiDAR survey
  (``GRIGLIEGEO:QU_LAS_LIDAR_FVG``, IRDAT dataset 11647) and their flight
  date. The LAZ files themselves are downloaded from Eagle FVG, by hand;
  ``local_laz_paths`` finds them on disk and lists those still missing;
* ``fvg_protected_meadows``: the natural permanent meadows of regional law
  9/2005 (``SITI_PROT:PRATISTABILI``), which may not be ploughed or built on;
* ``fvg_permanent_crops``: vineyards and orchards of the regional technical
  map (CTRN 1:5000, first edition, flown 1997-2003);
* ``fvg_substation_areas``: the area each primary substation (cabina
  primaria) serves (``CER:AREECONVENZIONALI_CP``, GSE's conventional areas);
* ``fvg_critical_municipalities``: the municipalities with connection
  problems (``CER:COMUNI_CRITICI``);
* ``fvg_pv_projects``: PV and agrivoltaic plants authorised or being
  authorised under the regional single energy authorisation (AUE), with
  their perimeter and power (``RIS_ENERG:imp_ftv_agriftv``).

Each layer is cached under ``cache_dir`` as a GeoParquet named after the
layer and the bounding box or filter asked for.
"""

import hashlib
import os
import pathlib
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd

FVG_WFS = "https://serviziogc.regione.fvg.it/geoserver/ows"
FVG_CRS = "EPSG:6708"

LAYERS = {
    "municipalities": "UNITA_AMM:COMUNI_FVG_2020",
    "lidar_tiles": "GRIGLIEGEO:QU_LAS_LIDAR_FVG",
    "protected_meadows": "SITI_PROT:PRATISTABILI",
    "vineyards": "USO_SUOLO:VIGNETI_CTRN_ED1",
    "orchards": "USO_SUOLO:FRUTTETI_CTRN_ED1",
    "substation_areas": "CER:AREECONVENZIONALI_CP",
    "critical_municipalities": "CER:COMUNI_CRITICI",
    "pv_projects": "RIS_ENERG:imp_ftv_agriftv",
}

#: CTRN orchard codes: poplar plantations (``PIOPPETO``) are wood, not fruit.
CTRN_ORCHARD_NAMES = {"FRUTTETO", "OLIVETO", "FRUTTETO/OLIVETO"}

_PAGE = 5000


def http_get(session, url, params, timeout, attempts=4, wait_s=10.0):
    """
    A GET that retries what the Italian services do now and then: time out,
    drop the connection or the response half-way, answer 5xx.
    """
    import time

    import requests

    for attempt in range(attempts):
        try:
            response = session.get(url, params=params, timeout=timeout)
            if response.status_code < 500:
                response.raise_for_status()
                return response
            error = requests.HTTPError(f"{response.status_code} from {url}")
        except (requests.Timeout, requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError) as exc:
            error = exc
        if attempt + 1 < attempts:
            time.sleep(wait_s * (attempt + 1))
    raise error


def _bbox(area, buffer_m):
    """``"x0,y0,x1,y1,EPSG:6708"`` - east before north, as GeoServer reads it."""
    geometry = gpd.GeoSeries([area], crs=FVG_CRS) if not hasattr(area, "crs") else area
    bounds = geometry.to_crs(FVG_CRS).buffer(buffer_m).total_bounds
    return ",".join(f"{v:.1f}" for v in bounds) + f",{FVG_CRS}"


def fvg_layer(layer, *, area=None, buffer_m=0.0, cql=None, cache_dir=None, session=None,
              refresh=False, timeout=180):
    """
    One layer of the regional WFS (a key of ``LAYERS`` or a type name), in
    EPSG:6708: within ``buffer_m`` of ``area`` (a GeoSeries/GeoDataFrame, or
    a shapely geometry in EPSG:6708), or matching the CQL filter ``cql`` -
    one or the other, as GeoServer takes them. Paged by 5,000 features.
    """
    if area is not None and cql:
        raise ValueError("GeoServer takes a bbox or a CQL filter, not both")
    name = LAYERS.get(layer, layer)
    bbox = _bbox(area, buffer_m) if area is not None else None
    path = None
    if cache_dir is not None:
        key = hashlib.sha1(f"{name}|{bbox}|{cql}".encode()).hexdigest()[:12]
        path = pathlib.Path(cache_dir) / f"{name.replace(':', '__')}_{key}.parquet"
        if path.exists() and not refresh:
            return gpd.read_parquet(path)

    import requests
    session = session or requests.Session()
    params = {"service": "WFS", "version": "2.0.0", "request": "GetFeature",
              "typeNames": name, "outputFormat": "application/json", "count": _PAGE}
    if bbox:
        params["bbox"] = bbox
    if cql:
        params["cql_filter"] = cql
    pages, start = [], 0
    while True:
        response = http_get(session, FVG_WFS, dict(params, startIndex=start), timeout)
        page = gpd.read_file(response.text) if response.text.strip() else gpd.GeoDataFrame()
        pages.append(page)
        if len(page) < _PAGE:
            break
        start += _PAGE
    frame = pd.concat(pages, ignore_index=True)
    if len(frame) and "geometry" in frame:
        frame = gpd.GeoDataFrame(frame, geometry="geometry").set_crs(FVG_CRS,
                                                                     allow_override=True)
    else:
        frame = gpd.GeoDataFrame(geometry=gpd.GeoSeries([], crs=FVG_CRS))
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if len(frame):
            frame.to_parquet(path)
    return frame


def _empty(columns):
    return gpd.GeoDataFrame({c: [] for c in columns}, geometry=gpd.GeoSeries([], crs=FVG_CRS))


def fvg_municipality(name=None, *, istat=None, cache_dir=None):
    """
    The boundary of one FVG municipality, by ``name`` (``"Pradamano"``) or
    ISTAT code (``"030080"``), as a one-row GeoDataFrame in EPSG:6708 with
    ``municipality``, ``istat_code`` and ``cadastral_code`` (Belfiore, the
    first letters of every cadastral parcel's reference).
    """
    if istat is not None:
        cql = f"COD_ISTAT='{istat}'"
    elif name is not None:
        cql = f"NOME='{name.upper().replace(chr(39), chr(39) * 2)}'"
    else:
        raise ValueError("give a name or an ISTAT code")
    frame = fvg_layer("municipalities", cql=cql, cache_dir=cache_dir)
    if frame.empty:
        raise KeyError(f"no FVG municipality {name or istat!r}")
    out = gpd.GeoDataFrame({
        "municipality": frame["NOME"].str.title(),
        "istat_code": frame["COD_ISTAT"].astype(str),
        "cadastral_code": frame["COD_CATASTALE"].astype(str),
    }, geometry=frame.geometry.to_numpy(), crs=FVG_CRS)
    return out.iloc[[0]].reset_index(drop=True)


def fvg_lidar_tiles(area, *, buffer_m=0.0, cache_dir=None):
    """
    The LiDAR tiles over ``area`` and ``buffer_m`` around it: ``tile`` (the
    LAZ file's code, e.g. ``D4605513285_005005``), ``flight_date`` and the
    tile's footprint, in EPSG:6708.
    """
    frame = fvg_layer("lidar_tiles", area=area, buffer_m=buffer_m, cache_dir=cache_dir)
    if frame.empty:
        return _empty(("tile", "flight_date"))
    region = _union(area, buffer_m)
    frame = frame[frame.intersects(region)]
    dates = pd.to_datetime(frame["DATE_VOLO"].astype(str).str.split(" - ").str[0],
                           format="%Y%m%d", errors="coerce")
    return gpd.GeoDataFrame({"tile": frame["CODICE_LAS"].astype(str).to_numpy(),
                             "flight_date": dates.to_numpy()},
                            geometry=frame.geometry.to_numpy(), crs=FVG_CRS)


def _union(area, buffer_m=0.0):
    if hasattr(area, "crs"):
        return area.to_crs(FVG_CRS).buffer(buffer_m).union_all()
    return area.buffer(buffer_m)


def local_laz_paths(tiles, laz_dir, *, missing_path=None):
    """
    ``(paths, missing)``: the LAZ/LAS files under ``laz_dir`` whose name
    contains one of ``tiles``' codes, and the codes not found. With
    ``missing_path`` the missing ones are written there as CSV - the list to
    download from Eagle FVG ("Rilievo LIDAR RAFVG 2017-2020").
    """
    codes = list(tiles["tile"])
    found = {}
    if laz_dir is not None and os.path.isdir(laz_dir):
        for root, _, files in os.walk(laz_dir):
            for file in files:
                if not file.lower().endswith((".laz", ".las")):
                    continue
                for code in codes:
                    if code in file:
                        found.setdefault(code, os.path.join(root, file))
    missing = [code for code in codes if code not in found]
    if missing_path is not None:
        frame = tiles[tiles["tile"].isin(missing)]
        pd.DataFrame({"tile": frame["tile"], "flight_date": frame["flight_date"],
                      "centre_x": frame.geometry.centroid.x.round(1),
                      "centre_y": frame.geometry.centroid.y.round(1)}).to_csv(
            missing_path, index=False)
    return [found[code] for code in codes if code in found], missing


def fvg_acquisition_date(tiles):
    """The median flight date of ``tiles`` (``fvg_lidar_tiles``), or None."""
    dates = pd.to_datetime(tiles["flight_date"]).dropna()
    return dates.sort_values().iloc[len(dates) // 2].date() if len(dates) else None


def fvg_protected_meadows(area, *, buffer_m=0.0, cache_dir=None):
    """The natural permanent meadows of LR 9/2005 (``PRATISTABILI``), in EPSG:6708."""
    frame = fvg_layer("protected_meadows", area=area, buffer_m=buffer_m, cache_dir=cache_dir)
    if frame.empty:
        return _empty(("ID_PS",))
    keep = [c for c in ("ID_PS", "TIPOLOGIA_PRATIVA", "PRATO_TUTELATO", "SITO_NATURA_2000",
                        "DATA_AGG") if c in frame]
    return frame[keep + [frame.geometry.name]]


def fvg_permanent_crops(area, *, buffer_m=0.0, cache_dir=None):
    """
    Vineyards and orchards of the CTRN 1:5000 (first edition), as
    ``crop_group`` ``"vineyard"`` / ``"stone_fruit"`` polygons with their
    ``survey_date``; poplar plantations are left out.
    """
    parts = []
    for layer, crop in (("vineyards", "vineyard"), ("orchards", "stone_fruit")):
        frame = fvg_layer(layer, area=area, buffer_m=buffer_m, cache_dir=cache_dir)
        if frame.empty:
            continue
        if layer == "orchards":
            frame = frame[frame["NOME"].astype(str).str.upper().isin(CTRN_ORCHARD_NAMES)]
        parts.append(gpd.GeoDataFrame({
            "crop_group": crop,
            "survey_date": pd.to_datetime(frame["DATA_VOLO"], errors="coerce").to_numpy(),
        }, geometry=frame.geometry.to_numpy(), crs=FVG_CRS))
    if not parts:
        return _empty(("crop_group", "survey_date"))
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=FVG_CRS)


def fvg_substation_areas(area, *, buffer_m=0.0, cache_dir=None):
    """
    The area of each primary substation around ``area``: ``cp_area`` (GSE's
    code), ``operator`` (the distributor), in EPSG:6708.
    """
    frame = fvg_layer("substation_areas", area=area, buffer_m=buffer_m, cache_dir=cache_dir)
    if frame.empty:
        return _empty(("cp_area", "operator"))
    return gpd.GeoDataFrame({"cp_area": frame["AC_CODICE"].astype(str).to_numpy(),
                             "operator": frame["GESTORE"].astype(str).to_numpy()},
                            geometry=frame.geometry.to_numpy(), crs=FVG_CRS)


def fvg_critical_municipalities(*, cache_dir=None):
    """Every FVG municipality and whether connecting there is critical (``critical``)."""
    frame = fvg_layer("critical_municipalities", cache_dir=cache_dir)
    return gpd.GeoDataFrame({"municipality": frame["NOME"].str.title(),
                             "critical": frame["ID"].astype(int).eq(1).to_numpy()},
                            geometry=frame.geometry.to_numpy(), crs=FVG_CRS)


def fvg_pv_projects(area, *, buffer_m=0.0, cache_dir=None):
    """
    PV and agrivoltaic plants authorised or under authorisation (AUE) around
    ``area``: ``project``, ``kind`` (``"pv_field"`` / ``"agrivoltaic"``),
    ``peak_kwp``, ``status`` (``autorizzato``, ``in corso`` ...),
    ``area_m2`` and the decree's link, in EPSG:6708.
    """
    frame = fvg_layer("pv_projects", area=area, buffer_m=buffer_m, cache_dir=cache_dir)
    if frame.empty:
        return _empty(("project", "kind", "peak_kwp", "status", "area_m2", "decree"))
    kinds = frame["tipo"].astype(str).str.lower().map(
        {"agrivoltaico": "agrivoltaic", "fotovoltaico": "pv_field"})
    return gpd.GeoDataFrame({
        "project": frame["nome_progetto"].astype(str).to_numpy(),
        "kind": kinds.to_numpy(),
        "peak_kwp": pd.to_numeric(frame["potenza_elettrica_picco"], errors="coerce").to_numpy(),
        "status": frame["stato"].astype(str).to_numpy(),
        "area_m2": pd.to_numeric(frame["superficie_occupata"], errors="coerce").to_numpy(),
        "decree": frame["decreto"].astype(str).str.strip().replace("None", None).to_numpy(),
    }, geometry=frame.geometry.to_numpy(), crs=FVG_CRS)


def overlap_share(parcels, polygons):
    """The share of each parcel's area that ``polygons`` cover, 0 to 1."""
    if polygons is None or not len(polygons):
        return np.zeros(len(parcels))
    cover = polygons.to_crs(parcels.crs).union_all()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inside = parcels.geometry.intersection(cover).area.to_numpy()
    area = parcels.geometry.area.to_numpy()
    return np.where(area > 0, np.clip(inside / np.where(area > 0, area, 1.0), 0.0, 1.0), 0.0)
