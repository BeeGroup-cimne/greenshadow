# -*- coding: utf-8 -*-
"""
greenshadow.pt_data

Mainland Portugal's area, terrain and imagery sources, as the Portuguese
pipeline reads them (``pipelines/portugal.py``):

* ``caop_area``: a freguesia or a concelho of the official administrative
  map (CAOP 2025), from DGT's public ArcGIS service;
* the data centre of the Direção-Geral do Território (CDD,
  https://cdd.dgterritorio.gov.pt, CC BY 4.0, "Informação geográfica
  cedida pela Direção-Geral do Território"), read by ``CDDClient``:

  - the national LiDAR survey (flown 2024, ~12 points/m²): 1 km LAZ tiles
    (``LAZ``, LAS 1.4 in PT-TM06, standard ASPRS classes: 2 ground, 3-5
    vegetation, 6 buildings) and the surface and terrain models made from
    it (``MDS-50cm``, ``MDT-50cm``, ``MDS-2m``, ``MDT-2m``, float32
    GeoTIFFs, NoData -999), fetched by ``download_dgt_lidar``. Tile ids end
    in the month of the flight (``LO-220180-04-2024``); the headers'
    creation date is that of the processing, months later, so
    ``lidar_survey_dates`` reads the GPS time of the points;
  - the orthophotos (``ORTOS-{year}``: 1995 to 2025, 25 cm from 2018, not
    every year over all the territory): cloud-optimised GeoTIFFs of
    8 x 5 km sheets, red, green, blue, near-infrared and alpha, read a
    window at a time by ``orthophoto.dgt_orthophoto``;
  - the building map made from the LiDAR (``MAPACONST-2024``, one national
    GeoPackage of 4.2 million footprints), listed but not downloadable in
    November 2026 ("S3 client not configured");

* ``laz_index`` / ``laz_paths_over``: the LAZ files on disk and the ones
  over an area, from their headers - whatever their names.

The CDD is a STAC API (``CDD_SEARCH``) behind a login: a free account,
read from the environment (``USERNAME_VARIABLES``, ``PASSWORD_VARIABLE``).
There is no token or key yet, so ``CDDClient`` signs in through the web
site's login form, as a browser would, and keeps the session cookies. Every
asset link a search returns is good for one request, which answers with a
redirect to a presigned object-store URL valid for an hour (GET only,
range requests allowed): a file is asked for afresh by its item id
(``CDDClient.locate``) just before it is fetched. The endpoints and the
login were learnt from the community downloader dgtcd_downer
(https://github.com/qgispt/dgtcd_downer); none of its code is used.

Everything is in PT-TM06 / ETRS89 (EPSG:3763), the LiDAR's own system.
"""

import html
import json
import os
import pathlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box, shape

from .utils import UA, http_get

PT_CRS = "EPSG:3763"

#: CAOP 2025 on DGT's ArcGIS: freguesias (layer 7) and municipalities.
CAOP_FREGUESIAS = ("https://infogeo.dgterritorio.gov.pt/arcgis/rest/services/Hosted/"
                   "FreguesiaCAOP2025/FeatureServer/7/query")

#: The CDD account: the first username variable set, and the password.
USERNAME_VARIABLES = ("DGT_CDD_USERNAME", "DGT_CDD_USER")
PASSWORD_VARIABLE = "DGT_CDD_PASSWORD"

CDD = "https://cdd.dgterritorio.gov.pt"
CDD_SEARCH = CDD + "/dgt-be/v1/search"
CDD_LOGIN = ("https://auth.cdd.dgterritorio.gov.pt/realms/dgterritorio/"
             "protocol/openid-connect/auth")
CDD_CLIENT_ID = "aai-oidc-dgt"

LIDAR_COLLECTIONS = ("LAZ", "MDS-50cm", "MDT-50cm", "MDS-2m", "MDT-2m")
EXTENSIONS = {"application/vnd.laszip": ".laz", "image/tiff": ".tif",
              "application/geopackage": ".gpkg"}
#: Flight window of each orthophoto edition, from its SNIG metadata (only
#: per lot of the territory, not per sheet).
ORTHO_FLIGHTS = {2025: ("2025-03-29", "2025-07-26")}
# The session is renewed before the web site's (some 30 minutes) runs out.
SESSION_MAX_AGE_S = 20 * 60
GPS_EPOCH = pd.Timestamp("1980-01-06")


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


# ------------------------------------------------------------------ CDD

def cdd_credentials():
    """``(user, password)`` of the CDD account, or None if unset."""
    user = next((os.environ[v] for v in USERNAME_VARIABLES if os.environ.get(v)), None)
    password = os.environ.get(PASSWORD_VARIABLE)
    return (user, password) if user and password else None


class _LoginForm(HTMLParser):
    """The action and hidden fields of the Keycloak login form."""

    def __init__(self):
        super().__init__()
        self.action, self.fields, self._inside = None, {}, False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "form" and attrs.get("id") == "kc-form-login":
            self._inside, self.action = True, attrs.get("action")
        elif tag == "input" and self._inside and attrs.get("type") == "hidden" and attrs.get("name"):
            self.fields[attrs["name"]] = attrs.get("value") or ""

    def handle_endtag(self, tag):
        if tag == "form":
            self._inside = False


class CDDClient:
    """
    A signed-in session on the data centre: STAC searches and the
    presigned URL of an item's asset. Thread-safe; downloads themselves
    need no session (``cdd_download``).
    """

    def __init__(self, user=None, password=None, *, session_factory=None, timeout=60):
        if user is None or password is None:
            credentials = cdd_credentials()
            if credentials is None:
                raise RuntimeError(f"The CDD needs an account ({CDD}): set "
                                   f"{USERNAME_VARIABLES[0]} and {PASSWORD_VARIABLE}")
            user, password = credentials
        if session_factory is None:
            import requests
            session_factory = requests.Session
        self._credentials = (user, password)
        self._session_factory = session_factory
        self._timeout = timeout
        self._lock = threading.RLock()
        self._session, self._signed_in_at = None, 0.0

    def login(self):
        """Sign in through the web site's login form (OpenID Connect)."""
        with self._lock:
            session = self._session_factory()
            session.headers["User-Agent"] = UA
            session.get(CDD, timeout=self._timeout).raise_for_status()
            page = session.get(CDD_LOGIN, timeout=self._timeout, params={
                "client_id": CDD_CLIENT_ID, "response_type": "code",
                "redirect_uri": CDD + "/auth/callback", "scope": "openid profile email"})
            page.raise_for_status()
            form = _LoginForm()
            form.feed(page.text)
            if not form.action:
                raise RuntimeError(f"No login form at {CDD_LOGIN}: the data centre's "
                                   f"sign-in has changed")
            user, password = self._credentials
            response = session.post(html.unescape(form.action), timeout=self._timeout,
                                     data={**form.fields, "username": user, "password": password})
            response.raise_for_status()
            if not response.url.startswith(CDD):  # the form again, with an error
                raise RuntimeError(f"The data centre refused the login of {user!r}")
            self._session, self._signed_in_at = session, time.monotonic()

    def _signed_in(self):
        with self._lock:
            if self._session is None or time.monotonic() - self._signed_in_at > SESSION_MAX_AGE_S:
                self.login()
            return self._session

    def _post_search(self, body):
        for attempt in range(2):
            response = self._signed_in().post(CDD_SEARCH, json=body, timeout=self._timeout)
            if response.status_code in (401, 403) and attempt == 0:
                self.login()
                continue
            response.raise_for_status()
            return response.json()

    def search(self, *, bbox=None, collections=None, ids=None, limit=500):
        """
        Every STAC item matching the query (``bbox`` in WGS84 lon/lat), all
        pages. An unknown collection matches nothing.
        """
        body = {"limit": limit}
        if bbox is not None:
            body["bbox"] = [float(v) for v in bbox]
        if collections is not None:
            body["collections"] = list(collections)
        if ids is not None:
            body["ids"] = list(ids)
        items = []
        while body:
            page = self._post_search(body)
            items += page.get("features", [])
            following = [link for link in page.get("links", []) if link.get("rel") == "next"]
            # The next link's href is broken ("search?undefined"); its body is not.
            body = following[0].get("body") if following and page.get("features") else None
        return items

    def locate(self, collection, item_id, asset=None):
        """
        The presigned URL (an hour's validity) of ``asset`` (default: the
        item's only or first one) of an item. Asset links are single-use,
        so the item is searched for again first.
        """
        for attempt in range(2):
            found = self.search(ids=[item_id], collections=[collection], limit=1)
            if not found:
                raise KeyError(f"{collection}/{item_id} is not in the data centre")
            assets = found[0]["assets"]
            href = assets[asset]["href"] if asset else next(iter(assets.values()))["href"]
            with self._lock:
                response = self._signed_in().get(href, allow_redirects=False,
                                                 timeout=self._timeout)
            if response.is_redirect and response.headers.get("Location"):
                return response.headers["Location"]
            if response.status_code in (401, 403) and attempt == 0:
                self.login()
                continue
            raise RuntimeError(f"{response.status_code} from the data centre for "
                               f"{collection}/{item_id}: {response.text[:200]}")


def _wgs84_bbox(area, area_crs):
    area = gpd.GeoSeries([area] if not hasattr(area, "geometry") else area.geometry,
                         crs=getattr(area, "crs", None) or area_crs)
    return tuple(area.to_crs(4326).total_bounds), area


def cdd_items(area, collections, *, area_crs=PT_CRS, client=None):
    """
    The items of ``collections`` over ``area`` (a shapely geometry in
    ``area_crs``, or a GeoSeries / GeoDataFrame), as a GeoDataFrame in
    EPSG:3763: ``item_id``, ``collection``, ``version``, ``file_name``
    (``{item_id}_v{version}{extension}``: a corrected tile comes as a new
    version, and a new file) and the item footprint. Items whose bounding
    box touches ``area`` but whose footprint does not are left out.
    """
    client = client or CDDClient()
    bbox, area = _wgs84_bbox(area, area_crs)
    rows = []
    for item in client.search(bbox=bbox, collections=collections):
        asset = next(iter(item["assets"].values()))
        media = asset.get("type", "").split(";")[0].strip().lower()
        version = item.get("properties", {}).get("version")
        stem = f"{item['id']}_v{str(version).zfill(2)}" if version else item["id"]
        rows.append({"item_id": item["id"], "collection": item["collection"],
                     "version": version, "file_name": stem + EXTENSIONS.get(media, ""),
                     "geometry": shape(item["geometry"]) if item.get("geometry")
                     else box(*item["bbox"])})
    columns = ["item_id", "collection", "version", "file_name", "geometry"]
    items = gpd.GeoDataFrame(rows, columns=columns, geometry="geometry", crs=4326)
    items = items.drop_duplicates(["collection", "item_id"])
    items = items[items.intersects(area.to_crs(4326).union_all())]
    return items.to_crs(PT_CRS).reset_index(drop=True)


def cdd_download(items, out_dir, *, client=None, workers=4, timeout=600, attempts=4,
                 wait_s=10.0, session_factory=None):
    """
    Download ``items`` (``cdd_items``) into ``out_dir`` as their
    ``file_name``, ``workers`` at a time; files already there are kept.
    Each is written to ``{file_name}.part`` and renamed once its size
    matches the server's; a failed attempt asks for a new link.

    The paths of all the items, in order.
    """
    client = client or CDDClient()
    if session_factory is None:
        import requests
        session_factory = requests.Session
    os.makedirs(out_dir, exist_ok=True)
    local = threading.local()

    def fetch(row):
        path = os.path.join(out_dir, row.file_name)
        if os.path.exists(path):
            return path
        if not hasattr(local, "session"):
            local.session = session_factory()
        error = None
        for attempt in range(attempts):
            try:
                url = client.locate(row.collection, row.item_id)
                with local.session.get(url, stream=True, timeout=timeout) as response:
                    response.raise_for_status()
                    expected = int(response.headers.get("Content-Length", -1))
                    size = 0
                    with open(path + ".part", "wb") as out:
                        for chunk in response.iter_content(1 << 20):
                            out.write(chunk)
                            size += len(chunk)
                if expected < 0 or size == expected:
                    os.replace(path + ".part", path)
                    return path
                error = IOError(f"{row.file_name}: {size} of {expected} bytes")
            except OSError as exc:  # timeouts, dropped connections, 5xx, expired links
                error = exc
            if attempt + 1 < attempts:
                time.sleep(wait_s * (attempt + 1))
        if os.path.exists(path + ".part"):
            os.remove(path + ".part")
        raise error

    with ThreadPoolExecutor(max(1, workers)) as pool:
        return list(pool.map(fetch, list(items.itertuples(index=False))))


def download_dgt_lidar(area, out_dir, *, buffer_m=0.0, crs=PT_CRS, collections=("LAZ",),
                       client=None, **options):
    """
    The LiDAR tiles of ``collections`` (``LIDAR_COLLECTIONS``) over
    ``area`` (a polygon in ``crs``, or a GeoSeries) and ``buffer_m`` around
    it, into ``out_dir/{collection}/``; files already there are kept.
    ``options`` go to ``cdd_download``. The items (``cdd_items``) with their
    local ``path``.
    """
    unknown = set(collections) - set(LIDAR_COLLECTIONS)
    if unknown:
        raise ValueError(f"Not LiDAR collections: {sorted(unknown)}; use {LIDAR_COLLECTIONS}")
    client = client or CDDClient()
    area = gpd.GeoSeries([area] if not hasattr(area, "geometry") else area.geometry,
                         crs=getattr(area, "crs", None) or crs).to_crs(PT_CRS)
    if buffer_m:
        area = area.buffer(buffer_m)
    items = cdd_items(area, collections, client=client)
    paths = []
    for collection, group in items.groupby("collection", sort=False):
        paths.append(pd.Series(cdd_download(group, os.path.join(out_dir, collection),
                                            client=client, **options), index=group.index))
    items["path"] = pd.concat(paths) if paths else pd.Series(dtype=object)
    return items


def lidar_survey_dates(paths, *, sample=1000):
    """
    The flight date of each of ``paths`` (``pd.Series``): the median GPS
    time of its first ``sample`` points when they carry adjusted standard
    GPS time, else the header's creation date (that of the processing, for
    the DGT survey), when it has one.
    """
    import laspy

    dates = []
    for path in paths:
        with laspy.open(path) as reader:
            header = reader.header
            date = header.creation_date
            if header.global_encoding.gps_time_type == laspy.header.GpsTimeType.STANDARD \
                    and header.point_count:
                points = reader.read_points(min(sample, header.point_count))
                date = GPS_EPOCH + pd.Timedelta(seconds=float(np.median(points.gps_time)) + 1e9)
        if date is not None:
            dates.append(pd.Timestamp(date).normalize())
    return pd.Series(dates, dtype="datetime64[ns]")


def lidar_flight_month(item_id):
    """The month of the flight of a CDD LiDAR tile, from its id (``...-04-2024``)."""
    month, year = item_id.split("-")[-2:]
    return pd.Timestamp(int(year), int(month), 1)
