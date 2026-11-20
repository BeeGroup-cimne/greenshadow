# -*- coding: utf-8 -*-
"""Mainland Portugal's area, LiDAR and orthophoto sources (greenshadow.pt_data). Offline."""

import json
import os

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box, mapping

from greenshadow import pt_data


class _Session:
    def __init__(self):
        self.params = None

    def get(self, url, params, timeout):
        self.params = params
        feature = {"type": "Feature", "properties": {
            "dtmnfr": "120305", "freguesia": "Ervedal", "designacao_simplificada": "Ervedal",
            "municipio": "Avis", "area_ha": 3807.48},
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1000, 0], [1000, 1000],
                                                             [0, 1000], [0, 0]]]}}
        text = json.dumps({"type": "FeatureCollection", "features": [feature]})
        return type("R", (), {"text": text, "status_code": 200,
                              "raise_for_status": lambda self: None})()


def test_caop_area(tmp_path):
    session = _Session()
    place = pt_data.caop_area("Avis", "Ervedal", session=session, cache_dir=tmp_path)
    assert "designacao_simplificada='Ervedal'" in session.params["where"]
    assert place["code"].iloc[0] == "120305" and place.geometry.area.iloc[0] == 1e6
    assert str(place.crs) == pt_data.PT_CRS
    pt_data.caop_area("Avis", "120305", session=session)
    assert "dtmnfr='120305'" in session.params["where"]
    # Cached: no session needed.
    assert pt_data.caop_area("Avis", "Ervedal", cache_dir=tmp_path)["code"].iloc[0] == "120305"


def _laz(path, x0, y0, size=100.0):
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = (0.01, 0.01, 0.01)
    header.offsets = (x0, y0, 0.0)
    las = laspy.LasData(header)
    las.x = np.array([x0, x0 + size])
    las.y = np.array([y0, y0 + size])
    las.z = np.array([100.0, 101.0])
    las.write(path)


def test_laz_index_and_coverage(tmp_path):
    _laz(tmp_path / "LAZ-163556-a.laz", 0, 0)
    _laz(tmp_path / "other_name.laz", 100, 0)
    _laz(tmp_path / "far.laz", 5000, 5000)
    paths, coverage = pt_data.laz_paths_over(box(0, 0, 200, 100), tmp_path)
    assert sorted(os.path.basename(p) for p in paths) == ["LAZ-163556-a.laz", "other_name.laz"]
    assert coverage == pytest.approx(1.0)
    _, half = pt_data.laz_paths_over(box(0, 0, 400, 100), tmp_path)
    assert half == pytest.approx(0.5)
    assert (tmp_path / "laz_index.json").exists()
    assert len(pt_data.laz_index(tmp_path)) == 3        # from the index file


LOGIN_PAGE = """<html><body>
<form id="kc-form-login" action="https://auth.example/login?session_code=a&amp;tab_id=b" method="post">
<input name="username" type="text"><input name="password" type="password">
<input type="hidden" name="credentialId" value="">
</form></body></html>"""


class _Response:
    def __init__(self, status=200, *, json=None, text="", url="", headers=None, body=b""):
        self.status_code, self._json, self.text, self.url = status, json, text, url
        self.headers, self.body = dict(headers or {}), body
        self.headers.setdefault("Content-Length", str(len(body)))

    @property
    def is_redirect(self):
        return self.status_code in (301, 302, 303, 307, 308)

    def json(self):
        return self._json

    def raise_for_status(self):
        if self.status_code >= 400:
            raise OSError(self.status_code)

    def iter_content(self, size):
        yield self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _item(item_id, collection, bounds, href, version="01"):
    return {"id": item_id, "collection": collection, "bbox": list(bounds),
            "geometry": mapping(box(*bounds)), "properties": {"version": version},
            "assets": {"data": {"href": href, "type": "application/vnd.laszip"}}}


class _Portal:
    """The data centre: a login form, a paged search and single-use asset links."""

    def __init__(self, items, page_size=2, refuse=None):
        self.items, self.page_size, self.refuse = items, page_size, refuse
        self.logins, self.issued, self.used = 0, 0, set()

    def session(self):
        portal = self

        class Session:
            def __init__(self):
                self.headers, self.signed_in = {}, False

            def get(self, url, params=None, allow_redirects=True, timeout=None, **_):
                if url == pt_data.CDD:
                    return _Response(url=url)
                if url == pt_data.CDD_LOGIN:
                    return _Response(text=LOGIN_PAGE, url=url)
                href = url.rsplit("/", 1)[-1]
                if not self.signed_in or href in portal.used:
                    return _Response(403, text="Forbidden")
                portal.used.add(href)
                return _Response(302, headers={"Location": f"https://store.example/{href}"})

            def post(self, url, json=None, data=None, timeout=None):
                if url.startswith("https://auth.example/login"):
                    assert "session_code=a&tab_id=b" in url and "credentialId" in data
                    if data["password"] == portal.refuse:
                        return _Response(text=LOGIN_PAGE, url=url)
                    portal.logins += 1
                    self.signed_in = True
                    return _Response(url=pt_data.CDD + "/dgt-fe/downloads")
                assert url == pt_data.CDD_SEARCH
                if not self.signed_in:
                    return _Response(401)
                found = [i for i in portal.items
                         if (json.get("ids") is None or i["id"] in json["ids"])
                         and (json.get("collections") is None
                              or i["collection"] in json["collections"])]
                start = int(json.get("token", 0))
                page = []
                for item in found[start:start + portal.page_size]:
                    portal.issued += 1
                    page.append({**item, "assets": {"data": {
                        **item["assets"]["data"],
                        "href": f"{pt_data.CDD}/dgt-be/v1/download/{item['id']}-{portal.issued}"}}})
                links = []
                if start + portal.page_size < len(found):
                    links.append({"rel": "next", "href": "search?undefined",
                                  "body": {**json, "token": start + portal.page_size}})
                return _Response(json={"features": page, "links": links,
                                       "context": {"matched": len(found)}})

        return Session


ITEMS = [_item(f"LO-{x}-04-2024", "LAZ", (-7.92 + x * 0.01, 38.56, -7.91 + x * 0.01, 38.57), "")
         for x in range(5)] + [_item("MDS-50cm-0-04-2024", "MDS-50cm", (-7.92, 38.56, -7.91, 38.57), "")]


def test_search_pages_and_single_use_links():
    portal = _Portal(ITEMS)
    client = pt_data.CDDClient("me", "secret", session_factory=portal.session())
    found = client.search(bbox=(-8, 38, -7, 39), collections=["LAZ"])
    assert [i["id"] for i in found] == [f"LO-{x}-04-2024" for x in range(5)]  # three pages
    assert portal.logins == 1
    # Every link is asked for afresh: a second locate of the same item works.
    first = client.locate("LAZ", "LO-3-04-2024")
    second = client.locate("LAZ", "LO-3-04-2024")
    assert first != second and first.startswith("https://store.example/LO-3-04-2024-")
    with pytest.raises(KeyError):
        client.locate("LAZ", "LO-9-04-2024")


def test_login_refused_and_missing_credentials(monkeypatch):
    portal = _Portal(ITEMS, refuse="wrong")
    client = pt_data.CDDClient("me", "wrong", session_factory=portal.session())
    with pytest.raises(RuntimeError, match="refused the login"):
        client.search(collections=["LAZ"])
    for variable in (*pt_data.USERNAME_VARIABLES, pt_data.PASSWORD_VARIABLE):
        monkeypatch.delenv(variable, raising=False)
    with pytest.raises(RuntimeError, match="DGT_CDD_USER"):
        pt_data.CDDClient()


def test_items_and_download(tmp_path):
    portal = _Portal(ITEMS)
    client = pt_data.CDDClient("me", "secret", session_factory=portal.session())
    area = gpd.GeoSeries([box(-7.919, 38.561, -7.905, 38.569)], crs=4326).to_crs(pt_data.PT_CRS)
    items = pt_data.cdd_items(area, ["LAZ", "MDS-50cm"], client=client)
    assert items.crs == pt_data.PT_CRS
    assert sorted(items.file_name) == ["LO-0-04-2024_v01.laz", "LO-1-04-2024_v01.laz",
                                       "MDS-50cm-0-04-2024_v01.laz"]

    calls = []

    class Store:
        def get(self, url, stream=False, timeout=None):
            calls.append(url)
            name = url.rsplit("/", 1)[-1].rsplit("-", 1)[0]
            if len(calls) == 1:  # the first transfer stops short
                return _Response(body=b"half", headers={"Content-Length": "99"})
            return _Response(body=name.encode())

    laz = items[items.collection == "LAZ"]
    paths = pt_data.cdd_download(laz, tmp_path, client=client, workers=1, wait_s=0,
                                  session_factory=Store)
    assert [p.split("/")[-1] for p in paths] == list(laz.file_name)
    assert open(paths[0], "rb").read() == laz.item_id.iloc[0].encode()
    assert len(calls) == 3 and len(set(calls)) == 3  # a new link for the retry
    assert not list(tmp_path.glob("*.part"))
    again = pt_data.cdd_download(laz, tmp_path, client=client, session_factory=Store)
    assert again == paths and len(calls) == 3  # kept, not fetched again

    with pytest.raises(ValueError, match="Not LiDAR"):
        pt_data.download_dgt_lidar(area, tmp_path, collections=("ORTOS-2025",), client=client)


def test_dgt_orthophoto(tmp_path, monkeypatch):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from greenshadow import orthophoto

    # A 2 x 1 km sheet, red/green/blue/NIR/alpha; its western half has no image.
    sheet = tmp_path / "sheet.tif"
    data = np.zeros((5, 400, 800), dtype=np.uint8)
    data[0], data[1], data[2], data[3] = 120, 130, 140, 200
    data[4, :, 400:] = 255
    with rasterio.open(sheet, "w", driver="GTiff", width=800, height=400, count=5,
                       dtype="uint8", crs=pt_data.PT_CRS,
                       transform=from_origin(19000, -122000, 2.5, 2.5)) as dst:
        dst.write(data)

    class Client:
        located = 0

        def locate(self, collection, item_id):
            assert (collection, item_id) == ("ORTOS-2025", "ORTOS-2025-cog-25cm-1-1")
            Client.located += 1
            return str(sheet)

    def items(area, collections, client=None):
        return gpd.GeoDataFrame({"item_id": ["ORTOS-2025-cog-25cm-1-1"]},
                                geometry=[box(19000, -123000, 21000, -122000)], crs=pt_data.PT_CRS)

    monkeypatch.setattr(pt_data, "cdd_items", items)
    roofs = gpd.GeoSeries([box(19100, -122900, 19200, -122800), box(20100, -122900, 20200, -122800),
                           box(25100, -122900, 25200, -122800)], crs=pt_data.PT_CRS)  # the last off the sheet
    ortho = orthophoto.dgt_orthophoto(roofs, tmp_path, client=Client(), buffer_m=0)
    assert [p.rsplit("/", 1)[-1] for p in ortho.paths] == ["ortos-2025_19000_-123000.tif",
                                                           "ortos-2025_20000_-123000.tif"]
    assert Client.located == 1  # one link per sheet
    with rasterio.open(ortho.paths[1]) as src:
        assert src.count == 3 and src.read(1).mean() == pytest.approx(120, abs=2)
        assert (src.read_masks(1) > 0).all()
    with rasterio.open(ortho.paths[0]) as src:
        assert (src.read_masks(1) == 0).mean() > 0.95  # alpha 0: no image
    assert ortho.dates_at(roofs[:1]).iloc[0] == pd.Timestamp("2025-05-27 12:00")

    orthophoto.dgt_orthophoto(roofs, tmp_path, client=Client(), buffer_m=0)
    assert Client.located == 1  # cached tiles are not read again


def test_survey_dates_from_gps_time(tmp_path):
    # The DGT headers are dated by the processing (2025-01-22), the points
    # by the flight (2024-04-16).
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.global_encoding.gps_time_type = laspy.header.GpsTimeType.STANDARD
    header.creation_date = __import__("datetime").date(2025, 1, 22)
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.zeros(3), np.zeros(3), np.zeros(3)
    las.gps_time = np.array([397319040.5, 397320000.0, 397320462.6])
    las.write(tmp_path / "flown.laz")
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.creation_date = __import__("datetime").date(2025, 1, 22)
    las = laspy.LasData(header)
    las.x, las.y, las.z = np.zeros(1), np.zeros(1), np.zeros(1)
    las.write(tmp_path / "week_time.laz")
    dates = pt_data.lidar_survey_dates([tmp_path / "flown.laz", tmp_path / "week_time.laz"])
    assert list(dates) == [pd.Timestamp("2024-04-16"), pd.Timestamp("2025-01-22")]
    assert pt_data.lidar_flight_month("LO-220180-04-2024") == pd.Timestamp("2024-04-01")


def test_pipeline_area_file_and_missing_lidar(tmp_path):
    import geopandas as gpd
    from greenshadow.pipelines.portugal import PortugalAreaPipeline, PortugalConfig

    area = tmp_path / "Maranhao_test.gpkg"
    gpd.GeoDataFrame(geometry=[box(-20000, -70000, -19000, -69000)],
                     crs=pt_data.PT_CRS).to_file(area, driver="GPKG")
    config = PortugalConfig(wd=str(tmp_path), year=2023, area_path=str(area),
                            download_lidar=False, aoi_buffer_m=100.0)
    pipeline = PortugalAreaPipeline("Avis", config)
    assert pipeline.name == "Maranhao_test"
    assert -9 < pipeline.area().centroid.x < -7
    with pytest.raises(FileNotFoundError, match="cover 0%"):
        pipeline.build_terrain(pipeline.area())
    # With LAZ covering the area and its buffer they are found.
    _laz(tmp_path / "lidar_dgt.laz", -20200, -70200, size=1400)
    (tmp_path / "lidar_dgt").mkdir()
    (tmp_path / "lidar_dgt.laz").rename(tmp_path / "lidar_dgt" / "tile.laz")
    assert len(pipeline._laz_paths()) == 1
