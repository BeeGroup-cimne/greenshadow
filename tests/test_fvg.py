# -*- coding: utf-8 -*-
"""Friuli-Venezia Giulia (plan F9): cadastre, crop map, regional layers, grid flags. Offline."""

import importlib.util
import pathlib

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, box

from greenshadow import fvg_data
from greenshadow import parcel_sources as ps
from greenshadow.grid_connection import GridConnector
from greenshadow.grid_data import (GridData, LINE_COLUMNS, NODE_COLUMNS, italian_reverse_flow,
                                   match_reverse_flow, name_similarity)

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "tests" / "data"


class _Response:
    def __init__(self, content, status=200):
        self.content = content if isinstance(content, bytes) else content.encode()
        self.text = self.content.decode()
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


# ------------------------------------------------------------ reverse flow

def _extractor():
    spec = importlib.util.spec_from_file_location(
        "extract_reverse_flow", ROOT / "helpers" / "extract_reverse_flow.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reverse_flow_rows():
    text = ("       Friuli Venezia Giulia     UD        UDINE SUD              76     x\n"
            "       Friuli Venezia Giulia     UD        PALMANOVA              75     x     x\n"
            "       Campania        NA       CP Casoria 2           3A     x\n"
            "28 febbraio 2026     Pagina 1 di 38\n")
    rows, rejected = _extractor().parse(text)
    assert not rejected
    assert rows["section"].tolist() == ["76", "75", "3A"]
    assert rows["reverse_flow_5pct"].tolist() == [False, True, False]


def test_shipped_reverse_flow_list():
    fvg = italian_reverse_flow(2025, provinces=("GO", "PN", "TS", "UD"))
    udine_sud = fvg[fvg.substation == "UDINE SUD"].iloc[0]
    assert udine_sud.reverse_flow_1pct and not udine_sud.reverse_flow_5pct
    # Gorizia's two sections both reverse 5 % of the time.
    gorizia = fvg[fvg.substation == "GORIZIA"].iloc[0]
    assert gorizia.reverse_flow_5pct and gorizia.sections == 2


def test_italian_names_match():
    assert name_similarity("Cabina Primaria Udine Sud", "UDINE SUD") == 1.0
    assert name_similarity("CP Pradamano 132 kV", "PRADAMANO") == 1.0
    assert name_similarity("Sottostazione elettrica Palmanova", "UDINE SUD") < 0.85


def _node(node_id, kind, name, x, y):
    row = dict.fromkeys(NODE_COLUMNS)
    # The MV busbar of a primary substation: OSM gives a node per voltage.
    row.update(node_id=node_id, kind=kind, voltage_kv=20.0, voltage_level="MV",
               name=name, available_mw=np.nan, geometry=Point(x, y))
    return row


def _nodes():
    return gpd.GeoDataFrame([
        _node("sud", "primary_substation", "Cabina Primaria Udine Sud", 1000, 0),
        _node("pra", "primary_substation", "CP Pradamano", 3000, 0),
        _node("ct", "secondary_substation", "Cabina 123", 300, 0),
    ], columns=list(NODE_COLUMNS), crs="EPSG:6708")


def test_match_reverse_flow():
    listed = pd.DataFrame({"province": ["UD", "UD"], "substation": ["UDINE SUD", "GIAIS"],
                           "reverse_flow_1pct": [True, True],
                           "reverse_flow_5pct": [False, True], "sections": [1, 3]})
    nodes, report = match_reverse_flow(_nodes(), listed)
    flags = nodes.set_index("node_id")["reverse_flow_1pct"]
    # Listed: True; a primary substation not listed: under 1 %; a CT: unknown.
    assert flags["sud"] is np.True_ or flags["sud"] == True  # noqa: E712
    assert flags["pra"] == False  # noqa: E712
    assert pd.isna(flags["ct"])
    assert report.set_index("substation")["matched"].to_dict() == {"UDINE SUD": True,
                                                                  "GIAIS": False}


def test_node_flags_reach_the_connection():
    nodes, _ = match_reverse_flow(_nodes(), pd.DataFrame({
        "province": ["UD"], "substation": ["UDINE SUD"], "reverse_flow_1pct": [True],
        "reverse_flow_5pct": [True], "sections": [1]}))
    nodes["cp_area"] = "AC001E01005"
    lines = gpd.GeoDataFrame({c: [] for c in LINE_COLUMNS if c != "geometry"},
                             geometry=[], crs="EPSG:6708")
    connector = GridConnector(GridData(nodes=nodes, lines=lines), method="nearest",
                              crs="EPSG:6708")
    choice = connector.connect(box(900, -50, 950, 50), 3000.0)
    assert choice["connection_node_id"] == "sud"
    assert bool(choice["node_reverse_flow_5pct"]) and choice["node_cp_area"] == "AC001E01005"


# ------------------------------------------------------------ crop map

def test_eucropmap_crops(tmp_path):
    # A 10 m map: maize on the left half, woodland on the right.
    data = np.full((10, 10), 216, dtype="int32")
    data[:, 5:] = 300
    path = tmp_path / "map.tif"
    with rasterio.open(path, "w", driver="GTiff", height=10, width=10, count=1, dtype="int32",
                       crs="EPSG:3035", transform=from_origin(0, 100, 10, 10)) as dst:
        dst.write(data, 1)
    parcels = gpd.GeoDataFrame(geometry=[
        box(0, 0, 40, 100),          # all maize
        box(20, 0, 80, 100),         # half and half: unknown crop
        box(81, 51, 84, 54),         # smaller than a pixel: the one under it
    ], crs="EPSG:3035")
    crops = ps.eucropmap_crops(parcels, source=path)
    assert crops["crop_group"].tolist()[0] == "maize" and crops["crop_purity"].iloc[0] == 1.0
    assert crops["crop_group"].iloc[1] is None and crops["crop_purity"].iloc[1] == 0.5
    assert crops["eucropmap_code"].iloc[2] == 300
    assert not crops["is_agricultural"].iloc[2] and crops["is_permanent_crop"].iloc[2]


def test_eucropmap_mapping_covers_the_legend():
    for code in (100, 211, 216, 233, 250, 300, 500, 700, 800):
        crop, _, _ = ps.eucropmap_class(code)
    assert ps.eucropmap_class(233) == ("soy", True, False)
    assert ps.eucropmap_class(100) == (None, False, False)


# ------------------------------------------------------------ cadastre

class _CadastreSession:
    """Refuses the first box, as the service does some; serves the sample for its quarters."""

    def __init__(self):
        self.calls = 0

    def get(self, url, params, timeout):
        self.calls += 1
        if self.calls == 1:
            return _Response(b'<?xml version="1.0"?><ServiceExceptionReport><ServiceException '
                             b'code="InvalidFormat">Richiesta non valida</ServiceException>'
                             b'</ServiceExceptionReport>')
        return _Response((DATA / "it_cadastre_sample.gml").read_bytes())


def test_italian_cadastral_parcels(tmp_path):
    sample = gpd.read_file(DATA / "it_cadastre_sample.gml")
    area = sample.to_crs(6708).union_all().envelope.buffer(10)
    session = _CadastreSession()
    parcels = ps.italian_cadastral_parcels(area, session=session, tile_deg=1.0,
                                           cache_path=tmp_path / "c.parquet")
    # One box refused, its four quarters served; duplicates and roads dropped.
    assert session.calls == 5
    assert sorted(parcels["parcel_id"]) == ["IT-G969A0009A0.1", "IT-G969A001400.1"]
    assert set(parcels["sheet"]) == {"0009", "0014"} and str(parcels.crs) == "EPSG:6708"
    assert (tmp_path / "c.parquet").exists()


# ------------------------------------------------------------ regional layers

class _WfsSession:
    """Two pages: 5,000 features, then 2."""

    def __init__(self):
        self.starts = []

    def get(self, url, params, timeout):
        self.starts.append(params.get("startIndex"))
        n = 5000 if params.get("startIndex") == 0 else 2
        features = ",".join(
            '{"type":"Feature","properties":{"NOME":"X%d"},"geometry":{"type":"Point",'
            '"coordinates":[%d,5100000]}}' % (i, 360000 + i) for i in range(n))
        return _Response('{"type":"FeatureCollection","features":[%s]}' % features)


def test_fvg_layer_pages(tmp_path):
    session = _WfsSession()
    frame = fvg_data.fvg_layer("municipalities", cql="NOME='X'", session=session,
                               cache_dir=tmp_path)
    assert session.starts == [0, 5000] and len(frame) == 5002
    assert str(frame.crs) == fvg_data.FVG_CRS
    again = fvg_data.fvg_layer("municipalities", cql="NOME='X'", session=None,
                               cache_dir=tmp_path)
    assert len(again) == 5002
    with pytest.raises(ValueError):
        fvg_data.fvg_layer("municipalities", cql="x", area=box(0, 0, 1, 1))


def test_local_laz_paths(tmp_path):
    tiles = gpd.GeoDataFrame({"tile": ["D4605513285_005005", "D4606013285_005005"],
                              "flight_date": pd.to_datetime(["2020-06-23", "2020-06-23"])},
                             geometry=[box(0, 0, 500, 500), box(500, 0, 1000, 500)],
                             crs=fvg_data.FVG_CRS)
    (tmp_path / "laz").mkdir()
    (tmp_path / "laz" / "D4605513285_005005_orto.laz").write_bytes(b"")
    paths, missing = fvg_data.local_laz_paths(tiles, tmp_path / "laz",
                                              missing_path=tmp_path / "missing.csv")
    assert len(paths) == 1 and missing == ["D4606013285_005005"]
    assert pd.read_csv(tmp_path / "missing.csv")["tile"].tolist() == missing
    assert str(fvg_data.fvg_acquisition_date(tiles)) == "2020-06-23"


class _Stream:
    """A streamed WebDAV GET: ``status``, ``body`` and the length announced."""

    def __init__(self, status, body=b"", length=None):
        self.status_code, self.body = status, body
        self.headers = {"Content-Length": str(len(body) if length is None else length)}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise OSError(self.status_code)

    def iter_content(self, size):
        yield self.body


def test_irdat_download(tmp_path, monkeypatch):
    for share in ("las", "dtm"):
        for variable in fvg_data.SHARE_VARIABLES[share]:
            monkeypatch.delenv(variable, raising=False)
    assert fvg_data.share_credentials("las") is None
    with pytest.raises(RuntimeError, match="FVG_LAS_SHARE"):
        fvg_data.download_fvg_laz(["X"], tmp_path)
    monkeypatch.setenv("FVG_LAS_SHARE", "token")
    monkeypatch.setenv("FVG_LAS_PASSWORD", "secret")
    answers = {"Ort_A_005005.laz": [_Stream(200, b"abcd")],
               "Ort_B_005005.laz": [_Stream(404)],
               "Ort_C_005005.laz": [_Stream(200, b"ab", length=4), _Stream(503),
                                    _Stream(200, b"wxyz")]}
    asked = []

    class Session:
        auth = None

        def get(self, url, stream, timeout):
            assert self.auth == ("token", "secret") and stream
            name = url.rsplit("/", 1)[1]
            asked.append(name)
            return answers[name].pop(0)

    (tmp_path / "Ort_D_005005.laz").write_bytes(b"kept")
    downloaded, absent = fvg_data.download_fvg_laz(
        ["A_005005", "B_005005", "C_005005", "D_005005"], tmp_path,
        session_factory=Session, workers=2, wait_s=0)
    assert sorted(downloaded) == ["Ort_A_005005.laz", "Ort_C_005005.laz"]
    assert absent == ["Ort_B_005005.laz"] and "Ort_D_005005.laz" not in asked
    assert (tmp_path / "Ort_C_005005.laz").read_bytes() == b"wxyz"
    assert not list(tmp_path.glob("*.part"))
    tiles = gpd.GeoDataFrame({"tile": ["A_005005", "C_005005"]},
                             geometry=[box(0, 0, 1, 1)] * 2, crs=fvg_data.FVG_CRS)
    assert fvg_data.local_laz_paths(tiles, tmp_path)[1] == []

    answers["Ort_E_005005.laz"] = [_Stream(401)]
    with pytest.raises(RuntimeError, match="401"):
        fvg_data.download_fvg_laz(["E_005005"], tmp_path, session_factory=Session, wait_s=0)


def test_overlap_share():
    parcels = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 10), box(20, 0, 30, 10)], crs=6708)
    cover = gpd.GeoDataFrame(geometry=[box(0, 0, 10, 4)], crs=6708)
    assert fvg_data.overlap_share(parcels, cover).tolist() == pytest.approx([0.4, 0.0])


def test_fvg_adapter(tmp_path, monkeypatch):
    """The adapter's own rules, its sources stubbed."""
    parcels = gpd.GeoDataFrame({
        "parcel_id": ["IT-A.1", "IT-A.2", "IT-A.3", "IT-A.4"],
        "cadastral_code": "G969", "sheet": "0001", "label": ["1", "2", "3", "4"],
    }, geometry=[box(0, 0, 100, 100), box(100, 0, 200, 100), box(200, 0, 300, 100),
                 box(300, 0, 400, 100)], crs=fvg_data.FVG_CRS)
    crops = pd.DataFrame({"eucropmap_code": [216.0, 300.0, 500.0, 211.0],
                          "crop_purity": [1.0, 0.9, 1.0, 1.0],
                          "crop_group": ["maize", None, "grazing", "cereal"],
                          "is_agricultural": [True, False, True, True],
                          "is_permanent_crop": [False, True, False, False]})
    empty = gpd.GeoDataFrame({"x": []}, geometry=gpd.GeoSeries([], crs=fvg_data.FVG_CRS))
    monkeypatch.setattr(ps, "italian_cadastral_parcels", lambda *a, **k: parcels.copy())
    monkeypatch.setattr(ps, "eucropmap_crops", lambda p, **k: crops.set_index(p.index))
    monkeypatch.setattr(fvg_data, "fvg_permanent_crops", lambda *a, **k: gpd.GeoDataFrame(
        {"crop_group": ["vineyard"], "survey_date": [pd.Timestamp("1997-04-30")]},
        geometry=[box(100, 0, 200, 80)], crs=fvg_data.FVG_CRS))
    monkeypatch.setattr(fvg_data, "fvg_protected_meadows", lambda *a, **k: gpd.GeoDataFrame(
        {"ID_PS": [1]}, geometry=[box(200, 0, 300, 100)], crs=fvg_data.FVG_CRS))
    monkeypatch.setattr(fvg_data, "fvg_pv_projects", lambda *a, **k: gpd.GeoDataFrame(
        {"project": ["p"]}, geometry=[box(300, 0, 350, 100)], crs=fvg_data.FVG_CRS))
    monkeypatch.setattr(fvg_data, "fvg_critical_municipalities", lambda **k: gpd.GeoDataFrame(
        {"municipality": ["A"], "critical": [True]}, geometry=[box(-10, -10, 410, 110)],
        crs=fvg_data.FVG_CRS))
    monkeypatch.setattr(fvg_data, "fvg_substation_areas", lambda *a, **k: gpd.GeoDataFrame(
        {"cp_area": ["AC1"], "operator": ["e-distribuzione"]},
        geometry=[box(-10, -10, 410, 110)], crs=fvg_data.FVG_CRS))

    out = ps.FVGAdapter().load(box(0, 0, 400, 100), 2025, tmp_path)
    by_id = out.set_index("parcel_id")
    # The CTRN vineyard turns the crop map's "woodland" into a vineyard.
    assert by_id.at["IT-A.2", "crop_group"] == "vineyard"
    assert by_id.at["IT-A.2", "crop_source"] == "ctrn" and by_id.at["IT-A.2", "is_agricultural"]
    # The protected meadow is left out of every plant.
    assert by_id.at["IT-A.3", "pv_excluded"]
    assert by_id.at["IT-A.4", "authorised_pv_share"] == pytest.approx(0.5)
    assert by_id["critical_municipality"].all() and (by_id["cp_area"] == "AC1").all()
    kept = ps.agricultural_parcels(out)
    assert sorted(kept["parcel_id"]) == ["IT-A.1", "IT-A.2", "IT-A.4"]
