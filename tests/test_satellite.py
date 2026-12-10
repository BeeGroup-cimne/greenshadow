# -*- coding: utf-8 -*-
"""NDVI and LST from Sentinel-2 and Landsat (greenshadow.satellite).

Offline: the STAC search and the odc-stac load are replaced by synthetic
items and stacks. The live test against Planetary Computer runs only with
GREENSHADOW_LIVE_STAC=1.
"""

import datetime as dt
import os
from types import SimpleNamespace

import numpy as np
import pytest

xr = pytest.importorskip("xarray")
pytest.importorskip("odc.stac")
pytest.importorskip("rioxarray")
pytest.importorskip("pystac_client")
pytest.importorskip("planetary_computer")

from pyproj import Transformer
from shapely.geometry import box

import greenshadow as gs
from greenshadow import satellite as sat

CRS = "EPSG:25831"
X0, Y0, RES, N = 430000.0, 4582000.0, 10.0, 20   # 200 m square in Barcelona
TO_WGS84 = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)


def _aoi(margin=0.0):
    """The grid's square, shrunk by ``margin`` metres, in EPSG:4326."""
    x0, y0 = TO_WGS84.transform(X0 + margin, Y0 - N * RES + margin)
    x1, y1 = TO_WGS84.transform(X0 + N * RES - margin, Y0 - margin)
    return box(x0, y0, x1, y1)


def _stack(days, **bands):
    """Dataset of ``bands`` (time, y, x) on the synthetic grid, CRS written."""
    coords = {"time": np.array([np.datetime64(d, "ns") for d in days]),
              "y": Y0 - RES * (np.arange(N) + 0.5),
              "x": X0 + RES * (np.arange(N) + 0.5)}
    ds = xr.Dataset({k: (("time", "y", "x"), v) for k, v in bands.items()}, coords=coords)
    return ds.rio.write_crs(CRS)


def _item(id_, day, **props):
    return SimpleNamespace(id=id_, datetime=dt.datetime.fromisoformat(day + "T10:30:00"),
                           properties=props)


@pytest.fixture
def fake_stac(monkeypatch):
    """Serve ``items`` from the search and ``data`` from odc.stac.load."""
    served = {}
    search = SimpleNamespace(items=lambda: iter(served["items"]))
    monkeypatch.setattr(sat, "_catalog", lambda: SimpleNamespace(search=lambda **kw: search))
    monkeypatch.setattr(sat.odc.stac, "load", lambda items, **kw: served["data"])

    def serve(items, data):
        served["items"], served["data"] = items, data
    return serve


def test_package_imports_with_satellite_deps():
    # A bad annotation in satellite.py once raised AttributeError at import,
    # which the ImportError guard in __init__ let through.
    assert gs._has_satellite
    assert gs.get_vegetation_surface_indices is sat.get_vegetation_surface_indices


def test_best_scene_ranks_time_steps_not_stac_order():
    days = ["2024-06-25", "2024-07-15", "2024-08-09"]
    valid = np.ones((3, N, N), bool)
    valid[0, :10] = False           # half clear
    valid[2, :2] = False            # nearly all clear
    valid[1, :] = False
    valid[1, 0, 0] = True           # cloudy, though the scene says 1 %
    ds = _stack(days, v=np.arange(3, dtype="float32")[:, None, None] * np.ones((3, N, N)))
    # STAC order: newest first, the opposite of the time axis.
    items = [_item("c", days[2], **{"eo:cloud_cover": 15.0}),
             _item("b", days[1], **{"eo:cloud_cover": 1.0}),
             _item("a", days[0], **{"eo:cloud_cover": 5.0})]
    valid = xr.DataArray(valid, dims=("time", "y", "x"), coords=ds.v.coords)
    best, n = sat._composite(ds.v.where(valid), valid, "best_scene", items)
    assert n == 1
    assert best.time.values == np.datetime64(days[2], "ns")


def test_best_scene_tie_broken_by_scene_cloud_cover():
    days = ["2024-06-25", "2024-07-15"]
    ds = _stack(days, v=np.zeros((2, N, N), "float32"))
    valid = xr.DataArray(np.ones((2, N, N), bool), dims=("time", "y", "x"), coords=ds.v.coords)
    items = [_item("b", days[1], **{"eo:cloud_cover": 3.0}),
             _item("a", days[0], **{"eo:cloud_cover": 8.0})]
    best, _ = sat._composite(ds.v, valid, "best_scene", items)
    assert best.time.values == np.datetime64(days[1], "ns")


def test_ndvi_offset_per_processing_baseline(fake_stac):
    # Same reflectance (red 0.05, NIR 0.40) before and after baseline 04.00:
    # the newer DNs carry +1000, and both days must give the same NDVI.
    days = ["2022-01-10", "2022-02-10"]
    red = np.stack([np.full((N, N), 500), np.full((N, N), 1500)]).astype("uint16")
    nir = np.stack([np.full((N, N), 4000), np.full((N, N), 5000)]).astype("uint16")
    scl = np.full((2, N, N), 4, "uint8")
    items = [_item("new", days[1], **{"s2:processing_baseline": "05.10"}),
             _item("old", days[0], **{"s2:processing_baseline": "03.00"})]
    fake_stac(items, _stack(days, B04=red, B08=nir, SCL=scl))
    ndvi = sat.get_ndvi(_aoi(), composition="median", crs=CRS)
    expected = (0.40 - 0.05) / (0.40 + 0.05)
    assert np.nanmin(ndvi.values) == pytest.approx(expected, abs=1e-5)
    assert np.nanmax(ndvi.values) == pytest.approx(expected, abs=1e-5)
    assert ndvi.attrs["n_scenes"] == 2


def test_lst_masks_qa_bits_and_clips_to_nan(fake_stac):
    # 40 °C in kelvin, as ST_B10 DNs.
    dn = round((40.0 + 273.15 - sat.LANDSAT_ST_OFFSET) / sat.LANDSAT_ST_SCALE)
    st = np.full((1, N, N), dn, "uint16")
    qa = np.full((1, N, N), 21824, "uint16")   # clear, low confidence of cloud
    qa[0, 10, 10] |= 1 << 3                     # cloud
    data = _stack(["2024-07-15"], lwir11=st, qa_pixel=qa)
    data["lwir11"].attrs["_FillValue"] = 0
    data["lwir11"].encoding["_FillValue"] = 0
    fake_stac([_item("l9", "2024-07-15", **{"eo:cloud_cover": 2.0})], data)
    lst = sat.get_lst(_aoi(margin=45), crs=CRS, resolution=RES)
    v = lst.sel(x=X0 + 105, y=Y0 - 105, method="nearest")
    assert np.isnan(float(v))
    finite = lst.values[np.isfinite(lst.values)]
    assert finite == pytest.approx(40.0, abs=0.01)
    assert lst.attrs["units"] == "degC"


def test_clip_gives_nan_outside_polygon_despite_fill_value():
    da = _stack(["2024-07-15"], v=np.full((1, N, N), 25.0, "float32")).v.isel(time=0)
    da.attrs["_FillValue"] = 0
    da.encoding["_FillValue"] = 0
    # A triangle: the corner beyond the hypotenuse lies outside it.
    x0, y0, x1, y1 = _aoi().bounds
    from shapely.geometry import Polygon
    clipped = sat._clip(da, Polygon([(x0, y0), (x1, y0), (x0, y1)]), CRS)
    assert np.isnan(clipped.values).any()
    assert not (clipped.values == 0).any()
    assert np.nanmax(clipped.values) == 25.0


def test_stack_keeps_clear_days_at_their_acquisition_time():
    # odc stamps each solar day with its first item's time; the stack carries
    # the mean of the day's items instead, and drops the all-cloudy day.
    days = ["2024-07-08", "2024-07-15", "2024-07-24"]
    ds = _stack(days, v=np.arange(3, dtype="float32")[:, None, None] * np.ones((3, N, N)))
    valid = np.ones((3, N, N), bool)
    valid[1] = False
    valid = xr.DataArray(valid, dims=("time", "y", "x"), coords=ds.v.coords)
    at = lambda stamp: SimpleNamespace(id=stamp, properties={},
                                       datetime=dt.datetime.fromisoformat(stamp + "+00:00"))
    items = [at("2024-07-24T10:41:00"), at("2024-07-15T10:35:00"),
             at("2024-07-08T10:38:00"), at("2024-07-08T10:38:24")]
    stack, n = sat._composite(ds.v.where(valid), valid, "stack", items)
    assert n == 2
    assert stack.dims == ("time", "y", "x")
    assert list(stack.time.values) == [np.datetime64("2024-07-08T10:38:12", "s"),
                                       np.datetime64("2024-07-24T10:41:00", "s")]
    assert list(stack.isel(x=0, y=0).values) == [0.0, 2.0]


def test_combined_indices_reject_stack():
    with pytest.raises(ValueError):
        sat.get_vegetation_surface_indices(_aoi(), composition="stack")


def test_urls_signed_at_read_time(monkeypatch):
    # A token signed at search time expires about an hour later, and a long
    # load would silently drop every later read: the hrefs must reach the load
    # unsigned and be signed one by one as they are read.
    opened = {}
    monkeypatch.setattr(sat.pystac_client.Client, "open",
                        lambda url, **kw: opened.update(kw) or SimpleNamespace())
    sat._catalog()
    assert "modifier" not in opened

    days = ["2024-07-15"]
    dn = round((30.0 + 273.15 - sat.LANDSAT_ST_OFFSET) / sat.LANDSAT_ST_SCALE)
    data = _stack(days, lwir11=np.full((1, N, N), dn, "uint16"),
                  qa_pixel=np.full((1, N, N), 21824, "uint16"))
    hrefs = ["https://landsateuwest.blob.core.windows.net/landsat-c2/x_ST_B10.TIF",
             "https://landsateuwest.blob.core.windows.net/landsat-c2/x_QA_PIXEL.TIF"]
    item = _item("l9", days[0], **{"eo:cloud_cover": 2.0})
    item.assets = {k: SimpleNamespace(href=h) for k, h in zip(("lwir11", "qa_pixel"), hrefs)}
    search = SimpleNamespace(items=lambda: iter([item]))
    monkeypatch.setattr(sat, "_catalog", lambda: SimpleNamespace(search=lambda **kw: search))
    signed, read = [], []
    monkeypatch.setattr(sat.planetary_computer, "sign",
                        lambda href: signed.append(href) or href + "?se=later&sig=x")

    def load(items, patch_url=None, **kw):
        for it in items:
            for asset in it.assets.values():
                assert "sig=" not in asset.href
                read.append(patch_url(asset.href))
        return data
    monkeypatch.setattr(sat.odc.stac, "load", load)
    sat.get_lst(_aoi(margin=45), crs=CRS, resolution=RES)
    assert signed == hrefs
    assert all("sig=" in href for href in read)


def _modis_item(platform, day):
    prefix = sat._MODIS_PLATFORM_PREFIX[platform]
    return SimpleNamespace(id=f"{prefix}.A{day}.h18v04.061", datetime=None,
                           properties={"start_datetime": day + "T00:00:00Z"})


def test_modis_quality_and_utc_time(fake_stac):
    days = ["2024-07-01", "2024-07-02"]
    k = lambda c: round((c + 273.15) / sat.MODIS_LST_SCALE)
    lst = np.full((2, N, N), k(30.0), "uint16")
    qc = np.zeros((2, N, N), "uint8")              # good quality, error <= 1 K
    qc[0, 0, :] = 0b01000001                         # other quality, <= 2 K: kept
    qc[0, 1, :] = 0b10000000                         # error <= 3 K: dropped
    qc[0, 2, :] = 0b00000010                         # not produced (cloud): dropped
    qc[1] = 0b00000010                               # the whole second day cloudy
    view = np.full((2, N, N), 135, "uint8")          # 13.5 h local solar time
    fake_stac([_modis_item("aqua", d) for d in days],
              _stack(days, LST_Day_1km=lst, QC_Day=qc, Day_view_time=view))
    out = sat.get_modis_lst(_aoi(), "2024-07-01", "2024-07-03", platforms=("aqua",),
                            passes=("day",), resolution=RES, crs=CRS)
    assert out.dims == ("obs", "y", "x")
    assert out.sizes["obs"] == 1                     # the cloudy day is left out
    assert list(out["platform"].values) == ["aqua"]
    assert list(out["pass"].values) == ["day"]
    rows = out.isel(obs=0).values
    assert np.isfinite(rows[0]).any() and np.nanmax(rows) == pytest.approx(30.0, abs=sat.MODIS_LST_SCALE)
    assert np.isnan(rows[1]).all() and np.isnan(rows[2]).all()
    lon_c = sum(_aoi().bounds[0::2]) / 2
    expected = np.datetime64("2024-07-01T00:00:00", "s") + np.timedelta64(
        int(round((13.5 - lon_c / 15) * 3600)), "s")
    assert abs(out.time.values[0] - expected) <= np.timedelta64(1, "s")
    assert out.attrs["missing_days"] == str({"aqua": 1})   # 3 Jul has no item


def _modis_year(year, n_obs=2, offset=0.0):
    """A synthetic get_modis_lst result for ``year`` on the test grid."""
    times = np.array([f"{year}-07-0{i + 1}T13:30:00" for i in range(n_obs)], dtype="datetime64[s]")
    da = xr.DataArray(np.full((n_obs, N, N), 30.0 + offset, "float32"), dims=("obs", "y", "x"),
                      coords={"y": Y0 - RES * (np.arange(N) + 0.5),
                              "x": X0 + RES * (np.arange(N) + 0.5),
                              "time": ("obs", times), "platform": ("obs", ["aqua"] * n_obs),
                              "pass": ("obs", ["day"] * n_obs)},
                      attrs={"missing_days": str({"aqua": 3})})
    return da.rio.write_crs(CRS)


def test_modis_lst_years_cache(monkeypatch, tmp_path):
    calls = []

    def fake(geom, start, end, **kw):
        year = int(start[:4])
        calls.append(year)
        if year == 2022:
            raise ValueError("No valid MODIS LST observation over the area.")
        return _modis_year(year, offset=year - 2023)

    monkeypatch.setattr(sat, "get_modis_lst", fake)
    kw = dict(cache_dir=str(tmp_path), name="m", resolution=RES, crs=CRS)
    out = sat.get_modis_lst_years(_aoi(margin=45), [2024, 2022, 2023], **kw)
    assert calls == [2022, 2023, 2024]
    assert out.dims == ("obs", "y", "x") and out.sizes["obs"] == 4
    assert out.attrs["years"] == [2023, 2024]                   # 2022 had nothing
    assert np.all(np.diff(out.time.values) > np.timedelta64(0, "s"))
    assert float(out.isel(obs=-1).mean()) == pytest.approx(31.0)
    assert list(out["platform"].values) == ["aqua"] * 4 and out.rio.crs is not None
    assert sorted(os.listdir(tmp_path)) == ["m_2023.tif", "m_2024.tif"]
    # Cached years are read back, not downloaded again ...
    calls.clear()
    again = sat.get_modis_lst_years(_aoi(margin=45), [2023, 2024], **kw)
    assert calls == [] and np.allclose(again.values, out.values)
    # ... unless asked, the query differs, or the cache does not cover the area.
    sat.get_modis_lst_years(_aoi(margin=45), [2023], update=True, **kw)
    sat.get_modis_lst_years(_aoi(margin=45), [2024], max_lst_error_k=3, **kw)
    bigger = box(*np.add(_aoi().bounds, [-0.01, -0.01, 0.01, 0.01]))
    sat.get_modis_lst_years(bigger, [2024], max_lst_error_k=3, **kw)
    assert calls == [2023, 2024, 2024]
    calls.clear()
    with pytest.raises(ValueError):
        sat.get_modis_lst_years(_aoi(), [2022], **kw)


@pytest.mark.skipif(os.environ.get("GREENSHADOW_LIVE_STAC") != "1",
                    reason="live Planetary Computer test: set GREENSHADOW_LIVE_STAC=1")
def test_live_lst_stack_and_modis():
    cubells = box(1.04, 41.83, 1.10, 41.88)
    stack = sat.get_lst(cubells, "2024-07-01", "2024-07-31", max_cloud_cover=60,
                        composition="stack", crs="EPSG:25831")
    assert stack.sizes["time"] >= 1
    hours = (stack.time.values - stack.time.values.astype("datetime64[D]")) / np.timedelta64(1, "h")
    assert ((10.0 <= hours) & (hours <= 11.5)).all()
    modis = sat.get_modis_lst(cubells, "2024-07-01", "2024-07-05", crs="EPSG:25831")
    assert set(modis["pass"].values) == {"day", "night"}


@pytest.mark.skipif(os.environ.get("GREENSHADOW_LIVE_STAC") != "1",
                    reason="live Planetary Computer test: set GREENSHADOW_LIVE_STAC=1")
def test_live_barcelona_common_grid():
    ds = sat.get_vegetation_surface_indices(
        box(2.150, 41.385, 2.170, 41.400),
        ndvi_start_date="2024-06-01", ndvi_end_date="2024-08-31",
        lst_start_date="2024-06-01", lst_end_date="2024-08-31",
        crs="EPSG:25831", resolution=10)
    assert set(ds.data_vars) == {"ndvi", "lst"}
    assert ds.rio.crs.to_epsg() == 25831
    assert ds.ndvi.shape == ds.lst.shape
    assert -1 <= float(ds.ndvi.min()) and float(ds.ndvi.max()) <= 1
    assert 10 < float(ds.lst.mean()) < 60
    assert ds.attrs["ndvi_n_scenes"] > 0 and ds.attrs["lst_n_scenes"] > 0
    # NaN only outside the polygon: the same pixels in both.
    assert (np.isnan(ds.ndvi.values) == np.isnan(ds.lst.values)).all()
