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
