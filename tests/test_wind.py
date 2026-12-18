# -*- coding: utf-8 -*-
"""Wind: GWA indicators, turbine siting and value."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from shapely.geometry import box

from greenshadow.parcel_pv import Economics
from greenshadow.pv_catalogue import load_catalogue
from greenshadow.wind import (Turbine, eligible_land, iec_class, place_turbines,
                              sample_gwa, value_turbines, wind_scenarios)

CRS = "EPSG:25831"


@pytest.fixture(scope="module")
def catalogue():
    return load_catalogue()


@pytest.fixture(scope="module")
def turbine(catalogue):
    return Turbine.from_catalogue(catalogue)


def _layer(path, value, x0=-5000.0, y1=5000.0, n=40, gradient=False):
    data = np.full((n, n), value, np.float32)
    if gradient:   # windier to the east
        data = data + np.linspace(0, 2, n, dtype=np.float32)[None, :]
    with rasterio.open(path, "w", driver="GTiff", width=n, height=n, count=1,
                       dtype="float32", crs=CRS, nodata=-9999.0,
                       transform=Affine(250, 0, x0, 0, -250, y1)) as dst:
        dst.write(data, 1)
    return path


def test_iec_class_and_value(turbine, catalogue):
    assert list(iec_class([9.0, 8.0, 6.0], turbine)) == [1, 2, 3]
    gwa = pd.DataFrame({"wind_speed_100m": [8.0], "wind_speed_150m": [8.6],
                        "cf_iec1": [0.30], "cf_iec2": [0.35], "cf_iec3": [0.40]})
    v = value_turbines(gwa, turbine, economics=Economics(), catalogue=catalogue,
                       price_eur_mwh=60.0).iloc[0]
    assert v["iec_class"] == 2 and v["capacity_factor"] == pytest.approx(0.35)
    assert v["wind_speed_hub"] == pytest.approx(8.0 + 0.6 * 20 / 50)
    assert v["energy_mwh"] == pytest.approx(5600 * 0.35 * 8.76 * 0.85)
    assert v["lcoe_eur_mwh_low"] < v["lcoe_eur_mwh"] < v["lcoe_eur_mwh_high"]
    assert v["npv_eur_low"] < v["npv_eur"] < v["npv_eur_high"]


def test_turbines_keep_their_distance():
    land = box(0, 0, 3000, 1000)
    sites = place_turbines(land, lambda p: p[:, 0], spacing_m=640.0)
    # Best first is the east edge; then every 640 m westwards, two rows.
    d = np.hypot(*(sites[:, None, :] - sites[None, :, :]).transpose(2, 0, 1))
    assert d[np.triu_indices(len(sites), 1)].min() >= 640.0
    assert sites[0, 0] == pytest.approx(2975.0)
    assert 5 <= len(sites) <= 10
    # Below the minimum score: none there.
    assert (place_turbines(land, lambda p: p[:, 0], spacing_m=640.0, min_score=2000.0)[:, 0]
            >= 2000.0).all()
    # Too steep everywhere: none.
    assert not len(place_turbines(land, lambda p: p[:, 0], spacing_m=640.0,
                                  slope=lambda p: np.full(len(p), 20.0), max_slope_deg=15.0))


def test_buildings_and_exclusions_keep_turbines_out(turbine):
    parcels = gpd.GeoDataFrame({"parcel_id": ["a", "b"], "exclusion_reason": [None, "lakes"]},
                               geometry=[box(0, 0, 2000, 2000), box(2000, 0, 4000, 2000)],
                               crs=CRS)
    houses = gpd.GeoDataFrame(geometry=[box(0, 0, 20, 20), box(1000, 1000, 1002, 1002)],
                              crs=CRS)
    land = eligible_land(parcels, buildings=houses, turbine=turbine)
    # The lake parcel is out; 500 m round the house, not round the 4 m2 shed.
    assert land.bounds[2] <= 2000.0
    assert not land.contains(box(0, 0, 400, 400).centroid)
    assert land.contains(box(990, 990, 1010, 1010).centroid)


def test_wind_scenarios(tmp_path, turbine, catalogue):
    paths = {"wind_speed_100m": _layer(tmp_path / "ws100.tif", 7.0, gradient=True),
             "wind_speed_150m": _layer(tmp_path / "ws150.tif", 7.6, gradient=True),
             "cf_iec2": _layer(tmp_path / "cf2.tif", 0.30, gradient=True),
             "cf_iec3": _layer(tmp_path / "cf3.tif", 0.35, gradient=True)}
    assert sample_gwa(paths, [(-4000.0, 4000.0)], CRS)["wind_speed_100m"].iloc[0] == \
        pytest.approx(7.0 + 2.0 * 4 / 39, abs=1e-5)       # the 5th column of 40
    parcels = gpd.GeoDataFrame({"parcel_id": ["w", "e"]},
                               geometry=[box(-4000, -2000, 0, 2000), box(0, -2000, 4000, 2000)],
                               crs=CRS)
    turbines, per_parcel = wind_scenarios(
        parcels, id_column="parcel_id", gwa_paths=paths, turbine=turbine,
        economics=Economics(), catalogue=catalogue, price_eur_mwh=60.0)
    assert len(turbines) > 4 and turbines["parcel_id"].notna().all()
    # Windier to the east: the first turbine taken stands there.
    assert turbines.iloc[0]["parcel_id"] == "e"
    cf = turbines.groupby("parcel_id")["capacity_factor"].mean()
    assert cf["e"] > cf["w"]
    assert per_parcel["n_turbines"].sum() == len(turbines)
    assert per_parcel.loc["e", "turbine_mw"] == pytest.approx(
        per_parcel.loc["e", "n_turbines"] * 5.6)
