# -*- coding: utf-8 -*-
"""Crop rows on parcels of the common schema (outside Spain). Offline, synthetic rasters."""

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from greenshadow.crop_rows import (CROP_GROUP_SPACING_PRIORS, SIGPAC_SPACING_PRIORS,
                                   detect_crop_rows)

RES = 0.5
SIZE = 400  # 200 m square


def _raster(path, array):
    profile = dict(driver="GTiff", width=SIZE, height=SIZE, count=1, dtype="float32",
                   crs="EPSG:6708", transform=from_origin(0, SIZE * RES, RES, RES))
    with rasterio.open(path, "w", **profile) as out:
        out.write(array.astype("float32"), 1)
    return str(path)


def test_common_schema(tmp_path):
    """Vines 4 m apart north-south, read from ``crop_group``; ids and exclusions kept."""
    ground = np.full((SIZE, SIZE), 90.0)
    columns = np.arange(SIZE) * RES
    vines = (columns % 4.0) < 1.5                  # rows 1.5 m wide every 4 m, as in FVG
    dsm = ground + np.where(vines[None, :], 1.8, 0.0)
    dsm[: SIZE // 2] = ground[: SIZE // 2]         # vines only south of y = 100 m
    paths = dict(dsm_path=_raster(tmp_path / "dsm.tif", dsm),
                 dsm_no_vegetation_path=_raster(tmp_path / "nv.tif", ground))
    parcels = gpd.GeoDataFrame({
        "parcel_id": ["IT-G969.1", "IT-G969.2", "IT-G969.3", "IT-G969.4"],
        "crop_group": ["vineyard", "vineyard", "cereal", "vineyard"],
        "is_agricultural": [True, True, True, False],
        "pv_excluded": [False, True, False, False],
    }, geometry=[box(10, 10, 190, 90), box(10, 110, 90, 190), box(110, 110, 190, 190),
                 box(100, 100, 105, 105)], crs="EPSG:6708")
    saved = str(tmp_path / "crop_rows.gpkg")
    lines, out = detect_crop_rows(parcels, output_path=saved, **paths)
    assert sorted(out["parcel_id"]) == ["IT-G969.1", "IT-G969.3"]
    assert "uso_sigpac" not in out
    vineyard = out.set_index("parcel_id").loc["IT-G969.1"]
    assert vineyard["row_pattern"] == "rows"
    assert vineyard["row_spacing_m"] == pytest.approx(4.0, abs=0.15)
    assert min(vineyard["row_azimuth_deg"] % 180, 180 - vineyard["row_azimuth_deg"] % 180) < 2
    assert set(lines["parcel_id"]) == {"IT-G969.1"}
    # The next run reads the GeoPackage back, without SIGPAC's uses to filter on.
    cached_lines, cached = detect_crop_rows(parcels, output_path=saved, **paths)
    assert sorted(cached["parcel_id"]) == ["IT-G969.1", "IT-G969.3"]
    assert len(cached_lines) == len(lines)


def test_crop_group_priors():
    assert not set(CROP_GROUP_SPACING_PRIORS) & set(SIGPAC_SPACING_PRIORS)
    assert CROP_GROUP_SPACING_PRIORS["vineyard"][1] > SIGPAC_SPACING_PRIORS["VI"][1]
