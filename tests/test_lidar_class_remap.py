# -*- coding: utf-8 -*-
"""Classes relabelled as the LAZ points are read (FVG's unclassified vines). Offline."""

import laspy
import numpy as np
import pytest
import rasterio

from greenshadow import dsm_dem_estimation as dde
from greenshadow.pipelines.lidar_terrain import UNCLASSIFIED_AS_LOW_VEGETATION


def _las(path, x0):
    """A 40 x 40 m tile: ground at 90 m, a 1.5 m row of class-1 'vines' along x = x0 + 20."""
    rng = np.random.default_rng(0)
    x = x0 + rng.uniform(0, 40, 40_000)
    y = rng.uniform(0, 40, 40_000)
    vine = np.abs(x - (x0 + 20)) < 0.5
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales, header.offsets = [0.01] * 3, [x0, 0, 0]
    las = laspy.LasData(header)
    las.x, las.y = x, y
    las.z = np.where(vine, 91.5, 90.0)
    las.classification = np.where(vine, 1, 2).astype(np.uint8)
    las.write(str(path))
    return str(path)


@pytest.mark.parametrize("workers", [1, 2])
def test_unclassified_as_low_vegetation(tmp_path, workers):
    paths = [_las(tmp_path / "a.las", 0.0), _las(tmp_path / "b.las", 40.0)]

    def surface(name, classes, remap):
        out = tmp_path / f"{name}.tif"
        dde.build_digital_model_from_lidar_tiled(
            paths, out_path=str(out), out_classification_path=str(tmp_path / f"{name}_c.tif"),
            resolution=0.5, epsg=6708, classification=classes, aggregation="max",
            fill_gaps="nearest", n_workers=workers, class_remap=remap)
        with rasterio.open(out) as src, rasterio.open(tmp_path / f"{name}_c.tif") as cls:
            # The vine row of the first tile, x = 19.75-20.25 m: pixel column 40.
            return src.read(1)[:, 40], cls.read(1)[:, 40]

    dsm, no_vegetation = (1, 2, 3, 4, 5, 6, 8, 9, 17, 77), (1, 2, 6, 8, 17, 9, 77)
    # Class 1 is dropped from every model: the vines are in none.
    plain, _ = surface("plain", dsm, None)
    assert np.median(plain) == pytest.approx(90.0, abs=0.05)
    # Read as low vegetation they are in the DSM, and out of the bare one.
    vines, vine_class = surface("dsm", dsm, UNCLASSIFIED_AS_LOW_VEGETATION)
    assert np.median(vines) == pytest.approx(91.5, abs=0.05) and np.median(vine_class) == 3
    cleared, _ = surface("bare", no_vegetation, UNCLASSIFIED_AS_LOW_VEGETATION)
    assert np.median(cleared) == pytest.approx(90.0, abs=0.05)
    assert dde._CLASS_REMAP is None


def test_class_lut():
    lut = dde._class_lut({1: 3})
    assert lut[np.array([1, 2, 3], np.uint8)].tolist() == [3, 2, 3]
