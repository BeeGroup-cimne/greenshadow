# -*- coding: utf-8 -*-
"""Visibility: the share of the land around from which a structure is seen."""

import math

import numpy as np
import pytest
from affine import Affine
from numba import cuda

from greenshadow.visibility import (COVERED, OPEN, WATER, VisibilityGrid, column,
                                    grid_points, parcel_points, visible_share)

RES = 30.0


def _grid(n=401, ground=None, surface=None, observer=None):
    """A flat square of n x n 30 m cells centred on (0, 0)."""
    half = n * RES / 2
    g = np.zeros((n, n), np.float32) if ground is None else ground
    return VisibilityGrid(g, g.copy() if surface is None else surface,
                          np.full((n, n), OPEN, np.uint8) if observer is None else observer,
                          Affine(RES, 0, -half, 0, -RES, half), "EPSG:25831", RES)


@pytest.mark.parametrize("gpu", [False] + ([True] if cuda.is_available() else []))
def test_flat_ground_and_the_horizon(gpu):
    share = visible_share(_grid(), [(0.0, 0.0)], heights=(1.0, 200.0),
                          radii_m=(1000.0, 5000.0), gpu=gpu)
    # Flat and open: everything within 5 km sees both (the 1 m structure's
    # horizon from a 2 m eye is ~9 km).
    assert share[0] == pytest.approx(100.0, abs=0.01)


def test_the_curvature_hides_a_low_structure_far_away():
    share = visible_share(_grid(1501), [(0.0, 0.0)], heights=(1.0, 200.0),
                          radii_m=(5000.0, 20000.0), gpu=cuda.is_available())
    low, high = share[0]
    assert low[0] == pytest.approx(100.0, abs=0.01)
    # Beyond ~9.2 km nobody sees a 1 m structure: well under half the
    # land within 20 km. A 200 m one is seen from all of it.
    assert 15.0 < low[1] < 30.0
    assert high[1] == pytest.approx(100.0, abs=0.01)


@pytest.mark.parametrize("gpu", [False] + ([True] if cuda.is_available() else []))
def test_a_wall_trees_and_water(gpu):
    n = 401
    surface = np.zeros((n, n), np.float32)
    observer = np.full((n, n), OPEN, np.uint8)
    c = n // 2
    surface[:, c + 10] = 20.0                    # a 20 m wall 300 m east, north to south
    observer[:c, :c] = WATER                     # the north-west quarter is sea
    observer[c:, :c] = COVERED                   # the south-west under trees
    share = visible_share(_grid(n, surface=surface, observer=observer), [(0.0, 0.0)],
                          heights=(3.0, 200.0), radii_m=(5000.0,), gpu=gpu)
    low, high = share[0, :, 0]
    # Land: the east half and the south-west quarter, 58.9 km2 within 5 km.
    # The 3 m structure is hidden behind the wall (all the east beyond
    # 300 m) and from under the trees: it is seen from the strip before the
    # wall only, 300 m x 10 km.
    assert low == pytest.approx(100.0 * 0.3 * 10.0 / (0.75 * math.pi * 25.0), abs=0.5)
    # The 200 m one clears the wall, but not the trees: about 2/3 of the land.
    assert high == pytest.approx(200.0 / 3.0, abs=3.0)


def test_cpu_and_gpu_agree():
    if not cuda.is_available():
        pytest.skip("no CUDA")
    rng = np.random.default_rng(0)
    n = 301
    ground = (rng.random((n, n)) * 30).astype(np.float32)
    surface = ground + (rng.random((n, n)) < 0.1) * 10
    grid = _grid(n, ground=ground, surface=surface.astype(np.float32))
    points = [(0.0, 0.0), (500.0, -300.0)]
    cpu = visible_share(grid, points, heights=(2.0, 100.0), radii_m=(1000.0, 3000.0), gpu=False)
    gpu = visible_share(grid, points, heights=(2.0, 100.0), radii_m=(1000.0, 3000.0), gpu=True)
    assert np.allclose(cpu, gpu, atol=0.05)


def test_points_of_parcels():
    import geopandas as gpd
    from shapely.geometry import box

    parcels = gpd.GeoDataFrame({"parcel_id": ["a", "b"]},
                               geometry=[box(0, 0, 300, 300), box(1000, 0, 1020, 20)],
                               crs="EPSG:25831")
    points, owner = parcel_points(parcels, 100.0)
    # a: its representative point and 9 grid centres; b, small: one point.
    assert (owner == 0).sum() == 10 and (owner == 1).sum() == 1
    assert len(grid_points(box(0, 0, 300, 300), 100.0)) == 9
    assert column(3.0, 5000.0) == "visible_pct_3m_5km"


def test_scenarios_take_their_height():
    import pandas as pd

    from greenshadow.visibility import scenario_visibility

    visibility = pd.DataFrame({column(1.0, 5000.0): [10.0], column(3.0, 5000.0): [30.0],
                               column(200.0, 5000.0): [90.0]}, index=pd.Index(["a"], name="pid"))
    table = pd.DataFrame({"pid": ["a", "a", "a", "b"], "height_m": [2.0, 4.5, 0.5, 2.0]})
    out = scenario_visibility(table, visibility, id_column="pid")
    # Between the PV heights, held at their ends; the 200 m turbine is not one.
    assert list(out["visible_pct_5km"].iloc[:3]) == [20.0, 30.0, 10.0]
    assert np.isnan(out["visible_pct_5km"].iloc[3])
