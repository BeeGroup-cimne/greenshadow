# -*- coding: utf-8 -*-
"""Large grids: summed, shaded and modelled in bands and tiles, as if whole."""

import numpy as np
import pandas as pd
import pytest
import rasterio
from affine import Affine
from numba import cuda

from greenshadow import shader

H, W, RES = 70, 50, 0.5
TRANSFORM = Affine(RES, 0, 400000.0, 0, -RES, 4600000.0)
CRS = "EPSG:25831"


def _tif(path, bands, tags=None):
    bands = np.asarray(bands, np.float32).reshape(-1, H, W)
    with rasterio.open(path, "w", driver="GTiff", width=W, height=H, count=len(bands),
                       dtype="float32", crs=CRS, transform=TRANSFORM, nodata=-9999.0,
                       tiled=True, blockxsize=16, blockysize=16) as dst:
        dst.write(bands)
        if tags:
            dst.update_tags(**tags)
    return path


def _sun():
    times = pd.date_range("2023-01-01 06:00", "2023-12-31 18:00", freq="7D", tz="UTC")
    rng = np.random.default_rng(1)
    return pd.DataFrame({"datetime_utc": times,
                         "azimuth": rng.choice([100.0, 180.0, 250.0], len(times)),
                         "elevation": rng.choice([20.0, 45.0], len(times)),
                         "DNI": rng.uniform(100, 800, len(times)),
                         "DHI": rng.uniform(50, 200, len(times))})


@pytest.fixture(scope="module", params=["plain", "canopy"])
def hillshades(tmp_path_factory, request):
    root = tmp_path_factory.mktemp(request.param)
    rng = np.random.default_rng(2)
    folder = root / "hillshades"
    folder.mkdir()
    for az in (100, 180, 250):
        for alt in (20, 45):
            base = rng.uniform(0, 1, (H, W))
            if request.param == "canopy":
                paths = rng.uniform(0, 4, (shader.N_VEGETATION_CLASSES, H, W))
                _tif(folder / f"{az:03d}_{alt:02d}.tif", np.concatenate([base[None], paths]),
                     shader.CANOPY_RASTER_TAGS)
            else:
                _tif(folder / f"{az:03d}_{alt:02d}.tif", base)
    svf = _tif(root / "svf.tif", rng.uniform(0.5, 1, (H, W)))
    return root, folder, svf, request.param == "canopy"


@pytest.mark.parametrize("gpu", [False] + ([True] if cuda.is_available() else []))
def test_energy_in_bands_is_the_energy_whole(hillshades, monkeypatch, gpu):
    root, folder, svf, canopy = hillshades
    modes = ("total", "monthly", "fourier_poa", "vertical_basis", "tracking_basis")
    options = dict(modes=modes, hillshade_dir=folder, svf_path=svf, cuda=gpu,
                   canopy_leaf_type=0 if canopy else None)
    whole = shader.compute_surface_solar_energies(
        _sun(), out_path=root / f"whole_{gpu}.tif", **options)
    # 70 rows in bands of 16: four full ones and a short last one.
    monkeypatch.setattr(shader, "_energy_band_rows", lambda *a, **k: 16)
    banded = shader.compute_surface_solar_energies(
        _sun(), out_path=root / f"banded_{gpu}.tif", **options)
    for mode in modes:
        with rasterio.open(whole[mode]) as a, rasterio.open(banded[mode]) as b:
            assert a.count == b.count and a.descriptions == b.descriptions
            assert np.array_equal(a.read(), b.read())
    assert not list(root.glob("*.part"))


def test_band_rows_fit_the_memory(monkeypatch):
    import psutil

    class Memory:
        available = 8e9

    monkeypatch.setattr(psutil, "virtual_memory", lambda: Memory)
    # A small grid fits whole; Alcórrego's at 0.5 m does not, and its bands
    # come in whole 256-row tiles.
    assert shader._energy_band_rows(["total"], (1000, 1000)) == 1000
    rows = shader._energy_band_rows(["total", "fourier_poa", "fourier_decomposition"],
                                    (27545, 41288), cuda_free=40e9)
    assert 256 <= rows < 27545 and rows % 256 == 0
    per_row = shader._cuda_solar_bytes(["total", "fourier_poa", "fourier_decomposition"],
                                       (1, 41288))
    assert rows * per_row <= 0.7 * 40e9


def _terrain(root):
    """A hill with a grove on it: DSM, DEM and LiDAR classes."""
    yy, xx = np.mgrid[0:H, 0:W]
    dem = 100 + 8 * np.exp(-((yy - 35) ** 2 + (xx - 25) ** 2) / 300.0)
    rng = np.random.default_rng(3)
    classes = np.full((H, W), 2, np.uint8)
    dsm = dem.copy()
    for r, c in rng.integers(5, (H - 5, W - 5), (25, 2)):
        disc = (yy - r) ** 2 + (xx - c) ** 2 <= 9
        dsm[disc] = np.maximum(dsm[disc], dem[disc] + rng.uniform(4, 9))
        classes[disc] = 5
    paths = {}
    for name, data in (("dsm", dsm), ("dem", dem), ("class", classes)):
        paths[name] = _tif(root / f"{name}.tif", data)
    return paths


@pytest.mark.skipif(not cuda.is_available(), reason="no CUDA")
def test_hillshades_streamed_from_the_gpu(tmp_path, monkeypatch):
    t = _terrain(tmp_path)
    canopy = shader.build_canopy_model_from_rasters(t["dsm"], t["dem"], t["class"])
    positions = [(120.0, 25.0), (200.0, 50.0)]
    whole = shader.generate_multiple_hillshades_gdal(
        str(tmp_path / "whole"), t["dsm"], positions, canopy=canopy, cuda=True)
    monkeypatch.setattr(shader, "_HILLSHADE_STREAM_PX", 0)
    monkeypatch.setattr(shader, "_HILLSHADE_STREAM_ROWS", 16)
    streamed = shader.generate_multiple_hillshades_gdal(
        str(tmp_path / "streamed"), t["dsm"], positions, canopy=canopy, cuda=True)
    for a, b in zip(sorted(whole), sorted(streamed)):
        with rasterio.open(a) as x, rasterio.open(b) as y:
            assert x.count == y.count == 1 + shader.N_VEGETATION_CLASSES
            assert x.tags().get("GREENSHADOW_CANOPY") == y.tags().get("GREENSHADOW_CANOPY")
            assert x.descriptions == y.descriptions
            assert np.array_equal(x.read(), y.read())


def test_masked_max():
    values = np.arange(12, dtype=np.float32).reshape(4, 3)
    mask = values < 7
    assert shader._masked_max(values, mask, rows=1) == 6.0
    assert shader._masked_max(values, None, rows=3) == 11.0
    assert shader._masked_max(values, np.zeros_like(mask)) == 0.0


@pytest.mark.parametrize("growth", [shader.NO_GROWTH,
                                    shader.VegetationGrowth(years=3.0, height_gain_m=0.9,
                                                            crown_gain_m=0.6)])
def test_canopy_in_tiles_is_the_canopy_whole(tmp_path, growth):
    t = _terrain(tmp_path)
    whole = shader.build_canopy_model_from_rasters(t["dsm"], t["dem"], t["class"],
                                                   growth=growth)
    # Tiles of 24 px cut through crowns of up to 18 px.
    tiled = shader._build_canopy_model_tiled(t["dsm"], t["dem"], t["class"], growth=growth,
                                             cache_dir=str(tmp_path / "tiles"), tile=24,
                                             halo=48)
    order = lambda m: np.lexsort((m.trees["col"], m.trees["row"]))  # noqa: E731
    for key in ("row", "col", "height_m", "crown_radius_m"):
        assert np.array_equal(whole.trees[key][order(whole)], tiled.trees[key][order(tiled)])
    for field in ("crown_top", "crown_base", "class_index", "opaque", "render_surface"):
        a, b = getattr(whole, field), getattr(tiled, field)
        assert isinstance(b, np.memmap) and a.dtype == b.dtype
        assert np.allclose(a, b, atol=1e-4), field


def test_canopy_holes_far_from_data(tmp_path):
    t = _terrain(tmp_path)
    with rasterio.open(t["dsm"]) as src:
        dsm = src.read(1)
    dsm[:, :30] = -9999.0                     # a wide band of no data
    _tif(tmp_path / "dsm.tif", dsm)
    tiled = shader._build_canopy_model_tiled(t["dsm"], t["dem"], t["class"],
                                             cache_dir=str(tmp_path / "tiles"), tile=16,
                                             halo=8)
    # Every pixel filled: from the tile and halo, or the coarse grid beyond.
    assert np.isfinite(tiled.opaque).all() and np.isfinite(tiled.render_surface).all()
    assert tiled.opaque[:, :30].min() > 90.0
