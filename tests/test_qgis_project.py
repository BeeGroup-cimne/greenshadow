# -*- coding: utf-8 -*-
"""The QGIS project of a run: VRTs, the manifest, and the project when PyQGIS is there."""

import json
import zipfile

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import LineString, Point, box

from greenshadow import qgis_project

CRS = "EPSG:2100"
X0, Y0 = 560_000.0, 3_880_000.0


def _tif(path, data, res=10.0, nodata=-9999.0, descriptions=None):
    data = np.asarray(data, dtype=np.float32)
    data = data[None] if data.ndim == 2 else data
    with rasterio.open(path, "w", driver="GTiff", height=data.shape[1], width=data.shape[2],
                       count=data.shape[0], dtype="float32", crs=CRS, nodata=nodata,
                       transform=from_origin(X0, Y0 + data.shape[1] * res, res, res)) as dst:
        dst.write(data)
        for i, d in enumerate(descriptions or [], start=1):
            dst.set_band_description(i, d)
    return path


def test_irradiation_vrt(tmp_path):
    # Wh per 10 m pixel: 1.5e8 direct + 0.5e8 diffuse = 2,000 kWh/m².
    direct = np.full((4, 5), 1.5e8)
    diffuse = np.full((4, 5), 0.5e8)
    direct[0, 0] = diffuse[0, 0] = -9999.0          # outside the area, in both bands
    total = _tif(tmp_path / "total.tif", np.stack([direct, diffuse]),
                 descriptions=["Direct", "Diffuse"])
    (tmp_path / "qgis").mkdir()
    vrt = qgis_project.irradiation_vrt(total, tmp_path / "qgis" / "total.vrt")
    with rasterio.open(vrt) as src:
        assert src.count == 3 and src.descriptions == ("global", "direct", "diffuse")
        glob, dir_, dif = src.read(1), src.read(2), src.read(3)
        assert glob[1, 1] == pytest.approx(2000.0) and dir_[1, 1] == pytest.approx(1500.0)
        assert dif[1, 1] == pytest.approx(500.0)
        assert glob[0, 0] == src.nodata                  # nodata stays nodata
    day = qgis_project.irradiation_vrt(total, tmp_path / "qgis" / "day.vrt", per_day=True)
    with rasterio.open(day) as src:
        assert src.read(1)[1, 1] == pytest.approx(2.0e6)  # Wh/m²


def test_hillshade_stack(tmp_path):
    folder = tmp_path / "hillshades"
    folder.mkdir()
    for name, value in (("090_10", 0.2), ("180_60", 0.9), ("270_15", 0.4)):
        _tif(folder / f"{name}.tif", np.full((3, 3), value))
    vrt, n, highest = qgis_project.hillshade_stack_vrt(folder, tmp_path / "stack.vrt")
    assert n == 3 and highest == 2
    with rasterio.open(vrt) as src:
        assert src.count == 3 and "elevation 60°" in src.descriptions[1]
        assert src.read(2)[0, 0] == pytest.approx(0.9)
    assert qgis_project.hillshade_stack_vrt(tmp_path / "missing", tmp_path / "x.vrt") is None


@pytest.fixture
def run_dir(tmp_path):
    """A small run: DEM, slope, annual total and hillshades, grid, parcels, PV best."""
    out = tmp_path / "Somewhere"
    (out / "2023" / "hillshades").mkdir(parents=True)
    (out / "grid").mkdir()
    (out / "parcels").mkdir()
    _tif(out / "dem.tif", np.arange(20.0).reshape(4, 5))
    _tif(out / "dem_slope.tif", np.full((4, 5), 0.1))
    _tif(out / "2023" / "annual_solar_exposure_total.tif",
         np.stack([np.full((4, 5), 1.5e8), np.full((4, 5), 0.5e8)]))
    _tif(out / "2023" / "hillshades" / "180_60.tif", np.full((4, 5), 1.0))
    cells = gpd.GeoDataFrame(
        {"parcel_id": ["A", "B"], "crop_group": ["olive", None],
         "exclusion_reason": [None, "greenhouse"], "natura2000_share": [0.5, 0.0]},
        geometry=[box(X0, Y0, X0 + 20, Y0 + 20), box(X0 + 20, Y0, X0 + 40, Y0 + 20)],
        crs=CRS)
    cells.to_parquet(out / "parcels" / "cells.parquet")
    best = cells.assign(best_system=["pv_fixed", "apv_interspace"],
                        best_npv_eur=[1e5, 2e5], parcel_area_m2=[400.0, 400.0])
    best.to_file(out / "parcel_pv.gpkg", layer="parcel_pv_best")
    best.to_file(out / "parcel_pv.gpkg", layer="ppv_pv_fixed_NS_10.4m")
    gpd.GeoDataFrame({"line_id": ["1"], "voltage_level": ["HV"]}, crs=CRS,
                     geometry=[LineString([(X0, Y0), (X0 + 40, Y0 + 40)])]).to_file(
        out / "grid" / "grid_lines.gpkg")
    gpd.GeoDataFrame({"node_id": ["n"], "kind": ["primary_substation"], "name": ["S"]},
                     crs=CRS, geometry=[Point(X0, Y0)]).to_file(out / "grid" / "grid_nodes.gpkg")
    return out


def _layers(manifest):
    out = {}

    def walk(group, path):
        for layer in group["layers"]:
            out[layer["name"]] = dict(layer, group=path + [group["name"]])
        for child in group["groups"]:
            walk(child, path + [group["name"]])
    for group in manifest["groups"]:
        walk(group, [])
    return out


def test_manifest(run_dir):
    extra = [{"name": "Partner", "layers": [{
        "name": "Natura 2000", "key": "natura", "style": "fill",
        "frame": gpd.GeoDataFrame({"code": ["X"]}, geometry=[box(X0, Y0, X0 + 5, Y0 + 5)],
                                  crs=CRS)}]}]
    manifest = qgis_project.project_manifest(run_dir, extra_groups=extra)
    layers = _layers(manifest)
    assert manifest["project"].endswith("Somewhere/Somewhere.qgz") and manifest["crs"] == CRS
    groups = [g["name"] for g in manifest["groups"]]
    assert groups[0] == "PV fields and agrivoltaics" and groups[-1] == "Basemaps"
    assert {"Grid", "Parcels and crops", "Regional layers", "Irradiation 2023",
            "Terrain"} <= set(groups)
    # What opens on: the results over the satellite, not the opaque rasters.
    visible = {n for n, l in layers.items() if l.get("visible")}
    assert {"Best system per parcel", "Lines, by voltage",
            "Satellite (Esri World Imagery)"} <= visible
    assert "DEM" not in visible and "Global irradiation, kWh/m²" not in visible
    # Styles and their parameters.
    assert layers["DEM"]["style"] == "elevation" and layers["DEM"]["params"]["p98"] > 0
    assert layers["DEM: slope"]["style"] == "slope"
    irradiation = layers["Global irradiation, kWh/m²"]
    assert irradiation["source"].endswith(".vrt")
    assert irradiation["params"]["p2"] == pytest.approx(2000.0)
    assert layers["Shades: 1 sun positions, one per band"]["params"]["band"] == 1
    assert layers["pv_fixed_NS_10.4m"]["group"][-1].startswith("Layouts of every scenario")
    # Parquet into the project's GeoPackage, the filtered views as their own layers.
    store = run_dir / "qgis" / "layers.gpkg"
    assert layers["Parcels: crop"]["source"] == str(store)
    excluded = gpd.read_file(store, layer=layers["Parcels excluded from PV"]["layer"])
    assert list(excluded["parcel_id"]) == ["B"]
    assert layers["Parcels excluded from PV"].get("subset") is None
    natura = gpd.read_file(store, layer=layers["Parcels: share in Natura 2000"]["layer"])
    assert list(natura["parcel_id"]) == ["A"]
    assert layers["Natura 2000"]["group"] == ["Regional layers", "Partner"]
    json.dumps(manifest)


@pytest.mark.skipif(qgis_project.qgis_python() is None, reason="no Python with PyQGIS")
def test_write_project(run_dir):
    path = qgis_project.write_qgis_project(run_dir)
    assert path is not None
    with zipfile.ZipFile(path) as z:
        qgs = z.read(next(n for n in z.namelist() if n.endswith(".qgs"))).decode()
    assert "Best system per parcel" in qgs and "singlebandpseudocolor" in qgs
    assert "./dem.tif" in qgs                         # paths relative to the project


def test_raster_stats_exact(tmp_path):
    # One outlier and one rare class, both between the pixels a sample reads.
    dem = np.full((40, 40), 100.0)
    dem[1, 1] = 900.0
    stats = qgis_project._raster_stats(_tif(tmp_path / "dem.tif", dem), max_width=10)
    assert stats["max"] == 900.0 and stats["min"] == 100.0
    assert stats["p2"] == stats["p98"] - 1.0 == 100.0
    classes = np.full((40, 40), 2, dtype=np.uint8)
    classes[1, 1] = 7
    path = tmp_path / "classes.tif"
    with rasterio.open(path, "w", driver="GTiff", height=40, width=40, count=1,
                       dtype="uint8", crs=CRS, transform=from_origin(X0, Y0, 10, 10)) as dst:
        dst.write(classes, 1)
    assert qgis_project._raster_stats(path, max_width=10)["values"] == [2, 7]


def test_grid_of_the_region(run_dir, tmp_path):
    # The run's grid was clipped from the region's: the project shows the
    # region's lines and nodes, the run's areas served by each node.
    region = tmp_path / "grid_capacity" / "regions" / "CRE"
    region.mkdir(parents=True)
    for name in ("grid_lines.gpkg", "grid_nodes.gpkg"):
        (region / name).write_bytes((run_dir / "grid" / name).read_bytes())
    (region / "REGION.json").write_text(json.dumps({"pilot": "CRE", "name": "Crete"}))
    (run_dir / "grid" / "region.json").write_text(json.dumps(
        {"pilot": "CRE", "name": "Crete", "dir": "../../grid_capacity/regions/CRE"}))
    assert qgis_project.grid_region_dir(run_dir / "grid") == region.resolve()
    layers = _layers(qgis_project.project_manifest(run_dir))
    lines = layers["Lines, by voltage"]
    assert lines["group"] == ["Grid of Crete"]
    assert lines["source"] == str(region.resolve() / "grid_lines.gpkg")
    # Runs before region.json: the note of SOURCES.txt.
    (run_dir / "grid" / "region.json").unlink()
    (run_dir / "grid" / "SOURCES.txt").write_text(
        f"- Clipped from the grid of Crete, built whole and matched once: {region}\n")
    assert qgis_project.grid_region_dir(run_dir / "grid") == region.resolve()
    (run_dir / "grid" / "SOURCES.txt").unlink()
    assert qgis_project.grid_region_dir(run_dir / "grid") is None


def test_run_wd(tmp_path):
    assert qgis_project.run_wd(tmp_path / "results" / "Greece" / "Tybakio") == tmp_path.resolve()
    assert qgis_project.run_wd(tmp_path / "Tybakio") == tmp_path.resolve()
