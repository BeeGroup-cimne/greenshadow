# -*- coding: utf-8 -*-
"""The roof stage shared by the LiDAR pipelines, and Overture's building uses. Offline."""

import argparse

import geopandas as gpd
import laspy
import numpy as np
import pandas as pd
import pytest
from rasterio.transform import from_origin
from shapely.geometry import box

from greenshadow import buildings_infer
from greenshadow.overture import overture_building_uses
from greenshadow.pipelines import lidar_roofs
from greenshadow.pipelines.catalonia import CataloniaMunicipalityPipeline
from greenshadow.pipelines.fvg import FVGMunicipalityPipeline
from greenshadow.pipelines.portugal import PortugalAreaPipeline


def _laz(path, x0, y0, size=100.0, classes=(6, 2)):
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = (0.01, 0.01, 0.01)
    header.offsets = (x0, y0, 0.0)
    las = laspy.LasData(header)
    las.x = np.array([x0 + 10.0, x0 + size])
    las.y = np.array([y0 + 10.0, y0 + size])
    las.z = np.array([105.0, 100.0])
    las.classification = np.array(classes, dtype=np.uint8)
    las.write(path)


def test_laz_tiles_name_their_files(tmp_path):
    _laz(tmp_path / "LO-1-04-2024_v01.laz", 1000, 2000)
    tiles = lidar_roofs.laz_tiles([tmp_path / "LO-1-04-2024_v01.laz"])
    assert tiles[0]["properties"]["path"].endswith("LO-1-04-2024_v01.laz")
    ring = np.array(tiles[0]["geometry"]["coordinates"][0])
    assert ring[:, 0].min() == pytest.approx(1010) and ring[:, 0].max() == pytest.approx(1100)
    # The detector reads the file the tile names, not an ICGC name in laz_dir.
    points = buildings_infer._get_building_lidar_points(
        dem=np.zeros((40, 40)), min_height_m=None, transform=from_origin(1000, 2200, 5, 5),
        laz_dir=str(tmp_path), tiles=tiles,
        lidar_allowed_classes=(6,), aoi=box(1000, 2000, 1050, 2050))
    assert points is not None and len(points) == 1


def test_overture_building_uses():
    buildings = pd.DataFrame({
        "class": ["warehouse", "barn", "house", None, None, "shed", None],
        "subtype": ["commercial", "agricultural", "residential", "education", "agricultural",
                    "outbuilding", None]})
    assert list(overture_building_uses(buildings)) == [
        "industrial", "agriculture", "residential", "services", "agriculture", None, None]


def test_building_uses_from_the_largest_overlap():
    class Pipeline(lidar_roofs.LidarRoofs):
        def roof_buildings(self):
            return gpd.GeoDataFrame({"building_use": ["agriculture", "residential", None]},
                                    geometry=[box(0, 0, 10, 10), box(8, 0, 30, 10),
                                              box(40, 0, 50, 10)], crs=3763)

    planes = gpd.GeoDataFrame({"part_id": [1, 1, 2]},
                              geometry=[box(0, 0, 9, 10), box(9, 0, 12, 10), box(40, 0, 50, 10)],
                              crs=3763)
    # Roof 1 is mostly over the barn; roof 2's building has no use.
    assert Pipeline().building_uses(planes) == {1: "agriculture"}


def test_roof_settings():
    parser = argparse.ArgumentParser()
    lidar_roofs.add_roof_arguments(parser)
    settings = lidar_roofs.roof_settings(parser.parse_args(
        ["--roof-imagery", "--no-sam3", "--orthophoto-year", "2018"]), parser)
    assert settings["roofs"] and settings["orthophoto_year"] == 2018
    assert settings["roof_obstacles"].imagery and not settings["roof_obstacles"].sam3
    assert lidar_roofs.roof_settings(parser.parse_args(["--no-roofs", "--no-roof-obstacles"]),
                                     parser) == {"roofs": False, "roof_obstacles": None}
    with pytest.raises(SystemExit):
        lidar_roofs.roof_settings(parser.parse_args(["--roof-imagery", "--no-roof-obstacles"]),
                                  parser)
    without = argparse.ArgumentParser()
    lidar_roofs.add_roof_arguments(without, imagery=False)
    with pytest.raises(SystemExit):
        without.parse_args(["--roof-imagery"])


def test_pipelines_share_the_roof_stage():
    for pipeline in (CataloniaMunicipalityPipeline, PortugalAreaPipeline, FVGMunicipalityPipeline):
        assert pipeline.detect_roofs is lidar_roofs.LidarRoofs.detect_roofs
        assert pipeline.building_uses is lidar_roofs.LidarRoofs.building_uses
    # FVG's class 1 is vegetation: not read for the roof planes.
    assert 1 not in FVGMunicipalityPipeline.roof_lidar_class_values
    assert 1 in PortugalAreaPipeline.roof_lidar_class_values
