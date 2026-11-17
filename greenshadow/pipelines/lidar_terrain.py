# -*- coding: utf-8 -*-
"""
The terrain stage of a pipeline with a classified LiDAR point cloud: the DSM,
the DSM without vegetation and the DEM, with their slope, aspect and class
rasters (``dsm_dem_estimation.build_digital_model_from_lidar_tiled``).

The classes are the ASPRS ones (2 ground, 3-5 vegetation, 6 building, 9
water, 17 bridge deck) plus the ICGC's 77, other constructions; a point cloud
without class 77 simply has none.
"""

from __future__ import annotations

import os

from ..dsm_dem_estimation import build_digital_model_from_lidar_tiled
from ..logging_utils import indent, info, success
from .base import TerrainModels

#: Building classes: ASPRS 6, bridge decks 17 and the ICGC's 77.
BUILDING_CLASSES = (6, 17, 77)

#: For surveys that leave low vegetation unclassified: class 1 read as low
#: vegetation (3). The builder drops class-1 points from every model
#: (``drop_unclassified_after_reclassify``), so such vegetation would be in
#: none; as class 3 it is in the DSM, out of the DSM without vegetation, and
#: canopy. The ICGC classifies its vegetation, and needs none of this.
UNCLASSIFIED_AS_LOW_VEGETATION = {1: 3}


def lidar_terrain_models(path) -> TerrainModels:
    """The rasters of the stage, at ``path(name)``."""
    return TerrainModels(
        dsm=path("dsm.tif"),
        dsm_class=path("dsm_class.tif"),
        dsm_slope=path("dsm_slope.tif"),
        dsm_aspect=path("dsm_aspect.tif"),
        dsm_no_vegetation=path("dsm_no_vegetation.tif"),
        dsm_no_vegetation_class=path("dsm_no_vegetation_class.tif"),
        dsm_no_vegetation_slope=path("dsm_no_vegetation_slope.tif"),
        dsm_no_vegetation_aspect=path("dsm_no_vegetation_aspect.tif"),
        dem=path("dem.tif"),
        dem_slope=path("dem_slope.tif"),
        dem_aspect=path("dem_aspect.tif"),
        svf=path("svf.tif"),
        svf_no_vegetation=path("svf_no_vegetation.tif"),
    )


def missing_terrain(t: TerrainModels):
    """The rasters still to build."""
    return [p for p in (t.dsm, t.dsm_no_vegetation, t.dem) if not os.path.exists(p)]


def build_lidar_terrain(t: TerrainModels, laz_paths, aoi, *, resolution, epsg, aoi_buffer_m,
                        rebuild=False, buildings=None, building_classes=BUILDING_CLASSES,
                        class_remap=None):
    """
    Build the DSM, the DSM without vegetation and the DEM of ``t`` from
    ``laz_paths`` (in EPSG ``epsg``) over ``aoi`` (EPSG:4326) and
    ``aoi_buffer_m`` around it, reusing any already on disk unless
    ``rebuild``. ``buildings`` (footprints, with a geometry) correct the
    LiDAR's building class where given. ``class_remap`` ({from: to})
    relabels the survey's classes as they are read, e.g.
    ``UNCLASSIFIED_AS_LOW_VEGETATION``.
    """
    common = dict(
        laz_paths=laz_paths,
        resolution=resolution,
        epsg=epsg,
        aoi=aoi,
        aoi_epsg=4326,
        aoi_buffer_in_meters=aoi_buffer_m,
        aggregation="max",
        # Classification correction from the cadastral footprints
        classification_correction_buildings_gdf=buildings,
        classification_correction_buildings_mode="strict",
        classification_correction_building_class_value=6,
        classification_correction_building_buffer_m=1,
        smooth_window_size=11,
        smooth_iterations=1,
        class_remap=class_remap,
    )
    # Construction cranes: the jib returns sit tens of metres above the
    # roofs and win the "max" aggregation, leaving a streak that casts a
    # long false shadow. Removed only when thin AND elongated AND standing
    # clear of everything around it AND seen through by the laser - so
    # chimneys, lift shafts and spires stay.
    surface = dict(common, building_classes=building_classes,
                   fill_gaps="smart_general", crane_removal=True)

    if not os.path.exists(t.dsm) or rebuild:
        with indent("Generating Digital Surface Model (DSM)"):
            build_digital_model_from_lidar_tiled(
                out_path=t.dsm,
                out_classification_path=t.dsm_class,
                out_slope_path=t.dsm_slope,
                out_aspect_path=t.dsm_aspect,
                classification=(1, 2, 3, 4, 5, 6, 8, 9, 17, 77),
                smooth_classes=(2, 3, 4, 5, 6, 8, 9, 17),
                smooth_mode={"terrain": "gaussian", "buildings": None,
                             "vegetation": None},
                **surface,
            )
            success(f"DSM generated: {t.dsm}")
    else:
        info(f"Using existing DSM: {t.dsm}")

    if not os.path.exists(t.dsm_no_vegetation) or rebuild:
        with indent("Generating Digital Surface Model (DSM) without vegetation"):
            build_digital_model_from_lidar_tiled(
                out_path=t.dsm_no_vegetation,
                out_classification_path=t.dsm_no_vegetation_class,
                out_slope_path=t.dsm_no_vegetation_slope,
                out_aspect_path=t.dsm_no_vegetation_aspect,
                classification=(1, 2, 6, 8, 17, 9, 77),
                smooth_classes=(2, 8, 6, 17, 9, 77),
                smooth_mode={"terrain": "gaussian", "buildings": None},
                **surface,
            )
            success(f"DSM without vegetation generated: {t.dsm_no_vegetation}")
    else:
        info(f"Using existing DSM without vegetation: {t.dsm_no_vegetation}")

    if not os.path.exists(t.dem) or rebuild:
        with indent("Generating Digital Elevation Model (DEM)"):
            build_digital_model_from_lidar_tiled(
                out_path=t.dem,
                out_slope_path=t.dem_slope,
                out_aspect_path=t.dem_aspect,
                classification=(2, 8, 17, 9),
                fill_gaps="dem",
                # Drop the points under the buildings of the DSM
                filter_raster_path=t.dsm_class,
                filter_raster_band=1,
                filter_points_from_class=[6, 17, 77],
                filter_mode="exclude",
                # and the isolated ones, before rasterising
                isolated_points_exclusion_ratio=0.9,
                isolated_window_size=7,
                # Class 6 because classification_correction_building_class_value=6
                smooth_classes=(1, 2, 6, 8, 17, 9),
                smooth_unary=True,
                smooth_mode="gaussian",
                **common,
            )
            success(f"DEM generated: {t.dem}")
    else:
        info(f"Using existing DEM: {t.dem}")
    return t
