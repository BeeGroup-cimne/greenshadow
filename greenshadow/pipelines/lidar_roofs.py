# -*- coding: utf-8 -*-
"""
The roof stage of a pipeline with a classified LiDAR point cloud: roof
planes from the DSM without vegetation and its class raster, refined with the
building returns (``buildings_infer.detect_roof_planes_tiled``), the LAZ the
roof obstacles are read from, and the use of the building under each roof.

``LidarRoofs`` is mixed into the Catalan, Portuguese and FVG pipelines. A
pipeline gives it

* ``roof_laz_paths()``: the LAZ files over the area, once the terrain stage
  has found them;
* ``roof_laz_tiles()``: those files as tiles for the detector, by default
  from their headers (``laz_tiles``); the Catalan pipeline gives the ICGC's
  own tile index;
* ``roof_buildings()``: footprints with a ``building_use`` (the Spanish
  cadastre's codes or the classes of ``rooftop_economics.use_class``), or
  None.

The detector's settings were tuned on the digitised Alpicat roofs (ICGC,
~11 points/m2); the DGT survey has the same density. The class tuples are
class attributes, for surveys that use classes differently.
"""

from __future__ import annotations

import os
from typing import Optional

from ..buildings_infer import detect_roof_planes_tiled, filter_roof_planes_by_aoi
from ..logging_utils import indent, info, success, warning
from ..roofs_3d import roof_planes_3d
from .base import RoofLidar, RoofPlanes, TerrainModels
from .lidar_terrain import BUILDING_CLASSES


def laz_tiles(paths):
    """
    ``paths`` as the tiles the roof detector reads (GeoJSON-like features:
    the box of each header, the file in ``properties["path"]``).
    """
    import laspy

    tiles = []
    for path in paths:
        with laspy.open(path) as reader:
            (x0, y0), (x1, y1) = reader.header.mins[:2], reader.header.maxs[:2]
        tiles.append({"type": "Feature", "properties": {"path": str(path)},
                      "geometry": {"type": "Polygon", "coordinates": [[
                          [x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}})
    return tiles


def overture_roof_buildings(area, *, crs, cache_dir):
    """
    Overture's buildings over ``area`` (a polygon in ``crs``) with a
    ``building_use`` (``overture.overture_building_uses``), for the regions
    without a building cadastre; None, with a warning, if Overture cannot be
    read. Only their uses are taken: the roofs themselves come from the
    LiDAR's building class, which Overture's footprints (OSM, and
    Microsoft's machine-learnt ones where OSM has none) would only degrade.
    """
    from ..overture import overture_building_uses, overture_buildings

    try:
        buildings = overture_buildings(area, cache_dir, crs=crs)
    except Exception as exc:  # no network, no DuckDB extension ...
        warning(f"Overture's buildings could not be read ({exc}); roofs without a use")
        return None
    buildings["building_use"] = overture_building_uses(buildings)
    tagged = buildings["building_use"].notna()
    info(f"{len(buildings)} Overture buildings ({buildings.release.iloc[0] if len(buildings) else '-'}), "
         f"{int(tagged.sum())} with a use: "
         + ", ".join(f"{k} {v}" for k, v in buildings.loc[tagged, "building_use"]
                     .value_counts().items()))
    return buildings

class LidarRoofs:
    """``detect_roofs``, ``roof_lidar`` and ``building_uses`` from the LiDAR."""

    #: Classes of the class raster taken for buildings, and the returns the
    #: roof planes are refined with (the ICGC's: 7 noise and 12 overlap are
    #: kept, 17 bridges and 77 other constructions are theirs).
    roof_building_class_values = (6, 7, 12, 17, 77)
    roof_lidar_class_values = (1, 2, 6, 7, 8, 12, 17, 77)
    #: Returns read for the roof obstacles: unclassified plus the building
    #: classes. Class 77, "other constructions", is where most rooftop
    #: structures are in the ICGC survey: on the Alpicat test window its
    #: returns inside the roof planes stand a median 0.95 m above them,
    #: against 0.00 m for class 6.
    roof_obstacle_classes = (1,) + BUILDING_CLASSES

    def roof_laz_paths(self):
        raise NotImplementedError

    def roof_laz_tiles(self):
        if getattr(self, "_roof_tiles", None) is None:
            self._roof_tiles = laz_tiles(self.roof_laz_paths())
        return self._roof_tiles

    def roof_buildings(self):
        return None

    def detect_roofs(self, aoi, terrain: TerrainModels) -> Optional[RoofPlanes]:
        cfg = self.config
        roof_planes_path = self.path("roofs.gpkg")
        # The detector's own output, facets still on the pixel grid.
        raster_planes_path = roof_planes_path.replace(".gpkg", "_rasterised.gpkg")
        # The refined DSM the detector builds from the LiDAR is the surface the
        # planes were fitted to, so it is the one to sample for their heights.
        roof_dsm_path = terrain.dsm_no_vegetation.replace(".tif", "_roofs.tif")

        if (not os.path.exists(raster_planes_path) or not os.path.exists(roof_dsm_path)
                or cfg.recalculate_digital_models):
            with indent("Detecting the roof planes"):
                planes = detect_roof_planes_tiled(**self.roof_detection_options(
                    aoi, terrain, raster_planes_path))
                success(f"Roof planes detected: {len(planes)} facets on "
                        f"{planes.part_id.nunique()} roofs")
        else:
            # Trims a file detected before the AOI filter existed; a no-op on
            # one detected with it.
            planes = filter_roof_planes_by_aoi(raster_planes_path, aoi, aoi_crs="EPSG:4326")
            info(f"Using existing roof planes: {raster_planes_path}")

        if getattr(cfg, "render_roof_3d_view", False):
            self._render_roofs_3d(planes, roof_dsm_path if os.path.exists(roof_dsm_path)
                                  else terrain.dsm_no_vegetation,
                                  roof_planes_path.replace(".gpkg", "_3d.html"))
        return RoofPlanes(planes=planes, dsm_path=roof_dsm_path)

    def roof_lidar(self, aoi) -> Optional[RoofLidar]:
        return RoofLidar(paths=self.roof_laz_paths(), classes=self.roof_obstacle_classes)

    def roof_detection_options(self, aoi, terrain: TerrainModels, output_path) -> dict:
        """
        Arguments of ``detect_roof_planes_tiled``, tuned on the digitised
        Alpicat roofs. Override in a subclass to experiment.

        The raster detector is used rather than the point-native v2: its region
        growing stays continuous across a roof, where v2 stops at every crease
        and thin patch. What it reads is improved instead: the LiDAR returns
        are segmented into planes over their Delaunay graph and each point is
        pulled toward its segment's plane before rasterising the refined roof
        DSM. That drops the ranging noise the slope raster inherits without
        rounding off the ridges, which is why smooth_sigma stays off.
        """
        return dict(
            dsm_path=terrain.dsm_no_vegetation,
            slope_path=terrain.dsm_no_vegetation_slope,
            aspect_path=terrain.dsm_no_vegetation_aspect,
            dsm_class_path=terrain.dsm_no_vegetation_class,
            dem_path=terrain.dem,
            laz_dir=self.config.laz_dir,
            laz_tiles=self.roof_laz_tiles(),
            min_height_m=1.5,
            building_class_value=self.roof_building_class_values,
            lidar_class_values=self.roof_lidar_class_values,
            lidar_refinement=True,
            # 0.20 m only pays off because refined_aggregation="tin" fills
            # every pixel from the triangulation. Raise it to 0.25-0.30 if the
            # returns are sparser than ~8 pts/m2: on a 6 pts/m2 test 0.20 cost
            # 15 points of coverage.
            resolution_refined=0.20,
            # Sample the refined DSM off the Delaunay triangulation of the
            # returns instead of binning them. Binning leaves about half the
            # pixels empty at this density, and the gap filler that takes them
            # minimises curvature - rounding the facets being looked for.
            refined_aggregation="tin",
            # 8, not 9: averaged over three RANSAC seeds, 9 cost 0.015 of mean
            # IoU against the digitised Alpicat roofs and 7 cost 0.02.
            normal_tolerance_deg=8,
            ransac_threshold=0.05,   # measured inert 0.05-0.2
            # Slope is in RADIANS; drops the near-vertical wall pixels.
            dsm_max_slope_filter=1.9,
            # 3 m2 keeps the small facets (dormers, hip ends): at 8 their mean
            # IoU was 0.30, at 3 it is 0.51. 2 and 4 were both worse overall.
            min_roof_plane_area=3,
            buffer_m=0.0,
            # Off: an isotropic gaussian on the finished DSM rounds ridges as
            # hard as it removes noise. The Delaunay smoothing does it
            # crease-aware.
            smooth_sigma=0.0,
            # 0.2, tuned on the digitised Alpicat roofs. Higher values MERGE
            # small facets: at 0.7 the mean IoU fell from 0.64 to 0.53.
            delaunay_smooth_strength=0.2,
            preclustering_roof_planes=True,
            ridge_splitting_roof_planes=False,
            # Region growing releases the pixels it rejects, so small facets get
            # their own plane; the slight over-segmentation of large facets is
            # undone by a looser merge. The offset guard stops two stacked flat
            # roofs - same orientation, different height - merging.
            merge_normal_angle_deg=6.0,
            merge_max_offset_m=0.3,
            # Distance-only assignment measured better than adding a normal
            # term (IoU 0.636 vs 0.623).
            assignment_normal_weight=0.0,
            # Give the roof pixels region growing left in no plane to the
            # neighbour they fit, or a plane of their own: coverage 90% ->
            # 94.5%. 0.15 m measured best of 0.10-0.40.
            recover_distance_m=0.15,
            # Merge touching planes that are one surface split in two: normals
            # within 8 deg and no step over 0.15 m along the shared seam. Mean
            # IoU 0.686 -> 0.698 on every seed; 12 deg already merges real
            # facets, and a 0.3 m step lets parallel planes merge.
            coplanar_merge_angle_deg=8.0,
            coplanar_merge_step_m=0.15,
            # Keep the skirt: along the eaves the refined DSM drops steeply over
            # its last pixel or two, so those pixels fit no plane and the
            # outline came out short of the real eave. They are handed to the
            # nearest plane at the very end. IoU 0.697 -> 0.703, coverage 91% ->
            # 95%.
            skirt_assign_distance_m=0.3,
            # Roof clutter removal (chimneys, aerials, AC units) is OFF: pass
            # svf_path=terrain.svf to turn it on, with svf_obstruction_* tuned
            # against the 48 digitised obstacles in
            # real_roof_obstacles_9000_9500_4000_5000_Alpicat.gpkg
            # (drop=0.12, min_height_m=0, close_m=0.6, min_area_m2=0.5,
            # max_area_m2=15, max_elongation=2.5, max_planes=1). It recalls
            # 16/48 obstacles at 52% precision - limited by the 0.5 m SVF, which
            # cannot resolve the shadow ring of a ~1.2 m object.
            #
            # 1 km matches the ICGC and DGT LiDAR tiles, so a tile mostly reads
            # one LAZ file. Peak memory per tile on Alpicat: 10 GB for the old town,
            # 1-7 GB elsewhere.
            tile_size_m=1000.0,
            # Only the buildings touching the municipality itself: the rasters
            # reach aoi_buffer_m beyond it for the shadows, not for the roofs.
            aoi=aoi,
            aoi_crs="EPSG:4326",
            output_path=output_path,
        )

    def _render_roofs_3d(self, planes, dsm_path, out_path):
        # Orbit the roofs, hover a face for its tilt and azimuth. The LiDAR
        # returns, coloured by class, sit under the planes, so a plane floating
        # off its roof's returns shows up at once.
        with indent("Rendering the 3D roof view"):
            roof_planes_3d(
                planes,
                dsm_path=dsm_path,
                output_path=out_path,
                color_by="plane",
                laz_dir=self.config.laz_dir,
                laz_tiles=self.roof_laz_tiles(),
                title=f"Roof planes - {self.name}",
                progress=True,
            )
            success(f"3D roof view: {out_path}")

    def building_uses(self, planes):
        # Each roof takes the use of the building (roof_buildings) its planes
        # overlap most.
        import geopandas as gpd

        buildings = self.roof_buildings()
        if buildings is None or planes is None or not len(planes):
            return None
        roofs = planes[["part_id", "geometry"]].to_crs(buildings.crs)
        pieces = gpd.overlay(roofs, buildings[["building_use", "geometry"]].dropna(),
                             how="intersection", keep_geom_type=True)
        if pieces.empty:
            return None
        pieces["overlap_m2"] = pieces.geometry.area
        overlap = pieces.groupby(["part_id", "building_use"])["overlap_m2"].sum()
        uses = overlap.reset_index().sort_values("overlap_m2").groupby("part_id").last()
        info(f"Building use of {len(uses)} roofs: "
             + ", ".join(f"{use} {n}" for use, n in uses.building_use.value_counts().items()))
        return uses["building_use"].to_dict()


# ------------------------------------------------------------- command line

def add_roof_arguments(parser, *, imagery=True):
    """The roof options of a pipeline's command line; ``imagery`` when it has an orthophoto."""
    parser.add_argument("--no-roofs", action="store_true")
    parser.add_argument("--no-roof-obstacles", action="store_true",
                        help="skip the roof obstacle stage; the PV planner then uses "
                             "its own setback and DSM residual cut")
    parser.add_argument("--lidar-obstacles", action="store_true",
                        help="also find roof obstacles in the LiDAR returns' residuals "
                             "to the planes (off by default)")
    if not imagery:
        return
    parser.add_argument("--roof-imagery", action="store_true",
                        help="read the orthophoto and register it on the roofs "
                             "(coreg_log in roof_obstacles.gpkg)")
    parser.add_argument("--no-sam3", action="store_true",
                        help="with --roof-imagery, register the orthophoto but do not "
                             "segment it with SAM 3")
    parser.add_argument("--sam3-python", default=os.environ.get("GREENSHADOW_SAM3_PYTHON"),
                        help="interpreter with torch and transformers to run SAM 3 in "
                             "(default: $GREENSHADOW_SAM3_PYTHON, else this one)")
    parser.add_argument("--orthophoto-year",
                        help="orthophoto edition, a year or 'current' (default: the "
                             "pipeline's choice)")


def roof_settings(args, parser):
    """The config fields ``add_roof_arguments``' options stand for."""
    from ..roof_obstacles import ObstacleConfig

    imagery = getattr(args, "roof_imagery", False)
    if imagery and args.no_roof_obstacles:
        parser.error("--roof-imagery needs the roof obstacle stage")
    if getattr(args, "no_sam3", False) and not imagery:
        parser.error("--no-sam3 goes with --roof-imagery")
    if args.lidar_obstacles and args.no_roof_obstacles:
        parser.error("--lidar-obstacles needs the roof obstacle stage")
    settings = {"roofs": not args.no_roofs}
    if args.no_roof_obstacles:
        settings["roof_obstacles"] = None
    elif imagery:
        settings["roof_obstacles"] = ObstacleConfig(lidar=args.lidar_obstacles, imagery=True,
                                                    sam3=not args.no_sam3,
                                                    sam3_python=args.sam3_python)
    elif args.lidar_obstacles:
        settings["roof_obstacles"] = ObstacleConfig(lidar=True)
    year = getattr(args, "orthophoto_year", None)
    if year is not None:
        settings["orthophoto_year"] = year if year == "current" else int(year)
    return settings
