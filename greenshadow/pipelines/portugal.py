# -*- coding: utf-8 -*-
"""
greenshadow.pipelines.portugal

A freguesia or concelho of mainland Portugal, end to end: the terrain half
the Alentejo pilot lacked after phase F4b (plan §14.3).

* Area: CAOP 2025, a freguesia or a whole concelho (``pt_data.caop_area``),
  or any polygon file (``area_path``).
* Terrain: the national LiDAR survey of DGT, as LAZ in PT-TM06 (EPSG:3763),
  built like the Catalan one (``lidar_terrain``). The tiles are downloaded
  from DGT's data centre (CDD) with the user's CDD account
  (``pt_data.download_dgt_lidar``), or put in ``laz_dir`` by hand; whatever
  LAZ is there is found by its header.
* Parcels: IFAP's declared fields (``parcel_sources.PortugalAdapter``).
* Grid: OSM, E-REDES's capacity and transformer stations
  (``grid_data.load_portuguese_grid``).
* Prices: bidding zone ``PT``.

* Roofs: the LiDAR's buildings (class 6), detected like the Catalan ones
  (``lidar_roofs.LidarRoofs``); their use from Overture's buildings, where
  OSM tags one; the DGT orthophoto for the roof imagery
  (``orthophoto.dgt_orthophoto``, ``--roof-imagery``).

A concelho of the Alentejo is large (Avis: 606 km², fifteen times Alpicat):
start with a freguesia.

    python -m greenshadow.pipelines portugal Avis --freguesia Ervedal \\
        --wd /mnt/data2/greenshadow --year 2023
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, Optional, Sequence, Union


import geopandas as gpd

from .. import pt_data
from .. import grid_data as gd
from ..grid_data import load_portuguese_grid
from ..logging_utils import info, section_context, success, warning
from ..orthophoto import dgt_orthophoto
from ..parcel_pv import Economics
from ..parcel_sources import PortugalAdapter
from .base import PipelineConfig, PipelineResult, SolarPipeline, TerrainModels, run_pipelines
from .lidar_roofs import LidarRoofs, add_roof_arguments, overture_roof_buildings, roof_settings
from .lidar_terrain import (BUILDING_CLASSES, build_lidar_terrain, lidar_terrain_models,
                            missing_terrain)

#: The LAZ must cover this share of the AOI and its buffer before the
#: terrain is built.
MIN_LIDAR_COVERAGE = 0.98


@dataclass
class PortugalConfig(PipelineConfig):
    """``PipelineConfig`` plus where the Portuguese sources are kept."""
    tz_local: str = "Europe/Lisbon"
    laz_dir: Optional[str] = None               # default: {wd}/lidar_dgt, shared
    pt_data_dir: Optional[str] = None           # default: {wd}/pt_data, shared
    # The Geofabrik extracts: the same directory as the other regions'.
    osm_dir: Optional[str] = None               # default: {wd}/hypercadaster_ES/os_maps
    epsg: int = 3763                            # PT-TM06 / ETRS89
    # Any polygon file (GeoPackage, GeoJSON ...) to use as the area instead
    # of CAOP's freguesia or concelho; its polygons are dissolved.
    area_path: Optional[str] = None
    parcels_year: int = 2025
    # Download the missing LiDAR from the CDD (needs an account, see
    # pt_data.download_dgt_lidar).
    download_lidar: bool = True
    orthophoto_dir: Optional[str] = None        # default: {wd}/dgt_orthophoto, shared
    # DGT orthophoto edition for the roof imagery (ObstacleConfig.imagery):
    # a year, or None / "current" for 2025, a year after the LiDAR.
    orthophoto_year: Union[int, str, None] = None
    # An interactive 3D page of the segmented roofs next to the GeoPackage.
    render_roof_3d_view: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.laz_dir is None:
            self.laz_dir = os.path.join(self.wd, "lidar_dgt")
        if self.pt_data_dir is None:
            self.pt_data_dir = os.path.join(self.wd, "pt_data")
        if self.orthophoto_dir is None:
            self.orthophoto_dir = os.path.join(self.wd, "dgt_orthophoto")
        if self.osm_dir is None:
            self.osm_dir = os.path.join(self.wd, "hypercadaster_ES", "os_maps")


class PortugalAreaPipeline(LidarRoofs, SolarPipeline):
    """
    One concelho, or one of its freguesias, of mainland Portugal. ``name``
    names the output directory ``{wd}/results/Portugal/{name}``; it defaults
    to the freguesia's name, or the concelho's.
    """

    country = "Portugal"
    country_code = "PT"
    price_zone = "PT"

    def __init__(self, municipality: str, config: PortugalConfig,
                 freguesia: Optional[str] = None, name: Optional[str] = None):
        super().__init__(name, config)
        self.municipality = municipality
        self.freguesia = freguesia

    @property
    def name(self) -> str:
        if self._name is None:
            row = self._place.iloc[0]
            self._name = row["freguesia"] or row["municipality"]
        return self._name

    @cached_property
    def _place(self):
        cfg = self.config
        if cfg.area_path:
            frame = gpd.read_file(cfg.area_path).to_crs(pt_data.PT_CRS)
            name = self.freguesia or os.path.splitext(os.path.basename(cfg.area_path))[0]
            return gpd.GeoDataFrame({"municipality": [self.municipality], "freguesia": [name],
                                     "code": [None],
                                     "area_ha": [frame.union_all().area / 1e4]},
                                    geometry=[frame.union_all()], crs=pt_data.PT_CRS)
        return pt_data.caop_area(self.municipality, self.freguesia, cache_dir=cfg.pt_data_dir)

    @property
    def _area(self):
        """The AOI in the pipeline's CRS."""
        return self._place.to_crs(self.config.epsg).geometry.iloc[0]

    def area(self):
        return self._place.to_crs(4326).geometry.iloc[0]

    # ------------------------------------------------------------- terrain

    def _laz_paths(self):
        cfg = self.config
        crs = f"EPSG:{cfg.epsg}"
        paths, coverage = pt_data.laz_paths_over(self._area, cfg.laz_dir,
                                                 buffer_m=cfg.aoi_buffer_m, crs=crs)
        if coverage < MIN_LIDAR_COVERAGE and cfg.download_lidar:
            info(f"The LAZ in {cfg.laz_dir} cover {coverage:.0%} of the area: "
                 f"downloading from DGT's CDD")
            items = pt_data.download_dgt_lidar(self._area, cfg.laz_dir,
                                               buffer_m=cfg.aoi_buffer_m, crs=crs)
            info(f"{len(items)} LAZ tiles over the area in {cfg.laz_dir}")
            paths, coverage = pt_data.laz_paths_over(self._area, cfg.laz_dir,
                                                     buffer_m=cfg.aoi_buffer_m, crs=crs)
        if coverage < MIN_LIDAR_COVERAGE:
            raise FileNotFoundError(
                f"The LAZ in {cfg.laz_dir} cover {coverage:.0%} of {self.name} and its "
                f"{cfg.aoi_buffer_m:g} m buffer. Download them from DGT's CDD "
                f"(https://cdd.dgterritorio.gov.pt, collection LAZ): set "
                f"{pt_data.USERNAME_VARIABLES[0]} and {pt_data.PASSWORD_VARIABLE} and run "
                f"again, or put the tiles there by hand.")
        success(f"{len(paths)} LAZ files cover the area")
        return paths

    def build_terrain(self, aoi) -> TerrainModels:
        cfg = self.config
        t = lidar_terrain_models(self.path)
        rebuild = cfg.recalculate_digital_models
        if not missing_terrain(t) and not rebuild:
            info("Using the existing DSM, DSM without vegetation and DEM")
            return t
        with section_context("Finding the DGT LiDAR tiles", level=2):
            self._lidar = self._laz_paths()
        return build_lidar_terrain(t, self._lidar, aoi, resolution=cfg.resolution,
                                   epsg=cfg.epsg, aoi_buffer_m=cfg.aoi_buffer_m,
                                   rebuild=rebuild, building_classes=BUILDING_CLASSES)

    def acquisition_date(self, aoi) -> Optional[dt.date]:
        paths = getattr(self, "_lidar", None)
        if paths is None:
            paths, _ = pt_data.laz_paths_over(self._area, self.config.laz_dir,
                                              crs=f"EPSG:{self.config.epsg}")
        dates = pt_data.lidar_survey_dates(paths[:50]).dropna().sort_values()
        return dates.iloc[len(dates) // 2].date() if len(dates) else None

    def svf_options(self, class_path):
        return dict(
            hybrid=True,
            subsample_factor=3,
            building_buffer_m=250,
            building_classes=BUILDING_CLASSES,
            vegetation_classes=(3, 4, 5),
        )

    # ------------------------------------------------------------- roofs
    # The detector, the obstacle LiDAR and the building uses are LidarRoofs'.

    def roof_laz_paths(self):
        # The terrain stage finds them only when it builds the rasters.
        if getattr(self, "_lidar", None) is None:
            self._lidar = self._laz_paths()
        return self._lidar

    def roof_buildings(self):
        if getattr(self, "_buildings", None) is None:
            self._buildings = overture_roof_buildings(self._area, crs=f"EPSG:{self.config.epsg}",
                                                      cache_dir=self.config.pt_data_dir)
        return self._buildings

    def load_orthophoto(self, aoi, planes):
        # The DGT 25 cm orthophoto, read tile by tile where there are roofs.
        year = self.config.orthophoto_year
        year = 2025 if year in (None, "current") else int(year)
        return dgt_orthophoto(planes, self.config.orthophoto_dir, year=year, progress=True)

    # ------------------------------------------------------------- parcels

    def load_parcels(self, aoi):
        cfg = self.config
        crs = f"EPSG:{cfg.epsg}"
        parcels = PortugalAdapter().load(self._area, cfg.parcels_year, self.path("parcels"),
                                         crs, area_crs=crs)
        info(f"{len(parcels)} declared fields (IFAP {cfg.parcels_year}); crops: "
             + ", ".join(f"{k} {v}" for k, v in
                         parcels["crop_group"].fillna("no profile").value_counts().head(6).items()))
        return parcels

    # ------------------------------------------------------------- grid

    def osm_extract(self):
        """Portugal's extract (every district's grid is read from it)."""
        from .. import grid_data as gd
        return gd.osm_subregion(pilot="ALT"), self.config.osm_dir

    def load_grid(self, aoi):
        # Built whole for the district: Alto Alentejo (Portalegre) for the
        # pilot, the district the area is in elsewhere.
        cfg = self.config
        crs = f"EPSG:{cfg.epsg}"
        towns = gd.portuguese_municipalities(crs=crs, cache_dir=cfg.grid_data_dir)
        key, name, district = gd.portuguese_region(self._area, towns)

        def build():
            return load_portuguese_grid(gd.region_area(district), crs=crs, osm_dir=cfg.osm_dir,
                                        cache_dir=cfg.grid_data_dir, buffer_m=cfg.grid_buffer_m)

        return self.regional_grid(aoi, key, build, inputs={"crs": crs}, name=name)


def run_portugal_areas(
    places: Union[Sequence[tuple], tuple],
    config: Optional[PortugalConfig] = None,
    **config_options,
) -> Dict[str, PipelineResult]:
    """
    Run the Portuguese pipeline over ``places``: ``(concelho, freguesia)``
    pairs, the freguesia None for a whole concelho. Settings are a
    ``PortugalConfig`` or its fields as keyword arguments::

        run_portugal_areas([("Avis", "Ervedal")], wd="/mnt/data2/greenshadow", year=2023)
    """
    if config is None:
        config = PortugalConfig(**config_options)
    elif config_options:
        raise TypeError("Pass either config or its fields as keyword arguments, not both")
    if isinstance(places, tuple):
        places = [places]
    return run_pipelines([PortugalAreaPipeline(m, config, freguesia=f) for m, f in places])


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(
        prog=prog, description="Solar irradiation and agrivoltaic potential in mainland Portugal.")
    parser.add_argument("municipality", help="concelho, as CAOP names it (Avis)")
    parser.add_argument("--freguesia", help="one of its freguesias (Ervedal) or its DTMNFR "
                                            "code (120305); default: the whole concelho")
    parser.add_argument("--area-file", help="a polygon file to use as the area instead of "
                                            "CAOP's (named by --freguesia or the file)")
    parser.add_argument("--wd", required=True, help="working directory")
    parser.add_argument("--year", type=int, help="year of the annual analysis")
    parser.add_argument("--day", action="append", default=[], type=dt.date.fromisoformat,
                        help="day of a daily analysis, YYYY-MM-DD (repeatable)")
    parser.add_argument("--laz-dir", help="where the DGT LAZ tiles are (default: {wd}/lidar_dgt)")
    parser.add_argument("--no-lidar-download", action="store_true",
                        help="only use the LAZ already in --laz-dir")
    parser.add_argument("--resolution", type=float, default=0.5, help="metres (default 0.5)")
    add_roof_arguments(parser)
    parser.add_argument("--no-parcels", action="store_true")
    parser.add_argument("--no-grid", action="store_true")
    parser.add_argument("--grid-refresh", action="store_true",
                        help="build the region's grid again, even if it is recent")
    parser.add_argument("--price", type=float, default=Economics.electricity_price_eur_mwh,
                        help="fixed electricity price, EUR/MWh (default: %(default)s)")
    parser.add_argument("--price-mode", default="fixed", choices=("fixed", "capture"))
    parser.add_argument("--price-csv", action="append",
                        help="day-ahead prices exported from the ENTSO-E platform")
    parser.add_argument("--no-weather", action="store_true")
    parser.add_argument("--no-weather-corrections", action="store_true",
                        help="ERA5-Land at the centroid as it is: no temperature per "
                             "elevation band")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--recalculate-digital-models", action="store_true")
    parser.add_argument("--recalculate-solar-exposure", action="store_true")
    args = parser.parse_args(argv)
    roofs = roof_settings(args, parser)
    if args.freguesia is None and args.area_file is None:
        warning("A whole concelho: the Alentejo ones are large, consider --freguesia")
    run_portugal_areas(
        [(args.municipality, args.freguesia)],
        wd=args.wd,
        year=args.year,
        days=args.day,
        laz_dir=args.laz_dir,
        area_path=args.area_file,
        download_lidar=not args.no_lidar_download,
        resolution=args.resolution,
        **roofs,
        parcels=not args.no_parcels,
        grid=not args.no_grid,
        grid_refresh=args.grid_refresh,
        economics=Economics(electricity_price_eur_mwh=args.price, price_mode=args.price_mode),
        price_csv=args.price_csv,
        include_weather=not args.no_weather,
        weather_corrections=not args.no_weather_corrections,
        daily_videos=not args.no_videos,
        recalculate_digital_models=args.recalculate_digital_models,
        recalculate_solar_exposure=args.recalculate_solar_exposure,
    )
