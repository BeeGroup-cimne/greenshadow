# -*- coding: utf-8 -*-
"""
greenshadow.pipelines.fvg

A municipality of Friuli-Venezia Giulia, end to end: phase F9 of
``docs/pv_systems_costs_agrivoltaics_plan.md`` (§14.1).

* Area: the municipal boundary of the regional WFS (``fvg_data``).
* Terrain: the regional LiDAR survey of 2017-2020 (IRDAT dataset 11647,
  16 points/m², RDN2008 / UTM 33N, EPSG:6708), built like the Catalan one
  (``lidar_terrain``), its unclassified points read as low vegetation
  (the vines are class 1). The LAZ tiles missing from ``laz_dir`` are
  downloaded from IRDAT's share on the region's Nextcloud
  (``fvg_data.download_fvg_laz``; its token and password in
  ``FVG_LAS_SHARE`` and ``FVG_LAS_PASSWORD``), orthometric heights. A run
  that still lacks some writes the list (``lidar_tiles_missing.csv``) and
  stops.
* Parcels: the Italian cadastre, the EU crop map, the regional vineyards and
  orchards, the protected permanent meadows left out
  (``parcel_sources.FVGAdapter``).
* Grid: OSM, e-distribuzione's reverse power flow and the primary
  substations' areas (``grid_data.load_fvg_grid``); no capacity per node is
  published in Italy.
* Prices: bidding zone ``IT_NORD``.

* Roofs: the LiDAR's buildings (class 6), detected like the Catalan ones
  (``lidar_roofs.LidarRoofs``); their use from Overture's buildings, where
  OSM tags one. No roof imagery: the region's true orthophoto (10 cm,
  2017-2020) is served as a WMS only.

    python -m greenshadow.pipelines fvg Pradamano --wd /mnt/data2/greenshadow --year 2023
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, Mapping, Optional, Sequence, Union

import geopandas as gpd

from .. import fvg_data
from ..grid_data import load_fvg_grid, region_area, region_municipalities
from ..logging_utils import info, section_context, success
from ..parcel_pv import Economics
from ..parcel_sources import FVGAdapter
from .base import PipelineConfig, PipelineResult, SolarPipeline, TerrainModels, run_pipelines
from .lidar_roofs import LidarRoofs, add_roof_arguments, overture_roof_buildings, roof_settings
from .lidar_terrain import (BUILDING_CLASSES, UNCLASSIFIED_AS_LOW_VEGETATION,
                            build_lidar_terrain, lidar_terrain_models, missing_terrain)

EAGLE_FVG = "https://eaglefvg.regione.fvg.it/eagle/main.aspx?configuration=guest"


@dataclass
class FVGConfig(PipelineConfig):
    """``PipelineConfig`` plus where the FVG sources are kept."""
    tz_local: str = "Europe/Rome"
    laz_dir: Optional[str] = None               # default: {wd}/lidar_fvg, shared
    download_lidar: bool = True                 # fetch the missing tiles from IRDAT's share
    fvg_data_dir: Optional[str] = None          # default: {wd}/fvg_data, shared
    # The Geofabrik extracts: the same directory as the Catalan runs'.
    osm_dir: Optional[str] = None               # default: {wd}/hypercadaster_ES/os_maps
    epsg: int = 6708                            # RDN2008 / UTM 33N
    crop_map_year: int = 2022
    parcels_year: int = 2025
    # An interactive 3D page of the segmented roofs next to the GeoPackage.
    render_roof_3d_view: bool = False

    def __post_init__(self):
        super().__post_init__()
        if self.laz_dir is None:
            self.laz_dir = os.path.join(self.wd, "lidar_fvg")
        if self.fvg_data_dir is None:
            self.fvg_data_dir = os.path.join(self.wd, "fvg_data")
        if self.osm_dir is None:
            self.osm_dir = os.path.join(self.wd, "hypercadaster_ES", "os_maps")


class FVGMunicipalityPipeline(LidarRoofs, SolarPipeline):
    """
    One FVG municipality, by its name (``"Pradamano"``) or ISTAT code
    (``"030080"``). ``name`` names the output directory
    ``{wd}/results/Italy/{name}``; it defaults to the municipality's name.
    """

    country = "Italy"
    country_code = "IT"
    price_zone = "IT_NORD"
    # Class 1 is the survey's low vegetation (see build_terrain): left out
    # of the returns the roof planes are refined with.
    roof_lidar_class_values = (2, 6, 7, 8, 12, 17, 77)

    def __init__(self, municipality: str, config: FVGConfig, name: Optional[str] = None):
        super().__init__(name, config)
        self.municipality = str(municipality)
        self._tiles = None

    @property
    def name(self) -> str:
        if self._name is None:
            self._name = self._town["municipality"].iloc[0]
        return self._name

    @cached_property
    def _town(self):
        key = self.municipality
        by_code = key.isdigit()
        return fvg_data.fvg_municipality(None if by_code else key,
                                         istat=key if by_code else None,
                                         cache_dir=self.config.fvg_data_dir)

    @property
    def _area_6708(self):
        return self._town.geometry.iloc[0]

    def area(self):
        return self._town.to_crs(4326).geometry.iloc[0]

    # ------------------------------------------------------------- terrain

    def lidar_tiles(self) -> gpd.GeoDataFrame:
        """The LiDAR tiles over the AOI and its buffer (``fvg_data.fvg_lidar_tiles``)."""
        if self._tiles is None:
            cfg = self.config
            self._tiles = fvg_data.fvg_lidar_tiles(self._town, buffer_m=cfg.aoi_buffer_m,
                                                   cache_dir=cfg.fvg_data_dir)
        return self._tiles

    def _laz_paths(self):
        tiles = self.lidar_tiles()
        os.makedirs(self.out_dir, exist_ok=True)
        tiles.to_file(self.path("lidar_tiles.gpkg"), driver="GPKG")
        missing_path = self.path("lidar_tiles_missing.csv")
        cfg = self.config
        paths, missing = fvg_data.local_laz_paths(tiles, cfg.laz_dir, missing_path=missing_path)
        absent = []
        if missing and cfg.download_lidar and fvg_data.share_credentials("las"):
            info(f"Downloading {len(missing)} of the {len(tiles)} LiDAR tiles from IRDAT's "
                 f"share into {cfg.laz_dir}")
            downloaded, absent = fvg_data.download_fvg_laz(missing, cfg.laz_dir)
            info(f"{len(downloaded)} downloaded"
                 + (f", {len(absent)} not on the share" if absent else ""))
            paths, missing = fvg_data.local_laz_paths(tiles, cfg.laz_dir,
                                                      missing_path=missing_path)
        if missing:
            how = (f"{len(absent)} of them are not on IRDAT's share; download those from "
                   f"Eagle FVG ({EAGLE_FVG}, 'Rilievo LIDAR RAFVG 2017-2020', LAZ, "
                   f"orthometric heights)" if absent else
                   f"Set {' and '.join(fvg_data.SHARE_VARIABLES['las'])} to download them "
                   f"from IRDAT's share" if cfg.download_lidar else
                   "Run without --no-lidar-download to fetch them from IRDAT's share")
            raise FileNotFoundError(
                f"{len(missing)} of the {len(tiles)} LiDAR tiles over {self.name} are not in "
                f"{cfg.laz_dir}. {how}, into that directory; the list is in {missing_path} "
                f"and the tiles in {self.path('lidar_tiles.gpkg')}.")
        if os.path.exists(missing_path):
            os.remove(missing_path)
        success(f"{len(paths)} LiDAR tiles in {cfg.laz_dir}")
        return paths

    def build_terrain(self, aoi) -> TerrainModels:
        cfg = self.config
        t = lidar_terrain_models(self.path)
        rebuild = cfg.recalculate_digital_models
        if not missing_terrain(t) and not rebuild:
            info("Using the existing DSM, DSM without vegetation and DEM")
            return t
        with section_context("Finding the FVG LiDAR tiles", level=2):
            laz_paths = self.roof_laz_paths()
        # The survey leaves its low vegetation unclassified: over Pradamano's
        # vineyards (rows 1.5 m tall) 70-77 % of the points are class 1, which
        # the builder drops, so the vines were in no model and the vineyards
        # had no canopy.
        return build_lidar_terrain(t, laz_paths, aoi, resolution=cfg.resolution,
                                   epsg=cfg.epsg, aoi_buffer_m=cfg.aoi_buffer_m,
                                   rebuild=rebuild, building_classes=BUILDING_CLASSES,
                                   class_remap=UNCLASSIFIED_AS_LOW_VEGETATION)

    def acquisition_date(self, aoi) -> Optional[dt.date]:
        return fvg_data.fvg_acquisition_date(self.lidar_tiles())

    # ------------------------------------------------------------- roofs
    # The detector, the obstacle LiDAR and the building uses are LidarRoofs'.

    def roof_laz_paths(self):
        # The terrain stage finds them only when it builds the rasters.
        if getattr(self, "_laz", None) is None:
            self._laz = self._laz_paths()
        return self._laz

    def roof_buildings(self):
        if getattr(self, "_buildings", None) is None:
            self._buildings = overture_roof_buildings(self._area_6708,
                                                      crs=f"EPSG:{self.config.epsg}",
                                                      cache_dir=self.config.fvg_data_dir)
        return self._buildings

    def svf_options(self, class_path):
        return dict(
            hybrid=True,
            subsample_factor=3,
            building_buffer_m=250,
            building_classes=BUILDING_CLASSES,
            vegetation_classes=(3, 4, 5),
        )

    # ------------------------------------------------------------- parcels

    def load_parcels(self, aoi):
        cfg = self.config
        town = self._town
        parcels = FVGAdapter(crop_map_year=cfg.crop_map_year).load(
            self._area_6708, cfg.parcels_year, self.path("parcels"), crs=f"EPSG:{cfg.epsg}",
            cadastral_code=town["cadastral_code"].iloc[0])
        info(f"{len(parcels)} cadastral parcels; crops: "
             + ", ".join(f"{k} {v}" for k, v in
                         parcels["crop_source"].fillna("unknown").value_counts().items()))
        excluded = int(parcels["pv_excluded"].sum())
        if excluded:
            info(f"{excluded} parcels on protected permanent meadows (LR 9/2005) left out")
        # The plants authorised or being authorised around: for the
        # cumulative load on the farmland and the grid nodes.
        projects = fvg_data.fvg_pv_projects(town, buffer_m=cfg.grid_buffer_m,
                                            cache_dir=cfg.fvg_data_dir)
        if len(projects):
            projects.to_crs(cfg.epsg).to_file(self.path("fvg_pv_projects.gpkg"), driver="GPKG")
            info(f"{len(projects)} authorised PV and agrivoltaic projects within "
                 f"{cfg.grid_buffer_m / 1000:g} km, {projects['peak_kwp'].sum() / 1000:.0f} MWp")
        return parcels

    # ------------------------------------------------------------- grid

    def load_grid(self, aoi):
        # Built whole for FVG: every primary substation, the reverse flow
        # matched once for the region.
        cfg = self.config
        crs = f"EPSG:{cfg.epsg}"

        def build():
            region = region_municipalities("FVG", crs=crs, cache_dir=cfg.fvg_data_dir)
            return load_fvg_grid(region_area(region), crs=crs, osm_dir=cfg.osm_dir,
                                 cache_dir=cfg.fvg_data_dir, buffer_m=cfg.grid_buffer_m)

        return self.regional_grid(aoi, "FVG", build, inputs={"crs": crs})


def run_fvg_municipalities(
    municipalities: Union[Mapping[str, str], Sequence[str], str],
    config: Optional[FVGConfig] = None,
    **config_options,
) -> Dict[str, PipelineResult]:
    """
    Run the FVG pipeline over one or more municipalities: names or ISTAT
    codes, or ``{output name: municipality}``. Settings are an ``FVGConfig``
    or its fields as keyword arguments::

        run_fvg_municipalities("Pradamano", wd="/mnt/data2/greenshadow", year=2023)
    """
    if config is None:
        config = FVGConfig(**config_options)
    elif config_options:
        raise TypeError("Pass either config or its fields as keyword arguments, not both")
    if isinstance(municipalities, str):
        municipalities = [municipalities]
    items = (list(municipalities.items()) if isinstance(municipalities, Mapping)
             else [(None, m) for m in municipalities])
    return run_pipelines([FVGMunicipalityPipeline(m, config, name=name) for name, m in items])


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(
        prog=prog, description="Solar irradiation and agrivoltaic potential of FVG municipalities.")
    parser.add_argument("municipalities", nargs="+",
                        help="municipality names or ISTAT codes, e.g. Pradamano or 030080")
    parser.add_argument("--wd", required=True, help="working directory")
    parser.add_argument("--year", type=int, help="year of the annual analysis")
    parser.add_argument("--day", action="append", default=[], type=dt.date.fromisoformat,
                        help="day of a daily analysis, YYYY-MM-DD (repeatable)")
    parser.add_argument("--laz-dir", help="where the LAZ tiles are kept "
                                          "(default: {wd}/lidar_fvg)")
    parser.add_argument("--no-lidar-download", action="store_true",
                        help="don't fetch the missing LAZ tiles from IRDAT's share")
    add_roof_arguments(parser, imagery=False)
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
    run_fvg_municipalities(
        args.municipalities,
        wd=args.wd,
        year=args.year,
        days=args.day,
        laz_dir=args.laz_dir,
        download_lidar=not args.no_lidar_download,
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
