# -*- coding: utf-8 -*-
"""
greenshadow.pipelines.crete

A municipality or municipal unit of Crete, end to end: phase F10 of
``docs/pv_systems_costs_agrivoltaics_plan.md`` (§14.2).

* Area: the Kleisthenis municipalities and municipal units in OSM
  (``crete_data.crete_area``), or any polygon file (``area_path``).
* Terrain: no LiDAR. The partner's contour lines (``contours_path``; by
  default ``Crete_Isolines.gpkg`` next to their package, converted from their
  DWG by ``helpers/dwg_contours.py``) interpolated to a DEM, the Copernicus
  GLO-30 filling in - or GLO-30 alone
  (``dem_terrain``). A bare elevation model: no vegetation, crop rows or
  roofs.
* Parcels: HMU's when given (``parcels_path``), else square cells; crops from
  the EU crop map and OSM's orchards, vineyards and greenhouses; the
  partner's protected areas excluding or flagged
  (``parcel_sources.CreteAdapter``).
* Grid: OSM, the partner's transmission lines, HEDNO's margins when an
  export of them is given (``grid_data.load_crete_grid``).
* Prices: bidding zone ``GR``.

    python -m greenshadow.pipelines crete Tympaki --wd /mnt/data/greenshadow --year 2023
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import re
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, Optional, Sequence, Union

import geopandas as gpd

from .. import crete_data
from ..grid_data import load_crete_grid
from ..logging_utils import info, warning
from ..parcel_pv import Economics
from ..parcel_sources import CreteAdapter
from .base import PipelineConfig, PipelineResult, SolarPipeline, TerrainModels, run_pipelines
from .dem_terrain import build_dem_terrain, dem_terrain_models, read_contours


@dataclass
class CreteConfig(PipelineConfig):
    """``PipelineConfig`` plus where the Cretan sources are kept."""
    tz_local: str = "Europe/Athens"
    epsg: int = 2100                            # GGRS87 / Greek Grid
    # A DEM: 10 m lets the parcel planner lay rows on a hectare; the horizon
    # of the mountains around needs a wide buffer and search radius.
    resolution: float = 10.0
    aoi_buffer_m: float = 5_000.0
    svf_search_radius_m: float = 1_000.0
    crop_rows: bool = False
    roofs: bool = False
    # The partner's package (GIS_Data_Crete_October_2026.zip, or its folder).
    partner_zip: Optional[str] = None           # default: {wd}/crete_files
    crete_data_dir: Optional[str] = None        # default: {wd}/crete_data, shared
    dem_dir: Optional[str] = None               # default: {wd}/copernicus_dem, shared
    osm_dir: Optional[str] = None               # default: {wd}/hypercadaster_ES/os_maps
    # Contour lines for the DEM (DXF, GeoPackage, shapefile), their height
    # as Z or in contours_elevation_field. None takes the partner's
    # (crete_data.CONTOURS_NAME next to their package) if there; "" uses
    # GLO-30 alone.
    contours_path: Optional[str] = None
    contours_elevation_field: Optional[str] = None
    contours_layer: Optional[str] = None
    # Any polygon file to use as the area instead of OSM's boundary.
    area_path: Optional[str] = None
    admin_level: Optional[int] = None           # 7 municipality, 8 municipal unit
    # HMU's parcels, when they come; square cells of cell_m otherwise.
    parcels_path: Optional[str] = None
    cell_m: float = 100.0
    crop_map_year: int = 2022
    parcels_year: int = 2025
    # HEDNO's margins for renewables, exported (grid_data.read_node_capacity_csv).
    hedno_capacity_csv: Optional[str] = None

    def __post_init__(self):
        super().__post_init__()
        if self.partner_zip is None:
            self.partner_zip = os.path.join(self.wd, "crete_files")
        if self.crete_data_dir is None:
            self.crete_data_dir = os.path.join(self.wd, "crete_data")
        if self.dem_dir is None:
            self.dem_dir = os.path.join(self.wd, "copernicus_dem")
        if self.osm_dir is None:
            self.osm_dir = os.path.join(self.wd, "hypercadaster_ES", "os_maps")
        if self.contours_path is None:
            folder = self.partner_zip if os.path.isdir(self.partner_zip) else \
                os.path.dirname(self.partner_zip)
            default = os.path.join(folder, crete_data.CONTOURS_NAME)
            self.contours_path = default if os.path.exists(default) else ""


class CreteAreaPipeline(SolarPipeline):
    """
    One municipality or municipal unit of Crete, by its Greek or English name
    (``"Tympaki"``, ``"Τυμπάκι"``). ``name`` names the output directory
    ``{wd}/{name}``; it defaults to the English name.
    """

    price_zone = "GR"

    def __init__(self, place: str, config: CreteConfig, name: Optional[str] = None):
        super().__init__(name, config)
        self.place = place

    @property
    def name(self) -> str:
        if self._name is None:
            row = self._place.iloc[0]
            name = re.sub(r"^Municipality of |\s+Municipal Unit$", "",
                          str(row["name_en"] or row["name"]))
            self._name = name.replace(" ", "_")
        return self._name

    @cached_property
    def _place(self):
        cfg = self.config
        if cfg.area_path:
            frame = gpd.read_file(cfg.area_path).to_crs(crete_data.CRETE_CRS)
            return gpd.GeoDataFrame(
                {"osm_id": [None], "name": [self.place], "name_en": [self.place],
                 "admin_level": [None], "area_km2": [frame.union_all().area / 1e6]},
                geometry=[frame.union_all()], crs=crete_data.CRETE_CRS)
        return crete_data.crete_area(self.place, cfg.osm_dir, cfg.crete_data_dir,
                                     admin_level=cfg.admin_level)

    @property
    def _area(self):
        """The AOI in the pipeline's CRS."""
        return self._place.to_crs(self.config.epsg).geometry.iloc[0]

    def area(self):
        return self._place.to_crs(4326).geometry.iloc[0]

    # ------------------------------------------------------------- terrain

    def build_terrain(self, aoi) -> TerrainModels:
        cfg = self.config
        crs = f"EPSG:{cfg.epsg}"
        contours = None
        if cfg.contours_path:
            contours = read_contours(cfg.contours_path, crs=crs,
                                     elevation_field=cfg.contours_elevation_field,
                                     layer=cfg.contours_layer)
        elif not os.path.exists(self.path("dem.tif")):
            warning("No contours: the DEM is GLO-30 alone")
        return build_dem_terrain(dem_terrain_models(self.path), self._area, epsg=cfg.epsg,
                                 resolution=cfg.resolution, aoi_buffer_m=cfg.aoi_buffer_m,
                                 cache_dir=cfg.dem_dir, contours=contours,
                                 rebuild=cfg.recalculate_digital_models)

    def acquisition_date(self, aoi) -> Optional[dt.date]:
        return None

    # ------------------------------------------------------------- parcels

    def load_parcels(self, aoi):
        cfg = self.config
        crs = f"EPSG:{cfg.epsg}"
        partner = cfg.partner_zip
        try:
            crete_data.partner_zip(partner)
        except FileNotFoundError as exc:
            warning(f"{exc}: no protected areas or roads")
            partner = None
        parcels = CreteAdapter(crop_map_year=cfg.crop_map_year, cell_m=cfg.cell_m).load(
            self._area, cfg.parcels_year, self.path("parcels"), crs, partner_zip=partner,
            osm_dir=cfg.osm_dir, crete_data_dir=cfg.crete_data_dir,
            parcels_path=cfg.parcels_path, area_crs=crs)
        info(f"{len(parcels)} parcels ({parcels['parcel_source'].iloc[0]}); crops: "
             + ", ".join(f"{k} {v}" for k, v in
                         parcels["crop_source"].fillna("unknown").value_counts().items()))
        for reason, count in parcels["exclusion_reason"].dropna().value_counts().items():
            info(f"  {count} left out: {reason}")
        parcels.to_parquet(self.path("parcels", "crete_parcels.parquet"))
        return parcels

    # ------------------------------------------------------------- grid

    def load_grid(self, aoi):
        cfg = self.config
        crs = f"EPSG:{cfg.epsg}"
        lines = None
        try:
            lines = crete_data.partner_layer(cfg.partner_zip, "hv_lines", crs=crs)
        except (FileNotFoundError, KeyError) as exc:
            warning(f"No partner transmission lines: {exc}")
        units = crete_data.crete_boundaries(cfg.osm_dir, cfg.crete_data_dir)
        units = units[units["admin_level"] == 8].rename(columns={"name": "municipality_code"})
        return load_crete_grid(self._area, crs=crs, osm_dir=cfg.osm_dir,
                               cache_dir=cfg.grid_data_dir, buffer_m=cfg.grid_buffer_m,
                               partner_lines=lines, capacity_csv=cfg.hedno_capacity_csv,
                               quality_areas=units)


def run_crete_areas(
    places: Union[Sequence[str], str],
    config: Optional[CreteConfig] = None,
    **config_options,
) -> Dict[str, PipelineResult]:
    """
    Run the Cretan pipeline over ``places``: municipality or municipal unit
    names. Settings are a ``CreteConfig`` or its fields as keyword arguments::

        run_crete_areas("Tympaki", wd="/mnt/data/greenshadow", year=2023)
    """
    if config is None:
        config = CreteConfig(**config_options)
    elif config_options:
        raise TypeError("Pass either config or its fields as keyword arguments, not both")
    if isinstance(places, str):
        places = [places]
    return run_pipelines([CreteAreaPipeline(p, config) for p in places])


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(
        prog=prog, description="Solar irradiation and agrivoltaic potential in Crete.")
    parser.add_argument("places", nargs="+",
                        help="municipalities or municipal units, in Greek or English")
    parser.add_argument("--wd", required=True, help="working directory")
    parser.add_argument("--year", type=int, help="year of the annual analysis")
    parser.add_argument("--day", action="append", default=[], type=dt.date.fromisoformat,
                        help="day of a daily analysis, YYYY-MM-DD (repeatable)")
    parser.add_argument("--admin-level", type=int, choices=(7, 8),
                        help="7 municipality, 8 municipal unit, when a name is both")
    parser.add_argument("--area-file", help="a polygon file to use as the area instead")
    parser.add_argument("--contours", help="contour lines for the DEM (DXF, GPKG, SHP; "
                                           "default: the partner's Crete_Isolines.gpkg)")
    parser.add_argument("--no-contours", action="store_true",
                        help="the DEM from GLO-30 alone")
    parser.add_argument("--contours-field", help="the contours' height attribute (default: "
                                                 "Z, or the first of elevation/height/...)")
    parser.add_argument("--parcels-file", help="parcels to use instead of square cells (HMU)")
    parser.add_argument("--cell", type=float, default=100.0,
                        help="side of the square cells, metres (default 100)")
    parser.add_argument("--partner-zip", help="the partner's GIS package (default: "
                                              "{wd}/crete_files)")
    parser.add_argument("--hedno-csv", help="HEDNO's margins for renewables, exported")
    parser.add_argument("--resolution", type=float, default=10.0, help="metres (default 10)")
    parser.add_argument("--no-parcels", action="store_true")
    parser.add_argument("--no-grid", action="store_true")
    parser.add_argument("--price", type=float, default=Economics.electricity_price_eur_mwh,
                        help="fixed electricity price, EUR/MWh (default: %(default)s)")
    parser.add_argument("--price-mode", default="fixed", choices=("fixed", "capture"))
    parser.add_argument("--price-csv", action="append",
                        help="day-ahead prices exported from the ENTSO-E platform")
    parser.add_argument("--no-weather", action="store_true")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--recalculate-digital-models", action="store_true")
    parser.add_argument("--recalculate-solar-exposure", action="store_true")
    args = parser.parse_args(argv)
    if args.area_file and len(args.places) > 1:
        parser.error("--area-file takes one place")
    run_crete_areas(
        args.places,
        wd=args.wd,
        year=args.year,
        days=args.day,
        admin_level=args.admin_level,
        area_path=args.area_file,
        contours_path="" if args.no_contours else args.contours,
        contours_elevation_field=args.contours_field,
        parcels_path=args.parcels_file,
        cell_m=args.cell,
        partner_zip=args.partner_zip,
        hedno_capacity_csv=args.hedno_csv,
        resolution=args.resolution,
        roof_obstacles=None,
        parcels=not args.no_parcels,
        grid=not args.no_grid,
        economics=Economics(electricity_price_eur_mwh=args.price, price_mode=args.price_mode),
        price_csv=args.price_csv,
        include_weather=not args.no_weather,
        daily_videos=not args.no_videos,
        recalculate_digital_models=args.recalculate_digital_models,
        recalculate_solar_exposure=args.recalculate_solar_exposure,
    )
