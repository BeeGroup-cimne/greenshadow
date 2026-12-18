# -*- coding: utf-8 -*-
"""
greenshadow.pipelines.crete

A municipality or municipal unit of Crete, end to end: phase F10 of
``docs/pv_systems_costs_agrivoltaics_plan.md`` (§14.2).

* Area: the Kleisthenis municipalities and municipal units in OSM
  (``crete_data.crete_area``), or any polygon file (``area_path``).
* Terrain: no LiDAR. The Copernicus DEM GLO-30 by default; or, with
  ``contours_path``, contour lines interpolated to a DEM, GLO-30 filling in
  (``dem_terrain``) - ``"partner"`` takes the partner's
  ``Crete_Isolines.gpkg`` next to their package, converted from their DWG by
  ``helpers/dwg_contours.py``. GLO-30 is the better of the two: the
  partner's contours leave flat terraces between lines and wrong heights
  where a line is mislabelled. A bare elevation model: no vegetation, crop
  rows or roofs. A DEM on disk of the other source is built again, and the
  sky view factor, hillshades and irradiation with it.
* Weather: ERA5-Land, its temperature per elevation band of the parcels
  corrected to their height and to the distance from the sea (the island's
  outline from OSM's municipalities); no weather stations.
* Parcels: HMU's when given (``parcels_path``), else the Hellenic
  Cadastre's where it is in operation (``hellenic_cadastre``, downloaded
  from data.gov.gr; the farmland included) and square cells over the rest;
  Overture's building footprints cut out of them; crops from
  the EU crop map and OSM's orchards, vineyards and greenhouses; the
  partner's protected areas excluding or flagged
  (``parcel_sources.CreteAdapter``).
* Grid: OSM, the partner's transmission lines, HEDNO's margins when an
  export of them is given (``grid_data.load_crete_grid``).
* Prices: bidding zone ``GR``.

    python -m greenshadow.pipelines crete Tympaki --wd /mnt/data2/greenshadow --year 2023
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

from .. import crete_data, hellenic_cadastre
from ..grid_data import load_crete_grid, region_area, region_municipalities
from ..logging_utils import info, warning
from ..parcel_pv import Economics
from ..parcel_sources import CreteAdapter
from .base import PipelineConfig, PipelineResult, SolarPipeline, TerrainModels, run_pipelines
from .dem_terrain import build_dem_terrain, dem_source, dem_terrain_models, read_contours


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
    # The Hellenic Cadastre's regional files (hellenic_cadastre), shared.
    cadastre_dir: Optional[str] = None          # default: {wd}/greece_cadastre
    cadastre_region: str = "kritis"
    dem_dir: Optional[str] = None               # default: {wd}/copernicus_dem, shared
    osm_dir: Optional[str] = None               # default: {wd}/hypercadaster_ES/os_maps
    # Contour lines for the DEM (DXF, GeoPackage, shapefile), their height
    # as Z or in contours_elevation_field; "partner" takes the partner's
    # (crete_data.CONTOURS_NAME next to their package). None (or ""): the
    # Copernicus GLO-30 alone, the default.
    contours_path: Optional[str] = None
    contours_elevation_field: Optional[str] = None
    contours_layer: Optional[str] = None
    # Any polygon file to use as the area instead of OSM's boundary.
    area_path: Optional[str] = None
    admin_level: Optional[int] = None           # 7 municipality, 8 municipal unit
    # HMU's parcels, when they come; else the cadastre's where it runs
    # (hellenic_cadastre, from data.gov.gr; the Region's WFS,
    # crete_data.crete_cadastre, when that fails) and square cells of cell_m
    # over the rest.
    parcels_path: Optional[str] = None
    cadastre: bool = True
    cell_m: float = 100.0
    # Overture's building footprints (OSM and Microsoft's), cut out of the
    # parcels; overture_release None takes the latest.
    buildings: bool = True
    overture_release: Optional[str] = None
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
        if self.cadastre_dir is None:
            self.cadastre_dir = os.path.join(self.wd, "greece_cadastre")
        if self.dem_dir is None:
            self.dem_dir = os.path.join(self.wd, "copernicus_dem")
        if self.osm_dir is None:
            self.osm_dir = os.path.join(self.wd, "hypercadaster_ES", "os_maps")
        if self.contours_path == "partner":
            self.contours_path = self.partner_contours_path
            if not os.path.exists(self.contours_path):
                raise FileNotFoundError(f"no partner's contours at {self.contours_path}")
        if self.glo30_dir == os.path.join(self.wd, "copernicus_dem"):
            self.glo30_dir = self.dem_dir

    @property
    def partner_contours_path(self) -> str:
        """The partner's contour lines, next to their package."""
        folder = self.partner_zip if os.path.isdir(self.partner_zip) else \
            os.path.dirname(self.partner_zip)
        return os.path.join(folder, crete_data.CONTOURS_NAME)


class CreteAreaPipeline(SolarPipeline):
    """
    One municipality or municipal unit of Crete, by its Greek or English name
    (``"Tympaki"``, ``"Τυμπάκι"``). ``name`` names the output directory
    ``{wd}/results/Greece/{name}``; it defaults to the English name.
    """

    country = "Greece"
    country_code = "GR"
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
        wanted = "contours" if contours is not None else "glo30"
        on_disk = dem_source(self.path("dem.tif"))
        if on_disk is not None and on_disk != wanted and not cfg.recalculate_digital_models:
            # Everything made of the old DEM goes with it.
            warning(f"The DEM on disk is of {on_disk}, this run's of {wanted}: building it "
                    f"again, with the sky view factor, hillshades and irradiation")
            cfg.recalculate_digital_models = True
        return build_dem_terrain(dem_terrain_models(self.path), self._area, epsg=cfg.epsg,
                                 resolution=cfg.resolution, aoi_buffer_m=cfg.aoi_buffer_m,
                                 cache_dir=cfg.dem_dir, contours=contours,
                                 rebuild=cfg.recalculate_digital_models)

    def acquisition_date(self, aoi) -> Optional[dt.date]:
        return None

    # ------------------------------------------------------------- weather

    def weather_coast(self, aoi):
        # The island: the union of its municipalities in OSM, whose outline
        # along the sea is the coast.
        boundaries = crete_data.crete_boundaries(self.config.osm_dir,
                                                 self.config.crete_data_dir)
        return {"land": boundaries[boundaries["admin_level"] == 7]}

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
        cadastre = buildings = None
        if cfg.cadastre and not cfg.parcels_path:
            try:
                cadastre = hellenic_cadastre.cadastre_parcels(
                    self._area, cfg.cadastre_dir, region=cfg.cadastre_region, area_crs=crs)
                info(f"{len(cadastre)} parcels of the Hellenic Cadastre (data.gov.gr)")
            except Exception as exc:
                warning(f"No parcels from the Hellenic Cadastre ({exc}): the Region's WFS, "
                        f"the towns only")
                try:
                    cadastre = crete_data.crete_cadastre(cfg.crete_data_dir)
                except Exception as exc:
                    warning(f"No cadastral parcels ({exc}): square cells everywhere")
        if cfg.buildings:
            try:
                buildings = crete_data.overture_buildings(
                    self._area, cfg.crete_data_dir, crs=crs, release=cfg.overture_release)
                os.makedirs(self.path("parcels"), exist_ok=True)
                buildings.to_parquet(self.path("parcels", "buildings.parquet"))
                info(f"{len(buildings)} buildings from Overture: " + ", ".join(
                    f"{k} {v}" for k, v in buildings["source"].value_counts().items()))
            except Exception as exc:
                warning(f"No buildings ({exc}): the layouts may cross them")
        parcels = CreteAdapter(crop_map_year=cfg.crop_map_year, cell_m=cfg.cell_m).load(
            self._area, cfg.parcels_year, self.path("parcels"), crs, partner_zip=partner,
            osm_dir=cfg.osm_dir, crete_data_dir=cfg.crete_data_dir,
            parcels_path=cfg.parcels_path, area_crs=crs, cadastre=cadastre,
            buildings=buildings)
        info(f"{len(parcels)} parcels ("
             + ", ".join(f"{k} {v}" for k, v in parcels["parcel_source"].value_counts().items())
             + "); crops: "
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

        def build():
            # Built whole for the island; quality per municipal unit.
            region = region_municipalities("CRE", crs=crs, osm_dir=cfg.osm_dir,
                                           crete_data_dir=cfg.crete_data_dir)
            return load_crete_grid(region_area(region), crs=crs, osm_dir=cfg.osm_dir,
                                   cache_dir=cfg.grid_data_dir, buffer_m=cfg.grid_buffer_m,
                                   partner_lines=lines, capacity_csv=cfg.hedno_capacity_csv,
                                   quality_areas=units)

        hedno = cfg.hedno_capacity_csv
        return self.regional_grid(aoi, "CRE", build, inputs={
            "crs": crs, "partner_lines": lines is not None and len(lines) > 0,
            "hedno_csv": hedno and {"path": os.path.abspath(hedno),
                                    "mtime": os.path.getmtime(hedno)}})

    # ------------------------------------------------------------- QGIS

    def qgis_groups(self):
        cfg = self.config
        return crete_qgis_groups(self.out_dir, wd=cfg.wd, partner_zip=cfg.partner_zip,
                                 contours_path=cfg.contours_path or None,
                                 crete_data_dir=cfg.crete_data_dir, crs=f"EPSG:{cfg.epsg}")


#: The partner's layers in the QGIS project: (key, title, style, params).
PARTNER_QGIS_LAYERS = [
    ("hv_lines", "Transmission lines (partner)", "fill", dict(colour="#c0392b", width=1.0)),
    ("roads", "Roads (partner)", "fill", dict(colour="#495057", width=0.3)),
    ("natura2000", "Natura 2000", "fill", dict(colour="#2d6a4f", alpha=70)),
    ("protected_areas", "Protected areas", "fill",
     dict(colour="#1b4332", alpha=110, fill_style="f_diagonal")),
    ("designated_areas", "Designated areas", "fill",
     dict(colour="#40916c", alpha=110, fill_style="b_diagonal")),
    ("protected_area_zones", "Protected area zones", "outline", dict(colour="#1b4332")),
    ("peripheral_zones", "Peripheral zones", "outline",
     dict(colour="#52b788", line_style="dash")),
    ("ecological_corridors", "Ecological corridors", "fill", dict(colour="#95d5b2", alpha=110)),
    ("archaeological_sites", "Archaeological sites (excluded)", "fill",
     dict(colour="#9c6644", alpha=200)),
    ("monuments", "Monuments and historical sites", "fill",
     dict(colour="#7f4f24", size=2.5, shape="star", alpha=200)),
    ("flood_zones", "Flood zones", "fill", dict(colour="#4895ef", alpha=90)),
    ("lakes", "Lakes (excluded)", "fill", dict(colour="#4361ee", alpha=200)),
    ("rivers", "Rivers and streams", "fill", dict(colour="#4895ef", width=0.4)),
    ("transitional_waters", "Transitional waters (excluded)", "fill",
     dict(colour="#4cc9f0", alpha=180)),
    ("coastal_waters", "Coastal waters", "fill", dict(colour="#90e0ef", alpha=80)),
    ("bird_habitats", "Bird habitats", "fill",
     dict(colour="#b5838d", alpha=80, fill_style="horizontal")),
    ("critical_bird_habitats", "Critical bird habitats", "fill",
     dict(colour="#6d597a", alpha=110, fill_style="cross")),
    ("habitat_types", "Habitat types", "fill", dict(colour="#a3b18a", alpha=80)),
    ("species_habitats", "Species habitats", "fill",
     dict(colour="#588157", alpha=80, fill_style="vertical")),
]


def crete_qgis_groups(out_dir, *, wd, partner_zip=None, contours_path=None,
                      crete_data_dir=None, crs="EPSG:2100", margin_m=1_000.0):
    """
    The Cretan layers of a run's QGIS project, clipped to its DEM (the area
    and its margin): the partner's package, their contours, and OSM's
    municipal boundaries and land use. ``qgis_project`` groups of frames.
    """
    import shapely

    out_dir = os.fspath(out_dir)
    partner_zip = partner_zip or os.path.join(os.fspath(wd), "crete_files")
    crete_data_dir = crete_data_dir or os.path.join(os.fspath(wd), "crete_data")
    if contours_path is None:
        folder = partner_zip if os.path.isdir(partner_zip) else os.path.dirname(partner_zip)
        candidate = os.path.join(folder, crete_data.CONTOURS_NAME)
        contours_path = candidate if os.path.exists(candidate) else None
    dem = os.path.join(out_dir, "dem.tif")
    if os.path.exists(dem):
        import rasterio
        with rasterio.open(dem) as src:
            clip = shapely.box(*src.bounds).buffer(margin_m)
    else:
        parcels = gpd.read_parquet(os.path.join(out_dir, "parcels", "crete_parcels.parquet"))
        clip = shapely.box(*parcels.to_crs(crs).total_bounds).buffer(5_000.0)

    def clipped(frame):
        frame = frame.to_crs(crs)
        return frame[frame.intersects(clip)].clip(clip)

    partner = []
    try:
        crete_data.partner_zip(partner_zip)
    except FileNotFoundError:
        partner_zip = None
    for key, title, style, params in PARTNER_QGIS_LAYERS if partner_zip else []:
        try:
            frame = clipped(crete_data.partner_layer(partner_zip, key, crs=crs))
        except KeyError:
            continue
        if len(frame):
            partner.append(dict(name=title, key=f"partner_{key}", frame=frame, style=style,
                                params=params))
    terrain = []
    if contours_path and os.path.exists(contours_path):
        from .dem_terrain import read_contours
        contours = clipped(read_contours(contours_path, crs=crs))
        terrain.append(dict(name="Contour lines (partner), every 20 m", key="contours",
                            frame=contours, style="contours", params={}))
    osm = []
    boundaries = os.path.join(crete_data_dir, "crete_boundaries.parquet")
    if os.path.exists(boundaries):
        frame = gpd.read_parquet(boundaries)
        frame = frame[frame.intersects(clip)]
        for level, title, width in ((7, "Municipalities (OSM)", 0.8),
                                    (8, "Municipal units (OSM)", 0.4)):
            part = frame[frame["admin_level"] == level]
            if len(part):
                osm.append(dict(name=title, key=f"osm_admin_{level}", frame=part,
                                style="outline", params=dict(colour="#343a40", width=width,
                                                             label='coalesce("name_en", "name")')))
    landuse = os.path.join(crete_data_dir, "crete_landuse.parquet")
    if os.path.exists(landuse):
        frame = clipped(gpd.read_parquet(landuse))
        if len(frame):
            osm.append(dict(name="Farmland, orchards, vineyards, greenhouses (OSM)",
                            key="osm_landuse", frame=frame, style="categorized",
                            params=dict(field="landuse", alpha=150, colours={
                                "orchard": "#7a8b2e", "vineyard": "#8e3b8f",
                                "farmland": "#e9c46a", "meadow": "#b7d77a",
                                "greenhouse_horticulture": "#e0e1dd",
                                "plant_nursery": "#52b788", "allotments": "#ef476f",
                                "farmyard": "#c08552"})))
    groups = []
    for name, layers in (("Partner's GIS package (Crete)", partner),
                         ("Partner's contour lines", terrain), ("OSM (Crete)", osm)):
        if layers:
            groups.append(dict(name=name, layers=layers))
    return groups


def run_crete_areas(
    places: Union[Sequence[str], str],
    config: Optional[CreteConfig] = None,
    **config_options,
) -> Dict[str, PipelineResult]:
    """
    Run the Cretan pipeline over ``places``: municipality or municipal unit
    names. Settings are a ``CreteConfig`` or its fields as keyword arguments::

        run_crete_areas("Tympaki", wd="/mnt/data2/greenshadow", year=2023)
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
    parser.add_argument("--contours", nargs="?", const="partner",
                        help="the DEM from contour lines (DXF, GPKG, SHP), GLO-30 filling in; "
                             "without a path, the partner's Crete_Isolines.gpkg. Default: "
                             "the Copernicus GLO-30 alone")
    parser.add_argument("--contours-field", help="the contours' height attribute (default: "
                                                 "Z, or the first of elevation/height/...)")
    parser.add_argument("--parcels-file", help="parcels to use instead of the cadastre's and "
                                                "square cells (HMU)")
    parser.add_argument("--no-cadastre", action="store_true",
                        help="square cells everywhere, not the cadastre's parcels")
    parser.add_argument("--no-buildings", action="store_true",
                        help="leave Overture's building footprints out")
    parser.add_argument("--cell", type=float, default=100.0,
                        help="side of the square cells, metres (default 100)")
    parser.add_argument("--partner-zip", help="the partner's GIS package (default: "
                                              "{wd}/crete_files)")
    parser.add_argument("--hedno-csv", help="HEDNO's margins for renewables, exported")
    parser.add_argument("--resolution", type=float, default=10.0, help="metres (default 10)")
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
                             "elevation band, no sea correction")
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
        contours_path=args.contours,
        contours_elevation_field=args.contours_field,
        parcels_path=args.parcels_file,
        cell_m=args.cell,
        cadastre=not args.no_cadastre,
        buildings=not args.no_buildings,
        partner_zip=args.partner_zip,
        hedno_capacity_csv=args.hedno_csv,
        resolution=args.resolution,
        roof_obstacles=None,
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
