# -*- coding: utf-8 -*-
"""
Solar pipeline for a municipality of Catalonia.

The area comes from the INE census tracts (hypercadaster_ES), the terrain from
the ICGC territorial LiDAR, the building footprints that correct its
classification from the Spanish cadastre, and the rural parcels from SIGPAC.
The grid comes from OpenStreetMap (the Geofabrik extract of Catalonia) and
the access capacities from e-distribución's monthly file and the CNMC map.

    import greenshadow as gs

    gs.pipelines.run_catalonia_municipalities(
        {"Alpicat": "25023"},
        wd="/mnt/data2/greenshadow",
        year=2023,
        days=[dt.date(2023, 12, 22)],
    )

or from the shell::

    python -m greenshadow.pipelines catalonia 25023 --name Alpicat \\
        --wd /mnt/data2/greenshadow --year 2023 --day 2023-12-22
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
from dataclasses import dataclass
from functools import cached_property
from typing import Dict, Mapping, Optional, Sequence, Union

from ..lidar import (icgc_download_from_geojson, icgc_lidar_acquisition_date,
                     icgc_tiles_from_geojson)
from ..logging_utils import indent, info, section_context, success, warning
from ..orthophoto import icgc_orthophoto, nearest_icgc_orthophoto_year
from ..parcel_pv import Economics
from ..rural_parcels import (load_spanish_preserved_regions,
                             load_spanish_sigpac_parcels,
                             load_spanish_declared_crops,
                             attach_declared_crops,
                             tag_parcels_with_preserved_areas)
from .base import (PipelineConfig, PipelineResult, SolarPipeline, TerrainModels,
                   run_pipelines)
from .lidar_roofs import LidarRoofs, add_roof_arguments, roof_settings
from .lidar_terrain import build_lidar_terrain, lidar_terrain_models, missing_terrain

# LiDAR classes of the ICGC territorial LiDAR v3r1:
# https://datacloud.ide.cat/especificacions/lidar-territorial-v3r1-20250905.pdf
BUILDING_CLASSES = (6, 17, 77)


@dataclass
class CataloniaConfig(PipelineConfig):
    """``PipelineConfig`` plus where the Catalan sources are kept."""
    hypercadaster_dir: Optional[str] = None     # default: {wd}/hypercadaster_ES
    # The weather stations' caches ({dir}/weather/xema, .../aemet) for the
    # weather corrections; the ERA5-Land grid is hypercadaster_ES' own
    # ({hypercadaster_dir}/weather/era5land) unless weather_grid_dir says.
    weather_stations_dir: Optional[str] = None  # default: hypercadaster_dir
    laz_dir: Optional[str] = None               # default: {wd}/icgc, shared by municipalities
    preserved_areas_dir: Optional[str] = None   # default: {wd}/preserved_areas
    orthophoto_dir: Optional[str] = None        # default: {wd}/icgc_orthophoto, shared
    # ICGC orthophoto edition for the roof imagery (ObstacleConfig.imagery):
    # a year, "current", or None for the one closest to the LiDAR flight -
    # the same roofs, at the cost of missing what was built since.
    orthophoto_year: Union[int, str, None] = None
    rural_parcels_year: int = 2025
    # Flag the parcels inside Natura 2000 / ENP areas (they stay in, flagged).
    tag_preserved_areas: bool = False
    epsg: int = 25831                           # UTM 31N
    download_workers: int = 8
    # Write an interactive 3D page of the segmented roofs next to the
    # GeoPackage. Useful for checking the detection before trusting a full run.
    render_roof_3d_view: bool = False

    def __post_init__(self):
        if self.hypercadaster_dir is None:
            self.hypercadaster_dir = os.path.join(self.wd, "hypercadaster_ES")
        if self.weather_grid_dir is None:
            self.weather_grid_dir = os.path.join(self.hypercadaster_dir, "weather", "era5land")
        if self.weather_stations_dir is None:
            self.weather_stations_dir = self.hypercadaster_dir
        super().__post_init__()
        if self.laz_dir is None:
            self.laz_dir = os.path.join(self.wd, "icgc")
        if self.preserved_areas_dir is None:
            self.preserved_areas_dir = os.path.join(self.wd, "preserved_areas")
        if self.orthophoto_dir is None:
            self.orthophoto_dir = os.path.join(self.wd, "icgc_orthophoto")


class CataloniaMunicipalityPipeline(LidarRoofs, SolarPipeline):
    """
    One Catalan municipality, by its cadastral code.

    ``name`` names the output directory ``{wd}/results/Spain/{name}``; it
    defaults to the municipality's name in the census tracts.
    """

    country = "Spain"
    country_code = "ES"
    price_zone = "ES"

    def __init__(self, cadastral_code: str, config: CataloniaConfig,
                 name: Optional[str] = None):
        super().__init__(name, config)
        self.cadastral_code = str(cadastral_code)
        self.tiles = None
        self.laz_paths = None

    @property
    def name(self) -> str:
        if self._name is None:
            self._name = self._municipality["municipality_name"]
        return self._name

    @cached_property
    def _municipality(self):
        import hypercadaster_ES as hc
        from shapely.ops import unary_union

        hc_dir = self.config.hypercadaster_dir
        hc.download(wd=hc_dir, cadaster_codes=[self.cadastral_code])
        census = hc.mergers.get_census_gdf(
            census_tract_dir=hc.utils.census_tracts_dir_(hc_dir))
        ine_codes = hc.utils.cadaster_to_ine_codes(cadaster_codes=[self.cadastral_code])
        tracts = census[census.ine_municipality_code.isin(ine_codes)]
        if tracts.empty:
            raise ValueError(f"No census tracts for cadastral code {self.cadastral_code}")
        return {
            "municipality_name": tracts.municipality_name.iloc[0],
            "geometry": unary_union(tracts.geometry.tolist()),
        }

    def area(self):
        return self._municipality["geometry"]

    # ------------------------------------------------------------- parcels

    def load_parcels(self, aoi):
        cfg = self.config
        parcels = load_spanish_sigpac_parcels(
            municipality_codes=self.cadastral_code,
            year=cfg.rural_parcels_year,
            workdir=self.path("rural_parcels"),
            target_crs=cfg.epsg,
        )
        if cfg.declared_crops:
            # The crop farmers declared on each recinto (FEGA, the campaign
            # before the current one): what the agrivoltaic scenarios keep.
            try:
                declared = load_spanish_declared_crops(
                    municipality_codes=self.cadastral_code, year=cfg.rural_parcels_year,
                    workdir=self.path("rural_parcels"), target_crs=cfg.epsg)
                parcels = attach_declared_crops(parcels, declared)
                year = declared["declaration_year"].iloc[0] if len(declared) else None
                info(f"Declared crops of {year}: "
                     f"{int(parcels['declared_product'].notna().sum())} recintos")
            except Exception as exc:  # the download: the land use stands in
                warning(f"No declared crops: {exc}")
        if cfg.tag_preserved_areas:
            preserved = load_spanish_preserved_regions(
                data_dir=cfg.preserved_areas_dir,
                datasets=["natura2000", "enp"],
                join_geometries_per_resource=True,
            )
            parcels = tag_parcels_with_preserved_areas(
                parcels, preserved, min_intersection_ratio=0.01)
        return parcels

    # ------------------------------------------------------------- terrain

    def _download_lidar(self, aoi):
        cfg = self.config
        with section_context("Finding and downloading ICGC LiDAR tiles", level=2):
            self.tiles = icgc_tiles_from_geojson(
                aoi=aoi,
                aoi_epsg=4326,
                aoi_buffer_in_meters=cfg.aoi_buffer_m,
                pdf_plot_path=self.path("tiles.pdf"),
                cache_path=self.path("tiles.geojson"),
            )
            success(f"Found {len(self.tiles)} matching tiles")
            self.laz_paths = icgc_download_from_geojson(
                out_dir=cfg.laz_dir,
                tiles=self.tiles,
                aoi=aoi,
                aoi_epsg=4326,
                aoi_buffer_in_meters=cfg.aoi_buffer_m,
                max_workers=cfg.download_workers,
            )
            success(f"Downloaded {len(self.laz_paths)} LAZ files")

    def _cadastre_buildings(self):
        """
        Cadastral footprints and their use: to correct the LiDAR building
        classification, and for the roof cover of the rooftop costs.
        """
        if getattr(self, "_buildings", None) is not None:
            return self._buildings
        import hypercadaster_ES as hc

        hc_dir = self.config.hypercadaster_dir
        try:
            buildings = hc.mergers.join_cadaster_building(
                gdf=None,
                cadaster_dir=hc.utils.cadaster_dir_(hc_dir),
                census_tracts_dir=hc.utils.census_tracts_dir_(hc_dir),
                DEM_raster_dir=hc.utils.DEM_raster_dir_(hc_dir),
                cadaster_codes=[self.cadastral_code],
                results_dir=hc.utils.results_dir_(hc_dir),
                open_street_dir=hc.utils.open_street_dir_(hc_dir),
            )
        except Exception as e:
            warning(f"Could not get building geometries for classification correction: {e}")
            return None
        if buildings.empty:
            warning("No building geometries found for classification correction")
            return None
        buildings = (buildings[["building_use", "building_geometry"]]
                     .rename(columns={"building_geometry": "geometry"})
                     .set_geometry("geometry")
                     .to_crs(epsg=self.config.epsg))
        info(f"Found {len(buildings)} cadastral buildings")
        self._buildings = buildings
        return buildings

    # ------------------------------------------------------------- grid

    def load_grid(self, aoi):
        import geopandas as gpd
        import hypercadaster_ES as hc

        from .. import grid_data as gd

        cfg = self.config
        crs = f"EPSG:{cfg.epsg}"
        subregion = gd.osm_subregion(cadastral_code=self.cadastral_code)
        pilot = gd.region_for_subregion(subregion)

        def build(area):
            # The municipalities around: to place the capacity files' X/Y
            # (their UTM zone is not given) and to measure OSM's coverage.
            municipalities = gd.spanish_municipalities(
                cfg.hypercadaster_dir, area=area, buffer_m=cfg.grid_buffer_m, crs=crs)
            with indent("OpenStreetMap power grid"):
                power = gd.load_subregion_power(
                    subregion, hc.utils.open_street_dir_(cfg.hypercadaster_dir), crs_out=crs)
            with indent("Access capacity, generation and demand"):
                capacity, sources = gd.load_spanish_capacity(
                    cfg.grid_sources, crs=crs, municipalities=municipalities,
                    cache_dir=cfg.grid_data_dir)
                for source in sources:
                    info(source)
            return gd.build_grid_data(area, crs=crs, power=power, capacity=capacity,
                                      buffer_m=cfg.grid_buffer_m, quality_areas=municipalities,
                                      sources=sources)

        if pilot is None:  # an autonomous community without a region: this site only
            return build(gpd.GeoSeries([aoi], crs=4326).to_crs(crs).iloc[0])

        def build_region():
            region = gd.region_municipalities(pilot, crs=crs,
                                              hypercadaster_dir=cfg.hypercadaster_dir)
            return build(gd.region_area(region))

        return self.regional_grid(aoi, pilot, build_region,
                                  inputs={"grid_sources": cfg.grid_sources, "crs": crs})

    # ------------------------------------------------------------- terrain

    def build_terrain(self, aoi) -> TerrainModels:
        cfg = self.config
        t = lidar_terrain_models(self.path)
        # The tiles are needed by the roof detector even when every raster is
        # already on disk; finding them is cached and downloading skips the
        # files already there.
        self._download_lidar(aoi)
        rebuild = cfg.recalculate_digital_models
        buildings = self._cadastre_buildings() if (missing_terrain(t) or rebuild) else None
        return build_lidar_terrain(t, self.laz_paths, aoi, resolution=cfg.resolution,
                                   epsg=cfg.epsg, aoi_buffer_m=cfg.aoi_buffer_m,
                                   rebuild=rebuild, buildings=buildings,
                                   building_classes=BUILDING_CLASSES)

    def svf_options(self, class_path):
        return dict(
            hybrid=True,
            subsample_factor=3,
            building_buffer_m=250,
            building_classes=(6, 17, 76, 77),
            vegetation_classes=(3, 4, 5),
        )

    # ------------------------------------------------------------- weather

    def osm_extract(self):
        """Catalonia's extract, where hypercadaster_ES keeps it."""
        import hypercadaster_ES as hc

        from .. import grid_data as gd
        return (gd.osm_subregion(cadastral_code=self.cadastral_code),
                hc.utils.open_street_dir_(self.config.hypercadaster_dir))

    def weather_stations(self, aoi):
        # XEMA's (the Servei Meteorològic de Catalunya's) stations, with
        # their pyranometers, and AEMET's when AEMET_API_KEY is set.
        from hypercadaster_ES import station_correction
        return station_correction.load_observations(
            self.config.weather_stations_dir, self._weather_years(), bounds=list(aoi.bounds))

    def weather_coast(self, aoi):
        import hypercadaster_ES as hc
        return {"census_dir": hc.utils.census_tracts_dir_(self.config.hypercadaster_dir)}

    def acquisition_date(self, aoi):
        # ICGC publishes a flight window per 1 km tile, so how stale the point
        # cloud is comes from the data rather than a guess.
        return icgc_lidar_acquisition_date(aoi, cache_dir=self.config.laz_dir)

    # ------------------------------------------------------------- roofs
    # The detector, the obstacle LiDAR and the building uses are LidarRoofs'.

    def roof_laz_paths(self):
        return self.laz_paths

    def roof_laz_tiles(self):
        # The ICGC's tile index: the detector names the files after ID1K.
        return self.tiles

    def roof_buildings(self):
        return self._cadastre_buildings()

    def load_orthophoto(self, aoi, planes):
        # The ICGC 25 cm orthophoto, read tile by tile where there are roofs.
        cfg = self.config
        year = cfg.orthophoto_year
        if year is None:
            flown = self.acquisition_date(aoi)
            year = nearest_icgc_orthophoto_year(flown) if flown is not None else "current"
        return icgc_orthophoto(planes, cfg.orthophoto_dir, year=year,
                               workers=cfg.download_workers, progress=True)

def run_catalonia_municipalities(
    municipalities: Union[Mapping[str, str], Sequence[str], str],
    config: Optional[CataloniaConfig] = None,
    **config_options,
) -> Dict[str, PipelineResult]:
    """
    Run the Catalan pipeline over one or more municipalities.

    ``municipalities`` is ``{name: cadastral_code}``, or cadastral codes alone
    (the names then come from the census tracts). Settings are a
    ``CataloniaConfig`` or its fields as keyword arguments::

        run_catalonia_municipalities({"Alpicat": "25023"},
                                     wd="/mnt/data2/greenshadow", year=2023)
    """
    if config is None:
        config = CataloniaConfig(**config_options)
    elif config_options:
        raise TypeError("Pass either config or its fields as keyword arguments, not both")
    if isinstance(municipalities, str):
        municipalities = [municipalities]
    if isinstance(municipalities, Mapping):
        items = list(municipalities.items())
    else:
        items = [(None, code) for code in municipalities]
    return run_pipelines([CataloniaMunicipalityPipeline(code, config, name=name)
                          for name, code in items])


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Solar irradiation and PV potential of Catalan municipalities.")
    parser.add_argument("codes", nargs="+", help="cadastral municipality codes, e.g. 25023")
    parser.add_argument("--name", action="append",
                        help="output name per code, in the same order (default: census name)")
    parser.add_argument("--wd", required=True, help="working directory")
    parser.add_argument("--year", type=int, help="year of the annual analysis")
    parser.add_argument("--day", action="append", default=[], type=dt.date.fromisoformat,
                        help="day of a daily analysis, YYYY-MM-DD (repeatable)")
    add_roof_arguments(parser)
    parser.add_argument("--no-parcels", action="store_true")
    parser.add_argument("--no-grid", action="store_true",
                        help="skip the grid data (OSM substations and lines, capacities)")
    parser.add_argument("--grid-refresh", action="store_true",
                        help="build the region's grid again, even if it is recent")
    parser.add_argument("--grid-source", action="append",
                        help="capacity source: a distributor code (R1-299), a capacity "
                             "file or URL, or 'cnmc' (repeatable; default: all)")
    parser.add_argument("--grid-assignment", default="least_cost",
                        choices=("least_cost", "nearest", "voronoi", "feeder"),
                        help="how each roof and parcel picks its connection point")
    parser.add_argument("--grid-capacity-mode", default="sequential",
                        choices=("sequential", "independent", "unconstrained"),
                        help="whether the parcels' best claim capacity in turn, each see "
                             "all of it, or ignore it (demand per node)")
    parser.add_argument("--price", type=float, default=Economics.electricity_price_eur_mwh,
                        help="fixed electricity price, EUR/MWh (default: %(default)s)")
    parser.add_argument("--price-mode", default="fixed", choices=("fixed", "capture"),
                        help="'capture' values each parcel scenario at what its own hourly "
                             "output captures of the day-ahead prices")
    parser.add_argument("--price-zone",
                        help="bidding zone of the day-ahead prices (default: ES), "
                             "downloaded from ENTSO-E with the token in ENTSOE_API_KEY")
    parser.add_argument("--price-csv", action="append",
                        help="day-ahead prices exported from the ENTSO-E platform, "
                             "instead of downloading them (repeatable)")
    parser.add_argument("--no-weather", action="store_true")
    parser.add_argument("--no-weather-corrections", action="store_true",
                        help="ERA5-Land at the centroid as it is: no GHI calibration with the "
                             "XEMA stations, no temperature per elevation band")
    parser.add_argument("--weather-dir",
                        help="a hypercadaster_ES working directory whose weather caches "
                             "(weather/era5land, weather/xema, weather/aemet) to reuse "
                             "(default: the one under --wd)")
    parser.add_argument("--no-videos", action="store_true")
    parser.add_argument("--opaque-vegetation", action="store_true")
    parser.add_argument("--recalculate-digital-models", action="store_true")
    parser.add_argument("--recalculate-solar-exposure", action="store_true")
    args = parser.parse_args(argv)

    if args.name and len(args.name) != len(args.codes):
        parser.error("give one --name per code, or none")
    roofs = roof_settings(args, parser)
    weather_dirs = ({} if args.weather_dir is None else dict(
        weather_grid_dir=os.path.join(args.weather_dir, "weather", "era5land"),
        weather_stations_dir=args.weather_dir))
    municipalities = (dict(zip(args.name, args.codes)) if args.name else args.codes)
    run_catalonia_municipalities(
        municipalities,
        wd=args.wd,
        year=args.year,
        days=args.day,
        **roofs,
        parcels=not args.no_parcels,
        grid=not args.no_grid,
        grid_refresh=args.grid_refresh,
        grid_sources=args.grid_source,
        grid_assignment=args.grid_assignment,
        grid_capacity_mode=args.grid_capacity_mode,
        economics=Economics(electricity_price_eur_mwh=args.price, price_mode=args.price_mode),
        price_zone=args.price_zone,
        price_csv=args.price_csv,
        include_weather=not args.no_weather,
        weather_corrections=not args.no_weather_corrections,
        **weather_dirs,
        daily_videos=not args.no_videos,
        semitransparent_vegetation=not args.opaque_vegetation,
        recalculate_digital_models=args.recalculate_digital_models,
        recalculate_solar_exposure=args.recalculate_solar_exposure,
    )
