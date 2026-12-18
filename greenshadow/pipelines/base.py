# -*- coding: utf-8 -*-
"""
Region-agnostic solar pipeline.

Everything that follows once there is a terrain model is the same wherever the
terrain came from: the weather at the site, the sky view factor, the sun
positions, the hillshades with cast shadows, the irradiation rasters and the PV
layouts on roofs and parcels. ``SolarPipeline`` runs that part. What depends on
the region - where the area of interest comes from, how the DSM and DEM are
built, which parcels and roofs there are - is left to a subclass:

==========================  ====================================================
hook                        returns
==========================  ====================================================
``area()``                  the AOI, a shapely geometry in EPSG:4326 (required)
``build_terrain(aoi)``      a ``TerrainModels`` with the rasters (required)
``load_parcels(aoi)``       parcels to lay PV fields and agrivoltaics on, or None
``detect_roofs(aoi, t)``    a ``RoofPlanes`` to lay PV on, or None
``roof_lidar(aoi)``         the LiDAR tiles and classes the roof obstacles are read from
``load_orthophoto(aoi, p)`` the orthophoto over the roof planes p, or None
``acquisition_date(aoi)``   when the terrain was surveyed, to age the canopy
``svf_options(...)``        extra arguments for ``calculate_sky_view_factor``
``load_weather(aoi)``       hourly weather; ERA5-Land by default, which is global
``weather_stations(aoi)``   weather stations to align the weather to, or None
``weather_coast(aoi)``      the land the sea correction finds the coast from, or {}
``load_grid(aoi)``          the grid around the AOI (``grid_data.GridData``), or None
``load_prices()``           hourly day-ahead prices of the region's bidding zone
==========================  ====================================================

A pipeline built on a bare DEM (no LiDAR) fills only ``dsm`` and ``dem`` - the
same raster in both - and the stages that need more simply do not run: no
canopy, no crop rows, no elevated shadows, no hillshades "without vegetation"
(the terrain has none), and no roofs.

Between the roof planes and the rooftop PV, the roof obstacles
(``greenshadow.roof_obstacles``) cut each plane down to the area a module
may stand on. They are found in the sky view factor and, with
``ObstacleConfig.lidar`` (off by default), in the LiDAR returns when
``roof_lidar`` gives them and in the DSM otherwise; the DSMs keep them,
since they still cast shade. With ``ObstacleConfig.imagery`` the orthophoto
of ``load_orthophoto`` is registered on the LiDAR roof by roof
(``coreg_log``), SAM 3 segments it (``ObstacleConfig.sam3``) and what
stands on the roofs is found by its shadows (``ObstacleConfig.shadows``),
under the sun estimated from them. Walkable
terraces, balconies and patios (``ObstacleConfig.terraces``) leave whole flat
planes out.
"""

from __future__ import annotations

import datetime as dt
import json
import os

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

from ..logging_utils import (error, indent, info, section, section_context,
                             success, summary, warning)
from ..parcel_pv import Economics, plan_parcel_pv_scenarios
from ..dimensionate import plan_pv_strings_in_buildings
from ..rooftop_economics import value_rooftop_scenarios
from ..roof_obstacles import (ObstacleConfig, Sam3Unavailable, coregister_orthophoto,
                              detect_lidar_obstacles, detect_sam3_obstacles,
                              detect_shadow_obstacles, detect_terraces, detect_svf_obstacles,
                              fuse_obstacles, orthophoto_suns, planes_qc_without_lidar,
                              write_obstacle_layers)
from ..crop_rows import detect_crop_rows
from ..shader import (NO_GROWTH, apply_height_shadow_to_hillshades,
                      build_canopy_model_from_rasters,
                      calculate_sky_view_factor, compute_surface_solar_energies,
                      compute_surface_solar_energy, delete_matching_files,
                      generate_azimuth_altitude_pairs_by_date,
                      generate_azimuth_altitude_pairs_by_year,
                      generate_daily_shadow_mp4,
                      generate_multiple_hillshades_gdal, vegetation_growth)


@dataclass
class PipelineConfig:
    """
    Settings shared by every pipeline.

    At least one of ``year`` (annual irradiation and PV layouts) and ``days``
    (daily shadows, videos and irradiation) must be given.
    """
    wd: str
    # When year is given, the aggregated shades and irradiation over that year
    # are computed, and the PV layouts on roofs and parcels with them.
    year: Optional[int] = None
    # When days are given, the shades and irradiation of those specific days,
    # e.g. the solstices. Best kept within one year.
    days: Sequence[dt.date] = ()
    tz_local: str = "Europe/Madrid"
    # Where the runs go: {results_dir}/{country}/{name}, the country being
    # the pipeline's (SolarPipeline.country).
    results_dir: Optional[str] = None           # default: {wd}/results

    # Weather: ERA5-Land at the AOI centroid, with ERA5's own direct radiation.
    include_weather: bool = True
    weather_data_dir: Optional[str] = None      # default: {wd}/weather
    # How ERA5-Land's all-sky GHI (ssrd, clouds included) is split into direct
    # and diffuse at each sun position. Against PVGIS-SARAH3 at Lleida, 2023
    # (docs/irradiance_era5.md): "disc" is closest on the annual DNI (-2 %) and
    # on a South 30 deg plane (-0.5 %); "dirint" is within 1 % on vertical
    # faces; "era5" - the beam share of ERA5's own fdir - follows the hours best
    # but puts 12 % too much in the beam and 16 % too little in the diffuse;
    # "erbs" is 10 % short on DNI.
    irradiance_decomposition: str = "disc"
    # Weather corrections of hypercadaster_ES (weather.point_weather,
    # docs/pv_losses.md): the PV temperature losses are worked out per
    # elevation band of the parcels and roofs (weather_band_m; one band where
    # they all fit in one), on ERA5-Land brought to each band's height with
    # the grid's own lapse rate, to its distance from the sea where the region
    # gives a coast (weather_coast), and to the weather stations where it has
    # them (weather_stations: Catalonia's XEMA, and AEMET with a key) - which
    # also calibrate the GHI by month before anything is computed from it
    # (docs/irradiance_era5.md). False: ERA5-Land at the centroid for all.
    weather_corrections: bool = True
    weather_band_m: float = 100.0
    weather_grid_dir: Optional[str] = None      # default: {weather_data_dir}/era5land_grid
    glo30_dir: Optional[str] = None             # default: {wd}/copernicus_dem, shared

    # Terrain
    resolution: float = 0.5                     # metres
    aoi_buffer_m: float = 500.0                 # shadows cast from beyond the AOI
    svf_search_radius_m: float = 250.0
    svf_angular_resolution_deg: float = 10.0

    # Sun sampling
    daily_granularity: str = "PT15M"
    annual_granularity: str = "PT1H"
    daily_solar_step_deg: float = 0.1
    annual_solar_step_deg: float = 3.0

    # Daily analysis
    elevated_height_m: Optional[float] = 1.5    # shadows at this height above ground; None skips
    daily_videos: bool = True

    # Treat trees as a semi-transparent medium instead of an opaque wall: high
    # vegetation is resolved into individual crowns sized from H = DSM - DEM,
    # and the hillshades gain three path-length bands so one raster serves
    # every month. Needs a classified terrain with and without vegetation.
    semitransparent_vegetation: bool = True
    vegetation_leaf_type: int = 0               # 0 = deciduous, 1 = evergreen
    # Age the canopy from the survey date to the simulated year.
    grow_vegetation_to_simulated_year: bool = True
    vegetation_height_growth_m_per_year: float = 0.25
    vegetation_crown_growth_m_per_year: float = 0.20

    # What to plan
    roofs: bool = True
    parcels: bool = True
    crop_rows: bool = True
    economics: Economics = field(default_factory=Economics)
    criterion: str = "npv"
    # Which crop the agrivoltaic scenarios keep: the one each parcel's land
    # use declares ("declared"), or every crop of the catalogue
    # ("catalogue", exploring a change of crop). Plan section 7.
    crop_assignment: str = "declared"
    # Read the CAP crop declarations of the parcels where the region has
    # them (Spain: FEGA's declared crops); the land use stands in otherwise.
    declared_crops: bool = True
    # Passed through to plan_pv_strings_in_buildings / plan_parcel_pv_scenarios,
    # over the defaults the pipeline sets.
    roof_pv_options: Dict[str, Any] = field(default_factory=dict)
    parcel_pv_options: Dict[str, Any] = field(default_factory=dict)
    # Roof obstacles and the usable area of each plane, between the roof
    # planes and the rooftop PV; every threshold and setback is a field of
    # ObstacleConfig. None skips the stage, and the PV planner falls back to
    # its own setback and DSM residual cut.
    roof_obstacles: Optional[ObstacleConfig] = field(default_factory=ObstacleConfig)

    # Grid data (greenshadow.grid_data): OSM's substations and lines within
    # grid_buffer_m of the AOI, and the published access capacity of the
    # nodes, for generation and for demand. grid_sources are the capacity
    # sources the region understands (in Spain: a distributor's code, a
    # capacity file or URL, "cnmc"); None takes the region's defaults.
    # Downloads are kept in grid_data_dir. The grid is built once for the
    # pilot's whole region, under {grid_data_dir}/regions/<pilot>, and each run
    # clips its own from it; it is built again after grid_max_age_days (the
    # capacities are monthly), when its inputs change, or with grid_refresh.
    grid: bool = True
    grid_sources: Optional[Sequence[str]] = None
    grid_buffer_m: float = 15_000.0
    grid_data_dir: Optional[str] = None         # default: {wd}/grid_capacity
    grid_refresh: bool = False
    grid_max_age_days: int = 31
    # How each roof and parcel scenario's connection is precomputed (greenshadow.
    # grid_connection) - information beside the scenarios, never part of their
    # value: the method that picks the connection point; and whether the
    # parcels' best also claim capacity one after another ("sequential"),
    # each sees all of it ("independent"), or capacity limits nothing
    # ("unconstrained": the demand on each node, where new capacity would be
    # taken up).
    grid_assignment: str = "least_cost"
    grid_capacity_mode: str = "sequential"
    # The connection lines follow OSM's roads (greenshadow.grid_routes), and
    # in the sequential mode the plants connecting to one point share them;
    # False: straight lines times the catalogue's routing factor.
    grid_routes: bool = True

    # Visibility (greenshadow.visibility): the share of the land within each
    # of visibility_radii_m from which a structure on each parcel - and on a
    # visibility_spacing_m grid over the area - is seen by someone on the
    # ground, at the PV systems' heights (1-6 m) and the wind turbines'
    # (50-200 m); on a visibility_resolution_m grid of GLO-30, the run's DEM
    # and DSM and ESA WorldCover (kept in worldcover_dir).
    visibility: bool = True
    visibility_radii_m: Sequence[float] = (1000.0, 5000.0, 10000.0, 20000.0)
    visibility_resolution_m: float = 30.0
    visibility_spacing_m: float = 100.0
    worldcover_dir: Optional[str] = None        # default: {wd}/worldcover
    # Wind (greenshadow.wind): the Global Wind Atlas' indicators (kept per
    # country in gwa_dir) on every parcel, and the catalogue's reference
    # turbine placed over the area and valued at wind_price_eur_mwh (None:
    # the PV's fixed price) - reported beside the PV, never part of it.
    wind: bool = True
    gwa_dir: Optional[str] = None               # default: {wd}/global_wind_atlas
    wind_price_eur_mwh: Optional[float] = None

    # Electricity prices (greenshadow.prices). By default every scenario sells
    # at economics.electricity_price_eur_mwh. With economics.price_mode=
    # "capture" each parcel scenario is valued at what its own hourly output
    # captures of the day-ahead prices of the analysed year: read from
    # price_csv (an export of the ENTSO-E platform's day-ahead prices, or
    # several) or downloaded for price_zone (a key of prices.BIDDING_ZONES;
    # None takes the region's) with the token in ENTSOE_API_KEY, and kept in
    # price_data_dir.
    price_zone: Optional[str] = None
    price_csv: Optional[Any] = None
    price_data_dir: Optional[str] = None        # default: {wd}/prices

    # Caching: every product on disk is reused unless one of these says not to.
    # The digital models, the sky view factors and the hillshades (and the
    # irradiation rasters made of them) are rebuilt with
    # recalculate_digital_models.
    recalculate_digital_models: bool = False
    # Rebuild the irradiation rasters from the existing hillshades. The
    # hillshades depend only on the terrain and the sun, the energy rasters on
    # the weather as well, so a change in how the weather is read needs only
    # this. A GHI other than the one they were made of (weather_signature.json
    # next to them: the weather stations' calibration) rebuilds them too.
    recalculate_solar_exposure: bool = False
    cleanup_xml: bool = True
    # A QGIS project of the run, {out_dir}/{name}.qgz (greenshadow.qgis_project);
    # skipped with a warning when no Python with PyQGIS is found.
    qgis_project: bool = True

    def __post_init__(self):
        if self.year is None and not self.days:
            raise ValueError("Give a year, days, or both to analyse")
        if isinstance(self.days, dt.date):
            self.days = [self.days]
        self.days = list(self.days)
        if self.results_dir is None:
            self.results_dir = os.path.join(self.wd, "results")
        if self.weather_data_dir is None:
            self.weather_data_dir = os.path.join(self.wd, "weather")
        if self.weather_grid_dir is None:
            self.weather_grid_dir = os.path.join(self.weather_data_dir, "era5land_grid")
        if self.glo30_dir is None:
            self.glo30_dir = os.path.join(self.wd, "copernicus_dem")
        if self.grid_data_dir is None:
            self.grid_data_dir = os.path.join(self.wd, "grid_capacity")
        if self.price_data_dir is None:
            self.price_data_dir = os.path.join(self.wd, "prices")
        if self.worldcover_dir is None:
            self.worldcover_dir = os.path.join(self.wd, "worldcover")
        if self.gwa_dir is None:
            self.gwa_dir = os.path.join(self.wd, "global_wind_atlas")

    @property
    def simulated_year(self) -> int:
        return self.year if self.year is not None else self.days[0].year


@dataclass
class TerrainModels:
    """
    The rasters a pipeline's terrain stage produces.

    Only ``dsm`` and ``dem`` are required. ``dsm_no_vegetation`` is the surface
    with the trees taken out - what a PV field built on a parcel would see once
    the parcel is cleared; when it is None the DSM has no vegetation to remove
    and is used in its place. The class rasters carry the LiDAR classification.
    """
    dsm: str
    dem: str
    dsm_class: Optional[str] = None
    dsm_slope: Optional[str] = None
    dsm_aspect: Optional[str] = None
    dsm_no_vegetation: Optional[str] = None
    dsm_no_vegetation_class: Optional[str] = None
    dsm_no_vegetation_slope: Optional[str] = None
    dsm_no_vegetation_aspect: Optional[str] = None
    dem_slope: Optional[str] = None
    dem_aspect: Optional[str] = None
    svf: Optional[str] = None
    svf_no_vegetation: Optional[str] = None

    @property
    def has_vegetation(self) -> bool:
        """Whether there is a separate surface without vegetation."""
        return self.dsm_no_vegetation is not None and self.dsm_no_vegetation != self.dsm

    @property
    def bare_dsm(self) -> str:
        return self.dsm_no_vegetation if self.has_vegetation else self.dsm

    @property
    def bare_svf(self) -> Optional[str]:
        return self.svf_no_vegetation if self.has_vegetation else self.svf


@dataclass
class RoofPlanes:
    """Roof facets to lay PV on, and the DSM their heights are read from."""
    planes: Any                 # GeoDataFrame from detect_roof_planes(_tiled)
    dsm_path: str
    # Filled by the roof obstacle stage (roof_obstacles.gpkg).
    obstacles: Any = None       # fused obstacles, all sources
    usable: Any = None          # usable area per plane, what the PV planner packs
    qc: Any = None              # per-plane fit quality, needs_review
    coreg: Any = None           # orthophoto shift per roof (coreg_log), with imagery


@dataclass
class RoofLidar:
    """The LiDAR the roof obstacles are read from: LAZ files and the classes kept."""
    paths: Sequence[str]
    # ASPRS unclassified and building; a region adds its own codes for
    # rooftop structures.
    classes: Sequence[int] = (1, 6)


@dataclass
class PipelineResult:
    """Everything a run produced. Paths are on disk; frames are in memory."""
    name: str
    out_dir: str
    aoi: Any = None
    terrain: Optional[TerrainModels] = None
    weather: Any = None
    # The monthly GHI factors of the weather stations the weather was
    # calibrated with (weather.station_ghi_factors); empty: not calibrated.
    ghi_factors: Any = None
    parcels: Any = None
    crop_row_lines: Any = None
    crop_row_parcels: Any = None
    roofs: Optional[RoofPlanes] = None
    canopy: Any = None
    # {date: {"hillshades": dir, "hillshades_no_vegetation": dir,
    #         "hillshades_elevated": dir, "daily_solar_energy": path}}
    daily: Dict[dt.date, Dict[str, str]] = field(default_factory=dict)
    # {mode: path} of the annual irradiation rasters, with vegetation, and
    # the same without it
    annual: Dict[str, str] = field(default_factory=dict)
    annual_no_vegetation: Dict[str, str] = field(default_factory=dict)
    roof_pv_modules: Any = None
    roof_pv_summary: Any = None
    parcel_pv_scenarios: Any = None
    parcel_pv_best: Any = None
    parcel_pv_tables: Any = None
    grid: Any = None            # grid_data.GridData, written under {out_dir}/grid
    visibility: Any = None      # per parcel, visibility.parcel_visibility
    wind_turbines: Any = None   # the turbines placed, wind.wind_scenarios
    parcel_wind: Any = None     # per parcel, wind.wind_scenarios


class SolarPipeline:
    """
    Base class of the solar pipelines; see the module docstring for the hooks.

    ``run()`` executes every stage and returns a ``PipelineResult``. Every
    product lands under ``out_dir`` (``{results_dir}/{country}/{name}``) and is
    reused on the next run, so a run that stops part-way resumes where it
    stopped.

    ``country`` names the folder of the region's runs, in English;
    ``country_code`` is its ISO 3166 code (the Global Wind Atlas' country).
    ``price_zone`` is the region's day-ahead bidding zone
    (``prices.BIDDING_ZONES``), unless the config names one.
    """

    country: Optional[str] = None
    country_code: Optional[str] = None
    price_zone: Optional[str] = None

    def __init__(self, name: str, config: PipelineConfig):
        self._name = name
        self.config = config

    # ------------------------------------------------------------------ hooks

    @property
    def name(self) -> str:
        return self._name

    @property
    def out_dir(self) -> str:
        parts = (self.config.results_dir, self.country, self.name)
        return os.path.join(*filter(None, parts))

    def path(self, *parts) -> str:
        """A path under ``out_dir``."""
        return os.path.join(self.out_dir, *parts)

    def area(self):
        """The area of interest, a shapely geometry in EPSG:4326."""
        raise NotImplementedError

    def build_terrain(self, aoi) -> TerrainModels:
        """Build (or reuse) the DSM, DEM and their derivatives over the AOI."""
        raise NotImplementedError

    def load_parcels(self, aoi):
        """Parcels for PV fields and agrivoltaics, or None."""
        return None

    def osm_extract(self):
        """
        ``(geofabrik_slug, osm_dir)``: the OSM extract of the region and
        where hypercadaster_ES keeps it (``<osm_dir>/pbf/``), for the roads
        the connection lines follow; None when unknown. By default the
        region's (``grid_sources.yaml``) and ``config.osm_dir``.
        """
        from .. import grid_data as gd

        region = getattr(self, "_grid_region", None)
        osm_dir = getattr(self.config, "osm_dir", None)
        if region is None or osm_dir is None:
            return None
        try:
            slug = gd.region_definition(region["pilot"]).get("geofabrik")
        except KeyError:
            return None
        return (slug, osm_dir) if slug else None

    def qgis_groups(self):
        """
        Layer groups of the region for the QGIS project, beyond the run's own
        files (``qgis_project.project_manifest``): ``[{"name", "layers"}]``,
        each layer a ``qgis_project._vector`` spec or one with a ``frame``.
        """
        return []

    def detect_roofs(self, aoi, terrain: TerrainModels) -> Optional[RoofPlanes]:
        """Roof facets for rooftop PV, or None."""
        return None

    def building_uses(self, planes):
        """
        The use of the building under each roof - ``{building id: use}``, the
        Spanish cadastre's codes (``"1_residential"``, ``"2_agriculture"`` ...)
        or the classes of ``rooftop_economics.use_class`` - or None. It
        decides the roof cover, the modules and the labour of the rooftop
        costs; without it pitched roofs are tiled.
        """
        return None

    def roof_lidar(self, aoi) -> Optional[RoofLidar]:
        """
        The LAZ files over the roofs, for the roof obstacles; None finds them
        in the DSM alone (``ObstacleConfig.raster_mode``).
        """
        return None

    def load_orthophoto(self, aoi, planes):
        """
        The orthophoto over the roof ``planes``
        (``greenshadow.orthophoto.Orthophoto``), read when
        ``ObstacleConfig.imagery`` is set; None: no imagery for this region.
        ``local_orthophoto`` wraps any GeoTIFF / VRT at hand.
        """
        return None

    def acquisition_date(self, aoi) -> Optional[dt.date]:
        """When the terrain was surveyed; None leaves the canopy as surveyed."""
        return None

    def svf_options(self, class_path: Optional[str]) -> Dict[str, Any]:
        """Extra arguments for ``calculate_sky_view_factor``."""
        return {}

    def load_weather(self, aoi):
        """
        Hourly weather of the analysed years at the AOI, as
        ``generate_azimuth_altitude_pairs_by_*`` read it (GHI, DHI, DNI ...).

        ERA5-Land at the centroid, plus ERA5's own all-sky direct radiation
        (fdir) and cloud cover (tcc) for the same hours, so the beam/sky split
        can come from the reanalysis' clouds instead of a model. ERA5 is
        global, so a region overrides this only to use another source.
        """
        from ..weather import load_ERA5Land_with_direct_radiation

        cfg = self.config
        years = set(day.year for day in cfg.days)
        if cfg.year is not None:
            years.add(cfg.year)
        lat, lon = aoi.centroid.y, aoi.centroid.x
        with indent("Loading ERA5-Land data, with ERA5 direct radiation"):
            weather = load_ERA5Land_with_direct_radiation(
                data_dir=cfg.weather_data_dir,
                lat_range=[lat, lat],
                lon_range=[lon, lon],
                ym_range=[dt.datetime(min(years), 1, 1), dt.datetime(max(years), 12, 31)],
                update=False,
                use_point_location=True,
                tz_local=cfg.tz_local,
                mode="instantaneous",
            )
        success(f"Loaded weather data: {len(weather)} records")
        return weather

    def weather_stations(self, aoi):
        """
        The weather stations the weather is aligned to
        (``hypercadaster_ES.station_correction.StationObservations``: their
        daily extremes and means of the analysed years), or None: no station
        correction, and no GHI calibration. Only where a network's
        observations are known to be read reliably - Catalonia's XEMA.
        """
        return None

    def weather_coast(self, aoi):
        """
        What the sea correction of the weather finds the coast from, as
        keyword arguments of ``weather.corrected_point_weather``:
        ``{"census_dir": ...}`` (Spain's census tracts) or ``{"land": ...}``
        (any land polygons); ``{}``: an inland region, no sea correction.
        """
        return {}

    def load_grid(self, aoi):
        """
        The electricity grid around the AOI (``greenshadow.grid_data.GridData``:
        nodes with their published capacity, lines), or None: no grid data for
        this region.
        """
        return None

    def load_prices(self):
        """
        Hourly day-ahead prices (``pd.Series``, EUR/MWh, UTC) of the
        analysed year: ``config.price_csv``, or the ENTSO-E prices of
        ``config.price_zone`` (else the region's ``price_zone``). None when
        there is neither.
        """
        from ..prices import load_prices
        cfg = self.config
        zone = cfg.price_zone or self.price_zone
        if not cfg.price_csv and zone is None:
            return None
        return load_prices(zone=zone, years=[cfg.simulated_year], csv=cfg.price_csv,
                           cache_dir=cfg.price_data_dir)

    def _prices(self):
        """The prices, when the economics ask for them; a failure only warns."""
        if self.config.economics.price_mode != "capture":
            return None
        try:
            prices = self.load_prices()
        except Exception as e:
            error(f"Could not load the electricity prices: {e}")
            warning("Valuing every scenario at the fixed price")
            return None
        if prices is None:
            warning("No electricity prices for this region: valuing every scenario "
                    "at the fixed price")
        else:
            success(f"Loaded {len(prices)} hourly prices, mean "
                    f"{prices.mean():.1f} EUR/MWh")
        return prices

    # ------------------------------------------------------------------ run

    def run(self) -> PipelineResult:
        cfg = self.config
        with section_context(f"Processing {self.name}"):
            aoi = self.area()
            os.makedirs(self.out_dir, exist_ok=True)
            result = PipelineResult(name=self.name, out_dir=self.out_dir, aoi=aoi)
            centroid = aoi.centroid
            info(f"Centroid: {centroid.y:.3f}, {centroid.x:.3f}")

            result.weather = self._load_weather(aoi)

            if cfg.parcels:
                with section_context("Get rural parcels", level=2):
                    result.parcels = self.load_parcels(aoi)

            if cfg.grid:
                with section_context("Grid data", level=2):
                    result.grid = self._grid(aoi)

            with section_context("Generating Digital Models", level=2):
                terrain = self.build_terrain(aoi)
                self._sky_view_factors(terrain)
                result.terrain = terrain

                if result.parcels is not None and cfg.crop_rows and terrain.has_vegetation:
                    result.crop_row_lines, result.crop_row_parcels = self._crop_rows(
                        result.parcels, terrain)

                if cfg.roofs:
                    result.roofs = self.detect_roofs(aoi, terrain)
                    if result.roofs is not None and cfg.roof_obstacles is not None:
                        self._roof_obstacles(aoi, terrain, result.roofs)

            result.canopy = self._canopy(aoi, terrain)

            if result.parcels is not None and len(result.parcels):
                self._parcel_ids(result.parcels)
                if cfg.wind:
                    with section_context("Wind", level=2):
                        result.wind_turbines, result.parcel_wind = self._wind(
                            aoi, terrain, result)
                if cfg.visibility:
                    with section_context("Visibility", level=2):
                        result.visibility = self._visibility(aoi, terrain, result)

            if cfg.days:
                with section_context("Solar Shading Analysis", level=2):
                    for day in cfg.days:
                        result.daily[day] = self._daily(day, aoi, terrain, result)

            if cfg.year is not None:
                with section_context(f"Annual Solar Analysis ({cfg.year})", level=2):
                    self._annual(aoi, terrain, result)

            if cfg.cleanup_xml:
                self._cleanup()

            if cfg.qgis_project:
                with section_context("QGIS project", level=2):
                    self._qgis_project()

            success(f"Completed processing for {self.name}!")
        return result

    # ------------------------------------------------------------------ stages

    def _qgis_project(self):
        """``{out_dir}/{name}.qgz``; a failure never stops the run."""
        from ..qgis_project import write_qgis_project

        epsg = getattr(self.config, "epsg", None)
        try:
            write_qgis_project(self.out_dir, name=self.name,
                               crs=f"EPSG:{epsg}" if epsg else None,
                               extra_groups=self.qgis_groups())
        except Exception as exc:
            warning(f"No QGIS project: {exc}")

    def regional_grid(self, aoi, pilot, build, *, inputs=None, name=None):
        """
        The grid around ``aoi``, clipped from the grid of the pilot's whole
        region (``grid_data.regional_grid``), which ``build()`` builds when
        it is missing, stale or from other ``inputs``. For ``load_grid``.
        """
        from .. import grid_data as gd

        cfg = self.config
        inputs = {"buffer_m": cfg.grid_buffer_m, **(inputs or {})}
        grid = gd.regional_grid(pilot, build, grid_data_dir=cfg.grid_data_dir, inputs=inputs,
                                refresh=cfg.grid_refresh, max_age_days=cfg.grid_max_age_days,
                                name=name)
        area = gpd.GeoSeries([aoi], crs=4326).to_crs(grid.nodes.crs).iloc[0]
        region = name or gd.region_name(pilot)
        self._grid_region = {"pilot": pilot, "name": region,
                             "dir": os.fspath(gd.region_grid_dir(cfg.grid_data_dir, pilot))}
        info(f"Clipped from the grid of {region} "
             f"({gd.region_grid_dir(cfg.grid_data_dir, pilot)})")
        return gd.clip_grid(grid, area, cfg.grid_buffer_m,
                            note=f"Clipped from the grid of {region}, built whole and matched "
                                 f"once: {gd.region_grid_dir(cfg.grid_data_dir, pilot)}")

    def _grid(self, aoi):
        """The region's grid data, written under ``grid/``; None when it fails."""
        from ..grid_connection import GridConnector, voronoi_cells
        from ..grid_data import write_grid_data

        try:
            grid = self.load_grid(aoi)
        except Exception as exc:  # downloads: the rest of the run does not need it
            warning(f"No grid data: {exc}")
            return None
        if grid is None:
            info("No grid data for this region")
            return None
        write_grid_data(grid, self.path("grid"))
        if self.config.grid_routes:
            grid.roads = self._grid_roads(aoi, grid)
        region = getattr(self, "_grid_region", None)
        if region:
            # The whole region's grid, for the QGIS project (relative: the
            # working directory may move).
            with open(self.path("grid", "region.json"), "w") as f:
                json.dump({**region, "dir": os.path.relpath(region["dir"], self.path("grid"))},
                          f, indent=2)
        # What method="voronoi" assigns, for the map.
        area = gpd.GeoSeries([aoi], crs=4326).to_crs(grid.nodes.crs).iloc[0]
        cells = voronoi_cells(GridConnector(grid),
                              area=area.buffer(self.config.grid_buffer_m))
        if len(cells):
            cells.to_file(self.path("grid", "voronoi_cells.gpkg"), driver="GPKG",
                          layer="voronoi_cells")
        summary(grid.summary())
        if grid.quality is not None and grid.quality["mv_topology_incomplete"].all():
            warning("OSM's medium-voltage grid is incomplete in every municipality around")
        return grid

    def _grid_roads(self, aoi, grid):
        """
        The roads the connection lines follow, around the AOI as far as the
        grid (``grid_routes.load_osm_roads``), kept in ``grid/roads.parquet``;
        None when there is no OSM extract.
        """
        from ..grid_routes import load_osm_roads

        cache = self.path("grid", "roads.parquet")
        if os.path.exists(cache):
            return gpd.read_parquet(cache)
        extract = self.osm_extract()
        if extract is None:
            warning("No OSM extract for the roads: straight connection lines")
            return None
        crs = grid.nodes.crs
        area = gpd.GeoSeries([aoi], crs=4326).to_crs(crs).iloc[0]
        try:
            roads = load_osm_roads(*extract, area, crs=crs, buffer_m=self.config.grid_buffer_m)
        except Exception as exc:
            warning(f"No roads ({exc}): straight connection lines")
            return None
        roads.to_parquet(cache)
        info(f"Roads for the connection lines: {len(roads)} OSM ways, "
             f"{roads.geometry.length.sum() / 1000:,.0f} km")
        return roads

    @staticmethod
    def _parcel_ids(parcels):
        """``parcel_id`` on every parcel, as the parcel planner names them."""
        if "parcel_id" not in parcels:
            from ..rural_parcels import sigpac_parcel_id
            parcels["parcel_id"] = sigpac_parcel_id(parcels)

    def _wind(self, aoi, terrain: TerrainModels, result: PipelineResult):
        """
        The Global Wind Atlas over the area (``wind/gwa_*.tif``) and the
        reference turbines placed and valued over the parcels
        (``wind.wind_scenarios``), written to ``wind.gpkg``; ``(None, None)``
        when it fails.
        """
        from .. import wind as wd
        from ..overture import overture_buildings
        from ..pv_catalogue import load_catalogue

        cfg = self.config
        if self.country_code is None:
            warning("No country code for the Global Wind Atlas: no wind")
            return None, None
        parcels = result.parcels
        crs = parcels.crs
        area = gpd.GeoSeries([aoi], crs=4326).to_crs(crs).iloc[0]
        try:
            paths = wd.download_gwa(self.country_code, cfg.gwa_dir)
            paths = wd.clip_gwa(paths, area, crs, self.path("wind"))
            catalogue = load_catalogue()
            turbine = wd.Turbine.from_catalogue(catalogue)
            buildings = None
            try:
                buildings = overture_buildings(
                    shapely.buffer(area, turbine.setback_buildings_m),
                    self.path("wind"), crs=crs)
            except Exception as exc:
                warning(f"No buildings for the turbines' setback ({exc})")
            slope = self._sampler(terrain.dem_slope, crs, scale=np.degrees)
            turbines, per_parcel = wd.wind_scenarios(
                parcels, id_column="parcel_id", gwa_paths=paths, turbine=turbine,
                economics=cfg.economics, catalogue=catalogue, buildings=buildings,
                slope=slope, price_eur_mwh=cfg.wind_price_eur_mwh)
        except Exception as exc:
            warning(f"No wind ({exc})")
            return None, None
        self._write_wind(turbines, per_parcel, parcels)
        if len(turbines):
            paying = turbines[turbines.npv_eur > 0]
            info(f"{len(turbines)} turbines of {turbine.rated_kw / 1000:g} MW "
                 f"(hub {turbine.hub_m:g} m, rotor {turbine.rotor_m:g} m): "
                 f"{turbines.energy_mwh.sum() / 1000:,.1f} GWh/year, capacity factor "
                 f"{turbines.capacity_factor.mean():.2f}; {len(paying)} with a positive NPV "
                 f"at {turbines.price_eur_mwh.iloc[0]:g} EUR/MWh")
        else:
            info("No turbine fits: no eligible land far enough from the buildings")
        speed = per_parcel.get("wind_speed_100m")
        if speed is not None and speed.notna().any():
            info(f"Mean wind speed at 100 m over the parcels: {speed.mean():.1f} m/s "
                 f"({speed.min():.1f}-{speed.max():.1f})")
        return turbines, per_parcel

    def _write_wind(self, turbines, per_parcel, parcels):
        path = self.path("wind.gpkg")
        if os.path.exists(path):
            os.remove(path)
        if len(turbines):
            turbines.to_file(path, layer="wind_turbines", driver="GPKG")
        frame = parcels[["parcel_id", "geometry"]].merge(
            per_parcel, left_on="parcel_id", right_index=True, how="inner")
        gpd.GeoDataFrame(frame, geometry="geometry", crs=parcels.crs).to_file(
            path, layer="wind_parcels", driver="GPKG", mode="a" if len(turbines) else "w")

    @staticmethod
    def _sampler(raster, crs, scale=None):
        """``points -> values`` of ``raster`` at the cells the points fall in; or None."""
        if raster is None or not os.path.exists(raster):
            return None

        def sample(points):
            import rasterio

            points = np.asarray(points, dtype=float).reshape(-1, 2)
            out = np.full(len(points), np.nan)
            with rasterio.open(raster) as src:
                xy = gpd.GeoSeries(shapely.points(points), crs=crs).to_crs(src.crs)
                values = np.array([v[0] for v in src.sample(
                    zip(xy.x.to_numpy(), xy.y.to_numpy()))], dtype=float)
                if src.nodata is not None:
                    values[values == src.nodata] = np.nan
                out[:] = values
            return scale(out) if scale is not None else out
        return sample

    def _visibility(self, aoi, terrain: TerrainModels, result: PipelineResult):
        """
        Each parcel's visibility (``visibility.parcel_visibility``), written
        to ``visibility/parcel_visibility.gpkg``; the map over the area
        (``visibility/visible_share.tif``); and the turbines' own, added to
        ``wind.gpkg``. Only the parcels the planner can lay out are looked
        at. None when it fails.
        """
        from .. import visibility as vis

        cfg = self.config
        parcels = result.parcels
        crs = parcels.crs
        area = gpd.GeoSeries([aoi], crs=4326).to_crs(crs).iloc[0]
        heights = vis.PV_HEIGHTS_M + vis.WIND_HEIGHTS_M
        radii = tuple(sorted(cfg.visibility_radii_m))
        candidates = parcels[parcels.geometry.area >= 2000.0]
        if "pv_excluded" in candidates:
            candidates = candidates[~candidates["pv_excluded"].fillna(False).astype(bool)]
        try:
            grid = vis.build_visibility_grid(
                area, crs, radius_m=max(radii), glo30_dir=cfg.glo30_dir,
                worldcover_dir=cfg.worldcover_dir, resolution_m=cfg.visibility_resolution_m,
                dem=terrain.dem, dsm=terrain.dsm)
            table = vis.parcel_visibility(candidates, grid, id_column="parcel_id",
                                          heights=heights, radii_m=radii,
                                          spacing_m=cfg.visibility_spacing_m)
            vis.visibility_map(area, grid, self.path("visibility", "visible_share.tif"),
                               spacing_m=cfg.visibility_spacing_m, heights=heights,
                               radii_m=radii)
        except Exception as exc:
            warning(f"No visibility ({exc})")
            return None
        frame = candidates[["parcel_id", "geometry"]].merge(
            table, left_on="parcel_id", right_index=True, how="inner")
        gpd.GeoDataFrame(frame, geometry="geometry", crs=crs).to_file(
            self.path("visibility", "parcel_visibility.gpkg"), layer="parcel_visibility",
            driver="GPKG")
        pv = vis.column(3.0, min(radii[-1], 5000.0))
        if pv in table:
            info(f"{len(table)} parcels: a 3 m structure is seen from a median "
                 f"{table[pv].median():.1f} % of the land within "
                 f"{min(radii[-1], 5000.0) / 1000:g} km")
        turbines = result.wind_turbines
        if turbines is not None and len(turbines):
            share = vis.visible_share(grid, shapely.get_coordinates(turbines.geometry.values),
                                      vis.WIND_HEIGHTS_M, radii)
            for i, h in enumerate(vis.WIND_HEIGHTS_M):
                for j, r in enumerate(radii):
                    turbines[vis.column(h, r)] = share[:, i, j]
            self._write_wind(turbines, result.parcel_wind, parcels)
            tip = vis.column(200.0, radii[-1])
            info(f"The turbines' tips (200 m) are seen from a median "
                 f"{turbines[tip].median():.1f} % of the land within {radii[-1] / 1000:g} km")
        return table

    def _load_weather(self, aoi):
        if not self.config.include_weather:
            return None
        with section_context("Loading Weather Data", level=2):
            try:
                weather = self.load_weather(aoi)
            except Exception as e:
                error(f"Could not load weather data: {e}")
                warning("Continuing without weather analysis")
                return None
            if weather is not None and self.config.weather_corrections:
                weather = self._calibrate_ghi(aoi, weather)
            return weather

    # ------------------------------------------------------- weather corrections

    def _weather_years(self):
        cfg = self.config
        years = {day.year for day in cfg.days}
        if cfg.year is not None:
            years.add(cfg.year)
        return sorted(years)

    def _weather_dem(self, aoi):
        """The GLO-30 tiles around the AOI, as hypercadaster_ES reads heights from."""
        if getattr(self, "_weather_dem_dir", None) is None:
            from ..weather import glo30_dem_dir
            self._weather_dem_dir = glo30_dem_dir(
                aoi.bounds, self.config.glo30_dir,
                os.path.join(self.config.weather_data_dir, "dem_glo30"))
        return self._weather_dem_dir

    def _stations(self, aoi):
        if not hasattr(self, "_station_observations"):
            self._station_observations = self.weather_stations(aoi)
        return self._station_observations

    def _calibrate_ghi(self, aoi, weather):
        """
        The weather with its GHI brought to the weather stations'
        pyranometers by month (``weather.station_ghi_factors``), where the
        region has stations; as it is elsewhere, or when that fails.
        """
        from ..weather import calibrate_ghi, station_ghi_factors

        cfg = self.config
        self._ghi_factors = pd.Series(dtype=float)
        try:
            stations = self._stations(aoi)
            if stations is None:
                return weather
            with indent("Calibrating the GHI with the weather stations' pyranometers"):
                factors = station_ghi_factors(
                    cfg.weather_grid_dir, aoi.centroid.y, aoi.centroid.x,
                    self._weather_years(), stations=stations, dem_dir=self._weather_dem(aoi),
                    tz_local=cfg.tz_local)
                if not len(factors):
                    warning("No pyranometer among the weather stations: GHI not calibrated")
                    return weather
                calibrated = calibrate_ghi(weather, factors)
                before = self._weather_pandas(weather)["GHI"].sum()
                after = self._weather_pandas(calibrated)["GHI"].sum()
                factors.rename("ghi_factor").to_csv(self.path("ghi_station_factors.csv"))
                for year, rows in factors.groupby(level="year"):
                    info(f"{year}: " + " ".join(f"{v:.2f}" for v in rows.to_numpy())
                         + " (January to December)")
                success(f"GHI calibrated: {100.0 * (after / before - 1.0):+.1f} % over the "
                        f"period; factors in ghi_station_factors.csv")
                self._ghi_factors = factors
                return calibrated
        except Exception as e:
            error(f"Could not calibrate the GHI with the weather stations: {e}")
            warning("Continuing with ERA5-Land's GHI")
            return weather

    def _elevations(self, frame, terrain):
        """The ground elevation (m) under each feature of ``frame``, from the DEM."""
        import rasterio

        with rasterio.open(terrain.dem) as src:
            points = frame.to_crs(src.crs).geometry.representative_point()
            values = np.array([v[0] for v in src.sample(zip(points.x, points.y))], dtype=float)
            if src.nodata is not None:
                values[values == src.nodata] = np.nan
        return values

    def _weather_bands(self, kind, result: PipelineResult):
        """
        The weather of each elevation band of the parcels or roofs
        (``kind``), corrected to its height, its distance from the sea and
        the weather stations (``weather.corrected_point_weather``), for
        ``site_factors.compute_banded_site_loss_factors``; their frame gets
        an ``elevation_m`` column. None when the weather is not corrected.
        """
        from ..weather import corrected_point_weather

        cfg = self.config
        if not cfg.weather_corrections or result.weather is None or result.terrain is None:
            return None
        frame = result.parcels if kind == "parcels" else result.roofs.planes
        if frame is None or not len(frame):
            return None
        try:
            with indent(f"Weather of the {kind} per elevation band"):
                elevation = self._elevations(frame, result.terrain)
                frame["elevation_m"] = elevation
                known = np.isfinite(elevation)
                if not known.any():
                    warning("No elevation under the features: one band at the centroid")
                    known[:] = True
                    elevation = np.full(len(frame), np.nan)
                points = frame.to_crs(4326).geometry.representative_point()
                band = np.floor(elevation / cfg.weather_band_m)
                groups = (pd.DataFrame({"band": band, "z": elevation, "lat": points.y.to_numpy(),
                                        "lon": points.x.to_numpy()})[known]
                          .groupby("band", dropna=False))
                rows = groups.agg(z=("z", "median"), lat=("lat", "median"),
                                  lon=("lon", "median"), n=("z", "size")).reset_index()
                weathers = corrected_point_weather(
                    cfg.weather_grid_dir, rows["lat"], rows["lon"], self._weather_years(),
                    elevations=None if rows["z"].isna().all() else rows["z"],
                    dem_dir=self._weather_dem(result.aoi), stations=self._stations(result.aoi),
                    tz_local=cfg.tz_local, **self.weather_coast(result.aoi))
                bands = [dict(elevation_m=float(r.z) if np.isfinite(r.z) else 0.0,
                              latitude_deg=float(r.lat), longitude_deg=float(r.lon),
                              share=float(r.n / known.sum()), weather=w)
                         for r, w in zip(rows.itertuples(), weathers)]
                for b in bands:
                    t = b["weather"]["airTemperature"]
                    info(f"{b['elevation_m']:6.0f} m: {b['share']:5.1%} of the {kind}, "
                         f"air {t.mean():.1f} C mean")
                success(f"{len(bands)} elevation band(s) of {cfg.weather_band_m:g} m")
                return bands
        except Exception as e:
            error(f"Could not correct the weather of the {kind}: {e}")
            warning("Their losses from ERA5-Land at the centroid")
            return None

    def _energy_overwrite(self, out_dir, result: PipelineResult):
        """
        Whether the irradiation rasters of ``out_dir`` are to be computed
        again: asked for, or made from another GHI than this run's (the
        weather stations' calibration changed it, or was added). The GHI the
        rasters are made of is kept in ``{out_dir}/weather_signature.json``.
        """
        cfg = self.config
        path = os.path.join(out_dir, "weather_signature.json")
        # New terrain, new hillshades: the irradiation follows them.
        stale = cfg.recalculate_solar_exposure or cfg.recalculate_digital_models
        if os.path.exists(path):
            with open(path) as fh:
                stale = stale or json.load(fh) != self._weather_signature(result)
        else:
            # Rasters made before the signature: from ERA5-Land's own GHI.
            stale = stale or bool(len(getattr(self, "_ghi_factors", ())))
        if stale and not (cfg.recalculate_solar_exposure or cfg.recalculate_digital_models):
            warning(f"The GHI changed since the irradiation in {out_dir} was computed: "
                    f"computing it again")
        return stale

    def _weather_signature(self, result: PipelineResult):
        weather = self._weather_pandas(result.weather)
        return {"ghi_wh_m2": round(float(weather["GHI"].sum()), 0),
                "decomposition": self.config.irradiance_decomposition}

    def _sign_energy(self, out_dir, result: PipelineResult):
        """Record the GHI the irradiation rasters of ``out_dir`` were made of."""
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "weather_signature.json"), "w") as fh:
            json.dump(self._weather_signature(result), fh)

    def _sky_view_factors(self, terrain: TerrainModels):
        cfg = self.config
        jobs = [("svf", terrain.dsm, terrain.dsm_class, "Sky View Factor")]
        # The sky a PV field on a cleared parcel would see: the trees come out
        # of the horizon too.
        if terrain.has_vegetation:
            jobs.append(("svf_no_vegetation", terrain.dsm_no_vegetation,
                         terrain.dsm_no_vegetation_class,
                         "Sky View Factor without vegetation"))
        for attr, dsm, class_path, label in jobs:
            out_path = getattr(terrain, attr) or self.path(f"{attr}.tif")
            setattr(terrain, attr, out_path)
            if os.path.exists(out_path) and not cfg.recalculate_digital_models:
                info(f"Using existing {label}: {out_path}")
                continue
            with indent(f"Calculating {label}"):
                calculate_sky_view_factor(
                    dsm_path=dsm,
                    out_path=out_path,
                    search_radius=cfg.svf_search_radius_m,
                    angular_resolution=cfg.svf_angular_resolution_deg,
                    cuda=None,  # GPU only if CUDA (driver + libNVVM) is usable
                    class_path=class_path,
                    **self.svf_options(class_path),
                )
                success(f"{label} calculated: {out_path}")

    def _roof_obstacles(self, aoi, terrain: TerrainModels, roofs: RoofPlanes):
        """
        Obstacles on the roof planes and the usable area left on each, into
        ``roofs`` and ``roof_obstacles.gpkg``.
        """
        cfg = self.config
        ocfg = cfg.roof_obstacles
        path = self.path("roof_obstacles.gpkg")

        if (os.path.exists(path) and not (ocfg.recalculate or cfg.recalculate_digital_models)
                # A file written without imagery (or without SAM 3) is not
                # reused once it is asked for.
                and (not ocfg.imagery or "coreg_log" in _layers(path))
                and (not ocfg.imagery
                     or _imagery_log_matches(_read_layer(path, "coreg_log", roofs.planes.crs),
                                             ocfg))
                # ... nor one without the terraces, nor one with the LiDAR
                # detector on when it is off now, or the other way round.
                and _obstacle_qc_matches(_read_layer(path, "planes_qc", roofs.planes.crs),
                                         ocfg)):
            roofs.obstacles = _read_layer(path, "obstacles", roofs.planes.crs)
            roofs.usable = _read_layer(path, "usable_area", roofs.planes.crs)
            roofs.qc = _read_layer(path, "planes_qc", roofs.planes.crs)
            if ocfg.imagery:
                roofs.coreg = _read_layer(path, "coreg_log", roofs.planes.crs)
            info(f"Using existing roof obstacles: {path}")
            if ocfg.debug_pngs or ocfg.debug_part_ids:
                ortho = self.load_orthophoto(aoi, roofs.planes) if ocfg.imagery else None
                self._roof_obstacle_pngs(roofs, ortho,
                                         _read_layer(path, "detections", roofs.planes.crs))
            return

        ortho = None
        with indent("Detecting roof obstacles"):
            detections = []
            if ocfg.lidar:
                with indent("LiDAR residuals"):
                    lidar = self.roof_lidar(aoi)
                    lidar_obstacles, qc = detect_lidar_obstacles(
                        roofs.planes,
                        lidar.paths if lidar is not None else None,
                        ocfg,
                        # The LiDAR DSM still holds the clutter the refined
                        # roof DSM smoothed away; it stands in where the
                        # returns are sparse.
                        dsm_path=terrain.bare_dsm,
                        lidar_classes=(ocfg.lidar_classes if ocfg.lidar_classes is not None
                                       else (lidar.classes if lidar is not None else None)),
                        progress=True,
                    )
                    detections.append(lidar_obstacles)
                    success(f"{len(lidar_obstacles)} obstacles; "
                            f"{int(qc.needs_review.sum())} of {len(qc)} planes need review")
            else:
                qc = planes_qc_without_lidar(roofs.planes)

            # The SVF the roof detector was tuned with (docs/roof_inference.md).
            if ocfg.svf and terrain.svf and os.path.exists(terrain.svf):
                with indent("Sky view factor"):
                    svf_obstacles = detect_svf_obstacles(roofs.planes, terrain.svf, ocfg,
                                                         progress=True)
                    detections.append(svf_obstacles)
                    success(f"{len(svf_obstacles)} obstacles")

            if ocfg.imagery:
                ortho, roofs.coreg = self._coregister_orthophoto(aoi, terrain, roofs)
                if roofs.coreg is not None:
                    self._orthophoto_sun(ortho, terrain, roofs)
                if ocfg.sam3 and roofs.coreg is not None:
                    sam3_obstacles = self._sam3_obstacles(ortho, terrain, roofs)
                    if sam3_obstacles is not None:
                        detections.append(sam3_obstacles)
                if ocfg.shadows and roofs.coreg is not None:
                    # What stands on the roofs, by its shadow: vent pipes and
                    # small chimneys neither the LiDAR nor SAM 3 has.
                    with indent("Shadows"):
                        shadows = detect_shadow_obstacles(roofs.planes, ortho, roofs.coreg,
                                                          terrain.dsm, ocfg, progress=True)
                        counts = shadows.groupby("part_id").size()
                        roofs.coreg["n_shadows"] = [
                            counts.get(p, 0) if use else None
                            for p, use in zip(roofs.coreg.part_id, roofs.coreg.use_imagery)]
                        detections.append(shadows)
                        success(f"{len(shadows)} obstacles on {shadows.part_id.nunique()} roofs")

            # Walkable terraces, balconies and patios: whole flat planes out.
            if ocfg.terraces:
                with indent("Terraces"):
                    terraces = detect_terraces(
                        roofs.planes, terrain.bare_dsm,
                        ortho if roofs.coreg is not None else None,
                        roofs.coreg, ocfg, progress=True)
                    detections.append(terraces)
                    qc = qc.merge(terraces.attrs["measures"], on=["part_id", "plane_id"],
                                  how="left")
                    qc["terrace"] = qc["terrace"].eq(True)
                    tiled = int((terraces.method == "tiled").sum())
                    success(f"{len(terraces)} planes, {terraces.area.sum():,.0f} m2 "
                            f"({tiled} tiled, {len(terraces) - tiled} enclosed)")

            obstacles, usable = fuse_obstacles(
                roofs.planes, detections, ocfg, planes_qc=qc,
                modules=cfg.roof_pv_options.get("modules"))
            write_obstacle_layers(
                path, obstacles=obstacles, usable_area=usable, planes_qc=qc,
                detections=(gpd.GeoDataFrame(pd.concat(detections, ignore_index=True),
                                             geometry="geometry", crs=roofs.planes.crs)
                            if detections else None),
                coreg_log=roofs.coreg)
            roofs.obstacles, roofs.usable, roofs.qc = obstacles, usable, qc
            roof_area = roofs.planes.area.sum() if "area" in roofs.planes else float("nan")
            success(f"{len(obstacles)} roof obstacles; usable area "
                    f"{usable.usable_area_m2.sum():,.0f} of {roof_area:,.0f} m2: {path}")
            if ocfg.debug_pngs or ocfg.debug_part_ids:
                self._roof_obstacle_pngs(roofs, ortho, _read_layer(path, "detections",
                                                                   roofs.planes.crs))

    def _roof_obstacle_pngs(self, roofs: RoofPlanes, ortho, detections):
        from ..roof_obstacles_validation import debug_part_ids, write_debug_pngs
        ocfg = self.config.roof_obstacles
        out_dir = self.path("roof_obstacles_debug")
        paths = write_debug_pngs(out_dir, debug_part_ids(roofs.planes, ocfg), roofs.planes,
                                 ortho=ortho, coreg_log=roofs.coreg, detections=detections,
                                 obstacles=roofs.obstacles, usable=roofs.usable, config=ocfg)
        info(f"{len(paths)} roof debug figures: {out_dir}")

    def _coregister_orthophoto(self, aoi, terrain: TerrainModels, roofs: RoofPlanes):
        # Where the orthophoto shows each roof relative to the LiDAR, so that
        # what is found on the image can be drawn back onto the planes.
        ocfg = self.config.roof_obstacles
        ortho = self.load_orthophoto(aoi, roofs.planes)
        if ortho is None:
            warning("Roof imagery asked for, but this pipeline has no orthophoto; "
                    "LiDAR and sky view factor only")
            return None, None
        with indent(f"Orthophoto co-registration ({ortho.name})"):
            lidar_date = self.acquisition_date(aoi)
            log = coregister_orthophoto(roofs.planes, ortho, terrain.bare_dsm, ocfg,
                                        lidar_date=lidar_date, progress=True)
            used = log[log.use_imagery]
            success(f"{len(used)} of {len(log)} roofs registered "
                    f"({int((log.status == 'ok').sum())} on their own edges, "
                    f"{int((log.status == 'consensus').sum())} by their neighbours); "
                    f"median shift {used.shift_m.median():.2f} m")
        return ortho, log

    def _orthophoto_sun(self, ortho, terrain: TerrainModels, roofs: RoofPlanes):
        # The sun the orthophoto was flown under, for its shadows: SAM 3's
        # cast-shadow test and the shadow detector. Into roofs.coreg.
        ocfg = self.config.roof_obstacles
        if not ((ocfg.sam3 and ocfg.sam3_extensive_max_cast_shadow is not None)
                or ocfg.shadows):
            return
        with indent("Orthophoto sun"):
            # Trees shade roofs too: the DSM with them.
            sun = orthophoto_suns(ortho, roofs.coreg, terrain.dsm, ocfg, progress=True) or {}
            for k, column in enumerate(("sun_azimuth", "sun_altitude", "sun_correlation")):
                roofs.coreg[column] = [sun.get(p, (np.nan,) * 3)[k] for p in roofs.coreg.part_id]
            suns = {(round(a), round(h)) for a, h, _ in sun.values()
                    if np.isfinite(a) and np.isfinite(h)}
            if suns:
                success(f"Azimuth / altitude: "
                        f"{', '.join(f'{a} / {h} deg' for a, h in sorted(suns))}")
            else:
                warning(f"Orthophoto {ortho.name}: its sun could not be told from its shadows "
                        "(set ObstacleConfig.sam3_sun); no cast-shadow test, no shadow obstacles")

    def _sam3_obstacles(self, ortho, terrain: TerrainModels, roofs: RoofPlanes):
        # SAM 3 on the registered orthophoto; its outputs are cached per
        # window in sam3_cache/, so a rerun with other filters is cheap.
        ocfg = self.config.roof_obstacles
        cache_dir = self.path("sam3_cache")
        with indent("SAM 3"):
            try:
                found = detect_sam3_obstacles(roofs.planes, ortho, roofs.coreg, ocfg,
                                              cache_dir=cache_dir,
                                              # Trees shade roofs too: the DSM with them.
                                              dsm_path=terrain.dsm, progress=True)
            except Sam3Unavailable as exc:
                warning(f"{exc}; no SAM 3 obstacles")
                return None
            windows = found.attrs.get("sam3_windows", 0)
            cached = windows - found.attrs.get("sam3_inferred", 0)
            if cached:
                info(f"Using existing SAM 3 outputs: {cached} of {windows} windows "
                     f"in {cache_dir}")
            counts = found.groupby("part_id").size()
            roofs.coreg["n_sam3"] = [
                counts.get(p, 0) if use else None
                for p, use in zip(roofs.coreg.part_id, roofs.coreg.use_imagery)]
            classes = ", ".join(f"{n} {c}" for c, n in found["class"].value_counts().items())
            success(f"{len(found)} obstacles on {found.part_id.nunique()} roofs"
                    f"{': ' + classes if classes else ''}")
            if "sun" in found.attrs:
                info(f"{found.attrs.get('sam3_cast_shadows', 0)} cast shadows taken for PV")
        return found

    def _crop_rows(self, parcels, terrain: TerrainModels):
        # How each rural parcel is planted. On a woody crop the canopy height
        # model is a comb, and its direction and pitch are the plantation
        # geometry any agrivoltaic row has to fit between. On wheat or lettuce
        # there is no canopy to read, so the parcel reports its working axis
        # instead - the way the field is already driven. The rows are a
        # function of the digital models, so they are recomputed exactly when
        # those are; otherwise the GeoPackage on disk is the answer.
        cfg = self.config
        crop_rows_path = self.path("crop_rows.gpkg")
        with indent("Detecting the crop rows"):
            if os.path.exists(crop_rows_path) and not cfg.recalculate_digital_models:
                info(f"Using existing crop rows: {crop_rows_path}")
            lines, row_parcels = detect_crop_rows(
                parcels,
                dsm_path=terrain.dsm,
                dsm_no_vegetation_path=terrain.dsm_no_vegetation,
                # Without the class raster a farm shed is a tree, and two
                # sheds are a row.
                dsm_class_path=terrain.dsm_class,
                dem_slope_path=terrain.dem_slope,
                dem_aspect_path=terrain.dem_aspect,
                output_path=crop_rows_path,
                update=cfg.recalculate_digital_models,
                progress=True,
            )
            planted = row_parcels[row_parcels.row_pattern == "rows"]
            success(f"Crop rows: {len(lines)} rows over {len(planted)} "
                    f"planted parcels of {len(row_parcels)}")
            for pattern, group in row_parcels.groupby("row_pattern"):
                info(f"  {pattern}: {len(group)} parcels")
            if len(planted):
                info(f"  median spacing {planted.row_spacing_m.median():.2f} m, "
                     f"canopy {planted.canopy_height_p50_m.median():.2f} m tall and "
                     f"{planted.canopy_width_m.median():.2f} m wide, "
                     f"alley {planted.alley_width_m.median():.2f} m")
                # A parcel can hold more than one plantation, each with its
                # own direction; the parcel's azimuth is the largest block's.
                mixed = planted[planted.n_blocks > 1]
                info(f"  {len(mixed)} planted parcels hold more than one direction"
                     + (f", up to {mixed.row_azimuth_spread_deg.max():.0f} degrees apart"
                        if len(mixed) else ""))
        return lines, row_parcels

    def _canopy(self, aoi, terrain: TerrainModels):
        cfg = self.config
        if not (cfg.semitransparent_vegetation and terrain.has_vegetation
                and terrain.dsm_class is not None):
            return None
        with section_context("Semi-transparent canopy", level=2):
            growth = NO_GROWTH
            surveyed = (self.acquisition_date(aoi)
                        if cfg.grow_vegetation_to_simulated_year else None)
            if surveyed is not None:
                growth = vegetation_growth(
                    surveyed,
                    cfg.simulated_year,
                    height_rate_m_per_year=cfg.vegetation_height_growth_m_per_year,
                    crown_rate_m_per_year=cfg.vegetation_crown_growth_m_per_year,
                )
                info(f"Surveyed {surveyed:%Y-%m-%d}, simulating {cfg.simulated_year}: "
                     f"{growth.years:+.1f} y -> {growth.height_gain_m:+.2f} m height, "
                     f"{growth.crown_gain_m:+.2f} m crown diameter")
            canopy = build_canopy_model_from_rasters(
                dsm_path=terrain.dsm,
                dem_path=terrain.dem,
                class_path=terrain.dsm_class,
                under_canopy_path=terrain.dsm_no_vegetation,
                growth=growth,
            )
            success(f"{canopy.trees['row'].size} tree crowns detected")
            return canopy

    def _weather_pandas(self, weather):
        if weather is None:
            return None
        return weather.to_pandas() if hasattr(weather, "to_pandas") else weather

    def _daily(self, day: dt.date, aoi, terrain: TerrainModels, result: PipelineResult):
        cfg = self.config
        canopy = result.canopy
        leaf_type = cfg.vegetation_leaf_type if canopy is not None else None
        day_dir = self.path(day.strftime("%Y%m%d"))
        products = {}

        with section_context(f"Processing {day}", level=1):
            with indent("Generating solar positions"):
                solar = generate_azimuth_altitude_pairs_by_date(
                    date=day,
                    lat=aoi.centroid.y,
                    lon=aoi.centroid.x,
                    tz_name=cfg.tz_local,
                    granularity=cfg.daily_granularity,
                    solar_degrees_discretization=cfg.daily_solar_step_deg,
                    only_daylight=True,
                    weather_df=self._weather_pandas(result.weather),
                    irradiance_decomposition=cfg.irradiance_decomposition,
                )
                success(f"Generated {len(solar['azimuth_altitude_pairs'])} solar positions")

            sets = [("hillshades", terrain.dsm, canopy, leaf_type,
                     "Generating hillshades with cast shadows")]
            if terrain.has_vegetation:
                sets.append(("hillshades_no_vegetation", terrain.dsm_no_vegetation, None, None,
                             "Generating hillshades with cast shadows in a scenario of no vegetation"))
            for key, dsm, set_canopy, set_leaf_type, label in sets:
                hillshade_dir = os.path.join(day_dir, key)
                with indent(label):
                    paths = generate_multiple_hillshades_gdal(
                        raster_dir=hillshade_dir,
                        dsm_path=dsm,
                        aoi=aoi,
                        azimuth_altitude=solar["azimuth_altitude_pairs"],
                        related_datetimes=solar["df"]["datetime_local"].tolist(),
                        include_datetime_info=False,
                        qgis_temporal=False,
                        canopy=set_canopy,
                        overwrite=cfg.recalculate_digital_models,
                    )
                    success(f"{len(paths)} hillshades")
                    if cfg.daily_videos:
                        out_mp4 = os.path.join(day_dir, f"{key}.mp4")
                        if not os.path.exists(out_mp4):
                            info("Generating the hillshades video...")
                        generate_daily_shadow_mp4(
                            solar_df=solar["df"],
                            hillshade_dir=hillshade_dir,
                            out_mp4=out_mp4,
                            fps=10,
                            duration_seconds=10,
                            zoom=4,
                            frame_size=(1920, 1088),
                            overwrite=False,
                            canopy_leaf_type=set_leaf_type,
                        )
                products[key] = hillshade_dir

            # Shadows at a height above the ground, e.g. the top of a crop or
            # a person; meaningless when the DSM is the bare ground itself.
            if cfg.elevated_height_m is not None and terrain.dem != terrain.dsm:
                h = cfg.elevated_height_m
                elevated_dir = os.path.join(day_dir, f"hillshades_dem{h}m")
                with indent(f"Applying height-based shadows at {h}m elevation"):
                    elevated = apply_height_shadow_to_hillshades(
                        hillshade_dir=products["hillshades"],
                        dem_path=terrain.dem,
                        dsm_path=terrain.dsm,
                        aoi=aoi,
                        out_dir=elevated_dir,
                        height_m=h,
                        pattern="*.tif",
                        recursive=True,
                    )
                    success(f"Elevation shadows on {len(elevated)} hillshades")
                    if cfg.daily_videos:
                        out_mp4 = os.path.join(day_dir, f"hillshades_dem{h}m.mp4")
                        if not os.path.exists(out_mp4):
                            info("Generating the hillshades video...")
                        generate_daily_shadow_mp4(
                            solar_df=solar["df"],
                            hillshade_dir=elevated_dir,
                            out_mp4=out_mp4,
                            fps=10,
                            duration_seconds=10,
                            zoom=3,
                            frame_size=(1920, 1088),
                        )
                products["hillshades_elevated"] = elevated_dir

            if result.weather is None:
                warning("No weather data: daily solar energy skipped")
                return products
            with indent("Computing daily solar energy exposure"):
                products["daily_solar_energy"] = compute_surface_solar_energy(
                    hillshade_dir=products["hillshades"],
                    solar_df=solar["df"],
                    svf_path=terrain.svf,
                    aoi=aoi,
                    out_path=os.path.join(day_dir, "daily_solar_energy.tif"),
                    canopy_leaf_type=leaf_type,
                    overwrite=self._energy_overwrite(day_dir, result),
                )
                self._sign_energy(day_dir, result)
        return products

    def _annual(self, aoi, terrain: TerrainModels, result: PipelineResult):
        cfg = self.config
        year_dir = self.path(str(cfg.year))
        canopy = result.canopy
        plan_parcels = result.parcels is not None

        with indent("Generating annual solar positions"):
            solar = generate_azimuth_altitude_pairs_by_year(
                year=cfg.year,
                lat=aoi.centroid.y,
                lon=aoi.centroid.x,
                tz_name=cfg.tz_local,
                granularity=cfg.annual_granularity,
                solar_degrees_discretization=cfg.annual_solar_step_deg,
                only_daylight=True,
                weather_df=self._weather_pandas(result.weather),
                irradiance_decomposition=cfg.irradiance_decomposition,
            )
            success(f"Generated {len(solar['azimuth_altitude_pairs'])} unique "
                    f"solar positions for the year")

        # Modes, read in one pass over each hillshade stack:
        #  - "total": Wh on the surface itself, the plane-of-array irradiation
        #    of a module mounted flush with an inclined roof;
        #  - "fourier_poa": orientation-free basis, for racks whose tilt does
        #    not match the surface underneath (flat roofs, PV fields);
        #  - "vertical_basis" / "tracking_basis": vertical bifacial fences and
        #    single- and dual-axis trackers, whose orientation the fixed basis
        #    cannot cost. They also write a *_sun.csv the parcel planner uses
        #    for the shading between rows.
        modes = ["total", "fourier_poa", "fourier_decomposition"]
        bare_modes = ["fourier_poa", "vertical_basis", "tracking_basis"] if plan_parcels else []
        if not terrain.has_vegetation:
            modes += [m for m in bare_modes if m not in modes]

        with indent("Generating annual hillshades"):
            paths = generate_multiple_hillshades_gdal(
                raster_dir=os.path.join(year_dir, "hillshades"),
                dsm_path=terrain.dsm,
                azimuth_altitude=solar["azimuth_altitude_pairs"],
                qgis_temporal=False,
                include_datetime_info=False,
                canopy=canopy,
                overwrite=cfg.recalculate_digital_models,
            )
            success(f"{len(paths)} annual hillshades")

        # The irradiation is the weather's: without it there is nothing to
        # weight the hillshades with.
        if result.weather is None:
            warning("No weather data: annual solar energy and PV layouts skipped")
            return

        energy_stale = self._energy_overwrite(year_dir, result)
        with indent("Creating annual average solar exposure"):
            result.annual = compute_surface_solar_energies(
                hillshade_dir=os.path.join(year_dir, "hillshades"),
                solar_df=solar["df"],
                aoi=aoi,
                svf_path=terrain.svf,
                modes=tuple(modes),
                out_path=os.path.join(year_dir, "annual_solar_exposure.tif"),
                canopy_leaf_type=cfg.vegetation_leaf_type if canopy is not None else None,
                overwrite=energy_stale,
            )
            success(f"Annual solar exposure: {', '.join(result.annual)}")
        if not (plan_parcels and terrain.has_vegetation):
            self._sign_energy(year_dir, result)

        if result.roofs is not None:
            self._roof_pv(aoi, result)

        if not plan_parcels:
            return

        # PV fields and agrivoltaics over the parcels. Building either one
        # clears what grows there today, so the irradiance comes from
        # hillshades of the DSM without vegetation; the parcel's current crop
        # enters as the margin the scenario gives up, not as shade.
        if terrain.has_vegetation:
            with indent("Annual hillshades without vegetation"):
                generate_multiple_hillshades_gdal(
                    raster_dir=os.path.join(year_dir, "hillshades_no_vegetation"),
                    dsm_path=terrain.dsm_no_vegetation,
                    azimuth_altitude=solar["azimuth_altitude_pairs"],
                    qgis_temporal=False,
                    include_datetime_info=False,
                    overwrite=cfg.recalculate_digital_models,
                )
                result.annual_no_vegetation = compute_surface_solar_energies(
                    hillshade_dir=os.path.join(year_dir, "hillshades_no_vegetation"),
                    solar_df=solar["df"],
                    aoi=aoi,
                    svf_path=terrain.svf_no_vegetation,
                    modes=tuple(bare_modes),
                    out_path=os.path.join(year_dir, "annual_solar_exposure_no_vegetation.tif"),
                    overwrite=energy_stale,
                )
                success(f"No-vegetation annual solar exposure: "
                        f"{', '.join(result.annual_no_vegetation)}")
                self._sign_energy(year_dir, result)
        else:
            result.annual_no_vegetation = {m: result.annual[m] for m in bare_modes}

        self._parcel_pv(aoi, result)

    def _loss_options(self, kind, result: PipelineResult):
        """
        What the PV planners need for the loss chain: the year's hourly
        weather, split as the solar tables split it, for the site factors -
        written to ``site_loss_factors_<kind>.csv`` - and, with
        ``weather_corrections``, the weather of each elevation band of the
        parcels or roofs (``_weather_bands``), which the temperature losses
        are worked out on instead.
        """
        cfg = self.config
        return dict(
            weather_df=self._weather_pandas(result.weather),
            weather_bands=self._weather_bands(kind, result),
            irradiance_decomposition=cfg.irradiance_decomposition,
            weather_years=[cfg.year] if cfg.year is not None else None,
            site_factors_path=self.path(f"site_loss_factors_{kind}.csv"),
        )

    def _roof_pv(self, aoi, result: PipelineResult):
        cfg = self.config
        with indent("Planning the PV strings"):
            options = dict(
                # Roof capacity, not a wiring design: no electrical grouping,
                # no shading filter, and - when the roof obstacle stage is
                # off - the array packed to 5 cm of the plane contour. With
                # it, its usable area and setbacks replace setback_m. The
                # mountings, and which faces take modules, are ICAEN's
                # criteria, the planner's defaults.
                string_size=None,
                min_poa_ratio=None,
                setback_m=0.05,
                phase_steps=5,
                output_path=self.path("pv_modules.gpkg"),
                output_summary_path=self.path("pv_building_summary.csv"),
                progress=True,
                **self._loss_options("roofs", result),
            )
            if result.roofs.usable is not None:
                # Setbacks and obstacles are already out of the usable area.
                options["buildable_areas"] = result.roofs.usable
            options.update(cfg.roof_pv_options)
            # The summary is written once its costs are in.
            summary_path = options.pop("output_summary_path")
            modules, pv_summary = plan_pv_strings_in_buildings(
                result.roofs.planes,
                poa_basis_path=result.annual["fourier_poa"],
                annual_energy_path=result.annual["total"],
                dsm_path=result.roofs.dsm_path,
                latitude_deg=aoi.centroid.y,
                **options,
            )
            # Capital and running costs and LCOE per building and scenario,
            # the roof cover and the rates from the building's use.
            pv_summary = value_rooftop_scenarios(
                modules, pv_summary,
                building_uses=self.building_uses(result.roofs.planes),
                economics=cfg.economics, grid=result.grid,
                grid_assignment=cfg.grid_assignment)
            if summary_path is not None:
                pv_summary.to_csv(summary_path, index=False)
            result.roof_pv_modules, result.roof_pv_summary = modules, pv_summary
            # One row per building and mounting scenario; "best" is the
            # per-plane optimum and the only one covering a whole roof.
            if len(pv_summary):
                best = pv_summary[pv_summary.scenario == "best"]
                success(f"Placed {(modules.scenario == 'best').sum()} modules "
                        f"({best.peak_kw.sum() / 1000:.2f} MWp, "
                        f"{best.energy_kwh.sum() / 1e6:.2f} GWh/year) "
                        f"over {len(best)} buildings")
                for scenario, rows in pv_summary.groupby("scenario"):
                    info(f"  {scenario}: {rows.n_modules.sum()} modules, "
                         f"{rows.energy_kwh.sum() / 1e6:.2f} GWh/year "
                         f"over {len(rows)} buildings")
            else:
                warning("No PV modules could be placed on the detected roofs")

    def _parcel_pv(self, aoi, result: PipelineResult):
        cfg = self.config
        bare = result.annual_no_vegetation
        with indent("Planning PV fields and agrivoltaics over the parcels"):
            # Every scenario in the catalogue - fixed, single- and dual-axis PV
            # fields, solar grazing, overhead, interspace, single-axis and
            # vertical bifacial agrivoltaics, each crop and pitch, rows N-S and
            # E-W - is laid out on every agricultural parcel and valued against
            # what the parcel earns today. Parcels already planted in rows also
            # get agrivoltaics built into that plantation; their alley tables
            # stand among the trees, so they are costed on the basis with
            # vegetation. Override through config.parcel_pv_options.
            options = dict(
                crop_rows=result.crop_row_lines,
                vegetated_basis_path=result.annual["fourier_poa"],
                vertical_basis_path=bare["vertical_basis"],
                tracking_basis_path=bare["tracking_basis"],
                economics=cfg.economics,
                criterion=cfg.criterion,
                grid=result.grid,
                grid_assignment=cfg.grid_assignment,
                grid_capacity_mode=cfg.grid_capacity_mode,
                latitude_deg=aoi.centroid.y,
                crop_assignment=cfg.crop_assignment,
                output_path=self.path("parcel_pv.gpkg"),
                output_summary_path=self.path("parcel_pv_scenarios.csv"),
                output_matrix_path=self.path("parcel_pv_crop_system_matrix.csv"),
                progress=True,
                prices=self._prices(),
                visibility=result.visibility,
                **self._loss_options("parcels", result),
            )
            options.update(cfg.parcel_pv_options)
            scenarios, best, tables = plan_parcel_pv_scenarios(
                result.parcels, poa_basis_path=bare["fourier_poa"], **options)
            result.parcel_pv_scenarios = scenarios
            result.parcel_pv_best = best
            result.parcel_pv_tables = tables
            if len(best):
                viable = best[best.best_viable]
                success(f"{len(scenarios)} scenarios over {len(best)} parcels; "
                        f"{len(viable)} parcels have a scenario with positive NPV")
                for kind, group in viable.groupby("best_kind"):
                    info(f"  best is {kind}: {len(group)} parcels, "
                         f"{group.best_peak_kwp.sum() / 1000:.1f} MWp, "
                         f"{group.best_energy_mwh.sum() / 1000:.1f} GWh/year")
                if tables is not None and len(tables):
                    info(f"  {tables.scenario.nunique()} scenario layers, "
                         f"{(tables.scenario == 'best').sum()} tables in ppv_best")
                if "best_compliant_scenario" in best:
                    compliant = best[best.best_compliant_npv_eur > 0]
                    info(f"  keeping the farm (pessimistic production >= 60 %): "
                         f"{best.best_compliant_scenario.notna().sum()} parcels have a "
                         f"feasible scenario, {len(compliant)} with positive NPV "
                         f"({compliant.best_compliant_peak_kwp.sum() / 1000:.1f} MWp)")
                if "seq_connected_kw" in best:
                    info(f"  grid: the parcels' best ask "
                         f"{best.seq_grid_requested_kw.sum() / 1000:.1f} MW; claiming "
                         f"capacity in turn, {best.seq_connected_kw.sum() / 1000:.1f} MW fits")
                demand = best.attrs.get("connection_demand")
                if demand is not None and len(demand) and demand.unmet_mw.sum() > 0:
                    top = demand.iloc[0]
                    info(f"  grid: {demand.unmet_mw.sum():.1f} MW asked beyond the "
                         f"published room, most at {top['name']} ({top.unmet_mw:.1f} MW)")
            else:
                warning("No parcel could be laid out")

    def _cleanup(self):
        with indent("Removing temporary XML files"):
            deleted, errors = delete_matching_files(
                self.out_dir, "*.xml", mode="glob", dry_run=False)
            if deleted:
                success(f"Cleaned up {len(deleted)} temporary files")
            if errors:
                error(f"Errors during cleanup: {len(errors)}")


def _layers(path):
    """The layer names of a GeoPackage."""
    import pyogrio
    return set(pyogrio.list_layers(path)[:, 0])


def _imagery_log_matches(coreg, ocfg) -> bool:
    """Whether a stored coreg_log had what ocfg asks of the imagery: SAM 3,
    its cast-shadow test (the orthophoto's sun), the shadow detector."""
    columns = set(coreg.columns)
    if ocfg.sam3 and "n_sam3" not in columns:
        return False
    if ocfg.shadows and "n_shadows" not in columns:
        return False
    wants_sun = ocfg.shadows or (ocfg.sam3 and ocfg.sam3_extensive_max_cast_shadow is not None)
    return not wants_sun or "sun_azimuth" in columns


def _obstacle_qc_matches(qc, ocfg) -> bool:
    """Whether a stored planes_qc was made with ocfg's terraces and LiDAR switches."""
    if ocfg.terraces and "terrace" not in qc.columns:
        return False
    if "fit" not in qc.columns or qc.empty:
        return False
    return bool(ocfg.lidar) == bool((qc["fit"] != "off").any())


def _read_layer(path, layer, crs):
    """A layer of a GeoPackage, or an empty frame when it was never written."""
    if layer not in _layers(path):
        return gpd.GeoDataFrame(geometry=[], crs=crs)
    return gpd.read_file(path, layer=layer)


def run_pipelines(pipelines: Sequence[SolarPipeline]) -> Dict[str, PipelineResult]:
    """Run several pipelines one after the other and print a closing summary."""
    results = {}
    for pipeline in pipelines:
        results[pipeline.name] = pipeline.run()
    if pipelines:
        cfg = pipelines[0].config
        section("Analysis Complete")
        with indent():
            summary({
                "Areas processed": f"{len(results)} ({', '.join(results)})",
                "Output directory": cfg.wd,
                "Daily analysis": (f"✓ ({', '.join(d.strftime('%Y-%m-%d') for d in cfg.days)})"
                                   if cfg.days else "✗"),
                "Yearly analysis": f"✓ ({cfg.year})" if cfg.year is not None else "✗",
            })
    return results
