# -*- coding: utf-8 -*-
"""
greenshadow: Environmental shading analysis using LiDAR data

A Python library for analyzing environmental shading in rural and urban areas using
high-resolution LiDAR data and custom hillshade algorithms.

For detailed usage examples, see the README.md and example/get_solar_energy_from_municipality.py;
the whole chain runs in one call through greenshadow.pipelines.
"""

__version__ = "1.4.0"
__author__ = "Jose Manuel Broto, Gerard Mor"
__email__ = "jmbroto@cimne.upc.edu, gmor@cimne.upc.edu"

# Import main modules
# utils first: it calls gdal.UseExceptions() at import time, which must happen
# before any other module issues its first GDAL call (otherwise GDAL emits a
# FutureWarning about exception handling not being configured).
from . import utils
from . import lidar
from . import dsm_dem_estimation
from . import shader
from . import rural_parcels
from . import buildings_infer
from . import roofs_3d
from . import dimensionate
from . import roof_obstacles
from . import orthophoto
from . import roof_obstacles_validation
from . import crop_rows
from . import parcel_pv
from . import pv_catalogue
from . import site_factors
from . import rooftop_economics
from . import grid_data
from . import grid_connection
from . import crop_light
from . import parcel_sources
from . import pipelines

# Import commonly used functions for convenience
from .lidar import (
    icgc_tiles_from_geojson,
    icgc_download_from_geojson,
    list_available_tiles,
    get_tile_info,
    icgc_lidar_metadata,
    icgc_lidar_acquisition_date
)

from .dsm_dem_estimation import (
    build_digital_model_from_lidar_tiled
)

from .shader import (
    calculate_sky_view_factor,
    generate_multiple_hillshades_gdal,
    generate_azimuth_altitude_pairs_by_date,
    generate_azimuth_altitude_pairs_by_year,
    apply_height_shadow_to_hillshades,
    compute_surface_solar_energy,
    compute_surface_solar_energies,
    delete_matching_files,
    generate_daily_shadow_mp4,
    pv_potential_from_fourier_raster,
    reconstruct_poa_from_basis,
    reconstruct_vertical_poa,
    reconstruct_tracking_poa,
    read_sun_table,
    build_canopy_model,
    build_canopy_model_from_rasters,
    detect_tree_crowns,
    vegetation_growth,
    vegetation_extinction,
    apply_canopy_transmittance,
    CanopyModel,
    VegetationGrowth,
    NO_GROWTH
)

from .utils import (
    force_raster_value_based_on_geometries
)

from .crop_rows import (
    detect_crop_rows
)
from .parcel_pv import (
    plan_parcel_pv_scenarios,
    crop_system_matrix,
    project_cashflows,
    MountingSystem,
    CropProfile,
    Economics,
    DEFAULT_SYSTEMS,
    DEFAULT_CROPS,
    SIGPAC_USE_MARGIN_EUR_HA,
    SIGPAC_USE_SHADE_RESPONSE
)
from .pv_catalogue import (
    load_catalogue,
    Catalogue,
    Range,
    ModuleTech,
    ModuleFormat,
    estimate_capex,
    estimate_opex,
    describe_catalogue
)
from .rooftop_economics import (
    value_rooftop_scenarios,
    RooftopSystem,
    ROOFTOP_SYSTEMS
)
from .grid_data import (
    GridData,
    build_grid_data,
    load_subregion_power,
    read_capacity_csv,
    fetch_cnmc_capacity,
    match_capacity_to_osm
)
from .crop_light import (
    CropCatalogue,
    load_crop_catalogue,
    ground_light,
    hourly_sun,
    compliance_flags
)
from .parcel_sources import (
    PARCEL_COLUMNS,
    SigpacAdapter,
    FiboaAdapter,
    PortugalAdapter,
    agricultural_parcels,
    hcat_crop
)
from .grid_connection import (
    GridConnector,
    grid_level,
    connection_cost,
    allocate_sequential,
    voronoi_cells,
    screen_parcels
)
from .site_factors import (
    LossModel,
    compute_site_loss_factors,
    loss_chain,
    cable_loss,
    size_cable
)
from .prices import (
    BIDDING_ZONES,
    capture_price,
    download_entsoe_prices,
    load_prices,
    read_price_csv
)

from .pipelines import (
    run_catalonia_municipalities,
    CataloniaConfig,
    CataloniaMunicipalityPipeline
)

from .rural_parcels import (
    load_spanish_sigpac_parcels,
    load_spanish_declared_crops,
    attach_declared_crops,
    sigpac_parcel_id,
    load_spanish_preserved_regions,
    tag_parcels_with_preserved_areas,
    harmonize_sigpac_fields,
    filter_agricultural_parcels,
    SIGPAC_AGRICULTURAL_USES,
    SIGPAC_NON_AGRICULTURAL_USES,
)

from .buildings_infer import (
    detect_roof_planes,
    detect_roof_planes_tiled,
    filter_roof_planes_by_aoi,
    regularize_roof_planes
)

from .roofs_3d import (
    roof_planes_3d
)

from .dimensionate import (
    plan_pv_strings_in_buildings,
    write_scenario_layers,
    PVModuleSpec,
    DEFAULT_MODULES,
    solar_min_altitude
)

from .roof_obstacles import (
    ObstacleConfig,
    Sam3Unavailable,
    coregister_orthophoto,
    detect_lidar_obstacles,
    detect_sam3_obstacles,
    detect_shadow_obstacles,
    detect_svf_obstacles,
    detect_terraces,
    estimate_orthophoto_sun,
    fuse_obstacles,
    orthophoto_suns,
    planes_qc_without_lidar,
    sam3_segmenter,
    write_obstacle_layers
)

from .roof_obstacles_validation import (
    obstacle_metrics,
    plot_roof_obstacles,
    pv_yield_by_variant,
    sample_roofs_for_labelling,
    validate_obstacles,
    write_debug_pngs,
    write_labelling_template
)

from .orthophoto import (
    Orthophoto,
    icgc_orthophoto,
    local_orthophoto,
    read_orthophoto
)

# Import weather module if it exists and dependencies are available
try:
    from . import weather
    from .weather import (
        load_ERA5Land,
        download_ERA5Land,
        ERA5Land_variables,
        download_ERA5_radiation,
        load_ERA5_radiation,
        load_ERA5Land_with_direct_radiation
    )
    _has_weather = True
except ImportError as e:
    _has_weather = False
    # Optionally show which dependency is missing for debugging
    # print(f"Weather module unavailable: {e}")

# Create stub functions if weather is not available
if not _has_weather:
    def load_ERA5Land(*args, **kwargs):
        raise ImportError("Weather functionality requires hypercadaster_ES: pip install hypercadaster_ES. "
                          "Then, to download data from the Copernicus Climate Data Store, log in at "
                          "https://cds.climate.copernicus.eu/profile?tab=profile, copy the API url and key, "
                          "and paste them in ~/.cdsapirc")
    
    def download_ERA5Land(*args, **kwargs):
        raise ImportError("Weather functionality requires hypercadaster_ES: pip install hypercadaster_ES. "
                          "Then, to download data from the Copernicus Climate Data Store, log in at "
                          "https://cds.climate.copernicus.eu/profile?tab=profile, copy the API url and key, "
                          "and paste them in ~/.cdsapirc")
    
    def ERA5Land_variables(*args, **kwargs):
        raise ImportError("Weather functionality requires hypercadaster_ES: pip install hypercadaster_ES. "
                          "Then, to download data from the Copernicus Climate Data Store, log in at "
                          "https://cds.climate.copernicus.eu/profile?tab=profile, copy the API url and key, "
                          "and paste them in ~/.cdsapirc")

# Import satellite module if dependencies are available (only ImportError is
# caught: any other error in satellite.py must surface, not become a stub)
try:
    from . import satellite
    from .satellite import (
        get_ndvi,
        get_lst,
        get_modis_lst,
        get_modis_lst_years,
        get_vegetation_surface_indices,
        search_sentinel2_scenes,
        search_landsat_scenes
    )
    _has_satellite = True
except ImportError as e:
    _has_satellite = False

# Create stub functions if satellite is not available
if not _has_satellite:
    def get_ndvi(*args, **kwargs):
        raise ImportError("Satellite functionality requires additional dependencies: pip install greenshadow[satellite]")

    def get_lst(*args, **kwargs):
        raise ImportError("Satellite functionality requires additional dependencies: pip install greenshadow[satellite]")

    def get_vegetation_surface_indices(*args, **kwargs):
        raise ImportError("Satellite functionality requires additional dependencies: pip install greenshadow[satellite]")

    def get_modis_lst(*args, **kwargs):
        raise ImportError("Satellite functionality requires additional dependencies: pip install greenshadow[satellite]")

    def get_modis_lst_years(*args, **kwargs):
        raise ImportError("Satellite functionality requires additional dependencies: pip install greenshadow[satellite]")

    def search_sentinel2_scenes(*args, **kwargs):
        raise ImportError("Satellite functionality requires additional dependencies: pip install greenshadow[satellite]")

    def search_landsat_scenes(*args, **kwargs):
        raise ImportError("Satellite functionality requires additional dependencies: pip install greenshadow[satellite]")

# Define what gets imported with "from greenshadow import *"
__all__ = [
    # Modules
    'lidar',
    'dsm_dem_estimation', 
    'shader',
    'utils',
    
    # LiDAR functions
    'icgc_tiles_from_geojson',
    'icgc_download_from_geojson',
    'list_available_tiles',
    'get_tile_info',
    'icgc_lidar_metadata',
    'icgc_lidar_acquisition_date',
    
    # DSM/DEM functions
    'build_digital_model_from_lidar_tiled',
    
    # Shader functions
    'calculate_sky_view_factor',
    'generate_multiple_hillshades_gdal',
    'generate_azimuth_altitude_pairs_by_date',
    'generate_azimuth_altitude_pairs_by_year',
    'apply_height_shadow_to_hillshades',
    'compute_surface_solar_energy',
    'compute_surface_solar_energies',
    'delete_matching_files',
    'generate_daily_shadow_mp4',
    'pv_potential_from_fourier_raster',
    'reconstruct_poa_from_basis',

    # Semi-transparent vegetation
    'build_canopy_model',
    'build_canopy_model_from_rasters',
    'detect_tree_crowns',
    'vegetation_growth',
    'vegetation_extinction',
    'apply_canopy_transmittance',
    'CanopyModel',
    'VegetationGrowth',
    'NO_GROWTH',

    # Utils
    'force_raster_value_based_on_geometries',

    # Rural parcels
    'load_spanish_sigpac_parcels',
    'load_spanish_declared_crops',
    'attach_declared_crops',
    'sigpac_parcel_id',
    'crop_rows',
    'detect_crop_rows',
    'load_spanish_preserved_regions',
    'tag_parcels_with_preserved_areas',
    'harmonize_sigpac_fields',
    'filter_agricultural_parcels',
    'SIGPAC_AGRICULTURAL_USES',
    'SIGPAC_NON_AGRICULTURAL_USES',

    # Building inference
    'detect_roof_planes',
    'detect_roof_planes_tiled',
    'filter_roof_planes_by_aoi',
    'regularize_roof_planes',
    'roof_planes_3d',

    # PV layout
    'dimensionate',
    'plan_pv_strings_in_buildings',
    'write_scenario_layers',
    'PVModuleSpec',
    'DEFAULT_MODULES',
    'solar_min_altitude',

    # PV catalogue
    'pv_catalogue',
    'load_catalogue',
    'Catalogue',
    'Range',
    'ModuleTech',
    'ModuleFormat',
    'estimate_capex',
    'estimate_opex',
    'describe_catalogue',

    # Rooftop costs
    'rooftop_economics',
    'value_rooftop_scenarios',
    'RooftopSystem',
    'ROOFTOP_SYSTEMS',

    # Grid data
    'grid_data',
    'GridData',
    'build_grid_data',
    'load_subregion_power',
    'read_capacity_csv',
    'fetch_cnmc_capacity',
    'match_capacity_to_osm',

    # Light on the crop, crop catalogue, frameworks
    'crop_light',
    'parcel_sources',
    'SigpacAdapter',
    'FiboaAdapter',
    'PortugalAdapter',
    'agricultural_parcels',
    'hcat_crop',
    'CropCatalogue',
    'load_crop_catalogue',
    'ground_light',
    'hourly_sun',
    'compliance_flags',

    # Grid connection
    'grid_connection',
    'GridConnector',
    'grid_level',
    'connection_cost',
    'allocate_sequential',
    'voronoi_cells',
    'screen_parcels',

    # Losses
    'site_factors',
    'LossModel',
    'compute_site_loss_factors',
    'BIDDING_ZONES',
    'capture_price',
    'download_entsoe_prices',
    'load_prices',
    'read_price_csv',
    'loss_chain',
    'cable_loss',
    'size_cable',

    # Pipelines
    'pipelines',
    'run_catalonia_municipalities',
    'CataloniaConfig',
    'CataloniaMunicipalityPipeline'
]

# Always add weather functions (either real or stub)
__all__.extend([
    'load_ERA5Land',
    'download_ERA5Land',
    'ERA5Land_variables'
])

# Add weather module if available
if _has_weather:
    __all__.append('weather')

# Always add satellite functions (either real or stub)
__all__.extend([
    'get_ndvi',
    'get_lst',
    'get_modis_lst',
    'get_modis_lst_years',
    'get_vegetation_surface_indices',
    'search_sentinel2_scenes',
    'search_landsat_scenes'
])

# Add satellite module if available
if _has_satellite:
    __all__.append('satellite')