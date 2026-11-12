# -*- coding: utf-8 -*-
"""
End-to-end pipelines: from an area name to irradiation rasters and PV layouts.

``SolarPipeline`` holds the region-agnostic stages (weather, sky view factor,
hillshades, irradiation, roof and parcel PV); a regional pipeline only says
where the area, the terrain, the parcels and the roofs come from.

- ``CataloniaMunicipalityPipeline``: ICGC LiDAR, Spanish cadastre and SIGPAC.
- ``FVGMunicipalityPipeline``: FVG's LiDAR, the Italian cadastre, the EU crop
  map and the regional layers (no roofs).
- ``PortugalAreaPipeline``: DGT's LiDAR, IFAP's declared fields and E-REDES,
  for a freguesia or concelho (no roofs).
"""

from .base import (PipelineConfig, PipelineResult, RoofLidar, RoofPlanes,
                   SolarPipeline, TerrainModels, run_pipelines)
from .catalonia import (CataloniaConfig, CataloniaMunicipalityPipeline,
                        run_catalonia_municipalities)
from .fvg import FVGConfig, FVGMunicipalityPipeline, run_fvg_municipalities
from .portugal import PortugalAreaPipeline, PortugalConfig, run_portugal_areas

__all__ = [
    "PipelineConfig",
    "PipelineResult",
    "RoofLidar",
    "RoofPlanes",
    "SolarPipeline",
    "TerrainModels",
    "run_pipelines",
    "CataloniaConfig",
    "CataloniaMunicipalityPipeline",
    "run_catalonia_municipalities",
    "FVGConfig",
    "FVGMunicipalityPipeline",
    "run_fvg_municipalities",
    "PortugalAreaPipeline",
    "PortugalConfig",
    "run_portugal_areas",
]
