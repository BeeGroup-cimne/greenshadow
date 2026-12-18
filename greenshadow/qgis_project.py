# -*- coding: utf-8 -*-
"""
greenshadow.qgis_project

A QGIS project (``{out_dir}/{name}.qgz``) with every layer a pipeline run
left on disk, grouped and styled: the PV results, rooftop PV, the grid, the
parcels and their crops, the regional layers, the irradiation, the shades
and the terrain, over a satellite basemap.

Two halves:

* this module, in greenshadow's venv, finds the layers, works out what their
  styles need (value ranges, classes, labels) and writes what QGIS cannot
  read as it is into ``{out_dir}/qgis/``:
  - the parquet layers (GeoParquet: QGIS's GDAL may lack the driver) into
    ``qgis/layers.gpkg``;
  - the irradiation in Wh per pixel as VRTs in kWh/m² (or Wh/m² for a day);
  - each folder of hillshades as one multi-band VRT, a band per sun position;
* ``qgis_builder.py`` builds the project from the manifest under QGIS's own
  Python (PyQGIS), found as ``GREENSHADOW_QGIS_PYTHON`` or the system's
  ``python3``.

The pipelines write it at the end of every run (``PipelineConfig.qgis_project``);
for a run already on disk::

    python -m greenshadow.qgis_project /mnt/data2/greenshadow/results/Greece/Tybakio
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
from typing import Iterable, Optional

import numpy as np

from .logging_utils import info, success, warning

BUILDER = pathlib.Path(__file__).with_name("qgis_builder.py")
DATA_DIR = pathlib.Path(__file__).with_name("data")
QGIS_DIR = "qgis"

BASEMAPS = [
    ("Satellite (Esri World Imagery)",
     "type=xyz&zmin=0&zmax=19&url=https://server.arcgisonline.com/ArcGIS/rest/services/"
     "World_Imagery/MapServer/tile/{z}/{y}/{x}", True),
    ("OpenStreetMap",
     "type=xyz&zmin=0&zmax=19&url=https://tile.openstreetmap.org/{z}/{x}/{y}.png", False),
]

#: The bases of the irradiation (``solar_energy.md`` §2): the band shown, its
#: label, and whether it is per m² (else per pixel).
BASIS_BANDS = {
    "fourier_poa": ("GHI", "global horizontal", True),
    "tracking_basis": ("T2_dir", "direct on a dual-axis tracker", True),
    "vertical_basis": ("H_south", "direct on a South-facing vertical", True),
    "fourier_decomposition": ("A0", "direct, mean term", False),
}


# ------------------------------------------------------------------ helpers

def qgis_python() -> Optional[str]:
    """A Python that imports ``qgis.core``, or None."""
    candidates = [os.environ.get("GREENSHADOW_QGIS_PYTHON"), "/usr/bin/python3",
                  "/usr/local/bin/python3", "python3"]
    for candidate in filter(None, candidates):
        try:
            done = subprocess.run([candidate, "-c", "import qgis.core"], capture_output=True,
                                  timeout=60)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if done.returncode == 0:
            return candidate
    return None


def _valid(values, nodata, positive):
    ok = np.isfinite(values)
    if nodata is not None:
        ok &= values != nodata
    if positive:
        ok &= values > 0
    return values[ok]


def _exact_range(path, band, positive, integer, rows=1024, max_values=64):
    """
    The band's min and max over every pixel and, for an integer band, its
    values while there are at most ``max_values``: read in strips on
    threads (3 s for 10⁹ pixels), since a sample misses the extremes and the
    rare classes, which QGIS would then leave out.
    """
    import rasterio
    from concurrent.futures import ThreadPoolExecutor
    from rasterio.windows import Window

    with rasterio.open(path) as src:
        height, width, nodata = src.height, src.width, src.nodata

    def strip(row):
        with rasterio.open(path) as src:
            values = src.read(band, window=Window(0, row, width, min(rows, height - row)))
        values = _valid(values, nodata, positive)
        if not len(values):
            return None
        unique = np.unique(values) if integer else None
        return values.min(), values.max(), unique

    lo, hi, unique = np.inf, -np.inf, set()
    with ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
        for part in pool.map(strip, range(0, height, rows)):
            if part is None:
                continue
            lo, hi = min(lo, part[0]), max(hi, part[1])
            if integer and unique is not None:
                unique.update(int(v) for v in part[2])
                if len(unique) > max_values:
                    unique = None
    if not np.isfinite(lo):
        return None
    return float(lo), float(hi), sorted(unique) if integer and unique is not None else None


def _raster_stats(path, band=1, max_width=1000, positive=False):
    """
    min, max, p2, p98, pixel area and, for few integer values, the values;
    over the positive values only when ``positive`` (irradiation is 0
    outside the area). The percentiles come from a sample, the rest is exact.
    """
    import rasterio

    with rasterio.open(path) as src:
        step = max(1, src.width // max_width)
        values = src.read(band, out_shape=(max(1, src.height // step),
                                           max(1, src.width // step))).astype(float)
        nodata = src.nodata
        dtype = src.dtypes[band - 1]
        area = abs(src.transform.a * src.transform.e)
        descriptions = list(src.descriptions)
    values = _valid(values, nodata, positive)
    stats = {"pixel_area_m2": area, "descriptions": descriptions}
    exact = _exact_range(path, band, positive, dtype.startswith(("uint", "int")))
    if exact is None:
        return stats
    stats["min"], stats["max"], unique = exact
    if len(values):
        p2, p98 = (float(v) for v in np.percentile(values, [2, 98]))
    else:
        p2, p98 = stats["min"], stats["max"]
    stats["p2"] = min(max(p2, stats["min"]), stats["max"])
    stats["p98"] = max(min(p98, stats["max"]), stats["p2"])
    if stats["p98"] <= stats["p2"]:
        stats["p98"] = stats["p2"] + 1.0
    if unique is not None:
        stats["values"] = unique
    return stats


def _raster_info(path):
    import rasterio

    with rasterio.open(path) as src:
        return {"width": src.width, "height": src.height, "count": src.count,
                "transform": src.transform, "crs": src.crs, "nodata": src.nodata,
                "bounds": tuple(src.bounds), "descriptions": list(src.descriptions)}


def _relative(target, start):
    return os.path.relpath(target, start).replace(os.sep, "/")


def _vrt_header(info_, bands_xml):
    t = info_["transform"]
    srs = info_["crs"].to_wkt() if info_["crs"] else ""
    return (f'<VRTDataset rasterXSize="{info_["width"]}" rasterYSize="{info_["height"]}">\n'
            f'  <SRS>{_xml(srs)}</SRS>\n'
            f'  <GeoTransform>{t.c!r}, {t.a!r}, {t.b!r}, {t.f!r}, {t.d!r}, {t.e!r}'
            f'</GeoTransform>\n{bands_xml}</VRTDataset>\n')


def _xml(text):
    return (str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            .replace('"', "&quot;"))


def _source(path, band, vrt_dir, scale=None, nodata=None):
    scale_xml = f"<ScaleRatio>{scale!r}</ScaleRatio>" if scale is not None else ""
    nodata_xml = f"<NODATA>{nodata!r}</NODATA>" if nodata is not None else ""
    return (f'    <ComplexSource><SourceFilename relativeToVRT="1">'
            f'{_xml(_relative(path, vrt_dir))}</SourceFilename>'
            f'<SourceBand>{band}</SourceBand>{scale_xml}{nodata_xml}</ComplexSource>\n')


def irradiation_vrt(total_path, out_path, *, per_day=False):
    """
    A ``total`` raster (direct, diffuse; Wh per pixel) as a VRT of three
    bands per m² - global, direct, diffuse - in kWh/m², or Wh/m² for a day.

    The global band reads a second VRT, ``<out>_sum.vrt``, that adds the two
    in Wh per pixel: GDAL's ``sum`` does not carry NoData through (up to 3.11
    at least), but two NoData pixels add to exactly twice the value, which
    that VRT declares as its own NoData.
    """
    info_ = _raster_info(total_path)
    area = abs(info_["transform"].a * info_["transform"].e)
    scale = 1.0 / area if per_day else 1.0 / (area * 1000.0)
    nodata = info_["nodata"] if info_["nodata"] is not None else -9999.0
    out_path = pathlib.Path(out_path)
    vrt_dir = os.path.dirname(os.path.abspath(out_path))
    src = os.path.abspath(total_path)
    summed = out_path.with_name(out_path.stem + "_sum.vrt")
    both = float(np.float32(nodata) * 2)
    summed.write_text(_vrt_header(info_, (
        f'  <VRTRasterBand dataType="Float32" band="1" subClass="VRTDerivedRasterBand">\n'
        f'    <Description>global, Wh per pixel</Description>'
        f'<NoDataValue>{both!r}</NoDataValue>\n'
        f'    <PixelFunctionType>sum</PixelFunctionType>\n'
        + _source(src, 1, vrt_dir) + _source(src, 2, vrt_dir) + '  </VRTRasterBand>\n')))
    bands = (f'  <VRTRasterBand dataType="Float32" band="1">\n'
             f'    <Description>global</Description><NoDataValue>{nodata!r}</NoDataValue>\n'
             + _source(os.path.abspath(summed), 1, vrt_dir, scale, both)
             + '  </VRTRasterBand>\n')
    for band, name in ((1, "direct"), (2, "diffuse")):
        bands += (f'  <VRTRasterBand dataType="Float32" band="{band + 1}">\n'
                  f'    <Description>{name}</Description><NoDataValue>{nodata!r}'
                  f'</NoDataValue>\n' + _source(src, band, vrt_dir, scale, nodata)
                  + '  </VRTRasterBand>\n')
    out_path.write_text(_vrt_header(info_, bands))
    return out_path


def scaled_vrt(path, band, scale, out_path, description=""):
    """One band of a raster times ``scale``, as a VRT: the values QGIS
    shows when a pixel is clicked are those of the legend."""
    info_ = _raster_info(path)
    nodata = info_["nodata"] if info_["nodata"] is not None else -9999.0
    out_path = pathlib.Path(out_path)
    vrt_dir = os.path.dirname(os.path.abspath(out_path))
    out_path.write_text(_vrt_header(info_, (
        f'  <VRTRasterBand dataType="Float32" band="1">\n'
        f'    <Description>{_xml(description)}</Description>'
        f'<NoDataValue>{nodata!r}</NoDataValue>\n'
        + _source(os.path.abspath(path), band, vrt_dir, scale, nodata)
        + '  </VRTRasterBand>\n')))
    return out_path


_SUN = re.compile(r"^(\d{3})_(\d{2})$")


def hillshade_stack_vrt(folder, out_path):
    """
    The hillshades of a folder (``AAA_EE.tif``, azimuth and elevation) as one
    VRT, a band per sun position, each named after it: ``(path, bands, the
    band of the highest sun)``, or None when empty.
    """
    files = sorted(p for p in pathlib.Path(folder).glob("*.tif") if _SUN.match(p.stem))
    if not files:
        return None
    first = _raster_info(files[0])
    vrt_dir = os.path.dirname(os.path.abspath(out_path))
    nodata = first["nodata"]
    bands = ""
    for i, path in enumerate(files, start=1):
        az, el = _SUN.match(path.stem).groups()
        nodata_xml = f"<NoDataValue>{nodata!r}</NoDataValue>" if nodata is not None else ""
        bands += (f'  <VRTRasterBand dataType="Float32" band="{i}">\n'
                  f'    <Description>sun at azimuth {int(az)}°, elevation {int(el)}°'
                  f'</Description>{nodata_xml}\n'
                  + _source(os.path.abspath(path), 1, vrt_dir) + '  </VRTRasterBand>\n')
    pathlib.Path(out_path).write_text(_vrt_header(first, bands))
    highest = max(range(len(files)), key=lambda i: int(_SUN.match(files[i].stem).group(2)))
    return out_path, len(files), highest + 1


def _vector_layers(path):
    import pyogrio

    return [(name, geometry) for name, geometry in pyogrio.list_layers(str(path))
            if geometry is not None]


def _has_column(path, column):
    import pyarrow.parquet as pq

    return column in pq.read_schema(path).names


def _labels_from_csv(path, code, label):
    import pandas as pd

    if not pathlib.Path(path).exists():
        return {}
    table = pd.read_csv(path)
    return {str(int(c)): str(l) for c, l in zip(table[code], table[label])
            if pd.notna(c) and pd.notna(l)}


# ------------------------------------------------------------------ layers

def _raster(name, path, style, params=None, visible=False, **extra):
    return dict(type="raster", name=name, source=str(path), style=style,
                params=params or {}, visible=visible, **extra)


def _vector(name, path, layer=None, style="fill", params=None, visible=False, **extra):
    return dict(type="vector", name=name, source=str(path), layer=layer, style=style,
                params=params or {}, visible=visible, **extra)


def _group(name, layers=(), groups=(), expanded=False, visible=True):
    return dict(name=name, layers=list(layers), groups=list(groups), expanded=expanded,
                visible=visible)


_TERRAIN = [  # (file stem, name, style)
    ("dsm", "DSM", "elevation"),
    ("dsm_class", "DSM: LiDAR class", "lidar_class"),
    ("dsm_slope", "DSM: slope", "slope"),
    ("dsm_aspect", "DSM: aspect", "aspect"),
    ("dsm_no_vegetation", "DSM without vegetation", "elevation"),
    ("dsm_no_vegetation_class", "DSM without vegetation: LiDAR class", "lidar_class"),
    ("dsm_no_vegetation_slope", "DSM without vegetation: slope", "slope"),
    ("dsm_no_vegetation_aspect", "DSM without vegetation: aspect", "aspect"),
    ("dsm_no_vegetation_roofs", "Roofs DSM", "elevation"),
    ("dsm_no_vegetation_class_roofs", "Roofs DSM: LiDAR class", "lidar_class"),
    ("dsm_no_vegetation_slope_roofs", "Roofs DSM: slope", "slope"),
    ("dsm_no_vegetation_aspect_roofs", "Roofs DSM: aspect", "aspect"),
    ("dem", "DEM", "elevation"),
    ("dem_glo30", "DEM: Copernicus GLO-30 alone", "elevation"),
    ("dem_slope", "DEM: slope", "slope"),
    ("dem_aspect", "DEM: aspect", "aspect"),
    ("svf", "Sky view factor", "svf"),
    ("svf_no_vegetation", "Sky view factor without vegetation", "svf"),
]


def _terrain_group(folder, title="Terrain"):
    folder = pathlib.Path(folder)
    layers = []
    for stem, name, style in _TERRAIN:
        path = folder / f"{stem}.tif"
        if not path.exists():
            continue
        if style == "elevation":
            layers.append(_raster(f"{name}: relief", path, "hillshade_of"))
        layers.append(_raster(name, path, style, _raster_stats(path)))
    return _group(title, layers) if layers else None


def _irradiation_groups(out_dir, qgis_dir):
    out_dir = pathlib.Path(out_dir)
    groups = []
    for folder in sorted(out_dir.iterdir()):
        if not folder.is_dir() or folder.name.startswith(("_", ".")) or folder.name == QGIS_DIR:
            continue
        annual = re.fullmatch(r"\d{4}", folder.name)
        daily = re.fullmatch(r"\d{8}", folder.name)
        if not (annual or daily):
            continue
        layers, subgroups = [], []
        unit = "kWh/m²" if annual else "Wh/m²"
        for total in sorted(folder.glob("*_total.tif")):
            vegetation = "_no_vegetation" not in total.stem
            vrt = irradiation_vrt(total, qgis_dir / f"{folder.name}_{total.stem}.vrt",
                                  per_day=bool(daily))
            what = "" if vegetation else " without vegetation"
            for band, label in ((1, "global"), (2, "direct"), (3, "diffuse")):
                stats = _raster_stats(vrt, band, positive=True)
                layers.append(_raster(
                    f"{label.capitalize()} irradiation{what}, {unit}", vrt, "irradiation",
                    dict(stats, band=band, unit=unit)))
        for path in sorted(folder.glob("annual_solar_exposure_*.tif")):
            mode = path.stem.replace("annual_solar_exposure_", "")
            vegetation = not mode.startswith("no_vegetation_")
            mode = mode.replace("no_vegetation_", "")
            if mode not in BASIS_BANDS:
                continue
            band_name, label, per_m2 = BASIS_BANDS[mode]
            descriptions = _raster_info(path)["descriptions"]
            band = next((i + 1 for i, d in enumerate(descriptions)
                         if d and d.split()[0] == band_name), 1)
            transform = _raster_info(path)["transform"]
            area = abs(transform.a * transform.e)
            vrt = scaled_vrt(path, band, 1e-3 if per_m2 else 1e-3 / area,
                             qgis_dir / f"{folder.name}_{path.stem}_{band_name}.vrt",
                             f"{label}, kWh/m²")
            what = "" if vegetation else ", without vegetation"
            layers.append(_raster(f"{label.capitalize()} ({mode} basis){what}, kWh/m²", vrt,
                                  "irradiation", dict(_raster_stats(vrt, positive=True),
                                                      unit="kWh/m²")))
        for shades in sorted(p for p in folder.iterdir()
                             if p.is_dir() and p.name.startswith("hillshades")):
            built = hillshade_stack_vrt(shades, qgis_dir / f"{folder.name}_{shades.name}.vrt")
            if built:
                vrt, n, band = built
                kind = shades.name.replace("hillshades", "").strip("_")
                what = {"": "", "no_vegetation": " without vegetation",
                        "elevated": " at the elevated height"}.get(kind, f" ({kind})")
                if kind.startswith("dem") and kind.endswith("m"):
                    what = f" at {kind[3:]} above the ground"
                subgroups.append(_raster(
                    f"Shades{what}: {n} sun positions, one per band", vrt, "shade",
                    dict(band=band)))
        if subgroups:
            layers += subgroups
        if not layers:
            continue
        title = (f"Irradiation {folder.name}" if annual else
                 f"Day {folder.name[:4]}-{folder.name[4:6]}-{folder.name[6:]}")
        groups.append(_group(title, layers, expanded=bool(annual)))
    return groups


def _parcel_pv_group(path):
    layers = _vector_layers(path)
    names = [n for n, _ in layers]
    out, scenarios = [], []
    if "parcel_pv_best" in names:
        out += [
            _vector("Best system per parcel", path, "parcel_pv_best", "best_system",
                    visible=True),
            _vector("Best system keeping 60 % of the crop", path, "parcel_pv_best",
                    "best_system", dict(field="best_compliant_system",
                                        null_label="none keeps 60 % of the crop")),
            _vector("NPV of the best system per hectare", path, "parcel_pv_best",
                    "npv_per_ha"),
        ]
    if "ppv_best" in names:
        out.append(_vector("Layout of the best system", path, "ppv_best", "tables",
                           max_scale=25_000))
    if "connection_routes" in names:
        out.append(_vector("Shared grid lines along the roads", path, "connection_routes",
                           "connection_routes", visible=True))
    if "connection_lines" in names:
        out.append(_vector("Grid connection of the best system", path, "connection_lines",
                           "connection_lines"))
    if "connection_demand" in names:
        out.append(_vector("Grid demand per node", path, "connection_demand", "demand"))
    for name in names:
        if name.startswith("ppv_") and name != "ppv_best":
            scenarios.append(_vector(name[4:], path, name, "tables",
                                     dict(colour="#f4a261" if name.startswith("ppv_apv")
                                          else "#1f4e9a"), max_scale=25_000))
    groups = [_group(f"Layouts of every scenario ({len(scenarios)})", scenarios,
                     visible=False)] if scenarios else []
    return _group("PV fields and agrivoltaics", out, groups, expanded=True)


def _screening_group(path):
    out = []
    for name, _ in _vector_layers(path):
        if name == "parcels":
            out.append(_vector("Screened parcels: crop", path, name, "crops", visible=True))
            out.append(_vector("Screened parcels: nominal peak kWp", path, name, "graduated",
                               dict(expression='"peak_kwp"', ramp="blues", unit="kWp")))
        elif name == "connection_lines":
            out.append(_vector("Grid connection", path, name, "connection_lines"))
        elif name == "connection_demand":
            out.append(_vector("Grid demand per node", path, name, "demand"))
    return _group("Parcel screening", out, expanded=True)


def _rooftop_group(out_dir):
    out_dir = pathlib.Path(out_dir)
    out, groups = [], []
    modules = out_dir / "pv_modules.gpkg"
    if modules.exists():
        names = [n for n, _ in _vector_layers(modules)]
        if "poa_best" in names:
            out.append(_vector("Modules of the best layout per roof", modules, "poa_best",
                               "modules", visible=True, max_scale=10_000))
        groups.append(_group("Modules of every layout", [
            _vector(n, modules, n, "modules", max_scale=10_000) for n in names
            if n != "poa_best"], visible=False))
    obstacles = out_dir / "roof_obstacles.gpkg"
    if obstacles.exists():
        styles = {"obstacles": ("Roof obstacles", "fill", dict(colour="#d62828", alpha=200)),
                  "usable_area": ("Usable roof area", "fill",
                                  dict(colour="#2a9d8f", alpha=120, outline="#1d6f65")),
                  "planes_qc": ("Roof planes to review", "categorized",
                                dict(field="needs_review", colours={"True": "#e63946",
                                                                    "False": "#a8dadc",
                                                                    "1": "#e63946",
                                                                    "0": "#a8dadc"})),
                  "detections": ("Obstacle detections, by source", "categorized",
                                 dict(field="source", alpha=120)),
                  "coreg_log": ("Orthophoto shift per roof", "outline",
                                dict(colour="#6c757d"))}
        for name, _ in _vector_layers(obstacles):
            title, style, params = styles.get(name, (name, "fill", {}))
            out.append(_vector(title, obstacles, name, style, params, max_scale=10_000))
    for path in sorted(out_dir.glob("roofs*.gpkg")) + sorted(out_dir.glob("real_roofs*.gpkg")):
        for name, _ in _vector_layers(path):
            title = "Roof planes, by orientation" if path.stem == "roofs_rasterised" else \
                f"{path.stem.replace('_', ' ').capitalize()}"
            out.append(_vector(title, path, name, "roof_planes", max_scale=10_000))
    if not (out or groups):
        return None
    return _group("Rooftop PV", out, groups)


def grid_region_dir(folder):
    """
    The grid of the pilot's whole region a run's ``grid/`` was clipped from
    (``grid_data.regional_grid``): ``grid/region.json``, else the note of
    ``grid/SOURCES.txt`` (runs before it); None when it is not on disk.
    """
    folder = pathlib.Path(folder)
    path = None
    if (folder / "region.json").exists():
        path = folder / json.loads((folder / "region.json").read_text())["dir"]
    elif (folder / "SOURCES.txt").exists():
        match = re.search(r"matched once: (\S+/regions/[^\s/]+)",
                          (folder / "SOURCES.txt").read_text())
        path = pathlib.Path(match.group(1)) if match else None
    if path is None or not (path / "grid_lines.gpkg").exists():
        return None
    return path.resolve()


def _grid_group(folder):
    """
    The grid of the pilot's whole region when the run's was clipped from it
    (``grid_region_dir``), else the run's; the areas served by each node are
    the run's.
    """
    folder = pathlib.Path(folder)
    region = grid_region_dir(folder)
    source = region or folder
    styles = [("grid_lines", "Lines, by voltage", "grid_lines", True, source),
              ("grid_nodes", "Substations", "grid_nodes", True, source),
              ("voronoi_cells", "Areas served by each node", "voronoi", False, folder),
              ("osm_power", "OSM power features", "categorized", False, source)]
    out = []
    for stem, title, style, visible, where in styles:
        path = where / f"{stem}.gpkg"
        if path.exists():
            params = dict(field="kind") if style == "categorized" else {}
            out.append(_vector(title, path, None, style, params, visible=visible))
    if not out:
        return None
    if region is None:
        return _group("Grid", out)
    meta = region / "REGION.json"
    name = json.loads(meta.read_text()).get("name", region.name) if meta.exists() else region.name
    return _group(f"Grid of {name}", out)


#: The visibility map's bands on show: (column, layer name).
VISIBILITY_LAYERS = (
    ("visible_pct_3m_5km", "PV 3 m: seen from % of the land within 5 km"),
    ("visible_pct_6m_5km", "PV 6 m: seen from % of the land within 5 km"),
    ("visible_pct_3m_1km", "PV 3 m: seen from % of the land within 1 km"),
    ("visible_pct_200m_20km", "Wind turbine tip 200 m: seen from % of the land within 20 km"),
    ("visible_pct_100m_10km", "Wind turbine 100 m: seen from % of the land within 10 km"),
)

#: The Global Wind Atlas layers on show: (column, layer name, unit, ramp).
WIND_LAYERS = (
    ("wind_speed_100m", "Mean wind speed at 100 m (GWA)", "m/s", "viridis"),
    ("power_density_100m", "Mean power density at 100 m (GWA)", "W/m²", "magma"),
    ("cf_iec2", "Capacity factor, IEC class II turbine (GWA)", "", "viridis"),
)


def _visibility_group(out_dir):
    folder = pathlib.Path(out_dir) / "visibility"
    out = []
    parcels = folder / "parcel_visibility.gpkg"
    if parcels.exists():
        out.append(_vector("Parcels: PV 3 m seen from % of the land within 5 km", parcels,
                           "parcel_visibility", "graduated",
                           dict(expression='"visible_pct_3m_5km"', ramp="magma", unit="%")))
    raster = folder / "visible_share.tif"
    if raster.exists():
        names = _raster_info(raster)["descriptions"]
        for column, name in VISIBILITY_LAYERS:
            if column in names:
                band = names.index(column) + 1
                out.append(_raster(name, raster, "visibility",
                                   dict(_raster_stats(raster, band=band), band=band)))
    return _group("Visibility", out, visible=False) if out else None


def _wind_group(out_dir):
    out_dir = pathlib.Path(out_dir)
    out = []
    gpkg = out_dir / "wind.gpkg"
    if gpkg.exists():
        names = [n for n, _ in _vector_layers(gpkg)]
        if "wind_turbines" in names:
            out.append(_vector("Wind turbines (the catalogue's reference)", gpkg,
                               "wind_turbines", "turbines"))
        if "wind_parcels" in names:
            out.append(_vector("Parcels: mean wind speed at 100 m", gpkg, "wind_parcels",
                               "graduated", dict(expression='"wind_speed_100m"',
                                                 ramp="viridis", unit="m/s")))
    for column, name, unit, ramp in WIND_LAYERS:
        path = out_dir / "wind" / f"gwa_{column}.tif"
        if path.exists():
            out.append(_raster(name, path, "measure",
                               dict(_raster_stats(path), unit=unit, ramp=ramp)))
    return _group("Wind", out, visible=False) if out else None


class _ParquetStore:
    """The parquet layers, and any GeoDataFrame, in ``qgis/layers.gpkg``."""

    def __init__(self, qgis_dir, crs):
        self.path = pathlib.Path(qgis_dir) / "layers.gpkg"
        self.crs = crs
        self.written = set()
        if self.path.exists():
            self.path.unlink()

    def add(self, name, frame):
        import geopandas as gpd

        frame = frame if isinstance(frame, gpd.GeoDataFrame) else gpd.read_parquet(frame)
        if self.crs is not None and frame.crs is not None:
            frame = frame.to_crs(self.crs)
        for column in frame.columns:
            if column != frame.geometry.name and frame[column].dtype == object:
                frame[column] = frame[column].map(
                    lambda v: v if v is None or isinstance(v, (str, int, float, bool))
                    else str(v))
        # GeoPackage field names are case-insensitive: FREQ_NAT and freq_nat clash.
        seen, names = set(), {}
        for column in frame.columns:
            key = str(column).lower()
            if key in seen and column != frame.geometry.name:
                names[column] = f"{column}_{len(seen)}"
            seen.add(key)
        frame = frame.rename(columns=names)
        layer = re.sub(r"[^A-Za-z0-9_]+", "_", name)[:60]
        frame.to_file(self.path, layer=layer, driver="GPKG")
        self.written.add(layer)
        return str(self.path), layer


def _parcels_group(out_dir, store):
    out_dir = pathlib.Path(out_dir)
    out = []
    eucropmap_labels = _labels_from_csv(DATA_DIR / "crop_mappings" / "eucropmap.csv",
                                        "code", "note")
    corine_labels = _labels_from_csv(DATA_DIR / "crop_mappings" / "corine.csv", "code", "note")
    folder = out_dir / "parcels"
    for path in sorted(folder.glob("*.parquet")) if folder.exists() else []:
        source, layer = store.add(path.stem, path)
        stem = path.stem
        if stem.startswith("corine"):
            out.append(_vector("CORINE Land Cover 2018", source, layer, "corine",
                               dict(labels=corine_labels), opacity=0.7))
        elif stem == "buildings":
            out.append(_vector("Buildings (Overture), by source", source, layer, "buildings",
                               visible=True))
        elif stem.startswith("cadastre"):
            out.append(_vector("Cadastral parcels", source, layer, "outline",
                               dict(colour="#5c4033", width=0.2, label='"label"',
                                    label_min_scale=5_000), visible=True))
        else:
            out.append(_vector("Parcels: crop", source, layer, "crops", visible=True))
            # Filtered views as layers of their own: a subset string on a second
            # copy of a GeoPackage layer makes QGIS fail on the file's later layers.
            import geopandas as gpd

            frame = None
            if _has_column(path, "parcel_source"):
                frame = gpd.read_parquet(path)
                if frame["parcel_source"].nunique() > 1:
                    out.append(_vector("Parcels: source", source, layer, "parcel_source"))
            if _has_column(path, "exclusion_reason"):
                frame = gpd.read_parquet(path)
                excluded = frame[frame["exclusion_reason"].notna()]
                if len(excluded):
                    out.append(_vector("Parcels excluded from PV",
                                       *store.add(f"{stem}_excluded", excluded), "excluded"))
            for share, title, ramp in (("natura2000_share", "in Natura 2000", "greens"),
                                       ("flood_zones_share", "in flood zones", "blues")):
                if _has_column(path, share):
                    frame = gpd.read_parquet(path) if frame is None else frame
                    part = frame.loc[frame[share] > 0, ["parcel_id", share, "geometry"]]
                    if len(part):
                        out.append(_vector(f"Parcels: share {title}",
                                           *store.add(f"{stem}_{share}", part), "graduated",
                                           dict(expression=f'"{share}"', ramp=ramp, classes=4,
                                                method="equal", percent=True)))
    for path in sorted(folder.glob("eucropmap_*.tif")) if folder.exists() else []:
        crops = _labels_from_csv(DATA_DIR / "crop_mappings" / "eucropmap.csv", "code", "crop")
        out.append(_raster(f"EU crop map {path.stem.split('_')[-1]}", path, "paletted",
                           dict(_raster_stats(path), labels=eucropmap_labels, crops=crops,
                                colours={"0": "#00000000"}), opacity=0.8))
    rural = out_dir / "rural_parcels"
    if rural.exists():
        from .rural_parcels import _get_sigpac_translation_dictionaries

        uses = _get_sigpac_translation_dictionaries().get("uso_sigpac", {})
        products = _labels_from_csv(DATA_DIR / "crop_mappings" / "es_fega_producto.csv",
                                    "codigo", "descripcion")
        for path in sorted(rural.glob("*.gpkg")):
            for name, _ in _vector_layers(path):
                if name == "recinto":
                    out.append(_vector("SIGPAC enclosures: land use", path, name, "sigpac",
                                       dict(labels=uses), visible=True))
                elif name == "cultivo_declarado":
                    out.append(_vector("Declared crops (SIGPAC)", path, name, "categorized",
                                       dict(field="parc_producto", labels=products)))
    rows = out_dir / "crop_rows.gpkg"
    if rows.exists():
        for name, _ in _vector_layers(rows):
            title = "Crop rows" if name == "crop_rows" else "Parcels with crop rows"
            style = ("fill", dict(colour="#2d6a4f", width=0.25)) if name == "crop_rows" else \
                ("outline", dict(colour="#2d6a4f", width=0.4))
            out.append(_vector(title, rows, name, style[0], style[1], max_scale=10_000))
    return _group("Parcels and crops", out) if out else None


#: Regional layers of FVG (``fvg_data.FVG_LAYERS`` stems) and their look.
FVG_STYLES = {
    "CER__AREECONVENZIONALI": ("Suitable areas for renewables (FVG)", "fill",
                               dict(colour="#52b788", alpha=90, fill_style="f_diagonal")),
    "CER__COMUNI_CRITICI": ("Critical municipalities (FVG)", "fill",
                            dict(colour="#e63946", alpha=60, fill_style="b_diagonal",
                                 label='"NOME"', label_min_scale=250_000)),
    "RIS_ENERG__imp_ftv_agriftv": ("PV and agrivoltaic plants, by status (FVG)", "categorized",
                                   dict(field="stato", alpha=200)),
    "SITI_PROT__PRATISTABILI": ("Stable meadows, protected (FVG)", "fill",
                                dict(colour="#a7c957", alpha=150)),
    "USO_SUOLO__FRUTTETI": ("Orchards, regional map (FVG)", "fill",
                            dict(colour="#e07b39", alpha=150)),
    "USO_SUOLO__VIGNETI": ("Vineyards, regional map (FVG)", "fill",
                           dict(colour="#8e3b8f", alpha=150)),
    "UNITA_AMM__COMUNI": ("Municipalities (FVG)", "outline",
                          dict(colour="#343a40", width=0.6, label='"NOME"')),
    "GRIGLIEGEO__QU_LAS_LIDAR": ("LiDAR tiles (FVG)", "outline", dict(colour="#6c757d")),
}


def _regional_group(out_dir, store):
    out_dir = pathlib.Path(out_dir)
    out = []
    folder = out_dir / "parcels" / "fvg"
    if folder.exists():
        for path in sorted(folder.glob("*.parquet")):
            key = next((k for k in FVG_STYLES if path.stem.startswith(k)), None)
            title, style, params = FVG_STYLES.get(key, (path.stem, "fill", {}))
            source, layer = store.add(path.stem, path)
            out.append(_vector(title, source, layer, style, params))
    projects = out_dir / "fvg_pv_projects.gpkg"
    if projects.exists():
        out.append(_vector("PV projects in permitting (FVG)", projects, None, "categorized",
                           dict(field="status")))
    for path, title in ((out_dir / "lidar_tiles.gpkg", "LiDAR tiles"),
                        (out_dir / "tiles.geojson", "LiDAR tiles")):
        if path.exists():
            out.append(_vector(title, path, None, "outline", dict(colour="#6c757d")))
    return out


def _extra_group(spec, store):
    """A group from a pipeline's ``qgis_layers``: frames go to the store."""
    layers = []
    for item in spec.get("layers", []):
        if item.get("frame") is not None:
            source, layer = store.add(item.get("key", item["name"]), item["frame"])
        else:
            source, layer = item["source"], item.get("layer")
        layers.append(_vector(item["name"], source, layer, item.get("style", "fill"),
                              item.get("params"), visible=item.get("visible", False)))
    return _group(spec["name"], layers, expanded=spec.get("expanded", False))


def project_manifest(out_dir, *, name=None, crs=None, extra_groups: Iterable[dict] = ()):
    """The manifest of ``qgis_builder``, writing the layers it needs under ``qgis/``."""
    out_dir = pathlib.Path(out_dir).resolve()
    name = name or out_dir.name
    qgis_dir = out_dir / QGIS_DIR
    qgis_dir.mkdir(exist_ok=True)
    extent = None
    for candidate in ("dem.tif", "dsm.tif"):
        if (out_dir / candidate).exists():
            info_ = _raster_info(out_dir / candidate)
            extent = list(info_["bounds"])
            crs = crs or (info_["crs"].to_string() if info_["crs"] else None)
            break
    if crs is None:
        crs = _guess_crs(out_dir)
    store = _ParquetStore(qgis_dir, crs)

    groups = []
    if (out_dir / "parcel_pv.gpkg").exists():
        groups.append(_parcel_pv_group(out_dir / "parcel_pv.gpkg"))
    if (out_dir / "screening.gpkg").exists():
        groups.append(_screening_group(out_dir / "screening.gpkg"))
    for group in (_rooftop_group(out_dir), _grid_group(out_dir / "grid"),
                  _wind_group(out_dir), _visibility_group(out_dir)):
        if group:
            groups.append(group)
    parcels = _parcels_group(out_dir, store)
    if parcels:
        # The parcels on show only when there is no PV result above them.
        if groups and groups[0]["name"] in ("PV fields and agrivoltaics", "Parcel screening"):
            for layer in parcels["layers"]:
                layer["visible"] = False
        groups.append(parcels)
    regional = _regional_group(out_dir, store)
    extra = [_extra_group(spec, store) for spec in extra_groups]
    if regional or extra:
        groups.append(_group("Regional layers", regional, extra))
    groups += _irradiation_groups(out_dir, qgis_dir)
    terrain = _terrain_group(out_dir)
    if terrain:
        groups.append(terrain)
    for folder in sorted(p for p in out_dir.iterdir() if p.is_dir()
                         and not p.name.startswith(("_", ".")) and (p / "dem.tif").exists()):
        # An earlier run kept aside (e.g. glo30_only/): its terrain and results.
        sub = _terrain_group(folder, f"Earlier run kept in {folder.name}/")
        if sub:
            sub["visible"] = False
            if (folder / "parcel_pv.gpkg").exists():
                best = _parcel_pv_group(folder / "parcel_pv.gpkg")
                sub["layers"] = best["layers"][:3] + sub["layers"]
                for layer in sub["layers"]:
                    layer["visible"] = False
            groups.append(sub)
    if not any(layer.get("visible") for g in groups for layer in g["layers"]):
        # Nothing but terrain (or irradiation): the DEM and its relief.
        shown = [layer for g in groups for layer in g["layers"]
                 if layer["name"] in ("DEM", "DEM: relief")]
        for layer in shown or [next(l for g in groups for l in g["layers"])]:
            layer["visible"] = True
    groups.append(_group("Basemaps", [dict(type="xyz", name=n, source=s, visible=v,
                                           style="xyz") for n, s, v in BASEMAPS]))
    if extent is None:
        extent = _vector_extent(groups, crs)
    return {"project": str(out_dir / f"{name}.qgz"), "crs": crs, "title": name,
            "extent": extent, "groups": groups}


def _guess_crs(out_dir):
    import pyogrio

    for path in sorted(pathlib.Path(out_dir).rglob("*.gpkg")):
        try:
            crs = pyogrio.read_info(str(path))["crs"]
        except Exception:
            continue
        if crs:
            return crs
    return "EPSG:4326"


def _vector_extent(groups, crs):
    """The extent of the parcels, else of the first visible vector layer."""
    import pyogrio
    from pyproj import Transformer

    order = sorted(groups, key=lambda g: g["name"] != "Parcels and crops")
    for group in order:
        for layer in group["layers"]:
            if layer.get("type") == "vector" and (layer.get("visible")
                                                  or group["name"] == "Parcels and crops"):
                try:
                    meta = pyogrio.read_info(layer["source"], layer=layer.get("layer"),
                                             force_total_bounds=True)
                except Exception:
                    continue
                bounds = meta.get("total_bounds")
                if bounds is None or not np.all(np.isfinite(bounds)):
                    continue
                if meta.get("crs") and meta["crs"] != crs:
                    t = Transformer.from_crs(meta["crs"], crs, always_xy=True)
                    x0, y0 = t.transform(bounds[0], bounds[1])
                    x1, y1 = t.transform(bounds[2], bounds[3])
                    bounds = (x0, y0, x1, y1)
                return [float(v) for v in bounds]
    return None


def write_qgis_project(out_dir, *, name=None, crs=None, extra_groups: Iterable[dict] = (),
                       python=None) -> Optional[str]:
    """
    ``{out_dir}/{name}.qgz`` with every layer of the run, styled; the path,
    or None (with a warning) when no Python with PyQGIS is found.
    """
    python = python or qgis_python()
    if python is None:
        warning("No QGIS project: no Python with PyQGIS (set GREENSHADOW_QGIS_PYTHON)")
        return None
    manifest = project_manifest(out_dir, name=name, crs=crs, extra_groups=extra_groups)
    manifest_path = pathlib.Path(out_dir) / QGIS_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False, default=str))
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    done = subprocess.run([python, str(BUILDER), str(manifest_path)], capture_output=True,
                          text=True, env=env, timeout=1800)
    for line in done.stderr.splitlines():
        if line.startswith("warning:"):
            warning(line[len("warning:"):].strip())
    if done.returncode != 0:
        tail = "\n".join(done.stderr.strip().splitlines()[-5:])
        warning(f"QGIS project not written: {tail}")
        return None
    info(done.stdout.strip())
    success(f"QGIS project: {manifest['project']}")
    return manifest["project"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="A QGIS project of a pipeline run on disk.")
    parser.add_argument("out_dirs", nargs="+",
                        help="run folders ({wd}/results/{country}/{name})")
    parser.add_argument("--crs", help="the project's CRS (default: the DEM's)")
    parser.add_argument("--python", help="a Python with PyQGIS (default: found)")
    args = parser.parse_args(argv)
    failed = 0
    for out_dir in args.out_dirs:
        extra = _pipeline_extra_groups(out_dir)
        if write_qgis_project(out_dir, crs=args.crs, extra_groups=extra,
                              python=args.python) is None:
            failed += 1
    return 1 if failed else 0


def run_wd(out_dir):
    """
    The working directory of a run folder: ``{wd}/results/{country}/{name}``,
    or ``{wd}/{name}`` for runs made before the results folder.
    """
    out_dir = pathlib.Path(out_dir).resolve()
    if len(out_dir.parents) > 2 and out_dir.parents[1].name == "results":
        return out_dir.parents[2]
    return out_dir.parent


def _pipeline_extra_groups(out_dir):
    """The regional groups a pipeline adds, for a run folder found on disk."""
    out_dir = pathlib.Path(out_dir).resolve()
    if (out_dir / "parcels" / "crete_parcels.parquet").exists():
        from .pipelines.crete import crete_qgis_groups
        return crete_qgis_groups(out_dir, wd=run_wd(out_dir))
    return []


if __name__ == "__main__":
    sys.exit(main())
