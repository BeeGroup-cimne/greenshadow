# -*- coding: utf-8 -*-
"""
greenshadow.dimensionate

PV array dimensioning: module layout, string grouping and yield.

``plan_pv_strings_in_buildings`` packs detected roof planes. PV fields and
agrivoltaics over SIGPAC parcels live in ``greenshadow.parcel_pv``
(``plan_parcel_pv_scenarios``), which lays out only the agricultural parcels
(``rural_parcels.filter_agricultural_parcels``), so roads, buildings, water,
forest and urban zones never get a layout.

Packs as many modules as will fit onto each roof plane produced by
``detect_roof_planes``, evaluates each module
against the annual solar rasters, groups the survivors into strings, and
aggregates energy and peak power per building. The survivors are whatever
clears a POA threshold set by the best-lit module of the building, so shaded
roof faces and the aprons around chimneys drop out while everything that still
earns its keep is wired, however short the last string ends up.

The scenarios follow ICAEN's criteria for the most PV a roof can take
(*Criteris per al màxim aprofitament fotovoltaic de les cobertes dels
edificis*, 2023, and its 2025 update): the most energy per m2 of roof, not the
most per module. Split by the plane's own tilt (flat below 5 deg):

- **Coplanar** on an inclined plane, whatever it faces: never a rack that
  tilts or turns the modules towards the South. The module takes the roof's
  orientation, so the plane-of-array irradiation is what the ``mode="total"``
  annual raster already measured on that surface. Rows never self-shade, so
  they are packed edge to edge; only the map footprint is foreshortened by
  cos(tilt). Faces towards the North are equipped up to 25 deg of slope.
- **Racks** on a flat plane, single orientation: aligned with the building,
  facing the side of it nearest the South rather than due South, at low tilts
  (5-15 deg; 0 deg does not wash clean), the rows spaced to stay clear of
  each other four hours around noon at the winter solstice.
- **Tents** on a flat plane, double orientation: two modules back to back
  along either axis of the building, at 10 or 15 deg, close enough to need no
  shading gap. ICAEN's first choice for a flat roof.

Because rack and tent orientations no longer match the surface, their POA is
reconstructed from the ``mode="fourier_poa"`` basis. A band along the
facades, a share of the roof, is kept clear of modules for the wind.
"""

import os
import sys
from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np
import geopandas as gpd
import pandas as pd
import rasterio
import shapely
from rasterio.features import shapes
from rasterio.transform import Affine, rowcol
from shapely.affinity import rotate
from shapely.geometry import box, shape
from shapely.ops import unary_union
from shapely.prepared import prep
try:
    from .logging_utils import tqdm
except ImportError:
    from greenshadow.logging_utils import tqdm

try:
    from .buildings_infer import _plane_coefficients, _anchor_height, _WindowedBand
    from .shader import reconstruct_poa_from_basis
    from .site_factors import LOSS_TERMS, ROOF_THERMAL, LossModel, resolve_energy_factors, weighted_chain
    from .pv_catalogue import default_module_efficiency
except ImportError:
    from greenshadow.buildings_infer import _plane_coefficients, _anchor_height, _WindowedBand
    from greenshadow.shader import reconstruct_poa_from_basis
    from greenshadow.site_factors import LOSS_TERMS, ROOF_THERMAL, LossModel, resolve_energy_factors, weighted_chain
    from greenshadow.pv_catalogue import default_module_efficiency

try:
    from shapely import contains_xy as _contains_xy
except ImportError:  # shapely < 2.0
    _contains_xy = None


# ============================================================
# MODULE SPECIFICATIONS
# ============================================================

@dataclass
class PVModuleSpec:
    """
    One commercial module size.

    ``peak_power_kw`` is optional because catalogues quote it per model rather
    than per size; when it is None the engine derives it from the area at STC
    (1 kW/m2) and the ``module_efficiency`` passed to the planner, so a
    caller can change technology without editing every spec.
    """

    name: str
    length_m: float
    width_m: float
    peak_power_kw: float = None

    @property
    def area_m2(self):
        return self.length_m * self.width_m

    def peak_kw(self, module_efficiency):
        if self.peak_power_kw is not None:
            return self.peak_power_kw
        return self.area_m2 * module_efficiency


#: The standard 1134 mm wide formats (``module_formats`` in the PV
#: catalogue): 2382 mm, agreed by nine manufacturers in 2023 for 210R wafers,
#: 2278 mm (72 x 182 cells) and 1762 mm (residential). They replaced 2.30,
#: 2.20 and 1.78 x 1.14 m in 2026-11. Their power is area x efficiency.
DEFAULT_MODULES = (
    PVModuleSpec("2382x1134", 2.382, 1.134),
    PVModuleSpec("2278x1134", 2.278, 1.134),
    PVModuleSpec("1762x1134", 1.762, 1.134),
)


# ============================================================
# SOLAR GEOMETRY
# ============================================================

def _raster_longitude(src):
    """Longitude of the centre of an open raster, degrees."""
    import pyproj

    bounds = src.bounds
    longitude, _ = pyproj.Transformer.from_crs(
        src.crs, "EPSG:4326", always_xy=True
    ).transform((bounds.left + bounds.right) / 2.0, (bounds.bottom + bounds.top) / 2.0)
    return longitude


def solar_min_altitude(latitude_deg):
    """
    Solar altitude at solar noon on the winter solstice, in degrees.

    This is the worst case a fixed rack has to clear, so it sets the inter-row
    spacing: any shallower sun angle would shade the next row, but it only does
    so around the shortest days of the year, when there is little to lose.
    """
    return 90.0 - abs(latitude_deg) - 23.45


def row_shadow_factor(latitude_deg, row_azimuth_deg, hours=4.0, min_altitude_deg=5.0):
    """
    Longest shadow a row casts behind it on the winter solstice, measured
    across the rows, per metre of the row's height, over the ``hours`` centred
    on solar noon.

    A rack row spaced by height x this factor is free of its neighbour's
    shade for those hours: four is ICAEN's design case (*Criteris per al
    màxim aprofitament fotovoltaic*, 2023, section 4.3), 0 the noon-only rule
    of ``solar_min_altitude``. The shadow is the component across the rows,
    so a row turned off the South, aligned with its building, is held to the
    sun that actually comes over it in the window. At 41.7 deg N a South row
    needs 2.51 m per metre of height, against 2.16 at noon; the share of a
    flat roof lost to the spacing comes out at 18, 30, 47 and 63 % at 5, 10,
    20 and 35 deg, where ICAEN's table 4.2 has 20, 33, 49 and 62 %.
    """
    lat = np.radians(latitude_deg)
    dec = np.radians(-23.45 if latitude_deg >= 0 else 23.45)
    steps = max(int(round(hours / 0.1)), 0) + 1
    hour_angle = np.radians(15.0 * np.linspace(-hours / 2.0, hours / 2.0, steps))
    altitude = np.arcsin(np.clip(
        np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(hour_angle), -1.0, 1.0))
    altitude = np.maximum(altitude, np.radians(min_altitude_deg))
    # Compass azimuth, from North clockwise.
    azimuth = np.arctan2(np.sin(hour_angle),
                         np.cos(hour_angle) * np.sin(lat) - np.tan(dec) * np.cos(lat)) + pi
    across = np.cos(azimuth - np.radians(row_azimuth_deg)) / np.tan(altitude)
    return float(max(across.max(), 0.0))


def building_axis_deg(outline):
    """
    The building's axis, as the azimuth in [0, 90) of one side of its
    minimum rotated rectangle: its sides face this plus multiples of 90.
    """
    if outline is None or outline.is_empty:
        return 0.0
    rectangle = shapely.minimum_rotated_rectangle(outline)
    if rectangle.geom_type != "Polygon":
        return 0.0
    corners = np.asarray(rectangle.exterior.coords)
    sides = np.diff(corners[:3], axis=0)
    dx, dy = sides[np.argmax(np.hypot(sides[:, 0], sides[:, 1]))]
    return float(np.degrees(np.arctan2(dx, dy)) % 90.0)


def _facing_azimuths(axis_deg, target_deg=180.0):
    """
    The sides of a building with axis ``axis_deg`` that face within 45 deg of
    ``target_deg`` - one, or the two either side of it on a building turned
    by 45 deg, where ICAEN leaves the choice to the use of the building.
    """
    sides = (axis_deg + 90.0 * np.arange(4)) % 360.0
    off = np.abs((sides - target_deg + 180.0) % 360.0 - 180.0)
    return tuple(float(a) for a in sides[off <= 45.0 + 0.5])


def _facade_inset(outline, fraction):
    """
    The outline shrunk until ``fraction`` of it is a band along the facades,
    and the band's width in m.
    """
    if fraction <= 0 or outline.is_empty:
        return outline, 0.0
    target = outline.area * (1.0 - fraction)
    low, high = 0.0, np.sqrt(outline.area) / 2.0
    for _ in range(16):
        middle = (low + high) / 2.0
        if outline.buffer(-middle, join_style="mitre").area > target:
            low = middle
        else:
            high = middle
    return outline.buffer(-low, join_style="mitre"), low


# ============================================================
# GRID PACKING
# ============================================================

def _grid_in_polygon(
    polygon,
    cell_u,
    cell_v,
    pitch_u,
    pitch_v,
    rotation_deg,
    phase_steps=3,
):
    """
    Lay a rotated, non-overlapping grid of cells fully inside a polygon.

    ``rotation_deg`` is the compass azimuth the grid's local +v axis should
    point along - the roof's aspect for coplanar mounting, due South for racks.
    The polygon is rotated so that axis lands on +y, an axis-aligned grid is
    generated there, and the surviving cells are rotated back. Rotating the
    polygon rather than each candidate cell is what keeps the grid coherent;
    rotating individual boxes about a fixed origin, as an earlier draft did,
    scatters them away from their intended cell.

    The grid origin is swept over ``phase_steps`` x ``phase_steps`` sub-pitch
    offsets and the arrangement with the most cells wins. A half-cell shift can
    easily be worth an extra row on a roof whose edge does not happen to align
    with the first candidate origin, and the sweep is cheap next to the
    per-module raster sampling that follows.

    Returns a list of cells in serpentine order - left to right, then right to
    left on the next row - so that consecutive modules in a string are physical
    neighbours rather than jumping the width of the roof at every row break.
    """
    if polygon.is_empty or cell_u <= 0 or cell_v <= 0:
        return []

    origin = polygon.centroid
    local = rotate(polygon, rotation_deg, origin=origin)

    if local.is_empty:
        return []

    minx, miny, maxx, maxy = local.bounds

    if maxx - minx < cell_u or maxy - miny < cell_v:
        return []

    # Every candidate cell of every phase is tested in one vectorised call:
    # a shapely box per cell was most of the planner's time. Positions are
    # accumulated exactly as a cell-by-cell walk would, so the cell edges do
    # not depend on how the loop is written.
    def walk(start, cell, pitch, stop):
        steps = []
        while start + cell <= stop + 1e-9:
            steps.append(start)
            start += pitch
        return np.asarray(steps)

    phases = []
    for step_u in range(phase_steps):
        xs = walk(minx + step_u * pitch_u / phase_steps, cell_u, pitch_u, maxx)
        for step_v in range(phase_steps):
            ys = walk(miny + step_v * pitch_v / phase_steps, cell_v, pitch_v, maxy)
            if xs.size and ys.size:
                phases.append(np.meshgrid(xs, ys))

    if not phases:
        return []

    flat_x = np.concatenate([grid_x.ravel() for grid_x, _ in phases])
    flat_y = np.concatenate([grid_y.ravel() for _, grid_y in phases])
    shapely.prepare(local)
    covered = shapely.covers(
        local, shapely.box(flat_x, flat_y, flat_x + cell_u, flat_y + cell_v)
    )

    # The first phase with the most cells wins.
    best_x = best_y = np.empty(0)
    offset = 0
    for grid_x, grid_y in phases:
        inside = covered[offset:offset + grid_x.size].reshape(grid_x.shape)
        offset += grid_x.size

        if inside.sum() <= best_x.size:
            continue

        # Serpentine: odd rows run right to left.
        inside[1::2] = inside[1::2, ::-1]
        grid_x[1::2] = grid_x[1::2, ::-1]
        best_x = grid_x[inside]
        best_y = grid_y[inside]

    if best_x.size == 0:
        return []

    # Corners as shapely.geometry.box lays them, turned back with the
    # arithmetic of shapely.affinity.rotate, so the cells are the same to
    # the last bit as rotating each box would give.
    x0, x1 = best_x, best_x + cell_u
    y0, y1 = best_y, best_y + cell_v
    corners_x = np.stack([x1, x1, x0, x0, x1], axis=1)
    corners_y = np.stack([y0, y1, y1, y0, y0], axis=1)

    angle = -rotation_deg * pi / 180.0
    cosp, sinp = cos(angle), sin(angle)
    if abs(cosp) < 2.5e-16:
        cosp = 0.0
    if abs(sinp) < 2.5e-16:
        sinp = 0.0
    ox, oy = origin.x, origin.y
    xoff = ox - ox * cosp + oy * sinp
    yoff = oy - ox * sinp - oy * cosp

    turned = np.stack([
        cosp * corners_x + -sinp * corners_y + xoff,
        sinp * corners_x + cosp * corners_y + yoff,
    ], axis=-1)

    return list(shapely.polygons(turned))


# ============================================================
# RASTER SAMPLING
# ============================================================

def _read_window(src, geometry, bands):
    """
    Read the raster block under a polygon, plus the grid it sits on.

    Returns ``(values, transform, valid)`` with ``values`` shaped (len(bands),
    h, w), or None when the polygon falls outside the raster. Reading one block
    per roof plane and sampling modules out of memory keeps the per-module cost
    to a local array reduction, rather than a masked read per module.
    """
    minx, miny, maxx, maxy = geometry.bounds

    top, left = rowcol(src.transform, minx, maxy, op=np.floor)
    bottom, right = rowcol(src.transform, maxx, miny, op=np.ceil)

    top = max(int(top) - 1, 0)
    left = max(int(left) - 1, 0)
    bottom = min(int(bottom) + 1, src.height)
    right = min(int(right) + 1, src.width)

    if bottom <= top or right <= left:
        return None

    window = rasterio.windows.Window(left, top, right - left, bottom - top)
    values = src.read(bands, window=window).astype(np.float32)

    transform = src.transform * Affine.translation(left, top)

    valid = np.ones(values.shape[1:], dtype=bool)
    if src.nodata is not None:
        valid &= ~np.any(np.isclose(values, src.nodata), axis=0)
    valid &= ~np.any(~np.isfinite(values), axis=0)

    return values, transform, valid


def _pixel_centres(transform, shape_hw):
    height, width = shape_hw
    xs = transform.c + (np.arange(width) + 0.5) * transform.a
    ys = transform.f + (np.arange(height) + 0.5) * transform.e
    return np.meshgrid(xs, ys)


def _polygon_pixel_mask(geometry, grid_x, grid_y):
    """
    Boolean mask of pixel centres falling inside a polygon.
    """
    if _contains_xy is not None:
        return _contains_xy(geometry, grid_x, grid_y)

    prepared = prep(geometry)
    flat_x = grid_x.ravel()
    flat_y = grid_y.ravel()
    from shapely.geometry import Point
    inside = np.fromiter(
        (prepared.contains(Point(x, y)) for x, y in zip(flat_x, flat_y)),
        dtype=bool,
        count=flat_x.size,
    )
    return inside.reshape(grid_x.shape)


def _sample_cells(cells, values, transform, valid):
    """
    Per-cell mean of every band, shaped (len(cells), n_bands).

    A cell whose pixel centres are all nodata - or which is smaller than a
    pixel and catches no centre at all - falls back to the nearest pixel, and
    reports NaN only when that is invalid too.
    """
    n_bands = values.shape[0]
    height, width = values.shape[1:]

    grid_x, grid_y = _pixel_centres(transform, (height, width))

    out = np.full((len(cells), n_bands), np.nan, dtype=np.float64)

    for index, cell in enumerate(cells):
        minx, miny, maxx, maxy = cell.bounds

        top, left = rowcol(transform, minx, maxy, op=np.floor)
        bottom, right = rowcol(transform, maxx, miny, op=np.ceil)

        top = max(int(top), 0)
        left = max(int(left), 0)
        bottom = min(int(bottom) + 1, height)
        right = min(int(right) + 1, width)

        if bottom <= top or right <= left:
            continue

        sub_x = grid_x[top:bottom, left:right]
        sub_y = grid_y[top:bottom, left:right]

        inside = _polygon_pixel_mask(cell, sub_x, sub_y)
        inside &= valid[top:bottom, left:right]

        if inside.any():
            block = values[:, top:bottom, left:right]
            out[index] = [np.mean(band[inside]) for band in block]
            continue

        row, col = rowcol(transform, cell.centroid.x, cell.centroid.y)
        row = min(max(int(row), 0), height - 1)
        col = min(max(int(col), 0), width - 1)
        if valid[row, col]:
            out[index] = values[:, row, col]

    return out


# ============================================================
# OBSTACLES
# ============================================================

def _obstacle_geometry(
    geometry,
    tilt_deg,
    azimuth_deg,
    dsm,
    dsm_transform,
    dsm_nodata,
    residual_m,
):
    """
    Polygons of everything sticking out of (or sunk into) the fitted roof plane.

    Chimneys, aerials, air-conditioning units, skylights and dormers all show up
    as DSM pixels that sit further than ``residual_m`` from the plane the
    detector fitted. The plane's orientation comes from the tilt and azimuth the
    detector already reported, and its height from the same median-vote anchor
    ``roofs_3d`` uses, so this agrees with the 3D view by construction.

    Returns None when the plane cannot be anchored, which means no obstacle
    information rather than no obstacles.
    """
    a, b = _plane_coefficients(tilt_deg, azimuth_deg)
    c = _anchor_height(geometry, a, b, dsm, dsm_transform, dsm_nodata)

    if c is None:
        return None

    minx, miny, maxx, maxy = geometry.bounds

    top, left = rowcol(dsm_transform, minx, maxy, op=np.floor)
    bottom, right = rowcol(dsm_transform, maxx, miny, op=np.ceil)

    top = max(int(top), 0)
    left = max(int(left), 0)
    bottom = min(int(bottom) + 1, dsm.shape[0])
    right = min(int(right) + 1, dsm.shape[1])

    if bottom <= top or right <= left:
        return None

    block = dsm[top:bottom, left:right]
    transform = dsm_transform * Affine.translation(left, top)

    grid_x, grid_y = _pixel_centres(transform, block.shape)

    finite = np.isfinite(block)
    if dsm_nodata is not None:
        finite &= ~np.isclose(block, dsm_nodata)

    inside = _polygon_pixel_mask(geometry, grid_x, grid_y) & finite
    if not inside.any():
        return None

    residual = np.abs(block - (a * grid_x + b * grid_y + c))
    flagged = inside & (residual > residual_m)

    if not flagged.any():
        return None

    pixel_size = max(abs(transform.a), abs(transform.e))

    parts = [
        shape(geom).buffer(pixel_size * 0.5)
        for geom, _ in shapes(
            flagged.astype(np.uint8),
            mask=flagged,
            transform=transform,
        )
    ]

    if not parts:
        return None

    return unary_union(parts)


# ============================================================
# PER-PLANE LAYOUT
# ============================================================

def _scenario_label(mount, tilt_deg):
    """
    Key identifying one mounting geometry across the whole municipality.

    ``"coplanar"`` covers every module laid flush with its roof plane, whatever
    that plane's own tilt and azimuth: the defining property is that the panel
    and the surface agree, so the ``mode="total"`` raster already measures its
    POA. Racks and tents are keyed by their tilt - ``"rack_10"``,
    ``"tent_10"`` - which is the same on every flat roof of the run; their
    azimuth follows each building and is in the modules' ``azimuth_deg``.
    """
    if mount == "coplanar":
        return "coplanar"
    return f"{mount}_{float(tilt_deg):02.0f}"


def _scenario_sort_key(scenario):
    """
    Order scenarios for output: coplanar first, then racks and tents by tilt,
    best last.
    """
    if scenario == "coplanar":
        return (0, "", 0.0)
    if scenario == "best":
        return (2, "", 0.0)

    name, _, tilt = scenario.rpartition("_")

    try:
        return (1, name, float(tilt))
    except ValueError:
        return (1, scenario, 0.0)


BEST_SCENARIO = "best"


def write_scenario_layers(modules_gdf, output_path, *, layer_prefix="poa_"):
    """
    Write one GeoPackage layer per scenario.

    The planner keeps every mounting geometry it costed, so the natural shape
    of the output is a stack of comparable layers - ``poa_coplanar``,
    ``poa_rack_05``, ``poa_rack_10`` ... - rather than one table a reader has
    to filter. ``poa_best`` holds the per-plane optimum, which is the layer to
    open when the question is how much this municipality could actually build.

    The file is rewritten from scratch, so a scenario that disappears between
    runs does not survive as a stale layer.

    Returns the list of layer names written.
    """
    import os

    if os.path.exists(output_path):
        os.remove(output_path)

    if modules_gdf.empty:
        layer = f"{layer_prefix}{BEST_SCENARIO}"
        modules_gdf.to_file(output_path, driver="GPKG", layer=layer)
        return [layer]

    written = []

    for scenario in sorted(modules_gdf["scenario"].unique(), key=_scenario_sort_key):

        subset = modules_gdf[modules_gdf["scenario"] == scenario]

        if subset.empty:
            continue

        layer = f"{layer_prefix}{scenario}"

        subset.to_file(
            output_path,
            driver="GPKG",
            layer=layer,
            mode="a" if written else "w",
        )
        written.append(layer)

    return written



def _layout_variants(plane, module, config):
    """
    Enumerate the candidate arrangements for one plane and one module size.

    Yields ``(mount, tilt_deg, azimuth_deg, orientation, cell_u, cell_v,
    pitch_u, pitch_v)``. An inclined plane has two candidates, one per module
    orientation; a flat plane has two per candidate tilt of a rack
    (``flat_tilts``) and side of the building it faces, and two per tilt of a
    tent (``tent_tilts``) and axis of the building its ridge follows, whose
    cell is the whole tent. ``azimuth_deg`` is the rack's, or the tent's
    ridge.
    """
    orientations = (
        ("portrait", module.width_m, module.length_m),
        ("landscape", module.length_m, module.width_m),
    )
    # dim_u runs along the row - along the ridge of a tent - and dim_v up the
    # slope of the module.

    if plane["mount"] == "coplanar":
        tilt = plane["tilt_deg"]
        cos_tilt = np.cos(np.radians(tilt))

        for name, dim_u, dim_v in orientations:
            yield (
                "coplanar",
                tilt,
                plane["azimuth_deg"],
                name,
                dim_u,
                dim_v * cos_tilt,
                dim_u + config["module_gap_m"],
                dim_v * cos_tilt + config["row_gap_m"],
            )
        return

    # Racks and ridges follow the building (ICAEN: up to 10 % more modules
    # than turning them due South, which more than makes up for the worse
    # orientation), unless flat_azimuth_deg fixes them.
    fixed = config["flat_azimuth_deg"]
    axis = plane["axis_deg"]
    rack_azimuths = (fixed,) if fixed is not None else _facing_azimuths(axis)
    ridges = (fixed,) if fixed is not None else (axis, axis + 90.0)

    for azimuth in rack_azimuths:
        if config["row_shading_altitude_deg"] is not None:
            shadow = 1.0 / np.tan(np.radians(max(config["row_shading_altitude_deg"], 5.0)))
        else:
            shadow = row_shadow_factor(config["latitude_deg"], azimuth,
                                       config["row_shading_hours"])

        for tilt in config["flat_tilts"]:
            cos_tilt = np.cos(np.radians(tilt))
            sin_tilt = np.sin(np.radians(tilt))

            for name, dim_u, dim_v in orientations:
                footprint_v = dim_v * cos_tilt
                shadow_v = dim_v * sin_tilt * shadow

                yield (
                    "rack",
                    float(tilt),
                    float(azimuth),
                    name,
                    dim_u,
                    footprint_v,
                    dim_u + config["module_gap_m"],
                    footprint_v + shadow_v + config["row_gap_m"],
                )

    # Tents: two modules back to back on a ridge, the tents side by side with
    # a maintenance aisle every few of them, spread as an even gap (ICAEN: 5-8
    # % of the area in aisles). A cell is one tent; _plan_plane splits it
    # into its two faces. Below 20 deg they throw no shadow on the next tent
    # worth a gap. Either axis of the building does, ICAEN finds, as well as
    # the other: the one that fits more wins.
    aisle = config["tent_aisle_m"] / max(config["tents_per_aisle"], 1)
    for ridge in ridges:
        for tilt in config["tent_tilts"]:
            cos_tilt = np.cos(np.radians(tilt))
            for name, dim_u, dim_v in orientations:
                tent_u = 2.0 * dim_v * cos_tilt
                yield (
                    "tent",
                    float(tilt),
                    float(ridge) % 360.0,
                    name,
                    tent_u,
                    dim_u,
                    tent_u + aisle,
                    dim_u + config["module_gap_m"],
                )


def _tent_faces(tents, grid_azimuth_deg):
    """
    Split each tent cell into its two modules: ``(faces, azimuths)``, the
    face to the left of the ridge (East of a North-South one) first.

    The cells come from ``_grid_in_polygon`` with their local +v axis on
    ``grid_azimuth_deg``; the ridge runs along it, so the faces look at
    ``grid_azimuth_deg -/+ 90``.
    """
    east_azimuth = (grid_azimuth_deg - 90.0) % 360.0
    west_azimuth = (grid_azimuth_deg + 90.0) % 360.0
    east_vector = np.array([np.sin(np.radians(east_azimuth)),
                            np.cos(np.radians(east_azimuth))])
    faces, azimuths = [], []
    for tent in tents:
        # Corners as _grid_in_polygon lays them: (x1, y0), (x1, y1),
        # (x0, y1), (x0, y0) in the cell's own frame; the ridge joins the
        # middles of the two short sides.
        c0, c1, c2, c3 = np.asarray(tent.exterior.coords)[:4]
        top, bottom = (c1 + c2) / 2.0, (c0 + c3) / 2.0
        one = shapely.Polygon([c0, c1, top, bottom])
        other = shapely.Polygon([bottom, top, c2, c3])
        one_east = np.dot((c0 + c1) / 2.0 - (c2 + c3) / 2.0, east_vector) > 0
        faces.extend((one, other) if one_east else (other, one))
        azimuths.extend((east_azimuth, west_azimuth))
    return faces, np.asarray(azimuths)


def _plan_plane(plane, module, config):
    """
    Every arrangement of one module size on one roof plane, keyed by scenario.

    Returns ``{scenario: [variant, ...]}``, where a variant is one packing -
    portrait or landscape - carrying its unfiltered ``records`` and the best
    ``poa_kwh_m2`` it reached. Nothing is discarded and no variant is chosen
    here: both the shading filter and the portrait/landscape decision need the
    building-wide POA maximum, which only the caller knows once every plane of
    the building has been laid out. ``_select_variant`` applies them.
    """
    buildable = plane["buildable"]

    if buildable.is_empty:
        return {}

    scenarios = {}

    for (
        mount,
        tilt_deg,
        azimuth_deg,
        orientation,
        cell_u,
        cell_v,
        pitch_u,
        pitch_v,
    ) in _layout_variants(plane, module, config):

        cells = _grid_in_polygon(
            buildable,
            cell_u,
            cell_v,
            pitch_u,
            pitch_v,
            azimuth_deg,
            phase_steps=config["phase_steps"],
        )

        if not cells:
            continue

        if mount == "tent":
            cells, azimuths = _tent_faces(cells, azimuth_deg)
        else:
            azimuths = np.full(len(cells), float(azimuth_deg))

        means = _sample_cells(
            cells,
            plane["values"],
            plane["transform"],
            plane["valid"],
        )

        if mount == "coplanar":
            poa_wh_m2 = means[:, 0]
        else:
            poa_wh_m2 = reconstruct_poa_from_basis(
                means[:, 0],
                means[:, 1],
                means[:, 2],
                means[:, 3],
                means[:, 4],
                tilt_deg=tilt_deg,
                azimuth_deg=azimuths,
                albedo=config["albedo"],
            )

        keep = np.isfinite(poa_wh_m2) & (poa_wh_m2 > 0)
        if not keep.any():
            continue

        area_m2 = module.area_m2
        peak_kw = module.peak_kw(config["module_efficiency"])

        # Losses up to the inverter's output and the AC cable, for this
        # orientation; the transformer and the line, if any, are the whole
        # building's (_plan_building).
        plant_factor = np.array([
            config["factors"].plant("fixed", tilt_deg, azimuth, ROOF_THERMAL[mount])
            for azimuth in azimuths
        ])

        energy = (
            poa_wh_m2
            * area_m2
            * config["module_efficiency"]
            * plant_factor
            / 1000.0
        )

        scenario = _scenario_label(mount, tilt_deg)

        records = []
        for index, cell in enumerate(cells):
            if not keep[index]:
                continue

            records.append({
                "scenario": scenario,
                "plane_id": plane["plane_id"],
                "module_name": module.name,
                "module_length_m": module.length_m,
                "module_width_m": module.width_m,
                "orientation": orientation,
                "mount": mount,
                "tilt_deg": float(tilt_deg),
                "azimuth_deg": float(azimuths[index]),
                "row_pitch_m": float(pitch_u if mount == "tent" else pitch_v),
                "area_m2": area_m2,
                "poa_kwh_m2": float(poa_wh_m2[index]) / 1000.0,
                "energy_kwh": float(energy[index]),
                "peak_kw": peak_kw,
                "pr_equivalent": float(plant_factor[index]),
                "geometry": cell,
            })

        if not records:
            continue

        scenarios.setdefault(scenario, []).append({
            "records": records,
            "poa_max": float(np.nanmax(poa_wh_m2[keep])) / 1000.0,
        })

    return scenarios


def _select_variant(variants, threshold, config):
    """
    Drop the shaded modules of each packing, then keep the packing that wins.

    ``threshold`` is an absolute POA in kWh/m2, derived by the caller from the
    best module anywhere on the building, so a plane the neighbours overshadow
    all winter - or the skirt of roof a chimney darkens - is measured against
    the roof's own best spot rather than against its local best, which on a bad
    plane would be nearly as bad. Filtering before the portrait/landscape
    comparison matters: the denser packing is only the better one if its extra
    modules survive the filter.
    """
    best = None

    for variant in variants:

        records = [
            record for record in variant["records"]
            if record["poa_kwh_m2"] >= threshold
        ]

        if not records:
            continue

        total = float(sum(record["energy_kwh"] for record in records))
        peak_kw = records[0]["peak_kw"]

        if config["objective"] == "specific_yield":
            # Per-kWp yield ignores how many modules fit, so it picks the tilt
            # that makes each module work hardest - the right objective when the
            # modules and inverter, not the roof, are the scarce resource.
            score = total / (peak_kw * len(records))
        else:
            score = total

        if best is None or score > best["score"]:
            best = {
                "records": records,
                "energy_kwh": total,
                "score": score,
            }

    return best


def _assign_strings(records, string_size, min_string_size, next_string_id):
    """
    Chunk a plane's modules into strings.

    The records arrive in the serpentine order ``_grid_in_polygon`` produced, so
    each chunk is a run of physical neighbours. Strings are unlimited in number
    and, at the default ``min_string_size`` of 1, the trailing remainder is
    wired as its own short string instead of being thrown away: the modules
    that reach this point have already passed the POA filter, so every one of
    them earns its energy and none is worth discarding to keep the string
    lengths uniform. Raising ``min_string_size`` brings the old behaviour back.

    ``string_size=None`` switches the electrical grouping off: the plane's
    modules become a single string, which is the right shape when the question
    is how much a roof can hold rather than how it would be wired.
    """
    if string_size is None:
        for record in records:
            record["string_id"] = next_string_id
        return records, next_string_id + 1

    kept = []

    for start in range(0, len(records), string_size):
        chunk = records[start:start + string_size]

        if len(chunk) < min_string_size:
            break

        for record in chunk:
            record["string_id"] = next_string_id
            kept.append(record)

        next_string_id += 1

    return kept, next_string_id


# ============================================================
# MAIN ENGINE
# ============================================================

def plan_pv_strings_in_buildings(
    roof_planes,
    *,
    poa_basis_path=None,
    annual_energy_path=None,
    dsm_path=None,
    building_id_column="part_id",
    plane_id_column="plane_id",
    tilt_column="tilt_deg",
    azimuth_column="azimuth_deg",
    modules=DEFAULT_MODULES,
    module_efficiency=None,
    performance_ratio=None,
    losses=None,
    weather_df=None,
    weather_bands=None,
    site_factors=None,
    irradiance_decomposition="disc",
    weather_years=None,
    site_factors_path=None,
    flat_slope_threshold_deg=5.0,
    flat_tilts=(5, 10, 15),
    flat_azimuth_deg=None,
    tent_tilts=(10, 15),
    tent_aisle_m=0.6,
    tents_per_aisle=4,
    allowed_azimuth_range=(90.0, 270.0),
    north_max_tilt_deg=25.0,
    latitude_deg=None,
    row_shading_hours=4.0,
    row_shading_altitude_deg=None,
    facade_clear_fraction=0.05,
    setback_m=0.3,
    module_gap_m=0.02,
    row_gap_m=0.02,
    obstacle_residual_m=0.15,
    buildable_areas=None,
    phase_steps=3,
    string_size=18,
    min_string_size=1,
    min_poa_ratio=0.7,
    albedo=0.2,
    objective="energy",
    min_plane_area_m2=5.0,
    output_path=None,
    output_summary_path=None,
    layer_prefix="poa_",
    progress=False,
    n_workers=None,
):
    """
    Plan PV strings over detected roof planes and aggregate them per building.

    Every mounting geometry that was costed survives into the output as its own
    **scenario**, rather than being optimised away: ``"coplanar"`` for modules
    laid flush with an inclined roof, ``"rack_05"`` ... ``"rack_15"`` and
    ``"tent_10"``, ``"tent_15"`` for racks and tents on a flat one, and
    ``"best"`` for the per-plane optimum. They are
    written as one GeoPackage layer each, so the scenarios can be compared in
    GIS side by side.

    A scenario only appears on the planes that can host it. ``"coplanar"``
    covers the inclined planes and the rack scenarios cover the flat ones, so
    on a building with both, no single rack layer accounts for the whole roof -
    ``"best"`` is the only layer that does.

    Parameters
    ----------
    roof_planes : GeoDataFrame or str
        Roof planes from ``detect_roof_planes``,
        ideally after ``regularize_roof_planes``. A path to the GeoPackage is
        accepted. The per-plane ``tilt_deg`` / ``azimuth_deg`` columns are read
        directly and are in **degrees**; do not substitute the slope/aspect
        GeoTIFFs, which the digital-model builder writes in **radians**.
    poa_basis_path : str, optional
        Raster written by ``compute_surface_solar_energy(mode="fourier_poa")``.
        Required only when the input contains flat planes, because racks are the
        only case where the panel orientation differs from the surface.
    annual_energy_path : str, optional
        Raster written by ``compute_surface_solar_energy(mode="total")``. Bands
        1 and 2 already measure direct and diffuse energy *on the roof surface*,
        which is exactly the plane-of-array irradiation a coplanar module sees.
        Required only when the input contains inclined planes.
    dsm_path : str, optional
        Refined roof DSM the planes were fitted to. Used to find roof clutter;
        when omitted, only the edge setback constrains the layout.
    building_id_column : str, default="part_id"
        Column grouping planes into buildings. The module size is chosen once
        per building, so that a single building is not fitted with three
        different module models.
    modules : sequence of PVModuleSpec, default=DEFAULT_MODULES
        Candidate sizes. Each is evaluated across the whole building and the
        best-yielding one is kept.
    module_efficiency : float, optional
        Module efficiency at STC, used both for energy and - where a spec does
        not quote one - for peak power. Defaults to the catalogue's TOPCon
        efficiency (0.23; it was 0.21 before the catalogue).
    performance_ratio : float, optional
        Deprecated: one factor for every loss between the array and the
        meter, as before the loss chain (0.80 was the default). When given it
        replaces the chain below, with a ``DeprecationWarning``.
    losses : LossModel, optional
        The loss chain (``greenshadow.site_factors``): soiling, incidence
        angle, temperature, LID, mismatch, cables, inverter, clipping,
        availability, and - on a building whose AC power is over the
        low-voltage limit - the transformer and the medium-voltage line.
        Defaults to ``LossModel(inverter_class="auto")``: small string
        inverters on a building up to 30 kW AC, large ones above.
    weather_df : DataFrame, optional
        Hourly weather of ``weather.load_ERA5Land*``, from which the
        incidence-angle, temperature, clipping and cable factors of the site
        are worked out per orientation class (``compute_site_loss_factors``,
        coplanar modules as semi-integrated, racks as free-standing). Without
        it, and without ``site_factors``, those are the catalogue's
        constants.
    weather_bands : list of dict, optional
        The weather of each elevation band of the buildings
        (``site_factors.compute_banded_site_loss_factors``): the losses are
        worked out per band, each building taking the band of its planes'
        ``elevation_m``.
    site_factors : DataFrame, optional
        A ``compute_site_loss_factors`` table to use instead of ``weather_df``;
        one with elevation bands (``compute_banded_site_loss_factors``) gives
        each building the band of its planes' ``elevation_m``.
    irradiance_decomposition : str, default="disc"
        How the weather's GHI is split, as in the solar tables.
    weather_years : sequence of int, optional
        Years of the weather to use; every complete one by default.
    site_factors_path : str, optional
        CSV the site factors used are written to.
    flat_slope_threshold_deg : float, default=5.0
        Below this tilt a plane counts as flat and gets racks and tents; above
        it, modules flush with the roof (ICAEN's split, as its criteria).
    flat_tilts : sequence of float, default=(5, 10, 15)
        Rack tilts swept on flat planes, as scenarios ``rack_05`` ...
        ICAEN: as low as will wash clean in the rain, 5 deg, and ideally
        about 10; the extra spacing of a steeper rack costs more modules than
        its yield per module gains, and 35 deg, the classic optimum, is the
        worst choice per m2 and per euro. 0 is no longer swept: flat modules
        do not wash clean.
    flat_azimuth_deg : float, optional
        By default the racks face the side of their building nearest the
        South (both sides of a building turned 45 deg) and the tents follow
        either axis of it, ICAEN's alignment with the roof. A value turns every
        rack to that azimuth - 180 due South, as before 2026-11 - and runs
        every ridge along it.
    tent_tilts : sequence of float, default=(10, 15)
        Tilts of the tents swept on flat planes, as scenarios ``tent_10``,
        ``tent_15``: two modules back to back on a ridge, the tents side by
        side, ICAEN's double orientation (standard structures stop at 15 deg,
        and at 20 the tents begin to shade each other). () leaves them out.
    tent_aisle_m, tents_per_aisle : float, int, default=0.6, 4
        A maintenance aisle of ``tent_aisle_m`` every ``tents_per_aisle``
        tents, laid as an even gap: about 7 % of the array, within ICAEN's
        5-8 %. Racks need none; their row spacing is wider.
    allowed_azimuth_range : tuple of float or None, default=(90.0, 270.0)
        Inclined planes facing this window - East through South to West -
        are equipped at any slope; the rest only up to
        ``north_max_tilt_deg``. None keeps every orientation and slope, and
        lets the POA each module reports carry that judgement instead.
    north_max_tilt_deg : float or None, default=25.0
        Slope up to which a plane facing outside ``allowed_azimuth_range``
        is still equipped: ICAEN finds a North roof of 20-25 deg yields over
        1,000 equivalent hours in Catalonia, more than a South one in
        Germany. None refuses those planes whatever their slope.
    latitude_deg : float, optional
        Site latitude, used for the inter-row spacing. Taken from the raster
        centre when omitted.
    row_shading_hours : float, default=4.0
        Hours around noon at the winter solstice in which no rack row may
        shade the next, ICAEN's design case (``row_shadow_factor``).
    row_shading_altitude_deg : float, optional
        A sun altitude to clear instead, as before 2026-11 (then
        ``solar_min_altitude``, winter-solstice noon), whatever the rows face.
    facade_clear_fraction : float, default=0.05
        Share of each building's roof kept clear of modules as a band along
        its facades, against the turbulence of the wind at the edge: ICAEN
        reckons 5-10 %. The band is of even width, about 0.1 m on a house
        and 1 m on a large warehouse; it comes on top of ``setback_m`` or of
        the edge setback of ``buildable_areas``, whichever is wider. 0
        leaves it out.
    setback_m : float, default=0.3
        Margin kept clear inside every roof edge, for access and wind uplift.
    obstacle_residual_m : float or None, default=0.15
        A DSM pixel this far from the fitted plane is treated as clutter and
        excluded. Loose enough to tolerate the detector's own planarity error,
        tight enough to catch a chimney. None skips this cut.
    buildable_areas : GeoDataFrame, optional
        The area each plane may hold modules on, already net of obstacles and
        setbacks - the ``usable_area`` of ``roof_obstacles.fuse_obstacles`` -
        keyed by ``building_id_column`` and ``plane_id_column``. When given,
        it replaces ``setback_m`` and the ``obstacle_residual_m`` cut, and a
        plane without a row in it gets no modules. The roof area reported
        is still the whole plane's.
    string_size : int or None, default=18
        Modules per string. The number of strings is not capped: the roof takes
        as many as its surviving modules fill. None wires each plane as a
        single string, which drops the electrical grouping altogether: no
        module is ever left out for failing to fill a chunk.
    min_string_size : int, default=1
        Shortest acceptable string. At 1 nothing is discarded and a plane's
        trailing modules become a short string of their own, which is what
        maximises the energy taken off the roof. Raise it - to half
        ``string_size``, say - to refuse stunted strings instead.
    min_poa_ratio : float or None, default=0.7
        A module is dropped when its annual POA is below this fraction of the
        best module **on the whole building**, not merely of the best on its own
        plane. One threshold per building is what makes the filter discriminate:
        it removes the skirt of roof a chimney or an antenna darkens, and the
        faces a neighbouring block overshadows all winter, rather than keeping
        the least bad modules of a hopeless plane just because its neighbours
        are equally shaded. Within a scenario layer the reference is that
        scenario's best module on the building; ``"best"``, which lets each
        plane choose its own mounting, is measured against the best module the
        building reaches under any mounting. 0 or None keeps every module that
        receives any light at all.
    objective : {"energy", "specific_yield"}, default="energy"
        What the tilt and orientation sweep maximises. ``"energy"`` takes the
        most annual kWh off the whole roof, which on a flat roof usually means
        laying the modules flat: tilting lifts the yield per module by roughly a
        fifth at mid latitudes but the no-shading row pitch costs far more than
        that in module count. ``"specific_yield"`` maximises kWh per kWp
        instead, which is what to use when the modules and the inverter rather
        than the roof area are the binding constraint.
    output_path : str, optional
        GeoPackage for the module geometries, written one layer per scenario.
    output_summary_path : str, optional
        CSV for the per-building, per-scenario summary.
    layer_prefix : str, default="poa_"
        Prefix for the GeoPackage layer names, so the scenarios sort together
        in the layer list: ``poa_coplanar``, ``poa_south_05``, ``poa_best``.
    progress : bool, default=False
        Show a progress bar over the buildings.
    n_workers : int, optional
        Buildings planned at once, in forked processes (default: one per
        CPU). The output does not depend on it.

    Returns
    -------
    tuple
        ``(modules_gdf, building_summary)``, both **long** tables carrying a
        ``scenario`` column: a building appears once per scenario it supports.
        Summing energy or peak power across the whole frame therefore counts
        the same roof several times - filter to one scenario, usually
        ``scenario == "best"``, before aggregating. Files are written only when
        the corresponding output path is given. All areas in the summary are
        measured on the roof surface rather than in map projection, so a
        pitched roof is not under-reported and ``coverage_ratio`` never exceeds
        1.
    """
    if objective not in {"energy", "specific_yield"}:
        raise ValueError("objective must be 'energy' or 'specific_yield'")

    if isinstance(roof_planes, str):
        roof_planes = gpd.read_file(roof_planes)

    planes = roof_planes.copy()

    if min_string_size is None:
        min_string_size = 1

    columns = [
        "scenario",
        building_id_column,
        plane_id_column,
        "module_name",
        "module_length_m",
        "module_width_m",
        "orientation",
        "mount",
        "tilt_deg",
        "azimuth_deg",
        "row_pitch_m",
        "string_id",
        "area_m2",
        "poa_kwh_m2",
        "energy_kwh",
        "peak_kw",
        "pr_equivalent",
    ]

    summary_columns = [
        "scenario",
        building_id_column,
        "module_name",
        "n_modules",
        "n_strings",
        "peak_kw",
        "energy_kwh",
        "specific_yield_kwh_kwp",
        "roof_area_m2",
        "buildable_area_m2",
        "module_area_m2",
        "coverage_ratio",
        "p_ac_kw",
        "pr_equivalent",
    ] + [f"loss_{term}" for term in LOSS_TERMS]

    if planes.empty:
        empty = gpd.GeoDataFrame(
            {column: [] for column in columns},
            geometry=[],
            crs=planes.crs,
        )
        return empty, pd.DataFrame(columns=summary_columns)

    planes["mount"] = np.where(
        planes[tilt_column] < flat_slope_threshold_deg, "rack", "coplanar"
    )

    if allowed_azimuth_range is None:
        # No orientation is refused: even a North face is reported, and the
        # POA it earns says for itself whether it is worth equipping.
        usable = pd.Series(True, index=planes.index)
    else:
        # ICAEN: every pitched roof takes modules flush with it, the faces
        # towards the North too as long as they are not too steep.
        low, high = allowed_azimuth_range
        usable = (planes["mount"] == "rack") | (
            (planes[azimuth_column] >= low) & (planes[azimuth_column] <= high)
        )
        if north_max_tilt_deg is not None:
            usable |= planes[tilt_column] <= north_max_tilt_deg
    usable &= planes.geometry.area >= min_plane_area_m2

    # The whole roof of each building, every plane of it, for its axis and
    # the band along its facades.
    roofs = {
        building: list(geometries)
        for building, geometries in planes.geometry.groupby(planes[building_id_column], sort=False)
    }
    planes = planes[usable]

    needs_basis = (planes["mount"] == "rack").any()
    needs_total = (planes["mount"] == "coplanar").any()

    if needs_basis and poa_basis_path is None:
        raise ValueError(
            "poa_basis_path is required: the input contains flat planes, whose "
            "racks need the fourier_poa basis to be costed at a tilt that "
            "differs from the roof surface"
        )
    if needs_total and annual_energy_path is None:
        raise ValueError(
            "annual_energy_path is required: the input contains inclined "
            "planes, whose coplanar modules are costed from the mode='total' "
            "annual raster"
        )

    basis_src = rasterio.open(poa_basis_path) if needs_basis else None
    total_src = rasterio.open(annual_energy_path) if needs_total else None

    reference = basis_src or total_src

    if latitude_deg is None:
        import pyproj

        bounds = reference.bounds
        transformer = pyproj.Transformer.from_crs(
            reference.crs, "EPSG:4326", always_xy=True
        )
        _, latitude_deg = transformer.transform(
            (bounds.left + bounds.right) / 2.0,
            (bounds.bottom + bounds.top) / 2.0,
        )

    if module_efficiency is None:
        module_efficiency = default_module_efficiency()

    factors = resolve_energy_factors(
        losses=losses or LossModel(inverter_class="auto"),
        performance_ratio=performance_ratio,
        site_factors=site_factors,
        weather_df=weather_df,
        weather_bands=weather_bands,
        latitude_deg=latitude_deg,
        longitude_deg=_raster_longitude(reference),
        decomposition=irradiance_decomposition,
        years=weather_years,
        albedo=albedo,
        cache_path=site_factors_path,
    )

    config = {
        "module_efficiency": module_efficiency,
        "factors": factors,
        "flat_tilts": tuple(flat_tilts),
        "flat_azimuth_deg": None if flat_azimuth_deg is None else float(flat_azimuth_deg),
        "tent_tilts": tuple(tent_tilts or ()),
        "tent_aisle_m": float(tent_aisle_m),
        "tents_per_aisle": int(tents_per_aisle),
        "latitude_deg": float(latitude_deg),
        "row_shading_hours": float(row_shading_hours),
        "row_shading_altitude_deg": (None if row_shading_altitude_deg is None
                                     else float(row_shading_altitude_deg)),
        "module_gap_m": module_gap_m,
        "row_gap_m": row_gap_m,
        "min_poa_ratio": 0.0 if min_poa_ratio is None else float(min_poa_ratio),
        "albedo": albedo,
        "phase_steps": phase_steps,
        "objective": objective,
    }

    dsm_transform = None
    dsm_nodata = None
    if dsm_path is not None:
        # Only its grid here: each process reads the windows under the planes
        # it plans, rather than the whole raster - 4 GB at 0.2 m on a
        # municipality - being loaded up front.
        with rasterio.open(dsm_path) as src:
            dsm_transform = src.transform
            dsm_nodata = src.nodata

    total_pixel_area = (
        abs(total_src.transform.a * total_src.transform.e) if total_src else None
    )

    all_records = []
    summary_rows = []

    global _PLAN_JOB
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    groups = list(planes.groupby(building_id_column, sort=False))

    _PLAN_JOB = {
        "groups": groups,
        "basis_path": poa_basis_path if needs_basis else None,
        "total_path": annual_energy_path if needs_total else None,
        "tilt_column": tilt_column,
        "azimuth_column": azimuth_column,
        "plane_id_column": plane_id_column,
        "building_id_column": building_id_column,
        "setback_m": setback_m,
        "obstacle_residual_m": obstacle_residual_m,
        "buildable": _buildable_lookup(buildable_areas, building_id_column, plane_id_column),
        "roofs": roofs,
        "facade_clear_fraction": float(facade_clear_fraction or 0.0),
        "dsm_path": dsm_path,
        "dsm_transform": dsm_transform,
        "dsm_nodata": dsm_nodata,
        "total_pixel_area": total_pixel_area,
        "modules": modules,
        "config": config,
        "string_size": string_size,
        "min_string_size": min_string_size,
        "objective": objective,
    }

    if n_workers is None:
        n_workers = os.cpu_count() or 1
    n_workers = max(1, min(n_workers, len(groups)))
    can_fork = sys.platform.startswith("linux") and "fork" in mp.get_all_start_methods()

    # Buildings are independent, so they are spread over forked processes
    # and come back in order: the output does not depend on n_workers.
    pool = None
    try:
        if n_workers == 1 or not can_fork:
            results = map(_plan_building, range(len(groups)))
        else:
            pool = ProcessPoolExecutor(n_workers, mp_context=mp.get_context("fork"))
            results = pool.map(
                _plan_building, range(len(groups)),
                chunksize=max(1, min(8, len(groups) // (n_workers * 8)))
            )
        if progress:
            results = tqdm(results, total=len(groups), desc="Planning PV strings", unit="building")
        for building_records, building_summary in results:
            all_records.extend(building_records)
            summary_rows.extend(building_summary)
    finally:
        if pool is not None:
            pool.shutdown()
        _close_plan_sources()
        _PLAN_JOB = None

    if basis_src is not None:
        basis_src.close()
    if total_src is not None:
        total_src.close()

    if all_records:
        geometries = [record.pop("geometry") for record in all_records]
        modules_gdf = gpd.GeoDataFrame(
            all_records, geometry=geometries, crs=roof_planes.crs
        )[columns + ["geometry"]]
        building_summary = pd.DataFrame(summary_rows)[summary_columns]
    else:
        modules_gdf = gpd.GeoDataFrame(
            {column: [] for column in columns},
            geometry=[],
            crs=roof_planes.crs,
        )
        building_summary = pd.DataFrame(columns=summary_columns)

    if output_path is not None:
        write_scenario_layers(modules_gdf, output_path, layer_prefix=layer_prefix)

    if output_summary_path is not None:
        building_summary.to_csv(output_summary_path, index=False)

    return modules_gdf, building_summary



def _plan_building(k):
    """
    One building's modules and summary rows, every scenario, for
    ``plan_pv_strings_in_buildings``: ``(records, summary_rows)``.

    Everything else comes from ``_PLAN_JOB``, which forked workers inherit
    instead of having it pickled per building. The raster sources are opened
    once per process: a GDAL handle is not shared across ``fork``.
    """
    job = _PLAN_JOB
    building_id, building_planes = job["groups"][k]
    basis_src, total_src, dsm = _plan_sources(job)

    tilt_column = job["tilt_column"]
    azimuth_column = job["azimuth_column"]
    plane_id_column = job["plane_id_column"]
    building_id_column = job["building_id_column"]
    setback_m = job["setback_m"]
    obstacle_residual_m = job["obstacle_residual_m"]
    buildable_lookup = job["buildable"]
    dsm_transform, dsm_nodata = job["dsm_transform"], job["dsm_nodata"]
    total_pixel_area = job["total_pixel_area"]
    modules = job["modules"]
    config = job["config"]
    if "elevation_m" in building_planes and len(config["factors"].bands) > 1:
        # The temperature losses of the building's height (elevation bands).
        config = {**config, "factors": config["factors"].at(
            float(np.nanmedian(building_planes["elevation_m"].to_numpy(dtype=float))))}
    string_size = job["string_size"]
    min_string_size = job["min_string_size"]
    objective = job["objective"]

    building_records = []
    building_summary = []


    # The roof's outline, its planes fused across the seams, sets the axis
    # the racks and tents follow and the band along the facades.
    outline = shapely.union_all(job["roofs"][building_id])
    outline = outline.buffer(0.05, join_style="mitre").buffer(-0.05, join_style="mitre")
    axis_deg = building_axis_deg(outline)
    inner, _ = _facade_inset(outline, job["facade_clear_fraction"])

    contexts = []

    for _, plane in building_planes.iterrows():
        context = _plane_context(
            plane,
            tilt_column=tilt_column,
            azimuth_column=azimuth_column,
            plane_id_column=plane_id_column,
            setback_m=setback_m,
            obstacle_residual_m=obstacle_residual_m,
            buildable=(None if buildable_lookup is None else
                       buildable_lookup.get(_id_key(building_id, plane[plane_id_column]),
                                            _NOTHING_BUILDABLE)),
            dsm=dsm,
            dsm_transform=dsm_transform,
            dsm_nodata=dsm_nodata,
            basis_src=basis_src,
            total_src=total_src,
            total_pixel_area=total_pixel_area,
            facade_inner=inner if job["facade_clear_fraction"] > 0 else None,
            axis_deg=axis_deg,
        )
        if context is not None:
            contexts.append(context)

    if not contexts:
        return [], []

    # scenario -> the module size that wins it, and what it places.
    winners = {}

    for module in modules:

        plane_plans = [_plan_plane(context, module, config) for context in contexts]

        # The POA filter is building-wide, so the whole roof has to be laid
        # out before a single module can be judged. Each scenario layer is
        # referenced to its own best module - a layer is one mounting
        # geometry and comparing across tilts inside it would be comparing
        # different designs - while "best", which mixes mountings freely,
        # answers to the best module the building reaches at all.
        scenario_reference = {}

        for plans in plane_plans:
            for scenario, variants in plans.items():
                top = max(variant["poa_max"] for variant in variants)
                scenario_reference[scenario] = max(
                    scenario_reference.get(scenario, 0.0), top
                )

        scenarios = sorted(scenario_reference)

        if not scenarios:
            continue

        ratio = config["min_poa_ratio"]
        best_threshold = ratio * max(scenario_reference.values())

        # scenario -> the plan each plane takes, aligned with contexts.
        selected = {
            scenario: [
                _select_variant(
                    plans.get(scenario, []),
                    ratio * scenario_reference[scenario],
                    config,
                )
                for plans in plane_plans
            ]
            for scenario in scenarios
        }

        # The per-plane optimum, which is what a designer would actually
        # build: each plane takes its own best mounting rather than being
        # forced into one municipality-wide orientation the way a scenario
        # layer is.
        selected[BEST_SCENARIO] = [
            max(
                (
                    plan
                    for plan in (
                        _select_variant(variants, best_threshold, config)
                        for variants in plans.values()
                    )
                    if plan is not None
                ),
                key=lambda item: item["score"],
                default=None,
            )
            for plans in plane_plans
        ]

        for scenario in scenarios + [BEST_SCENARIO]:

            records = []
            roof_area = 0.0
            buildable_area = 0.0
            next_string_id = 0

            for context, plan in zip(contexts, selected[scenario]):

                if plan is None:
                    continue

                # Copied because the same plan feeds both its own scenario
                # and "best", and _assign_strings writes into the records.
                strung, next_string_id = _assign_strings(
                    [dict(record) for record in plan["records"]],
                    string_size,
                    min_string_size,
                    next_string_id,
                )

                if not strung:
                    continue

                records.extend(strung)

                # Only the planes that actually took modules count towards
                # the area, so coverage_ratio stays meaningful on a scenario
                # that no pitched - or no flat - plane can host.
                roof_area += context["roof_area_m2"]
                buildable_area += context["buildable_area_m2"]

            if not records:
                continue

            energy = float(sum(record["energy_kwh"] for record in records))
            peak_kw = float(sum(record["peak_kw"] for record in records))

            if objective == "specific_yield":
                score = energy / peak_kw if peak_kw else 0.0
            else:
                score = energy

            previous = winners.get(scenario)

            if previous is None or score > previous["score"]:
                winners[scenario] = {
                    "score": score,
                    "energy_kwh": energy,
                    "peak_kw": peak_kw,
                    "records": records,
                    "module_name": module.name,
                    "roof_area_m2": roof_area,
                    "buildable_area_m2": buildable_area,
                }

    for scenario in sorted(winners, key=_scenario_sort_key):

        winner = winners[scenario]
        records = winner["records"]

        for record in records:
            record["scenario"] = scenario
            record[building_id_column] = building_id

        building_records.extend(records)

        module_area = float(sum(record["area_m2"] for record in records))
        buildable_area = winner["buildable_area_m2"]
        peak_kw = winner["peak_kw"]
        losses = _building_losses(records, peak_kw, config)
        energy_kwh = losses.pop("_energy_kwh")

        building_summary.append({
            "scenario": scenario,
            building_id_column: building_id,
            "module_name": winner["module_name"],
            "n_modules": len(records),
            "n_strings": len({record["string_id"] for record in records}),
            "peak_kw": peak_kw,
            "energy_kwh": energy_kwh,
            "specific_yield_kwh_kwp": (
                energy_kwh / peak_kw if peak_kw else np.nan
            ),
            "roof_area_m2": winner["roof_area_m2"],
            "buildable_area_m2": buildable_area,
            "module_area_m2": module_area,
            "coverage_ratio": (
                module_area / buildable_area if buildable_area else np.nan
            ),
            **losses,
        })

    return building_records, building_summary


def _building_losses(records, peak_kw, config):
    """
    Apply a building's own plant losses - the transformer and line of one
    connected above low voltage, the inverter class its size takes - to its
    records and winner, and return its summary
    columns: AC power, the performance ratio the loss chain is worth over the
    whole roof and each loss weighted by the energy it applies to.

    Updates ``energy_kwh`` and ``pr_equivalent`` of ``records`` in place; the
    caller's totals are read again afterwards.
    """
    factors = config["factors"]
    p_ac_kw = factors.p_ac_kw(peak_kw)
    grid, grid_terms = factors.grid(p_ac_kw)

    chains, weights = [], []
    for record in records:
        record["energy_kwh"] *= grid
        record["pr_equivalent"] *= grid
        chains.append(factors.chain("fixed", record["tilt_deg"], record["azimuth_deg"],
                                    ROOF_THERMAL[record["mount"]]))
        weights.append(record["energy_kwh"])

    breakdown = weighted_chain(chains, weights)
    breakdown.update(grid_terms)
    reference = sum(record["poa_kwh_m2"] * record["area_m2"] for record in records)
    energy = sum(weights)
    out = {
        "p_ac_kw": p_ac_kw,
        "pr_equivalent": (energy / (reference * config["module_efficiency"])
                          if reference else np.nan),
    }
    out.update({f"loss_{term}": breakdown.get(f"loss_{term}", np.nan) for term in LOSS_TERMS})
    out["_energy_kwh"] = energy
    return out


# What the workers of plan_pv_strings_in_buildings read their inputs from:
# inherited with the forked process. _PLAN_SOURCES holds the raster sources
# this process opened, with the pid that opened them.
_PLAN_JOB = None
_PLAN_SOURCES = None


_NOTHING_BUILDABLE = shapely.Polygon()


def _id_key(building_id, plane_id):
    """A (building, plane) key that matches whether ids were read as int or float."""
    def norm(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return value
    return norm(building_id), norm(plane_id)


def _buildable_lookup(buildable_areas, building_id_column, plane_id_column):
    """{(building, plane): usable geometry}, or None when no areas were given."""
    if buildable_areas is None:
        return None
    if isinstance(buildable_areas, str):
        buildable_areas = gpd.read_file(buildable_areas, layer="usable_area")
    if buildable_areas.empty:
        return {}
    return {
        _id_key(b, p): g
        for b, p, g in zip(buildable_areas[building_id_column],
                           buildable_areas[plane_id_column],
                           buildable_areas.geometry)
        if g is not None
    }


def _plan_sources(job):
    """
    The (basis, total) raster sources and the DSM, read window by window,
    opened by this very process.
    """
    global _PLAN_SOURCES
    if _PLAN_SOURCES is None or _PLAN_SOURCES[0] != os.getpid():
        sources = [
            rasterio.open(path) if path is not None else None
            for path in (job["basis_path"], job["total_path"], job["dsm_path"])
        ]
        _PLAN_SOURCES = (os.getpid(), sources)
    basis_src, total_src, dsm_src = _PLAN_SOURCES[1]
    dsm = None if dsm_src is None else _WindowedBand(dsm_src, dtype=dsm_src.dtypes[0])
    return basis_src, total_src, dsm


def _close_plan_sources():
    global _PLAN_SOURCES
    if _PLAN_SOURCES is not None and _PLAN_SOURCES[0] == os.getpid():
        for src in _PLAN_SOURCES[1]:
            if src is not None:
                src.close()
    _PLAN_SOURCES = None


def _plane_context(
    plane,
    *,
    tilt_column,
    azimuth_column,
    plane_id_column,
    setback_m,
    obstacle_residual_m,
    dsm,
    dsm_transform,
    dsm_nodata,
    basis_src,
    total_src,
    total_pixel_area,
    buildable=None,
    facade_inner=None,
    axis_deg=0.0,
):
    """
    Everything about one plane that does not depend on the module size.

    The setback, the obstacle subtraction and the raster block read are all
    module-independent, so they are done once per plane and shared across the
    three candidate sizes rather than repeated for each.

    ``buildable``, when given, is the plane's usable area worked out
    upstream; it replaces both the setback and the obstacle cut.
    ``facade_inner`` is the building's roof less the band along its facades,
    and ``axis_deg`` the axis its racks and tents follow.
    """
    geometry = plane.geometry

    if geometry is None or geometry.is_empty:
        return None

    if buildable is None:
        buildable = geometry.buffer(-setback_m)

        if dsm is not None and obstacle_residual_m is not None and not buildable.is_empty:
            obstacles = _obstacle_geometry(
                geometry,
                plane[tilt_column],
                plane[azimuth_column],
                dsm,
                dsm_transform,
                dsm_nodata,
                obstacle_residual_m,
            )
            if obstacles is not None:
                buildable = buildable.difference(obstacles)

    if facade_inner is not None and not buildable.is_empty:
        buildable = buildable.intersection(facade_inner)
        if buildable.geom_type not in ("Polygon", "MultiPolygon"):
            buildable = shapely.MultiPolygon(
                [g for g in getattr(buildable, "geoms", []) if g.geom_type == "Polygon"])

    if buildable.is_empty:
        return None

    mount = plane["mount"]

    if mount == "rack":
        block = _read_window(basis_src, geometry, [1, 2, 3, 4, 5])
    else:
        block = _read_window(total_src, geometry, [1, 2])

    if block is None:
        return None

    values, transform, valid = block

    if mount == "coplanar":
        # Bands 1 and 2 are Wh per pixel; the layout works in Wh/m2 so that a
        # module's energy is a plain multiplication by its area.
        values = (values[0] + values[1])[None, :, :] / total_pixel_area

    tilt_deg = float(plane[tilt_column])

    return {
        "plane_id": plane[plane_id_column],
        "mount": mount,
        "tilt_deg": tilt_deg,
        "azimuth_deg": float(plane[azimuth_column]),
        "axis_deg": axis_deg,
        "buildable": buildable,
        "buildable_area_m2": buildable.area / np.cos(np.radians(tilt_deg)),
        "roof_area_m2": geometry.area / np.cos(np.radians(tilt_deg)),
        "values": values,
        "transform": transform,
        "valid": valid,
    }
