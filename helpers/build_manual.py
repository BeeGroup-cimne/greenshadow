# -*- coding: utf-8 -*-
"""
Build the figures and the generated tables of the manual (docs/manual/).

    python helpers/build_manual.py [--alpicat DIR] [--only figures|tables]
                                   [--figure PATTERN] [--check]

Every figure goes to docs/images/manual/, every table between the
``<!-- BEGIN GENERATED: name -->`` and ``<!-- END GENERATED: name -->``
markers of the chapters; the text around them is written by hand. Figures
and tables come from the catalogues (pv_catalogue_2026.yaml, crops.yaml) and
the library's own functions; those whose name ends in ``_alpicat`` come from
the outputs of the Alpicat run (docs/example_run_alpicat.md), those ending in
``_pradamano`` from the FVG run of Pradamano, those ending in ``_tybakio``
from the Cretan run of the Tympaki municipal unit, and they are left as they
are when their run is not on disk.

--check writes nothing and fails when a chapter links a figure that does not
exist, a generated table is not what the catalogues and the code give today
(tables from the Alpicat run are only checked when the run is on disk), or a
PV system of the library has no card in the manual.
"""

import argparse
import fnmatch
import functools
import os
import pathlib
import re
import sys
import warnings

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MANUAL = ROOT / "docs" / "manual"
IMAGES = ROOT / "docs" / "images" / "manual"
IMAGE_LINK = "../images/manual/"
DEFAULT_ALPICAT = pathlib.Path(os.environ.get("GREENSHADOW_ALPICAT",
                                              "/mnt/data2/greenshadow/results/Spain/Alpicat"))
DEFAULT_PRADAMANO = pathlib.Path(os.environ.get("GREENSHADOW_PRADAMANO",
                                                "/mnt/data2/greenshadow/results/Italy/Pradamano"))
DEFAULT_TYBAKIO = pathlib.Path(os.environ.get("GREENSHADOW_TYBAKIO",
                                              "/mnt/data2/greenshadow/results/Greece/Tybakio"))

#: Alpicat (Segrià, Lleida): where the clear-sky sun of the crop-light
#: figures and the solstice shadows are worked out.
LATITUDE_DEG, LONGITUDE_DEG = 41.67, 0.56

#: The parcel and the building the worked examples and the plan views use
#: first; a system not laid out there is shown on the parcel with most
#: scenarios of it.
SHOWCASE_PARCEL = "25-23-0-0-5-145-1"
EXAMPLE_BUILDING = 1492

#: One colour per kind of system, in every figure (Okabe-Ito, safe for
#: colour blindness), and the rest of the palette.
KIND_COLOURS = {"roof": "#0072B2", "pv_field": "#D55E00", "agrivoltaic": "#009E73"}
PALETTE = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#56B4E9", "#CC79A7",
           "#F0E442", "#000000", "#999999")
GROUND, CROP, SHADOW = "#8c6d46", "#b8d98c", "#5a5a5a"
DPI = 150

#: A tractor's envelope, width and height in metres, drawn under the
#: agrivoltaic structures.
TRACTOR_M = (2.5, 3.0)


# ============================================================
# CONTEXT: catalogues, library, Alpicat outputs
# ============================================================

class Context:
    """What the figures and tables read, loaded once and on demand."""

    def __init__(self, alpicat, pradamano=None, tybakio=None):
        self.alpicat = pathlib.Path(alpicat) if alpicat else None
        self.pradamano = pathlib.Path(pradamano) if pradamano else None
        self.tybakio = pathlib.Path(tybakio) if tybakio else None

    @property
    def has_alpicat(self):
        return (self.alpicat is not None
                and (self.alpicat / "parcel_pv_scenarios.csv").exists())

    @property
    def has_pradamano(self):
        return (self.pradamano is not None
                and (self.pradamano / "grid" / "grid_nodes.gpkg").exists()
                and (self.pradamano / "parcels" / "cadastre_G969.parquet").exists())

    @property
    def has_tybakio(self):
        return (self.tybakio is not None
                and (self.tybakio / "grid" / "grid_nodes.gpkg").exists()
                and (self.tybakio / "parcels" / "crete_parcels.parquet").exists())

    def has_run_for(self, name):
        """Whether the run a figure or table ``name`` is made from is on disk."""
        if name.startswith("wind_") and "_tybakio" in name:
            return self.has_tybakio and (self.tybakio / "wind.gpkg").exists()
        if "_alpicat" in name:
            return self.has_alpicat
        if "_pradamano" in name:
            return self.has_pradamano
        if "_tybakio" in name:
            return self.has_tybakio
        return True

    @functools.cached_property
    def catalogue(self):
        from greenshadow.pv_catalogue import load_catalogue
        return load_catalogue()

    @functools.cached_property
    def crops(self):
        from greenshadow.crop_light import load_crop_catalogue
        return load_crop_catalogue()

    @functools.cached_property
    def crops_yaml(self):
        import yaml
        from greenshadow.crop_light import DEFAULT_CROP_CATALOGUE_PATH
        with open(DEFAULT_CROP_CATALOGUE_PATH, encoding="utf-8") as handle:
            return yaml.safe_load(handle)

    @functools.cached_property
    def described(self):
        from greenshadow.pv_catalogue import describe_catalogue
        return describe_catalogue(self.catalogue).set_index("system")

    @functools.cached_property
    def module(self):
        from greenshadow.dimensionate import DEFAULT_MODULES
        return DEFAULT_MODULES[0]

    @functools.cached_property
    def sun(self):
        """A clear-sky year at Alpicat (pvlib), hour by hour."""
        from greenshadow.crop_light import hourly_sun
        return hourly_sun(None, latitude_deg=LATITUDE_DEG, longitude_deg=LONGITUDE_DEG)

    # -------------------------------------------------- Alpicat run
    def path(self, name):
        return self.alpicat / name

    @functools.cached_property
    def scenarios(self):
        return pd.read_csv(self.path("parcel_pv_scenarios.csv"), low_memory=False)

    @functools.cached_property
    def best(self):
        import geopandas as gpd
        return gpd.read_file(self.path("parcel_pv.gpkg"), layer="parcel_pv_best")

    @functools.cached_property
    def buildings(self):
        return pd.read_csv(self.path("pv_building_summary.csv"))

    @functools.cached_property
    def grid(self):
        from greenshadow.grid_data import read_grid_data
        return read_grid_data(self.path("grid"))

    @functools.cached_property
    def weather(self):
        """The run's hourly weather (ERA5-Land and ERA5 fdir, 2023), from its cache."""
        import datetime as dt
        from greenshadow.qgis_project import run_wd
        from greenshadow.weather import load_ERA5Land_with_direct_radiation
        data_dir = run_wd(self.alpicat) / "weather"
        frame = load_ERA5Land_with_direct_radiation(
            data_dir=str(data_dir), lat_range=[LATITUDE_DEG, LATITUDE_DEG],
            lon_range=[LONGITUDE_DEG, LONGITUDE_DEG],
            ym_range=[dt.datetime(2023, 1, 1), dt.datetime(2023, 12, 31)], update=False,
            use_point_location=True, tz_local="Europe/Madrid", mode="instantaneous")
        return frame.to_pandas() if hasattr(frame, "to_pandas") else frame

    def layer(self, path, layer, where=None):
        import pyogrio
        return pyogrio.read_dataframe(self.path(path), layer=layer, where=where)


# ============================================================
# REGISTRIES
# ============================================================

FIGURES = {}
TABLES = {}


def figure(name):
    """Register a figure: ``name`` is its file name; ``_alpicat`` ones need the run."""
    def wrap(func):
        FIGURES[name] = func
        return func
    return wrap


def table(name):
    """Register a generated table; ``_alpicat`` ones need the run."""
    def wrap(func):
        TABLES[name] = func
        return func
    return wrap




# ============================================================
# HELPERS
# ============================================================

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "svg.hashsalt": "greenshadow", "svg.fonttype": "none",
        "figure.dpi": DPI,
    })
    return plt


def _save(fig, name):
    IMAGES.mkdir(parents=True, exist_ok=True)
    path = IMAGES / name
    kwargs = {"bbox_inches": "tight"}
    if name.endswith(".svg"):
        kwargs["metadata"] = {"Date": None}
    else:
        kwargs["dpi"] = DPI
        kwargs["metadata"] = {"Software": None}
    fig.savefig(path, **kwargs)
    _plt().close(fig)
    return path


def _fmt(value, digits=2):
    if value is None:
        return "–"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    try:
        if not np.isfinite(value):
            return "–"
    except TypeError:
        return str(value)
    return f"{value:,.{digits}f}"


def _md_table(header, rows, align=None):
    align = align or ["---"] * len(header)
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def _pitch(value):
    """A crop's pitch; None is the system's own."""
    return "own" if value is None else f"{value:g}"


def _range(value, digits=3):
    """A catalogue Range as ``central (low–high) unit``."""
    low, central, high = value.as_tuple()
    text = _fmt(central, digits)
    if not (low == central == high):
        text += f" ({_fmt(low, digits)}–{_fmt(high, digits)})"
    return text


def _parcel_systems():
    from greenshadow.parcel_pv import DEFAULT_SYSTEMS
    return DEFAULT_SYSTEMS


def _roof_systems():
    from greenshadow.rooftop_economics import ROOFTOP_SYSTEMS
    return ROOFTOP_SYSTEMS


def _system(key):
    return next(s for s in _parcel_systems() if s.key == key)


def _solstice_altitudes():
    """Noon sun altitude at the June and December solstices at Alpicat."""
    return 90.0 - LATITUDE_DEG + 23.45, 90.0 - LATITUDE_DEG - 23.45


def _crop_pitch(ctx, system):
    """The pitch a system's card is drawn at: its first crop's, or its own."""
    from greenshadow.parcel_pv import _cross_section, _default_pitch
    for crop in ("cereal", "vegetables", "forage"):
        pitches = ctx.crops.crops[crop].pitches_m.get(system.key)
        if pitches:
            return float(pitches[0]), crop
    direction = "NS" if system.mounting == "single_axis" else "EW"
    if system.mounting == "dual_axis":
        return float(system.tracker_spacing_m[1]), None
    cross = _cross_section(system, direction, ctx.module)
    return float(_default_pitch(system, direction, ctx.module, cross, LATITUDE_DEG)), None


# ============================================================
# DRAWING CROSS SECTIONS
# ============================================================

def _segments_at_noon(section, pitch_offsets):
    """Segments ``(u0, z0, u1, z1)`` of a section's rows, trackers flat."""
    from greenshadow.crop_light import _tracker_segments
    if section.tracker:
        base = _tracker_segments(section, np.array([0.0]))
    else:
        base = np.asarray(section.segments, dtype=float)
    out = []
    for offset in pitch_offsets:
        shifted = base.copy()
        shifted[:, [0, 2]] += offset
        out.append(shifted)
    return np.vstack(out)


def _shadow_interval(segment, altitude_deg, toward_sun=1.0):
    """Ground interval a segment shades with the sun in the section plane."""
    u0, z0, u1, z1 = segment
    run = 1.0 / np.tan(np.radians(altitude_deg))
    a, b = u0 - toward_sun * z0 * run, u1 - toward_sun * z1 * run
    return min(a, b), max(a, b)


def _draw_ground(ax, left, right, cropped=None):
    ax.fill_between([left, right], -0.25, 0.0, color=GROUND, alpha=0.35, lw=0)
    ax.axhline(0.0, color=GROUND, lw=1.0)
    for start, stop in cropped or ():
        ax.fill_between([start, stop], 0.0, 0.12, color=CROP, lw=0)


def _dimension(ax, x0, y0, x1, y1, text, offset=(0.0, 0.0), **kwargs):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops={"arrowstyle": "<->", "lw": 0.8, "color": "0.25"})
    ax.text((x0 + x1) / 2 + offset[0], (y0 + y1) / 2 + offset[1], text, ha="center",
            va="center", fontsize=8, color="0.15",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8},
            **kwargs)


def _cropped_spans(u, mask, pitch, offsets):
    """Contiguous cropped spans of the strips, repeated over the rows."""
    width = pitch / len(u)
    spans = []
    for offset in offsets:
        start = None
        for centre, on in zip(u, mask):
            if on and start is None:
                start = centre - width / 2
            if not on and start is not None:
                spans.append((start + offset, centre - width / 2 + offset))
                start = None
        if start is not None:
            spans.append((start + offset, u[-1] + width / 2 + offset))
    return spans


def _draw_parcel_section(ctx, system, ax):
    """One system across three rows, to scale, with the solstice noon shadows."""
    from greenshadow import crop_light
    from greenshadow.parcel_pv import _cross_section, _fit_table, _section, _OVERHEAD_GAP_M

    colour = KIND_COLOURS[system.kind]
    summer, winter = _solstice_altitudes()
    pitch, crop = _crop_pitch(ctx, system)

    if system.mounting == "dual_axis":
        _draw_dual_axis(ctx, system, ax, pitch, colour, summer, winter)
        return pitch, crop

    if system.layout != "synthetic":
        spacing = 4.0 if system.layout == "rows_overhead" else 6.5
        canopy = 1.5
        if system.layout == "rows_overhead":
            max_plan = spacing - _OVERHEAD_GAP_M
        else:
            max_plan = spacing - canopy - 2.0 * system.crop_buffer_m - 2.0
        fit = _fit_table(90.0, system, ctx.module, pitch=spacing, max_plan=max_plan,
                         latitude_deg=LATITUDE_DEG)
        pitch, crop = spacing, None
        section = crop_light.fixed_section(fit["plan"], fit["tilt"], fit["faces"],
                                           system.clearance_m, 90.0)
        plan = fit["plan"]
        title_extra = f"{fit['config']} at {fit['tilt']:.0f}°, rows {spacing:g} m apart"
    else:
        direction = "NS" if system.mounting == "single_axis" else "EW"
        cross = _cross_section(system, direction, ctx.module)
        section = _section(system, cross, direction, pitch)
        plan = cross["plan"]
        title_extra = cross["config"]
        canopy = None

    offsets = (-pitch, 0.0, pitch)
    left, right = -1.5 * pitch, 1.5 * pitch
    u = (np.arange(50) + 0.5) / 50 * pitch - pitch / 2.0
    if system.layout == "rows_overhead":
        mask = crop_light.cropped_strips(u, pitch, band=(0.0, canopy))
    elif system.layout == "rows_alley":
        mask = crop_light.cropped_strips(u, pitch, band=(pitch / 2.0, canopy))
    elif system.kind == "pv_field":
        mask = np.zeros_like(u, dtype=bool)
    else:
        footprint = 0.0 if system.under_panel_cropped else plan
        mask = crop_light.cropped_strips(u, pitch, footprint=footprint,
                                         buffer=system.crop_buffer_m)
    _draw_ground(ax, left, right, _cropped_spans(u, mask, pitch, offsets))

    # Trees of an existing plantation.
    if canopy:
        centre = 0.0 if system.layout == "rows_overhead" else pitch / 2.0
        for offset in offsets:
            for c in (centre + offset,):
                if left <= c <= right:
                    ax.add_patch(_ellipse(c, 1.6, canopy, 2.0, "#4a7a2c"))
                    ax.plot([c, c], [0, 0.8], color="#5b3a1a", lw=2)

    segments = _segments_at_noon(section, offsets)
    # Solstice noon shadows of the middle row: the sun is in the section on
    # East-West rows (South to the right), overhead on North-South ones.
    toward = 1.0 if section.row_azimuth_deg == 90.0 else 0.0
    middle = _segments_at_noon(section, (0.0,))
    for altitude, shade, label in ((summer, "#E69F00", "21 June"),
                                   (winter, "#56B4E9", "21 December")):
        spans = [_shadow_interval(seg, altitude if toward else 90.0, toward)
                 for seg in middle]
        start, stop = min(s for s, _ in spans), max(e for _, e in spans)
        y = -0.08 if shade == "#E69F00" else -0.18
        ax.plot([start, stop], [y, y], color=shade, lw=4, solid_capstyle="butt",
                label=f"Noon shadow, {label} ({altitude:.0f}°)")

    for u0, z0, u1, z1 in segments:
        ax.plot([u0, u1], [z0, z1], color=colour, lw=3.2, solid_capstyle="butt")
        low = (u0, z0) if z0 <= z1 else (u1, z1)
        high = (u1, z1) if z0 <= z1 else (u0, z0)
        if system.mounting == "vertical":
            ax.plot([u0, u0], [0, min(z0, z1)], color="0.3", lw=1.2)
        elif section.tracker:
            mid = ((u0 + u1) / 2, (z0 + z1) / 2)
            ax.plot([mid[0], mid[0]], [0, mid[1]], color="0.3", lw=1.2)
        else:
            ax.plot([low[0], low[0]], [0, low[1]], color="0.3", lw=1.2)
            ax.plot([high[0], high[0]], [0, high[1]], color="0.3", lw=1.2)
    if section.tracker:
        from greenshadow.crop_light import _tracker_segments
        limit = np.radians(section.max_rotation_deg)
        for theta in (-limit, limit):
            for u0, z0, u1, z1 in _tracker_segments(section, np.array([theta])):
                ax.plot([u0, u1], [z0, z1], color=colour, lw=1, ls=":", alpha=0.7)

    top = max(max(z0, z1) for _, z0, _, z1 in segments)
    lowest = min(min(z0, z1) for _, z0, _, z1 in middle)
    _dimension(ax, 0.0, top + 0.6, pitch, top + 0.6, f"pitch {pitch:.1f} m")
    if section.tracker:
        label = (f"axis {lowest:.2f} m\n(lowest edge {system.clearance_m:.2f} m "
                 f"at ±{section.max_rotation_deg:.0f}°)")
    else:
        label = f"{lowest:.2f} m"
    _dimension(ax, -0.25 * pitch, 0.0, -0.25 * pitch, lowest, label)

    # The tractor that works the crop.
    if system.kind == "agrivoltaic" and system.key not in ("apv_grazing", "apv_rows_alley"):
        width, height = TRACTOR_M
        if system.under_panel_cropped:
            x0 = pitch / 2.0 - width / 2.0
            fits = height <= lowest
        else:
            x0 = pitch / 2.0 - width / 2.0
            fits = width <= pitch - plan - 2.0 * system.crop_buffer_m
        ax.add_patch(_rectangle(x0, 0.0, width, height, "#CC79A7" if fits else "#D55E00"))
        ax.text(x0 + width / 2, height - 0.3,
                "tractor" if fits else "tractor\n(does not fit)",
                ha="center", va="top", fontsize=7, color="#CC79A7" if fits else "#D55E00")

    ax.set_xlim(left, right)
    ax.set_ylim(-0.6, max(top + 1.4, 4.5))
    ax.set_aspect("equal")
    ax.set_xlabel("across the rows, m" + ("  (North ← → South)" if toward else
                                         "  (West ← → East)"))
    ax.set_ylabel("height, m")
    _legend_below(ax)
    crop_text = f", {crop} pitch" if crop else ""
    ax.set_title(f"{system.label}\n{title_extra}{crop_text}", fontsize=9)
    return pitch, crop


def _legend_below(ax):
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2, fontsize=7,
              frameon=False)


def _rectangle(x, y, w, h, colour):
    from matplotlib.patches import Rectangle
    return Rectangle((x, y), w, h, fill=False, ec=colour, lw=1.0, ls="--")


def _ellipse(x, y, w, h, colour):
    from matplotlib.patches import Ellipse
    return Ellipse((x, y), w, h, color=colour, alpha=0.55, lw=0)


def _draw_dual_axis(ctx, system, ax, spacing, colour, summer, winter):
    """Dual-axis trackers on their poles, facing the winter noon sun."""
    from greenshadow.parcel_pv import _cross_section
    cross = _cross_section(system, "points", ctx.module)
    width, tall = cross["panel"]
    pole = system.clearance_m + tall / 2.0
    tilt = np.radians(90.0 - winter)
    du, dz = tall / 2.0 * np.cos(tilt), tall / 2.0 * np.sin(tilt)
    offsets = (-spacing, 0.0, spacing)
    _draw_ground(ax, -1.5 * spacing, 1.5 * spacing)
    for offset in offsets:
        ax.plot([offset, offset], [0, pole], color="0.3", lw=1.5)
        ax.plot([offset - du, offset + du], [pole + dz, pole - dz], color=colour, lw=3.2)
    for altitude, shade, label, y in ((summer, "#E69F00", "21 June", -0.08),
                                      (winter, "#56B4E9", "21 December", -0.18)):
        a = np.radians(90.0 - altitude)
        h = tall / 2.0
        seg = (-h * np.cos(a), pole + h * np.sin(a), h * np.cos(a), pole - h * np.sin(a))
        start, stop = _shadow_interval(seg, altitude)
        ax.plot([start, stop], [y, y], color=shade, lw=4, solid_capstyle="butt",
                label=f"Noon shadow, {label} ({altitude:.0f}°)")
    _dimension(ax, 0.0, pole + tall, spacing, pole + tall,
               f"North-South spacing {spacing:.0f} m")
    _dimension(ax, -0.15 * spacing, 0.0, -0.15 * spacing, pole, f"axis {pole:.1f} m")
    ax.set_xlim(-1.5 * spacing, 1.5 * spacing)
    ax.set_ylim(-0.6, pole + tall + 1.5)
    ax.set_aspect("equal")
    ax.set_xlabel("North ← → South, m")
    ax.set_ylabel("height, m")
    _legend_below(ax)
    ax.set_title(f"{system.label}\n{cross['config']} ({width:.1f} × {tall:.1f} m), "
                 f"at the winter noon sun", fontsize=9)


def _draw_roof_section(ctx, system, ax):
    """A roof system across, to scale, with the winter shadow racks are spaced for."""
    colour = KIND_COLOURS["roof"]
    from greenshadow.dimensionate import DEFAULT_MODULES, row_shadow_factor
    module = DEFAULT_MODULES[2] if system.cover == "tile" else DEFAULT_MODULES[1]
    _, winter = _solstice_altitudes()
    if system.mount == "coplanar":
        slope = 30.0 if system.cover == "tile" else 10.0
        run = 8.0
        rise = run * np.tan(np.radians(slope))
        ax.fill([0, run, run, 0], [0, 0, rise, 0], color="0.85")
        ax.plot([0, run], [0, rise], color="#a0522d" if system.cover == "tile" else "0.45",
                lw=2.5 if system.cover == "tile" else 1.5)
        gap = 0.12 if system.cover == "tile" else 0.06
        normal = np.array([-np.sin(np.radians(slope)), np.cos(np.radians(slope))])
        along = np.array([np.cos(np.radians(slope)), np.sin(np.radians(slope))])
        start = 1.0
        for k in range(3):
            a = (start + k * (module.length_m + 0.02)) * along + gap * normal
            b = a + module.length_m * along
            ax.plot([a[0], b[0]], [a[1], b[1]], color=colour, lw=3.2, solid_capstyle="butt")
            foot = a - gap * normal
            ax.plot([a[0], foot[0]], [a[1], foot[1]], color="0.3", lw=1)
        ax.set_xlim(-0.5, run + 0.5)
        ax.set_ylim(-0.5, rise + 1.0)
        ax.text(run * 0.55, rise * 0.25, f"roof {slope:.0f}°", fontsize=8)
        ax.set_xlabel("m")
        title = (f"{system.label}\n{module.name} portrait, {gap * 100:.0f} cm off the "
                 f"{system.cover}")
    else:
        tilt = 10.0
        length = module.length_m
        height_off = 0.25
        if system.mount == "rack":
            plan = length * np.cos(np.radians(tilt))
            rise = length * np.sin(np.radians(tilt))
            # The sun the rows are spaced for: the lowest, across the rows,
            # in the four hours around noon of 21 December.
            winter = np.degrees(np.arctan(1.0 / row_shadow_factor(LATITUDE_DEG, 180.0)))
            pitch = plan + rise / np.tan(np.radians(winter)) + 0.02
            rows = [(k * pitch) for k in range(3)]
            for x in rows:
                ax.plot([x, x + plan], [height_off + rise, height_off], color=colour, lw=3.2,
                        solid_capstyle="butt")
                ax.plot([x, x], [0, height_off + rise], color="0.3", lw=1)
                ax.plot([x + plan, x + plan], [0, height_off], color="0.3", lw=1)
            seg = (rows[0], height_off + rise, rows[0] + plan, height_off)
            start, stop = _shadow_interval(seg, winter)
            ax.plot([start, stop], [-0.06, -0.06], color="#56B4E9", lw=4,
                    label=f"Shadow at 10:00 and 14:00, 21 December ({winter:.0f}° across)")
            _dimension(ax, rows[0], height_off + rise + 0.35, rows[1],
                       height_off + rise + 0.35, f"row pitch {pitch:.2f} m")
            right = rows[-1] + plan + 0.5
            title = (f"{system.label}\n{module.name} portrait at {tilt:.0f}°, rows clear "
                     f"4 h around winter-solstice noon")
            ax.set_xlabel("North ← → South, m")
        else:
            plan = 2 * length * np.cos(np.radians(tilt)) + 0.02
            rise = length * np.sin(np.radians(tilt))
            aisle = 0.6 / 4
            x = 0.0
            for k in range(4):
                ax.plot([x, x + plan / 2], [height_off, height_off + rise], color=colour,
                        lw=3.2, solid_capstyle="butt")
                ax.plot([x + plan / 2, x + plan], [height_off + rise, height_off],
                        color=colour, lw=3.2, solid_capstyle="butt")
                ax.plot([x + plan / 2, x + plan / 2], [0, height_off + rise], color="0.3",
                        lw=1)
                x += plan + aisle
            right = x + 0.3
            _dimension(ax, 0.0, height_off + rise + 0.35, plan + aisle,
                       height_off + rise + 0.35, f"tent pitch {plan + aisle:.2f} m")
            title = (f"{system.label}\n{module.name} back to back at {tilt:.0f}°, "
                     f"a 0.6 m aisle every 4 tents")
            ax.set_xlabel("West ← → East, m")
        ax.fill_between([-0.5, right], -0.3, 0, color="0.85", lw=0)
        ax.axhline(0, color="0.45", lw=1.2)
        ax.set_xlim(-0.5, right)
        ax.set_ylim(-0.4, height_off + rise + 1.0)
        if system.mount == "rack":
            _legend_below(ax)
    ax.set_aspect("equal")
    ax.set_ylabel("height, m")
    ax.set_title(title, fontsize=9)


# ============================================================
# FIGURES - modules (chapter 2)
# ============================================================

@figure("module_formats.svg")
def fig_module_formats(ctx):
    plt = _plt()
    formats = list(ctx.catalogue.module_formats.values())
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    x = 0.0
    for fmt in formats:
        colour = KIND_COLOURS["roof"] if fmt.enabled else "0.7"
        from matplotlib.patches import Rectangle
        ax.add_patch(Rectangle((x, 0), fmt.width_m, fmt.length_m, fc=colour, alpha=0.25,
                               ec=colour, lw=1.2))
        ax.text(x + fmt.width_m / 2, fmt.length_m + 0.08,
                f"{fmt.length_mm:.0f} × {fmt.width_mm:.0f}\n{fmt.power_wp.central:.0f} Wp",
                ha="center", va="bottom", fontsize=8)
        ax.text(x + fmt.width_m / 2, fmt.length_m / 2, fmt.segment.replace(" and ", "\n& "),
                ha="center", va="center", fontsize=7, rotation=90)
        x += fmt.width_m + 0.35
    ax.set_xlim(-0.2, x)
    ax.set_ylim(0, 2.9)
    ax.set_aspect("equal")
    ax.set_ylabel("m")
    ax.set_xticks([])
    ax.set_title("Standard module formats, to scale (grey: not enabled)")
    return fig


@figure("module_power.png")
def fig_module_power(ctx):
    plt = _plt()
    formats = [f for f in ctx.catalogue.module_formats.values() if f.enabled]
    techs = list(ctx.catalogue.module_technologies.values())
    reference = ctx.catalogue.module_technologies["topcon_mono"].efficiency.central
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    width = 0.8 / len(techs)
    for i, tech in enumerate(techs):
        scale = tech.efficiency.central / reference
        power = [f.power_wp.central * scale for f in formats]
        low = [f.power_wp.low * tech.efficiency.low / reference for f in formats]
        high = [f.power_wp.high * tech.efficiency.high / reference for f in formats]
        x = np.arange(len(formats)) + (i - (len(techs) - 1) / 2) * width
        ax.bar(x, power, width, color=PALETTE[i % len(PALETTE)], label=tech.key)
        ax.errorbar(x, power, yerr=[np.subtract(power, low), np.subtract(high, power)],
                    fmt="none", ecolor="0.3", lw=0.8, capsize=2)
    ax.set_xticks(np.arange(len(formats)), [f.name for f in formats])
    ax.set_ylabel("module power, Wp")
    ax.set_title("Power by format and technology (bars: central; whiskers: low–high)")
    ax.legend(fontsize=7, ncol=3, frameon=False)
    return fig


@figure("semi_transparent_cells.svg")
def fig_semi_transparent(ctx):
    plt = _plt()
    from matplotlib.patches import Rectangle
    techs = [t for t in ctx.catalogue.module_technologies.values()
             if t.key in ("topcon_mono", "semi_transparent_20", "semi_transparent_30",
                          "semi_transparent_40")]
    fig, axes = plt.subplots(1, len(techs), figsize=(8, 3.8))
    cols, rows = 6, 12
    w, h = 1.134, 2.382
    for ax, tech in zip(axes, techs):
        tau = tech.transmittance.central
        cell_w, cell_h = w / cols, h / rows
        side = np.sqrt(max(1.0 - tau, 0.0)) * 0.97
        ax.add_patch(Rectangle((0, 0), w, h, fc="#dfe9f3", ec="0.3", lw=1))
        for i in range(cols):
            for j in range(rows):
                cx, cy = (i + 0.5) * cell_w, (j + 0.5) * cell_h
                ax.add_patch(Rectangle((cx - side * cell_w / 2, cy - side * cell_h / 2),
                                       side * cell_w, side * cell_h, fc="#1f3b5a", lw=0))
        ax.set_xlim(-0.05, w + 0.05)
        ax.set_ylim(-0.05, h + 0.05)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(f"{tech.key}\nτ = {tau:.0%}, η = {tech.efficiency.central:.1%}",
                     fontsize=8)
    fig.suptitle("Spaced cells: the glass between them lets τ of the light through to "
                 "the crop, the module gives up as much power", fontsize=9)
    return fig


# ============================================================
# FIGURES - system cards (chapters 3 and 4)
# ============================================================

def _register_cards():
    for system in _roof_systems():
        FIGURES[f"section_{system.key}.svg"] = functools.partial(_fig_roof_section,
                                                                 key=system.key)
        FIGURES[f"plan_{system.key}_alpicat.png"] = functools.partial(_fig_roof_plan,
                                                                      key=system.key)
        TABLES[f"card_{system.key}"] = functools.partial(_table_roof_card, key=system.key)
    for system in _parcel_systems():
        FIGURES[f"section_{system.key}.svg"] = functools.partial(_fig_parcel_section,
                                                                 key=system.key)
        FIGURES[f"plan_{system.key}_alpicat.png"] = functools.partial(_fig_parcel_plan,
                                                                      key=system.key)
        TABLES[f"card_{system.key}"] = functools.partial(_table_parcel_card, key=system.key)


def _fig_parcel_section(ctx, key):
    plt = _plt()
    system = _system(key)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    _draw_parcel_section(ctx, system, ax)
    return fig


def _fig_roof_section(ctx, key):
    plt = _plt()
    system = next(s for s in _roof_systems() if s.key == key)
    fig, ax = plt.subplots(figsize=(7, 3.0))
    _draw_roof_section(ctx, system, ax)
    return fig


#: The modules layer and the building each roof card's plan view shows.
ROOF_PLANS = {
    "roof_coplanar_tile": ("poa_coplanar", "coplanar", "tile", (4.0, 8.0)),
    "roof_coplanar_sheet": ("poa_coplanar", "coplanar", "sheet", (60.0, 120.0)),
    "roof_flat_south": ("poa_rack_10", "rack_10", None, (30.0, 120.0)),
    "roof_flat_ew": ("poa_tent_10", "tent_10", None, (30.0, 120.0)),
}


def _roof_plan_building(ctx, key):
    """The building of a roof card: the best-yielding one of its kind and size."""
    layer, scenario, cover, (low, high) = ROOF_PLANS[key]
    rows = ctx.buildings[(ctx.buildings.scenario == scenario)
                         & ctx.buildings.peak_kw.between(low, high)]
    if cover:
        rows = rows[rows.roof_cover == cover]
    row = rows.sort_values(["specific_yield_kwh_kwp", "part_id"], ascending=[False, True]).iloc[0]
    return int(row.part_id), row


def _draw_roof_plan(ctx, ax, part_id, layer, colour):
    usable = ctx.layer("roof_obstacles.gpkg", "usable_area", f"part_id = {part_id}")
    obstacles = ctx.layer("roof_obstacles.gpkg", "obstacles", f"part_id = {part_id}")
    modules = ctx.layer("pv_modules.gpkg", layer, f"part_id = {part_id}")
    usable.boundary.plot(ax=ax, color="0.4", lw=0.8)
    if len(obstacles):
        obstacles.plot(ax=ax, color="0.6", alpha=0.6, lw=0)
    if len(modules):
        modules.plot(ax=ax, color=colour, alpha=0.8, edgecolor="white", lw=0.3)
    ax.set_aspect("equal")
    ax.set_axis_off()
    return modules


def _fig_roof_plan(ctx, key):
    plt = _plt()
    part_id, row = _roof_plan_building(ctx, key)
    layer = ROOF_PLANS[key][0]
    fig, ax = plt.subplots(figsize=(5, 4.5))
    _draw_roof_plan(ctx, ax, part_id, layer, KIND_COLOURS["roof"])
    ax.set_title(f"Building {part_id} ({row.use_class}, {row.roof_cover} roof): "
                 f"{row.n_modules:.0f} modules, {row.peak_kw:.1f} kWp,\n"
                 f"{row.specific_yield_kwh_kwp:.0f} kWh/kWp, LCOE "
                 f"{row.lcoe_eur_mwh:.0f} €/MWh (scenario {row.scenario})", fontsize=8)
    _scalebar(ax, 5.0)
    return fig


def _scalebar(ax, metres):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x, y = x0 + 0.05 * (x1 - x0), y0 + 0.04 * (y1 - y0)
    ax.plot([x, x + metres], [y, y], color="black", lw=2)
    ax.text(x + metres / 2, y + 0.02 * (y1 - y0), f"{metres:g} m", ha="center", fontsize=7)


def _plan_scenario(ctx, key):
    """``(parcel_id, scenario row)`` a parcel card shows: on the showcase
    parcel when laid out there, else on the parcel with most scenarios of
    the system; the scenario of highest NPV."""
    rows = ctx.scenarios[ctx.scenarios.system == key]
    if rows.empty:
        return None, None
    if (rows.parcel_id == SHOWCASE_PARCEL).any():
        parcel = SHOWCASE_PARCEL
    else:
        counts = rows.groupby("parcel_id").size()
        top = counts[counts == counts.max()].index
        parcel = sorted(top)[0]
    row = rows[rows.parcel_id == parcel].sort_values(["npv_eur", "scenario"],
                                                     ascending=[False, True]).iloc[0]
    return parcel, row


def _fig_parcel_plan(ctx, key):
    plt = _plt()
    system = _system(key)
    parcel, row = _plan_scenario(ctx, key)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    if parcel is None:
        ax.text(0.5, 0.5, "not laid out in Alpicat", ha="center")
        ax.set_axis_off()
        return fig
    outline = ctx.best[ctx.best.parcel_id == parcel]
    outline.boundary.plot(ax=ax, color="0.2", lw=1.0)
    if system.layout != "synthetic":
        rows = ctx.layer("crop_rows.gpkg", "crop_rows", f"parcel_id = '{parcel}'")
        if len(rows):
            rows.plot(ax=ax, color="#4a7a2c", lw=0.6, alpha=0.7)
    tables = ctx.layer("parcel_pv.gpkg", f"ppv_{row.scenario}", f"parcel_id = '{parcel}'")
    tables.plot(ax=ax, color=KIND_COLOURS[system.kind], alpha=0.85, lw=0)
    ax.set_aspect("equal")
    ax.set_axis_off()
    _scalebar(ax, 20.0)
    ax.set_title(f"Parcel {parcel} ({row.parcel_area_m2 / 1e4:.2f} ha, {row.uso_sigpac}): "
                 f"{row.scenario}\n{row.peak_kwp:.0f} kWp, {row.specific_yield_kwh_kwp:.0f} "
                 f"kWh/kWp, NPV {row.npv_eur / 1e3:,.0f} k€", fontsize=8)
    return fig


# ============================================================
# FIGURES - irradiance (chapter 5)
# ============================================================

@figure("irradiance_bases_alpicat.png")
def fig_irradiance(ctx):
    import rasterio
    from rasterio.windows import from_bounds
    from greenshadow.shader import (reconstruct_poa_from_basis, reconstruct_tracking_poa,
                                    reconstruct_vertical_poa)
    plt = _plt()
    centre = ctx.best[ctx.best.parcel_id == SHOWCASE_PARCEL].geometry.iloc[0].centroid
    half = 300.0
    bounds = (centre.x - half, centre.y - half, centre.x + half, centre.y + half)
    year = ctx.path("2023")

    def read(name, bands):
        with rasterio.open(year / name) as src:
            window = from_bounds(*bounds, transform=src.transform)
            return [src.read(b, window=window, out_shape=(600, 600)).astype(float)
                    for b in bands]

    b_z, b_e, b_n, d_sky, ghi = read("annual_solar_exposure_no_vegetation_fourier_poa.tif",
                                     (1, 2, 3, 4, 5))
    poa = reconstruct_poa_from_basis(b_z, b_e, b_n, d_sky, ghi, tilt_deg=30.0,
                                     azimuth_deg=180.0, albedo=0.2)
    vertical = reconstruct_vertical_poa(
        read("annual_solar_exposure_no_vegetation_vertical_basis.tif", (1, 2, 3, 4)),
        d_sky, ghi, facing_azimuth_deg=180.0)
    tracking = reconstruct_tracking_poa(
        read("annual_solar_exposure_no_vegetation_tracking_basis.tif", (1, 2, 3, 4, 5, 6)),
        kind="single_axis")
    panels = (("Global horizontal (GHI)", ghi), ("South 30° (fourier_poa)", poa),
              ("Vertical, facing South (vertical_basis)", sum(vertical)),
              ("N-S single-axis tracker (tracking_basis)", sum(tracking)))
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3))
    vmax = max(np.nanpercentile(p, 99) for _, p in panels) / 1000.0
    for ax, (title, data) in zip(axes, panels):
        image = ax.imshow(data / 1000.0, cmap="magma", vmin=0, vmax=vmax,
                          extent=(bounds[0], bounds[2], bounds[1], bounds[3]))
        ax.set_title(title, fontsize=8)
        ax.set_axis_off()
    fig.colorbar(image, ax=axes, fraction=0.015, label="kWh/m² in 2023")
    return fig


# ============================================================
# FIGURES - losses (chapter 6)
# ============================================================

LOSS_ORDER = ("soiling", "iam", "temperature", "lid", "mismatch", "dc_cable", "inverter",
              "clipping", "ac_cable", "availability", "transformer", "mv_line")

#: The mountings of the waterfall: (label, mounting, tilt, azimuth, bifacial, tracker).
WATERFALL = (("Fixed South 30°", "fixed", 30.0, 180.0, False, False),
             ("Single-axis tracker", "single_axis", None, None, False, True),
             ("Dual-axis tracker", "dual_axis", None, None, False, True),
             ("Vertical bifacial E-W", "vertical_EW", None, None, True, False))


@figure("loss_waterfall_alpicat.png")
def fig_waterfall(ctx):
    from greenshadow.site_factors import LossModel, loss_chain, site_factors_for
    plt = _plt()
    table = pd.read_csv(ctx.path("site_loss_factors_parcels.csv"))
    losses = LossModel(agricultural=True)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, (label, mounting, tilt, azimuth, bifacial, tracker) in enumerate(WATERFALL):
        row = site_factors_for(table, mounting, tilt, azimuth)
        chain = loss_chain(losses, row, bifacial=bifacial, tracker=tracker, p_ac_kw=800.0)
        left = [1.0]
        for term in LOSS_ORDER:
            left.append(left[-1] * (1.0 - chain[f"loss_{term}"]))
        ax.step(np.arange(len(left)), np.array(left) * 100, where="post",
                color=PALETTE[i], lw=1.6, label=f"{label}: PR {chain['pr_equivalent']:.3f}")
    ax.set_xticks(np.arange(len(LOSS_ORDER) + 1),
                  ["POA"] + [t.replace("_", " ") for t in LOSS_ORDER], rotation=35, ha="right")
    ax.set_ylabel("energy left, % of POA × η")
    ax.set_title("Loss chain from the plane of array to the connection point, Alpicat 2023 "
                 "weather, 800 kW plant")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(axis="y", lw=0.3)
    return fig


def _south_30(ctx):
    """Hourly effective POA and cell temperatures of a South 30° panel at Alpicat."""
    import pvlib
    from greenshadow.site_factors import LossModel, _effective_poa, _hourly_weather
    frame, _ = _hourly_weather(ctx.weather, LATITUDE_DEG, LONGITUDE_DEG, "disc", None)
    poa, effective = _effective_poa(frame, 30.0, 180.0, 0.2)
    losses = LossModel()
    values = losses.resolved()
    wind = np.hypot(frame["windSpeedEast"], frame["windSpeedNorth"]).fillna(1.0).to_numpy()
    cells = {}
    for klass in ("free_standing", "semi_integrated"):
        u = ctx.catalogue.thermal_u[klass]
        cells[klass] = np.asarray(pvlib.temperature.pvsyst_cell(
            poa, frame["airTemperature"].to_numpy(dtype=float), wind, u_c=u.uc, u_v=u.uv,
            module_efficiency=values["efficiency"]), dtype=float)
    return poa, effective, cells, losses, values


@figure("cell_temperature_alpicat.png")
def fig_cell_temperature(ctx):
    plt = _plt()
    poa, effective, cells, _, _ = _south_30(ctx)
    producing = effective > 50.0
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    bins = np.arange(-5, 76, 2.5)
    for colour, (klass, cell) in zip(("#D55E00", "#0072B2"), cells.items()):
        ax.hist(cell[producing], bins=bins, histtype="step", lw=1.6, color=colour,
                weights=poa[producing] / poa[producing].sum() * 100,
                label=f"{klass.replace('_', ' ')}: p95 "
                      f"{np.percentile(cell[producing], 95):.0f} °C")
    ax.set_xlabel("cell temperature, °C")
    ax.set_ylabel("% of the POA energy")
    ax.set_title("Cell temperature of a South 30° panel while it produces (PVsyst model, "
                 "Alpicat 2023)")
    ax.legend(fontsize=7, frameon=False)
    return fig


@figure("clipping_alpicat.png")
def fig_clipping(ctx):
    plt = _plt()
    poa, effective, cells, losses, values = _south_30(ctx)
    gamma = values["gamma_pmp"]
    factor = 1.0 + gamma * (cells["free_standing"] - 25.0)
    pre = ((1 - values["soiling"]) * (1 - values["lid"]) * (1 - values["mismatch"])
           * (1 - values["dc_cable_stc"]))
    dc = np.sort(effective / 1000.0 * factor * pre)[::-1]
    dc = dc[dc > 0]
    limit = 1.0 / (losses.dc_ac_ratio * values["inverter_efficiency"])
    clipped = np.clip(dc - limit, 0, None).sum() / dc.sum()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    hours = np.arange(len(dc))
    ax.plot(hours, dc, color=KIND_COLOURS["pv_field"], lw=1.4, label="DC power")
    ax.fill_between(hours, np.minimum(dc, limit), dc, color="#E69F00", alpha=0.6,
                    label=f"clipped: {clipped:.2%} of the DC energy")
    ax.axhline(limit, color="0.2", ls="--", lw=0.8,
               label=f"inverter limit (DC/AC {losses.dc_ac_ratio:g})")
    ax.set_xlabel("hours of the year, sorted")
    ax.set_ylabel("DC power, per unit of STC")
    ax.set_title("Sorted DC power of a South 30° array, Alpicat 2023")
    ax.legend(fontsize=7, frameon=False)
    return fig


@figure("cable_loss.png")
def fig_cable_loss(ctx):
    from greenshadow.site_factors import cable_loss
    plt = _plt()
    sections = [row["section_mm2"] for row in ctx.catalogue.cable_sections]
    lengths = np.linspace(5, 300, 60)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    cases = ((axes[0], "DC string, 10 kW at 800 V", 10_000.0, 800.0, 1,
              [s for s in sections if 4 <= s <= 16]),
             (axes[1], "LV three-phase, 50 kW at 400 V", 50_000.0, 400.0, 3,
              [s for s in sections if 25 <= s <= 240]))
    for ax, title, power, voltage, phases, chosen in cases:
        for i, section in enumerate(chosen):
            loss = [cable_loss(power, length, voltage, section, phases=phases,
                               catalogue=None)["loss_frac"] * 100 for length in lengths]
            ax.plot(lengths, loss, color=PALETTE[i % len(PALETTE)], lw=1.3,
                    label=f"{section:g} mm²")
        ax.set_xlabel("cable length, m")
        ax.set_ylabel("Joule loss at rated power, %")
        ax.set_title(title)
        ax.set_ylim(0, 5)
        ax.legend(fontsize=7, frameon=False, ncol=2)
    return fig


# ============================================================
# FIGURES - costs (chapter 7)
# ============================================================

CAPEX_ITEMS = ("modules", "inverter", "structure", "bos", "civil", "fence", "soft",
               "monitoring")


@figure("capex_by_system.png")
def fig_capex(ctx):
    plt = _plt()
    table = ctx.described
    fig, ax = plt.subplots(figsize=(10, 4.2))
    bottom = np.zeros(len(table))
    x = np.arange(len(table))
    colours = ("#0072B2", "#56B4E9", "#E69F00", "#F0E442", "#8c6d46", "#999999",
               "#CC79A7", "#009E73")
    for colour, item in zip(colours, CAPEX_ITEMS):
        values = table[f"{item}_eur_wp"].to_numpy()
        ax.bar(x, values, bottom=bottom, color=colour, label=item, width=0.7)
        bottom += values
    central = table["capex_eur_wp_central"].to_numpy()
    ax.errorbar(x, central, yerr=[central - table["capex_eur_wp_low"],
                                  table["capex_eur_wp_high"] - central],
                fmt="none", ecolor="black", lw=0.9, capsize=3)
    ax.set_xticks(x, table.index, rotation=40, ha="right", fontsize=7)
    for tick, scope in zip(ax.get_xticklabels(), table["scope"]):
        tick.set_color(KIND_COLOURS[scope])
    ax.set_ylabel("capex, €/Wp")
    ax.set_title("Capital cost by item at the reference size (roofs 5 or 100 kWp, parcels "
                 "1 MWp on 2 ha), central; whiskers low–high; without connection")
    ax.legend(fontsize=7, ncol=4, frameon=False)
    return fig


def _capex_at(ctx, key, kwp):
    """Capex per Wp of one system at ``kwp``, costed as describe_catalogue does."""
    from greenshadow.pv_catalogue import estimate_capex
    from greenshadow.site_factors import LossModel
    catalogue = ctx.catalogue
    if key.startswith("roof_"):
        system = next(s for s in _roof_systems() if s.key == key)
        residential = kwp <= catalogue.design_rule("residential_max_kwp")
        p_ac = kwp / LossModel().dc_ac_ratio
        capex = estimate_capex(
            catalogue, peak_kwp=kwp, p_ac_kw=p_ac,
            module="module_full_black" if residential else "module_topcon_mono",
            structure=system.structure_cost_key, bos="bos_roof", civil="roof_works",
            labour="labour_roof_residential" if residential else "labour_roof_commercial")
        return capex["capex_eur"] / (kwp * 1000.0)
    system = _system(key)
    items = system.cost_items(catalogue)
    area_ha = kwp / 500.0
    p_ac = kwp / LossModel(agricultural=True).dc_ac_ratio
    capex = estimate_capex(
        catalogue, peak_kwp=kwp, p_ac_kw=p_ac, module=items["module"],
        structure=items["structure"], bos="bos_ground", civil=items["civil"],
        inverter=items["inverter"],
        fence_m=4.0 * np.sqrt(area_ha * 10_000.0) if items["fenced"] else 0.0,
        monitoring=items["monitoring"])
    return capex["capex_eur"] / (kwp * 1000.0)


@figure("capex_vs_size.png")
def fig_capex_size(ctx):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    curves = (("roof_coplanar_tile", np.geomspace(2, 100, 40), KIND_COLOURS["roof"], "-"),
              ("roof_coplanar_sheet", np.geomspace(10, 2000, 40), KIND_COLOURS["roof"], "--"),
              ("pv_fixed", np.geomspace(100, 20000, 40), KIND_COLOURS["pv_field"], "-"),
              ("apv_overhead", np.geomspace(100, 20000, 40), KIND_COLOURS["agrivoltaic"], "-"),
              ("apv_vertical_bifacial", np.geomspace(100, 20000, 40),
               KIND_COLOURS["agrivoltaic"], "--"))
    for key, sizes, colour, style in curves:
        ax.plot(sizes, [_capex_at(ctx, key, kwp) for kwp in sizes], color=colour, ls=style,
                lw=1.5, label=key)
    ax.set_xscale("log")
    ax.set_xlabel("plant size, kWp")
    ax.set_ylabel("capex, €/Wp (central)")
    ax.set_title("Economies of scale: margin, labour and soft costs × (P / 100 kWp)^−b")
    ax.legend(fontsize=7, frameon=False)
    ax.grid(lw=0.3, which="both")
    return fig


# ============================================================
# FIGURES - grid (chapter 8)
# ============================================================

@figure("grid_decision_tree.svg")
def fig_decision_tree(ctx):
    plt = _plt()
    rules, _ = ctx.catalogue.grid_rules("ES")

    def value(key):
        return rules[key].central

    boxes = [
        (0.5, 0.92, "AC power of the roof or parcel plant, P", "0.9"),
        (0.12, 0.62, f"P ≤ {value('self_consumption_exempt_kw'):.0f} kW,\non a building\n"
                     "LV_internal\nthe building's own supply", "#cfe3f3"),
        (0.37, 0.62, f"P ≤ {value('lv_max_kw'):.0f} kW\nLV\nMV/LV transformer\n"
                     f"within {value('lv_search_radius_m'):.0f} m,\nelse "
                     f"{value('lv_length_building_m'):.0f} / "
                     f"{value('lv_length_parcel_m'):.0f} m assumed", "#cfe3f3"),
        (0.63, 0.62, f"P ≤ {value('mv_max_kw') / 1000:.1f} MW "
                     f"({rules['mv_max_kw'].low / 1000:.0f}–{rules['mv_max_kw'].high / 1000:.0f})"
                     f"\nMV ({value('mv_voltage_kv'):.0f} kV)\nbusbar or line tap\n"
                     f"within {value('mv_search_radius_m') / 1000:.0f} km,\n"
                     "step-up substation", "#cfe3f3"),
        (0.88, 0.62, "larger\nHV_out_of_scope\nflagged, not costed", "0.9"),
        (0.5, 0.2, f"Connection point by method (least cost, nearest, Voronoi, service "
                   f"area, feeder); length = distance × {value('routing_factor'):.1f};\n"
                   "cost, line loss and the node's published room reported per site, "
                   "never used to choose the system", "#fdebd0"),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for x, y, text, colour in boxes:
        ax.text(x, y, text, ha="center", va="center", fontsize=8,
                bbox={"boxstyle": "round,pad=0.5", "fc": colour, "ec": "0.4"})
    for x in (0.12, 0.37, 0.63, 0.88):
        ax.annotate("", xy=(x, 0.76), xytext=(0.5, 0.88),
                    arrowprops={"arrowstyle": "->", "color": "0.3"})
        if x < 0.8:
            ax.annotate("", xy=(0.5, 0.29), xytext=(x, 0.47),
                        arrowprops={"arrowstyle": "->", "color": "0.3"})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.set_title("Grid level and connection (Spanish rules of the catalogue; central values)")
    return fig


def _grid_axes(ctx, ax, extent):
    grid = ctx.grid
    lines = grid.lines
    styles = {"HV": ("#000000", 1.6), "MV": ("#D55E00", 1.0), "MV/LV": ("#E69F00", 0.6),
              "unknown": ("#999999", 0.5)}
    for level, (colour, width) in styles.items():
        chosen = lines[lines.voltage_level == level]
        if len(chosen):
            chosen.plot(ax=ax, color=colour, lw=width, label=f"{level} line")
    nodes = grid.nodes
    secondary = nodes[nodes.kind == "secondary_substation"]
    if len(secondary):
        secondary.plot(ax=ax, color="#56B4E9", markersize=8, label="MV/LV transformer (OSM)")
    primary = nodes[nodes.kind != "secondary_substation"].copy()
    published = primary[primary.available_mw.notna()]
    if len(published):
        sizes = 25 + 6 * published.available_mw.fillna(0).to_numpy()
        published.plot(ax=ax, color="#0072B2", markersize=sizes, marker="s",
                       label="substation with published capacity (size: MW free)")
        for _, node in published.drop_duplicates("name").iterrows():
            if extent[0] <= node.geometry.x <= extent[2] and extent[1] <= node.geometry.y <= extent[3]:
                ax.annotate(node["name"], (node.geometry.x, node.geometry.y), fontsize=7,
                            xytext=(4, 4), textcoords="offset points")
    ax.set_xlim(extent[0], extent[2])
    ax.set_ylim(extent[1], extent[3])
    ax.set_aspect("equal")
    ax.set_axis_off()


def _alpicat_extent(ctx, margin=1500.0):
    """The parcels and the MV nodes their best plants would connect to."""
    demand = ctx.layer("parcel_pv.gpkg", "connection_demand")
    x0, y0, x1, y1 = ctx.best.total_bounds
    if len(demand):
        dx0, dy0, dx1, dy1 = demand.to_crs(ctx.best.crs).total_bounds
        x0, y0, x1, y1 = min(x0, dx0), min(y0, dy0), max(x1, dx1), max(y1, dy1)
    side = max(x1 - x0, y1 - y0) / 2.0 + margin
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    return (cx - side, cy - side, cx + side, cy + side)


@figure("grid_map_alpicat.png")
def fig_grid_map(ctx):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.5, 7))
    extent = _alpicat_extent(ctx, 1500.0)
    ctx.best.plot(ax=ax, color="0.88", lw=0)
    _grid_axes(ctx, ax, extent)
    ax.legend(fontsize=7, loc="lower left", frameon=True)
    ax.set_title("The grid around Alpicat: OSM lines and transformers, Endesa's published "
                 "access capacity (MV and HV nodes)", fontsize=9)
    return fig


@figure("grid_assignment_alpicat.png")
def fig_grid_assignment(ctx):
    import geopandas as gpd
    plt = _plt()
    cells = gpd.read_file(ctx.path("grid/voronoi_cells.gpkg"))
    lines = ctx.layer("parcel_pv.gpkg", "connection_lines")
    lines = lines[lines.capacity_mode == "independent"]
    extent = _alpicat_extent(ctx, 1000.0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    parcels = ctx.best.copy()
    centroids = parcels.geometry.centroid
    joined = gpd.sjoin(gpd.GeoDataFrame(geometry=centroids, crs=parcels.crs),
                       cells[["name", "geometry"]], how="left")
    parcels["cell"] = joined["name"].groupby(level=0).first().reindex(parcels.index)
    names = sorted(parcels["cell"].dropna().unique())
    colour = {name: PALETTE[i % len(PALETTE)] for i, name in enumerate(names)}
    cells.boundary.plot(ax=axes[0], color="0.3", lw=0.8)
    parcels.plot(ax=axes[0], color=[colour.get(c, "0.85") for c in parcels["cell"]], lw=0)
    for name in names:
        axes[0].plot([], [], color=colour[name], lw=6, label=name)
    axes[0].legend(fontsize=7, loc="lower left")
    axes[0].set_title("Voronoi: each parcel to the nearest MV node's cell", fontsize=9)
    parcels.plot(ax=axes[1], color="0.88", lw=0)
    nodes = sorted(lines.connection_node_id.dropna().unique())
    node_colour = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(nodes)}
    for node in nodes:
        chosen = lines[lines.connection_node_id == node]
        label = node.split(":")[-1] if len(node) < 30 else node[:28]
        chosen.plot(ax=axes[1], color=node_colour[node], lw=0.5, alpha=0.7)
    levels = lines.grid_level.value_counts()
    axes[1].set_title("Least cost: the line of each parcel's best plant "
                      f"({', '.join(f'{k} {v}' for k, v in levels.items())})", fontsize=9)
    for ax in axes:
        _grid_axes(ctx, ax, extent)
    return fig


@figure("grid_demand_alpicat.png")
def fig_grid_demand(ctx):
    plt = _plt()
    demand = ctx.layer("parcel_pv.gpkg", "connection_demand").sort_values("requested_mw")
    fig, ax = plt.subplots(figsize=(7, 2.8))
    y = np.arange(len(demand))
    ax.barh(y - 0.25, demand.requested_mw, 0.25, color="#999999",
            label="asked by every parcel's best (unconstrained)")
    ax.barh(y, demand.available_mw, 0.25, color="#0072B2", label="published free capacity")
    ax.barh(y + 0.25, demand.connected_mw, 0.25, color="#009E73",
            label="taken claiming capacity in turn")
    ax.set_yticks(y, [f"{n} ({k} parcels)" for n, k in zip(demand.name, demand.n_sites)])
    ax.set_xscale("symlog", linthresh=1.0)
    ax.set_xlabel("MW")
    ax.set_title("Demand on the MV nodes against their published room, Alpicat")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    return fig


@figure("osm_quality_alpicat.png")
def fig_osm_quality(ctx):
    plt = _plt()
    quality = ctx.grid.quality.sort_values("mv_km_per_km2")
    fig, ax = plt.subplots(figsize=(7, 3))
    colours = ["#D55E00" if flag else "#009E73" for flag in quality.mv_topology_incomplete]
    ax.bar(np.arange(len(quality)), quality.mv_km_per_km2, color=colours)
    ax.axhline(0.5, color="0.2", ls="--", lw=0.8, label="0.5 km/km²: below, MV topology "
                                                       "taken as incomplete")
    ax.set_xticks(np.arange(len(quality)), quality.municipality_code, rotation=90, fontsize=6)
    ax.set_ylabel("OSM MV lines, km/km²")
    ax.set_title("OSM's medium-voltage coverage of the municipalities within 5 km")
    ax.legend(fontsize=7, frameon=False)
    return fig


# ============================================================
# FIGURES - crop light (chapter 9)
# ============================================================

#: The sections the crop-light figures compare: (system key, direction, crop).
LIGHT_CASES = (("apv_interspace", "EW", "cereal"), ("apv_overhead", "EW", "cereal"),
               ("apv_vertical_bifacial", "NS", "cereal"), ("apv_single_axis", "NS", "cereal"),
               ("apv_overhead_st", "EW", "cereal"))


def _light_case(ctx, key, direction, crop):
    from greenshadow.parcel_pv import _cross_section, _section
    system = _system(key)
    pitch = float(ctx.crops.crops[crop].pitches_m[key][0])
    cross = _cross_section(system, direction, ctx.module)
    section = _section(system, cross, direction, pitch)
    tau = ctx.catalogue.module_technologies[system.module_tech].transmittance.central
    return system, cross, section, pitch, tau


@figure("wind_tybakio.png")
def fig_wind_tybakio(ctx):
    """The mean wind at 100 m over Tympaki and the turbines placed."""
    import geopandas as gpd
    import rasterio

    plt = _plt()
    run = ctx.tybakio
    with rasterio.open(run / "wind" / "gwa_wind_speed_100m.tif") as src:
        speed = src.read(1, masked=True)
        bounds = src.bounds
        crs = src.crs or "EPSG:4326"
    turbines = gpd.read_file(run / "wind.gpkg", layer="wind_turbines").to_crs(crs)
    parcels = gpd.read_parquet(run / "parcels" / "crete_parcels.parquet")
    outline = gpd.GeoSeries([parcels.geometry.union_all().buffer(0)],
                            crs=parcels.crs).to_crs(crs)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    image = ax.imshow(speed, extent=(bounds.left, bounds.right, bounds.bottom, bounds.top),
                      cmap="viridis", vmin=2, vmax=10)
    outline.boundary.plot(ax=ax, color="white", lw=0.8)
    ax.scatter(turbines.geometry.x, turbines.geometry.y, marker="^", s=28,
               c=[PALETTE[int(c) - 1] for c in turbines["iec_class"]], edgecolor="black",
               lw=0.5)
    for c in sorted(turbines["iec_class"].unique()):
        ax.scatter([], [], marker="^", s=28, c=PALETTE[int(c) - 1], edgecolor="black",
                   lw=0.5, label=f"IEC class {int(c)}: {(turbines.iec_class == c).sum()}")
    ax.legend(fontsize=8, loc="lower right")
    fig.colorbar(image, ax=ax, shrink=0.8, label="Mean wind speed at 100 m (GWA), m/s")
    ax.set_title(f"Tympaki: {len(turbines)} reference turbines on the windiest eligible land",
                 fontsize=9)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    return fig


@figure("crop_light_rays.png")
def fig_rays(ctx):
    import pvlib
    from greenshadow.crop_light import _tracker_segments, tracker_rotation
    plt = _plt()
    times = pd.DatetimeIndex(["2023-06-21 07:00", "2023-06-21 12:00", "2023-06-21 16:00"],
                             tz="UTC")
    sun = pvlib.solarposition.get_solarposition(times, LATITUDE_DEG, LONGITUDE_DEG)
    fig, axes = plt.subplots(len(LIGHT_CASES) - 1, 1, figsize=(8, 9))
    hour_colours = ("#E69F00", "#CC79A7", "#56B4E9")
    for ax, (key, direction, crop) in zip(axes, LIGHT_CASES[:-1]):
        system, cross, section, pitch, tau = _light_case(ctx, key, direction, crop)
        offsets = (-pitch, 0.0, pitch)
        _draw_ground(ax, -1.5 * pitch, 1.5 * pitch)
        for colour, (stamp, row) in zip(hour_colours, sun.iterrows()):
            altitude = np.radians(row["apparent_elevation"])
            across = np.radians(row["azimuth"] - (section.row_azimuth_deg + 90.0))
            s_u, s_z = np.cos(altitude) * np.cos(across), np.sin(altitude)
            if section.tracker:
                theta = tracker_rotation(section, np.array([s_u]), np.array([s_z]))
                base = _tracker_segments(section, theta)
            else:
                base = np.asarray(section.segments, dtype=float)
            for offset in offsets:
                for u0, z0, u1, z1 in base:
                    a = u0 + offset - z0 * s_u / s_z
                    b = u1 + offset - z1 * s_u / s_z
                    ax.fill([u0 + offset, u1 + offset, b, a], [z0, z1, 0, 0], color=colour,
                            alpha=0.12, lw=0)
                    ax.plot([min(a, b), max(a, b)], [-0.05, -0.05], color=colour, lw=3)
                    if section.tracker:
                        ax.plot([u0 + offset, u1 + offset], [z0, z1], color=colour, lw=1.2)
            ax.plot([], [], color=colour, lw=3,
                    label=f"{stamp:%H:%M} UTC (sun {row['apparent_elevation']:.0f}°)")
        if not section.tracker:
            for offset in offsets:
                for u0, z0, u1, z1 in section.segments:
                    ax.plot([u0 + offset, u1 + offset], [z0, z1],
                            color=KIND_COLOURS["agrivoltaic"], lw=3)
        ax.set_xlim(-1.5 * pitch, 1.5 * pitch)
        ax.set_ylim(-0.3, 6.5)
        ax.set_aspect("equal")
        ax.set_title(f"{key}, {direction} rows, pitch {pitch:g} m", fontsize=8)
        ax.legend(fontsize=6, frameon=False, loc="upper right")
    axes[-1].set_xlabel("across the rows, m")
    fig.suptitle("Sun rays and shadows across the rows on 21 June at Alpicat", fontsize=9)
    return fig


@figure("crop_light_profile.png")
def fig_light_profile(ctx):
    from greenshadow.crop_light import ground_light
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, (key, direction, crop) in enumerate(LIGHT_CASES):
        system, cross, section, pitch, tau = _light_case(ctx, key, direction, crop)
        u, reduction = ground_light(section, pitch, ctx.sun, tau=tau,
                                    months=ctx.crops.crops[crop].months)
        ax.plot(u / pitch, reduction * 100, color=PALETTE[i], lw=1.5,
                label=f"{key} {direction} {pitch:g} m (mean {reduction.mean():.0%})")
    ax.set_xlabel("position across the pitch, × pitch (row on 0)")
    ax.set_ylabel("light lost against the open field, %")
    ax.set_title("Reduction of light across one pitch over the cereal's months "
                 "(Nov–Jun), clear-sky year")
    ax.legend(fontsize=7, frameon=False)
    ax.set_ylim(0, 100)
    return fig


@figure("crop_light_months.png")
def fig_light_months(ctx):
    from greenshadow.crop_light import ground_light
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 3.4))
    months = np.arange(1, 13)
    calendar = set(ctx.crops.crops["cereal"].months)
    for i, (key, direction, crop) in enumerate(LIGHT_CASES):
        system, cross, section, pitch, tau = _light_case(ctx, key, direction, crop)
        values = [ground_light(section, pitch, ctx.sun, tau=tau, months=[m])[1].mean() * 100
                  for m in months]
        ax.plot(months, values, color=PALETTE[i], lw=1.5, marker="o", ms=3,
                label=f"{key} {direction}")
    for m in months:
        if m in calendar:
            ax.axvspan(m - 0.5, m + 0.5, color=CROP, alpha=0.25, lw=0)
    ax.set_xticks(months)
    ax.set_xlabel("month (green: cereal in the field)")
    ax.set_ylabel("light lost, %")
    ax.set_title("Mean reduction of light by month, clear-sky year at Alpicat")
    ax.legend(fontsize=7, frameon=False, ncol=2)
    return fig


@figure("crop_response.png")
def fig_response(ctx):
    plt = _plt()
    raw = ctx.crops_yaml
    entries = [("default", raw["default"])] + list(raw["crops"].items())
    n = len(entries)
    cols = 5
    fig, axes = plt.subplots(int(np.ceil(n / cols)), cols, figsize=(11, 2.1 * np.ceil(n / cols)),
                             sharex=True, sharey=True)
    x = np.linspace(0, 1, 101)
    for ax, (key, entry) in zip(axes.flat, entries):
        threshold, slope = entry["threshold"], entry["slope"]
        for case, (t, s), style in (("optimistic", (threshold["high"], slope["low"]), ":"),
                                    ("central", (threshold["central"], slope["central"]), "-"),
                                    ("pessimistic", (threshold["low"], slope["high"]), "--")):
            ax.plot(x, np.clip(1 - s * np.clip(x - t, 0, None), 0, 1), ls=style,
                    color=KIND_COLOURS["agrivoltaic"], lw=1.2, label=case)
        ax.axhline(0.6, color="#D55E00", lw=0.7)
        ax.set_title(key, fontsize=8)
        ax.grid(lw=0.2)
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=6, frameon=False)
    fig.supxlabel("reduction of light on the crop")
    fig.supylabel("relative yield")
    fig.suptitle("Shade response of each crop (Laub et al. 2022, piecewise linear); red: "
                 "the 60 % of the 40 % rule", fontsize=9)
    return fig


# ============================================================
# FIGURES - compliance and selection (chapter 10)
# ============================================================

@figure("pareto_alpicat.png")
def fig_pareto(ctx):
    plt = _plt()
    rows = ctx.scenarios[ctx.scenarios.parcel_id == SHOWCASE_PARCEL]
    fig, ax = plt.subplots(figsize=(7, 4))
    norm = plt.Normalize(rows.npv_eur.min() / 1e3, rows.npv_eur.max() / 1e3)
    for kind, marker in (("pv_field", "s"), ("agrivoltaic", "o")):
        chosen = rows[rows.kind == kind]
        points = ax.scatter(chosen.energy_mwh, chosen.relative_agri_production_low,
                            c=chosen.npv_eur / 1e3, cmap="viridis", norm=norm, marker=marker,
                            s=28, edgecolor="none", label=kind)
    front = rows[rows.pareto.astype(bool)]
    ax.scatter(front.energy_mwh, front.relative_agri_production_low, facecolor="none",
               edgecolor="black", s=60, lw=0.8, label="Pareto front")
    feasible = rows[rows.feasible.astype(bool)]
    ax.scatter(feasible.energy_mwh, feasible.relative_agri_production_low, marker="x",
               color="#D55E00", s=20, lw=0.8, label="feasible (40 % rule, land loss)")
    ax.axhline(0.6, color="#D55E00", lw=0.7, ls="--")
    fig.colorbar(points, ax=ax, label="NPV, k€")
    ax.set_xlabel("energy, MWh/year")
    ax.set_ylabel("R, pessimistic")
    ax.set_title(f"Every scenario of parcel {SHOWCASE_PARCEL}: energy against the farm's "
                 "production", fontsize=9)
    ax.legend(fontsize=7, frameon=False, loc="lower left")
    return fig


@figure("crop_system_matrix_alpicat.png")
def fig_matrix(ctx):
    plt = _plt()
    matrix = pd.read_csv(ctx.path("parcel_pv_crop_system_matrix.csv"))
    pivot = matrix.groupby(["crop", "system"]).relative_agri_production_low.max().unstack()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    image = ax.imshow(pivot.to_numpy(), cmap="RdYlGn", vmin=0.3, vmax=1.0, aspect="auto")
    for (i, j), value in np.ndenumerate(pivot.to_numpy()):
        if np.isfinite(value):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6,
                    fontweight="bold" if value >= 0.6 else "normal")
    ax.set_xticks(np.arange(pivot.shape[1]), pivot.columns, rotation=35, ha="right",
                  fontsize=7)
    ax.set_yticks(np.arange(pivot.shape[0]), pivot.index, fontsize=7)
    fig.colorbar(image, ax=ax, label="R, pessimistic (best direction and pitch)")
    ax.set_title("Crop × system on Alpicat's typical parcel (bold: within the 40 % rule)",
                 fontsize=9)
    return fig


@figure("win_rate_alpicat.png")
def fig_win_rate(ctx):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3))
    bins = np.linspace(0, 1, 21)
    ax.hist(ctx.best.best_win_rate.dropna(), bins=bins, color=KIND_COLOURS["pv_field"],
            alpha=0.7, label=f"best (median {ctx.best.best_win_rate.median():.2f})")
    compliant = ctx.best.best_compliant_win_rate.dropna()
    ax.hist(compliant, bins=bins, histtype="step", lw=1.8, color=KIND_COLOURS["agrivoltaic"],
            label=f"best that keeps the farm (median {compliant.median():.2f})")
    ax.set_xlabel("win rate: share of the Monte Carlo draws it has the parcel's best NPV")
    ax.set_ylabel("parcels")
    ax.set_title("How robust each parcel's choice is, Alpicat (200 draws)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    return fig


# ============================================================
# FIGURES - economics (chapter 11)
# ============================================================

#: The reference plant of the cash-flow example: the fixed PV field of the
#: catalogue table at a yield of this many kWh/kWp.
CASHFLOW_YIELD = 1650.0


def _cashflow_example(ctx):
    from greenshadow.parcel_pv import Economics, project_cashflows
    from greenshadow.pv_catalogue import inverter_replacement
    row = ctx.described.loc["pv_fixed"]
    kwp = row.reference_kwp
    capex = row.capex_eur_wp_central * kwp * 1000.0
    opex = row.opex_eur_kwp_year * kwp
    year, cost = inverter_replacement(ctx.catalogue, row.inverter_eur_wp * kwp * 1000.0)
    economics = Economics()
    result = project_cashflows(peak_kwp=kwp, energy_mwh=kwp * CASHFLOW_YIELD / 1000.0,
                               capex_eur=capex, opex_eur_year=opex, agri_delta_eur_year=0.0,
                               economics=economics, one_off_eur={year: cost})
    return result, economics, capex, opex, (year, cost)


@figure("cashflows.png")
def fig_cashflows(ctx):
    plt = _plt()
    result, economics, *_ = _cashflow_example(ctx)
    flows = result["cashflows"]
    years = np.arange(len(flows))
    discounted = flows * (1 + economics.discount_rate) ** -years
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.bar(years, flows / 1e3, color=np.where(flows >= 0, "#009E73", "#D55E00"))
    ax.plot(years, np.cumsum(discounted) / 1e3, color="black", lw=1.4,
            label=f"cumulative discounted ({economics.discount_rate:.0%}): NPV "
                  f"{result['npv_eur'] / 1e3:,.0f} k€")
    ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xlabel("year")
    ax.set_ylabel("k€")
    ax.set_title(f"Cash flows of a 1 MWp fixed PV field at {CASHFLOW_YIELD:.0f} kWh/kWp, "
                 f"{economics.electricity_price_eur_mwh:.0f} €/MWh; IRR "
                 f"{result['irr']:.1%}, LCOE {result['lcoe_eur_mwh']:.0f} €/MWh", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return fig


#: Figure 14 of the Italian guidelines (2022): LCOE of ground-mounted fixed
#: PV and of agrivoltaics, EUR/MWh.
IT_LCOE_2022 = {"pv_field": (55.0, 69.0), "agrivoltaic": (73.0, 93.0)}


@figure("lcoe_by_system_alpicat.png")
def fig_lcoe(ctx):
    plt = _plt()
    rows = ctx.scenarios.dropna(subset=["lcoe_eur_mwh"])
    order = (rows.groupby("system").lcoe_eur_mwh.median().sort_values().index.tolist())
    data = [rows[rows.system == key].lcoe_eur_mwh.to_numpy() for key in order]
    kinds = [rows[rows.system == key].kind.iloc[0] for key in order]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    parts = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
    for patch, kind in zip(parts["boxes"], kinds):
        patch.set_facecolor(KIND_COLOURS[kind])
        patch.set_alpha(0.6)
    for kind, (low, high) in IT_LCOE_2022.items():
        ax.axhspan(low, high, color=KIND_COLOURS[kind], alpha=0.12, lw=0,
                   label=f"Italian guidelines fig. 14 (2022): {kind} {low:.0f}–{high:.0f}")
    ax.set_xticks(np.arange(1, len(order) + 1), order, rotation=35, ha="right", fontsize=7)
    ax.set_ylabel("LCOE, €/MWh (without connection)")
    ax.set_title("LCOE of every Alpicat scenario by system")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_ylim(0, min(250, ax.get_ylim()[1]))
    return fig


# ============================================================
# FIGURES - worked examples (chapter 12)
# ============================================================

@figure("example_building_alpicat.png")
def fig_example_building(ctx):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    rows = ctx.buildings[(ctx.buildings.part_id == EXAMPLE_BUILDING)
                         & (ctx.buildings.scenario == "best")]
    _draw_roof_plan(ctx, ax, EXAMPLE_BUILDING, "poa_best", KIND_COLOURS["roof"])
    row = rows.iloc[0]
    _scalebar(ax, 5.0)
    ax.set_title(f"Building {EXAMPLE_BUILDING}: best scenario, {row.n_modules:.0f} modules, "
                 f"{row.peak_kw:.1f} kWp", fontsize=9)
    return fig


@figure("example_parcel_alpicat.png")
def fig_example_parcel(ctx):
    plt = _plt()
    best = ctx.best[ctx.best.parcel_id == SHOWCASE_PARCEL].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, column, title in ((axes[0], "best_scenario", "best by NPV"),
                              (axes[1], "best_compliant_scenario", "best that keeps the farm")):
        scenario = best[column]
        ctx.best[ctx.best.parcel_id == SHOWCASE_PARCEL].boundary.plot(ax=ax, color="0.2")
        tables = ctx.layer("parcel_pv.gpkg", f"ppv_{scenario}",
                           f"parcel_id = '{SHOWCASE_PARCEL}'")
        kind = tables.kind.iloc[0] if len(tables) else "pv_field"
        tables.plot(ax=ax, color=KIND_COLOURS[kind], lw=0)
        ax.set_aspect("equal")
        ax.set_axis_off()
        _scalebar(ax, 20.0)
        ax.set_title(f"{title}: {scenario}", fontsize=8)
    return fig


# ============================================================
# TABLES
# ============================================================

# ---------------------------------------------------- wind (chapter 15)

@table("wind_gwa_layers")
def table_wind_gwa_layers(ctx):
    from greenshadow.wind import GWA_LAYERS
    return _md_table(("Column", "Global Wind Atlas layer"),
                     [(f"`{column}`", f"`{layer}`") for layer, column in GWA_LAYERS])


@table("wind_turbine")
def table_wind_turbine(ctx):
    return _ranges_table(ctx.catalogue.wind, 4)


def _wind_runs(ctx):
    """Every run with a ``wind.gpkg`` under the working directory's results."""
    from greenshadow.qgis_project import run_wd

    anchors = [p for p in (ctx.alpicat, ctx.tybakio, ctx.pradamano) if p is not None]
    if not anchors:
        return []
    results = run_wd(anchors[0]) / "results"
    return sorted(results.glob("*/*/wind.gpkg"))


@table("wind_pilots")
def table_wind_pilots(ctx):
    """The wind of every pilot run on disk."""
    import geopandas as gpd
    import pyogrio

    rows = []
    for path in _wind_runs(ctx):
        layers = [n for n, _ in pyogrio.list_layers(str(path))]
        parcels = gpd.read_file(path, layer="wind_parcels", ignore_geometry=True) \
            if "wind_parcels" in layers else None
        turbines = gpd.read_file(path, layer="wind_turbines", ignore_geometry=True) \
            if "wind_turbines" in layers else None
        speed = parcels["wind_speed_100m"].median() if parcels is not None else np.nan
        if turbines is None or not len(turbines):
            rows.append((f"{path.parent.parent.name} / {path.parent.name}",
                         _fmt(speed, 1), "0", "–", "–", "–", "–", "–"))
            continue
        classes = ", ".join(f"{k}: {v}" for k, v in
                            sorted(turbines["iec_class"].value_counts().items()))
        tip = "visible_pct_200m_20km"
        rows.append((
            f"{path.parent.parent.name} / {path.parent.name}", _fmt(speed, 1),
            f"{len(turbines)} ({turbines['rated_kw'].sum() / 1000:,.0f} MW)",
            f"{turbines['energy_mwh'].sum() / 1000:,.0f}",
            _fmt(turbines["capacity_factor"].median(), 2), classes,
            _fmt(turbines["lcoe_eur_mwh"].median(), 1),
            _fmt(turbines[tip].median(), 1) + " %" if tip in turbines else "–"))
    if not rows:
        return "No run with wind on disk yet."
    return _md_table(("Run", "Median wind at 100 m, m/s", "Turbines", "GWh/year",
                      "Median CF (gross)", "IEC classes", "Median LCOE, EUR/MWh",
                      "Tip seen from, within 20 km"), rows)


@table("module_formats")
def table_formats(ctx):
    rows = [(f"`{f.name}`", _fmt(f.length_mm, 0), _fmt(f.width_mm, 0), _fmt(f.area_m2, 2),
             _range(f.power_wp, 0), f.cells, f.segment, f.replaces or "–",
             _fmt(f.enabled))
            for f in ctx.catalogue.module_formats.values()]
    return _md_table(("Format", "Length mm", "Width mm", "Area m²", "Power Wp",
                      "Cells", "Segment", "Replaces", "Enabled"), rows)


@table("module_technologies")
def table_techs(ctx):
    rows = [(f"`{t.key}`", t.label, _range(t.efficiency, 3), _range(t.bifaciality, 2),
             _range(t.transmittance, 2), _range(t.gamma_pmp, 2), _range(t.lid_loss, 3),
             f"`{t.cost_key}`", t.use)
            for t in ctx.catalogue.module_technologies.values()]
    return _md_table(("Key", "Technology", "Efficiency", "Bifaciality", "Transmittance",
                      "γ %/K", "LID", "Cost key", "Use"), rows)


def _capex_rows(ctx, key):
    row = ctx.described.loc[key]
    items = ", ".join(f"{item} {row[f'{item}_eur_wp']:.3f}" for item in CAPEX_ITEMS
                      if row[f"{item}_eur_wp"] > 0)
    return [
        ("Reference size", f"{row.reference_kwp:,.0f} kWp"),
        ("Capex, €/Wp", f"{row.capex_eur_wp_central:.3f} ({row.capex_eur_wp_low:.3f}–"
                        f"{row.capex_eur_wp_high:.3f})"),
        ("Capex by item, €/Wp", items),
        ("O&M, insurance and monitoring, €/kWp/year", f"{row.opex_eur_kwp_year:.2f}"),
        ("PR of the loss chain (constant site factors)", f"{row.pr_equivalent_fallback:.3f}"),
    ]


def _table_roof_card(ctx, key):
    system = next(s for s in _roof_systems() if s.key == key)
    rows = [("Key", f"`{system.key}`"), ("Planner mount", f"`{system.mount}`"),
            ("Roof cover", system.cover or "any (flat roofs)"),
            ("Structure cost key", f"`{system.structure_cost_key}`"),
            ("Module", ctx.described.loc[key].module_tech), ("Notes", system.notes)]
    rows += _capex_rows(ctx, key)
    return _md_table(("Parameter", "Value"), rows)


def _table_parcel_card(ctx, key):
    from greenshadow.parcel_pv import _cross_section
    system = _system(key)
    pitch, crop = _crop_pitch(ctx, system)
    direction = ("points" if system.mounting == "dual_axis"
                 else "NS" if system.mounting == "single_axis" else "EW")
    cross = _cross_section(system, direction, ctx.module)
    pitches = {c.key: c.pitches_m[key] for c in ctx.crops.crops.values()
               if key in (c.pitches_m or {})}
    items = system.cost_items(ctx.catalogue)
    tilts = (f"{system.tilt_south_deg:g}° on East-West rows, {system.tilt_east_west_deg:g}° "
             f"tents on North-South rows" if system.mounting == "fixed" else
             "90° (vertical)" if system.mounting == "vertical" else
             f"tracking, ±{system.tracker_max_rotation_deg:g}°")
    rows = [
        ("Key", f"`{system.key}`"), ("Kind", system.kind),
        ("Mounting, layout", f"{system.mounting}, {system.layout}"),
        ("Table", f"{cross['config']} of {ctx.module.name}"),
        ("Tilt", tilts),
        ("Clearance (lowest edge or axis base), m", _fmt(system.clearance_m, 2)),
        ("Height of the structure, m", _fmt(cross["height"], 2)),
        ("Pitch without a crop, m", _fmt(pitch, 1) if crop is None else "set by the crop"),
        ("Pitches by crop, m", "; ".join(f"{c} {', '.join(_pitch(p) for p in v)}"
                                         for c, v in pitches.items()) or
         ("the plantation's" if system.layout != "synthetic" else "–")),
        ("Ground cover ratio", _fmt(system.ground_cover_ratio, 2)
         if system.ground_cover_ratio else "–"),
        ("Crop under the panels", _fmt(system.under_panel_cropped)),
        ("Ground lost to posts", _fmt(system.land_loss_frac, 2)),
        ("Uncropped buffer beside the table, m", _fmt(system.crop_buffer_m, 2)),
        ("Module technology", f"`{system.module_tech}`"),
        ("Bifacial gain / bifaciality", f"{system.bifacial_gain:g} / {system.bifaciality:g}"),
        ("Agricultural-priority tracking", _fmt(system.agri_priority_tracking)),
        ("Traced agronomy only", _fmt(system.traced_only)),
        ("Cost keys", f"structure `{items['structure']}`, civil `{items['civil']}`, "
                      f"O&M `{items['om']}`" + (", fence" if items["fenced"] else "")
                      + (", microclimate station" if items["monitoring"] else "")),
    ]
    rows += _capex_rows(ctx, key)
    return _md_table(("Parameter", "Value"), rows)


@table("parcel_yield_alpicat")
def table_parcel_yield(ctx):
    rows = ctx.scenarios
    systems = [s.key for s in _parcel_systems()]
    out = []
    for key in systems:
        chosen = rows[rows.system == key]
        if chosen.empty:
            out.append((f"`{key}`", "0", "–", "–", "–", "–", "–"))
            continue
        out.append((f"`{key}`", _fmt(len(chosen)), _fmt(chosen.parcel_id.nunique()),
                    _fmt(chosen.specific_yield_kwh_kwp.median(), 0),
                    _fmt(chosen.capex_eur_wp.median(), 3),
                    _fmt(chosen.lcoe_eur_mwh.median(), 1),
                    _fmt((chosen.npv_eur > 0).mean() * 100, 0)))
    return _md_table(("System", "Scenarios", "Parcels", "kWh/kWp, median",
                      "Capex €/Wp, median", "LCOE €/MWh, median", "% with NPV > 0"), out)


@table("loss_chain_fallback")
def table_loss_chain(ctx):
    from greenshadow.site_factors import LossModel, fallback_site_factors, loss_chain
    losses = LossModel(agricultural=True)
    row = fallback_site_factors(losses).iloc[0]
    cases = (("Fixed, monofacial", False, False), ("Bifacial", True, False),
             ("Tracker", False, True))
    chains = [loss_chain(losses, row, bifacial=b, tracker=t, p_ac_kw=800.0)
              for _, b, t in cases]
    out = [(term.replace("_", " "), *[f"{chain[f'loss_{term}']:.2%}" for chain in chains])
           for term in LOSS_ORDER]
    out.append(("**PR equivalent**", *[f"**{chain['pr_equivalent']:.3f}**" for chain in chains]))
    return _md_table(("Loss", *[label for label, _, _ in cases]), out)


@table("it_ratios")
def table_it_ratios(ctx):
    table = ctx.described
    base = table.loc["pv_fixed", "capex_eur_wp_central"]
    rows = []
    for key, label, target in (("apv_overhead", "Overhead, arable crops", 1.6),
                               ("apv_overhead_low", "Low overhead, permanent crops", 1.25),
                               ("pv_fixed", "Ground-mounted fixed", 1.0)):
        value = table.loc[key, "capex_eur_wp_central"]
        rows.append((label, f"`{key}`", f"{value:.3f}", f"{value / base:.2f}", f"{target:.2f}"))
    return _md_table(("System", "Key", "Capex €/Wp", "Ratio to fixed", "Italian guidelines"),
                     rows)


@table("grid_rules")
def table_grid_rules(ctx):
    grid = ctx.catalogue.grid
    countries = list(grid)
    rows = []
    for key, reference in grid["ES"].items():
        cells = []
        for country in countries:
            value = (grid[country] or {}).get(key)
            cells.append(_range(value, 1) if value is not None else "as ES")
        rows.append((f"`{key}`", reference.unit, *cells))
    return _md_table(("Rule", "Unit", *countries), rows)


@table("frameworks")
def table_frameworks(ctx):
    frameworks = ctx.crops_yaml["frameworks"]
    rows = []
    for key, entry in frameworks.items():
        rules = "; ".join(f"`{k}` {v}" for k, v in entry.items()
                          if k not in ("label", "source"))
        rows.append((f"`{key}`", entry["label"], rules, entry.get("source", "–")))
    return _md_table(("Framework", "What it is", "Thresholds", "Source"), rows)


@table("r_example")
def table_r_example(ctx):
    from greenshadow import crop_light
    system, cross, section, pitch, tau = _light_case(ctx, "apv_overhead", "EW", "cereal")
    crop = ctx.crops.crops["cereal"]
    u, reduction = crop_light.ground_light(section, pitch, ctx.sun, tau=tau,
                                           months=crop.months)
    cropped = crop_light.cropped_strips(u, pitch)
    mean, p10 = crop_light.light_summary(reduction, cropped)
    central = crop_light.relative_yield(reduction, cropped, *crop.response("central"))
    low = crop_light.relative_yield(reduction, cropped, *crop.response("pessimistic"))
    area = 1.0 - system.land_loss_frac
    built = 0.8
    r_central = (1.0 - built) + built * area * central
    r_low = (1.0 - built) + built * area * low
    t_c, s_c = crop.response("central")
    t_p, s_p = crop.response("pessimistic")
    rows = [
        ("1", "Section", f"{cross['config']} at {cross['tilt']:.0f}°, {cross['plan']:.2f} m "
                         f"across, lowest edge {system.clearance_m:g} m; pitch {pitch:g} m "
                         f"(cereal)"),
        ("2", "Light on 50 strips across the pitch, cereal months "
              f"{', '.join(map(str, crop.months))}",
         f"mean reduction {mean:.3f}, worst tenth beyond {p10:.3f} "
         f"(min {reduction.min():.3f}, max {reduction.max():.3f})"),
        ("3", f"Yield strip by strip, central response (threshold {t_c:g}, slope {s_c:g})",
         f"y = {central:.3f}"),
        ("4", f"Same, pessimistic response (threshold {t_p:g}, slope {s_p:g})",
         f"y_low = {low:.3f}"),
        ("5", "Cropped share of the built area (posts take "
              f"{system.land_loss_frac:.0%})", f"a = {area:.2f}"),
        ("6", f"Parcel {built:.0%} built, the rest farmed as today",
         f"R = (1 − {built:g}) + {built:g} · {area:.2f} · y = {r_central:.3f}; "
         f"R_low = {r_low:.3f}"),
        ("7", "40 % rule: R_low ≥ 0.60", "met" if r_low >= 0.6 else "not met"),
    ]
    return _md_table(("Step", "What", "Value"), rows)


@table("economics_defaults")
def table_economics(ctx):
    from dataclasses import fields
    from greenshadow.parcel_pv import Economics
    economics = Economics()
    rows = [(f"`{f.name}`", _fmt(getattr(economics, f.name), 3)) for f in fields(Economics)]
    return _md_table(("Parameter", "Default"), rows)


@table("price_zones")
def table_price_zones(ctx):
    from greenshadow.prices import BIDDING_ZONES
    pilots = {"ES": "Catalonia (Alpicat)", "PT": "Alto Alentejo", "IT_NORD": "Friuli-Venezia Giulia",
              "GR": "Crete (through the mainland zone)"}
    rows = [(f"`{zone}`", f"`{eic}`", pilots.get(zone, "")) for zone, eic in BIDDING_ZONES.items()]
    return _md_table(("Zone", "EIC code", "Pilot"), rows)


@table("fvg_pradamano")
def table_fvg_pradamano(ctx):
    """What the FVG run of Pradamano read: parcels, crops, projects, tiles, grid."""
    import geopandas as gpd
    from greenshadow import fvg_data
    from greenshadow.grid_data import read_grid_data
    from greenshadow.parcel_sources import FVGAdapter, agricultural_parcels
    from greenshadow.qgis_project import run_wd

    run = ctx.pradamano
    town = fvg_data.fvg_municipality("Pradamano", cache_dir=run_wd(run) / "fvg_data")
    parcels = FVGAdapter().load(town.geometry.iloc[0], 2025, run / "parcels",
                                cadastral_code="G969")
    farmed = agricultural_parcels(parcels)
    crops = farmed["crop_group"].fillna("unknown").value_counts()
    sources = parcels["crop_source"].value_counts()
    grid = read_grid_data(run / "grid")
    nodes = grid.nodes
    primary = nodes[nodes["kind"] == "primary_substation"].drop_duplicates("osm_id")
    reverse = primary[primary["reverse_flow_1pct"].fillna(False).astype(bool)]
    five = reverse[reverse["reverse_flow_5pct"].fillna(False).astype(bool)]
    rows = [
        ("Municipality", f"{town.municipality.iloc[0]} (ISTAT {town.istat_code.iloc[0]}, "
                         f"cadastral {town.cadastral_code.iloc[0]}), "
                         f"{town.geometry.area.iloc[0] / 1e4:,.0f} ha"),
        ("Cadastral parcels", f"{len(parcels):,} on {parcels.geometry.area.sum() / 1e4:,.0f} ha"),
        ("Crop from", ", ".join(f"{k} {v:,}" for k, v in sources.items())),
        ("Agricultural parcels", f"{len(farmed):,} on {farmed.geometry.area.sum() / 1e4:,.0f} ha"),
        ("By crop", ", ".join(f"{k} {v:,}" for k, v in crops.items())),
        ("Left out (protected meadows)", f"{int(parcels['pv_excluded'].sum()):,}"),
        ("Partly inside an authorised project", f"{int((parcels['authorised_pv_share'] > 0).sum()):,}"),
        ("Connection critical in the municipality",
         "yes" if bool(parcels["critical_municipality"].fillna(False).any()) else "no"),
    ]
    projects = run / "fvg_pv_projects.gpkg"
    if projects.exists():
        frame = gpd.read_file(projects)
        kinds = frame["kind"].value_counts()
        rows.append(("Authorised projects within 15 km",
                     f"{len(frame)} ({', '.join(f'{k} {v}' for k, v in kinds.items())}), "
                     f"{frame['peak_kwp'].sum() / 1000:,.0f} MWp declared"))
    tiles = run / "lidar_tiles.gpkg"
    if tiles.exists():
        frame = gpd.read_file(tiles)
        rows.append(("LiDAR tiles (with the 500 m buffer)",
                     f"{len(frame)}, flown {fvg_data.fvg_acquisition_date(frame)}"))
    rows += [
        ("Grid within 15 km", f"{len(nodes):,} nodes ({len(primary)} primary substations), "
                              f"{grid.lines.geometry.length.sum() / 1000:,.0f} km of lines"),
        ("Reverse power flow 2025", f"{len(reverse)} primary substations at 1 % of the hours "
                                    f"or more ({', '.join(sorted(reverse['name']))}); "
                                    f"{len(five)} of them at 5 %"),
    ]
    return _md_table(("", "Value"), rows)


@table("crete_tybakio")
def table_crete_tybakio(ctx):
    """What the Cretan run of the Tympaki municipal unit read and planned."""
    import geopandas as gpd
    import pandas as pd
    import rasterio
    from greenshadow.grid_data import read_grid_data
    from greenshadow.parcel_sources import agricultural_parcels

    run = ctx.tybakio
    parcels = gpd.read_parquet(run / "parcels" / "crete_parcels.parquet")
    farmed = agricultural_parcels(parcels)
    crops = farmed["crop_group"].fillna("unknown").value_counts()
    sources = parcels["crop_source"].fillna("none").value_counts()
    excluded = parcels["exclusion_reason"].dropna().value_counts()
    # Their area before the buildings were cut out of them.
    net = parcels.geometry.area
    share = parcels.get("building_share", pd.Series(0.0, index=parcels.index)).fillna(0)
    cut = (share > 0) & (parcels["exclusion_reason"] != "buildings")
    gross = net.where(~cut, net / (1 - share.clip(upper=0.99)))
    kinds = {"hellenic_cadastre": "the cadastre's", "grid_100m": "cells of 100 m"}
    by_source = parcels["parcel_source"].value_counts()
    rows = [
        ("Area", "Tympaki municipal unit (Δημοτική Ενότητα Τυμπακίου), "
                 f"{gross.sum() / 1e4:,.0f} ha"),
        ("Parcels", ", ".join(f"{v:,} {kinds.get(k, k)}" for k, v in by_source.items())
         + ("; no cadastre there yet" if "hellenic_cadastre" not in by_source else "")),
        ("Crop from", ", ".join(f"{k} {v:,}" for k, v in sources.items())),
        ("Agricultural parcels", f"{len(farmed):,} on {farmed.geometry.area.sum() / 1e4:,.0f} ha"),
        ("By crop", ", ".join(f"{k} {v:,}" for k, v in crops.items())),
        ("Left out", ", ".join(f"{k.replace('_', ' ')} {v:,}" for k, v in excluded.items())),
        ("Mostly in Natura 2000 / flood zones",
         f"{int((parcels['natura2000_share'] >= 0.5).sum()):,} / "
         f"{int((parcels['flood_zones_share'] >= 0.5).sum()):,}"),
    ]
    buildings_path = run / "parcels" / "buildings.parquet"
    if buildings_path.exists() and "building_share" in parcels:
        buildings = gpd.read_parquet(buildings_path)
        sources = buildings["source"].replace({"Microsoft ML Buildings": "Microsoft"})
        rows.append(("Buildings (Overture)", f"{len(buildings):,} ("
                     + ", ".join(f"{k} {v:,}" for k, v in sources.value_counts().items())
                     + f"); cut out of {int(cut.sum()):,} parcels "
                     f"({(gross - net).sum() / 1e4:,.0f} ha)"))
    dem = run / "dem.tif"
    if dem.exists():
        with rasterio.open(dem) as src:
            heights = src.read(1)
            size = (f"{abs(src.res[0]):g} m, {src.width:,} × {src.height:,} cells "
                    f"(the area and 5 km around)")
        source = "GLO-30"
        glo30 = run / "dem_glo30.tif"          # written only when contours were used
        if glo30.exists():
            with rasterio.open(glo30) as src:
                share = float((src.read(1) != heights).mean())
            source = f"the partner's contours on {share:.0%} of the cells, GLO-30 the rest"
        rows.append(("DEM", f"{size}; {source}"))
    grid = read_grid_data(run / "grid")
    nodes = grid.nodes
    lines = grid.lines
    partner = lines["line_id"].astype(str).str.startswith("partner:")
    rows.append(("Grid within 15 km",
                 f"{len(nodes):,} nodes ({nodes.drop_duplicates('osm_id').shape[0]} substations),"
                 f" {len(lines):,} lines on {lines.geometry.length.sum() / 1000:,.0f} km, "
                 f"{int(partner.sum())} of them the partner's"))
    best_path = run / "parcel_pv.gpkg"
    scenarios_path = run / "parcel_pv_scenarios.csv"
    if best_path.exists() and scenarios_path.exists():
        best = gpd.read_file(best_path, layer="parcel_pv_best", ignore_geometry=True)
        viable = best[best["best_viable"].astype(bool)]
        kinds = viable["best_kind"].value_counts()
        rows.append(("Parcels laid out", f"{len(best):,}, {len(viable):,} with a positive NPV ("
                     + ", ".join(f"{k} {v:,}" for k, v in kinds.items()) + ")"))
        rows.append(("Their best", f"{viable['best_peak_kwp'].sum() / 1000:,.0f} MWp, "
                                   f"{viable['best_energy_mwh'].sum() / 1000:,.0f} GWh/year"))
    return _md_table(("", "Value"), rows)


@table("cashflow_example")
def table_cashflow(ctx):
    result, economics, capex, opex, (year, cost) = _cashflow_example(ctx)
    rows = [("Capex", f"{capex / 1e3:,.0f} k€"), ("Running cost", f"{opex / 1e3:,.1f} k€/year"),
            ("Inverter replacement", f"{cost / 1e3:,.0f} k€ in year {year}"),
            ("Energy, year 1", f"{CASHFLOW_YIELD:,.0f} MWh"),
            ("NPV", f"{result['npv_eur'] / 1e3:,.0f} k€"), ("IRR", f"{result['irr']:.2%}"),
            ("LCOE", f"{result['lcoe_eur_mwh']:.1f} €/MWh"),
            ("Payback", f"{result['payback_years']:.1f} years")]
    return _md_table(("Item", "Value"), rows)


@table("example_building_alpicat")
def table_example_building(ctx):
    rows = ctx.buildings[ctx.buildings.part_id == EXAMPLE_BUILDING].copy()
    columns = (("scenario", "Scenario", None), ("n_modules", "Modules", 0),
               ("peak_kw", "kWp", 1), ("p_ac_kw", "kW AC", 1),
               ("specific_yield_kwh_kwp", "kWh/kWp", 0), ("pr_equivalent", "PR", 3),
               ("capex_eur_wp", "Capex €/Wp", 3), ("lcoe_eur_mwh", "LCOE €/MWh", 1),
               ("grid_level", "Level", None), ("connection_via", "Via", None),
               ("connection_length_m", "Line m", 0), ("connection_eur", "Connection €", 0))
    out = []
    for _, row in rows.iterrows():
        out.append(tuple(str(row[c]) if d is None else _fmt(row[c], d) for c, _, d in columns))
    return _md_table([label for _, label, _ in columns], out)


@table("example_building_losses_alpicat")
def table_example_building_losses(ctx):
    row = ctx.buildings[(ctx.buildings.part_id == EXAMPLE_BUILDING)
                        & (ctx.buildings.scenario == "best")].iloc[0]
    terms = [t for t in LOSS_ORDER if f"loss_{t}" in row]
    out = [(t.replace("_", " "), f"{row[f'loss_{t}']:.2%}") for t in terms]
    capex = [(f"capex {item}", f"{row[f'capex_{item}_eur']:,.0f} €") for item in CAPEX_ITEMS
             if row.get(f"capex_{item}_eur", 0) > 0]
    return _md_table(("Term", "Value"), out + capex)


@table("example_parcel_alpicat")
def table_example_parcel(ctx):
    rows = ctx.scenarios[ctx.scenarios.parcel_id == SHOWCASE_PARCEL]
    rows = rows.sort_values("npv_eur", ascending=False)
    columns = (("scenario", "Scenario", None), ("peak_kwp", "kWp", 0),
               ("specific_yield_kwh_kwp", "kWh/kWp", 0), ("capex_eur_wp", "€/Wp", 3),
               ("npv_eur", "NPV €", 0), ("lcoe_eur_mwh", "LCOE", 1),
               ("par_reduction_mean", "Light lost", 2),
               ("relative_agri_production_low", "R low", 2), ("feasible", "Feasible", None),
               ("win_rate", "Win rate", 3), ("grid_level", "Level", None),
               ("connection_eur", "Connection €", 0))
    out = []
    for _, row in rows.head(12).iterrows():
        cells = []
        for column, _, digits in columns:
            value = row[column]
            if column == "feasible":
                cells.append(_fmt(bool(value)))
            elif digits is None:
                cells.append(str(value))
            else:
                cells.append(_fmt(value, digits))
        out.append(cells)
    return _md_table([label for _, label, _ in columns], out)


@table("example_parcel_best_alpicat")
def table_example_parcel_best(ctx):
    row = ctx.best[ctx.best.parcel_id == SHOWCASE_PARCEL].iloc[0]
    items = (("Area", f"{row.parcel_area_m2 / 1e4:.2f} ha, SIGPAC {row.uso_sigpac}"),
             ("Best by NPV", f"`{row.best_scenario}`: {row.best_peak_kwp:,.0f} kWp, NPV "
                             f"{row.best_npv_eur / 1e3:,.0f} k€, LCOE "
                             f"{row.best_lcoe_eur_mwh:.1f} €/MWh, win rate "
                             f"{row.best_win_rate:.2f}"),
             ("Best that keeps the farm", f"`{row.best_compliant_scenario}`: "
                                          f"{row.best_compliant_peak_kwp:,.0f} kWp, NPV "
                                          f"{row.best_compliant_npv_eur / 1e3:,.0f} k€, R low "
                                          f"{row.best_compliant_relative_agri_production_low:.2f}"
                                          f", win rate {row.best_compliant_win_rate:.2f}"),
             ("NPV given up to keep the farm", f"{row.npv_sacrificed_eur / 1e3:,.0f} k€"),
             ("Connection of the best (information)",
              f"{row.best_grid_level} to {row.best_connection_node_id}, "
              f"{row.best_connection_distance_m:,.0f} m, {row.best_connection_eur / 1e3:,.0f} k€"
              f" ({row.best_connection_eur_per_kwp:.0f} €/kWp)"),
             ("Export cap variant", f"{row.best_export_cap_kw:,.0f} kW keeps "
                                    f"{row.best_export_kept:.0%} of the energy, "
                                    f"{row.best_cap_grid_level}, "
                                    f"{row.best_cap_connection_eur / 1e3:,.0f} k€"),
             ("Claiming capacity in turn", f"{row.seq_connected_kw:,.0f} of "
                                           f"{row.seq_grid_requested_kw:,.0f} kW at "
                                           f"{row.seq_connection_node_id}"))
    return _md_table(("", "Value"), items)


@table("alpicat_summary_alpicat")
def table_alpicat_summary(ctx):
    best, rows = ctx.best, ctx.scenarios
    viable = best[best.best_viable.astype(bool)]
    compliant = best[best.n_compliant > 0]
    paying = compliant[compliant.best_compliant_npv_eur > 0]
    roofs = ctx.buildings[ctx.buildings.scenario == "best"]
    out = [
        ("Parcels laid out / scenarios", f"{len(best):,} / {len(rows):,}"),
        ("Parcels whose best has NPV > 0", f"{len(viable):,} ({viable.best_peak_kwp.sum() / 1e3:,.0f}"
                                           f" MWp); best kinds: " + ", ".join(
            f"{k} {v}" for k, v in viable.best_kind.value_counts().items())),
        ("Parcels with a scenario that keeps the farm (feasible)", f"{len(compliant):,}"),
        ("... of which with NPV > 0", f"{len(paying):,} ({paying.best_compliant_peak_kwp.sum() / 1e3:,.0f}"
                                      " MWp)"),
        ("NPV given up to keep the farm, median", f"{compliant.npv_sacrificed_eur.median() / 1e3:,.0f} k€"),
        ("Win rate of the best / of the best feasible, median",
         f"{best.best_win_rate.median():.2f} / {compliant.best_compliant_win_rate.median():.2f}"),
        ("Roofs: buildings / peak power / energy",
         f"{len(roofs):,} / {roofs.peak_kw.sum() / 1e3:,.2f} MWp / "
         f"{roofs.energy_kwh.sum() / 1e6:,.2f} GWh/year"),
        ("Roofs: median LCOE", f"{roofs.lcoe_eur_mwh.median():.0f} €/MWh"),
    ]
    return _md_table(("Alpicat (2023 weather, run of the F6 code)", "Value"), out)


# ---------------------------------------------------- appendix

def _ranges_table(mapping, digits=3):
    rows = [(f"`{key}`", _range(value, digits), value.unit, value.source, value.date)
            for key, value in mapping.items()]
    return _md_table(("Key", "Central (low–high)", "Unit", "Source", "Date"), rows)


@table("appendix_costs")
def table_appendix_costs(ctx):
    return _ranges_table(ctx.catalogue.costs, 4)


@table("appendix_losses")
def table_appendix_losses(ctx):
    return _ranges_table(ctx.catalogue.losses, 4)


@table("appendix_scale_design")
def table_appendix_scale(ctx):
    return _ranges_table({**{f"scale.{k}": v for k, v in ctx.catalogue.scale.items()},
                          **{f"design.{k}": v for k, v in ctx.catalogue.design.items()}})


@table("appendix_thermal_cables")
def table_appendix_thermal(ctx):
    thermal = [(f"`{k}`", _fmt(v.uc, 1), _fmt(v.uv, 1)) for k, v in
               ctx.catalogue.thermal_u.items()]
    rho = [(f"`{k}`", _range(v, 4), v.unit) for k, v in ctx.catalogue.cable_resistivity.items()]
    sections = ctx.catalogue.cable_sections
    columns = list(sections[0])
    out = ["Thermal model (PVsyst, W/m²K and W/m³sK):", "",
           _md_table(("Class", "Uc", "Uv"), thermal), "",
           "Cable resistivity at operating temperature:", "",
           _md_table(("Material", "ρ", "Unit"), rho), "", "Commercial sections:", "",
           _md_table(columns, [[_fmt(r.get(c), 1) if c in r else "–" for c in columns]
                               for r in sections])]
    return "\n".join(out)


@table("appendix_wind")
def table_appendix_wind(ctx):
    return _ranges_table(ctx.catalogue.wind, 4)


@table("appendix_sources")
def table_appendix_sources(ctx):
    rows = [(f"`{key}`", source.title, source.url or "–")
            for key, source in ctx.catalogue.sources.items()]
    rows += [(f"`{key}`", entry["title"], "–")
             for key, entry in ctx.crops_yaml["sources"].items()]
    return _md_table(("Key", "Source", "URL"), rows)


@table("appendix_crops")
def table_appendix_crops(ctx):
    raw = ctx.crops_yaml
    entries = [("default", raw["default"])] + list(raw["crops"].items())
    rows = []
    for key, entry in entries:
        t, s = entry["threshold"], entry["slope"]
        calendar = entry.get("calendar", {}).get("default", [])
        margin = entry.get("gross_margin_eur_ha", {}).get("default")
        pitches = "; ".join(f"{k} {', '.join(_pitch(p) for p in v)}"
                            for k, v in (entry.get("pitches_m") or {}).items())
        uses = ", ".join((entry.get("sigpac") or {}).get("uses", []))
        rows.append((f"`{key}`", entry.get("group", "–"),
                     f"{t['central']:g} ({t['low']:g}–{t['high']:g})",
                     f"{s['central']:g} ({s['low']:g}–{s['high']:g})",
                     ", ".join(map(str, calendar)), _fmt(margin, 0) if margin else "–",
                     _fmt(entry.get("eval_height_m", 0.0), 1), uses or "–", pitches or "–"))
    return _md_table(("Crop", "Group", "Threshold", "Slope", "Months", "Margin €/ha",
                      "Light at m", "SIGPAC uses", "Pitches m"), rows)


@table("appendix_grid")
def table_appendix_grid(ctx):
    return table_grid_rules(ctx)


_register_cards()


# ============================================================
# BUILD AND CHECK
# ============================================================

BLOCK = re.compile(r"(<!-- BEGIN GENERATED: (?P<name>[\w-]+) -->\n)(?P<body>.*?)"
                   r"(<!-- END GENERATED: (?P=name) -->)", re.S)
LINK = re.compile(r"\]\(" + re.escape(IMAGE_LINK) + r"([^)\s]+)\)")
FUNCTION = re.compile(r"\[`([\w.]+)`\]\(\.\./\.\./greenshadow/([\w/]+)\.py\)")


def _missing_function(name, path):
    """Why ``[`module.attr`](../../greenshadow/module.py)`` is broken, or None."""
    import importlib
    module_name = "greenshadow." + path.replace("/", ".")
    try:
        module = importlib.import_module(module_name)
    except ImportError as error:
        return f"cannot import {module_name}: {error}"
    parts = name.split(".")
    if parts[0] == path.split("/")[-1]:
        parts = parts[1:]
    target = module
    for part in parts:
        if not hasattr(target, part):
            return f"{module_name} has no {'.'.join(parts)}"
        target = getattr(target, part)
    return None


def _chapters():
    return sorted(MANUAL.glob("*.md"))


def _render(ctx, name):
    return TABLES[name](ctx).rstrip() + "\n"


def _fill(ctx, text, *, check=False, problems=None, where=""):
    def replace(match):
        name = match["name"]
        if name not in TABLES:
            problems.append(f"{where}: unknown generated table {name!r}")
            return match.group(0)
        if not ctx.has_run_for(name):
            return match.group(0)
        body = _render(ctx, name)
        if check and body != match["body"]:
            problems.append(f"{where}: generated table {name!r} is out of date")
        return match.group(1) + body + match.group(4)
    return BLOCK.sub(replace, text)


def build_tables(ctx):
    problems = []
    for path in _chapters():
        text = path.read_text(encoding="utf-8")
        new = _fill(ctx, text, problems=problems, where=path.name)
        if new != text:
            path.write_text(new, encoding="utf-8")
            print(f"  tables: {path.name}")
    return problems


def build_figures(ctx, pattern=None):
    warnings.simplefilter("ignore")
    for name, func in FIGURES.items():
        if pattern and not fnmatch.fnmatch(name, pattern):
            continue
        if not ctx.has_run_for(name):
            print(f"  skipped (its run is not on disk): {name}")
            continue
        _save(func(ctx), name)
        print(f"  figure: {name}")


def check(ctx):
    """Every problem with the manual as it is on disk; empty when it is up to date."""
    problems = []
    linked = set()
    texts = {}
    for path in _chapters():
        text = path.read_text(encoding="utf-8")
        texts[path.name] = text
        _fill(ctx, text, check=True, problems=problems, where=path.name)
        for name in LINK.findall(text):
            linked.add(name)
            if not (IMAGES / name).exists():
                problems.append(f"{path.name}: figure {name} does not exist")
        for name, module in FUNCTION.findall(text):
            why = _missing_function(name, module)
            if why:
                problems.append(f"{path.name}: link to {name}: {why}")
    for name in FIGURES:
        if name not in linked:
            problems.append(f"figure {name} is built but no chapter links it")
    used = {m["name"] for text in texts.values() for m in BLOCK.finditer(text)}
    for name in TABLES:
        if name not in used:
            problems.append(f"generated table {name!r} is in no chapter")
    cards = {"03_rooftop_systems.md": _roof_systems(), "04_parcel_systems.md": _parcel_systems()}
    for chapter, systems in cards.items():
        text = texts.get(chapter, "")
        for system in systems:
            for needed in (f"### `{system.key}`", f"section_{system.key}.svg",
                           f"plan_{system.key}_alpicat.png",
                           f"<!-- BEGIN GENERATED: card_{system.key} -->"):
                if needed not in text:
                    problems.append(f"{chapter}: the card of {system.key} lacks {needed!r}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--alpicat", default=str(DEFAULT_ALPICAT),
                        help="the Alpicat run's output folder")
    parser.add_argument("--pradamano", default=str(DEFAULT_PRADAMANO),
                        help="the FVG run of Pradamano's output folder")
    parser.add_argument("--tybakio", default=str(DEFAULT_TYBAKIO),
                        help="the Cretan run of Tympaki's output folder")
    parser.add_argument("--only", choices=("figures", "tables"))
    parser.add_argument("--figure", help="build only the figures matching this pattern")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    ctx = Context(args.alpicat, args.pradamano, args.tybakio)
    if not ctx.has_alpicat:
        print(f"No Alpicat run at {args.alpicat}: its figures and tables are left as they are.")
    if not ctx.has_pradamano:
        print(f"No Pradamano run at {args.pradamano}: its tables are left as they are.")
    if not ctx.has_tybakio:
        print(f"No Tympaki run at {args.tybakio}: its tables are left as they are.")

    if args.check:
        problems = check(ctx)
        for problem in problems:
            print(f"  {problem}")
        if problems:
            print(f"{len(problems)} problems: run python helpers/build_manual.py")
            return 1
        print("The manual is up to date.")
        return 0

    if args.only != "tables":
        build_figures(ctx, args.figure)
    if args.only != "figures" and not args.figure:
        for problem in build_tables(ctx):
            print(f"  {problem}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
