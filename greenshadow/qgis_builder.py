# -*- coding: utf-8 -*-
"""
greenshadow.qgis_builder

Writes a QGIS project from a manifest that ``greenshadow.qgis_project``
prepares: the layers, their groups and their styles.

It runs under QGIS's own Python (PyQGIS), not greenshadow's venv, and so
imports nothing from greenshadow::

    /usr/bin/python3 greenshadow/qgis_builder.py manifest.json

The manifest (JSON)::

    {"project": "/path/Tybakio.qgz", "crs": "EPSG:2100", "title": "...",
     "extent": [xmin, ymin, xmax, ymax],
     "groups": [{"name": "Terrain", "expanded": true, "visible": true,
                 "layers": [{"name": "DEM", "type": "raster", "source": ...,
                             "layer": None, "style": "elevation",
                             "params": {...}, "visible": false,
                             "subset": None}, ...],
                 "groups": [...]}]}

Each ``style`` is a function below: raster ramps (elevation, slope, aspect,
LiDAR classes, sky view factor, irradiation, shades), and vector renderers
(crops, PV systems, grid voltage, protected areas...). A style that needs a
field the layer lacks falls back to a single symbol.
"""

import json
import math
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from qgis.core import (  # noqa: E402
    QgsApplication, QgsCategorizedSymbolRenderer, QgsClassificationQuantile,
    QgsColorRampShader, QgsCoordinateReferenceSystem, QgsFillSymbol,
    QgsGradientColorRamp, QgsGradientStop, QgsGraduatedSymbolRenderer,
    QgsHillshadeRenderer, QgsLineSymbol, QgsMarkerSymbol,
    QgsPalLayerSettings, QgsPalettedRasterRenderer, QgsProject, QgsRasterLayer,
    QgsRasterShader, QgsRectangle, QgsReferencedRectangle, QgsRendererCategory,
    QgsRuleBasedRenderer, QgsSingleBandGrayRenderer,
    QgsSingleBandPseudoColorRenderer, QgsSingleSymbolRenderer,
    QgsContrastEnhancement, QgsTextBufferSettings, QgsTextFormat, QgsVectorLayer,
    QgsVectorLayerSimpleLabeling,
)
from qgis.PyQt.QtGui import QColor, QPainter  # noqa: E402

# ------------------------------------------------------------------ palettes

#: Crop groups of the parcel sources (parcel_sources, crop mappings).
CROP_COLOURS = {
    "olive": "#7a8b2e", "vineyard": "#8e3b8f", "fruit": "#e07b39", "nuts": "#b5803a",
    "citrus": "#f4a300", "cereal": "#e9c46a", "maize": "#f2d649", "rice": "#9fd8cb",
    "grain_legumes": "#c6a15b", "forage": "#9bc53d", "grazing": "#b7d77a",
    "vegetables": "#ef476f", "industrial": "#d9a5b3", "potato": "#c08552",
    "fallow": "#d9d3c7", "unprofiled": "#cccccc", "unknown": "#bdbdbd",
}

#: PV systems of the catalogue (parcel_pv): fields in blues, agrivoltaics warm.
SYSTEM_COLOURS = {
    "pv_fixed": "#1f4e9a", "pv_single_axis": "#2a9d8f", "pv_dual_axis": "#264653",
    "apv_interspace": "#f4a261", "apv_vertical_bifacial": "#e76f51",
    "apv_overhead": "#e9c46a", "apv_overhead_low": "#d4a017", "apv_overhead_st": "#c77d0a",
    "apv_overhead_tracking": "#b5651d", "apv_single_axis": "#d62828",
    "apv_grazing": "#8ab17d", "apv_existing_rows": "#9c6644",
}

KIND_COLOURS = {"pv_field": "#1f4e9a", "agrivoltaic": "#f4a261"}

VOLTAGE_COLOURS = {  # (colour, width mm)
    "HV": ("#c0392b", 1.2), "MV": ("#e67e22", 0.8), "MV/LV": ("#b8860b", 0.5),
    "LV": ("#f1c40f", 0.4), "unknown": ("#7f8c8d", 0.4),
}

NODE_STYLES = {  # (shape, colour, size mm)
    "transmission_substation": ("square", "#c0392b", 4.0),
    "primary_substation": ("triangle", "#e67e22", 3.4),
    "secondary_substation": ("circle", "#f1c40f", 1.6),
}

#: ICGC/ASPRS LiDAR classes of the DSM class rasters.
LIDAR_CLASSES = {
    1: ("unclassified", "#b3b1a9"), 2: ("ground", "#c8a97e"),
    3: ("low vegetation", "#b5d99c"), 4: ("medium vegetation", "#6fa35c"),
    5: ("high vegetation", "#2d6a2e"), 6: ("building", "#d64541"),
    7: ("noise", "#ff00ff"), 8: ("model key point", "#8d8d8d"), 9: ("water", "#4a90d9"),
    12: ("overlap", "#9e9e9e"), 17: ("bridge", "#9d8fb5"),
    76: ("other constructions (76)", "#f39c12"), 77: ("other constructions", "#e67e22"),
}

#: CORINE Land Cover, the official colours.
CORINE_COLOURS = {
    111: "#e6004d", 112: "#ff0000", 121: "#cc4df2", 122: "#cc0000", 123: "#e6cccc",
    124: "#e6cce6", 131: "#a600cc", 132: "#a64d00", 133: "#ff4dff", 141: "#ffa6ff",
    142: "#ffe6ff", 211: "#ffffa8", 212: "#ffff00", 213: "#e6e600", 221: "#e68000",
    222: "#f2a64d", 223: "#e6a600", 231: "#e6e64d", 241: "#ffe6a6", 242: "#ffe64d",
    243: "#e6cc4d", 244: "#f2cca6", 311: "#80ff00", 312: "#00a600", 313: "#4dff00",
    321: "#ccf24d", 322: "#a6ff80", 323: "#a6e64d", 324: "#a6f200", 331: "#e6e6e6",
    332: "#cccccc", 333: "#ccffcc", 334: "#000000", 335: "#a6e6cc", 411: "#a6a6ff",
    412: "#4d4dff", 421: "#ccccff", 422: "#e6e6ff", 423: "#a6a6e6", 511: "#00ccf2",
    512: "#80f2e6", 521: "#00ffa6", 522: "#a6ffe6", 523: "#e6f2ff",
}

#: CORINE Land Cover, level 3, shortened.
CORINE_NAMES = {
    111: "continuous urban", 112: "discontinuous urban", 121: "industrial or commercial",
    122: "roads and rail", 123: "ports", 124: "airports", 131: "mineral extraction",
    132: "dumps", 133: "construction sites", 141: "green urban areas",
    142: "sport and leisure", 211: "non-irrigated arable land",
    212: "permanently irrigated land", 213: "rice fields", 221: "vineyards",
    222: "fruit trees and berries", 223: "olive groves", 231: "pastures",
    241: "annual with permanent crops", 242: "complex cultivation patterns",
    243: "agriculture with natural vegetation", 244: "agro-forestry",
    311: "broad-leaved forest", 312: "coniferous forest", 313: "mixed forest",
    321: "natural grasslands", 322: "moors and heathland", 323: "sclerophyllous vegetation",
    324: "transitional woodland-shrub", 331: "beaches, dunes, sands", 332: "bare rocks",
    333: "sparsely vegetated areas", 334: "burnt areas", 335: "glaciers",
    411: "inland marshes", 412: "peat bogs", 421: "salt marshes", 422: "salines",
    423: "intertidal flats", 511: "water courses", 512: "water bodies",
    521: "coastal lagoons", 522: "estuaries", 523: "sea and ocean",
}

#: SIGPAC land uses (uso_sigpac) in the crop colours.
SIGPAC_COLOURS = {
    "TA": "#e9c46a", "OV": "#7a8b2e", "VI": "#8e3b8f", "FY": "#e07b39", "FS": "#b5803a",
    "FL": "#9a8c3b", "CI": "#f4a300", "TH": "#ef476f", "PS": "#b7d77a", "PR": "#a3b18a",
    "PA": "#6a994e", "FO": "#2d6a2e", "MT": "#8a9a5b", "IM": "#bdbdbd", "CA": "#6c757d",
    "ZU": "#d64541", "ED": "#b23a48", "AG": "#4a90d9", "IV": "#e0e1dd", "OP": "#c08552",
    "VO": "#7b5e7b", "VF": "#a05195", "OF": "#a3a04b", "OC": "#c9a227", "FF": "#cc8b3c",
    "FV": "#9c6644", "CF": "#f2a65a", "CS": "#e9a03b", "CV": "#d4a373", "EP": "#5e8c61",
    "ZC": "#9e9e9e", "ZV": "#9e9e9e",
}

QUALITATIVE = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02",
               "#a6761d", "#666666", "#8dd3c7", "#bebada", "#fb8072", "#80b1d3",
               "#fdb462", "#b3de69", "#fccde5", "#bc80bd", "#ccebc5", "#ffed6f"]

RAMPS = {
    "elevation": ["#0b6e4f", "#57a773", "#c5d86d", "#f2e8cf", "#d4a373", "#8c5e34",
                  "#5c3d2e", "#ffffff"],
    "magma": ["#000004", "#3b0f70", "#8c2981", "#de4968", "#fe9f6d", "#fcfdbf"],
    "viridis": ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"],
    "slope": ["#ffffcc", "#ffeda0", "#fed976", "#fd8d3c", "#e31a1c", "#800026"],
    "blues": ["#f7fbff", "#c6dbef", "#6baed6", "#2171b5", "#08306b"],
    "greens": ["#f7fcf5", "#c7e9c0", "#74c476", "#238b45", "#00441b"],
}


def _ramp(name):
    colours = RAMPS[name]
    stops = [QgsGradientStop(i / (len(colours) - 1), QColor(c)) for i, c in
             enumerate(colours)][1:-1]
    return QgsGradientColorRamp(QColor(colours[0]), QColor(colours[-1]), False, stops)


def _colour(hex_, alpha=255):
    c = QColor(hex_)
    c.setAlpha(alpha)
    return c


# ------------------------------------------------------------------ rasters

def _pseudocolor(layer, band, items, kind=QgsColorRampShader.Interpolated, clip=True):
    shader_fn = QgsColorRampShader()
    shader_fn.setColorRampType(kind)
    shader_fn.setColorRampItemList(items)
    shader_fn.setClip(clip)
    shader = QgsRasterShader()
    shader.setRasterShaderFunction(shader_fn)
    renderer = QgsSingleBandPseudoColorRenderer(layer.dataProvider(), band, shader)
    renderer.setClassificationMin(items[0].value)
    renderer.setClassificationMax(items[-1].value)
    layer.setRenderer(renderer)


def _ramp_items(lo, hi, ramp, n=6, label=None):
    gradient = _ramp(ramp)
    items = []
    for i in range(n):
        t = i / (n - 1)
        value = lo + t * (hi - lo)
        items.append(QgsColorRampShader.ColorRampItem(
            value, gradient.color(t), label(value) if label else f"{value:,.4g}"))
    return items


def _stretch_items(p, ramp, n=6, label=None, lo=None, hi=None):
    """
    The ramp stretched between the 2nd and 98th percentiles, held at its end
    colours out to the data's min and max: every pixel is drawn, and the
    layer's min and max are the data's.
    """
    lo = p.get("p2", 0.0) if lo is None else lo
    hi = p.get("p98", 1.0) if hi is None else hi
    items = _ramp_items(lo, hi, ramp, n, label)
    gradient = _ramp(ramp)
    fmt = label or (lambda v: f"{v:,.4g}")
    if p.get("min") is not None and p["min"] < lo:
        items.insert(0, QgsColorRampShader.ColorRampItem(p["min"], gradient.color(0.0),
                                                         fmt(p["min"])))
    if p.get("max") is not None and p["max"] > hi:
        items.append(QgsColorRampShader.ColorRampItem(p["max"], gradient.color(1.0),
                                                      fmt(p["max"])))
    return items


def style_elevation(layer, p):
    _pseudocolor(layer, 1, _stretch_items(p, "elevation", 8, lambda v: f"{v:,.0f} m"))


def style_hillshade_of(layer, p):
    renderer = QgsHillshadeRenderer(layer.dataProvider(), 1, 315.0, 45.0)
    renderer.setZFactor(p.get("z_factor", 1.0))
    renderer.setMultiDirectional(True)
    layer.setRenderer(renderer)
    layer.setBlendMode(QPainter.CompositionMode_Multiply)
    layer.setOpacity(0.55)


def style_slope(layer, p):
    degrees = [0, 3, 8, 15, 25, 45]
    items = [QgsColorRampShader.ColorRampItem(math.radians(d), _ramp("slope").color(i / 5),
                                              f"{d}°") for i, d in enumerate(degrees)]
    if p.get("max", 0.0) > items[-1].value:           # cliffs and walls, in the end colour
        items.append(QgsColorRampShader.ColorRampItem(
            p["max"], _ramp("slope").color(1.0), f"{math.degrees(p['max']):.0f}°"))
    _pseudocolor(layer, 1, items)


def style_aspect(layer, p):
    # Radians, 0 = North, clockwise; eight sectors, North again at the end.
    sectors = [(0.001, "flat", "#d9d9d9"), (22.5, "N", "#d7191c"), (67.5, "NE", "#fdae61"), (112.5, "E", "#ffff8c"),
               (157.5, "SE", "#a6d96a"), (202.5, "S", "#1a9641"), (247.5, "SW", "#2b83ba"),
               (292.5, "W", "#5e3c99"), (337.5, "NW", "#e66ac0"), (360.0, "N", "#d7191c")]
    items = [QgsColorRampShader.ColorRampItem(math.radians(d), QColor(c), name)
             for d, name, c in sectors]
    _pseudocolor(layer, 1, items, kind=QgsColorRampShader.Discrete, clip=False)
    layer.renderer().setClassificationMin(0.0)


def style_lidar_class(layer, p):
    values = p.get("values") or sorted(LIDAR_CLASSES)
    classes = [QgsPalettedRasterRenderer.Class(
        int(v), QColor(LIDAR_CLASSES.get(int(v), (str(v), "#b3b1a9"))[1]),
        LIDAR_CLASSES.get(int(v), (f"class {int(v)}", ""))[0]) for v in values]
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes))


def style_svf(layer, p):
    lo = min(p.get("p2", 0.5), 0.95)
    _pseudocolor(layer, 1, _stretch_items(p, "viridis", 5, lambda v: f"{v:.2f}", lo=lo,
                                          hi=max(p.get("max", 1.0), lo + 0.01)))


def style_irradiation(layer, p):
    # Clipped: 0 outside the area stays transparent, below the data's min.
    unit = p.get("unit", "kWh/m²")
    _pseudocolor(layer, p.get("band", 1), _stretch_items(
        p, "magma", 6, lambda v: f"{v:,.0f} {unit}"))


def style_visibility(layer, p):
    """A share of the land, 0-100 %, on the band of ``p["band"]``."""
    _pseudocolor(layer, p.get("band", 1), _stretch_items(
        p, "magma", 6, lambda v: f"{v:.0f} %", lo=0.0, hi=max(p.get("p98", 100.0), 1.0)))


def style_measure(layer, p):
    """A quantity on its own ramp (``p["ramp"]``) and unit (``p["unit"]``)."""
    unit = p.get("unit", "")
    _pseudocolor(layer, p.get("band", 1), _stretch_items(
        p, p.get("ramp", "viridis"), 6, lambda v: f"{v:,.3g} {unit}".strip()))


def style_shade(layer, p):
    renderer = QgsSingleBandGrayRenderer(layer.dataProvider(), p.get("band", 1))
    enhancement = QgsContrastEnhancement(layer.dataProvider().dataType(1))
    enhancement.setContrastEnhancementAlgorithm(QgsContrastEnhancement.StretchToMinimumMaximum)
    enhancement.setMinimumValue(0.0)
    enhancement.setMaximumValue(1.0)
    renderer.setContrastEnhancement(enhancement)
    layer.setRenderer(renderer)


def style_paletted(layer, p):
    labels = p.get("labels", {})
    colours = p.get("colours", {})
    classes = []
    crops = p.get("crops", {})          # code -> crop group: the crops' colours
    for i, v in enumerate(p.get("values", [])):
        colour = colours.get(str(int(v))) or CROP_COLOURS.get(crops.get(str(int(v)), "")) \
            or QUALITATIVE[i % len(QUALITATIVE)]
        classes.append(QgsPalettedRasterRenderer.Class(
            int(v), QColor(colour), labels.get(str(int(v)), str(int(v)))))
    layer.setRenderer(QgsPalettedRasterRenderer(layer.dataProvider(), 1, classes))


def style_xyz(layer, p):
    pass


# ------------------------------------------------------------------ vectors

def _fill(colour, alpha=160, outline="#333333", width=0.15, style="solid", outline_style="solid"):
    return QgsFillSymbol.createSimple({
        "color": _colour(colour, alpha).name(QColor.HexArgb) if alpha < 255 else colour,
        "outline_color": outline, "outline_width": str(width), "style": style,
        "outline_style": outline_style})


def _outline(colour, width=0.4, style="solid"):
    return QgsFillSymbol.createSimple({"color": "0,0,0,0", "style": "no",
                                       "outline_color": colour, "outline_width": str(width),
                                       "outline_style": style})


def _line(colour, width=0.4, style="solid"):
    return QgsLineSymbol.createSimple({"line_color": colour, "line_width": str(width),
                                       "line_style": style})


def _marker(shape, colour, size):
    return QgsMarkerSymbol.createSimple({"name": shape, "color": colour, "size": str(size),
                                         "outline_color": "#222222", "outline_width": "0.2"})


def _symbol_for(layer, colour, alpha=170):
    geometry = layer.geometryType()
    if geometry == 0:
        return _marker("circle", colour, 2.0)
    if geometry == 1:
        return _line(colour, 0.5)
    # A hairline in a darker shade: dark outlines drown small cells' fill.
    return _fill(colour, alpha, outline=QColor(colour).darker(125).name(), width=0.0)


def _has(layer, field):
    return field is not None and layer.fields().indexFromName(field) >= 0


def _categorized(layer, field, colours=None, labels=None, alpha=170, other="#bdbdbd",
                 symbol=None, null_label="none"):
    values = sorted(layer.uniqueValues(layer.fields().indexFromName(field)),
                    key=lambda v: (v is None or str(v) == "NULL", str(v)))
    categories = []
    for i, v in enumerate(values):
        missing = v is None or str(v) == "NULL"
        key = None if missing else v
        colour = other if missing else (colours or {}).get(str(v)) or \
            QUALITATIVE[i % len(QUALITATIVE)]
        sym = symbol(colour) if symbol else _symbol_for(layer, colour, alpha)
        label = null_label if missing else (labels or {}).get(str(v), str(v))
        categories.append(QgsRendererCategory(key if not missing else "", sym, label))
    layer.setRenderer(QgsCategorizedSymbolRenderer(field, categories))


def _graduated(layer, expression, ramp, classes=7, alpha=200, unit=""):
    renderer = QgsGraduatedSymbolRenderer(expression)
    renderer.setSourceSymbol(_ramp_source(layer, alpha))
    renderer.setClassificationMethod(QgsClassificationQuantile())
    renderer.updateClasses(layer, classes)
    renderer.updateColorRamp(_ramp(ramp))
    if unit:
        for i, r in enumerate(renderer.ranges()):
            renderer.updateRangeLabel(i, f"{r.lowerValue():,.0f} - {r.upperValue():,.0f} {unit}")
    layer.setRenderer(renderer)


def _ramp_source(layer, alpha=200):
    """The source symbol of a graduated renderer: for polygons, no outline,
    which the colour ramp would leave grey over every class."""
    if layer.geometryType() == 2:
        return _fill("#888888", alpha, outline_style="no")
    return _symbol_for(layer, "#888888", alpha)


def _single(layer, colour, alpha=170):
    layer.setRenderer(QgsSingleSymbolRenderer(_symbol_for(layer, colour, alpha)))


def _labels(layer, expression, size=8, colour="#222222", min_scale=None):
    settings = QgsPalLayerSettings()
    settings.fieldName = expression
    settings.isExpression = True
    text = QgsTextFormat()
    text.setSize(size)
    text.setColor(QColor(colour))
    buffer = QgsTextBufferSettings()
    buffer.setEnabled(True)
    buffer.setSize(0.8)
    buffer.setColor(QColor("white"))
    text.setBuffer(buffer)
    settings.setFormat(text)
    if min_scale:
        settings.scaleVisibility = True
        settings.minimumScale = min_scale
    layer.setLabeling(QgsVectorLayerSimpleLabeling(settings))
    layer.setLabelsEnabled(True)


def style_crops(layer, p):
    field = p.get("field", "crop_group")
    if not _has(layer, field):
        return _single(layer, "#9bc53d")
    _categorized(layer, field, CROP_COLOURS, alpha=190, null_label="no crop / not farmland")


def style_excluded(layer, p):
    field = p.get("field", "exclusion_reason")
    if not _has(layer, field):
        return _single(layer, "#555555")
    _categorized(layer, field, symbol=lambda c: _fill(c, 255, outline=c, width=0.3,
                                                      style="b_diagonal"))


def style_categorized(layer, p):
    field = p.get("field")
    if not _has(layer, field):
        return _single(layer, p.get("colour", "#888888"), p.get("alpha", 170))
    _categorized(layer, field, p.get("colours"), p.get("labels"), alpha=p.get("alpha", 170))


def style_graduated(layer, p):
    from qgis.core import QgsClassificationEqualInterval

    expression = p["expression"]
    renderer = QgsGraduatedSymbolRenderer(expression)
    renderer.setSourceSymbol(_ramp_source(layer, p.get("alpha", 200)))
    renderer.setClassificationMethod(QgsClassificationEqualInterval()
                                     if p.get("method") == "equal"
                                     else QgsClassificationQuantile())
    renderer.updateClasses(layer, p.get("classes", 7))
    renderer.updateColorRamp(_ramp(p.get("ramp", "blues")))
    for i, r in enumerate(renderer.ranges()):
        if p.get("percent"):
            label = f"{r.lowerValue() * 100:.0f} - {r.upperValue() * 100:.0f} %"
        else:
            label = f"{r.lowerValue():,.0f} - {r.upperValue():,.0f} {p.get('unit', '')}"
        renderer.updateRangeLabel(i, label.strip())
    layer.setRenderer(renderer)


def style_corine(layer, p):
    field = p.get("field", "code")
    if not _has(layer, field):
        return _single(layer, "#e6a600")
    labels = {str(k): f"{k} {v}" for k, v in CORINE_NAMES.items()}
    _categorized(layer, field, {str(k): v for k, v in CORINE_COLOURS.items()}, labels,
                 alpha=230)


def style_sigpac(layer, p):
    field = p.get("field", "uso_sigpac")
    if not _has(layer, field):
        return _single(layer, "#e9c46a")
    labels = {k: f"{k} {v}" for k, v in (p.get("labels") or {}).items()}
    _categorized(layer, field, SIGPAC_COLOURS, labels, alpha=190)


def style_best_system(layer, p):
    field = p.get("field", "best_system")
    if not _has(layer, field):
        return _single(layer, "#1f4e9a")
    _categorized(layer, field, SYSTEM_COLOURS, alpha=200,
                 null_label=p.get("null_label", "no system"))


def style_npv_per_ha(layer, p):
    if not (_has(layer, "best_npv_eur") and _has(layer, "parcel_area_m2")):
        return _single(layer, "#1f4e9a")
    _graduated(layer, '"best_npv_eur" / ("parcel_area_m2" / 10000)', "greens", 7,
               unit="€/ha")


def style_tables(layer, p):
    field = p.get("field", "kind")
    if _has(layer, field):
        _categorized(layer, field, KIND_COLOURS, alpha=230,
                     symbol=lambda c: _fill(c, 230, outline=c, width=0.05))
    else:
        layer.setRenderer(QgsSingleSymbolRenderer(_fill(p.get("colour", "#1f4e9a"), 230,
                                                        outline="#1f4e9a", width=0.05)))


def style_modules(layer, p):
    if _has(layer, "poa_kwh_m2") and p.get("graduated", True):
        _graduated(layer, '"poa_kwh_m2"', "magma", 7, unit="kWh/m²")
        for r in layer.renderer().ranges():
            r.symbol().symbolLayer(0).setStrokeWidth(0.02)
    else:
        layer.setRenderer(QgsSingleSymbolRenderer(_fill("#1f4e9a", 230, outline="#0d2a57",
                                                        width=0.02)))


def style_grid_lines(layer, p):
    field = p.get("field", "voltage_level")
    if not _has(layer, field):
        return layer.setRenderer(QgsSingleSymbolRenderer(_line("#c0392b", 0.6)))
    values = layer.uniqueValues(layer.fields().indexFromName(field))
    categories = []
    for v in sorted(values, key=lambda v: list(VOLTAGE_COLOURS).index(v)
                    if v in VOLTAGE_COLOURS else 99):
        colour, width = VOLTAGE_COLOURS.get(v, VOLTAGE_COLOURS["unknown"])
        style = "dash" if v in (None, "unknown") or str(v) == "NULL" else "solid"
        categories.append(QgsRendererCategory(v, _line(colour, width, style), str(v)))
    layer.setRenderer(QgsCategorizedSymbolRenderer(field, categories))


def style_connection_lines(layer, p):
    field = "grid_level"
    if not _has(layer, field):
        return layer.setRenderer(QgsSingleSymbolRenderer(_line("#555555", 0.3, "dash")))
    categories = []
    for v in sorted(layer.uniqueValues(layer.fields().indexFromName(field)), key=str):
        colour, _ = VOLTAGE_COLOURS.get(v, VOLTAGE_COLOURS["unknown"])
        categories.append(QgsRendererCategory(v, _line(colour, 0.3, "dash"), f"to {v}"))
    layer.setRenderer(QgsCategorizedSymbolRenderer(field, categories))


def style_connection_routes(layer, p):
    """The shared lines along the roads: wider as they carry more MW; labelled."""
    from qgis.core import QgsProperty, QgsSymbolLayer

    sym = _line("#d35400", 0.4)
    if _has(layer, "flow_mw"):
        sym.symbolLayer(0).setDataDefinedProperty(
            QgsSymbolLayer.PropertyStrokeWidth,
            QgsProperty.fromExpression('0.3 + 0.35 * sqrt(coalesce("flow_mw", 0))'))
        _labels(layer, "CASE WHEN \"n_sites\" > 1 THEN format_number(\"flow_mw\", 1) "
                       "|| ' MW, ' || \"n_sites\" || ' plants' END", 7, "#a04000")
    layer.setRenderer(QgsSingleSymbolRenderer(sym))


def style_turbines(layer, p):
    """Wind turbines: a blue triangle, its capacity factor beside it."""
    layer.setRenderer(QgsSingleSymbolRenderer(_marker("triangle", "#1f78b4", 3.5)))
    if _has(layer, "capacity_factor"):
        _labels(layer, "format_number(100 * \"capacity_factor\", 0) || ' %'", 7, "#0b3d66")


def style_grid_nodes(layer, p):
    field = "kind"
    if not _has(layer, field):
        return layer.setRenderer(QgsSingleSymbolRenderer(_marker("square", "#c0392b", 3)))
    categories = []
    for v in layer.uniqueValues(layer.fields().indexFromName(field)):
        shape, colour, size = NODE_STYLES.get(v, ("diamond", "#7f8c8d", 2.0))
        categories.append(QgsRendererCategory(v, _marker(shape, colour, size),
                                              str(v).replace("_", " ")))
    categories.sort(key=lambda c: -NODE_STYLES.get(c.value(), ("", "", 0))[2])
    layer.setRenderer(QgsCategorizedSymbolRenderer(field, categories))
    if _has(layer, "name"):
        # Names only: OSM's unnamed substations carry their id ("osm:way/...").
        _labels(layer, "CASE WHEN \"kind\" <> 'secondary_substation' "
                       "AND \"name\" NOT LIKE 'osm:%' THEN \"name\" END", 8)


def style_demand(layer, p):
    sym = _marker("circle", "#8e44ad", 2.5)
    layer.setRenderer(QgsSingleSymbolRenderer(sym))
    if _has(layer, "requested_mw"):
        _labels(layer, "CASE WHEN \"requested_mw\" >= 0.5 THEN "
                       "format_number(\"requested_mw\", 1) || ' MW asked' END", 7, "#5b2c6f")


def style_voronoi(layer, p):
    layer.setRenderer(QgsSingleSymbolRenderer(_outline("#8e44ad", 0.5, "dash")))
    if _has(layer, "available_mw"):
        _labels(layer, "coalesce(format_number(\"available_mw\", 1) || ' MW free', '')", 8,
                "#5b2c6f")


def style_outline(layer, p):
    geometry = layer.geometryType()
    colour = p.get("colour", "#333333")
    if geometry == 1:
        layer.setRenderer(QgsSingleSymbolRenderer(_line(colour, p.get("width", 0.4),
                                                        p.get("line_style", "solid"))))
    elif geometry == 0:
        layer.setRenderer(QgsSingleSymbolRenderer(_marker("circle", colour, 1.8)))
    else:
        layer.setRenderer(QgsSingleSymbolRenderer(_outline(colour, p.get("width", 0.4),
                                                           p.get("line_style", "solid"))))
    if p.get("label"):
        _labels(layer, p["label"], p.get("label_size", 8), colour, p.get("label_min_scale"))


def style_fill(layer, p):
    geometry = layer.geometryType()
    colour = p.get("colour", "#888888")
    if geometry == 1:
        layer.setRenderer(QgsSingleSymbolRenderer(_line(colour, p.get("width", 0.5),
                                                        p.get("line_style", "solid"))))
    elif geometry == 0:
        layer.setRenderer(QgsSingleSymbolRenderer(_marker(p.get("shape", "circle"), colour,
                                                          p.get("size", 2.0))))
    else:
        layer.setRenderer(QgsSingleSymbolRenderer(_fill(
            colour, p.get("alpha", 120), outline=p.get("outline", colour),
            width=p.get("width", 0.3), style=p.get("fill_style", "solid"))))
    if p.get("label"):
        _labels(layer, p["label"], p.get("label_size", 8), "#222222", p.get("label_min_scale"))


def style_contours(layer, p):
    field = p.get("field", "elevation")
    if not _has(layer, field):
        return layer.setRenderer(QgsSingleSymbolRenderer(_line("#8c5e34", 0.2)))
    root = QgsRuleBasedRenderer.Rule(None)
    index = QgsRuleBasedRenderer.Rule(_line("#6b4423", 0.35), 0, 0,
                                      f'"{field}" % 100 = 0', "every 100 m")
    minor = QgsRuleBasedRenderer.Rule(_line("#a9825a", 0.15), 0, 0,
                                      f'"{field}" % 100 <> 0', "every 20 m")
    root.appendChild(index)
    root.appendChild(minor)
    layer.setRenderer(QgsRuleBasedRenderer(root))
    _labels(layer, f'CASE WHEN "{field}" % 100 = 0 THEN format_number("{field}", 0) END',
            7, "#6b4423", 50_000)
    settings = layer.labeling().settings()
    settings.placement = QgsPalLayerSettings.Line
    layer.setLabeling(QgsVectorLayerSimpleLabeling(settings))


def style_parcel_source(layer, p):
    # Outlines only, to lie over the crops: the cadastre's parcels, the cells.
    field = "parcel_source"
    if not _has(layer, field):
        return layer.setRenderer(QgsSingleSymbolRenderer(_outline("#5c4033", 0.2)))
    _categorized(layer, field, {"hellenic_cadastre": "#7b3294"},
                 {"hellenic_cadastre": "Hellenic Cadastre (KAEK)"}, other="#6c757d",
                 symbol=lambda c: _outline(c, 0.3))


def style_buildings(layer, p):
    # Greenhouses apart; OSM's footprints and those learnt from imagery. Each
    # feature draws every rule it matches: the rules exclude each other.
    root = QgsRuleBasedRenderer.Rule(None)
    house = "coalesce(\"class\", '') <> 'greenhouse' AND " if _has(layer, "class") else ""
    rules = [("\"class\" = 'greenhouse'", "greenhouses", "#bde0fe", "#5fa8d3"),
             (house + "\"source\" = 'OpenStreetMap'", "OpenStreetMap", "#c9184a", "#800f2f"),
             (house + "\"source\" LIKE 'Microsoft%'", "Microsoft, from imagery", "#f4a261",
              "#b5651d"),
             ("ELSE", "other", "#adb5bd", "#6c757d")]
    for expression, label, fill, outline in rules:
        rule = QgsRuleBasedRenderer.Rule(_fill(fill, 220, outline=outline, width=0.1), 0, 0,
                                         None if expression == "ELSE" else expression, label)
        if expression == "ELSE":
            rule.setIsElse(True)
        root.appendChild(rule)
    if not _has(layer, "class"):
        root.removeChildAt(0)
    layer.setRenderer(QgsRuleBasedRenderer(root))


def style_roof_planes(layer, p):
    # Azimuth as the aspect colours, so each face reads like the slope map.
    if not _has(layer, "azimuth_deg"):
        return _single(layer, "#999999")
    root = QgsRuleBasedRenderer.Rule(None)
    if _has(layer, "tilt_deg"):
        root.appendChild(QgsRuleBasedRenderer.Rule(
            _fill("#bdbdbd", 200, outline="#555555", width=0.05), 0, 0,
            '"tilt_deg" < 5', "flat (< 5°)"))
    sectors = [(-22.5, 22.5, "N", "#d7191c"), (22.5, 67.5, "NE", "#fdae61"),
               (67.5, 112.5, "E", "#ffff8c"), (112.5, 157.5, "SE", "#a6d96a"),
               (157.5, 202.5, "S", "#1a9641"), (202.5, 247.5, "SW", "#2b83ba"),
               (247.5, 292.5, "W", "#5e3c99"), (292.5, 337.5, "NW", "#e66ac0")]
    flat = '"tilt_deg" >= 5 AND ' if _has(layer, "tilt_deg") else ""
    for lo, hi, name, colour in sectors:
        if lo < 0:
            expression = f'{flat}("azimuth_deg" % 360 >= 337.5 OR "azimuth_deg" % 360 < 22.5)'
        else:
            expression = f'{flat}"azimuth_deg" % 360 >= {lo} AND "azimuth_deg" % 360 < {hi}'
        root.appendChild(QgsRuleBasedRenderer.Rule(
            _fill(colour, 200, outline="#555555", width=0.05), 0, 0, expression,
            f"facing {name}"))
    layer.setRenderer(QgsRuleBasedRenderer(root))


STYLES = {name[6:]: fn for name, fn in globals().items() if name.startswith("style_")}


# ------------------------------------------------------------------ project

def _make_layer(spec):
    kind = spec["type"]
    name = spec["name"]
    source = spec["source"]
    if kind == "xyz":
        layer = QgsRasterLayer(source, name, "wms")
    elif kind == "raster":
        layer = QgsRasterLayer(source, name, "gdal")
    else:
        uri = source if not spec.get("layer") else f"{source}|layername={spec['layer']}"
        layer = QgsVectorLayer(uri, name, "ogr")
        if spec.get("subset"):
            layer.setSubsetString(spec["subset"])
    if not layer.isValid():
        print(f"warning: invalid layer {name!r}: {source}", file=sys.stderr)
        return None
    style = STYLES.get(spec.get("style") or "")
    if style is not None:
        try:
            style(layer, spec.get("params") or {})
        except Exception as exc:          # a style never stops the project
            print(f"warning: style {spec.get('style')} of {name!r}: {exc}", file=sys.stderr)
    if spec.get("opacity") is not None:
        layer.setOpacity(spec["opacity"])
    if spec.get("max_scale") is not None:
        layer.setScaleBasedVisibility(True)
        layer.setMinimumScale(spec["max_scale"])      # zoomed out beyond: hidden
    return layer


def _add_group(project, parent, group_spec, counts):
    group = parent.addGroup(group_spec["name"])
    group.setExpanded(group_spec.get("expanded", False))
    group.setItemVisibilityChecked(group_spec.get("visible", True))
    for spec in group_spec.get("layers", []):
        layer = _make_layer(spec)
        if layer is None:
            counts["invalid"] += 1
            continue
        project.addMapLayer(layer, False)
        node = group.addLayer(layer)
        node.setItemVisibilityChecked(spec.get("visible", False))
        node.setExpanded(spec.get("expanded", False))
        counts["layers"] += 1
    for child in group_spec.get("groups", []):
        _add_group(project, group, child, counts)
    return group


def build(manifest):
    project = QgsProject.instance()
    project.clear()
    crs = QgsCoordinateReferenceSystem(manifest["crs"])
    project.setCrs(crs)
    project.setTitle(manifest.get("title", ""))
    project.writeEntryBool("Paths", "/Absolute", False)
    counts = {"layers": 0, "invalid": 0}
    root = project.layerTreeRoot()
    for group_spec in manifest["groups"]:
        _add_group(project, root, group_spec, counts)
    if manifest.get("extent"):
        extent = QgsRectangle(*manifest["extent"])
        project.viewSettings().setDefaultViewExtent(QgsReferencedRectangle(extent, crs))
    if not project.write(manifest["project"]):
        raise RuntimeError(f"could not write {manifest['project']}: {project.error()}")
    return counts


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: qgis_builder.py manifest.json", file=sys.stderr)
        return 2
    with open(argv[0], encoding="utf-8") as stream:
        manifest = json.load(stream)
    app = QgsApplication([], False)
    app.initQgis()
    try:
        counts = build(manifest)
    finally:
        QgsProject.instance().clear()
    print(f"{counts['layers']} layers ({counts['invalid']} invalid): {manifest['project']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
