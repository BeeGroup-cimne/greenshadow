# -*- coding: utf-8 -*-
"""
greenshadow.grid_data

The electricity grid around a site: where the substations, transformers and
lines are, and how much generation each node can still take. One layer of
nodes and one of lines per region, with the same columns whatever the source
(``NODE_COLUMNS``, ``LINE_COLUMNS``), for the grid connection of the PV
scenarios (``greenshadow.grid_connection``, phase F3b).

Topology comes from OpenStreetMap: a Geofabrik ``.osm.pbf`` extract per region,
downloaded once and read locally with pyrosm, as hypercadaster_ES reads its
points of interest (``load_subregion_power``). OSM is nearly complete for the
high-voltage lines and the substations, patchy for medium voltage and the
secondary substations (MV/LV transformers); ``osm_quality`` measures it per
municipality.

Capacity comes, in Spain, from the distributors' files in the format the CNMC
standardised in 2025 (``read_capacity_csv``, one reader for every distributor,
generation and demand) and from the CNMC's national map
(``fetch_cnmc_capacity``), which also has Red Eléctrica's transmission nodes;
the demand side is attached to the generation's node (``attach_demand``). In
Portugal from E-REDES (reception capacity, substation load, transformer
stations); in Italy and Greece no capacity per node is published. Each
capacity node is matched to its OSM substation (``match_capacity_to_osm``).
The published capacities are indicative, neither additive nor simultaneous,
and expire monthly: every node keeps its ``capacity_source`` and
``capacity_date`` (``demand_source``, ``demand_date``).

The grid is built once for a pilot's whole region (``regional_grid``, the
regions in ``grid_sources.yaml``) and each run clips its own (``clip_grid``).

The sources are listed in ``greenshadow/data/grid_sources.yaml``. Map data
© OpenStreetMap contributors, ODbL 1.0.

Plan and status: ``docs/pv_systems_costs_agrivoltaics_plan.md`` (section 6.2).
"""

import datetime as dt
import functools
import json
import os
import re
import sys
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import yaml
from shapely.ops import linemerge

DEFAULT_SOURCES_PATH = Path(__file__).resolve().parent / "data" / "grid_sources.yaml"

OSM_ATTRIBUTION = "© OpenStreetMap contributors, ODbL 1.0"

#: ``power=*`` values read from the OSM extract.
POWER_VALUES = ("substation", "sub_station", "line", "cable", "minor_line", "transformer",
                "pole", "plant", "generator")
#: OSM tags kept as columns (the rest stays in ``tags``).
TAG_COLUMNS = ("voltage", "voltage:primary", "voltage:secondary", "substation", "transformer",
               "operator", "ref", "name", "cables", "circuits", "frequency", "location", "line",
               "plant:source", "generator:source", "plant:output:electricity")
#: Substations that are not a node a generator connects to.
NOT_A_NODE = ("traction", "transition", "converter", "generation", "industrial")
#: Railway operators: their substations feed the trains even when the
#: ``substation`` tag does not say so.
RAILWAY_OPERATORS = ("adif", "renfe", "fgc", "ferrocarrils", "rfi", "infraestruturas de portugal",
                     "ose", "ergose")

#: Above this a level is high voltage, below 1 kV low voltage.
HV_MIN_KV = 36.0
#: From this on a substation is part of the transmission grid (Spain: 220 and 400 kV).
TRANSMISSION_MIN_KV = 220.0
#: An OSM substation of unknown voltage smaller than this is a secondary
#: substation (an MV/LV transformer room or kiosk), larger a primary one.
SECONDARY_MAX_AREA_M2 = 400.0

#: ETRS89 / UTM zones a Spanish capacity file's X/Y may be in.
SPANISH_UTM_ZONES = {28: 25828, 29: 25829, 30: 25830, 31: 25831}

#: The demand side of a node: the room for new load, as published, beside
#: the generation's ``available_mw`` (``attach_demand``).
DEMAND_COLUMNS = ("demand_available_mw", "demand_occupied_mw", "demand_pending_mw",
                  "demand_reserved_node", "demand_zero_node", "demand_source", "demand_date")

#: The grid nodes, whatever their source. ``available_mw`` and the columns
#: beside it are for generation, ``demand_*`` for load; ``rating_mva`` to
#: ``n_customers`` describe the transformers where the operator publishes
#: them (E-REDES).
NODE_COLUMNS = (
    "node_id", "kind", "voltage_kv", "voltage_level", "name", "operator",
    "available_mw", "occupied_mw", "admitted_pending_mw", "reserved_node",
    "occupied_positions", "free_positions", "zero_node", "scc_limited", "transmission_node",
    *DEMAND_COLUMNS,
    "rating_mva", "utilisation", "contracted_mw", "generation_mw", "n_customers",
    "dso_code", "dso_id", "municipality_code", "municipality",
    "capacity_source", "capacity_date", "coord_suspect", "utm_zone",
    "osm_id", "match_distance_m", "match_score", "geometry",
)
#: Numeric node columns: NaN where unknown.
_NUMERIC_NODE_COLUMNS = ("available_mw", "occupied_mw", "admitted_pending_mw",
                         "occupied_positions", "free_positions", "demand_available_mw",
                         "demand_occupied_mw", "demand_pending_mw", "rating_mva",
                         "contracted_mw", "generation_mw", "match_distance_m", "match_score")
#: Flags: True, False or unknown.
BOOLEAN_NODE_COLUMNS = ("reserved_node", "zero_node", "scc_limited", "coord_suspect",
                        "demand_reserved_node", "demand_zero_node",
                        "reverse_flow_1pct", "reverse_flow_5pct")
LINE_COLUMNS = ("line_id", "power", "voltage_kv", "voltages", "voltage_level", "location",
                "circuits", "cables", "name", "operator", "length_m", "geometry")

#: Columns of the normalised capacity files, by position: the files repeat
#: "Provincia" and "Municipio", so they are read by position, not by name.
CAPACITY_CSV_COLUMNS = (
    "dso_code", "province", "municipality_code", "utm_x", "utm_y", "dso_id", "voltage_kv",
    "available_mw", "reserved_node", "occupied_mw", "admitted_pending_mw",
    "occupied_positions", "free_positions", "transmission_node", "scc_limited", "zero_node",
    "comments", "autonomous_community", "name", "province_name", "municipality",
)
#: The same for the demand files: 19 columns, no transmission node or Scc flag.
DEMAND_CSV_COLUMNS = (
    "dso_code", "province", "municipality_code", "utm_x", "utm_y", "dso_id", "voltage_kv",
    "demand_available_mw", "demand_reserved_node", "demand_occupied_mw", "demand_pending_mw",
    "occupied_positions", "free_positions", "demand_zero_node",
    "comments", "autonomous_community", "name", "province_name", "municipality",
)

_POWER_CACHE = {}


# ------------------------------------------------------------------ sources

@functools.lru_cache(maxsize=None)
def _load_sources(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_grid_sources(path=None):
    """The grid data sources (``greenshadow/data/grid_sources.yaml`` by default)."""
    return _load_sources(str(Path(path or DEFAULT_SOURCES_PATH).resolve()))


def osm_subregion(*, cadastral_code=None, pilot=None, sources=None):
    """
    The Geofabrik extract of a site: by its Spanish cadastral municipality code
    (hypercadaster_ES knows which autonomous community it is in) or by its
    pilot (``"FVG"``, ``"ALT"``, ``"CRE"``).
    """
    if cadastral_code is not None:
        hc = _hypercadaster()
        return hc.utils.cadaster_code_to_geofabrik_subregion(str(cadastral_code))
    slugs = (sources or load_grid_sources())["geofabrik"]
    if pilot not in slugs:
        raise KeyError(f"no Geofabrik extract for pilot {pilot!r}; known: {sorted(slugs)}")
    return slugs[pilot]


def _hypercadaster():
    try:
        import hypercadaster_ES as hc
    except ImportError as exc:  # pragma: no cover - depends on the install
        raise ImportError("the grid data needs hypercadaster_ES and pyrosm: "
                          "pip install 'greenshadow[grid]'") from exc
    return hc


# ------------------------------------------------------------------ voltages

def parse_voltages(value):
    """
    The voltages of an OSM ``voltage`` tag in kV, highest first:
    ``"220000;66000"`` -> ``(220.0, 66.0)``. OSM gives volts; a number below
    100 is taken as kV (``"25"``), one with a ``kV`` unit too. Words
    (``"low"``) are skipped.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ()
    tokens = [value] if isinstance(value, (int, float)) else re.split(r"[;/|]", str(value))
    out = set()
    for token in tokens:
        text = str(token).strip().lower().replace(",", ".")
        match = re.search(r"\d+(?:\.\d+)?", text)
        if not match:
            continue
        number = float(match.group())
        if number <= 0:
            continue
        kv = number if ("kv" in text or number < 100) else number / 1000.0
        out.add(round(kv, 3))
    return tuple(sorted(out, reverse=True))


def voltage_level(kv):
    """``"HV"`` above 36 kV, ``"MV"`` from 1 kV, ``"LV"`` below, ``"unknown"`` without."""
    if kv is None or not np.isfinite(kv):
        return "unknown"
    if kv > HV_MIN_KV:
        return "HV"
    return "MV" if kv >= 1.0 else "LV"


# ------------------------------------------------------------------ OSM

def _osm_tags(tags):
    if tags is None or (isinstance(tags, float) and np.isnan(tags)):
        return {}
    if isinstance(tags, dict):
        return tags
    try:
        return json.loads(tags)
    except (TypeError, ValueError):
        return {}


def _as_lines(geom):
    if geom is None or geom.is_empty:
        return geom
    if geom.geom_type in ("Polygon", "MultiPolygon"):
        geom = geom.boundary
    if geom.geom_type == "MultiLineString":
        geom = linemerge(geom)
    return geom


def _as_areas(geom):
    """A substation mapped as a closed way that came back as a ring: close it."""
    if geom is not None and geom.geom_type in ("LineString", "MultiLineString"):
        merged = _as_lines(geom)
        if merged.geom_type == "LineString" and merged.is_closed and len(merged.coords) >= 4:
            return shapely.Polygon(merged)
    return geom


def read_osm_power(pbf_path):
    """
    Every ``power=*`` feature of an OSM extract (``POWER_VALUES``), in EPSG:4326,
    with the ``TAG_COLUMNS`` expanded from the tags. Lines are LineStrings
    (pyrosm returns a way as a MultiLineString of its segments; they are
    merged), substations Polygons when mapped as areas, and poles only those
    that carry a transformer.
    """
    from pyrosm import OSM

    osm = OSM(str(pbf_path))
    power = osm.get_data_by_custom_criteria(
        custom_filter={"power": list(POWER_VALUES)}, osm_keys_to_keep="power",
        filter_type="keep", keep_nodes=True, keep_ways=True, keep_relations=True)
    if power is None or len(power) == 0:
        return gpd.GeoDataFrame({"osm_id": [], "power": []}, geometry=[], crs="EPSG:4326")
    power = power.set_crs("EPSG:4326", allow_override=True)
    return _normalise_osm_power(power)


def _normalise_osm_power(power):
    """The pyrosm frame -> ``osm_id``, ``power``, ``TAG_COLUMNS``, ``tags``, geometry."""
    tags = power["tags"].map(_osm_tags) if "tags" in power else pd.Series([{}] * len(power))
    out = pd.DataFrame({
        "osm_id": [f"osm:{t}/{i}" for t, i in zip(power["osm_type"], power["id"])],
        "power": power["power"].replace({"sub_station": "substation"}).values,
    })
    for tag in TAG_COLUMNS:
        values = tags.map(lambda d, tag=tag: d.get(tag)).values
        if tag in power.columns:  # pyrosm makes a column of some tags
            values = pd.Series(power[tag].values).where(lambda s: s.notna(), values).values
        out[tag] = [None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
                    for v in values]
    out["tags"] = [json.dumps(d, ensure_ascii=False) if d else None for d in tags]
    geometry = list(power.geometry.values)
    is_line = out["power"].isin(["line", "cable", "minor_line"]).values
    is_area = out["power"].isin(["substation", "plant"]).values
    geometry = [_as_lines(g) if line else (_as_areas(g) if area else g)
                for g, line, area in zip(geometry, is_line, is_area)]
    frame = gpd.GeoDataFrame(out, geometry=geometry, crs=power.crs)
    keep = (frame["power"] != "pole") | frame["transformer"].notna()
    frame = frame[keep & frame.geometry.notna() & ~frame.geometry.is_empty]
    lines = frame[frame["power"].isin(["line", "cable", "minor_line"])].explode(index_parts=False)
    rest = frame[~frame["power"].isin(["line", "cable", "minor_line"])]
    return gpd.GeoDataFrame(pd.concat([rest, lines], ignore_index=True), crs=power.crs)


def load_subregion_power(subregion_slug, osm_dir, *, crs_out="EPSG:25831", update=False):
    """
    The ``power=*`` features of a Geofabrik subregion (``read_osm_power``), in
    ``crs_out``, with the date of the extract in ``osm_extract_date``.

    The extract is downloaded once by hypercadaster_ES into ``<osm_dir>/pbf/``
    (``hypercadaster_ES.downloaders.download_osm_pbf``), parsed once - about a
    minute for Catalonia - and cached in ``<osm_dir>/pbf_power/<subregion>.parquet``
    and in memory. ``update`` downloads and parses again.
    """
    key = (subregion_slug, str(osm_dir), str(crs_out))
    if key in _POWER_CACHE and not update:
        return _POWER_CACHE[key]

    name = subregion_slug.split("/")[-1]
    cache = Path(osm_dir) / "pbf_power" / f"{name}.parquet"
    power = None
    if cache.exists() and not update:
        try:
            power = gpd.read_parquet(cache)
        except Exception:  # a corrupt cache is parsed again
            power = None
    if power is None:
        hc = _hypercadaster()
        pbf = hc.downloaders.download_osm_pbf(str(osm_dir), subregion_slug,
                                              skip_if_exists=not update)
        if pbf is None:
            raise RuntimeError(f"could not download the OSM extract {subregion_slug}")
        sys.stderr.write(f"Parsing the power grid of OSM extract {subregion_slug} (one-time)...\n")
        power = read_osm_power(pbf)
        power["osm_extract_date"] = dt.date.fromtimestamp(os.path.getmtime(pbf)).isoformat()
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".parquet.part")
        power.to_parquet(tmp)
        os.replace(tmp, cache)
    power = power.to_crs(crs_out)
    _POWER_CACHE[key] = power
    return power


def clip_to_area(frame, area, buffer_m=0.0):
    """The rows of ``frame`` within ``buffer_m`` of ``area`` (in ``frame``'s CRS)."""
    if frame is None or len(frame) == 0:
        return frame
    zone = shapely.buffer(area, buffer_m) if buffer_m else area
    shapely.prepare(zone)
    return frame[shapely.intersects(zone, frame.geometry.values)].copy()


def _substation_kind(tag, kvs, area_m2):
    top = kvs[0] if kvs else np.nan
    if tag == "transmission" or (np.isfinite(top) and top >= TRANSMISSION_MIN_KV):
        return "transmission_substation"
    if tag == "minor_distribution":
        return "secondary_substation"
    if np.isfinite(top):
        return "primary_substation" if top > HV_MIN_KV else "secondary_substation"
    if tag == "distribution":
        return "primary_substation"
    return "secondary_substation" if area_m2 < SECONDARY_MAX_AREA_M2 else "primary_substation"


def osm_grid_layers(power, *, assume_mv_kv=None):
    """
    Grid nodes and lines from the OSM ``power`` features (in a metric CRS).
    With ``assume_mv_kv``, a primary substation tagged with high voltages
    only also gets a node at that medium voltage - its MV busbar, which OSM
    often leaves out (Italy's primary substations are HV/MV by definition).

    Returns ``(nodes, lines, substations, solar)``:

    * ``nodes`` (``NODE_COLUMNS``): one row per substation and voltage at its
      centroid, plus the transformers outside substations and the poles with
      a transformer as secondary substations. Railway (by tag or operator),
      transition, converter, generation and industrial substations are left
      out.
    * ``lines`` (``LINE_COLUMNS``): every ``power=line|cable|minor_line``; its
      level is that of its highest voltage, ``"MV/LV"`` for a minor line
      without one.
    * ``substations``: their footprints, with ``kind``.
    * ``solar``: the solar plants and generators already mapped.
    """
    crs = power.crs
    substations = power[power["power"] == "substation"].copy()
    kvs = [parse_voltages(v) for v in substations["voltage"]]
    areas = substations.geometry.area.values
    railway = substations["operator"].fillna("").str.lower().map(
        lambda op: any(r in op for r in RAILWAY_OPERATORS))
    substations["kind"] = [None if tag in NOT_A_NODE or rail else _substation_kind(tag, kv, a)
                           for tag, kv, a, rail in zip(substations["substation"], kvs, areas,
                                                       railway)]
    substations["voltages_kv"] = [";".join(f"{v:g}" for v in kv) for kv in kvs]

    rows = []
    for (_, sub), kv in zip(substations.iterrows(), kvs):
        if sub["kind"] is None:
            continue
        centroid = sub.geometry.centroid
        if (assume_mv_kv is not None and sub["kind"] == "primary_substation" and kv
                and not any(1.0 <= v <= HV_MIN_KV for v in kv)):
            kv = list(kv) + [float(assume_mv_kv)]
        for v in (kv or (np.nan,)):
            rows.append(_osm_node(sub, sub["kind"], v, centroid))

    # Transformers on their own (not inside a mapped substation): kiosks and poles.
    transformers = power[power["power"].isin(["transformer", "pole"])]
    if len(transformers):
        inside = np.zeros(len(transformers), dtype=bool)
        footprints = substations[substations.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
        if len(footprints):
            tree = shapely.STRtree(footprints.geometry.values)
            hits = tree.query(transformers.geometry.values, predicate="intersects")
            inside[np.unique(hits[0])] = True
        for (_, tr), skip in zip(transformers.iterrows(), inside):
            if skip:
                continue
            kv = parse_voltages(tr["voltage:primary"]) + parse_voltages(tr["voltage:secondary"])
            kv = tuple(sorted(set(kv), reverse=True)) or parse_voltages(tr["voltage"])
            for v in (kv or (np.nan,)):
                rows.append(_osm_node(tr, "secondary_substation", v, tr.geometry.centroid))

    nodes = gpd.GeoDataFrame(rows, columns=list(NODE_COLUMNS), crs=crs) if rows else \
        _empty_nodes(crs)

    raw = power[power["power"].isin(["line", "cable", "minor_line"])]
    line_kvs = [parse_voltages(v) for v in raw["voltage"]]
    levels = []
    for p, kv in zip(raw["power"], line_kvs):
        level = voltage_level(kv[0] if kv else np.nan)
        levels.append("MV/LV" if level == "unknown" and p == "minor_line" else level)
    lines = gpd.GeoDataFrame({
        "line_id": raw["osm_id"].values,
        "power": raw["power"].values,
        "voltage_kv": [kv[0] if kv else np.nan for kv in line_kvs],
        "voltages": [";".join(f"{v:g}" for v in kv) for kv in line_kvs],
        "voltage_level": levels,
        "location": np.where(raw["power"].values == "cable",
                             raw["location"].fillna("underground").values,
                             raw["location"].fillna("overhead").values),
        "circuits": raw["circuits"].values,
        "cables": raw["cables"].values,
        "name": raw["name"].values,
        "operator": raw["operator"].values,
        "length_m": raw.geometry.length.values,
    }, geometry=raw.geometry.values, crs=crs)

    solar = power[power["power"].isin(["plant", "generator"])
                  & ((power["plant:source"] == "solar")
                     | (power["generator:source"] == "solar"))].copy()
    keep = ["osm_id", "power", "name", "operator", "plant:output:electricity", "geometry"]
    footprint_cols = ["osm_id", "kind", "substation", "voltages_kv", "name", "operator",
                      "geometry"]
    return (nodes, lines, substations[footprint_cols].reset_index(drop=True),
            solar[keep].reset_index(drop=True))


def _osm_node(row, kind, kv, point):
    node = dict.fromkeys(NODE_COLUMNS)
    node.update({
        "node_id": row["osm_id"] + (f"@{kv:g}" if np.isfinite(kv) else ""),
        "kind": kind, "voltage_kv": kv, "voltage_level": voltage_level(kv),
        "name": row["name"], "operator": row["operator"],
        "capacity_source": None, "osm_id": row["osm_id"], "geometry": point,
    })
    for column in _NUMERIC_NODE_COLUMNS:
        node[column] = np.nan
    return node


def _empty_nodes(crs):
    return gpd.GeoDataFrame({c: [] for c in NODE_COLUMNS if c != "geometry"},
                            geometry=[], crs=crs)


def _with_node_columns(frame):
    """``frame`` with every ``NODE_COLUMNS`` (missing ones unknown), in that order first."""
    frame = frame.copy()
    for column in NODE_COLUMNS:
        if column not in frame:
            frame[column] = np.nan if column in _NUMERIC_NODE_COLUMNS else None
    extra = [c for c in frame.columns if c not in NODE_COLUMNS]
    return gpd.GeoDataFrame(frame[list(NODE_COLUMNS) + extra], geometry="geometry",
                            crs=frame.crs)


def osm_quality(nodes, lines, areas, *, area_id="municipality_code",
                min_mv_km_per_km2=0.5):
    """
    How complete OSM's grid is in each of ``areas`` (polygons in the nodes'
    metric CRS, one per municipality, with an ``area_id`` column):

    * ``mv_km_per_km2``: medium-voltage line (minor lines without a voltage
      included) per km² - where it is low the MV grid is missing, not absent;
    * ``voltage_tagged_share``: the share of the line length with a voltage;
    * ``n_primary``, ``n_secondary``: substations and transformers;
    * ``mv_topology_incomplete``: ``mv_km_per_km2`` below ``min_mv_km_per_km2``.
      There an MV connection is routed to a substation, not to a line.

    One row per area, with its polygon: a whole region's municipalities are
    measured in one pass.
    """
    areas = areas.reset_index(drop=True)
    shapes = areas.geometry.values
    n = len(areas)
    km2 = shapely.area(shapes) / 1e6
    total = mv = tagged = np.zeros(n)
    if lines is not None and len(lines):
        geoms = lines.geometry.values
        area_i, line_i = shapely.STRtree(geoms).query(shapes, predicate="intersects")
        length = shapely.length(shapely.intersection(geoms[line_i], shapes[area_i]))
        is_mv = np.isin(lines["voltage_level"].to_numpy(dtype=object)[line_i], ["MV", "MV/LV"])
        has_kv = lines["voltage_kv"].notna().to_numpy()[line_i]
        total = np.bincount(area_i, weights=length, minlength=n)
        mv = np.bincount(area_i, weights=length * is_mv, minlength=n)
        tagged = np.bincount(area_i, weights=length * has_kv, minlength=n)
    counts = {kind: np.zeros(n, dtype=int) for kind in
              ("transmission_substation", "primary_substation", "secondary_substation")}
    if nodes is not None and len(nodes):
        sites = nodes.drop_duplicates("osm_id") if "osm_id" in nodes else nodes
        node_i, area_i = shapely.STRtree(shapes).query(sites.geometry.values, predicate="within")
        kinds = sites["kind"].to_numpy(dtype=object)[node_i]
        for kind, count in counts.items():
            np.add.at(count, area_i[kinds == kind], 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        density = np.where(km2 > 0, mv / 1000.0 / km2, np.nan)
        share = np.where(total > 0, tagged / total, np.nan)
    return gpd.GeoDataFrame({
        area_id: areas[area_id].to_numpy(),
        "area_km2": km2,
        "line_km": total / 1000.0,
        "mv_line_km": mv / 1000.0,
        "mv_km_per_km2": density,
        "voltage_tagged_share": share,
        "n_transmission": counts["transmission_substation"],
        "n_primary": counts["primary_substation"],
        "n_secondary": counts["secondary_substation"],
        "mv_topology_incomplete": ~(density >= min_mv_km_per_km2),
    }, geometry=shapes, crs=areas.crs)


# ------------------------------------------------------------------ capacity: files

def _number(series):
    """Decimal commas: ``"1.234,5"`` -> 1234.5; ``"12.5"`` (no comma) stays 12.5."""
    text = series.astype(str).str.strip()
    comma = text.str.contains(",", regex=False)
    text = text.where(~comma, text.str.replace(".", "", regex=False)
                      .str.replace(",", ".", regex=False))
    return pd.to_numeric(text, errors="coerce")


def _flag(series):
    values = _number(series)
    return values.fillna(0).astype(float) > 0


def _file_date(name):
    match = re.search(r"(\d{4})_(\d{2})_(\d{2})", name)
    return dt.date(*map(int, match.groups())).isoformat() if match else None


def _read_table(path):
    path = str(path)
    if path.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path, header=0, dtype=str)
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return pd.read_csv(path, sep=";", header=0, dtype=str, encoding=encoding,
                               keep_default_na=False)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {path}")


def _capacity_kind(table):
    """``"demand"`` for a demand file (its header speaks of demand), else ``"generation"``."""
    header = " ".join(str(c) for c in table.columns).lower()
    return "demand" if "demanda" in header else "generation"


def read_capacity_csv(source, *, crs="EPSG:25831", municipalities=None, default_zone=None,
                      capacity_date=None, cache_dir=None, tolerance_m=1000.0, kind=None):
    """
    Access capacity from a Spanish distributor's file in the CNMC normalised
    format (2025): ``;``-separated, decimal commas, one row per substation
    and voltage above 1 kV, read by position. A generation file has 21
    columns (``CAPACITY_CSV_COLUMNS``), a demand file 19
    (``DEMAND_CSV_COLUMNS``); ``kind`` (``"generation"``, ``"demand"``) is
    told by the header when not given. ``source`` is a local file (CSV or
    XLSX) or a URL, downloaded into ``cache_dir``.

    The file gives UTM X/Y without their zone. Each row is tried in ETRS89
    zones 28 to 31 and placed in the one that falls in its declared
    municipality: ``municipalities`` is a GeoDataFrame with the INE
    ``municipality_code`` and its polygon (``spanish_municipalities``). A
    row whose municipality is not among them takes ``default_zone`` (or no
    geometry); one that falls more than ``tolerance_m`` from its municipality
    in every zone is placed in the nearest and flagged ``coord_suspect``.

    Returns the nodes (``NODE_COLUMNS``) in ``crs``, with the generation
    columns (``available_mw`` ...) or the demand ones (``DEMAND_COLUMNS``)
    filled; ``capacity_date`` is the date in the file name unless given.
    """
    path = _fetch(source, cache_dir) if _is_url(source) else str(source)
    table = _read_table(path)
    kind = kind or _capacity_kind(table)
    columns = DEMAND_CSV_COLUMNS if kind == "demand" else CAPACITY_CSV_COLUMNS
    if table.shape[1] < len(columns) - 2:
        raise ValueError(f"{path}: {table.shape[1]} columns, expected the {len(columns)} of the "
                         f"normalised {kind} capacity format")
    table = table.iloc[:, :len(columns)]
    table.columns = list(columns[:table.shape[1]])
    table = table[table["dso_code"].astype(str).str.strip() != ""].reset_index(drop=True)

    x, y = _number(table["utm_x"]).values, _number(table["utm_y"]).values
    code = table["municipality_code"].astype(str).str.strip()
    # Some distributors may write the municipality's name, not its code.
    numeric_code = code.str.fullmatch(r"\d{4,5}")
    code = code.where(numeric_code, None).map(lambda c: c.zfill(5) if c else None)
    names = table["municipality"].where(table["municipality"].astype(str).str.strip() != "",
                                        table["municipality_code"].where(~numeric_code))
    zone, geometry, suspect = infer_utm_zones(x, y, code.values, crs=crs,
                                              municipalities=municipalities,
                                              default_zone=default_zone,
                                              tolerance_m=tolerance_m)
    kv = _number(table["voltage_kv"]).values
    date = capacity_date or _file_date(os.path.basename(path))
    nodes = pd.DataFrame({
        "node_id": [_capacity_node_id(d, i, n, v) for d, i, n, v in
                    zip(table["dso_code"], table["dso_id"], table["name"], kv)],
        "kind": "primary_substation",
        "voltage_kv": kv,
        "voltage_level": [voltage_level(v) for v in kv],
        "name": table["name"].replace("", None).fillna(table["dso_id"]).values,
        "operator": table["dso_code"].values,
        "occupied_positions": _number(table["occupied_positions"]).values,
        "free_positions": _number(table["free_positions"]).values,
        "dso_code": table["dso_code"].str.strip().values,
        "dso_id": table["dso_id"].str.strip().values,
        "municipality_code": code.values,
        "municipality": names.values,
        "coord_suspect": suspect,
        "utm_zone": zone,
    })
    if kind == "demand":
        nodes = nodes.assign(
            demand_available_mw=_number(table["demand_available_mw"]).values,
            demand_occupied_mw=_number(table["demand_occupied_mw"]).values,
            demand_pending_mw=_number(table["demand_pending_mw"]).values,
            demand_reserved_node=_flag(table["demand_reserved_node"]).values,
            demand_zero_node=_flag(table["demand_zero_node"]).values,
            demand_source=os.path.basename(path), demand_date=date)
    else:
        nodes = nodes.assign(
            available_mw=_number(table["available_mw"]).values,
            occupied_mw=_number(table["occupied_mw"]).values,
            admitted_pending_mw=_number(table["admitted_pending_mw"]).values,
            reserved_node=_flag(table["reserved_node"]).values,
            zero_node=_flag(table["zero_node"]).values,
            scc_limited=_flag(table["scc_limited"]).values,
            transmission_node=table["transmission_node"].replace("", None).values,
            capacity_source=os.path.basename(path), capacity_date=date)
    return _with_node_columns(gpd.GeoDataFrame(nodes, geometry=geometry, crs=crs))


def _capacity_node_id(dso, dso_id, name, kv):
    ident = str(dso_id).strip() or str(name).strip()
    return f"{str(dso).strip()}:{ident}" + (f"@{kv:g}" if np.isfinite(kv) else "")


def infer_utm_zones(x, y, municipality_codes, *, crs, municipalities=None, default_zone=None,
                    tolerance_m=1000.0):
    """
    The ETRS89 UTM zone of each X/Y of a Spanish capacity file (see
    ``read_capacity_csv``). Returns ``(zone, geometry in crs, coord_suspect)``.
    """
    from pyproj import Transformer

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    zones = list(SPANISH_UTM_ZONES)
    candidates = np.empty((n, len(zones)), dtype=object)
    for j, z in enumerate(zones):
        tx, ty = Transformer.from_crs(SPANISH_UTM_ZONES[z], crs, always_xy=True).transform(x, y)
        candidates[:, j] = shapely.points(tx, ty)

    polygons = np.full(n, None, dtype=object)
    if municipalities is not None and len(municipalities):
        lookup = municipalities.to_crs(crs).set_index("municipality_code").geometry
        lookup = lookup[~lookup.index.duplicated()]
        polygons = np.array([lookup.get(c) if c is not None else None
                             for c in municipality_codes], dtype=object)

    zone = np.full(n, np.nan)
    geometry = np.full(n, None, dtype=object)
    suspect = np.ones(n, dtype=bool)
    valid = np.isfinite(x) & np.isfinite(y)
    known = valid & np.array([p is not None for p in polygons])
    if known.any():
        distance = np.column_stack([shapely.distance(candidates[known, j], polygons[known])
                                    for j in range(len(zones))])
        best = np.argmin(distance, axis=1)
        zone[known] = np.array(zones)[best]
        geometry[known] = candidates[known, :][np.arange(known.sum()), best]
        suspect[known] = distance[np.arange(known.sum()), best] > tolerance_m
    if default_zone is not None:
        rest = valid & ~known
        j = zones.index(default_zone)
        zone[rest] = default_zone
        geometry[rest] = candidates[rest, j]
        suspect[rest] = False
    return zone, geometry, suspect


def spanish_municipalities(hypercadaster_dir, *, area=None, buffer_m=0.0, crs="EPSG:25831",
                           provinces=None):
    """
    Municipal boundaries of Spain from the INE census tracts hypercadaster_ES
    downloads (``municipality_code``, ``municipality``, geometry in ``crs``),
    only those within ``buffer_m`` of ``area`` (in ``crs``) when given, and
    only those of the INE ``provinces`` (``"25"`` ...) when given.
    """
    hc = _hypercadaster()
    census = hc.mergers.get_census_gdf(
        census_tract_dir=hc.utils.census_tracts_dir_(str(hypercadaster_dir)))
    if provinces is not None:
        codes = census["ine_municipality_code"].astype(str).str.zfill(5)
        census = census[codes.str[:2].isin([str(p).zfill(2) for p in provinces])]
    census = census.to_crs(crs)
    if area is not None:
        zone = shapely.buffer(area, buffer_m)
        near = census.loc[census.intersects(zone), "ine_municipality_code"].unique()
        census = census[census["ine_municipality_code"].isin(near)]
    out = census.dissolve(by="ine_municipality_code", aggfunc={"municipality_name": "first"})
    out = out.reset_index().rename(columns={"ine_municipality_code": "municipality_code",
                                            "municipality_name": "municipality"})
    return out[["municipality_code", "municipality", "geometry"]]


def _is_url(source):
    return str(source).startswith(("http://", "https://"))


def _fetch(url, cache_dir, *, refresh=False):
    """Download ``url`` into ``cache_dir`` once; the local path."""
    import requests

    cache_dir = Path(cache_dir or Path.cwd() / "grid_capacity")
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = urllib.parse.unquote(url.rstrip("/").split("/")[-1].split("?")[0])
    path = cache_dir / name
    if path.exists() and path.stat().st_size > 0 and not refresh:
        return str(path)
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(response.content)
    os.replace(tmp, path)
    return str(path)


def latest_dso_file(distributor, *, cache_dir=None, kind="generation"):
    """
    The newest capacity file a distributor publishes (an entry of
    ``grid_sources.yaml``: its ``page`` and the ``file`` pattern, or for
    ``kind="demand"`` its ``demand_page`` and ``demand_file``), downloaded
    into ``cache_dir``. Some servers only answer a browser: then download
    the file by hand and pass it to ``read_capacity_csv``.
    """
    import requests

    prefix = "demand_" if kind == "demand" else ""
    page = distributor[f"{prefix}page"]
    response = requests.get(page, timeout=60,
                            headers={"User-Agent": "Mozilla/5.0 (greenshadow)"})
    response.raise_for_status()
    pattern = re.compile(distributor[f"{prefix}file"])
    found = {}
    for href in re.findall(r'href="([^"]+)"', response.text):
        match = pattern.search(href) or pattern.search(urllib.parse.unquote(href))
        if match:
            found[match.group(1)] = urllib.parse.urljoin(page, href)
    if not found:
        raise RuntimeError(f"no {kind} capacity file of {distributor['code']} on {page}")
    return _fetch(found[max(found)], cache_dir)


# ------------------------------------------------------------------ capacity: CNMC

def _arcgis_query(url, params, session):
    response = session.get(url + "/query", params={"f": "json", **params}, timeout=120)
    response.raise_for_status()
    data = response.json()
    if "error" in data:
        raise RuntimeError(f"{url}: {data['error']}")
    return data


def cnmc_period(sources=None, session=None):
    """The month the CNMC map's capacities are from, as ``"YYYY-MM"``."""
    import requests

    cnmc = (sources or load_grid_sources())["ES"]["cnmc"]
    session = session or requests.Session()
    data = _arcgis_query(f"{cnmc['service']}/{cnmc['period']}",
                         {"where": "1=1", "outFields": "*"}, session)
    period = data["features"][0]["attributes"]["PERIODO"]  # "092026"
    return f"{period[2:]}-{period[:2]}"


def fetch_cnmc_features(layer="generation_distribution", *, cache_dir=None, sources=None,
                        refresh=False):
    """
    Every feature of a layer of the CNMC capacity map, paged through its
    FeatureServer, cached as ``<cache_dir>/cnmc_<layer>_<YYYY-MM>.json``.
    Returns ``(features, period)``; offline, the newest cached month.
    """
    import requests

    cnmc = (sources or load_grid_sources())["ES"]["cnmc"]
    cache_dir = Path(cache_dir or Path.cwd() / "grid_capacity")
    session = requests.Session()
    try:
        period = cnmc_period(sources, session)
    except (requests.RequestException, RuntimeError, KeyError, IndexError):
        cached = sorted(cache_dir.glob(f"cnmc_{layer}_*.json"))
        if not cached:
            raise
        period = cached[-1].stem.rsplit("_", 1)[-1]
    path = cache_dir / f"cnmc_{layer}_{period}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8")), period

    url = f"{cnmc['service']}/{cnmc['layers'][layer]}"
    features, offset = [], 0
    while True:
        data = _arcgis_query(url, {"where": "1=1", "outFields": "*", "outSR": 4326,
                                   "orderByFields": "OBJECTID", "resultOffset": offset,
                                   "resultRecordCount": 2000}, session)
        features += data.get("features", [])
        offset += len(data.get("features", []))
        if not data.get("exceededTransferLimit") or not data.get("features"):
            break
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(features, ensure_ascii=False), encoding="utf-8")
    return features, period


def cnmc_nodes(features, period, *, layer="generation_distribution", crs="EPSG:25831"):
    """
    The CNMC map's features (``fetch_cnmc_features``) as grid nodes: the
    generation columns for a ``generation_*`` layer, the demand ones for a
    ``demand_*`` layer. Red Eléctrica's room for generation is the one for
    power-park modules (``CAP_DISPONIBLE_MPE``), for demand the one without
    the CEP criteria (``CAP_DEMANDA_NOCEP``).
    """
    transmission = layer.endswith("_transmission")
    demand = layer.startswith("demand_")
    rows, points = [], []
    for feature in features:
        a = feature["attributes"]
        g = feature.get("geometry") or {}
        kv = float(a.get("NIVEL_TENSION")) if a.get("NIVEL_TENSION") is not None else np.nan
        row = {
            "node_id": _capacity_node_id(a.get("GESTOR_RED"), "", a.get("SUBESTACION"), kv),
            "kind": "transmission_substation" if transmission else "primary_substation",
            "voltage_kv": kv,
            "voltage_level": voltage_level(kv),
            "name": a.get("SUBESTACION"),
            "operator": a.get("DESCRIPCION"),
            "occupied_positions": a.get("POSICIONES_OCUPADAS"),
            "free_positions": a.get("POSICIONES_LIBRES"),
            "dso_code": a.get("GESTOR_RED"),
            "dso_id": None,
            "municipality_code": None,
            "municipality": a.get("MUNICIPIO"),
            "coord_suspect": not g,
            "utm_zone": np.nan,
            "osm_id": None,
        }
        if demand:
            row.update({
                "demand_available_mw": a.get("CAP_DEMANDA_NOCEP" if transmission
                                             else "CAP_DISPONIBLE"),
                "demand_occupied_mw": a.get("CAP_OCUPADA"),
                "demand_pending_mw": a.get("CAP_ADMITIDA_NO_EVALUADA"),
                "demand_reserved_node": bool(a.get("CAP_COMPROMETIDA") or 0),
                "demand_zero_node": bool(a.get("NUDO_0") or 0),
                "demand_source": f"cnmc:{layer}",
                "demand_date": period,
            })
        else:
            row.update({
                "available_mw": a.get("CAP_DISPONIBLE_MPE" if transmission else "CAP_DISPONIBLE"),
                "occupied_mw": a.get("CAP_OCUPADA"),
                "admitted_pending_mw": a.get("CAP_ADMITIDA_NO_RESUELTA"),
                "reserved_node": bool(a.get("CAP_COMPROMETIDA") or 0),
                "zero_node": bool(a.get("NUDO_0") or 0),
                "scc_limited": bool(a.get("NUDO_LIMITADO_SCC") or 0),
                "transmission_node": a.get("NUDO_AFECCION_RDT"),
                "capacity_source": f"cnmc:{layer}",
                "capacity_date": period,
            })
        rows.append(row)
        points.append(shapely.Point(g["x"], g["y"]) if g else None)
    frame = gpd.GeoDataFrame(pd.DataFrame(rows, columns=list(NODE_COLUMNS[:-1])),
                             geometry=points, crs="EPSG:4326")
    for column in _NUMERIC_NODE_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.to_crs(crs)


def fetch_cnmc_capacity(layer="generation_distribution", *, crs="EPSG:25831", cache_dir=None,
                        sources=None, refresh=False):
    """The CNMC capacity map's ``layer`` as grid nodes in ``crs``."""
    features, period = fetch_cnmc_features(layer, cache_dir=cache_dir, sources=sources,
                                           refresh=refresh)
    return cnmc_nodes(features, period, layer=layer, crs=crs)


def _node_keys(frame):
    """Two keys per row: distributor, its own id and kV; distributor, name and kV."""
    dso = frame["dso_code"].astype(str).str.strip().to_numpy()
    kv = [f"{v:g}" if np.isfinite(v) else "" for v in
          pd.to_numeric(frame["voltage_kv"], errors="coerce").to_numpy(dtype=float)]
    ids = [str(i).strip() if isinstance(i, str) and i.strip() else None for i in frame["dso_id"]]
    by_id = [f"{d}|{i}|{v}" if i else None for d, i, v in zip(dso, ids, kv)]
    by_name = [f"{d}|{normalise_name(n)}|{v}" for d, n, v in zip(dso, frame["name"], kv)]
    return by_id, by_name


def attach_demand(generation, demand):
    """
    The nodes of ``generation`` with the ``DEMAND_COLUMNS`` of the same
    node in ``demand``: the same distributor and voltage, and the same id
    of the distributor's (its files) or, without one, the same name (the
    CNMC map). The demand nodes without a generation counterpart are kept
    as nodes of their own, their generation capacity unknown.
    """
    if demand is None or not len(demand):
        return generation
    if generation is None or not len(generation):
        return _with_node_columns(demand)
    generation = _with_node_columns(generation)
    demand = _with_node_columns(demand.to_crs(generation.crs)).reset_index(drop=True)
    d_id, d_name = _node_keys(demand)
    by_id, by_name = {}, {}
    for j, (ki, kn) in enumerate(zip(d_id, d_name)):
        if ki:
            by_id.setdefault(ki, j)
        by_name.setdefault(kn, j)
    used, rows, picks = set(), [], []
    for r, (ki, kn) in enumerate(zip(*_node_keys(generation))):
        j = by_id.get(ki) if ki else None
        if j is None or j in used:
            j = by_name.get(kn)
        if j is None or j in used:
            continue
        used.add(j)
        rows.append(r)
        picks.append(j)
    out = generation.reset_index(drop=True)
    for column in DEMAND_COLUMNS:
        values = out[column].to_numpy(dtype=object)
        values[rows] = demand[column].to_numpy(dtype=object)[picks]
        out[column] = values
    for column in ("demand_available_mw", "demand_occupied_mw", "demand_pending_mw"):
        out[column] = pd.to_numeric(out[column], errors="coerce")
    alone = demand.drop(index=sorted(used))
    if len(alone):
        out = gpd.GeoDataFrame(pd.concat([out, alone], ignore_index=True), geometry="geometry",
                               crs=generation.crs)
    return out


def _prefer_files(files, cnmc):
    """The distributors' own files, and the CNMC map's nodes of the distributors without one."""
    frames = [f for f in files if f is not None and len(f)]
    covered = set().union(*(set(f["dso_code"]) for f in frames)) if frames else set()
    if cnmc is not None and len(cnmc):
        frames.append(cnmc[~cnmc["dso_code"].isin(covered)])
    return frames


def _concat_nodes(frames):
    frames = [f for f in frames if f is not None and len(f)]
    if not frames:
        return None
    crs = frames[0].crs
    return gpd.GeoDataFrame(pd.concat([_with_node_columns(f.to_crs(crs)) for f in frames],
                                      ignore_index=True), geometry="geometry", crs=crs)


def combine_capacity(dso_files=(), cnmc_distribution=None, cnmc_transmission=None, *,
                     dso_demand=(), cnmc_demand_distribution=None,
                     cnmc_demand_transmission=None):
    """
    One capacity table: the distributors' own files first; the CNMC map's
    distribution nodes for the distributors without a file; Red Eléctrica's
    transmission nodes from the CNMC map. The same for demand, attached to
    the generation nodes (``attach_demand``).
    """
    generation = _concat_nodes(_prefer_files(dso_files, cnmc_distribution)
                               + [cnmc_transmission])
    demand = _concat_nodes(_prefer_files(dso_demand, cnmc_demand_distribution)
                           + [cnmc_demand_transmission])
    if generation is None and demand is None:
        return None
    return attach_demand(generation, demand)


def load_spanish_capacity(grid_sources=None, *, crs="EPSG:25831", municipalities=None,
                          cache_dir=None, sources=None):
    """
    The generation and demand capacity of Spain from ``grid_sources``, a
    list of: a distributor's code in ``grid_sources.yaml`` (``"R1-299"``: its
    newest generation file, and its newest demand file where the YAML has
    its page), a capacity file or URL (``read_capacity_csv``, generation or
    demand by its header), or ``"cnmc"`` (the CNMC map: distribution nodes
    of the distributors without a file, and Red Eléctrica's, for generation
    and for demand). None: every distributor in the YAML, then the CNMC.

    A source that cannot be read is skipped with a warning. Returns
    ``(capacity, labels)``, the labels naming each source read and its date.
    """
    import warnings

    sources = sources or load_grid_sources()
    distributors = {d["code"]: d for d in sources["ES"]["distributors"]}
    wanted = list(grid_sources) if grid_sources is not None else list(distributors) + ["cnmc"]
    files = {"generation": [], "demand": []}
    labels, cnmc = [], {}
    for source in wanted:
        if source == "cnmc":
            for layer in ("generation_distribution", "generation_transmission",
                          "demand_distribution", "demand_transmission"):
                try:
                    cnmc[layer] = fetch_cnmc_capacity(layer, crs=crs, cache_dir=cache_dir,
                                                      sources=sources)
                except Exception as exc:  # network: the other layers still count
                    warnings.warn(f"CNMC capacity layer {layer!r} skipped: {exc}")
            if cnmc:
                first = next(iter(cnmc.values()))
                date = first["capacity_date"].dropna().tolist() or \
                    first["demand_date"].dropna().tolist()
                labels.append(f"CNMC capacity map ({sources['ES']['cnmc']['service']}), "
                              f"{date[0] if date else '?'}: {', '.join(cnmc)}")
            continue
        kinds = ["generation", "demand"] if source in distributors and \
            "demand_page" in distributors[source] else ["generation"]
        for kind in kinds:
            try:
                path = latest_dso_file(distributors[source], cache_dir=cache_dir, kind=kind) \
                    if source in distributors else source
                frame = read_capacity_csv(path, crs=crs, municipalities=municipalities,
                                          cache_dir=cache_dir,
                                          kind=kind if source in distributors else None)
                read = "demand" if frame["demand_source"].notna().any() else "generation"
                files[read].append(frame)
                column = "demand" if read == "demand" else "capacity"
                labels.append(f"{', '.join(sorted(set(frame['dso_code'])))} ({read}): "
                              f"{frame[f'{column}_source'].iloc[0]}, "
                              f"{frame[f'{column}_date'].iloc[0]}")
            except Exception as exc:  # network, format: the others still count
                warnings.warn(f"grid capacity source {source!r} ({kind}) skipped: {exc}")
    capacity = combine_capacity(
        files["generation"], cnmc.get("generation_distribution"),
        cnmc.get("generation_transmission"), dso_demand=files["demand"],
        cnmc_demand_distribution=cnmc.get("demand_distribution"),
        cnmc_demand_transmission=cnmc.get("demand_transmission"))
    return capacity, labels


# ------------------------------------------------------------------ OSM <-> capacity

_NAME_NOISE = re.compile(
    r"\b(SET|ST|SE|S E|STR|SUBESTACION|SUBESTACIO|SUBESTACIÓN|SUBESTACIÓ|ESTACION|ESTACIO|"
    r"TRANSFORMADORA|TRANSFORMACION|TRANSFORMACIO|ET|E T|KV|SUB|SUBESTACAO|POSTO|CORTE|"
    r"CABINA|PRIMARIA|CP|SOTTOSTAZIONE|STAZIONE|ELETTRICA|SSE|ENEL|E DISTRIBUZIONE)\b")


def normalise_name(name):
    """``"SET Raimat 66 kV"`` -> ``"RAIMAT"``: no accents, prefixes or voltages."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return ""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    text = re.sub(r"[^A-Z0-9 ]", " ", text.upper())
    text = re.sub(r"\b\d+(\s*KV)?\b", " ", text)
    text = _NAME_NOISE.sub(" ", text)
    return " ".join(text.split())


def name_similarity(a, b):
    """0-1: 1 when one normalised name contains the other."""
    a, b = normalise_name(a), normalise_name(b)
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def _voltage_match(capacity_kvs, osm_kvs):
    if not osm_kvs:
        return 0.5
    hits = sum(any(abs(c - o) <= 1.0 for o in osm_kvs) for c in capacity_kvs)
    return hits / max(len(capacity_kvs), 1)


def match_capacity_to_osm(capacity, substations, *, max_distance_m=1000.0,
                          weights=(0.5, 0.3, 0.2)):
    """
    Pair each capacity substation (all its voltage rows) with an OSM
    substation footprint (``osm_grid_layers``' ``substations``), one to one
    per distributor, by the Hungarian algorithm on a score of distance (0 at
    ``max_distance_m`` and beyond, where a pair is not a candidate), name
    similarity and shared voltages, weighted by ``weights``. Secondary
    substations are not candidates.

    Returns ``(capacity, report)``: the capacity rows with ``osm_id``,
    ``match_distance_m`` and ``match_score``, and one report row per
    capacity substation, matched or not.
    """
    from scipy.optimize import linear_sum_assignment

    capacity = capacity.copy()
    candidates = substations[substations["kind"].isin(["primary_substation",
                                                       "transmission_substation"])]
    candidates = candidates.to_crs(capacity.crs).reset_index(drop=True)
    # voltages_kv is already in kV ("110;25"), not OSM's volts.
    osm_kvs = [tuple(float(t) for t in str(v).split(";") if t) if v else ()
               for v in candidates["voltages_kv"]]
    tree = shapely.STRtree(candidates.geometry.values) if len(candidates) else None

    key = capacity["dso_code"].astype(str) + "|" + \
        capacity["dso_id"].fillna(capacity["name"]).astype(str)
    capacity["_site"] = key
    report = []
    w_d, w_n, w_v = weights
    for dso, block in capacity[capacity.geometry.notna()].groupby("dso_code"):
        sites = block.groupby("_site")
        site_keys = list(sites.groups)
        score = np.full((len(site_keys), len(candidates)), -np.inf)
        distance = np.full_like(score, np.nan)
        names = np.zeros_like(score)
        for i, site in enumerate(site_keys):
            rows = sites.get_group(site)
            point = rows.geometry.iloc[0]
            kvs = tuple(rows["voltage_kv"].dropna())
            if tree is None:
                continue
            for j in tree.query(point, predicate="dwithin", distance=max_distance_m):
                d = shapely.distance(point, candidates.geometry.iloc[j])
                n = name_similarity(rows["name"].iloc[0], candidates["name"].iloc[j])
                v = _voltage_match(kvs, osm_kvs[j])
                distance[i, j], names[i, j] = d, n
                score[i, j] = w_d * (1 - d / max_distance_m) + w_n * n + w_v * v
        pairs = {}
        if np.isfinite(score).any():
            cost = np.where(np.isfinite(score), -score, 1e6)
            for i, j in zip(*linear_sum_assignment(cost)):
                if np.isfinite(score[i, j]):
                    pairs[i] = j
        for i, site in enumerate(site_keys):
            rows = sites.get_group(site)
            j = pairs.get(i)
            entry = {"dso_code": dso, "site": site.split("|", 1)[1],
                     "name": rows["name"].iloc[0],
                     "voltages_kv": ";".join(f"{v:g}" for v in rows["voltage_kv"].dropna()),
                     "matched": j is not None, "osm_id": None, "osm_name": None,
                     "osm_voltages_kv": None, "distance_m": np.nan, "name_similarity": np.nan,
                     "score": np.nan,
                     "n_candidates": int(np.isfinite(score[i]).sum())}
            if j is not None:
                entry.update({"osm_id": candidates["osm_id"].iloc[j],
                              "osm_name": candidates["name"].iloc[j],
                              "osm_voltages_kv": candidates["voltages_kv"].iloc[j],
                              "distance_m": distance[i, j], "name_similarity": names[i, j],
                              "score": score[i, j]})
                capacity.loc[rows.index, "osm_id"] = entry["osm_id"]
                capacity.loc[rows.index, "match_distance_m"] = distance[i, j]
                capacity.loc[rows.index, "match_score"] = score[i, j]
            report.append(entry)
    return capacity.drop(columns="_site"), pd.DataFrame(report)


def merge_nodes(osm_nodes, capacity, substations):
    """
    The grid nodes: the capacity rows, moved to the centroid of their OSM
    substation when matched, plus the OSM nodes at the voltages no capacity
    row covers (capacity unknown).
    """
    if capacity is None or not len(capacity):
        return osm_nodes.copy()
    capacity = capacity.to_crs(osm_nodes.crs).copy()
    centroids = substations.set_index("osm_id").geometry.centroid
    matched = capacity["osm_id"].notna()
    capacity.loc[matched, "geometry"] = centroids.reindex(capacity.loc[matched, "osm_id"]).values

    covered = {}
    for osm_id, kv in zip(capacity.loc[matched, "osm_id"], capacity.loc[matched, "voltage_kv"]):
        covered.setdefault(osm_id, []).append(kv)
    keep = [not any(abs(kv - c) <= 1.0 for c in covered.get(o, []))
            if np.isfinite(kv) else o not in covered
            for o, kv in zip(osm_nodes["osm_id"], osm_nodes["voltage_kv"].astype(float))]
    out = pd.concat([capacity[list(NODE_COLUMNS)], osm_nodes[keep][list(NODE_COLUMNS)]],
                    ignore_index=True)
    return gpd.GeoDataFrame(out, geometry="geometry", crs=osm_nodes.crs)


# ------------------------------------------------------------------ Portugal

def _eredes_api(sources=None):
    sources = sources or load_grid_sources()
    return sources["PT"]["eredes"]


def _eredes_export(dataset, *, cache_dir=None, where=None, sources=None, refresh=False,
                   tag=None):
    """All records of an E-REDES Opendatasoft dataset (JSON export), cached by month."""
    import requests

    api = _eredes_api(sources)
    cache = None
    if cache_dir is not None:
        stamp = dt.date.today().strftime("%Y-%m")
        cache = Path(cache_dir) / f"eredes_{dataset}_{tag or 'all'}_{stamp}.json"
        if cache.exists() and not refresh:
            return json.loads(cache.read_text(encoding="utf-8"))
    params = {"where": where} if where else {}
    response = requests.get(f"{api['service']}/{dataset}/exports/json", params=params,
                            timeout=300)
    response.raise_for_status()
    records = response.json()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(records), encoding="utf-8")
    return records


def _eredes_number(value):
    """E-REDES writes "-" where a substation has no such voltage."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _quarter(text):
    """``"3T2026"`` -> ``"2026-Q3"``; a year stays a year."""
    match = re.fullmatch(r"\s*(\d)T(\d{4})\s*", str(text or ""))
    return f"{match.group(2)}-Q{match.group(1)}" if match else (str(text) if text else None)


def portuguese_municipalities(*, crs="EPSG:3763", cache_dir=None, sources=None):
    """Portugal's municipalities (concelhos) as E-REDES publishes them, with ``municipality``."""
    records = _eredes_export(_eredes_api(sources)["municipalities"], cache_dir=cache_dir,
                             sources=sources)
    shapes, names, codes, districts = [], [], [], []
    for record in records:
        shape = record.get("geo_shape") or {}
        geometry = shape.get("geometry", shape)
        if not geometry:
            continue
        shapes.append(shapely.geometry.shape(geometry))
        names.append(record.get("con_name"))
        codes.append(record.get("con_code"))
        districts.append(record.get("dis_name"))
    return gpd.GeoDataFrame({"municipality_code": codes, "municipality": names,
                             "district": districts}, geometry=shapes, crs=4326).to_crs(crs)


def eredes_substation_load(records):
    """
    E-REDES's load of each HV/MV substation (``carga-na-subestacao``), by
    installation code: of the latest year, the worse of winter and summer -
    the firm room left for load (``disponibilidade``, the guaranteed power
    less the natural load, MVA) as ``demand_available_mw``, the natural load
    as ``demand_occupied_mw`` - the installed transformation as
    ``rating_mva``, and the medium voltages (``mv_kv``) of its transformers
    (``"60/30/15"`` -> 30, 15).
    """
    if not records:
        return {}
    year = max(str(r.get("ano")) for r in records)
    out = {}
    for record in records:
        if str(record.get("ano")) != year:
            continue
        code = record.get("codigo_da_instalacao")
        entry = out.setdefault(code, {"demand_available_mw": np.inf, "demand_occupied_mw": 0.0,
                                      "rating_mva": 0.0, "mv_kv": set(), "demand_date": year})
        entry["demand_available_mw"] = min(entry["demand_available_mw"],
                                           _eredes_number(record.get("disponibilidade")))
        entry["demand_occupied_mw"] = max(entry["demand_occupied_mw"],
                                          _eredes_number(record.get("carga_natural")))
        entry["rating_mva"] = max(entry["rating_mva"],
                                  _eredes_number(record.get("potencia_instalada")))
        kvs = [float(v) for v in str(record.get("tensao") or "").split("/")[1:]
               if re.fullmatch(r"\d+(?:\.\d+)?", v)]
        entry["mv_kv"].update(v for v in kvs if v <= HV_MIN_KV)
    for entry in out.values():
        entry["mv_kv"] = tuple(sorted(entry["mv_kv"], reverse=True))
        if not np.isfinite(entry["demand_available_mw"]):
            entry["demand_available_mw"] = np.nan
    return out


def eredes_capacity_nodes(records, substations, municipalities, *, search_m=5000.0,
                          min_name_similarity=0.75, load=None):
    """
    E-REDES's reception capacity (``capacidade-rececao-rnd``) as grid nodes.

    The dataset gives no coordinates, only each substation's name and
    municipality, so it is placed on the OSM substation (primary or
    transmission) of the most similar name within ``search_m`` of its
    municipality; a substation without one at ``min_name_similarity`` is
    left out, and listed in the report. One node per voltage it publishes:
    the 30, 15 and 10 kV busbars and the HV side, each with its room in
    MVA taken as MW (unit power factor) - the latest quarter's, the yearly
    report's (RARI) where the quarter is blank.

    ``load`` (``eredes_substation_load``) gives the substation's room for
    load, on each of its MV busbars: it is the transformers', shared by the
    busbars, not one per busbar. A medium voltage the load names but the
    capacity does not ("-") gets a node of its own, its generation room
    unknown.

    Returns ``(nodes, report)``.
    """
    candidates = substations[substations["kind"].isin(["primary_substation",
                                                       "transmission_substation"])]
    candidates = candidates.to_crs(municipalities.crs).reset_index(drop=True)
    by_name = {normalise_name(n): g for n, g in zip(municipalities["municipality"],
                                                    municipalities.geometry)}
    rows, report = [], []
    for record in records:
        name, town = record.get("instalacao"), record.get("concelho")
        zone = by_name.get(normalise_name(town))
        entry = {"code": record.get("codigo"), "name": name, "municipality": town,
                 "kind": record.get("tipo_de_instalacao"), "matched": False, "osm_id": None,
                 "osm_name": None, "name_similarity": np.nan}
        best = None
        if zone is not None and len(candidates):
            near = candidates[candidates.intersects(zone.buffer(search_m))]
            scored = [(name_similarity(name, other), j) for j, other in
                      zip(near.index, near["name"])]
            scored = [item for item in scored if item[0] >= min_name_similarity]
            if scored:
                best = max(scored)
        if best is None:
            report.append(entry)
            continue
        similarity, j = best
        osm = candidates.loc[j]
        entry.update(matched=True, osm_id=osm["osm_id"], osm_name=osm["name"],
                     name_similarity=similarity)
        report.append(entry)

        def pick(field):
            # The latest quarter's; the yearly report's where the quarter is
            # blank - not where it says "-", no such busbar.
            quarter = record.get(f"{field}_ultimo_trimestre")
            if quarter is None or str(quarter).strip() == "":
                return _eredes_number(record.get(f"{field}_rari"))
            return _eredes_number(quarter)

        date = _quarter(record.get("data_ultimo_trimestre") or record.get("data_rari"))
        connected = pick("potencia_de_ligacao_ligado_mva")
        pending = np.nansum([pick("potencia_de_ligacao_comprometido_mva"),
                             pick("potencia_de_ligacao_em_confirmacao_mva")])
        voltages = (("capacidade_de_recepcao_mt_30kv_mva", 30.0),
                    ("capacidade_de_recepcao_mt_15kv_mva", 15.0),
                    ("capacidade_de_recepcao_mt_10kv_mva", 10.0),
                    ("capacidade_de_recepcao_at_mva", 60.0))
        demand = (load or {}).get(record.get("codigo"))
        rooms = {kv: pick(field) for field, kv in voltages}
        rooms = {kv: room for kv, room in rooms.items() if np.isfinite(room)}
        for kv in (demand["mv_kv"] if demand else ()):
            rooms.setdefault(kv, np.nan)
        for kv, room in rooms.items():
            node = dict.fromkeys(NODE_COLUMNS)
            node.update(
                node_id=f"EREDES:{record.get('codigo')}@{kv:g}", kind="primary_substation",
                voltage_kv=kv, voltage_level=voltage_level(kv), name=name,
                operator="E-REDES", available_mw=room, occupied_mw=connected,
                admitted_pending_mw=pending,
                zero_node=bool(room <= 0) if np.isfinite(room) else None, dso_code="E-REDES",
                dso_id=record.get("codigo"), municipality=town,
                capacity_source="e-redes:capacidade-rececao-rnd" if np.isfinite(room) else None,
                capacity_date=date if np.isfinite(room) else None,
                osm_id=osm["osm_id"], match_distance_m=0.0, match_score=similarity,
                geometry=osm.geometry.centroid)
            if demand and kv <= HV_MIN_KV:
                node.update(demand_available_mw=demand["demand_available_mw"],
                            demand_occupied_mw=demand["demand_occupied_mw"],
                            demand_zero_node=bool(demand["demand_available_mw"] <= 0),
                            rating_mva=demand["rating_mva"],
                            demand_source="e-redes:carga-na-subestacao",
                            demand_date=demand["demand_date"])
            rows.append(node)
    nodes = gpd.GeoDataFrame(rows, columns=list(NODE_COLUMNS), crs=municipalities.crs) \
        if rows else _empty_nodes(municipalities.crs)
    for column in _NUMERIC_NODE_COLUMNS:
        nodes[column] = pd.to_numeric(nodes[column], errors="coerce")
    return nodes, pd.DataFrame(report)


def eredes_secondary_nodes(area, *, crs="EPSG:3763", buffer_m=0.0, cache_dir=None,
                           sources=None):
    """
    E-REDES's MV/LV transformer stations (``postos-transformacao-distribuicao``)
    within ``buffer_m`` of ``area`` (in ``crs``): secondary-substation nodes;
    OSM maps few of them. No room is published for them, but what is
    connected is: the transformer's ``rating_mva``, its use as a band of its
    rating (``utilisation``, ``"20%-39%"``), the load contracted below it
    (``contracted_mw``, kVA taken as kW), the generation connected
    (``generation_mw``) and the customers (``n_customers``, ``"<20"`` where
    E-REDES withholds the count). "N/D" is unknown.
    """
    zone = gpd.GeoSeries([area.buffer(buffer_m) if buffer_m else area], crs=crs).to_crs(4326)
    x0, y0, x1, y1 = zone.total_bounds
    where = f"in_bbox(coordenadas_geo, {y0}, {x0}, {y1}, {x1})"
    tag = _hash_tag(where)
    records = _eredes_export(_eredes_api(sources)["transformer_stations"], cache_dir=cache_dir,
                             where=where, sources=sources, tag=tag)
    rows = []
    for record in records:
        point = record.get("coordenadas_geo") or {}
        if "lon" not in point:
            continue
        node = dict.fromkeys(NODE_COLUMNS)
        node.update({column: np.nan for column in _NUMERIC_NODE_COLUMNS})
        node.update(node_id=f"EREDES:{record.get('cod_instalacao')}",
                    kind="secondary_substation", voltage_kv=np.nan, voltage_level="MV/LV",
                    name=record.get("cod_instalacao"), operator="E-REDES",
                    municipality=record.get("con_name"),
                    rating_mva=_eredes_number(record.get("potencia_transformacao_kva")) / 1000.0,
                    utilisation=record.get("nivel_utilizacao"),
                    contracted_mw=_eredes_number(record.get("potencia_contratada")) / 1000.0,
                    generation_mw=_eredes_number(record.get("potencia_geracao")) / 1000.0,
                    n_customers=record.get("num_clientes"),
                    capacity_source="e-redes:postos-transformacao-distribuicao",
                    geometry=shapely.Point(point["lon"], point["lat"]))
        rows.append(node)
    if not rows:
        return _empty_nodes(crs)
    nodes = gpd.GeoDataFrame(rows, columns=list(NODE_COLUMNS), crs=4326).to_crs(crs)
    return nodes[nodes.intersects(zone.to_crs(crs).iloc[0])].reset_index(drop=True)


def _hash_tag(text):
    import hashlib
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def portuguese_region(area, municipalities, sources=None):
    """
    The region whose grid a Portuguese ``area`` (a polygon in the
    municipalities' CRS) is clipped from: Alto Alentejo (``"ALT"``, the
    district of Portalegre) for the pilot, else the district the area is in,
    as ``"PT-<district>"``. Returns ``(key, name, district municipalities)``.
    """
    pilot = region_definition("ALT", sources)
    inside = municipalities[municipalities.intersects(area.representative_point())]
    district = inside["district"].iloc[0] if len(inside) else pilot["district"]
    if normalise_name(district) == normalise_name(pilot["district"]):
        key, name, district = "ALT", pilot["name"], pilot["district"]
    else:
        key, name = f"PT-{normalise_name(district).replace(' ', '_')}", district
    towns = municipalities[municipalities["district"].map(normalise_name)
                           == normalise_name(district)]
    return key, name, towns.reset_index(drop=True)


def load_portuguese_grid(area, *, crs="EPSG:3763", osm_dir, cache_dir=None, buffer_m=15_000.0,
                         min_mv_km_per_km2=0.5, sources=None, update_osm=False):
    """
    The grid around ``area`` (a polygon in ``crs``) in mainland Portugal:
    OSM's topology (the Geofabrik extract ``europe/portugal``), E-REDES's
    reception capacity placed on OSM's substations by name and municipality
    (``eredes_capacity_nodes``), E-REDES's MV/LV transformer stations as the
    secondary substations, and OSM's coverage per municipality.
    """
    sources = sources or load_grid_sources()
    power = load_subregion_power(osm_subregion(pilot="ALT", sources=sources), osm_dir,
                                 crs_out=crs, update=update_osm)
    power = clip_to_area(power, area, buffer_m)
    osm_nodes, lines, substations, solar = osm_grid_layers(power)
    municipalities = portuguese_municipalities(crs=crs, cache_dir=cache_dir, sources=sources)
    near = clip_to_area(municipalities, area, buffer_m)
    records = _eredes_export(_eredes_api(sources)["capacity"], cache_dir=cache_dir,
                             sources=sources)
    load = {}
    try:
        load = eredes_substation_load(_eredes_export(
            _eredes_api(sources)["substation_load"], cache_dir=cache_dir, sources=sources))
    except Exception as exc:  # network: the generation side still counts
        import warnings
        warnings.warn(f"E-REDES substation load skipped: {exc}")
    capacity, report = eredes_capacity_nodes(records, substations, municipalities, load=load)
    capacity = clip_to_area(capacity, area, buffer_m)
    nodes = merge_nodes(osm_nodes, capacity, substations)
    secondary = eredes_secondary_nodes(area, crs=crs, buffer_m=buffer_m, cache_dir=cache_dir,
                                       sources=sources)
    if len(secondary):
        # E-REDES's transformer stations replace OSM's few.
        nodes = nodes[nodes["kind"] != "secondary_substation"]
        nodes = gpd.GeoDataFrame(pd.concat([nodes, secondary[list(NODE_COLUMNS)]],
                                           ignore_index=True), geometry="geometry", crs=crs)
    quality = osm_quality(osm_nodes, lines, near, min_mv_km_per_km2=min_mv_km_per_km2) \
        if len(near) else None
    extract = power["osm_extract_date"].iloc[0] if "osm_extract_date" in power and len(power) \
        else None
    year = next(iter(load.values()))["demand_date"] if load else None
    labels = [f"E-REDES capacidade-rececao-rnd ({_quarter(records[0].get('data_ultimo_trimestre'))}"
              f", CC BY 4.0), placed on OSM substations by name" if records else "E-REDES: none",
              f"E-REDES carga-na-subestacao ({year}): firm room for load per HV/MV substation"
              if load else "E-REDES substation load: none",
              f"E-REDES postos-transformacao-distribuicao: {len(secondary)} in the area and "
              f"{buffer_m / 1000:g} km around, with rating, use, contracted load and "
              f"generation"]
    nodes = nodes.sort_values(["kind", "node_id"]).reset_index(drop=True)
    return GridData(nodes=nodes, lines=lines.reset_index(drop=True), substations=substations,
                    solar=solar, quality=quality, match_report=report,
                    osm_extract_date=extract, sources=labels)


# ------------------------------------------------------------------ Italy

#: e-distribuzione's HV/MV sections with reverse power flow, by year
#: (``helpers/extract_reverse_flow.py``).
REVERSE_FLOW_PATH = Path(__file__).resolve().parent / "data" / "grid" / "it_reverse_flow_{year}.csv"

#: Italian province codes of FVG.
FVG_PROVINCES = ("GO", "PN", "TS", "UD")


def italian_reverse_flow(year=2025, *, provinces=None):
    """
    e-distribuzione's primary substations where power flowed back up to the
    HV grid in ``year``, one row per substation: ``substation``,
    ``province``, ``reverse_flow_1pct`` (some HV/MV section did so at least
    1 % of the hours) and ``reverse_flow_5pct`` (at least 5 %), and how many
    of its sections did.
    """
    table = pd.read_csv(str(REVERSE_FLOW_PATH).format(year=year))
    if provinces is not None:
        table = table[table["province"].isin(provinces)]
    return (table.groupby(["province", "substation"], as_index=False)
            .agg(reverse_flow_1pct=("reverse_flow_1pct", "any"),
                 reverse_flow_5pct=("reverse_flow_5pct", "any"),
                 sections=("section", "count")))


def match_reverse_flow(nodes, reverse_flow, *, min_similarity=0.85):
    """
    ``nodes`` with ``reverse_flow_1pct`` / ``reverse_flow_5pct``: True on
    every node (voltage) of a primary substation whose OSM name matches a
    listed one, False on the other primary substations (not listed: under
    1 %), NaN on the rest - the transmission substations are not the
    distributor's. Of equally similar names the identical one wins.
    Returns ``(nodes, report)``, the report listing every listed substation
    and the node it was matched to, if any.
    """
    nodes = nodes.copy()
    primary = nodes["kind"].eq("primary_substation") if "kind" in nodes \
        else pd.Series(False, index=nodes.index)
    for column in ("reverse_flow_1pct", "reverse_flow_5pct"):
        nodes[column] = pd.array([pd.NA] * len(nodes), dtype="boolean")
        nodes.loc[primary, column] = False
    names = nodes["name"].where(primary)
    rows = []
    for item in reverse_flow.itertuples():
        target = normalise_name(item.substation)
        scores = names.dropna().map(lambda name: name_similarity(name, item.substation)
                                    + 0.01 * (normalise_name(name) == target))
        best = scores.idxmax() if len(scores) else None
        score = min(float(scores.max()), 1.0) if len(scores) else 0.0
        matched = best is not None and score >= min_similarity
        if matched:
            same = (nodes["osm_id"] == nodes.at[best, "osm_id"]) & primary \
                if nodes.at[best, "osm_id"] is not None else nodes.index == best
            nodes.loc[same, "reverse_flow_1pct"] = bool(item.reverse_flow_1pct)
            nodes.loc[same, "reverse_flow_5pct"] = bool(item.reverse_flow_5pct)
        rows.append({"substation": item.substation, "province": item.province,
                     "reverse_flow_5pct": item.reverse_flow_5pct,
                     "node_id": nodes.at[best, "node_id"] if matched else None,
                     "osm_name": nodes.at[best, "name"] if matched else None,
                     "score": round(score, 3), "matched": matched})
    return nodes, pd.DataFrame(rows)


def load_fvg_grid(area, *, crs="EPSG:6708", osm_dir, cache_dir=None, buffer_m=15_000.0,
                  reverse_flow_year=2025, assume_mv_kv=20.0, min_mv_km_per_km2=0.5,
                  sources=None, update_osm=False):
    """
    The grid around ``area`` (a polygon in ``crs``) in Friuli-Venezia
    Giulia. No access capacity is published per node (``available_mw`` NaN),
    so instead:

    * OSM's topology (Geofabrik ``europe/italy/nord-est``), with an MV
      busbar at ``assume_mv_kv`` (e-distribuzione's 20 kV) on the primary
      substations OSM tags with their high voltage only;
    * e-distribuzione's reverse power flow of ``reverse_flow_year`` on the
      primary substations matched by name (``italian_reverse_flow``,
      ``match_reverse_flow``): where generation already exceeds the load;
    * each node's ``cp_area``, the GSE area of influence of the primary
      substation it stands in (``fvg_data.fvg_substation_areas``).

    The municipalities with connection problems are a property of the
    parcel, not of the node (``fvg_data.fvg_critical_municipalities``).
    """
    from . import fvg_data

    sources = sources or load_grid_sources()
    power = load_subregion_power(osm_subregion(pilot="FVG", sources=sources), osm_dir,
                                 crs_out=crs, update=update_osm)
    power = clip_to_area(power, area, buffer_m)
    osm_nodes, lines, substations, solar = osm_grid_layers(power, assume_mv_kv=assume_mv_kv)
    nodes, report = match_reverse_flow(osm_nodes, italian_reverse_flow(
        reverse_flow_year, provinces=FVG_PROVINCES))

    areas = fvg_data.fvg_substation_areas(gpd.GeoSeries([area], crs=crs), buffer_m=buffer_m,
                                          cache_dir=cache_dir)
    nodes["cp_area"] = None
    if len(areas) and len(nodes):
        joined = gpd.sjoin(nodes[["geometry"]], areas.to_crs(nodes.crs)[["cp_area", "geometry"]],
                           how="left", predicate="within")
        joined = joined[~joined.index.duplicated()]
        nodes["cp_area"] = joined["cp_area"].reindex(nodes.index).to_numpy()

    municipalities = fvg_data.fvg_critical_municipalities(cache_dir=cache_dir).to_crs(crs)
    near = clip_to_area(municipalities.rename(columns={"municipality": "municipality_code"}),
                        area, buffer_m)
    quality = osm_quality(osm_nodes, lines, near, min_mv_km_per_km2=min_mv_km_per_km2) \
        if len(near) and len(osm_nodes) else None
    extract = power["osm_extract_date"].iloc[0] if "osm_extract_date" in power and len(power) \
        else None
    matched = int(report["matched"].sum()) if len(report) else 0
    labels = [f"e-distribuzione, reverse power flow {reverse_flow_year} (list of 28/02/"
              f"{reverse_flow_year + 1}): {matched} of {len(report)} FVG substations matched "
              f"to OSM by name",
              "GSE areas of influence of the primary substations (IRDAT FVG, "
              "CER:AREECONVENZIONALI_CP)",
              f"MV busbar assumed at {assume_mv_kv:g} kV on the primary substations OSM "
              f"tags with HV only",
              "No access capacity is published per node in Italy: available_mw is unknown"]
    nodes = nodes.sort_values(["kind", "node_id"]).reset_index(drop=True)
    return GridData(nodes=nodes, lines=lines.reset_index(drop=True), substations=substations,
                    solar=solar, quality=quality, match_report=report,
                    osm_extract_date=extract, sources=labels)


# ------------------------------------------------------------------ Crete

def read_node_capacity_csv(path, *, crs, operator, lon="lon", lat="lat", source_crs=4326):
    """
    Access capacity per substation from a plain table (CSV or XLSX) with
    ``name``, ``voltage_kv``, ``available_mw`` and coordinates (``lon`` /
    ``lat`` in ``source_crs``), optionally ``occupied_mw``,
    ``demand_available_mw``, ``demand_occupied_mw`` and ``capacity_date``:
    the nodes (``NODE_COLUMNS``) of ``operator``, in
    ``crs``, ready for ``match_capacity_to_osm``. For the margins a
    distributor gives as an export (HEDNO's in Crete).
    """
    path = str(path)
    table = (pd.read_excel(path, dtype=str) if path.lower().endswith((".xlsx", ".xls")) else
             pd.read_csv(path, sep=None, engine="python", dtype=str, encoding="utf-8-sig",
                         keep_default_na=False))
    table.columns = [str(c).strip().lower() for c in table.columns]
    missing = [c for c in ("name", "voltage_kv", "available_mw", lon, lat) if c not in table]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    kv = _number(table["voltage_kv"]).values
    names = table["name"].astype(str).str.strip()
    nan = np.full(len(table), np.nan)
    nodes = pd.DataFrame({c: [None] * len(table) for c in NODE_COLUMNS if c != "geometry"})
    nodes = nodes.assign(
        node_id=[_capacity_node_id(operator, n, n, v) for n, v in zip(names, kv)],
        kind="primary_substation", voltage_kv=kv, voltage_level=[voltage_level(v) for v in kv],
        name=names.values, operator=operator,
        available_mw=_number(table["available_mw"]).values,
        occupied_mw=_number(table["occupied_mw"]).values if "occupied_mw" in table else nan,
        admitted_pending_mw=nan, occupied_positions=nan, free_positions=nan,
        dso_code=operator, dso_id=names.values, capacity_source=os.path.basename(str(path)),
        capacity_date=(table["capacity_date"].astype(str).values if "capacity_date" in table
                       else _file_date(os.path.basename(str(path)))),
        coord_suspect=False, match_distance_m=nan, match_score=nan)
    for column in ("demand_available_mw", "demand_occupied_mw"):
        nodes[column] = _number(table[column]).values if column in table else nan
    if "demand_available_mw" in table:
        nodes["demand_source"] = nodes["capacity_source"]
        nodes["demand_date"] = nodes["capacity_date"]
    for column in _NUMERIC_NODE_COLUMNS:
        nodes[column] = pd.to_numeric(nodes[column], errors="coerce")
    geometry = gpd.points_from_xy(_number(table[lon]), _number(table[lat]), crs=source_crs)
    return gpd.GeoDataFrame(nodes, geometry=geometry).to_crs(crs)


def partner_hv_lines(partner_lines, osm_lines, *, tolerance_m=300.0, min_shared=0.5):
    """
    The partner's transmission lines OSM lacks: those with less than
    ``min_shared`` of their length within ``tolerance_m`` of an OSM HV line,
    as ``LINE_COLUMNS`` rows (``line_id`` ``partner:<n>``, voltage unknown).
    Returns ``(lines, shared)``, ``shared`` the share of each partner line OSM
    has.
    """
    crs = osm_lines.crs if osm_lines is not None and osm_lines.crs else partner_lines.crs
    partner = partner_lines.to_crs(crs).reset_index(drop=True)
    hv = osm_lines[osm_lines["voltage_level"] == "HV"] if len(osm_lines) else osm_lines
    corridor = hv.geometry.buffer(tolerance_m).union_all() if len(hv) else None
    length = partner.geometry.length.to_numpy()
    shared = (partner.geometry.intersection(corridor).length.to_numpy() / np.maximum(length, 1)
              if corridor is not None else np.zeros(len(partner)))
    keep = shared < min_shared
    rows = partner[keep]
    lines = gpd.GeoDataFrame({
        "line_id": [f"partner:{i}" for i in rows.index], "power": "line",
        "voltage_kv": np.nan, "voltages": None, "voltage_level": "HV", "location": None,
        "circuits": None, "cables": None,
        "name": rows["NAME"].to_numpy() if "NAME" in rows else None,
        "operator": None, "length_m": rows.geometry.length.to_numpy(),
    }, geometry=rows.geometry.to_numpy(), crs=crs)
    return lines, pd.Series(shared, index=partner.index)


def load_crete_grid(area, *, crs="EPSG:2100", osm_dir, cache_dir=None, buffer_m=15_000.0,
                    partner_lines=None, capacity_csv=None, quality_areas=None,
                    assume_mv_kv=20.0, min_mv_km_per_km2=0.5, sources=None, update_osm=False):
    """
    The grid around ``area`` (a polygon in ``crs``) in Crete:

    * OSM's topology (Geofabrik ``europe/greece``), with an MV busbar at
      ``assume_mv_kv`` (HEDNO's 20 kV) on the HV/MV substations OSM tags with
      their high voltage only;
    * the partner's transmission lines (``partner_lines``, from
      ``crete_data.partner_layer(..., "hv_lines")``) where OSM lacks them;
    * HEDNO's margins for renewables per substation, when an export of them
      is given (``capacity_csv``, read by ``read_node_capacity_csv``) and
      matched to OSM's substations. They are not read from HEDNO's WebAPE
      viewer: that needs HEDNO's leave (plan §14.2). Without them
      ``available_mw`` is unknown.

    ``quality_areas`` (municipal units, with ``municipality_code``) get OSM's
    coverage (``osm_quality``).
    """
    sources = sources or load_grid_sources()
    power = load_subregion_power(osm_subregion(pilot="CRE", sources=sources), osm_dir,
                                 crs_out=crs, update=update_osm)
    power = clip_to_area(power, area, buffer_m)
    osm_nodes, lines, substations, solar = osm_grid_layers(power, assume_mv_kv=assume_mv_kv)
    labels = [f"MV busbar assumed at {assume_mv_kv:g} kV on the HV/MV substations OSM tags "
              f"with HV only"]

    if partner_lines is not None and len(partner_lines):
        near = clip_to_area(partner_lines.to_crs(crs), area, buffer_m)
        added, shared = partner_hv_lines(near, lines) if len(near) else (None, [])
        if added is not None and len(added):
            lines = gpd.GeoDataFrame(pd.concat([lines, added], ignore_index=True),
                                     geometry="geometry", crs=crs)
        labels.append(f"Partner transmission lines (ΠΠΧΣΑΑ Κρήτης): {len(near)} in the area "
                      f"and {buffer_m / 1000:g} km around, "
                      f"{0 if added is None else len(added)} not in OSM")

    report = None
    nodes = osm_nodes
    if capacity_csv:
        capacity = clip_to_area(read_node_capacity_csv(capacity_csv, crs=crs, operator="HEDNO"),
                                area, buffer_m)
        if len(capacity) and substations is not None and len(substations):
            capacity, report = match_capacity_to_osm(capacity, substations)
        nodes = merge_nodes(osm_nodes, capacity, substations)
        labels.append(f"HEDNO margins for renewables: {os.path.basename(str(capacity_csv))}")
    else:
        labels.append("No HEDNO margins (WebAPE needs HEDNO's leave): available_mw is unknown")

    quality = None
    if quality_areas is not None and len(quality_areas) and len(osm_nodes):
        near_areas = clip_to_area(quality_areas.to_crs(crs), area, buffer_m)
        quality = osm_quality(osm_nodes, lines, near_areas, min_mv_km_per_km2=min_mv_km_per_km2)
    extract = power["osm_extract_date"].iloc[0] if "osm_extract_date" in power and len(power) \
        else None
    nodes = nodes.sort_values(["kind", "node_id"]).reset_index(drop=True)
    return GridData(nodes=nodes, lines=lines.reset_index(drop=True), substations=substations,
                    solar=solar, quality=quality, match_report=report,
                    osm_extract_date=extract, sources=labels)


# ------------------------------------------------------------------ assembly

@dataclass
class GridData:
    """The grid around a site, as ``build_grid_data`` assembles it."""
    nodes: gpd.GeoDataFrame
    lines: gpd.GeoDataFrame
    substations: gpd.GeoDataFrame = None
    solar: gpd.GeoDataFrame = None
    quality: pd.DataFrame = None
    match_report: pd.DataFrame = None
    osm_extract_date: str = None
    sources: list = field(default_factory=list)
    # The roads the connection lines follow (grid_routes.load_osm_roads).
    roads: gpd.GeoDataFrame = None

    def summary(self):
        nodes = self.nodes
        with_capacity = nodes["available_mw"].notna()
        return {
            "nodes": len(nodes),
            "nodes with capacity": int(with_capacity.sum()),
            "nodes with demand capacity": int(nodes["demand_available_mw"].notna().sum())
            if "demand_available_mw" in nodes else 0,
            "substations matched to OSM": int(self.match_report["matched"].sum())
            if self.match_report is not None and len(self.match_report) else 0,
            "lines km": round(float(self.lines.geometry.length.sum()) / 1000.0, 1),
        }


def build_grid_data(area, *, crs, power=None, capacity=None, buffer_m=15_000.0,
                    quality_areas=None, max_match_distance_m=1000.0, min_mv_km_per_km2=0.5,
                    sources=()):
    """
    The grid within ``buffer_m`` of ``area`` (a polygon in ``crs``): OSM's
    nodes and lines from ``power`` (``load_subregion_power``), the
    ``capacity`` nodes (``read_capacity_csv``, ``fetch_cnmc_capacity``,
    ``combine_capacity``) matched to OSM's substations, and OSM's quality in
    each of ``quality_areas`` (``osm_quality``).

    The buffer is wide enough for the medium-voltage connections of phase F3b
    (15 km): a parcel may connect to a substation of the next municipality.
    """
    empty_lines = gpd.GeoDataFrame({c: [] for c in LINE_COLUMNS if c != "geometry"},
                                   geometry=[], crs=crs)
    if power is not None and len(power):
        power = clip_to_area(power.to_crs(crs), area, buffer_m)
        osm_nodes, lines, substations, solar = osm_grid_layers(power)
        extract = power["osm_extract_date"].iloc[0] if "osm_extract_date" in power and \
            len(power) else None
    else:
        osm_nodes, lines, substations, solar, extract = _empty_nodes(crs), empty_lines, \
            None, None, None

    report = None
    if capacity is not None and len(capacity):
        capacity = clip_to_area(capacity[capacity.geometry.notna()].to_crs(crs), area, buffer_m)
        if substations is not None and len(substations):
            capacity, report = match_capacity_to_osm(capacity, substations,
                                                     max_distance_m=max_match_distance_m)
        nodes = merge_nodes(osm_nodes, capacity, substations if substations is not None
                            else gpd.GeoDataFrame({"osm_id": []}, geometry=[], crs=crs))
    else:
        nodes = osm_nodes

    quality = None
    if quality_areas is not None and len(quality_areas) and power is not None:
        quality = osm_quality(osm_nodes, lines, quality_areas.to_crs(crs),
                              min_mv_km_per_km2=min_mv_km_per_km2)
    nodes = nodes.sort_values(["kind", "node_id"]).reset_index(drop=True)
    return GridData(nodes=nodes, lines=lines.reset_index(drop=True), substations=substations,
                    solar=solar, quality=quality, match_report=report, osm_extract_date=extract,
                    sources=list(sources))


def _boolean_columns(frame):
    for column in BOOLEAN_NODE_COLUMNS:
        if column in frame:
            frame[column] = frame[column].astype(object).where(frame[column].notna(), None) \
                .astype("boolean")
    return frame


def write_grid_data(grid, out_dir):
    """
    Write ``grid`` under ``out_dir``: ``grid_nodes.gpkg``, ``grid_lines.gpkg``,
    ``osm_power.gpkg`` (substation footprints, lines and existing solar, with
    the extract's date), ``capacity_match_report.csv``, ``osm_quality.csv``
    (and ``osm_quality.gpkg``, with each area's polygon) and ``SOURCES.txt``
    with the sources and the OSM attribution.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nodes = _boolean_columns(grid.nodes.copy())
    nodes.to_file(out / "grid_nodes.gpkg", layer="grid_nodes", driver="GPKG")
    grid.lines.to_file(out / "grid_lines.gpkg", layer="grid_lines", driver="GPKG")
    osm = out / "osm_power.gpkg"
    if osm.exists():
        osm.unlink()
    for name, frame in (("substations", grid.substations), ("lines", grid.lines),
                        ("solar", grid.solar)):
        if frame is not None and len(frame):
            frame = frame.copy()
            frame["osm_extract_date"] = grid.osm_extract_date
            frame.to_file(osm, layer=name, driver="GPKG")
    if grid.match_report is not None:
        grid.match_report.to_csv(out / "capacity_match_report.csv", index=False)
    quality_gpkg = out / "osm_quality.gpkg"
    if quality_gpkg.exists():
        quality_gpkg.unlink()
    if grid.quality is not None:
        quality = grid.quality
        if isinstance(quality, gpd.GeoDataFrame) and len(quality):
            quality.to_file(quality_gpkg, layer="osm_quality", driver="GPKG")
            quality = pd.DataFrame(quality.drop(columns=quality.geometry.name))
        quality.to_csv(out / "osm_quality.csv", index=False)
    lines = [f"Grid data written {dt.date.today().isoformat()}", "",
             f"Topology: OpenStreetMap, Geofabrik extract of {grid.osm_extract_date}. "
             f"Map data {OSM_ATTRIBUTION}.", ""]
    lines += ["Capacity (indicative, neither additive nor simultaneous):"]
    lines += [f"- {s}" for s in grid.sources] or ["- none"]
    (out / "SOURCES.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_grid_data(out_dir):
    """What ``write_grid_data`` wrote, as a ``GridData`` (without its sources)."""
    out = Path(out_dir)
    report = out / "capacity_match_report.csv"
    quality = out / "osm_quality.csv"
    nodes = _boolean_columns(gpd.read_file(out / "grid_nodes.gpkg"))
    for column in ("municipality_code", "dso_id", "capacity_date", "demand_date"):
        if column in nodes:
            nodes[column] = nodes[column].astype(object).where(nodes[column].notna(), None)
    osm = out / "osm_power.gpkg"
    layers = {}
    if osm.exists():
        import pyogrio
        names = {name for name, _ in pyogrio.list_layers(osm)}
        layers = {name: gpd.read_file(osm, layer=name) for name in ("substations", "solar")
                  if name in names}
    extract = None
    if "substations" in layers and "osm_extract_date" in layers["substations"] \
            and len(layers["substations"]):
        extract = layers["substations"]["osm_extract_date"].iloc[0]
    if (out / "osm_quality.gpkg").exists():
        quality = gpd.read_file(out / "osm_quality.gpkg")
        if "municipality_code" in quality:
            quality["municipality_code"] = quality["municipality_code"].astype(str)
    elif quality.exists():
        quality = pd.read_csv(quality, dtype={"municipality_code": str})
    else:
        quality = None
    return GridData(
        nodes=nodes,
        lines=gpd.read_file(out / "grid_lines.gpkg"),
        substations=layers.get("substations"),
        solar=layers.get("solar"),
        match_report=pd.read_csv(report) if report.exists() else None,
        quality=quality,
        osm_extract_date=extract,
    )


# ------------------------------------------------------------------ regions

#: The manifest of a regional grid: when and from what it was built.
REGION_MANIFEST = "REGION.json"


def region_definition(pilot, sources=None):
    """A region of ``grid_sources.yaml`` (``"CAT"``, ``"ALT"``, ``"FVG"``, ``"CRE"``)."""
    regions = (sources or load_grid_sources())["regions"]
    if pilot not in regions:
        raise KeyError(f"no grid region {pilot!r}; known: {sorted(regions)}")
    return regions[pilot]


def region_name(pilot, sources=None):
    """The name of a region of ``grid_sources.yaml``; the key itself for any other."""
    return (sources or load_grid_sources())["regions"].get(pilot, {}).get("name", pilot)


def region_for_subregion(subregion_slug, sources=None):
    """The region whose Geofabrik extract is ``subregion_slug``, or None."""
    for key, region in (sources or load_grid_sources())["regions"].items():
        if region.get("geofabrik") == subregion_slug:
            return key
    return None


def region_municipalities(pilot, *, crs, hypercadaster_dir=None, cache_dir=None, osm_dir=None,
                          crete_data_dir=None, sources=None):
    """
    The municipalities of a pilot's region (``municipality_code``,
    ``municipality``, geometry in ``crs``): Spain's by INE province (the
    census tracts of hypercadaster_ES), Portugal's by district (E-REDES),
    FVG's comuni (the regional WFS), Crete's municipalities (OSM). Their
    union is the region.
    """
    region = region_definition(pilot, sources)
    if region["country"] == "ES":
        return spanish_municipalities(hypercadaster_dir, crs=crs, provinces=region["provinces"])
    if region["country"] == "PT":
        towns = portuguese_municipalities(crs=crs, cache_dir=cache_dir, sources=sources)
        towns = towns[towns["district"].map(normalise_name) == normalise_name(region["district"])]
        return towns[["municipality_code", "municipality", "geometry"]].reset_index(drop=True)
    if region["country"] == "IT":
        from . import fvg_data
        towns = fvg_data.fvg_critical_municipalities(cache_dir=cache_dir).to_crs(crs)
        return gpd.GeoDataFrame({"municipality_code": towns["municipality"].to_numpy(),
                                 "municipality": towns["municipality"].to_numpy()},
                                geometry=towns.geometry.to_numpy(), crs=crs)
    if region["country"] == "GR":
        from . import crete_data
        units = crete_data.crete_boundaries(osm_dir, crete_data_dir)
        units = units[units["admin_level"] == 7].to_crs(crs)
        return gpd.GeoDataFrame({"municipality_code": units["name"].to_numpy(),
                                 "municipality": units["name"].to_numpy()},
                                geometry=units.geometry.to_numpy(), crs=crs)
    raise KeyError(f"no municipalities for the region {pilot!r}")


def region_area(municipalities):
    """The region as one polygon: its municipalities' union."""
    return shapely.union_all(shapely.make_valid(municipalities.geometry.values))


def region_grid_dir(grid_data_dir, pilot):
    """Where a region's grid is kept: ``{grid_data_dir}/regions/<pilot>``."""
    return Path(grid_data_dir) / "regions" / pilot


def regional_grid(pilot, build, *, grid_data_dir, inputs=None, refresh=False,
                  max_age_days=31, name=None):
    """
    A pilot's grid for its whole region, built once by ``build()`` (which
    returns the ``GridData`` of the region, its buffer included) and kept in
    ``region_grid_dir`` with a manifest (``REGION.json``: when it was built,
    from what ``inputs``, its sources). It is built again when ``refresh``,
    when it is older than ``max_age_days`` (the capacities are published
    monthly) or when ``inputs`` (any JSON-able description of what it was
    built from: the buffer, the capacity sources, a file given by hand)
    differ. Each run clips its surroundings from it (``clip_grid``).
    ``pilot`` is a region of ``grid_sources.yaml`` or any other key, then
    named ``name``.
    """
    out = region_grid_dir(grid_data_dir, pilot)
    manifest = out / REGION_MANIFEST
    inputs = json.loads(json.dumps(inputs or {}, default=str))
    reason = "none built yet"
    if manifest.exists() and not refresh:
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        age = (dt.date.today() - dt.date.fromisoformat(meta["built"])).days
        if meta.get("inputs") != inputs:
            reason = "built from other inputs"
        elif age > max_age_days:
            reason = f"{age} days old"
        else:
            grid = read_grid_data(out)
            grid.sources = list(meta.get("sources", []))
            grid.osm_extract_date = meta.get("osm_extract_date") or grid.osm_extract_date
            return grid
    elif refresh:
        reason = "refresh asked"
    name = name or region_name(pilot)
    sys.stderr.write(f"Building the grid of {name}, whole ({reason})...\n")
    grid = build()
    write_grid_data(grid, out)
    meta = {"pilot": pilot, "name": name, "built": dt.date.today().isoformat(),
            "inputs": inputs, "osm_extract_date": grid.osm_extract_date,
            "sources": list(grid.sources), "summary": grid.summary()}
    manifest.write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str),
                        encoding="utf-8")
    return grid


def clip_grid(grid, area, buffer_m=0.0, *, note=None):
    """
    The part of ``grid`` (a region's) within ``buffer_m`` of ``area`` (a
    polygon in the grid's CRS): its nodes, the lines, substations and solar
    plants touching that zone, the quality of the areas touching it, and the
    match report's rows of the substations kept (unmatched ones by name or
    municipality). The capacities are the region's: matched once for it.
    """
    crs = grid.nodes.crs
    zone = shapely.buffer(area, buffer_m) if buffer_m else area

    def clip(frame):
        if frame is None or not len(frame):
            return frame
        return clip_to_area(frame.to_crs(crs) if frame.crs != crs else frame,
                            zone).reset_index(drop=True)

    nodes = clip(grid.nodes)
    quality = grid.quality
    if isinstance(quality, gpd.GeoDataFrame) and len(quality):
        quality = clip(quality)
    report = grid.match_report
    if report is not None and len(report):
        keep = np.zeros(len(report), dtype=bool)
        if "osm_id" in report:
            keep |= report["osm_id"].isin(set(nodes["osm_id"].dropna())).to_numpy()
        if "node_id" in report:
            keep |= report["node_id"].isin(set(nodes["node_id"])).to_numpy()
        unmatched = ~report["matched"].astype(bool).to_numpy() if "matched" in report \
            else np.zeros(len(report), dtype=bool)
        names = {normalise_name(n) for n in nodes["name"].dropna()}
        towns = {normalise_name(n) for n in nodes["municipality"].dropna()}
        if isinstance(quality, pd.DataFrame) and quality is not None and "municipality" in quality:
            towns |= {normalise_name(n) for n in quality["municipality"].dropna()}
        for column, known in (("name", names), ("municipality", towns)):
            if column in report:
                keep |= unmatched & report[column].map(normalise_name).isin(known).to_numpy()
        report = report[keep].reset_index(drop=True)
    sources = list(grid.sources) + ([note] if note else [])
    return GridData(nodes=nodes.sort_values(["kind", "node_id"]).reset_index(drop=True),
                    lines=clip(grid.lines), substations=clip(grid.substations),
                    solar=clip(grid.solar), quality=quality, match_report=report,
                    osm_extract_date=grid.osm_extract_date, sources=sources)
