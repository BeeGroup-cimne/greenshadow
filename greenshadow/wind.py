# -*- coding: utf-8 -*-
"""
greenshadow.wind

Wind beside the PV: the Global Wind Atlas' indicators over each run, and a
reference turbine placed over its area, valued like a PV scenario and
reported apart from it - never part of a parcel's choice.

* **Indicators** (``GWA_LAYERS``): the Global Wind Atlas 3 (DTU and the
  World Bank, 250 m, CC BY 4.0), downloaded per country once into
  ``{wd}/global_wind_atlas/<ISO3>/`` (``download_gwa``): the mean wind
  speed at 10, 50, 100, 150 and 200 m; the mean power density at 50-200 m;
  the capacity factor of generic IEC class I, II and III turbines; the
  Weibull A and k at 100 and 150 m; the air density at 100 m. Each run
  keeps them cut to its area under ``wind/`` (``clip_gwa``), and every
  parcel gets them at its representative point (``sample_gwa``).
* **Turbines** (``place_turbines``): the catalogue's reference turbine
  (``Catalogue.wind``: 5.6 MW, rotor 160 m, hub 120 m) on a 50 m grid of
  candidate points over the eligible land - the parcels not excluded,
  ``setback_buildings_m`` from every building, slopes up to
  ``max_slope_deg``, a gross capacity factor of ``min_capacity_factor`` -
  taken best capacity factor first, each at least ``spacing_rotors``
  rotors from the others. Their sites are the area's,
  not one parcel's: a parcel holds the turbines that fall in it.
* **Energy and value** (``value_turbines``): the GWA capacity factor of
  the turbine's IEC class (by the mean speed at 100 m) less ``losses``;
  capex and opex per kW in their three variants, over the turbine's
  lifetime, at ``price_eur_mwh``.
"""

from __future__ import annotations

import dataclasses
import math
import pathlib

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

from .logging_utils import info, warning
from .visibility import point_xy

GWA_URL = "https://globalwindatlas.info/api/gis/country/{iso3}/{layer}"

#: (GWA layer, column).
GWA_LAYERS = (
    *((f"wind-speed/{h}", f"wind_speed_{h}m") for h in (10, 50, 100, 150, 200)),
    *((f"power-density/{h}", f"power_density_{h}m") for h in (50, 100, 150, 200)),
    ("capacity-factor_IEC1", "cf_iec1"),
    ("capacity-factor_IEC2", "cf_iec2"),
    ("capacity-factor_IEC3", "cf_iec3"),
    *((f"combined-Weibull-A/{h}", f"weibull_a_{h}m") for h in (100, 150)),
    *((f"combined-Weibull-k/{h}", f"weibull_k_{h}m") for h in (100, 150)),
    ("air-density/100", "air_density_100m"),
)

#: The GWA's grid; its Weibull layers come without a CRS.
GWA_CRS = "EPSG:4326"

#: ISO 3166 alpha-2 (the catalogue's country codes) to the GWA's alpha-3.
ISO3 = {"ES": "ESP", "PT": "PRT", "IT": "ITA", "GR": "GRC"}

#: Exclusions of the parcels that also keep a turbine out.
EXCLUDING_REASONS = ("archaeological_sites", "lakes", "transitional_waters", "greenhouse",
                     "buildings")


# ============================================================
# GLOBAL WIND ATLAS
# ============================================================

def download_gwa(country, cache_dir, *, layers=GWA_LAYERS, session=None, timeout=1800):
    """
    The GWA layers of ``country`` (``"ES"`` or ``"ESP"``), downloaded once
    into ``{cache_dir}/<ISO3>/``: ``{column: path}``. A layer the atlas
    does not serve is left out with a warning.
    """
    import requests

    iso3 = ISO3.get(country, country)
    folder = pathlib.Path(cache_dir) / iso3
    folder.mkdir(parents=True, exist_ok=True)
    session = session or requests.Session()
    paths = {}
    for layer, name in layers:
        path = folder / f"{name}.tif"
        if not path.exists():
            info(f"Downloading the Global Wind Atlas: {iso3} {layer}...")
            partial = path.with_suffix(".tif.part")
            try:
                with session.get(GWA_URL.format(iso3=iso3, layer=layer), stream=True,
                                 timeout=timeout) as response:
                    response.raise_for_status()
                    with open(partial, "wb") as fh:
                        for chunk in response.iter_content(chunk_size=1 << 20):
                            fh.write(chunk)
            except Exception as exc:
                warning(f"No GWA {layer} for {iso3}: {exc}")
                partial.unlink(missing_ok=True)
                continue
            partial.rename(path)
        paths[name] = path
    return paths


def clip_gwa(paths, area, crs, out_dir, *, buffer_m=5000.0):
    """
    The GWA layers cut to ``area`` (a shapely geometry in ``crs``) and
    ``buffer_m`` around, as ``{out_dir}/gwa_<column>.tif`` in the atlas' own
    grid: ``{column: path}``; the cuts already on disk are reused.
    """
    import rasterio
    from rasterio.windows import from_bounds

    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    zone = gpd.GeoSeries([shapely.buffer(area, buffer_m)], crs=crs)
    out = {}
    for name, path in paths.items():
        target = out_dir / f"gwa_{name}.tif"
        if not target.exists():
            with rasterio.open(path) as src:
                bounds = zone.to_crs(src.crs or GWA_CRS).total_bounds
                window = from_bounds(*bounds, transform=src.transform).round_offsets() \
                    .round_lengths()
                data = src.read(1, window=window, boundless=True,
                                fill_value=src.nodata if src.nodata is not None else np.nan)
                profile = src.profile | {
                    "crs": src.crs or GWA_CRS,
                    "width": data.shape[1], "height": data.shape[0], "driver": "GTiff",
                    "transform": src.window_transform(window), "compress": "deflate"}
                with rasterio.open(target, "w", **profile) as dst:
                    dst.write(data, 1)
        out[name] = target
    return out


def sample_gwa(paths, points, crs):
    """
    The GWA layers at ``points`` (an ``(n, 2)`` array in ``crs``), the cell
    each falls in: a frame, a column each; NaN off the layer or at its
    no-data.
    """
    import rasterio
    from rasterio.windows import Window

    points = np.asarray(points, dtype=float).reshape(-1, 2)
    out = {}
    for name, path in paths.items():
        values = np.full(len(points), np.nan)
        with rasterio.open(path) as src:
            if len(points):
                xy = gpd.GeoSeries(shapely.points(points), crs=crs).to_crs(src.crs or GWA_CRS)
                inverse = ~src.transform
                cols, rows = inverse * (xy.x.to_numpy(), xy.y.to_numpy())
                finite = np.isfinite(cols) & np.isfinite(rows)
                cols = np.where(finite, np.floor(np.nan_to_num(cols)), -1).astype(int)
                rows = np.where(finite, np.floor(np.nan_to_num(rows)), -1).astype(int)
                inside = (cols >= 0) & (rows >= 0) & (cols < src.width) & (rows < src.height)
                if inside.any():
                    c0, r0 = cols[inside].min(), rows[inside].min()
                    data = src.read(1, window=Window(c0, r0, cols[inside].max() - c0 + 1,
                                                     rows[inside].max() - r0 + 1)).astype(float)
                    if src.nodata is not None:
                        data[data == src.nodata] = np.nan
                    values[inside] = data[rows[inside] - r0, cols[inside] - c0]
        out[name] = values
    return pd.DataFrame(out)


# ============================================================
# TURBINES
# ============================================================

@dataclasses.dataclass
class Turbine:
    """The catalogue's reference turbine and its siting rules (``Catalogue.wind``)."""
    rated_kw: float
    rotor_m: float
    hub_m: float
    losses: float
    setback_buildings_m: float
    min_building_area_m2: float
    spacing_rotors: float
    max_slope_deg: float
    footprint_ha: float
    min_capacity_factor: float
    iec1_min_speed: float
    iec2_min_speed: float
    lifetime_years: int
    degradation_per_year: float

    @property
    def tip_m(self):
        return self.hub_m + self.rotor_m / 2.0

    @classmethod
    def from_catalogue(cls, catalogue, case="central"):
        wind = catalogue.wind
        if not wind:
            raise ValueError(f"catalogue {catalogue.version} has no wind section")
        values = {f.name: wind[f.name].pick(case) for f in dataclasses.fields(cls)}
        values["lifetime_years"] = int(values["lifetime_years"])
        return cls(**values)


def eligible_land(parcels, *, buildings=None, turbine):
    """
    Where a turbine may stand: the parcels not excluded for a reason that
    keeps it out (``EXCLUDING_REASONS``), less ``setback_buildings_m``
    around every building of at least ``min_building_area_m2``.
    """
    keep = parcels
    if "exclusion_reason" in parcels:
        keep = parcels[~parcels["exclusion_reason"].isin(EXCLUDING_REASONS)]
    land = shapely.union_all(keep.geometry.values)
    if buildings is not None and len(buildings):
        houses = buildings.to_crs(parcels.crs)
        houses = houses[houses.geometry.area >= turbine.min_building_area_m2]
        if len(houses):
            land = land.difference(shapely.union_all(
                shapely.buffer(houses.geometry.values, turbine.setback_buildings_m)))
    return land


def place_turbines(land, score, *, spacing_m, candidate_spacing_m=50.0, slope=None,
                   max_slope_deg=None, min_score=None):
    """
    Turbine sites over ``land`` (a shapely geometry): the ``candidate_spacing_m``
    grid's points inside it, on slopes up to ``max_slope_deg`` (``slope``:
    ``points -> degrees``) and scoring at least ``min_score``, taken best
    ``score`` (``points -> value``) first, each at least ``spacing_m`` from
    those taken. An ``(n, 2)`` array.
    """
    from .visibility import grid_points

    if land is None or land.is_empty:
        return np.zeros((0, 2))
    points = grid_points(land, candidate_spacing_m)
    if not len(points):
        return np.zeros((0, 2))
    if slope is not None and max_slope_deg is not None:
        points = points[np.nan_to_num(slope(points), nan=90.0) <= max_slope_deg]
    values = np.nan_to_num(np.asarray(score(points), dtype=float), nan=-np.inf)
    if min_score is not None:
        values[values < min_score] = -np.inf
    order = np.argsort(-values, kind="stable")
    order = order[np.isfinite(values[order])]
    cell = spacing_m
    taken, buckets = [], {}
    for i in order:
        x, y = points[i]
        cx, cy = int(math.floor(x / cell)), int(math.floor(y / cell))
        near = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((cx + dx, cy + dy), ()):
                    if (points[j, 0] - x) ** 2 + (points[j, 1] - y) ** 2 < spacing_m ** 2:
                        near = True
                        break
                if near:
                    break
            if near:
                break
        if not near:
            taken.append(i)
            buckets.setdefault((cx, cy), []).append(i)
    return points[taken]


def iec_class(speed_100m, turbine):
    """The IEC class (1, 2 or 3) of a site by its mean wind speed at 100 m."""
    speed = np.asarray(speed_100m, dtype=float)
    return np.where(speed >= turbine.iec1_min_speed, 1,
                    np.where(speed >= turbine.iec2_min_speed, 2, 3))


def capacity_factor(indicators, turbine):
    """``(iec_class, capacity_factor)``: each site's class and the GWA's gross CF for it."""
    classes = iec_class(indicators["wind_speed_100m"] if "wind_speed_100m" in indicators
                        else np.full(len(indicators), np.nan), turbine)
    cf = np.full(len(indicators), np.nan)
    for c in (1, 2, 3):
        if f"cf_iec{c}" in indicators:
            cf = np.where(classes == c, indicators[f"cf_iec{c}"].to_numpy(dtype=float), cf)
    return classes, cf


def hub_speed(indicators, hub_m):
    """The mean wind speed at ``hub_m``, linear between the GWA heights."""
    heights = [h for h in (10, 50, 100, 150, 200) if f"wind_speed_{h}m" in indicators]
    speeds = indicators[[f"wind_speed_{h}m" for h in heights]].to_numpy(dtype=float)
    return np.array([np.interp(hub_m, heights, row) if np.isfinite(row).all() else np.nan
                     for row in speeds])


def value_turbines(indicators, turbine, *, economics, catalogue, price_eur_mwh=None):
    """
    Each turbine's energy and value from its GWA ``indicators`` (a frame,
    a row per turbine): ``iec_class``, ``wind_speed_hub``,
    ``capacity_factor`` (the class's, gross), ``energy_mwh`` (net of
    ``losses``), ``capex_eur``, ``opex_eur_year``, ``npv_eur``, ``irr``,
    ``lcoe_eur_mwh`` and their ``_low`` / ``_high`` ends.
    """
    from .parcel_pv import project_cashflows

    out = pd.DataFrame(index=indicators.index)
    classes, cf = capacity_factor(indicators, turbine)
    out["iec_class"] = classes
    out["wind_speed_hub"] = hub_speed(indicators, turbine.hub_m)
    out["capacity_factor"] = cf
    life = dataclasses.replace(economics, lifetime_years=turbine.lifetime_years,
                               degradation_per_year=turbine.degradation_per_year)
    price = economics.electricity_price_eur_mwh if price_eur_mwh is None else price_eur_mwh
    out["price_eur_mwh"] = price
    rules = catalogue.wind
    for case, suffix in (("central", ""), ("low", "_low"), ("high", "_high")):
        losses = rules["losses"].pick(case)
        energy = turbine.rated_kw * cf * 8.76 * (1.0 - losses)
        capex = turbine.rated_kw * rules["capex_eur_kw"].pick(case)
        opex = turbine.rated_kw * rules["opex_eur_kw_year"].pick(case)
        flows = [project_cashflows(peak_kwp=turbine.rated_kw, energy_mwh=e, capex_eur=capex,
                                   opex_eur_year=opex, agri_delta_eur_year=0.0,
                                   economics=life, price_eur_mwh=price)
                 if np.isfinite(e) else None for e in energy]
        if case == "central":
            out["energy_mwh"] = energy
            out["capex_eur"] = capex
            out["opex_eur_year"] = opex
            out["irr"] = [f["irr"] if f else np.nan for f in flows]
        npv_end = {"central": "", "low": "_high", "high": "_low"}[case]
        out[f"npv_eur{npv_end}"] = [f["npv_eur"] if f else np.nan for f in flows]
        out[f"lcoe_eur_mwh{suffix}"] = [f["lcoe_eur_mwh"] if f else np.nan for f in flows]
        if case != "central":
            out[f"capex_eur{suffix}"] = capex
    return out


def wind_scenarios(parcels, *, id_column, gwa_paths, turbine, economics, catalogue,
                   buildings=None, slope=None, price_eur_mwh=None, candidate_spacing_m=50.0):
    """
    The wind of a run: ``(turbines, parcels_wind)``.

    * ``turbines``: a GeoDataFrame of the turbines placed over the parcels
      (``place_turbines``), with the parcel each stands in, the GWA
      indicators there and ``value_turbines``' columns.
    * ``parcels_wind``: a frame indexed by ``id_column`` with the GWA
      indicators at each parcel's representative point and the totals of
      its turbines (``n_turbines``, ``turbine_mw``, ``energy_mwh``,
      ``npv_eur``).
    """
    crs = parcels.crs
    rep = point_xy(shapely.point_on_surface(parcels.geometry.values))
    at_parcels = sample_gwa(gwa_paths, rep, crs)
    at_parcels.index = parcels[id_column].to_numpy()
    at_parcels.index.name = id_column

    land = eligible_land(parcels, buildings=buildings, turbine=turbine)

    def score(points):
        frame = sample_gwa({k: v for k, v in gwa_paths.items()
                            if k in ("wind_speed_100m", "cf_iec1", "cf_iec2", "cf_iec3")},
                           points, crs)
        return capacity_factor(frame, turbine)[1]

    sites = place_turbines(land, score, spacing_m=turbine.spacing_rotors * turbine.rotor_m,
                           candidate_spacing_m=candidate_spacing_m, slope=slope,
                           max_slope_deg=turbine.max_slope_deg,
                           min_score=turbine.min_capacity_factor)
    indicators = sample_gwa(gwa_paths, sites, crs)
    values = value_turbines(indicators, turbine, economics=economics, catalogue=catalogue,
                            price_eur_mwh=price_eur_mwh)
    turbines = gpd.GeoDataFrame(pd.concat([indicators, values], axis=1),
                                geometry=shapely.points(sites), crs=crs)
    turbines.insert(0, "turbine_id", [f"WT{i + 1:04d}" for i in range(len(turbines))])
    turbines["rated_kw"] = turbine.rated_kw
    turbines["hub_m"] = turbine.hub_m
    turbines["rotor_m"] = turbine.rotor_m
    hit_site, hit_parcel = shapely.STRtree(parcels.geometry.values).query(
        turbines.geometry.values, predicate="within")
    owner = pd.Series(parcels[id_column].to_numpy()[hit_parcel], index=hit_site)
    turbines[id_column] = owner.groupby(level=0).first().reindex(range(len(turbines))).to_numpy()

    totals = turbines.groupby(id_column).agg(
        n_turbines=("turbine_id", "size"), energy_mwh=("energy_mwh", "sum"),
        npv_eur=("npv_eur", "sum"))
    totals["turbine_mw"] = totals["n_turbines"] * turbine.rated_kw / 1000.0
    parcels_wind = at_parcels.join(totals, how="left")
    parcels_wind["n_turbines"] = parcels_wind["n_turbines"].fillna(0).astype(int)
    return turbines, parcels_wind
