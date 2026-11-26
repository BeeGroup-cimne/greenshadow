# -*- coding: utf-8 -*-
"""
greenshadow.rooftop_economics

What the rooftop PV of ``dimensionate.plan_pv_strings_in_buildings`` costs:
capital cost by item, running cost and levelised cost of energy, per building
and scenario, from the PV catalogue (``greenshadow.pv_catalogue``).

Each module the planner placed is on one of four rooftop systems
(``ROOFTOP_SYSTEMS``): flush with a tiled or a sheet roof, on a ballasted
single-orientation rack, or on a ballasted double-orientation tent - racks
and tents aligned with the building, as ICAEN recommends. Which of the first two a
pitched roof is comes from the building's use - homes and services are tiled,
farm and industrial buildings sheeted - and, without a use, a tiled roof. The
use also decides the modules (all-black on homes) and the installation labour
(residential or commercial rates); a building of unknown use counts as a home
up to the catalogue's ``design.residential_max_kwp``.

There is no self-consumption in this iteration: no load profiles, no
avoided purchases, no NPV - the capacity, what it costs and its LCOE. Plan:
``docs/pv_systems_costs_agrivoltaics_plan.md`` (sections 2.3 and 8.2).

Given the grid around the buildings (``grid_data.GridData``), each scenario
gets its connection precomputed as a building
(``grid_connection.connection_columns``): through the building's own supply
up to the self-consumption exemption, a low-voltage run to the network up
to the low-voltage limit, a step-up substation and a buried medium-voltage
line above it - and, above it, capped at 100 kW. It is information for
whoever assesses a selection of buildings; the costs and LCOE are the
plant's alone.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely

try:
    from .grid_connection import GridConnector, connection_columns
    from .parcel_pv import Economics, project_cashflows
    from .pv_catalogue import (
        CASES,
        estimate_capex,
        estimate_opex,
        inverter_replacement,
        load_catalogue,
    )
except ImportError:  # running from a checkout without the package installed
    from greenshadow.grid_connection import GridConnector, connection_columns
    from greenshadow.parcel_pv import Economics, project_cashflows
    from greenshadow.pv_catalogue import (
        CASES,
        estimate_capex,
        estimate_opex,
        inverter_replacement,
        load_catalogue,
    )


@dataclass(frozen=True)
class RooftopSystem:
    """
    A way of mounting modules on a roof: the planner's ``mount`` it covers,
    on which ``cover`` of roof (None: any), and the catalogue cost key of its
    structure.
    """

    key: str
    label: str
    mount: str
    cover: str
    structure_cost_key: str
    notes: str = ""


ROOFTOP_SYSTEMS = (
    RooftopSystem("roof_coplanar_tile", "Flush with a tiled roof, hooks and rails",
                  "coplanar", "tile", "structure_roof_coplanar_tile",
                  "Poorly ventilated (semi-integrated)"),
    RooftopSystem("roof_coplanar_sheet", "Flush with a sheet or sandwich-panel roof, clamps",
                  "coplanar", "sheet", "structure_roof_coplanar_sheet",
                  "Farm and industrial buildings; cheapest"),
    # The keys keep their names of when racks faced due South and tents
    # East-West; both now follow the building.
    RooftopSystem("roof_flat_south", "Ballasted single-orientation rack on a flat roof",
                  "rack", None, "structure_roof_flat_south",
                  "5-15 degrees, facing the side of the building nearest the South; rows "
                  "clear of each other 4 h at the winter solstice; check the ballast load"),
    RooftopSystem("roof_flat_ew", "Ballasted double-orientation tent on a flat roof",
                  "tent", None, "structure_roof_flat_ew",
                  "10-15 degree tents along an axis of the building, a maintenance aisle "
                  "every few tents"),
)

#: Building use (hypercadaster_ES / Spanish cadastre ``building_use``, by
#: its leading code) -> use class.
_USE_CLASSES = {"1": "residential", "2": "agriculture", "3": "industrial", "4": "services"}

#: Use class -> roof cover of a pitched roof.
ROOF_COVER_BY_USE = {"residential": "tile", "services": "tile",
                     "agriculture": "sheet", "industrial": "sheet"}


def use_class(building_use):
    """``"residential"``, ``"agriculture"``, ``"industrial"``, ``"services"`` or None."""
    if building_use is None or (isinstance(building_use, float) and np.isnan(building_use)):
        return None
    text = str(building_use).strip().lower()
    if text in ROOF_COVER_BY_USE:
        return text
    return _USE_CLASSES.get(text[:1])


def rooftop_system(mount, cover="tile"):
    """The ``RooftopSystem`` of a planner ``mount`` on a roof of ``cover``."""
    for system in ROOFTOP_SYSTEMS:
        if system.mount == mount and system.cover in (None, cover):
            return system
    raise KeyError(f"no rooftop system for mount {mount!r} on a {cover!r} roof")


def _building_costs(peak_kw, p_ac_kw, structure_shares, use, catalogue, economics, case):
    residential = (use == "residential" if use is not None
                   else peak_kw <= catalogue.design_rule("residential_max_kwp"))
    capex = estimate_capex(
        catalogue, peak_kwp=peak_kw, p_ac_kw=p_ac_kw,
        module="module_full_black" if residential else "module_topcon_mono",
        structure=structure_shares, bos="bos_roof", civil="roof_works",
        labour="labour_roof_residential" if residential else "labour_roof_commercial",
        grid_eur=economics.fixed_project_cost_eur, case=case)
    opex = estimate_opex(catalogue, peak_kwp=peak_kw, capex_eur=capex["capex_eur"],
                         om="om_roof", case=case)
    year, cost = inverter_replacement(catalogue, capex["capex_inverter_eur"], case)
    return capex, opex, {year: cost}, cost


def _building_values(peak_kw, p_ac_kw, energy_kwh, structure, klass, catalogue, economics):
    """Capital and running costs and LCOE of one building scenario's plant."""
    values = {}
    for case in CASES:
        if not structure or not peak_kw > 0:
            continue
        capex, opex, one_off, replacement = _building_costs(
            peak_kw, p_ac_kw, structure, klass, catalogue, economics, case)
        flows = project_cashflows(
            peak_kwp=peak_kw, energy_mwh=energy_kwh / 1000.0,
            capex_eur=capex["capex_eur"], opex_eur_year=opex["opex_eur_year"],
            agri_delta_eur_year=0.0, economics=economics, one_off_eur=one_off)
        if case == "central":
            values.update(capex)
            values.update(opex)
            values["capex_eur_wp"] = capex["capex_eur"] / (peak_kw * 1000.0)
            values["inverter_replacement_eur"] = replacement
            values["lcoe_eur_mwh"] = flows["lcoe_eur_mwh"]
        else:
            values[f"capex_eur_{case}"] = capex["capex_eur"]
            values[f"lcoe_eur_mwh_{case}"] = flows["lcoe_eur_mwh"]
    return values


def _building_sites(modules, building_id_column):
    """Each building's site for the grid: the convex hull of its modules."""
    frame = modules[[building_id_column, "geometry"]]
    return {building: shapely.convex_hull(shapely.union_all(group.geometry.values))
            for building, group in frame.groupby(building_id_column)}


def value_rooftop_scenarios(modules, summary, *, building_id_column="part_id",
                            building_uses=None, economics=None, catalogue=None, grid=None,
                            grid_assignment="least_cost", grid_options=None,
                            building_geometries=None):
    """
    Capital cost by item, running cost and LCOE of every building scenario.

    ``modules`` and ``summary`` are what ``plan_pv_strings_in_buildings``
    returns. ``building_uses`` maps a building id to its cadastral use
    (``"1_residential"``, ``"2_agriculture"`` ...; a Series or a dict), and
    decides the roof cover, the modules and the labour; buildings without one
    take a tiled roof and the residential rates up to
    ``design.residential_max_kwp``. ``economics`` (``parcel_pv.Economics``)
    gives the discount rate, life and degradation; its electricity price does
    not enter the LCOE.

    ``grid`` (``grid_data.GridData`` or a ``GridConnector``) precomputes each
    scenario's connection as a building, by ``grid_assignment`` with
    ``grid_options``, from ``building_geometries`` (building id -> geometry;
    the convex hull of its modules by default): the columns of
    ``grid_connection.connection_columns``, at full power and, above
    100 kW AC, capped at 100 kW (``cap_*``). They change neither the costs
    nor the LCOE. Without it the grid item is
    ``economics.fixed_project_cost_eur``.
    """
    economics = economics or Economics()
    if catalogue is None or isinstance(catalogue, str):
        catalogue = load_catalogue(catalogue)
    uses = {} if building_uses is None else dict(building_uses)

    out = summary.copy()
    if out.empty:
        return out

    connector = None
    if grid is not None:
        connector = grid if isinstance(grid, GridConnector) else GridConnector(
            grid, method=grid_assignment, catalogue=catalogue, **(grid_options or {}))
        sites = (dict(building_geometries) if building_geometries is not None
                 else _building_sites(modules.to_crs(connector.crs), building_id_column))

    # kWp of each scenario and building on each mount.
    shares = (pd.DataFrame(modules.drop(columns="geometry", errors="ignore"))
              .groupby(["scenario", building_id_column, "mount"])["peak_kw"].sum())

    rows = []
    for _, row in out.iterrows():
        building = row[building_id_column]
        klass = use_class(uses.get(building))
        cover = ROOF_COVER_BY_USE.get(klass, "tile")
        peak_kw = float(row["peak_kw"])
        p_ac_kw = float(row["p_ac_kw"]) if "p_ac_kw" in row else peak_kw / 1.25
        try:
            by_mount = shares.loc[(row["scenario"], building)]
        except KeyError:
            by_mount = pd.Series(dtype=float)
        total = float(by_mount.sum()) or 1.0
        systems = {rooftop_system(mount, cover): kw / total for mount, kw in by_mount.items()}
        structure = {system.structure_cost_key: share for system, share in systems.items()}

        values = {"use_class": klass, "roof_cover": cover,
                  "rooftop_systems": "+".join(sorted(s.key for s in systems))}
        energy_kwh = float(row["energy_kwh"])
        values.update(_building_values(peak_kw, p_ac_kw, energy_kwh, structure, klass,
                                       catalogue, economics))
        if connector is not None and building in sites and peak_kw > 0:
            # Precomputed beside the plant, never part of its costs.
            values.update(connection_columns(connector, sites[building], p_ac_kw, peak_kw,
                                             site="building", key=building)[0])
        rows.append(values)

    values = pd.DataFrame(rows)
    out = out.reset_index(drop=True)
    overlap = [column for column in values.columns if column in out]
    out[overlap] = values[overlap]
    return pd.concat([out, values.drop(columns=overlap)], axis=1)
