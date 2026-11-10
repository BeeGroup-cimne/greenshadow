# -*- coding: utf-8 -*-
"""
greenshadow.rooftop_economics

What the rooftop PV of ``dimensionate.plan_pv_strings_in_buildings`` costs:
capital cost by item, running cost and levelised cost of energy, per building
and scenario, from the PV catalogue (``greenshadow.pv_catalogue``).

Each module the planner placed is on one of four rooftop systems
(``ROOFTOP_SYSTEMS``): flush with a tiled or a sheet roof, on a ballasted
South rack, or on a ballasted East-West tent. Which of the first two a
pitched roof is comes from the building's use - homes and services are tiled,
farm and industrial buildings sheeted - and, without a use, a tiled roof. The
use also decides the modules (all-black on homes) and the installation labour
(residential or commercial rates); a building of unknown use counts as a home
up to the catalogue's ``design.residential_max_kwp``.

There is no self-consumption in this iteration: no load profiles, no
avoided purchases, no NPV - the capacity, what it costs and its LCOE. Plan:
``docs/pv_systems_costs_agrivoltaics_plan.md`` (sections 2.3 and 8.2).

Given the grid around the buildings (``grid_data.GridData``), each scenario
is connected as a building (``grid_connection.GridConnector``): through the
building's own supply up to the self-consumption exemption, by a
low-voltage run to the network up to the low-voltage limit, by a step-up
substation and a buried medium-voltage line above it. The connection is
costed in the grid item, its line loss taken off the energy, and the plant
cut to the share of it its node's published capacity takes.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shapely

try:
    from .grid_connection import GridConnector
    from .parcel_pv import Economics, project_cashflows
    from .pv_catalogue import (
        CASES,
        estimate_capex,
        estimate_opex,
        inverter_replacement,
        load_catalogue,
    )
except ImportError:  # running from a checkout without the package installed
    from greenshadow.grid_connection import GridConnector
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
    RooftopSystem("roof_flat_south", "Ballasted South rack on a flat roof",
                  "rack", None, "structure_roof_flat_south",
                  "Rows clear of each other at winter-solstice noon; check the ballast load"),
    RooftopSystem("roof_flat_ew", "Ballasted East-West tent on a flat roof",
                  "tent", None, "structure_roof_flat_ew",
                  "10-15 degree tents, a maintenance aisle every few tents"),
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


def _building_costs(peak_kw, p_ac_kw, structure_shares, use, catalogue, economics, case,
                    connection_eur=0.0):
    residential = (use == "residential" if use is not None
                   else peak_kw <= catalogue.design_rule("residential_max_kwp"))
    capex = estimate_capex(
        catalogue, peak_kwp=peak_kw, p_ac_kw=p_ac_kw,
        module="module_full_black" if residential else "module_topcon_mono",
        structure=structure_shares, bos="bos_roof", civil="roof_works",
        labour="labour_roof_residential" if residential else "labour_roof_commercial",
        grid_eur=economics.fixed_project_cost_eur + connection_eur, case=case)
    opex = estimate_opex(catalogue, peak_kwp=peak_kw, capex_eur=capex["capex_eur"],
                         om="om_roof", case=case)
    year, cost = inverter_replacement(catalogue, capex["capex_inverter_eur"], case)
    return capex, opex, {year: cost}, cost


def _building_values(peak_kw, p_ac_kw, energy_kwh, structure, klass, catalogue, economics,
                     choice=None, loss_mv_line=np.nan, loss_transformer=np.nan):
    """
    Costs and LCOE of one building scenario, connected by ``choice``
    (``GridConnector.connect``) when given: cut to the share its node takes,
    under its export cap, with its line's loss in place of the constant one.
    """
    values = {}
    connection_eur = {}
    if choice is not None:
        connection = {key: value for key, value in choice.items() if not key.startswith("_")}
        share = choice["connected_share"]
        factor = 1.0
        if np.isfinite(loss_mv_line) and np.isfinite(choice["loss_grid_line"]):
            factor = (1.0 - choice["loss_grid_line"]) / (1.0 - loss_mv_line)
            connection["loss_mv_line"] = (choice["loss_grid_line"]
                                          if choice["grid_level"] == "MV" else 0.0)
        if choice["grid_level"] != "MV" and np.isfinite(loss_transformer) \
                and loss_transformer > 0:
            factor /= 1.0 - loss_transformer
            connection["loss_transformer"] = 0.0
        layout_peak, layout_energy = peak_kw, energy_kwh
        peak_kw = peak_kw * share
        energy_kwh = energy_kwh * share * factor * choice["export_kept"]
        p_ac_kw = (choice["export_cap_kw"] if choice["grid_sizing"] == "export_cap"
                   else p_ac_kw) * share
        connection.update(layout_peak_kw=layout_peak, layout_energy_kwh=layout_energy,
                          peak_kw=peak_kw, p_ac_kw=p_ac_kw, energy_kwh=energy_kwh,
                          grid_connectable=share > 0)
        values.update(connection)
        connection_eur = {case: choice[f"connection_eur{'' if case == 'central' else '_' + case}"]
                          for case in CASES}
    for case in CASES:
        if not structure or not peak_kw > 0:
            continue
        capex, opex, one_off, replacement = _building_costs(
            peak_kw, p_ac_kw, structure, klass, catalogue, economics, case,
            connection_eur.get(case, 0.0))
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
                            grid_assignment="least_cost", grid_sizing="best",
                            grid_options=None, building_geometries=None):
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

    ``grid`` (``grid_data.GridData`` or a ``GridConnector``) connects each
    scenario as a building, by ``grid_assignment`` with ``grid_options``,
    from ``building_geometries`` (building id -> geometry; the convex hull
    of its modules by default). The connection columns
    (``grid_connection.CONNECTION_COLUMNS``) are added; ``peak_kw`` and
    ``energy_kwh`` become what is connected, ``layout_peak_kw`` and
    ``layout_energy_kwh`` what the roof holds. Without it the grid item is
    ``economics.fixed_project_cost_eur``, as before. ``grid_sizing``: a
    roof above 100 kW AC connects at full power at medium voltage
    (``"max_production"``), or caps its inverters and export at 100 kW and
    stays at low voltage (``"export_cap"``); ``"best"`` keeps the lower
    LCOE, with both in ``lcoe_eur_mwh_max_production`` /
    ``lcoe_eur_mwh_export_cap``.

    Returns ``summary`` with, per row: ``use_class``, ``roof_cover``, the
    rooftop systems the scenario uses (``rooftop_systems``), ``capex_*_eur``
    by item, ``capex_eur``, ``capex_eur_wp``, ``opex_*_eur_year``,
    ``inverter_replacement_eur`` and ``lcoe_eur_mwh``, plus ``capex_eur_low``
    / ``_high`` and ``lcoe_eur_mwh_low`` / ``_high`` with every cost at the
    low and high end of its range.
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
        if connector is None or building not in sites or not peak_kw > 0:
            values.update(_building_values(peak_kw, p_ac_kw, energy_kwh, structure, klass,
                                           catalogue, economics))
            rows.append(values)
            continue
        # Connected at full power and, above low voltage, capped at the
        # level below: the cheaper energy is kept.
        options = []
        capped = connector.export_cap_kw(p_ac_kw, site="building") is not None
        if grid_sizing in ("best", "max_production") or not capped:
            options.append(connector.connect(sites[building], p_ac_kw, site="building",
                                             key=building))
        if grid_sizing in ("best", "export_cap") and capped:
            options.append(connector.connect(sites[building], p_ac_kw, site="building",
                                             key=building, export_cap=True))
        results = [_building_values(peak_kw, p_ac_kw, energy_kwh, structure, klass, catalogue,
                                    economics, choice=choice,
                                    loss_mv_line=float(row.get("loss_mv_line", np.nan)),
                                    loss_transformer=float(row.get("loss_transformer", np.nan)))
                   for choice in options]
        lcoes = [r.get("lcoe_eur_mwh", np.nan) for r in results]
        chosen = int(np.argmin([v if np.isfinite(v) else np.inf for v in lcoes]))
        values.update(results[chosen])
        if len(results) > 1:
            for result, choice in zip(results, options):
                values[f"lcoe_eur_mwh_{choice['grid_sizing']}"] = result.get("lcoe_eur_mwh",
                                                                              np.nan)
        rows.append(values)

    values = pd.DataFrame(rows)
    out = out.reset_index(drop=True)
    # Connected power and energy replace the layout's, in place.
    overlap = [column for column in values.columns if column in out]
    out[overlap] = values[overlap]
    return pd.concat([out, values.drop(columns=overlap)], axis=1)
