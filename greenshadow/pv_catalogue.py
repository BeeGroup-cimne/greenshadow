# -*- coding: utf-8 -*-
"""
greenshadow.pv_catalogue

The numbers behind PV and agrivoltaic scenarios, kept as data: module
technologies and formats, the loss chain, capital and running costs and the
grid connection rules of each country, read from a versioned YAML file
(``greenshadow/data/pv_catalogue_2026.yaml`` by default) into frozen
dataclasses.

Every uncertain number is a ``Range`` - low, central and high, with its unit,
the key of its source and the date it was taken - so that a scenario can be
valued in its pessimistic, central and optimistic variants
(``Range.pick``). A catalogue of one's own is a copy of the default file with
the numbers changed: ``load_catalogue("my_catalogue.yaml")``.

Costs: ``estimate_capex`` and ``estimate_opex`` turn a plant - its DC and AC
power, the cost items of its system, the fence around it - into the capital
cost by item and the yearly running cost; ``describe_catalogue`` tabulates
every system at a reference size (``docs/pv_catalogue_table.md``).

Plan and status: ``docs/pv_systems_costs_agrivoltaics_plan.md``.
"""

import pathlib
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np


DATA_DIR = pathlib.Path(__file__).parent / "data"
DEFAULT_CATALOGUE_PATH = DATA_DIR / "pv_catalogue_2026.yaml"

#: The three variants a ``Range`` can be read in.
CASES = ("low", "central", "high")


# ============================================================
# DATACLASSES
# ============================================================

@dataclass(frozen=True)
class Range:
    """
    An uncertain number: ``low <= central <= high``, in ``unit``, from the
    catalogue source ``source`` as of ``date``. A value with no spread has
    all three equal.
    """

    low: float
    central: float
    high: float
    unit: str = ""
    source: str = ""
    date: str = ""

    def pick(self, case="central"):
        """The value in variant ``case`` ("low", "central" or "high")."""
        if case not in CASES:
            raise ValueError(f"case must be one of {CASES}, not {case!r}")
        return getattr(self, case)

    def as_tuple(self):
        return (self.low, self.central, self.high)


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    url: str = ""


@dataclass(frozen=True)
class ModuleTech:
    """
    A module technology. ``transmittance`` is the share of light that passes
    through the module to the ground between its cells: it changes what the
    crop gets, not what the module makes. ``gamma_pmp`` is in %/K.
    ``cost_key`` names the module price in ``Catalogue.costs``.
    """

    key: str
    label: str
    efficiency: Range
    bifaciality: Range
    transmittance: Range
    gamma_pmp: Range
    lid_loss: Range
    cost_key: str = ""
    use: str = ""


@dataclass(frozen=True)
class ModuleFormat:
    """
    A standard module size. ``replaces`` names the ``PVModuleSpec`` of
    ``dimensionate.DEFAULT_MODULES`` it is meant to take over from.
    """

    name: str
    length_mm: float
    width_mm: float
    power_wp: Range
    cells: str = ""
    segment: str = ""
    replaces: str = ""
    enabled: bool = True

    @property
    def length_m(self):
        return self.length_mm / 1000.0

    @property
    def width_m(self):
        return self.width_mm / 1000.0

    @property
    def area_m2(self):
        return self.length_m * self.width_m

    def module_spec(self, case="central"):
        """This format as a ``dimensionate.PVModuleSpec``, at the ``case`` power."""
        # Imported here: dimensionate reads the loss chain, which reads this.
        try:
            from .dimensionate import PVModuleSpec
        except ImportError:
            from greenshadow.dimensionate import PVModuleSpec

        return PVModuleSpec(self.name, self.length_m, self.width_m,
                            peak_power_kw=self.power_wp.pick(case) / 1000.0)


@dataclass(frozen=True)
class ThermalU:
    """Faiman / PVsyst heat-loss factors: ``uc`` in W/m2K, ``uv`` in W/m3sK."""

    key: str
    uc: float
    uv: float
    source: str = ""


@dataclass(frozen=True)
class Catalogue:
    """
    One version of the catalogue. ``grid`` maps a country code to its
    connection rules, or to None when they are not known yet
    (``grid_rules`` then falls back to Spain's).
    """

    version: str
    date: str
    currency: str
    region: str
    sources: dict
    module_technologies: dict
    module_formats: dict
    losses: dict
    cable_resistivity: dict
    cable_sections: tuple
    thermal_u: dict
    costs: dict
    scale: dict
    design: dict
    grid: dict
    path: str = ""
    # The reference wind turbine and its rules (greenshadow.wind).
    wind: dict = field(default_factory=dict)

    def cost(self, key, case="central"):
        """The value of cost ``key`` in variant ``case``."""
        try:
            return self.costs[key].pick(case)
        except KeyError:
            raise KeyError(f"no cost {key!r} in catalogue {self.version}") from None

    def loss(self, key, case="central"):
        """The value of loss ``key`` in variant ``case``."""
        try:
            return self.losses[key].pick(case)
        except KeyError:
            raise KeyError(f"no loss {key!r} in catalogue {self.version}") from None

    def design_rule(self, key, case="central"):
        """The value of design rule ``key`` in variant ``case``."""
        return self.design[key].pick(case)

    def module_specs(self, case="central", enabled_only=True):
        """The module formats as ``PVModuleSpec``, largest first, like ``DEFAULT_MODULES``."""
        formats = [f for f in self.module_formats.values()
                   if f.enabled or not enabled_only]
        formats.sort(key=lambda f: f.area_m2, reverse=True)
        return tuple(f.module_spec(case) for f in formats)

    def grid_rules(self, country):
        """
        ``(rules, assumed)``: the connection rules of ``country``, and whether
        they are Spain's standing in for rules not in the catalogue yet.
        """
        rules = self.grid.get(country)
        if rules:
            return rules, False
        return self.grid["ES"], True


# ============================================================
# LOADING
# ============================================================

def _range(value, where, sources):
    """Read one ``{low, central, high, unit, source, date}`` entry."""
    if isinstance(value, (int, float)):
        value = {"central": value}
    if not isinstance(value, dict) or "central" not in value:
        raise ValueError(f"{where}: expected a mapping with a 'central' value, got {value!r}")
    central = float(value["central"])
    low = float(value.get("low", central))
    high = float(value.get("high", central))
    if not low <= central <= high:
        raise ValueError(f"{where}: needs low <= central <= high, got {low}, {central}, {high}")
    source = str(value.get("source", ""))
    if source and source not in sources:
        raise ValueError(f"{where}: unknown source {source!r}")
    return Range(low, central, high, unit=str(value.get("unit", "")),
                 source=source, date=str(value.get("date", "")))


def _ranges(mapping, where, sources):
    return {str(k): _range(v, f"{where}.{k}", sources) for k, v in (mapping or {}).items()}


def _module_technologies(raw, sources):
    """Resolve each technology's ``base`` chain, then derive its efficiency."""
    resolved = {}

    def resolve(key, chain=()):
        if key in resolved:
            return resolved[key]
        if key not in raw:
            raise ValueError(f"module_technologies: unknown base {key!r}")
        if key in chain:
            raise ValueError(f"module_technologies: base cycle {' -> '.join(chain + (key,))}")
        entry = dict(raw[key])
        base = entry.pop("base", None)
        merged = dict(resolve(base, chain + (key,))) if base else {}
        merged.update(entry)
        merged["_base"] = base
        resolved[key] = merged
        return merged

    techs = {}
    for key in raw:
        entry = resolve(key)
        where = f"module_technologies.{key}"
        missing = {"efficiency", "bifaciality", "transmittance", "gamma_pmp",
                   "lid_loss"} - set(entry)
        if missing:
            raise ValueError(f"{where}: missing {sorted(missing)}")
        efficiency = _range(entry["efficiency"], where + ".efficiency", sources)
        transmittance = _range(entry["transmittance"], where + ".transmittance", sources)
        if entry.get("efficiency_from_transmittance") and "efficiency" not in raw[key]:
            # Same silicon with fewer cells per square metre: the light that
            # goes through to the crop is taken off the inherited opaque
            # efficiency.
            scale = 1.0 - transmittance.central
            efficiency = Range(efficiency.low * scale, efficiency.central * scale,
                               efficiency.high * scale, efficiency.unit,
                               efficiency.source, efficiency.date)
        techs[str(key)] = ModuleTech(
            key=str(key),
            label=str(entry.get("label", key)),
            efficiency=efficiency,
            bifaciality=_range(entry["bifaciality"], where + ".bifaciality", sources),
            transmittance=transmittance,
            gamma_pmp=_range(entry["gamma_pmp"], where + ".gamma_pmp", sources),
            lid_loss=_range(entry["lid_loss"], where + ".lid_loss", sources),
            cost_key=str(entry.get("cost_key", "")),
            use=str(entry.get("use", "")),
        )
    return techs


def _module_formats(raw, sources):
    formats = {}
    for name, entry in (raw or {}).items():
        name = str(name)
        where = f"module_formats.{name}"
        formats[name] = ModuleFormat(
            name=name,
            length_mm=float(entry["length_mm"]),
            width_mm=float(entry["width_mm"]),
            power_wp=_range(entry["power_wp"], where + ".power_wp", sources),
            cells=str(entry.get("cells", "")),
            segment=str(entry.get("segment", "")),
            replaces=str(entry.get("replaces", "") or ""),
            enabled=bool(entry.get("enabled", True)),
        )
    return formats


def _parse(data, path=""):
    sources = {str(k): Source(str(k), str(v.get("title", k)), str(v.get("url", "")))
               for k, v in (data.get("sources") or {}).items()}
    catalogue = Catalogue(
        version=str(data["version"]),
        date=str(data.get("date", "")),
        currency=str(data.get("currency", "EUR")),
        region=str(data.get("region", "")),
        sources=sources,
        module_technologies=_module_technologies(data.get("module_technologies") or {}, sources),
        module_formats=_module_formats(data.get("module_formats"), sources),
        losses=_ranges(data.get("losses"), "losses", sources),
        cable_resistivity=_ranges(data.get("cable_resistivity_ohm_mm2_m"),
                                  "cable_resistivity_ohm_mm2_m", sources),
        cable_sections=tuple(sorted(
            ({str(k): float(v) for k, v in row.items()}
             for row in (data.get("cable_sections") or [])),
            key=lambda row: row["section_mm2"])),
        thermal_u={str(k): ThermalU(str(k), float(v["uc"]), float(v.get("uv", 0.0)),
                                    str(v.get("source", "")))
                   for k, v in (data.get("thermal_u") or {}).items()},
        costs=_ranges(data.get("costs"), "costs", sources),
        scale=_ranges(data.get("scale"), "scale", sources),
        design=_ranges(data.get("design"), "design", sources),
        grid={str(country): (_ranges(rules, f"grid.{country}", sources) if rules else None)
              for country, rules in (data.get("grid") or {}).items()},
        path=str(path),
        wind=_ranges(data.get("wind"), "wind", sources),
    )
    if not catalogue.grid.get("ES"):
        raise ValueError("grid.ES is required: it stands in for countries without rules")
    for tech in catalogue.module_technologies.values():
        if tech.cost_key and tech.cost_key not in catalogue.costs:
            raise ValueError(f"module_technologies.{tech.key}: unknown cost_key {tech.cost_key!r}")
    return catalogue


@lru_cache(maxsize=8)
def _load(path):
    import yaml

    with open(path, encoding="utf-8") as fh:
        return _parse(yaml.safe_load(fh), path)


def load_catalogue(path=None):
    """
    Read a PV catalogue YAML file into a ``Catalogue``; the default one when
    ``path`` is None. Each file is read once per process.
    """
    path = pathlib.Path(path) if path is not None else DEFAULT_CATALOGUE_PATH
    return _load(str(path.resolve()))


def default_module_efficiency(catalogue=None, tech="topcon_mono"):
    """The central STC efficiency of ``tech``: what the planners take by default."""
    if catalogue is None or isinstance(catalogue, (str, pathlib.Path)):
        catalogue = load_catalogue(catalogue)
    return catalogue.module_technologies[tech].efficiency.central


# ============================================================
# COSTS
# ============================================================

#: The capital cost items, in the order of the plan (section 5.1). ``civil``
#: is the site works and the installation labour.
CAPEX_ITEMS = ("modules", "inverter", "structure", "bos", "civil", "fence",
               "soft", "monitoring", "grid")


def scale_factor(catalogue, peak_kwp):
    """
    How much dearer per Wp the size-dependent items are for a plant of
    ``peak_kwp``: ``(P / reference_kwp)^-exponent``, clipped to the catalogue's
    bounds. Applied to the installer's margin on modules, the installation
    labour and the share of soft costs - not to hardware.
    """
    scale = catalogue.scale
    if not peak_kwp > 0:
        return scale["factor_max"].central
    factor = (peak_kwp / scale["reference_kwp"].central) ** (-scale["exponent"].central)
    return float(np.clip(factor, scale["factor_min"].central, scale["factor_max"].central))


def inverter_cost_key(catalogue, p_ac_kw):
    """Small string inverters up to the design limit, large ones above it."""
    small = p_ac_kw <= catalogue.design_rule("inverter_small_max_kw")
    return "inverter_string_small" if small else "inverter_string_large"


def estimate_capex(catalogue, *, peak_kwp, p_ac_kw, module, structure, bos,
                   civil=None, labour=None, inverter=None, fence_m=0.0,
                   monitoring=False, grid_eur=0.0, case="central"):
    """
    Capital cost of one plant, by item: ``{"capex_<item>_eur": ...,
    "capex_eur": total}``.

    ``module``, ``structure``, ``bos``, ``civil`` and ``labour`` are cost keys
    of the catalogue in EUR/Wp - ``structure`` may also map several keys to
    the share of the plant on each, for a roof that mixes mountings;
    ``inverter`` is one in EUR/Wac, chosen by size when None. The modules carry the installer's margin and the labour the
    size factor (``scale_factor``); ``fence_m`` metres of fence;
    ``monitoring`` adds the microclimate station of an agrivoltaic plant;
    soft costs are a fixed sum plus a share of the rest; ``grid_eur`` is the
    connection, costed elsewhere. ``case`` picks the variant of every item.
    """
    def cost(key):
        return catalogue.cost(key, case)

    watts = peak_kwp * 1000.0
    factor = scale_factor(catalogue, peak_kwp)
    inverter = inverter or inverter_cost_key(catalogue, p_ac_kw)
    if isinstance(structure, str):
        structure = {structure: 1.0}
    structure_eur_wp = sum(cost(key) * share for key, share in structure.items())
    items = {
        "modules": watts * cost(module) * (1.0 + cost("module_margin") * factor),
        "inverter": p_ac_kw * 1000.0 * cost(inverter),
        "structure": watts * structure_eur_wp,
        "bos": watts * cost(bos),
        "civil": watts * ((cost(civil) if civil else 0.0)
                          + (cost(labour) * factor if labour else 0.0)),
        "fence": fence_m * cost("fence"),
        "monitoring": cost("microclimate_station") if monitoring else 0.0,
    }
    items["soft"] = cost("soft_fixed") + cost("soft_share") * factor * sum(items.values())
    items["grid"] = float(grid_eur)
    out = {f"capex_{item}_eur": float(items[item]) for item in CAPEX_ITEMS}
    out["capex_eur"] = float(sum(items.values()))
    return out


def estimate_opex(catalogue, *, peak_kwp, capex_eur, om, om_factor=1.0,
                  monitoring_area_ha=None, case="central"):
    """
    Yearly running cost: ``{"opex_om_eur_year", "opex_insurance_eur_year",
    "opex_monitoring_eur_year", "opex_eur_year"}``. ``om`` is an O&M cost key
    in EUR/kWp/year, times ``om_factor`` (agrivoltaics need no weeding);
    insurance is a share of ``capex_eur``; with ``monitoring_area_ha`` the
    agronomic report of that many hectares, spread over its period.
    """
    def cost(key):
        return catalogue.cost(key, case)

    out = {
        "opex_om_eur_year": peak_kwp * cost(om) * om_factor,
        "opex_insurance_eur_year": capex_eur * cost("insurance"),
        "opex_monitoring_eur_year": 0.0,
    }
    if monitoring_area_ha is not None:
        out["opex_monitoring_eur_year"] = (
            (cost("monitoring_report") + cost("monitoring_report_area") * monitoring_area_ha)
            / catalogue.design_rule("monitoring_period_years"))
    out = {key: float(value) for key, value in out.items()}
    out["opex_eur_year"] = float(sum(out.values()))
    return out


def inverter_replacement(catalogue, capex_inverter_eur, case="central"):
    """``(year, cost)`` of the inverters' mid-life replacement."""
    return (int(round(catalogue.design_rule("inverter_replacement_year", case))),
            capex_inverter_eur * catalogue.cost("inverter_replacement", case))


# ============================================================
# THE CATALOGUE AS A TABLE
# ============================================================

#: Reference plants ``describe_catalogue`` costs each system at:
#: ``(peak kWp, building use or None, fenced area in ha)``.
REFERENCE_PLANTS = {
    "roof_coplanar_tile": (5.0, "residential", None),
    "roof_coplanar_sheet": (100.0, "industrial", None),
    "roof_flat_south": (100.0, "services", None),
    "roof_flat_ew": (100.0, "services", None),
    "parcel": (1000.0, None, 2.0),
}


def describe_catalogue(catalogue=None, *, systems=None, crops=None):
    """
    Every PV system of the library, costed at a reference size: one row per
    system with its scope (roof, PV field, agrivoltaic), module technology,
    clearance, ground cover ratio, capital cost per Wp in its three variants
    and by item, O&M, the performance ratio of the loss chain with the
    catalogue's constant site factors, and the crops it is laid out with.

    Roof systems are costed as a 5 kWp home (tiled) or a 100 kWp commercial
    roof, parcel systems as a 1 MWp plant on 2 ha; the size changes the cost
    per Wp (``scale_factor``), so the table compares systems, not projects.
    ``systems`` and ``crops`` default to ``parcel_pv.DEFAULT_SYSTEMS`` and
    ``DEFAULT_CROPS``. Which regulatory frameworks a system can meet is
    pending (phase F4) and left blank.
    """
    import pandas as pd

    try:
        from . import parcel_pv, rooftop_economics, site_factors
    except ImportError:
        from greenshadow import parcel_pv, rooftop_economics, site_factors

    if catalogue is None or isinstance(catalogue, (str, pathlib.Path)):
        catalogue = load_catalogue(catalogue)
    systems = parcel_pv.DEFAULT_SYSTEMS if systems is None else systems
    crops = parcel_pv.DEFAULT_CROPS if crops is None else crops
    items = [item for item in CAPEX_ITEMS if item != "grid"]
    fallback = site_factors.fallback_site_factors().iloc[0]

    def row(scope, key, label, module_tech, clearance, gcr, kwp, capex_by_case, opex, pr,
            crop_keys):
        central = capex_by_case["central"]
        out = {
            "scope": scope, "system": key, "label": label, "module_tech": module_tech,
            "clearance_m": clearance, "ground_cover_ratio": gcr, "reference_kwp": kwp,
            **{f"capex_eur_wp_{case}": capex_by_case[case]["capex_eur"] / (kwp * 1000.0)
               for case in CASES},
            **{f"{item}_eur_wp": central[f"capex_{item}_eur"] / (kwp * 1000.0)
               for item in items},
            "opex_eur_kwp_year": opex["opex_eur_year"] / kwp,
            "pr_equivalent_fallback": pr,
            "crops": crop_keys,
            "frameworks": "",
        }
        return out

    rows = []
    for system in rooftop_economics.ROOFTOP_SYSTEMS:
        kwp, use, _ = REFERENCE_PLANTS[system.key]
        residential = use == "residential"
        losses = site_factors.LossModel(inverter_class="auto")
        p_ac = kwp / losses.dc_ac_ratio
        capex = {case: estimate_capex(
            catalogue, peak_kwp=kwp, p_ac_kw=p_ac,
            module="module_full_black" if residential else "module_topcon_mono",
            structure=system.structure_cost_key, bos="bos_roof", civil="roof_works",
            labour="labour_roof_residential" if residential else "labour_roof_commercial",
            case=case) for case in CASES}
        opex = estimate_opex(catalogue, peak_kwp=kwp, capex_eur=capex["central"]["capex_eur"],
                             om="om_roof")
        chain = site_factors.loss_chain(losses, fallback, p_ac_kw=p_ac)
        tech = "topcon_mono, all-black" if residential else "topcon_mono"
        rows.append(row("roof", system.key, system.label, tech, np.nan, np.nan, kwp,
                        capex, opex, chain["pr_equivalent"], ""))

    kwp, _, area_ha = REFERENCE_PLANTS["parcel"]
    fence_m = 4.0 * np.sqrt(area_ha * 10_000.0)
    for system in systems:
        if system.structure_cost_key is None:
            continue
        cost_items = system.cost_items(catalogue)
        losses = site_factors.LossModel(agricultural=True)
        p_ac = kwp / losses.dc_ac_ratio
        capex = {case: estimate_capex(
            catalogue, peak_kwp=kwp, p_ac_kw=p_ac, module=cost_items["module"],
            structure=cost_items["structure"], bos="bos_ground", civil=cost_items["civil"],
            inverter=cost_items["inverter"],
            fence_m=fence_m if cost_items["fenced"] else 0.0,
            monitoring=cost_items["monitoring"], case=case) for case in CASES}
        opex = estimate_opex(catalogue, peak_kwp=kwp, capex_eur=capex["central"]["capex_eur"],
                             om=cost_items["om"], om_factor=cost_items["om_factor"],
                             monitoring_area_ha=area_ha if cost_items["monitoring"] else None)
        chain = site_factors.loss_chain(
            losses, fallback, p_ac_kw=p_ac,
            bifacial=system.bifacial_gain > 0 or system.bifaciality > 0,
            tracker=system.mounting in ("single_axis", "dual_axis"))
        if system.layout != "synthetic":
            crop_keys = "existing plantation"
        else:
            crop_keys = ", ".join(c.key for c in crops if system.key in c.pitches_m)
        rows.append(row(system.kind, system.key, system.label, system.module_tech,
                        system.clearance_m,
                        system.ground_cover_ratio if system.ground_cover_ratio else np.nan,
                        kwp, capex, opex, chain["pr_equivalent"], crop_keys))

    return pd.DataFrame(rows)
