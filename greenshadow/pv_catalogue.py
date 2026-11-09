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

Plan and status: ``docs/pv_systems_costs_agrivoltaics_plan.md``. The
planners do not read the catalogue yet; until they do, nothing they compute
depends on it.
"""

import pathlib
from dataclasses import dataclass, field
from functools import lru_cache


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
    grid: dict
    path: str = ""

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
        grid={str(country): (_ranges(rules, f"grid.{country}", sources) if rules else None)
              for country, rules in (data.get("grid") or {}).items()},
        path=str(path),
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
