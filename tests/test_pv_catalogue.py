# -*- coding: utf-8 -*-
"""Loading and consistency of the PV catalogue (greenshadow.pv_catalogue)."""

import textwrap

import pytest

from greenshadow.dimensionate import DEFAULT_MODULES
from greenshadow.pv_catalogue import (
    CASES,
    DEFAULT_CATALOGUE_PATH,
    Range,
    load_catalogue,
)


@pytest.fixture(scope="module")
def catalogue():
    return load_catalogue()


def test_default_catalogue_loads(catalogue):
    assert catalogue.version
    assert catalogue.path == str(DEFAULT_CATALOGUE_PATH.resolve())
    assert load_catalogue() is catalogue  # read once per process


def test_every_range_is_ordered_and_sourced(catalogue):
    groups = {
        "costs": catalogue.costs,
        "losses": catalogue.losses,
        "scale": catalogue.scale,
        "cable_resistivity": catalogue.cable_resistivity,
        **{f"grid.{c}": r for c, r in catalogue.grid.items() if r},
    }
    for group, ranges in groups.items():
        for key, value in ranges.items():
            assert isinstance(value, Range), f"{group}.{key}"
            assert value.low <= value.central <= value.high, f"{group}.{key}"
            assert value.unit, f"{group}.{key} has no unit"
            assert value.source in catalogue.sources, f"{group}.{key}"
            assert value.date, f"{group}.{key} has no date"


def test_range_pick():
    r = Range(1.0, 2.0, 3.0)
    assert [r.pick(case) for case in CASES] == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError):
        r.pick("median")


def test_module_technologies(catalogue):
    techs = catalogue.module_technologies
    assert {"topcon_mono", "topcon_bifacial", "semi_transparent_20",
            "semi_transparent_30", "semi_transparent_40"} <= set(techs)
    opaque = techs["topcon_mono"].efficiency.central
    assert techs["topcon_bifacial"].efficiency.central == opaque
    assert techs["topcon_mono"].bifaciality.central == 0.0
    for tau in (20, 30, 40):
        tech = techs[f"semi_transparent_{tau}"]
        assert tech.transmittance.central == pytest.approx(tau / 100)
        assert tech.efficiency.central == pytest.approx(opaque * (1 - tau / 100))
        assert tech.cost_key == "module_semi_transparent"
    for tech in techs.values():
        assert tech.cost_key in catalogue.costs


def test_module_formats_match_their_power(catalogue):
    """A format's datasheet power and the opaque efficiency agree within 5 %."""
    eff = catalogue.module_technologies["topcon_mono"].efficiency
    for fmt in catalogue.module_formats.values():
        assert fmt.width_mm in (1134, 1303)
        implied = fmt.power_wp.central / (fmt.area_m2 * 1000.0)
        assert eff.low * 0.95 <= implied <= eff.high * 1.05, fmt.name


def test_module_formats_are_the_defaults(catalogue):
    replaced = {f.replaces for f in catalogue.module_formats.values() if f.enabled}
    assert replaced == {"2.30x1.14", "2.20x1.14", "1.78x1.14"}
    for spec, fmt in zip(DEFAULT_MODULES, catalogue.module_specs()):
        assert (spec.name, spec.length_m, spec.width_m) == (fmt.name, fmt.length_m, fmt.width_m)
    specs = catalogue.module_specs()
    assert [s.name for s in specs] == ["2382x1134", "2278x1134", "1762x1134"]
    assert specs[0].peak_kw(0.2) == pytest.approx(0.632)
    assert len(catalogue.module_specs(enabled_only=False)) == len(catalogue.module_formats)


def test_grid_rules_fall_back_to_spain(catalogue):
    rules, assumed = catalogue.grid_rules("ES")
    assert not assumed
    assert rules["lv_max_kw"].central == 100.0
    for country in ("IT", "PT", "GR", "FR"):
        rules, assumed = catalogue.grid_rules(country)
        assert assumed and rules is catalogue.grid["ES"]


def test_italian_guideline_structure_ratio(catalogue):
    """Overhead high : overhead low : ground fixed structures, as in the IT guidelines."""
    ground = catalogue.cost("structure_ground_fixed")
    assert catalogue.cost("structure_overhead_high") > catalogue.cost("structure_overhead_low") > ground


def _write(tmp_path, body):
    path = tmp_path / "catalogue.yaml"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return path


MINIMAL = """
    version: test
    sources: {s: {title: test}}
    module_technologies:
      opaque:
        efficiency: {central: 0.2}
        bifaciality: {central: 0.0}
        transmittance: {central: 0.0}
        gamma_pmp: {central: -0.3}
        lid_loss: {central: 0.01}
    grid:
      ES: {lv_max_kw: {central: 100, unit: kW, source: s}}
"""


def test_minimal_catalogue(tmp_path):
    catalogue = load_catalogue(_write(tmp_path, MINIMAL))
    assert catalogue.version == "test"
    assert catalogue.module_specs() == ()
    with pytest.raises(KeyError):
        catalogue.cost("module_topcon_mono")


@pytest.mark.parametrize("bad, message", [
    ("{low: 3, central: 2, high: 1}", "low <= central <= high"),
    ("{central: 1, source: nowhere}", "unknown source"),
    ("{high: 2}", "central"),
])
def test_invalid_ranges_are_rejected(tmp_path, bad, message):
    body = MINIMAL.replace("{central: 100, unit: kW, source: s}", bad)
    with pytest.raises(ValueError, match=message):
        load_catalogue(_write(tmp_path, body))


def test_base_cycle_is_rejected(tmp_path):
    body = MINIMAL.replace("module_technologies:\n",
                           "module_technologies:\n      a: {base: b}\n      b: {base: a}\n")
    with pytest.raises(ValueError, match="cycle"):
        load_catalogue(_write(tmp_path, body))
