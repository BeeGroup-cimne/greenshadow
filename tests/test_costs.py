# -*- coding: utf-8 -*-
"""Costs from the PV catalogue: capex, opex, cash flows, rooftop valuation."""

import importlib.util
import math
import pathlib

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from greenshadow.parcel_pv import DEFAULT_SYSTEMS, Economics, project_cashflows
from greenshadow.pv_catalogue import (
    CASES,
    describe_catalogue,
    estimate_capex,
    estimate_opex,
    load_catalogue,
    scale_factor,
)
from greenshadow.rooftop_economics import (
    ROOFTOP_SYSTEMS,
    rooftop_system,
    use_class,
    value_rooftop_scenarios,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def catalogue():
    return load_catalogue()


def _fence(kwp, kwp_per_ha=600.0):
    return 4.0 * math.sqrt(kwp / kwp_per_ha * 10_000.0)


#: The plan's sanity cases (section 5.2): central capex without connection.
SANITY = {
    "residential coplanar 5 kWp": (
        dict(peak_kwp=5, module="module_full_black", structure="structure_roof_coplanar_tile",
             bos="bos_roof", civil="roof_works", labour="labour_roof_residential"),
        (0.9, 1.5)),
    "C&I sheet roof 100 kWp": (
        dict(peak_kwp=100, module="module_topcon_mono", structure="structure_roof_coplanar_sheet",
             bos="bos_roof", civil="roof_works", labour="labour_roof_commercial"),
        (0.50, 0.80)),
    "ground fixed 5 MWp": (
        dict(peak_kwp=5000, module="module_topcon_mono", structure="structure_ground_fixed",
             bos="bos_ground", civil="civil_ground", fence_m=_fence(5000)),
        (0.38, 0.55)),
    "overhead agrivoltaics, arable, 1 MWp": (
        dict(peak_kwp=1000, module="module_topcon_bifacial", structure="structure_overhead_high",
             bos="bos_ground", civil="civil_overhead", monitoring=True),
        (0.85, 1.30)),
    "overhead agrivoltaics, permanent crops, 1 MWp": (
        dict(peak_kwp=1000, module="module_topcon_bifacial", structure="structure_overhead_low",
             bos="bos_ground", civil="civil_overhead", monitoring=True),
        (0.65, 1.0)),
}


def _eur_wp(catalogue, case="central", **kwargs):
    kwargs.setdefault("p_ac_kw", kwargs["peak_kwp"] / 1.25)
    return estimate_capex(catalogue, case=case, **kwargs)["capex_eur"] / (kwargs["peak_kwp"] * 1000)


@pytest.mark.parametrize("name", list(SANITY))
def test_capex_sanity_cases(catalogue, name):
    kwargs, (low, high) = SANITY[name]
    assert low <= _eur_wp(catalogue, **kwargs) <= high


def test_capex_ratios_against_the_italian_guidelines(catalogue):
    """
    Overhead (arable) > overhead (permanent) > ground, as in the Italian
    guidelines (about 1.6 : 1.25 : 1). With 2026 module prices the structure
    weighs more and the ratios come out higher; they are held to a band.
    """
    ground = _eur_wp(catalogue, **{**SANITY["ground fixed 5 MWp"][0], "peak_kwp": 1000,
                                   "fence_m": _fence(1000)})
    high = _eur_wp(catalogue, **SANITY["overhead agrivoltaics, arable, 1 MWp"][0])
    low = _eur_wp(catalogue, **SANITY["overhead agrivoltaics, permanent crops, 1 MWp"][0])
    assert high > low > ground
    assert 1.5 < high / ground < 2.6
    assert 1.2 < low / ground < 1.9


def test_capex_is_monotonic(catalogue):
    base = SANITY["ground fixed 5 MWp"][0]
    by_case = [_eur_wp(catalogue, case=case, **base) for case in CASES]
    assert by_case == sorted(by_case)
    shorter = estimate_capex(catalogue, p_ac_kw=4000, **{**base, "fence_m": 100.0})
    longer = estimate_capex(catalogue, p_ac_kw=4000, **{**base, "fence_m": 5000.0})
    assert longer["capex_eur"] > shorter["capex_eur"]
    # Small plants cost more per Wp.
    small = _eur_wp(catalogue, **{**SANITY["C&I sheet roof 100 kWp"][0], "peak_kwp": 10})
    assert small > _eur_wp(catalogue, **SANITY["C&I sheet roof 100 kWp"][0])
    assert scale_factor(catalogue, 5) > 1 > scale_factor(catalogue, 5000)


def test_capex_items_add_up(catalogue):
    out = estimate_capex(catalogue, peak_kwp=100, p_ac_kw=80, module="module_topcon_mono",
                         structure={"structure_roof_flat_south": 0.5,
                                    "structure_roof_flat_ew": 0.5},
                         bos="bos_roof", grid_eur=1234.0)
    items = sum(value for key, value in out.items() if key != "capex_eur")
    assert out["capex_eur"] == pytest.approx(items)
    assert out["capex_grid_eur"] == 1234.0
    assert out["capex_structure_eur"] == pytest.approx(100_000 * (0.08 + 0.06) / 2)
    # Small string inverters up to 30 kW AC, large ones above.
    small = estimate_capex(catalogue, peak_kwp=20, p_ac_kw=16, module="module_topcon_mono",
                           structure="structure_ground_fixed", bos="bos_ground")
    assert small["capex_inverter_eur"] == pytest.approx(16_000 * 0.055)
    assert out["capex_inverter_eur"] == pytest.approx(80_000 * 0.025)


def test_opex(catalogue):
    opex = estimate_opex(catalogue, peak_kwp=1000, capex_eur=1e6, om="om_ground",
                         om_factor=0.87, monitoring_area_ha=2.0)
    assert opex["opex_om_eur_year"] == pytest.approx(1000 * 11.0 * 0.87)
    assert opex["opex_insurance_eur_year"] == pytest.approx(3500.0)
    assert opex["opex_monitoring_eur_year"] == pytest.approx(200 + 35 * 2)


def test_one_off_costs_in_the_cash_flows():
    economics = Economics()
    base = dict(peak_kwp=100, energy_mwh=150, capex_eur=50_000, opex_eur_year=1500,
                agri_delta_eur_year=0.0, economics=economics)
    plain = project_cashflows(**base)
    replaced = project_cashflows(**base, one_off_eur={13: 2000.0})
    assert plain["npv_eur"] - replaced["npv_eur"] == pytest.approx(
        2000.0 / (1 + economics.discount_rate) ** 13)
    assert replaced["lcoe_eur_mwh"] > plain["lcoe_eur_mwh"]
    assert replaced["cashflows"][13] == pytest.approx(plain["cashflows"][13] - 2000.0)


def test_every_parcel_system_is_costed(catalogue):
    for system in DEFAULT_SYSTEMS:
        items = system.cost_items(catalogue)
        assert items["structure"] in catalogue.costs
        assert items["civil"] in catalogue.costs
        assert items["module"] in catalogue.costs
    overhead = next(s for s in DEFAULT_SYSTEMS if s.key == "apv_overhead").cost_items(catalogue)
    assert overhead["civil"] == "civil_overhead" and overhead["monitoring"]
    assert overhead["om_factor"] == pytest.approx(0.87)
    field = next(s for s in DEFAULT_SYSTEMS if s.key == "pv_fixed").cost_items(catalogue)
    assert field["fenced"] and not field["monitoring"]


def test_describe_catalogue(catalogue):
    table = describe_catalogue(catalogue)
    assert set(table.system) == ({s.key for s in DEFAULT_SYSTEMS}
                                 | {s.key for s in ROOFTOP_SYSTEMS})
    assert (table.capex_eur_wp_low <= table.capex_eur_wp_central).all()
    assert (table.capex_eur_wp_central <= table.capex_eur_wp_high).all()


def test_catalogue_table_is_up_to_date():
    spec = importlib.util.spec_from_file_location(
        "build_catalogue_table", ROOT / "helpers" / "build_catalogue_table.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.OUTPUT.read_text(encoding="utf-8") == module.render(load_catalogue()), \
        "run helpers/build_catalogue_table.py"


# ------------------------------------------------------------------ roofs

def test_rooftop_systems():
    assert use_class("1_residential") == "residential"
    assert use_class("2_agriculture") == "agriculture"
    assert use_class("4_2_retail") == "services"
    assert use_class(None) is None
    assert rooftop_system("coplanar", "sheet").key == "roof_coplanar_sheet"
    assert rooftop_system("tent", "tile").key == "roof_flat_ew"


def _roof_plan():
    """Two buildings of 10 kWp: one pitched, one flat half rack, half tent."""
    modules = gpd.GeoDataFrame({
        "scenario": ["coplanar"] * 2 + ["best"] * 2,
        "part_id": ["a", "a", "b", "b"],
        "mount": ["coplanar", "coplanar", "rack", "tent"],
        "peak_kw": [5.0, 5.0, 5.0, 5.0],
    }, geometry=[box(0, 0, 1, 1)] * 4)
    summary = pd.DataFrame({
        "scenario": ["coplanar", "best"], "part_id": ["a", "b"],
        "peak_kw": [10.0, 10.0], "p_ac_kw": [8.0, 8.0], "energy_kwh": [14_000.0, 14_500.0],
    })
    return modules, summary


def test_rooftop_valuation(catalogue):
    modules, summary = _roof_plan()
    homes = value_rooftop_scenarios(modules, summary)
    farm = value_rooftop_scenarios(modules, summary,
                                   building_uses={"a": "2_agriculture", "b": "3_industrial"})
    assert homes.roof_cover.tolist() == ["tile", "tile"]
    assert farm.roof_cover.tolist() == ["sheet", "sheet"]
    assert homes.rooftop_systems.tolist() == ["roof_coplanar_tile",
                                              "roof_flat_ew+roof_flat_south"]
    # A sheeted farm roof, commercial labour and plain modules cost less.
    assert farm.capex_eur.iloc[0] < homes.capex_eur.iloc[0]
    assert farm.capex_structure_eur.iloc[0] == pytest.approx(10_000 * 0.04)
    assert homes.capex_structure_eur.iloc[1] == pytest.approx(10_000 * (0.08 + 0.06) / 2)
    for frame in (homes, farm):
        assert (frame.capex_eur_low < frame.capex_eur).all()
        assert (frame.capex_eur < frame.capex_eur_high).all()
        assert (frame.lcoe_eur_mwh_low < frame.lcoe_eur_mwh).all()
        assert frame.lcoe_eur_mwh.between(30, 150).all()
        assert "npv_eur" not in frame
