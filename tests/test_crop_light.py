# -*- coding: utf-8 -*-
"""Light on the crop (test 4), the crop catalogue and the 40 % rule (test 5)."""

import numpy as np
import pandas as pd
import pytest

from greenshadow import crop_light
from greenshadow.crop_light import (
    compliance_flags,
    cropped_strips,
    fixed_section,
    ground_light,
    hourly_sun,
    light_summary,
    load_crop_catalogue,
    pareto_front,
    relative_yield,
    tracker_section,
    vertical_section,
)
from greenshadow.parcel_pv import DEFAULT_SYSTEMS, _agronomic_flags, _rank, _scenarios


@pytest.fixture(scope="module")
def sun():
    return hourly_sun(None, latitude_deg=41.67, longitude_deg=0.55)


@pytest.fixture(scope="module")
def crops():
    return load_crop_catalogue()


def _one_sun(altitude, azimuth, dni=800.0, dhi=0.0, month=6):
    return pd.DataFrame({"month": [month], "altitude_deg": [altitude],
                         "azimuth_deg": [azimuth], "dni": [dni], "dhi": [dhi]})


# ------------------------------------------------------------ test 4

def test_transparent_modules_take_nothing(sun):
    section = fixed_section(2.0, 20.0, ((180.0, 1.0),), 4.5, 90.0)
    _, reduction = ground_light(section, 6.0, sun, tau=1.0)
    assert np.abs(reduction).max() < 1e-12


def test_high_flat_panels_take_their_cover(sun):
    # Averaged over the pitch, a high horizontal panel takes its cover of
    # the beam exactly and about that of the sky.
    section = fixed_section(2.0, 0.0, ((180.0, 1.0),), 4.5, 90.0)
    _, reduction = ground_light(section, 6.0, sun)
    assert reduction.mean() == pytest.approx(2.0 / 6.0, abs=0.01)
    _, half = ground_light(section, 6.0, sun, tau=0.5)
    assert half.mean() == pytest.approx(0.5 * reduction.mean(), rel=0.02)


@pytest.mark.parametrize("altitude,azimuth", [(30, 180), (20, 150), (50, 200), (15, 120)])
def test_beam_shadow_matches_pvlib(altitude, azimuth):
    from pvlib.bifacial import utils

    tilt, width, pitch = 30.0, 2.0, 5.0
    section = fixed_section(width * np.cos(np.radians(tilt)), tilt, ((180.0, 1.0),), 1.0, 90.0)
    _, reduction = ground_light(section, pitch, _one_sun(altitude, azimuth), n_strips=2000)
    unshaded = utils._unshaded_ground_fraction(tilt, 180.0, 90.0 - altitude, azimuth,
                                               width / pitch)
    assert reduction.mean() == pytest.approx(1.0 - float(unshaded), abs=0.005)


def test_low_rows_shade_the_strip_between_less_in_summer(sun):
    # Interspace rows: the crop strip between them loses less than the
    # cover, and less in summer, when the sun is high, than over the year.
    plan, pitch = 2.0, 8.0
    section = fixed_section(plan, 30.0, ((180.0, 1.0),), 0.8, 90.0)
    u, year = ground_light(section, pitch, sun)
    _, summer = ground_light(section, pitch, sun, months=[6, 7, 8])
    cropped = cropped_strips(u, pitch, footprint=plan, buffer=0.5)
    year_mean, year_p10 = light_summary(year, cropped)
    summer_mean, _ = light_summary(summer, cropped)
    assert summer_mean < year_mean < plan / pitch
    assert summer_mean <= 0.5 * plan / pitch + 0.01
    assert year_p10 > year_mean


def test_vertical_fences_leave_most_light(sun):
    # Vertical bifacial trials: about 75 % of the light at 8 m, 80 % at 10 m.
    section = vertical_section(0.8, 0.8 + 2 * 1.134, 0.0)
    kept = {}
    for pitch in (8.0, 10.0):
        u, reduction = ground_light(section, pitch, sun)
        mean, _ = light_summary(reduction, cropped_strips(u, pitch, footprint=0.3, buffer=0.5))
        kept[pitch] = 1.0 - mean
    assert 0.68 <= kept[8.0] < kept[10.0] <= 0.85


def test_tracker_backtracks(sun):
    section = tracker_section(2.4, 2.4 + 1.2 * np.sin(np.radians(60)), 0.0, gcr=0.24)
    s_u = np.array([np.cos(np.radians(5)), 0.0])
    s_z = np.array([np.sin(np.radians(5)), 1.0])
    theta = crop_light.tracker_rotation(section, s_u, s_z)
    # At 5 degrees of sun a true tracker would stand near 85 degrees; the
    # backtracking one lies much flatter, and flat at noon.
    assert abs(np.degrees(theta[0])) < 45 and theta[1] == 0.0
    u, reduction = ground_light(section, 10.0, sun)
    assert 0.1 < reduction.mean() < 0.4


def test_calendar_counts(sun):
    section = fixed_section(2.0, 30.0, ((180.0, 1.0),), 0.8, 90.0)
    _, winter = ground_light(section, 8.0, sun, months=[12, 1])
    _, summer = ground_light(section, 8.0, sun, months=[6, 7])
    assert winter.mean() > summer.mean()


# ------------------------------------------------------------ catalogue

def test_catalogue_and_declared_crop(crops):
    # Without a declaration, the land use.
    assert crops.by_use("TA", irrigated=False).key == "cereal"
    assert crops.by_use("TA", irrigated=True).key == "cereal"
    assert crops.by_use("FY").key == "stone_fruit"
    assert crops.by_use("PR").key == "grazing"
    unknown = crops.by_use("IV")
    assert unknown.fallback and unknown.response("central") == crops.default.pessimistic
    assert crops.declared("TA", True) == (crops.crops["cereal"], "land_use")
    # With one, the declared product: barley, nectarine, pear, maize.
    assert crops.declared("TA", product=5)[0].key == "cereal"
    assert crops.declared("FY", product=106) == (crops.crops["stone_fruit"], "declaration")
    assert crops.declared("FY", product=108)[0].key == "apple_pear"
    assert crops.declared("TA", product=4.0)[0].key == "maize"
    # Fallow and forestry map to nothing: the land use stands in.
    assert crops.declared("TA", product=20) == (crops.crops["cereal"], "land_use")
    assert crops.declared("PR", product=358)[0].key == "grazing"
    # A second crop of the year, and a mixed recinto.
    double, _ = crops.declared("TA", product=5, secondary=4)
    assert double.key == "cereal+maize" and double.secondary.key == "maize"
    mixed, _ = crops.declared("TA", product=5, purity=0.4)
    assert mixed.response("central") == crops.crops["cereal"].pessimistic
    assert len(crops.products["ES"]) > 300
    for crop in crops.crops.values():
        low_t, high_s = crop.response("pessimistic")
        assert low_t <= crop.shade_threshold and high_s >= crop.shade_slope
        assert crop.months and set(crop.months) <= set(range(1, 13))


def test_declared_assignment_keeps_the_crop(crops):
    # crop_assignment="declared": a parcel's agrivoltaic scenarios carry its
    # declared crop and no other.
    declared, _ = crops.declared("TA", irrigated=False)
    scenarios = _scenarios(DEFAULT_SYSTEMS, [declared])
    assert {crop.key for _, crop, _ in scenarios if crop is not None} == {"cereal"}
    everything = _scenarios(DEFAULT_SYSTEMS, list(crops.crops.values()))
    assert len({crop.key for _, crop, _ in everything if crop is not None}) > 1


def test_relative_yield():
    reduction = np.array([0.0, 0.1, 0.3, 0.5])
    everywhere = np.ones(4, dtype=bool)
    assert relative_yield(reduction, everywhere, 0.2, 1.0) == pytest.approx(
        np.mean([1.0, 1.0, 0.9, 0.7]))
    assert relative_yield(reduction, np.array([1, 1, 0, 0], bool), 0.2, 1.0) == 1.0


# ------------------------------------------------------------ test 5

def _table(crops):
    """One parcel: a PV field, a profitable overhead layout that breaks the
    rule, and a poorer interspace one that keeps it."""
    rows = [
        dict(scenario="pv_fixed_EW", system="pv_fixed", kind="pv_field", direction="EW",
             energy_mwh=1500.0, npv_eur=400_000.0, crop_area_frac=0.0, ground_cover_ratio=0.45,
             relative_agri_production_low=0.05, clearance_m=0.8, livestock=False),
        dict(scenario="apv_overhead_EW_5m", system="apv_overhead", kind="agrivoltaic",
             direction="EW", energy_mwh=1000.0, npv_eur=200_000.0, crop_area_frac=0.98,
             ground_cover_ratio=0.45, relative_agri_production_low=0.45, clearance_m=4.5,
             livestock=False),
        dict(scenario="apv_interspace_EW_12m", system="apv_interspace", kind="agrivoltaic",
             direction="EW", energy_mwh=500.0, npv_eur=50_000.0, crop_area_frac=0.8,
             ground_cover_ratio=0.15, relative_agri_production_low=0.75, clearance_m=0.8,
             livestock=False),
    ]
    table = pd.DataFrame(rows)
    table["buildable_area_m2"] = 9000.0
    return table


def test_forty_percent_rule_picks_another(crops):
    table = _table(crops)
    _agronomic_flags(table, 10_000.0, frameworks=crop_light.FRAMEWORKS,
                     rules=crops.frameworks, land_loss_framework="cat_2024",
                     module_efficiency=0.23)
    best = _rank(table, "npv")
    assert table.at[best, "scenario"] == "pv_fixed_EW"
    assert table.agri_loss_limit_ok.tolist() == [False, False, True]
    feasible = table[table.feasible]
    chosen = _rank(feasible, "npv")
    assert table.at[chosen, "scenario"] == "apv_interspace_EW_12m"
    # Its land loss: 0.9 of the parcel built, a fifth of that not cropped.
    assert table.at[chosen, "land_loss_parcel_frac"] == pytest.approx(0.18)
    assert table.at[chosen, "compliant_cat_2024"]   # 0.18 <= 0.20 (low supports)
    assert not table.at[chosen, "compliant_din_91434"]   # 0.18 > 0.15
    assert table.at[0, "fv_standard_mwh"] == pytest.approx(1500.0 * 0.20 / 0.23)
    assert table.at[chosen, "fv_ratio"] == pytest.approx(500.0 / (1500.0 * 0.20 / 0.23))
    assert table.pareto.all()   # each is best at something
    assert table.cap_eligible.tolist() == table.agri_loss_limit_ok.tolist()


def test_compliance_flags(crops):
    record = dict(kind="agrivoltaic", relative_agri_production_low=0.7,
                  land_loss_parcel_frac=0.12, laor=0.35, fv_ratio=0.8, clearance_m=4.5)
    flags = compliance_flags(record, rules=crops.frameworks)
    # DIN category I allows 10 % of land lost, not 12 %.
    assert flags == {"compliant_user_40": True, "compliant_cat_2024": True,
                     "compliant_it_2022": True, "compliant_it_2022_advanced": True,
                     "compliant_din_91434": False}
    assert not any(compliance_flags(dict(record, kind="pv_field"),
                                    rules=crops.frameworks).values())
    low = compliance_flags(dict(record, clearance_m=1.0, laor=0.5), rules=crops.frameworks)
    assert not low["compliant_it_2022"] and low["compliant_cat_2024"]


def test_pareto_front():
    table = pd.DataFrame({"energy_mwh": [10, 8, 5, 5], "relative_agri_production_low": [0.5, 0.7, 0.6, np.nan],
                          "npv_eur": [100, 50, 40, 200]})
    assert pareto_front(table).tolist() == [True, True, False, False]


def test_second_crop_is_traced_over_its_own_months(sun, crops):
    from greenshadow.parcel_pv import _traced

    double, _ = crops.declared("TA", product=5, secondary=4)
    section = fixed_section(2.0, 20.0, ((180.0, 1.0),), 4.5, 90.0)
    config = {"transmittance": lambda tech: 0.0, "light_cache": {}, "sun_hours": sun}

    def traced(crop):
        return _traced(DEFAULT_SYSTEMS[2], crop, section, 7.0, config, z_eval=0.0,
                       mask=lambda u: np.ones_like(u, dtype=bool))

    both, barley, maize = traced(double), traced(crops.crops["cereal"]), traced(crops.crops["maize"])
    assert both["relative_crop_yield"] == pytest.approx(
        0.5 * (barley["relative_crop_yield"] + maize["relative_crop_yield"]))
    # The winter crop loses more light under South-tilted tables.
    assert barley["par_reduction_mean"] > maize["par_reduction_mean"]


# ------------------------------------------------------------ F5

def test_agri_priority_rotation_trades_energy_for_light(sun):
    section = tracker_section(2.38, 5.0 + 1.19 * np.sin(np.radians(60)), 0.0, gcr=0.34)
    months = [11, 12, 1, 2, 3, 4, 5, 6]
    tracking = crop_light.tracker_rotation(section, *crop_light._sun_cross(section, sun))
    assert np.allclose(crop_light.agri_priority_rotation(section, sun, months=months,
                                                         fraction=0.0), tracking)
    light, energy = [], []
    for fraction in (0.0, 0.3, 0.6, 1.0):
        theta = crop_light.agri_priority_rotation(section, sun, months=months,
                                                  fraction=fraction)
        _, reduction = ground_light(section, 7.0, sun, months=months, theta=theta)
        light.append(reduction.mean())
        energy.append(crop_light.tracker_energy_factor(section, sun, theta))
    assert energy[0] == pytest.approx(1.0)
    assert np.all(np.diff(light) < 0) and np.all(np.diff(energy) < 0)
    # Outside the crop's months it keeps tracking: never below a third.
    assert energy[-1] > 0.33


def test_agri_priority_meets_the_rule(sun, crops):
    from greenshadow.parcel_pv import DEFAULT_SYSTEMS, _agri_priority, _traced

    system = next(s for s in DEFAULT_SYSTEMS if s.key == "apv_overhead_tracking")
    section = tracker_section(2.38, 5.0 + 1.19 * np.sin(np.radians(60)), 0.0, gcr=0.34)
    cereal = crops.crops["cereal"]
    for built in (0.5, 0.9):
        config = {"transmittance": lambda tech: 0.02, "light_cache": {}, "sun_hours": sun,
                  "built_share": built}

        def trace(theta=None, policy=None):
            return _traced(system, cereal, section, 7.0, config, z_eval=0.0,
                           mask=lambda u: np.ones_like(u, dtype=bool), theta=theta,
                           policy=policy)

        out = _agri_priority(system, cereal, section, 7.0, config, 0.98, trace)
        needed = (1 - 0.4 / built) / 0.98
        assert out["relative_crop_yield_low"] >= needed - 1e-9
        if built == 0.5:
            # Half the parcel built: tracking alone keeps the farm.
            assert out["agri_mode_share"] == 0.0 and out["_energy_factor"] == 1.0
        else:
            assert 0.0 < out["agri_mode_share"] < 1.0 and out["_energy_factor"] < 1.0


def test_semi_transparent_efficiency():
    from greenshadow.parcel_pv import DEFAULT_SYSTEMS, _efficiency_scale

    scale = _efficiency_scale(None)
    assert scale("topcon_mono") == 1.0 and scale("topcon_bifacial") == 1.0
    assert scale("semi_transparent_30") == pytest.approx(0.7)
    new = {s.key for s in DEFAULT_SYSTEMS if s.traced_only}
    assert new == {"apv_overhead_st", "apv_overhead_low", "apv_overhead_tracking",
                   "apv_rows_overhead_st"}
