# -*- coding: utf-8 -*-
"""The loss chain and the site factors (greenshadow.site_factors)."""

import os
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from greenshadow.dimensionate import PVModuleSpec, plan_pv_strings_in_buildings
from greenshadow.site_factors import (
    LossModel,
    annual_i2r_ratio,
    cable_loss,
    compute_site_loss_factors,
    fallback_site_factors,
    loss_chain,
    resolve_energy_factors,
    site_factors_for,
    size_cable,
)

LLEIDA = (41.67, 0.57)
# hypercadaster_ES >= 1.7.1 keys its cache by mode (the older name is renamed).
ALPICAT_WEATHER = next(
    (path for path in (f"/mnt/data2/greenshadow/weather/weather_2023-01-01 00:00:00~"
                       f"2023-12-31 00:00:00_42.0_0.0_41.0_1.0_ts{suffix}.parquet"
                       for suffix in ("_instantaneous", ""))
     if os.path.exists(path)), "")


# ------------------------------------------------------------------ cables

def test_dc_cable_textbook_case():
    # 10 kW at 600 V, 50 m away on 10 mm2 copper: R = 0.0225 * 50 / 10.
    result = cable_loss(10_000.0, 50.0, 600.0, 10.0)
    assert result["resistance_ohm"] == pytest.approx(0.1125)
    assert result["current_a"] == pytest.approx(10_000.0 / 600.0)
    assert result["loss_frac"] == pytest.approx(2 * 0.1125 * (10_000 / 600) ** 2 / 10_000)
    assert result["voltage_drop_frac"] == pytest.approx(result["loss_frac"])


def test_three_phase_cable():
    # 100 kW at 400 V over 100 m of 95 mm2 aluminium.
    result = cable_loss(100_000.0, 100.0, 400.0, 95.0, material="aluminium", phases=3)
    resistance = 0.036 * 100.0 / 95.0
    assert result["loss_frac"] == pytest.approx(resistance * 100_000.0 / 400.0 ** 2)
    assert result["current_a"] == pytest.approx(100_000.0 / (np.sqrt(3) * 400.0))


def test_size_cable_is_the_smallest_that_complies():
    sized = size_cable(10_000.0, 50.0, 600.0, max_drop=0.015)
    assert sized["voltage_drop_frac"] <= 0.015
    smaller = [s for s in (1.5, 2.5, 4, 6, 10) if s < sized["section_mm2"]]
    for section in smaller:
        assert cable_loss(10_000.0, 50.0, 600.0, section)["voltage_drop_frac"] > 0.015
    # Longer runs never take a thinner cable.
    longer = size_cable(10_000.0, 150.0, 600.0, max_drop=0.015)
    assert longer["section_mm2"] >= sized["section_mm2"]
    with pytest.raises(ValueError):
        size_cable(10_000_000.0, 5_000.0, 400.0)


def test_annual_i2r_ratio():
    assert annual_i2r_ratio(np.full(10, 0.5)) == pytest.approx(0.5)
    assert annual_i2r_ratio(np.zeros(3)) == 0.0


# ------------------------------------------------------------- loss model

def test_loss_model_reads_the_catalogue():
    values = LossModel().resolved()
    assert values["soiling"] == pytest.approx(0.02)
    assert LossModel(agricultural=True).resolved()["soiling"] == pytest.approx(0.03)
    assert values["inverter_efficiency"] == pytest.approx(0.983)
    assert LossModel(inverter_class="string_small").resolved()["inverter_efficiency"] == pytest.approx(0.975)
    assert LossModel(soiling=0.05).resolved()["soiling"] == 0.05
    assert (LossModel().resolved(bifacial=True)["mismatch"]
            == pytest.approx(values["mismatch"] + 0.005))
    assert LossModel().resolved(tracker=True)["availability"] == pytest.approx(0.985)


def test_grid_terms_only_above_low_voltage():
    losses = LossModel()
    assert losses.grid_factor(100.0)[0] == 1.0
    factor, terms = losses.grid_factor(500.0)
    assert factor == pytest.approx((1 - terms["transformer"]) * (1 - terms["mv_line"]))
    assert factor < 1.0


def test_cases_order_the_performance_ratio():
    row = fallback_site_factors().iloc[0]
    pr = {case: loss_chain(LossModel(case=case), row)["pr_equivalent"]
          for case in ("low", "central", "high")}
    assert pr["low"] > pr["central"] > pr["high"]


def test_performance_ratio_is_deprecated_but_honoured():
    with pytest.warns(DeprecationWarning):
        factors = resolve_energy_factors(losses=LossModel(), performance_ratio=0.8)
    assert factors.legacy
    assert factors.plant("fixed", 30.0, 180.0) == 0.8
    assert factors.grid(5_000.0)[0] == 1.0


# ------------------------------------------------------------ site factors

def _synthetic_weather(year=2023):
    """A year of Lleida-like weather: clear sky dimmed by cloud, mild climate."""
    import pvlib

    times = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="1h", tz="UTC")
    location = pvlib.location.Location(*LLEIDA)
    clear = location.get_clearsky(times + pd.Timedelta(minutes=-30), model="ineichen")
    rng = np.random.default_rng(0)
    cloud = np.clip(rng.normal(0.8, 0.25, len(times)), 0.1, 1.0)
    day = times.dayofyear.to_numpy()
    hour = times.hour.to_numpy()
    temperature = (15.0 - 9.0 * np.cos(2 * np.pi * (day - 15) / 365.0)
                   + 6.0 * np.sin(2 * np.pi * (hour - 9) / 24.0))
    return pd.DataFrame({
        "time": times,
        "GHI": clear["ghi"].to_numpy() * cloud,
        "airTemperature": temperature,
        "windSpeed": np.full(len(times), 2.0),
        "surfacePressure": np.full(len(times), 98_000.0),
    })


@pytest.fixture(scope="module")
def synthetic_factors():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compute_site_loss_factors(_synthetic_weather(), *LLEIDA, years=2023)


def test_site_factor_table(synthetic_factors):
    table = synthetic_factors
    assert {"fixed", "single_axis", "dual_axis", "vertical_EW", "vertical_NS"} <= set(table.mounting)
    assert table.f_iam.between(0.85, 1.0).all()
    assert table.l_clip.between(0.0, 0.05).all()
    # Under 1: a cable sized at rated power loses less over a year; a
    # North face that never gets near it loses far less.
    assert table.dc_i2r_ratio.between(0.0, 1.0, inclusive="neither").all()
    south = site_factors_for(table, "fixed", 32.0, 175.0)
    assert south.tilt_deg == 30.0 and south.azimuth_deg == 180.0
    assert 0.4 < south.dc_i2r_ratio < 0.7
    # A module with one side against the roof runs hotter.
    roof = site_factors_for(table, "fixed", 30.0, 180.0, thermal="semi_integrated")
    assert roof.f_temp < south.f_temp
    # The dual-axis tracker always faces the sun.
    assert site_factors_for(table, "dual_axis").f_iam > south.f_iam


def test_performance_ratio_in_range(synthetic_factors):
    field = loss_chain(LossModel(agricultural=True),
                       site_factors_for(synthetic_factors, "fixed", 30.0, 180.0),
                       p_ac_kw=5_000.0)
    roof = loss_chain(LossModel(inverter_class="string_small"),
                      site_factors_for(synthetic_factors, "fixed", 30.0, 180.0,
                                       thermal="semi_integrated"))
    # The synthetic year is dimmer and cooler than Lleida's: loose bounds
    # here, the plan's acceptance ranges on the real weather below.
    assert 0.76 <= field["pr_equivalent"] <= 0.87
    assert 0.74 <= roof["pr_equivalent"] <= 0.86
    assert roof["pr_equivalent"] < loss_chain(
        LossModel(inverter_class="string_small"),
        site_factors_for(synthetic_factors, "fixed", 30.0, 180.0))["pr_equivalent"]


def test_without_temperature_falls_back():
    weather = _synthetic_weather().drop(columns=["airTemperature"])
    with pytest.warns(UserWarning, match="airTemperature"):
        table = compute_site_loss_factors(weather, *LLEIDA, years=2023,
                                          mountings=("dual_axis",))
    assert table.f_temp.iloc[0] == pytest.approx(0.95)


@pytest.mark.skipif(not os.path.exists(ALPICAT_WEATHER), reason="no Alpicat weather on disk")
def test_alpicat_temperature_factor():
    weather = pd.read_parquet(ALPICAT_WEATHER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = compute_site_loss_factors(weather, *LLEIDA, years=2023,
                                          mountings=("fixed",))
    rack = site_factors_for(table, "fixed", 30.0, 180.0)
    assert 0.92 < rack.f_temp < 0.97
    assert 0.4 < rack.dc_i2r_ratio < 0.7
    # Acceptance ranges of the plan (section 3): a fixed South 30 field and
    # a residential coplanar roof.
    field = loss_chain(LossModel(agricultural=True), rack, p_ac_kw=5_000.0)
    assert 0.78 <= field["pr_equivalent"] <= 0.85
    for tilt, azimuth in ((30.0, 180.0), (20.0, 135.0), (30.0, 225.0)):
        roof = loss_chain(LossModel(inverter_class="string_small"),
                          site_factors_for(table, "fixed", tilt, azimuth,
                                           thermal="semi_integrated"))
        # 0.83 before the temperature was read at its own hour rather than
        # half an hour early with the GHI (shader.HOUR_MEAN_COLUMNS): +0.17 %.
        assert 0.75 <= roof["pr_equivalent"] <= 0.835


@pytest.mark.skipif(not os.path.exists(ALPICAT_WEATHER), reason="no Alpicat weather on disk")
def test_alpicat_temperature_at_its_stamp():
    # ERA5-Land's temperature and wind are the values at the stamp; only the
    # hour means (GHI) move to the middle of the hour before it. Read half an
    # hour early with them, the panels ran warmer: the factor was 0.17 % lower.
    from greenshadow import shader

    weather = pd.read_parquet(ALPICAT_WEATHER)
    assert not shader._weather_is_averaged(weather)
    tables = {}
    original = shader._attach_weather
    try:
        for averaged in (False, True):
            shader._attach_weather = (lambda *a, _averaged=averaged, **k:
                                      original(*a, averaged=_averaged, **k))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                tables[averaged] = compute_site_loss_factors(
                    weather, *LLEIDA, years=2023, mountings=("fixed",))
    finally:
        shader._attach_weather = original
    new, old = (site_factors_for(tables[a], "fixed", 30.0, 180.0).f_temp for a in (False, True))
    assert 0.001 < new / old - 1.0 < 0.003


# ----------------------------------------------------- rooftop planner

def _flat_roof(tmp_path):
    """A 12 x 12 m flat roof over a constant fourier_poa basis."""
    transform = from_origin(300_000.0, 4_600_020.0, 0.5, 0.5)
    bands = np.stack([np.full((40, 40), v, dtype=np.float32)
                      for v in (1_200_000.0, 0.0, -400_000.0, 500_000.0, 1_750_000.0)])
    path = tmp_path / "basis.tif"
    with rasterio.open(path, "w", driver="GTiff", width=40, height=40, count=5,
                       dtype="float32", crs="EPSG:25831", transform=transform) as dst:
        dst.write(bands)
    planes = gpd.GeoDataFrame(
        {"part_id": ["b1"], "plane_id": [0], "tilt_deg": [0.0], "azimuth_deg": [180.0]},
        geometry=[box(300_004.0, 4_600_004.0, 300_016.0, 4_600_016.0)], crs="EPSG:25831")
    return planes, str(path)


def _plan(planes, basis, **kwargs):
    return plan_pv_strings_in_buildings(
        planes, poa_basis_path=basis, modules=(PVModuleSpec("1.78x1.14", 1.78, 1.14),),
        module_efficiency=0.21, flat_tilts=(0, 20), latitude_deg=41.67, n_workers=1,
        **kwargs)


def test_rooftop_legacy_performance_ratio(tmp_path):
    planes, basis = _flat_roof(tmp_path)
    with pytest.warns(DeprecationWarning):
        modules, summary = _plan(planes, basis, performance_ratio=0.80)
    ratio = modules.energy_kwh / (modules.poa_kwh_m2 * modules.area_m2 * 0.21)
    assert np.allclose(ratio, 0.80)
    assert np.allclose(summary.pr_equivalent, 0.80)
    assert summary.loss_soiling.isna().all()


def test_rooftop_loss_chain(tmp_path, synthetic_factors):
    planes, basis = _flat_roof(tmp_path)
    modules, summary = _plan(planes, basis, site_factors=synthetic_factors)
    ratio = modules.energy_kwh / (modules.poa_kwh_m2 * modules.area_m2 * 0.21)
    assert np.allclose(ratio, modules.pr_equivalent)
    assert summary.pr_equivalent.between(0.75, 0.87).all()
    assert (summary.p_ac_kw < 100).all() and (summary.loss_transformer == 0).all()
    assert summary.loss_temperature.gt(0).all()
    # Same layout as the legacy run: only the energy changes.
    with pytest.warns(DeprecationWarning):
        legacy, _ = _plan(planes, basis, performance_ratio=0.80)
    assert len(legacy) == len(modules)


def test_rooftop_tents(tmp_path, synthetic_factors):
    planes, basis = _flat_roof(tmp_path)
    # Ridges along the meridian, as before the tents followed the building.
    modules, summary = _plan(planes, basis, site_factors=synthetic_factors, tent_tilts=(10,),
                             flat_azimuth_deg=180.0)
    assert "tent_10" in set(summary.scenario)
    tents = modules[modules.scenario == "tent_10"]
    assert (tents["mount"] == "tent").all()
    counts = tents.azimuth_deg.value_counts()
    assert set(counts.index) == {90.0, 270.0} and counts[90.0] == counts[270.0]
    # Each East face lies East of its West twin and shares the ridge with it.
    east = tents[tents.azimuth_deg == 90.0].geometry.iloc[0]
    west = tents[tents.azimuth_deg == 270.0].geometry.iloc[0]
    assert east.centroid.x > west.centroid.x
    assert east.intersection(west).length > 0
    assert np.isclose(tents.tilt_deg, 10.0).all()
    without, _ = _plan(planes, basis, site_factors=synthetic_factors, tent_tilts=())
    assert "tent_10" not in set(without.scenario)


def test_row_shadow_factor():
    from greenshadow.dimensionate import row_shadow_factor, solar_min_altitude
    noon = 1.0 / np.tan(np.radians(solar_min_altitude(41.67)))
    assert np.isclose(row_shadow_factor(41.67, 180.0, hours=0.0), noon)
    # Four hours clear need more room than noon, and more still for a row
    # turned towards the morning sun.
    south = row_shadow_factor(41.67, 180.0)
    assert noon < south < row_shadow_factor(41.67, 135.0)
    # The share of a flat roof the spacing takes: ICAEN's table 4.2 (20, 33,
    # 49, 62 % at 5, 10, 20, 35 deg), within a few points.
    for tilt, icaen in ((5, 0.20), (10, 0.33), (20, 0.49), (35, 0.62)):
        rise = np.sin(np.radians(tilt)) * row_shadow_factor(41.5, 180.0)
        assert abs(rise / (np.cos(np.radians(tilt)) + rise) - icaen) < 0.035


def test_rooftop_racks_follow_the_building(tmp_path, synthetic_factors):
    from shapely.affinity import rotate
    planes, basis = _flat_roof(tmp_path)
    # Turned 20 deg anticlockwise: its sides face 340, 70, 160 and 250.
    planes["geometry"] = [rotate(planes.geometry.iloc[0], 20.0, origin="centroid")]
    modules, summary = _plan(planes, basis, site_factors=synthetic_factors, tent_tilts=(10,))
    racks = modules[modules.scenario == "rack_20"]
    assert len(racks) and np.allclose(racks.azimuth_deg, 160.0)
    tents = modules[modules.scenario == "tent_10"]
    faces = {round(a) % 360 for a in tents.azimuth_deg}
    assert faces in ({70, 250}, {160, 340})
    # Due South when fixed.
    fixed, _ = _plan(planes, basis, site_factors=synthetic_factors, flat_azimuth_deg=180.0)
    assert np.allclose(fixed[fixed.scenario == "rack_20"].azimuth_deg, 180.0)


def test_rooftop_facade_band(tmp_path, synthetic_factors):
    planes, basis = _flat_roof(tmp_path)
    modules, _ = _plan(planes, basis, site_factors=synthetic_factors, setback_m=0.0,
                       facade_clear_fraction=0.10, flat_azimuth_deg=180.0)
    # 10 % of a 12 m square is a band 0.31 m wide.
    inner = planes.geometry.iloc[0].buffer(-0.30, join_style="mitre")
    assert modules.geometry.within(inner).all()
    wide, _ = _plan(planes, basis, site_factors=synthetic_factors, setback_m=0.0,
                    facade_clear_fraction=0.0, flat_azimuth_deg=180.0)
    assert not wide.geometry.within(inner).all()


def test_rooftop_north_faces(tmp_path, synthetic_factors):
    transform = from_origin(300_000.0, 4_600_020.0, 0.5, 0.5)
    path = tmp_path / "total.tif"
    with rasterio.open(path, "w", driver="GTiff", width=40, height=40, count=2,
                       dtype="float32", crs="EPSG:25831", transform=transform) as dst:
        dst.write(np.stack([np.full((40, 40), v, dtype=np.float32)
                            for v in (200_000.0, 100_000.0)]))
    planes = gpd.GeoDataFrame(
        {"part_id": ["gentle", "steep"], "plane_id": [0, 0], "tilt_deg": [20.0, 35.0],
         "azimuth_deg": [0.0, 0.0]},
        geometry=[box(300_002.0, 4_600_002.0, 300_009.0, 4_600_018.0),
                  box(300_011.0, 4_600_002.0, 300_018.0, 4_600_018.0)], crs="EPSG:25831")
    plan = dict(annual_energy_path=str(path), modules=(PVModuleSpec("1.78x1.14", 1.78, 1.14),),
                module_efficiency=0.21, latitude_deg=41.67, n_workers=1,
                site_factors=synthetic_factors)
    _, summary = plan_pv_strings_in_buildings(planes, **plan)
    assert set(summary.part_id) == {"gentle"}
    _, summary = plan_pv_strings_in_buildings(planes, allowed_azimuth_range=None, **plan)
    assert set(summary.part_id) == {"gentle", "steep"}

def test_elevation_bands():
    # The upper band's air is 6 K cooler: its panels lose less to heat.
    from greenshadow.site_factors import EnergyFactors, compute_banded_site_loss_factors

    low = _synthetic_weather()
    high = low.assign(airTemperature=low["airTemperature"] - 6.0)
    bands = [dict(elevation_m=900.0, latitude_deg=LLEIDA[0], longitude_deg=LLEIDA[1],
                  share=0.2, weather=high),
             dict(elevation_m=100.0, latitude_deg=LLEIDA[0], longitude_deg=LLEIDA[1],
                  share=0.8, weather=low)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = compute_banded_site_loss_factors(bands, years=2023, mountings=("dual_axis",))
    assert table["elevation_m"].tolist() == [100.0, 900.0]
    factors = EnergyFactors(LossModel(), table)
    assert factors.bands == [100.0, 900.0]
    assert factors.elevation_m == 100.0                       # the largest share
    assert factors.at(None) is factors and factors.at(np.nan) is factors
    assert factors.at(420.0) is factors
    upper = factors.at(700.0)
    assert upper.elevation_m is None and upper.bands == []
    gain = upper.plant("dual_axis") / factors.plant("dual_axis") - 1.0
    assert 0.015 < gain < 0.04                                # ~0.35 %/K
    # One band, or no bands: the factors themselves.
    single = EnergyFactors(LossModel(), table[table.elevation_m == 100.0])
    assert single.at(900.0) is single


def test_rooftop_elevation_band(tmp_path):
    # A building takes the band of its planes' elevation_m: up the hill its
    # modules run cooler and deliver more.
    from greenshadow.site_factors import compute_banded_site_loss_factors

    low = _synthetic_weather()
    bands = [dict(elevation_m=elevation, latitude_deg=LLEIDA[0], longitude_deg=LLEIDA[1],
                  share=share, weather=low.assign(airTemperature=low["airTemperature"] - dt))
             for elevation, share, dt in ((100.0, 0.8, 0.0), (900.0, 0.2, 6.0))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = compute_banded_site_loss_factors(bands, years=2023)
    planes, basis = _flat_roof(tmp_path)
    out = {}
    for elevation in (120.0, 880.0):
        _, summary = _plan(planes.assign(elevation_m=elevation), basis, site_factors=table)
        out[elevation] = summary.set_index("scenario").pr_equivalent
    assert (out[880.0] > out[120.0] * 1.015).all()
    _, summary = _plan(planes, basis, site_factors=table)          # no elevation: the main band
    assert np.allclose(summary.set_index("scenario").pr_equivalent, out[120.0])
