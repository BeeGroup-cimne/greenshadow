# -*- coding: utf-8 -*-
"""
greenshadow.site_factors

The losses between the plane-of-array irradiation and the energy delivered at
the connection point, replacing the single ``performance_ratio`` of the roof
and parcel planners:

    E_ac = H_poa · A_mod · η_STC
           · (1 - l_soiling) · f_IAM · f_temp · (1 - l_LID) · (1 - l_mismatch)
           · (1 - l_dc_cable) · η_inv · (1 - l_clip)
           · (1 - l_ac_cable) · (1 - l_trafo) · (1 - l_mv_line) · availability

``H_poa`` is the annual POA the irradiance bases already give per pixel,
shading and bifacial gain included. The factors that depend on the hour -
incidence angle, cell temperature, inverter clipping and the I²R losses of the
cables, which grow with the square of the power - are worked out once per run
and per orientation class with pvlib, on the hourly weather at an unshaded
reference point (``compute_site_loss_factors``), and applied to every pixel as
ratios. Nothing is simulated hour by hour per module.

Every constant - soiling, LID, mismatch, inverter efficiency, the cable loss
targets, transformer and line - comes from the PV catalogue
(``greenshadow.pv_catalogue``) in the variant ``LossModel.case``, and any of
them can be overridden. The transformer and the medium-voltage line only count
for a plant connected above the low-voltage limit of its country's grid rules,
so they are applied to the plant's total (``LossModel.grid_factor``), not to
each module.

Plan and status: ``docs/pv_systems_costs_agrivoltaics_plan.md`` (sections 3
and 4).
"""

import warnings
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

try:
    from .pv_catalogue import load_catalogue
except ImportError:  # running from a checkout without the package installed
    from greenshadow.pv_catalogue import load_catalogue


#: Fixed orientations are grouped in classes this wide: a roof at 23 degrees
#: facing 160 takes the factors of the 20-degree, South-facing class.
TILT_STEP_DEG = 10.0
AZIMUTH_STEP_DEG = 45.0

#: Mountings the factors are worked out for. ``vertical_EW`` is a bifacial
#: fence on North-South rows (faces East and West), ``vertical_NS`` one on
#: East-West rows (faces South and North).
MOUNTINGS = ("fixed", "single_axis", "dual_axis", "vertical_EW", "vertical_NS")

#: Thermal classes (``thermal_u`` in the catalogue) by roof mounting: a module
#: flush with a roof is cooled from one side only.
ROOF_THERMAL = {"coplanar": "semi_integrated", "rack": "free_standing",
                "tent": "semi_integrated"}

#: The loss terms, in the order of the chain.
LOSS_TERMS = ("soiling", "iam", "temperature", "lid", "mismatch", "dc_cable",
              "inverter", "clipping", "ac_cable", "transformer", "mv_line",
              "availability")

#: The terms that only apply to a plant connected above low voltage.
GRID_TERMS = ("transformer", "mv_line")

#: Export limits, as a share of the plant's AC rating, at which
#: ``compute_site_loss_factors`` measures how much of the AC energy is kept
#: (``export_kept_<percent>`` columns; ``export_kept`` interpolates).
EXPORT_CAPS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

#: The same without weather: fixed South 30 degrees at Lleida, ERA5 2023.
EXPORT_KEPT_FALLBACK = (0.040, 0.095, 0.181, 0.338, 0.478, 0.602, 0.709, 0.803, 0.879, 0.939, 0.980)


# ============================================================
# LOSS MODEL
# ============================================================

@dataclass(frozen=True)
class LossModel:
    """
    Where the loss constants come from, and the design choices they depend on.

    Every constant left as None is read from the catalogue (``catalogue``, a
    YAML path, or the default one) in variant ``case`` - "low", "central" or
    "high" of each range, so "high" is the lossy end. A number overrides it.

    ``agricultural`` raises soiling to the dust of tillage. ``module_tech``
    names the catalogue technology that gives the temperature coefficient and
    LID. ``dc_ac_ratio`` and ``inverter_class`` ("hybrid_small",
    ``"string_small"``, ``"string_large"``, ``"central"``) set clipping and
    inverter efficiency; ``"auto"`` takes small string inverters up to the
    catalogue's ``design.inverter_small_max_kw`` of AC and large ones above,
    decided per plant (``plant_factor``). ``country`` picks the grid rules whose low-voltage
    limit decides whether the transformer and the medium-voltage line count.
    """

    case: str = "central"
    catalogue: str = None
    module_tech: str = "topcon_mono"
    inverter_class: str = "string_large"
    dc_ac_ratio: float = 1.25
    agricultural: bool = False
    country: str = "ES"
    soiling: float = None
    lid: float = None
    mismatch: float = None
    dc_cable_stc: float = None
    ac_cable_stc: float = None
    inverter_efficiency: float = None
    transformer: float = None
    mv_line: float = None
    availability: float = None

    def with_(self, **changes):
        """A copy with ``changes``."""
        return replace(self, **changes)

    def _catalogue(self):
        return load_catalogue(self.catalogue)

    def _loss(self, key):
        return self._catalogue().loss(key, self.case)

    def resolved(self, *, bifacial=False, tracker=False):
        """
        Every constant of the chain as a number: ``{term: value}``, losses as
        fractions lost and ``inverter_efficiency`` / ``availability`` as
        fractions kept.
        """
        catalogue = self._catalogue()
        tech = catalogue.module_technologies[self.module_tech]
        mismatch = self.mismatch if self.mismatch is not None else self._loss("mismatch")
        if bifacial and self.mismatch is None:
            mismatch += self._loss("mismatch_bifacial_extra")
        if self.inverter_efficiency is not None:
            inverter = self.inverter_efficiency
        else:
            klass = "string_small" if self.inverter_class == "auto" else self.inverter_class
            inverter = self._loss(f"inverter_efficiency_{klass}")
        if self.availability is not None:
            availability = self.availability
        else:
            availability = self._loss("availability_tracker" if tracker else "availability_fixed")

        def pick(value, key):
            return value if value is not None else self._loss(key)

        return {
            "soiling": pick(self.soiling,
                            "soiling_agricultural" if self.agricultural else "soiling"),
            "lid": self.lid if self.lid is not None else tech.lid_loss.pick(self.case),
            "mismatch": mismatch,
            "dc_cable_stc": pick(self.dc_cable_stc, "dc_cable_target_stc"),
            "ac_cable_stc": pick(self.ac_cable_stc, "ac_cable_target_stc"),
            "inverter_efficiency": inverter,
            "transformer": pick(self.transformer, "transformer"),
            "mv_line": pick(self.mv_line, "mv_line"),
            "availability": availability,
            "gamma_pmp": tech.gamma_pmp.pick(self.case) / 100.0,
            "efficiency": tech.efficiency.pick(self.case),
        }

    def lv_max_kw(self):
        """The AC power above which a plant connects in medium voltage."""
        rules, _ = self._catalogue().grid_rules(self.country)
        return rules["lv_max_kw"].pick(self.case)

    def grid_factor(self, p_ac_kw):
        """
        ``(factor, {"transformer": l, "mv_line": l})`` for a plant of
        ``p_ac_kw``: 1 and zeros at low voltage.
        """
        if p_ac_kw is None or not p_ac_kw > self.lv_max_kw():
            return 1.0, {"transformer": 0.0, "mv_line": 0.0}
        values = self.resolved()
        terms = {"transformer": values["transformer"], "mv_line": values["mv_line"]}
        return (1.0 - terms["transformer"]) * (1.0 - terms["mv_line"]), terms

    def plant_factor(self, p_ac_kw):
        """
        ``(factor, terms)``: what a plant of ``p_ac_kw`` changes on the chain
        its modules were valued with - the transformer and line above low
        voltage, and with ``inverter_class="auto"`` the large inverters'
        better efficiency above the small ones' limit (``terms["inverter"]``
        is then the plant's own inverter loss).
        """
        factor, terms = self.grid_factor(p_ac_kw)
        if (self.inverter_class == "auto" and self.inverter_efficiency is None
                and p_ac_kw is not None):
            catalogue = self._catalogue()
            small = p_ac_kw <= catalogue.design_rule("inverter_small_max_kw", self.case)
            klass = "string_small" if small else "string_large"
            efficiency = self._loss(f"inverter_efficiency_{klass}")
            factor *= efficiency / self._loss("inverter_efficiency_string_small")
            terms["inverter"] = 1.0 - efficiency
        return factor, terms


def loss_chain(losses, factors, *, bifacial=False, tracker=False, p_ac_kw=None):
    """
    The loss chain for one orientation: ``{"loss_<term>": fraction lost, ...,
    "plant_factor": ..., "grid_factor": ..., "pr_equivalent": ...}``.

    ``factors`` is a row of ``compute_site_loss_factors`` (or a mapping with
    its ``f_iam``, ``f_temp``, ``l_clip``, ``dc_i2r_ratio`` and
    ``ac_i2r_ratio``). ``plant_factor`` is everything up to the inverter's AC
    output and the AC cable, applied per module; ``grid_factor`` the
    transformer and line, applied to the plant of ``p_ac_kw``;
    ``pr_equivalent`` their product - the performance ratio the chain is
    worth, measured on the module's STC power and its POA.
    """
    values = losses.resolved(bifacial=bifacial, tracker=tracker)
    terms = {
        "soiling": values["soiling"],
        "iam": 1.0 - float(factors["f_iam"]),
        "temperature": 1.0 - float(factors["f_temp"]),
        "lid": values["lid"],
        "mismatch": values["mismatch"],
        "dc_cable": values["dc_cable_stc"] * float(factors["dc_i2r_ratio"]),
        "inverter": 1.0 - values["inverter_efficiency"],
        "clipping": float(factors["l_clip"]),
        "ac_cable": values["ac_cable_stc"] * float(factors["ac_i2r_ratio"]),
        "availability": 1.0 - values["availability"],
    }
    plant = float(np.prod([1.0 - terms[t] for t in terms]))
    grid, grid_terms = losses.grid_factor(p_ac_kw)
    terms.update(grid_terms)
    out = {f"loss_{term}": terms[term] for term in LOSS_TERMS}
    out.update(plant_factor=plant, grid_factor=grid, pr_equivalent=plant * grid)
    return out


# ============================================================
# CABLES
# ============================================================

def cable_loss(power_w, length_m, voltage_v, section_mm2, *, material="copper",
               phases=1, cos_phi=1.0, catalogue=None):
    """
    Joule loss and voltage drop of a cable run at ``power_w``.

    ``phases=1`` is a DC (or single-phase) circuit of ``length_m`` there and
    back: ΔP/P = 2·R·I/V. ``phases=3`` is a three-phase line at line voltage
    ``voltage_v``: ΔP/P = R·P/(V²·cos²φ). ``R = ρ·L/S`` per conductor, with
    ρ at operating temperature from the catalogue.

    Returns ``{"resistance_ohm", "current_a", "loss_frac", "voltage_drop_frac"}``.
    """
    rho = load_catalogue(catalogue).cable_resistivity[material].central
    resistance = rho * length_m / section_mm2
    if phases == 1:
        current = power_w / (voltage_v * cos_phi)
        loss = 2.0 * resistance * current ** 2 / power_w if power_w else 0.0
        drop = 2.0 * resistance * current * cos_phi / voltage_v
    elif phases == 3:
        current = power_w / (np.sqrt(3.0) * voltage_v * cos_phi)
        loss = resistance * power_w / (voltage_v ** 2 * cos_phi ** 2)
        # Resistive part of the drop; the reactance is neglected.
        drop = resistance * power_w / voltage_v ** 2
    else:
        raise ValueError("phases must be 1 or 3")
    return {"resistance_ohm": resistance, "current_a": current,
            "loss_frac": loss, "voltage_drop_frac": drop}


def size_cable(power_w, length_m, voltage_v, *, max_drop=0.015, material="copper",
               phases=1, cos_phi=1.0, current_a=None, catalogue=None):
    """
    The smallest commercial section that both carries the current and keeps
    the voltage drop within ``max_drop``, with the loss it then has.

    ``current_a`` is the design current (a string's short-circuit current
    times 1.25, say); by default the operating current at ``power_w``.
    Returns the ``cable_loss`` dict plus ``section_mm2``; raises ValueError
    when no section in the catalogue is enough.
    """
    sections = load_catalogue(catalogue).cable_sections
    column = f"{material}_a"
    for row in sections:
        if column not in row:
            continue
        result = cable_loss(power_w, length_m, voltage_v, row["section_mm2"],
                            material=material, phases=phases, cos_phi=cos_phi,
                            catalogue=catalogue)
        design = result["current_a"] if current_a is None else current_a
        if design <= row[column] and result["voltage_drop_frac"] <= max_drop:
            result["section_mm2"] = row["section_mm2"]
            return result
    raise ValueError(f"no {material} section in the catalogue carries {power_w:.0f} W "
                     f"over {length_m:.0f} m within {max_drop:.1%}")


def annual_i2r_ratio(power_pu):
    """
    Annual Joule loss as a share of the loss at rated power: Σ p² / Σ p, with
    ``p`` the hourly power in units of the rated one. A cable sized to lose
    ``l`` at rated power loses ``l`` times this over the year.
    """
    power_pu = np.asarray(power_pu, dtype=float)
    total = power_pu.sum()
    return float((power_pu ** 2).sum() / total) if total > 0 else 0.0


# ============================================================
# SITE FACTORS
# ============================================================

def _hourly_weather(weather_df, latitude_deg, longitude_deg, decomposition, years):
    """
    The weather at the middle of each hour, GHI split into DNI and DHI as the
    solar tables split it, with the sun at that instant.
    """
    import pvlib
    try:
        from .shader import _attach_weather
    except ImportError:
        from greenshadow.shader import _attach_weather

    weather = weather_df.to_pandas() if hasattr(weather_df, "to_pandas") else weather_df
    stamps = pd.to_datetime(weather["time"], utc=True)
    if years is None:
        counts = stamps.dt.year.value_counts()
        years = sorted(counts[counts >= 24 * 360].index) or sorted(counts.index)
    years = sorted({int(year) for year in np.atleast_1d(years)})

    times = pd.date_range(f"{years[0]}-01-01 00:30", f"{years[-1]}-12-31 23:30",
                          freq="1h", tz="UTC")
    frame = _attach_weather(pd.DataFrame({"datetime_utc": times}), weather,
                            lat=latitude_deg, lon=longitude_deg,
                            decomposition=decomposition)
    frame.index = times
    sun = pvlib.solarposition.get_solarposition(times, latitude_deg, longitude_deg)
    frame["zenith"] = sun["apparent_zenith"].to_numpy()
    frame["azimuth"] = sun["azimuth"].to_numpy()
    for column in ("GHI", "DNI", "DHI"):
        frame[column] = frame[column].fillna(0.0).clip(lower=0.0)
    frame.loc[frame["zenith"] >= 90.0, ["GHI", "DNI", "DHI"]] = 0.0
    return frame, len(years)


_DIFFUSE_IAM_GRID = None


def _diffuse_iam(tilt):
    """
    Marion's diffuse IAM, ``{"sky", "ground"}``. Integrating it per hour for a
    tracker's moving tilt takes minutes, so an array is read off a 1-degree
    grid instead.
    """
    import pvlib

    global _DIFFUSE_IAM_GRID
    if np.ndim(tilt) == 0:
        return pvlib.iam.marion_diffuse("physical", float(tilt))
    if _DIFFUSE_IAM_GRID is None:
        grid = np.arange(0.0, 181.0)
        _DIFFUSE_IAM_GRID = (grid, pvlib.iam.marion_diffuse("physical", grid))
    grid, table = _DIFFUSE_IAM_GRID
    tilt = np.asarray(tilt, dtype=float)
    return {key: np.interp(tilt, grid, np.asarray(table[key], dtype=float))
            for key in ("sky", "ground")}


def _effective_poa(frame, tilt, azimuth, albedo):
    """POA global and the share of it that gets through the glass, W/m2."""
    import pvlib

    poa = pvlib.irradiance.get_total_irradiance(
        tilt, azimuth, frame["zenith"], frame["azimuth"],
        frame["DNI"], frame["GHI"], frame["DHI"], albedo=albedo, model="isotropic")
    aoi = pvlib.irradiance.aoi(tilt, azimuth, frame["zenith"], frame["azimuth"])
    beam_iam = pvlib.iam.physical(aoi)
    diffuse_iam = _diffuse_iam(tilt)
    effective = (poa["poa_direct"].fillna(0.0) * np.nan_to_num(beam_iam)
                 + poa["poa_sky_diffuse"].fillna(0.0) * diffuse_iam["sky"]
                 + poa["poa_ground_diffuse"].fillna(0.0) * diffuse_iam["ground"])
    return (np.clip(poa["poa_global"].fillna(0.0).to_numpy(), 0.0, None),
            np.clip(np.asarray(effective, dtype=float), 0.0, None))


def _orientation_poa(frame, mounting, tilt, azimuth, albedo, gcr, bifaciality):
    import pvlib

    if mounting == "fixed":
        return _effective_poa(frame, tilt, azimuth, albedo)
    if mounting == "single_axis":
        track = pvlib.tracking.singleaxis(
            frame["zenith"], frame["azimuth"], axis_tilt=0.0, axis_azimuth=180.0,
            max_angle=60.0, backtrack=True, gcr=gcr)
        return _effective_poa(frame, track["surface_tilt"].fillna(0.0),
                              track["surface_azimuth"].fillna(180.0), albedo)
    if mounting == "dual_axis":
        up = frame["zenith"] < 90.0
        return _effective_poa(frame, frame["zenith"].where(up, 0.0).clip(upper=90.0),
                              frame["azimuth"], albedo)
    front, rear = {"vertical_EW": (90.0, 270.0), "vertical_NS": (180.0, 0.0)}[mounting]
    global_f, effective_f = _effective_poa(frame, 90.0, front, albedo)
    global_r, effective_r = _effective_poa(frame, 90.0, rear, albedo)
    return global_f + bifaciality * global_r, effective_f + bifaciality * effective_r


def _orientations(mountings, thermal):
    rows = []
    for mounting in mountings:
        if mounting == "fixed":
            for klass in thermal:
                for tilt in np.arange(0.0, 90.0 + 1e-9, TILT_STEP_DEG):
                    azimuths = [180.0] if tilt == 0 else np.arange(0.0, 360.0, AZIMUTH_STEP_DEG)
                    rows += [(mounting, klass, float(tilt), float(a)) for a in azimuths]
        else:
            rows.append((mounting, "free_standing", np.nan, np.nan))
    return rows


def compute_site_loss_factors(weather_df, latitude_deg, longitude_deg, *, losses=None,
                              mountings=MOUNTINGS,
                              thermal=("free_standing", "semi_integrated"),
                              albedo=0.2, decomposition="disc", years=None,
                              gcr=0.35, bifaciality=0.75, cache_path=None, prices=None):
    """
    Loss factors of the site per orientation class, from the hourly weather.

    For each mounting - fixed panels in tilt classes of 10 degrees and
    azimuth classes of 45 (every thermal class in ``thermal``), a horizontal
    North-South single-axis tracker backtracking at ``gcr``, a dual-axis
    tracker, and vertical bifacial fences facing East-West and South-North -
    the POA of an unshaded panel is worked out hour by hour with pvlib
    (isotropic sky, as the irradiance bases) and turned into:

    * ``f_iam``: the share of the POA that the glass lets in (``iam.physical``
      on the beam, Marion's integral on the sky and ground diffuse);
    * ``f_temp``: Σ G·(1 + γ(Tc - 25)) / Σ G, with the PVsyst cell temperature
      from the air temperature, the wind and the class's (Uc, Uv);
    * ``l_clip``: the DC energy above the inverter's rating at
      ``losses.dc_ac_ratio``;
    * ``dc_i2r_ratio``, ``ac_i2r_ratio``: the annual Joule loss of the DC and
      AC cables as a share of their loss at rated power;
    * ``cell_temp_p95``: the 95th percentile of the cell temperature while
      the panel produces; and ``poa_kwh_m2``, the mean annual POA;
    * with hourly ``prices`` (``prices.load_prices``), the
      ``capture_price_eur_mwh`` the orientation's AC output earns and the
      ``baseload_price_eur_mwh`` of the same hours (``prices.
      capture_price``), and the ``price_alignment`` used.

    ``weather_df`` is the hourly frame of ``weather.load_ERA5Land*`` (pandas
    or polars), whose ``GHI`` is split with ``decomposition`` exactly as the
    solar tables do. Without ``airTemperature`` the temperature factor falls
    back to the catalogue's constant, with a warning; the wind defaults to 1
    m/s. ``years`` defaults to every complete year in the frame. With
    ``cache_path`` the table is also written there as CSV.
    """
    import pvlib

    losses = losses or LossModel()
    values = losses.resolved()
    frame, n_years = _hourly_weather(weather_df, latitude_deg, longitude_deg,
                                     decomposition, years)

    has_temperature = "airTemperature" in frame and frame["airTemperature"].notna().any()
    if not has_temperature:
        warnings.warn("the weather has no airTemperature: the temperature factor falls "
                      "back to the catalogue's constant")
    if "windSpeed" in frame:
        wind = frame["windSpeed"]
    elif {"windSpeedEast", "windSpeedNorth"} <= set(frame):
        wind = np.hypot(frame["windSpeedEast"], frame["windSpeedNorth"])
    else:
        wind = pd.Series(1.0, index=frame.index)
    wind = pd.Series(np.asarray(wind, dtype=float), index=frame.index).fillna(1.0)

    gamma = values["gamma_pmp"]
    array_losses = ((1.0 - values["soiling"]) * (1.0 - values["lid"])
                    * (1.0 - values["mismatch"]))
    pre_inverter = array_losses * (1.0 - values["dc_cable_stc"])
    dc_limit = 1.0 / (losses.dc_ac_ratio * values["inverter_efficiency"])
    catalogue = losses._catalogue()
    fallback_temp = catalogue.loss("temperature_fallback", losses.case)

    rows = []
    for mounting, klass, tilt, azimuth in _orientations(mountings, thermal):
        poa_global, effective = _orientation_poa(
            frame, mounting, tilt, azimuth, albedo, gcr, bifaciality)
        total_global = poa_global.sum()
        total_effective = effective.sum()
        if total_global <= 0:
            continue
        if has_temperature:
            u = catalogue.thermal_u[klass]
            cell = pvlib.temperature.pvsyst_cell(
                poa_global, frame["airTemperature"].to_numpy(dtype=float),
                wind.to_numpy(), u_c=u.uc, u_v=u.uv,
                module_efficiency=values["efficiency"])
            cell = np.nan_to_num(np.asarray(cell, dtype=float), nan=25.0)
            thermal_factor = 1.0 + gamma * (cell - 25.0)
            f_temp = float((effective * thermal_factor).sum() / total_effective)
            producing = effective > 50.0
            p95 = float(np.percentile(cell[producing], 95)) if producing.any() else np.nan
        else:
            thermal_factor = fallback_temp
            f_temp, p95 = fallback_temp, np.nan
        dc = effective / 1000.0 * thermal_factor * pre_inverter
        clipped = np.clip(dc - dc_limit, 0.0, None)
        ac_pu = np.minimum(dc, dc_limit) * values["inverter_efficiency"] * losses.dc_ac_ratio
        rows.append({
            "mounting": mounting,
            "thermal": klass,
            "tilt_deg": tilt,
            "azimuth_deg": azimuth,
            "f_iam": float(total_effective / total_global),
            "f_temp": f_temp,
            "l_clip": float(clipped.sum() / dc.sum()) if dc.sum() > 0 else 0.0,
            # Clipping moves the array off its maximum power point, so the
            # DC current is the clipped one too.
            "dc_i2r_ratio": annual_i2r_ratio(
                np.minimum(dc, dc_limit) / pre_inverter * array_losses),
            "ac_i2r_ratio": annual_i2r_ratio(ac_pu),
            "cell_temp_p95": p95,
            "poa_kwh_m2": float(total_global / 1000.0 / n_years),
            **_export_curve(ac_pu),
            **_capture_columns(prices, frame.index, ac_pu),
        })

    table = pd.DataFrame(rows)
    table.attrs.update(latitude_deg=latitude_deg, longitude_deg=longitude_deg,
                       decomposition=decomposition, dc_ac_ratio=losses.dc_ac_ratio)
    if cache_path is not None:
        table.to_csv(cache_path, index=False)
    return table


def compute_banded_site_loss_factors(bands, *, cache_path=None, **kwargs):
    """
    ``compute_site_loss_factors`` once per elevation band: the panels of a
    hillside run cooler than those of the valley below, by the lapse rate.

    ``bands`` is a list of dicts, one per band, with ``elevation_m``,
    ``latitude_deg``, ``longitude_deg`` (where the band's parcels or roofs
    are), ``weather`` (its hourly weather, corrected to that height:
    ``weather.corrected_point_weather``) and ``share`` (of the parcels or
    roofs in it). ``kwargs`` go to ``compute_site_loss_factors``.

    Returns one table, every band's rows with their ``elevation_m`` and
    ``band_share``; ``EnergyFactors.at`` picks a band, and the band with the
    largest share answers when no elevation is given. With ``cache_path`` it
    is also written there as CSV.
    """
    tables = []
    for band in sorted(bands, key=lambda b: b["elevation_m"]):
        table = compute_site_loss_factors(band["weather"], band["latitude_deg"],
                                          band["longitude_deg"], **kwargs)
        tables.append(table.assign(elevation_m=float(band["elevation_m"]),
                                   band_share=float(band.get("share", np.nan))))
    table = pd.concat(tables, ignore_index=True)
    table.attrs.update(tables[0].attrs)
    if cache_path is not None:
        table.to_csv(cache_path, index=False)
    return table


def _capture_columns(prices, index, ac_pu):
    if prices is None:
        return {}
    try:
        from .prices import capture_price
    except ImportError:
        from greenshadow.prices import capture_price
    capture, baseload, alignment = capture_price(prices, pd.Series(ac_pu, index=index))
    return {"capture_price_eur_mwh": capture, "baseload_price_eur_mwh": baseload,
            "price_alignment": alignment}


def _export_column(cap):
    return f"export_kept_{int(round(cap * 100)):02d}"


def _export_curve(ac_pu):
    """``{export_kept_<percent>: kept}`` for an hourly AC power in units of the rating."""
    ac_pu = np.asarray(ac_pu, dtype=float)
    total = ac_pu.sum()
    return {_export_column(cap): float(np.minimum(ac_pu, cap).sum() / total) if total > 0
            else 1.0 for cap in EXPORT_CAPS}


def export_kept(factors, cap_pu):
    """
    The share of a plant's AC energy delivered when its export is limited to
    ``cap_pu`` times its AC rating: from a row of ``compute_site_loss_factors``
    (its ``export_kept_*`` columns), or ``EXPORT_KEPT_FALLBACK`` without them;
    linear between the measured limits, 0 at 0 and 1 from the rating up.
    """
    if not cap_pu < 1.0:
        return 1.0
    if not cap_pu > 0.0:
        return 0.0
    columns = [_export_column(cap) for cap in EXPORT_CAPS]
    if factors is not None and all(c in factors for c in columns) and \
            np.isfinite([float(factors[c]) for c in columns]).all():
        kept = [float(factors[c]) for c in columns]
    else:
        kept = list(EXPORT_KEPT_FALLBACK)
    return float(np.interp(cap_pu, (0.0,) + EXPORT_CAPS + (1.0,), [0.0] + kept + [1.0]))


def fallback_site_factors(losses=None):
    """
    The catalogue's constant factors, for when there is no weather: one row
    that ``site_factors_for`` returns for any orientation.
    """
    losses = losses or LossModel()
    catalogue = losses._catalogue()

    def pick(key):
        return catalogue.loss(key, losses.case)

    return pd.DataFrame([{
        "mounting": "any", "thermal": "any", "tilt_deg": np.nan, "azimuth_deg": np.nan,
        "f_iam": pick("iam_fallback"), "f_temp": pick("temperature_fallback"),
        "l_clip": pick("clipping_fallback"),
        "dc_i2r_ratio": pick("dc_i2r_ratio_fallback"),
        "ac_i2r_ratio": pick("ac_i2r_ratio_fallback"),
        "cell_temp_p95": np.nan, "poa_kwh_m2": np.nan,
    }])


def site_factors_for(table, mounting, tilt_deg=None, azimuth_deg=None,
                     thermal="free_standing"):
    """
    The row of ``table`` for one orientation: the nearest tilt and azimuth
    class of a fixed panel, the mounting's own row otherwise. A fallback table
    (``fallback_site_factors``) answers every orientation with its one row.
    """
    if len(table) == 1 and table["mounting"].iloc[0] == "any":
        return table.iloc[0]
    rows = table[table["mounting"] == mounting]
    if mounting == "fixed":
        rows = rows[rows["thermal"] == thermal]
        tilt = float(np.clip(np.round(tilt_deg / TILT_STEP_DEG) * TILT_STEP_DEG, 0.0, 90.0))
        rows = rows[np.isclose(rows["tilt_deg"], tilt)]
        if tilt > 0:
            azimuth = (np.round((azimuth_deg % 360.0) / AZIMUTH_STEP_DEG)
                       * AZIMUTH_STEP_DEG) % 360.0
            rows = rows[np.isclose(rows["azimuth_deg"], azimuth)]
    if rows.empty:
        raise KeyError(f"no site factors for {mounting} {tilt_deg} {azimuth_deg} {thermal}")
    return rows.iloc[0]


# ============================================================
# WHAT THE PLANNERS USE
# ============================================================

class EnergyFactors:
    """
    The loss chain as the planners apply it: ``plant(...)`` is the factor
    on one module's ``H_poa · A · η``, ``grid(p_ac_kw)`` the one on a whole
    plant, ``chain(...)`` the breakdown behind them. Lookups are cached per
    orientation class.

    With ``performance_ratio`` set it is the old single factor instead:
    ``plant`` returns it everywhere, ``grid`` returns 1 and the breakdown is
    NaN.

    A table with an ``elevation_m`` column holds one set of rows per
    elevation band (``compute_banded_site_loss_factors``): ``at(elevation)``
    gives the factors of the nearest band, and the object itself answers
    with the band of the largest ``band_share``.
    """

    def __init__(self, losses, table=None, performance_ratio=None):
        self.losses = losses
        table = table if table is not None else fallback_site_factors(losses)
        self.performance_ratio = performance_ratio
        self._cache = {}
        self._bands = {}
        if "elevation_m" in table and table["elevation_m"].notna().any():
            for elevation, rows in table.groupby("elevation_m"):
                self._bands[float(elevation)] = rows.reset_index(drop=True)
            share = (table.groupby("elevation_m")["band_share"].first()
                     if "band_share" in table else pd.Series(dtype=float))
            reference = (float(share.idxmax()) if share.notna().any()
                         else sorted(self._bands)[len(self._bands) // 2])
            self.elevation_m = reference
            table = self._bands[reference]
            self._bands = {z: (self if z == reference else
                               EnergyFactors(losses, rows.drop(columns=["elevation_m"])))
                           for z, rows in self._bands.items()}
        else:
            self.elevation_m = None
        self.table = table

    @property
    def legacy(self):
        return self.performance_ratio is not None

    @property
    def bands(self):
        """The elevations (m) of the bands, ascending; empty for one set of factors."""
        return sorted(self._bands)

    def at(self, elevation_m):
        """
        The factors of the elevation band nearest ``elevation_m``; these same
        factors without bands, or when the elevation is unknown.
        """
        if len(self._bands) < 2 or self.legacy or elevation_m is None:
            return self
        elevation_m = float(elevation_m)
        if not np.isfinite(elevation_m):
            return self
        return self._bands[min(self._bands, key=lambda z: abs(z - elevation_m))]

    def chain(self, mounting, tilt_deg=None, azimuth_deg=None, thermal="free_standing",
              *, bifacial=False, tracker=False):
        if self.legacy:
            if "legacy" not in self._cache:
                out = {f"loss_{term}": np.nan for term in LOSS_TERMS}
                out.update(plant_factor=self.performance_ratio, grid_factor=1.0,
                           pr_equivalent=self.performance_ratio,
                           capture_price_eur_mwh=np.nan)
                self._cache["legacy"] = out
            return self._cache["legacy"]
        if mounting == "fixed":
            tilt = float(np.round(tilt_deg / TILT_STEP_DEG) * TILT_STEP_DEG)
            azimuth = (0.0 if tilt == 0 else
                       float(np.round((azimuth_deg % 360.0) / AZIMUTH_STEP_DEG)
                             * AZIMUTH_STEP_DEG % 360.0))
        else:
            tilt = azimuth = None
        key = (mounting, tilt, azimuth, thermal, bool(bifacial), bool(tracker))
        if key not in self._cache:
            row = site_factors_for(self.table, mounting, tilt_deg, azimuth_deg, thermal)
            out = loss_chain(self.losses, row, bifacial=bifacial, tracker=tracker)
            out["capture_price_eur_mwh"] = float(row.get("capture_price_eur_mwh", np.nan))
            self._cache[key] = out
        return self._cache[key]

    def plant(self, *args, **kwargs):
        return self.chain(*args, **kwargs)["plant_factor"]

    def grid(self, p_ac_kw):
        """
        ``(factor, {"loss_<term>": l})`` of a whole plant
        (``LossModel.plant_factor``): its transformer and line, and the
        inverter class its size decides.
        """
        if self.legacy:
            return 1.0, {"loss_transformer": np.nan, "loss_mv_line": np.nan}
        factor, terms = self.losses.plant_factor(p_ac_kw)
        return factor, {f"loss_{term}": value for term, value in terms.items()}

    def p_ac_kw(self, peak_kw):
        return peak_kw / self.losses.dc_ac_ratio

    def export_kept(self, cap_pu):
        """
        Share of the AC energy kept under an export limit of ``cap_pu`` of
        the rating, on the site's fixed South 30-degree profile (the
        peakiest of the common ones, so on the safe side for the rest).
        """
        table = self.table
        row = None
        if "mounting" in table and (table["mounting"] == "fixed").any():
            try:
                row = site_factors_for(table, "fixed", 30.0, 180.0)
            except KeyError:
                row = None
        return export_kept(row, cap_pu)


def weighted_chain(chains, weights):
    """
    The energy-weighted mean of several ``loss_chain`` breakdowns, and of
    their capture prices where they have one.
    """
    weights = np.asarray(weights, dtype=float)
    if not len(chains) or weights.sum() <= 0:
        return {}
    keys = [key for key in chains[0] if key.startswith("loss_") or key == "plant_factor"]
    out = {key: float(np.average([chain[key] for chain in chains], weights=weights))
           for key in keys}
    prices = np.array([chain.get("capture_price_eur_mwh", np.nan) for chain in chains],
                      dtype=float)
    ok = np.isfinite(prices) & (weights > 0)
    out["capture_price_eur_mwh"] = (float(np.average(prices[ok], weights=weights[ok]))
                                    if ok.any() else np.nan)
    return out


def resolve_energy_factors(*, losses, performance_ratio=None, site_factors=None,
                           weather_df=None, latitude_deg=None, longitude_deg=None,
                           decomposition="disc", years=None, albedo=0.2,
                           cache_path=None, prices=None, weather_bands=None):
    """
    The ``EnergyFactors`` a planner runs with, from whatever it was given:
    a ``performance_ratio`` (the old single factor, deprecated), a
    precomputed ``site_factors`` table, the weather of each elevation band
    (``weather_bands``, as ``compute_banded_site_loss_factors`` takes them)
    or the hourly ``weather_df`` to work one out of, or nothing - the
    catalogue's constant factors. Hourly ``prices`` add each orientation's
    capture price to a table worked out of the weather.
    """
    if performance_ratio is not None:
        warnings.warn(
            "performance_ratio replaces the loss chain with a single factor and is "
            "deprecated; pass losses=LossModel(...) and the weather instead",
            DeprecationWarning, stacklevel=3)
        return EnergyFactors(losses, performance_ratio=float(performance_ratio))
    if site_factors is None and weather_bands:
        site_factors = compute_banded_site_loss_factors(
            weather_bands, losses=losses, albedo=albedo, decomposition=decomposition,
            years=years, cache_path=cache_path, prices=prices)
    elif site_factors is None and weather_df is not None:
        site_factors = compute_site_loss_factors(
            weather_df, latitude_deg, longitude_deg, losses=losses,
            albedo=albedo, decomposition=decomposition, years=years,
            cache_path=cache_path, prices=prices)
    elif site_factors is not None and cache_path is not None:
        site_factors.to_csv(cache_path, index=False)
    return EnergyFactors(losses, site_factors)
