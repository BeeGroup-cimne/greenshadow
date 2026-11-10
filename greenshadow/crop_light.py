# -*- coding: utf-8 -*-
"""
greenshadow.crop_light

The light a crop gets under and between PV rows, traced in the rows' cross
section: phase F4 of ``docs/pv_systems_costs_agrivoltaics_plan.md`` (§7.2).

PV rows are long and periodic, so what reaches a point of the ground depends
only on where it is across the pitch. The row is a few straight segments in
that cross section (``fixed_section``, ``vertical_section``,
``tracker_section``), repeated every ``pitch``; the ground is cut into
strips across one pitch. For every daylight hour of the crop's calendar:

* **Beam.** A ray from each strip towards the sun crosses some number of
  panels, found in closed form from where each segment's shadow falls; the
  beam reaching the strip is ``DNI · sin(altitude) · τ^n``, ``τ`` being the
  share of light the module lets through between its cells.
* **Sky diffuse.** Seen from the strip, the sky is a half circle in the cross
  section; each direction contributes ``½ sin θ dθ`` of an isotropic sky
  (Hottel's crossed strings) and crosses its own number of panels.

``ground_light`` returns the reduction of light on each strip against the
open field; ``light_summary`` its mean over the cropped strips and the
reduction the worst tenth of them exceed. Reflections off the panels' backs
and the light coming in along the rows near their ends are left out, and so
is the crop's own canopy; the reduction is that of the whole solar spectrum,
taken as the reduction of PAR.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

#: Strips across a pitch, and bins of the sky half circle.
N_STRIPS = 50
N_DIFFUSE_BINS = 90

#: Tracker rotations are grouped in classes this wide for the diffuse.
_TRACKER_DIFFUSE_STEP_DEG = 5.0


# ============================================================
# THE SUN
# ============================================================

def hourly_sun(weather_df=None, *, latitude_deg, longitude_deg, decomposition="disc",
               years=None, clear_sky_year=2023):
    """
    The daylight hours the crop sees: ``month``, ``altitude_deg``,
    ``azimuth_deg``, ``dni`` and ``dhi`` (W/m², the hour's mean).

    From the hourly weather (``weather.load_ERA5Land*``, split as the solar
    tables split it, ``site_factors._hourly_weather``) when given; otherwise
    a clear-sky year at the site (pvlib, Ineichen), which overstates the beam
    and so the shade - ``attrs["source"]`` says which.
    """
    import pvlib

    if weather_df is not None:
        try:
            from .site_factors import _hourly_weather
        except ImportError:
            from greenshadow.site_factors import _hourly_weather
        frame, _ = _hourly_weather(weather_df, latitude_deg, longitude_deg, decomposition, years)
        zenith, azimuth = frame["zenith"].to_numpy(), frame["azimuth"].to_numpy()
        dni, dhi = frame["DNI"].to_numpy(), frame["DHI"].to_numpy()
        months = frame.index.month
        source = "weather"
    else:
        times = pd.date_range(f"{clear_sky_year}-01-01 00:30", f"{clear_sky_year}-12-31 23:30",
                              freq="1h", tz="UTC")
        location = pvlib.location.Location(latitude_deg, longitude_deg)
        sky = location.get_clearsky(times)
        position = location.get_solarposition(times)
        zenith = position["apparent_zenith"].to_numpy()
        azimuth = position["azimuth"].to_numpy()
        dni, dhi = sky["dni"].to_numpy(), sky["dhi"].to_numpy()
        months = times.month
        source = "clear_sky"
    altitude = 90.0 - np.asarray(zenith, dtype=float)
    day = (altitude > 0.5) & ((np.asarray(dni) + np.asarray(dhi)) > 0)
    out = pd.DataFrame({
        "month": np.asarray(months)[day],
        "altitude_deg": altitude[day],
        "azimuth_deg": np.asarray(azimuth, dtype=float)[day],
        "dni": np.asarray(dni, dtype=float)[day],
        "dhi": np.asarray(dhi, dtype=float)[day],
    })
    out.attrs["source"] = source
    return out


# ============================================================
# CROSS SECTIONS
# ============================================================

@dataclass(frozen=True)
class CrossSection:
    """
    One row across, in metres: ``u`` across the row (towards
    ``row_azimuth_deg + 90``), ``z`` up, the row centred on ``u = 0``. Fixed
    rows are ``segments`` (pairs of ``(u, z)`` points); a single-axis tracker
    is a panel ``tracker_width`` wide rotating about an axis at
    ``axis_height``, up to ``max_rotation_deg``, backtracking at ``gcr``.
    """

    row_azimuth_deg: float
    segments: tuple = ()
    tracker_width: float = 0.0
    axis_height: float = 0.0
    max_rotation_deg: float = 60.0
    gcr: float = None

    @property
    def tracker(self):
        return self.tracker_width > 0


def fixed_section(plan, tilt_deg, faces, clearance, row_azimuth_deg):
    """
    A fixed table: one face (``faces`` of one ``(azimuth, share)``) whose low
    edge looks the face's way, or a tent of two faces meeting at its ridge.
    """
    across = row_azimuth_deg + 90.0
    rise = np.tan(np.radians(tilt_deg))
    if len(faces) == 1:
        side = 1.0 if np.cos(np.radians(faces[0][0] - across)) >= 0 else -1.0
        low, high = (side * plan / 2.0, clearance), (-side * plan / 2.0,
                                                     clearance + plan * rise)
        return CrossSection(row_azimuth_deg, (low + high,))
    half = plan / 2.0
    ridge = (0.0, clearance + half * rise)
    return CrossSection(row_azimuth_deg, ((-half, clearance) + ridge,
                                          (half, clearance) + ridge))


def vertical_section(bottom, top, row_azimuth_deg):
    """A vertical fence from ``bottom`` to ``top`` above the ground."""
    return CrossSection(row_azimuth_deg, ((0.0, bottom, 0.0, top),))


def tracker_section(width, axis_height, row_azimuth_deg, *, max_rotation_deg=60.0, gcr=None):
    """A horizontal single-axis tracker along the row, backtracking at ``gcr``."""
    return CrossSection(row_azimuth_deg, (), tracker_width=width, axis_height=axis_height,
                        max_rotation_deg=max_rotation_deg, gcr=gcr)


def tracker_rotation(section, s_u, s_z):
    """
    The panel's rotation, radians (positive: facing ``+u``): true tracking
    towards the sun in the cross section, backtracking so that the rows do
    not shade each other, limited to ``max_rotation_deg``.
    """
    theta = np.arctan2(s_u, s_z)
    if section.gcr:
        temp = np.abs(np.cos(theta)) / section.gcr
        shading = temp < 1.0
        correction = np.zeros_like(theta)
        correction[shading] = -np.sign(theta[shading]) * np.arccos(temp[shading])
        theta = theta + correction
    limit = np.radians(section.max_rotation_deg)
    return np.clip(theta, -limit, limit)


def _tracker_segments(section, theta):
    """``(n, 4)`` panel endpoints ``u0, z0, u1, z1`` for rotations ``theta``."""
    half = section.tracker_width / 2.0
    du, dz = half * np.cos(theta), -half * np.sin(theta)
    return np.stack([-du, section.axis_height - dz, du, section.axis_height + dz], axis=-1)


# ============================================================
# TRACING
# ============================================================

def _crossings(x, segments, slope, pitch, z_eval):
    """
    How many panels a ray from each point ``x`` (height ``z_eval``) crosses,
    the ray going ``slope`` metres across per metre up; ``segments`` are
    ``(..., 4)`` and broadcast against ``slope``. Only what is above
    ``z_eval`` counts.
    """
    total = 0
    for k in range(segments.shape[-2]):
        u0, z0, u1, z1 = (segments[..., k, i] for i in range(4))
        # Clip the segment to the part above the evaluation height.
        below0, below1 = z0 < z_eval, z1 < z_eval
        t = np.where(z1 != z0, (z_eval - z0) / np.where(z1 != z0, z1 - z0, 1.0), 0.0)
        ucut = u0 + t * (u1 - u0)
        u0 = np.where(below0, ucut, u0)
        z0 = np.where(below0, z_eval, z0)
        u1 = np.where(below1, ucut, u1)
        z1 = np.where(below1, z_eval, z1)
        dead = below0 & below1
        a = u0 - (z0 - z_eval) * slope
        b = u1 - (z1 - z_eval) * slope
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        count = (np.floor((x[:, None] - lo) / pitch) - np.ceil((x[:, None] - hi) / pitch) + 1.0)
        count = np.where(dead, 0.0, np.clip(count, 0.0, None))
        total = total + count
    return total


def _diffuse_view(x, segments, pitch, tau, z_eval):
    """The isotropic sky diffuse each point gets, as a share of the open sky."""
    edges = np.linspace(0.0, np.pi, N_DIFFUSE_BINS + 1)
    theta = 0.5 * (edges[:-1] + edges[1:])
    weight = 0.5 * (np.cos(edges[:-1]) - np.cos(edges[1:]))
    slope = np.cos(theta) / np.sin(theta)
    crossings = _crossings(x, np.broadcast_to(segments, (len(theta),) + segments.shape),
                           slope, pitch, z_eval)
    return (tau ** crossings) @ weight


def ground_light(section, pitch, sun, *, tau=0.0, months=None, z_eval=0.0, n_strips=N_STRIPS,
                 theta=None):
    """
    The reduction of light on each strip across one pitch against the open
    field, over the hours of ``sun`` (``hourly_sun``) in ``months`` (all
    year when None), with modules letting ``tau`` through. ``theta`` (one
    rotation per row of ``sun``, radians) overrides a tracker's own - the
    agricultural-priority policy of ``agri_priority_rotation``.

    Returns ``(u, reduction)``: the strips' centres (the row on ``u = 0``)
    and ``1 - light / open-field light`` on each.
    """
    if months is not None:
        keep = sun["month"].isin(list(months)).to_numpy()
        sun = sun[keep]
        if theta is not None:
            theta = np.asarray(theta)[keep]
    x = (np.arange(n_strips) + 0.5) / n_strips * pitch - pitch / 2.0
    if not len(sun):
        return x, np.zeros(n_strips)
    altitude = np.radians(sun["altitude_deg"].to_numpy())
    across = np.radians(sun["azimuth_deg"].to_numpy() - (section.row_azimuth_deg + 90.0))
    s_u, s_z = np.cos(altitude) * np.cos(across), np.sin(altitude)
    slope = s_u / s_z
    beam = sun["dni"].to_numpy() * s_z
    sky = sun["dhi"].to_numpy()

    if section.tracker:
        theta = tracker_rotation(section, s_u, s_z) if theta is None else np.asarray(theta)
        segments = _tracker_segments(section, theta)[:, None, :]
        direct = (tau ** _crossings(x, segments, slope, pitch, z_eval)) @ beam
        step = np.radians(_TRACKER_DIFFUSE_STEP_DEG)
        classes = np.round(theta / step) * step
        diffuse = np.zeros(n_strips)
        for angle in np.unique(classes):
            chosen = classes == angle
            view = _diffuse_view(x, _tracker_segments(section, np.array([angle])),
                                 pitch, tau, z_eval)
            diffuse += view * sky[chosen].sum()
    else:
        segments = np.asarray(section.segments, dtype=float)
        direct = (tau ** _crossings(x, segments[None, :, :], slope, pitch, z_eval)) @ beam
        diffuse = _diffuse_view(x, segments, pitch, tau, z_eval) * sky.sum()

    open_field = beam.sum() + sky.sum()
    return x, 1.0 - (direct + diffuse) / open_field


def _sun_cross(section, sun):
    altitude = np.radians(sun["altitude_deg"].to_numpy())
    across = np.radians(sun["azimuth_deg"].to_numpy() - (section.row_azimuth_deg + 90.0))
    return np.cos(altitude) * np.cos(across), np.sin(altitude)


def agri_priority_rotation(section, sun, *, months, fraction):
    """
    A tracker's rotation per hour of ``sun`` under the agricultural-priority
    policy (plan §7.4): it tracks the sun (backtracking), except in
    ``fraction`` of the daylight hours of the crop's ``months`` - those with
    the most beam on the ground, when the crop gains most - when it turns
    edge-on to the sun, as far as its rotation limit lets it, to let the
    light through.
    """
    s_u, s_z = _sun_cross(section, sun)
    theta = tracker_rotation(section, s_u, s_z)
    if not fraction > 0:
        return theta
    chosen = np.flatnonzero(sun["month"].isin(list(months)).to_numpy()) if months \
        else np.arange(len(sun))
    beam = sun["dni"].to_numpy()[chosen] * s_z[chosen]
    agri = chosen[np.argsort(-beam, kind="stable")][:int(round(fraction * len(chosen)))]
    true = np.arctan2(s_u[agri], s_z[agri])
    edge = true - np.where(true >= 0, 1.0, -1.0) * np.pi / 2.0
    limit = np.radians(section.max_rotation_deg)
    theta[agri] = np.clip(edge, -limit, limit)
    return theta


def tracker_energy_factor(section, sun, theta):
    """
    The share of a tracker's plane-of-array irradiation it keeps turning to
    ``theta`` instead of tracking: beam on the panel by the angle between its
    normal and the sun in the cross section, isotropic sky by its tilt.
    """
    s_u, s_z = _sun_cross(section, sun)
    sun_angle = np.arctan2(s_u, s_z)
    norm = np.hypot(s_u, s_z)
    dni, dhi = sun["dni"].to_numpy(), sun["dhi"].to_numpy()

    def poa(rotation):
        beam = dni * norm * np.clip(np.cos(rotation - sun_angle), 0.0, None)
        return float((beam + dhi * (1.0 + np.cos(rotation)) / 2.0).sum())

    tracking = poa(tracker_rotation(section, s_u, s_z))
    return poa(np.asarray(theta)) / tracking if tracking > 0 else 1.0


def cropped_strips(u, pitch, *, footprint=0.0, buffer=0.0, band=None):
    """
    Which strips carry the crop: all of them (``footprint=0``), those clear
    of the table's ``footprint`` and ``buffer`` either side, or those within
    a ``band = (centre, width)`` - a tree line under or beside the table.
    """
    if band is not None:
        centre, width = band
        distance = np.abs((u - centre + pitch / 2.0) % pitch - pitch / 2.0)
        return distance <= width / 2.0
    if footprint <= 0:
        return np.ones_like(u, dtype=bool)
    return np.abs(u) > footprint / 2.0 + buffer


def light_summary(reduction, cropped):
    """
    ``(mean, p10)``: the mean reduction over the cropped strips, and the one
    the worst tenth of them exceed (the light's 10th percentile).
    """
    values = reduction[cropped] if cropped.any() else reduction
    return float(values.mean()), float(np.percentile(values, 90))


def relative_yield(reduction, cropped, threshold, slope):
    """
    The crop's yield under the panels against the open field: the piecewise
    linear response applied strip by strip, averaged over the cropped ones.
    """
    values = reduction[cropped] if cropped.any() else reduction
    return float(np.clip(1.0 - slope * np.clip(values - threshold, 0.0, None), 0.0, 1.0).mean())


# ============================================================
# THE CROP CATALOGUE
# ============================================================

DATA_DIR = __import__("pathlib").Path(__file__).parent / "data"
DEFAULT_CROP_CATALOGUE_PATH = DATA_DIR / "crops.yaml"

#: The frameworks ``compliance_flags`` knows.
FRAMEWORKS = ("user_40", "cat_2024", "it_2022", "din_91434")


#: Below this share of its recinto the dominant declared crop is too mixed
#: to trust its own response: the pessimistic one is used (plan §7.7).
MIN_CROP_PURITY = 0.6


@dataclass(frozen=True)
class CropCatalogue:
    """
    The crops (``CropProfile`` by key), the profile of a crop without one
    (``default``, pessimistic), the declared product codes of each country
    (``products``: ``{country: {code: crop key}}``), the frameworks'
    thresholds and the file's ``version``.
    """

    version: str
    crops: dict
    default: object
    frameworks: dict
    products: dict = None
    path: str = ""

    def product_crop(self, code, country="ES"):
        """The crop key of a declared product ``code``, or None."""
        if code is None:
            return None
        try:
            code = int(code)
        except (TypeError, ValueError):
            return None
        return (self.products or {}).get(country, {}).get(code)

    def declared(self, use, irrigated=None, *, product=None, secondary=None, purity=None,
                 country="ES"):
        """
        ``(crop, source)``: the crop of a recinto - its declared ``product``
        (``PARC_PRODUCTO``), with a declared ``secondary`` crop of the year
        (``CULTSECUN_PRODUCTO``) when that has a profile too; a dominant crop
        under ``MIN_CROP_PURITY`` of its recinto takes its pessimistic
        response. Without a declaration that maps, the crop its SIGPAC
        ``use`` stands for (``irrigated`` from ``coef_regadio``), or a
        fallback profile with the default's pessimistic response, flagged
        ``fallback``. ``source`` is ``"declaration"`` or ``"land_use"``.
        """
        from dataclasses import replace

        key = self.product_crop(product, country)
        if key is not None:
            crop = self.crops[key]
            other = self.product_crop(secondary, country)
            if other is not None and other != key:
                crop = replace(crop, key=f"{key}+{other}", label=f"{crop.label}, then "
                               f"{self.crops[other].label.lower()}",
                               secondary=self.crops[other])
            if purity is not None and np.isfinite(purity) and purity < MIN_CROP_PURITY:
                threshold, slope = crop.pessimistic
                crop = replace(crop, shade_threshold=threshold, shade_slope=slope)
            return crop, "declaration"
        return self.by_use(use, irrigated), "land_use"

    def by_use(self, use, irrigated=None):
        """
        The crop a SIGPAC ``use`` stands for: the profile listing that use -
        and that irrigation, where one does - or a fallback profile with the
        default's pessimistic response, flagged ``fallback``.
        """
        from dataclasses import replace

        matches = [crop for crop in self.crops.values() if use in crop.sigpac_uses]
        if irrigated is not None and len(matches) > 1:
            fitting = [crop for crop in matches if crop.irrigated in (None, bool(irrigated))]
            matches = fitting or matches
        if matches:
            return matches[0]
        threshold, slope = self.default.pessimistic
        return replace(self.default, key=f"unprofiled_{use}", label=f"SIGPAC use {use}",
                       shade_threshold=threshold, shade_slope=slope, fallback=True)


def _pick(entry, case):
    if isinstance(entry, dict):
        return float(entry[case])
    return float(entry)


def _profile(key, entry, region):
    try:
        from .parcel_pv import CropProfile
    except ImportError:
        from greenshadow.parcel_pv import CropProfile

    calendar = entry.get("calendar") or {}
    months = calendar.get(region, calendar.get("default"))
    margins = entry.get("gross_margin_eur_ha") or {}
    margin = margins.get(region, margins.get("default", 0.0))
    sigpac = entry.get("sigpac") or {}
    pitches = {system: tuple(None if p is None else float(p) for p in values)
               for system, values in (entry.get("pitches_m") or {}).items()}
    return CropProfile(
        key=key,
        label=str(entry.get("label", key)),
        gross_margin_eur_ha=float(margin),
        shade_threshold=_pick(entry["threshold"], "central"),
        shade_slope=_pick(entry["slope"], "central"),
        pitches_m=pitches,
        pessimistic=(_pick(entry["threshold"], "low"), _pick(entry["slope"], "high")),
        months=tuple(int(m) for m in months) if months else None,
        sigpac_uses=tuple(sigpac.get("uses") or ()),
        irrigated=sigpac.get("irrigated"),
        group=str(entry.get("group", "")),
        livestock=bool(entry.get("livestock", False)),
        eval_height_m=float(entry.get("eval_height_m", 0.0)),
    )


def load_crop_catalogue(path=None, *, region="default"):
    """
    Read a crop catalogue YAML (``greenshadow/data/crops.yaml`` by default)
    into a ``CropCatalogue``, with each crop's calendar and margin for
    ``region``.
    """
    import yaml

    path = DEFAULT_CROP_CATALOGUE_PATH if path is None else path
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    crops = {str(key): _profile(str(key), entry, region)
             for key, entry in (data.get("crops") or {}).items()}
    for crop in crops.values():
        threshold, slope = crop.pessimistic
        if not (threshold <= crop.shade_threshold and slope >= crop.shade_slope):
            raise ValueError(f"crops.{crop.key}: the pessimistic response must be "
                             f"no milder than the central one")
    default = _profile("default", dict(data["default"], label="Crop without a profile"),
                       region)
    products = {}
    base = __import__("pathlib").Path(path).parent
    for country, table in (data.get("products") or {}).items():
        frame = pd.read_csv(base / table, dtype={"crop": str}, keep_default_na=False)
        frame = frame[frame["crop"] != ""]
        unknown = set(frame["crop"]) - set(crops)
        if unknown:
            raise ValueError(f"products.{country}: unknown crops {sorted(unknown)}")
        products[str(country)] = dict(zip(frame["codigo"].astype(int), frame["crop"]))
    return CropCatalogue(version=str(data.get("version", "")), crops=crops, default=default,
                         frameworks=dict(data.get("frameworks") or {}), products=products,
                         path=str(path))


# ============================================================
# FRAMEWORKS
# ============================================================

def compliance_flags(record, frameworks=FRAMEWORKS, rules=None):
    """
    Whether one scenario meets each framework (``compliant_<name>``, plus
    ``compliant_it_2022_advanced``), from its pessimistic relative production
    (``relative_agri_production_low``), the share of the parcel it takes
    from farming (``land_loss_parcel_frac``), its ``laor``, ``fv_ratio`` and
    the system's ``clearance_m``; ``livestock`` for the Italian advanced
    clearance. A PV field meets none. ``rules`` are the catalogue's
    ``frameworks``.
    """
    if rules is None:
        rules = load_crop_catalogue().frameworks
    agrivoltaic = record.get("kind") == "agrivoltaic"
    production = float(record.get("relative_agri_production_low", np.nan))
    land_loss = float(record.get("land_loss_parcel_frac", np.nan))
    laor = float(record.get("laor", np.nan))
    fv_ratio = float(record.get("fv_ratio", np.nan))
    clearance = float(record.get("clearance_m", np.nan))

    def ok(condition):
        return bool(agrivoltaic and condition)

    out = {}
    for name in frameworks:
        rule = rules[name]
        if name == "user_40":
            out[f"compliant_{name}"] = ok(production >= rule["min_relative_production"])
        elif name == "cat_2024":
            high = clearance >= rule["high_clearance_m"]
            limit = rule["max_land_loss_high"] if high else rule["max_land_loss_low"]
            out[f"compliant_{name}"] = ok(production >= rule["min_relative_production"]
                                          and land_loss <= limit)
        elif name == "it_2022":
            base = ok(1.0 - land_loss >= rule["min_agri_area_share"]
                      and laor <= rule["max_laor"] and fv_ratio >= rule["min_fv_ratio"])
            height = (rule["advanced_clearance_livestock_m"] if record.get("livestock")
                      else rule["advanced_clearance_crop_m"])
            out[f"compliant_{name}"] = base
            out[f"compliant_{name}_advanced"] = bool(base and clearance >= height)
        elif name == "din_91434":
            cat1 = clearance >= rule["cat1_clearance_m"]
            limit = rule["max_land_loss_cat1"] if cat1 else rule["max_land_loss_cat2"]
            out[f"compliant_{name}"] = ok(production >= rule["min_relative_production"]
                                          and land_loss <= limit)
        else:
            raise ValueError(f"unknown framework {name!r}")
    return out


def pareto_front(table, columns=("energy_mwh", "relative_agri_production_low", "npv_eur")):
    """
    Which rows of ``table`` no other row beats on every one of ``columns``
    (all maximised); rows with a NaN are never on the front.
    """
    values = table[list(columns)].to_numpy(dtype=float)
    finite = np.isfinite(values).all(axis=1)
    front = np.zeros(len(table), dtype=bool)
    candidates = values[finite]
    for i, index in enumerate(np.flatnonzero(finite)):
        row = candidates[i]
        dominated = np.any(np.all(candidates >= row, axis=1) & np.any(candidates > row, axis=1))
        front[index] = not dominated
    return pd.Series(front, index=table.index)
