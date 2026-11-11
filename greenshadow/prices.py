# -*- coding: utf-8 -*-
"""
greenshadow.prices

Hourly day-ahead electricity prices, and what a PV plant of a given shape
captures of them.

A plant sells mostly at midday, when every other plant does: its *capture
price* - the price weighted by its own hourly output - is below the year's
mean, and differs by mounting. A vertical bifacial fence, producing in the
morning and the evening, captures more per MWh than a South-facing table.
``capture_price`` works it out on an hourly output profile, and the site
factors (``site_factors.compute_site_loss_factors(prices=...)``) do so for
every orientation class, so each parcel scenario can be valued at the price
its own profile earns (``parcel_pv.Economics(price_mode="capture")``).

The default stays a fixed, configured price (``Economics.
electricity_price_eur_mwh``); hourly prices are opt-in. They come from the
ENTSO-E Transparency Platform, per bidding zone:

* ``download_entsoe_prices``: the REST API (document A44), with a security
  token - free, requested from the platform once registered - in
  ``ENTSOE_API_KEY``. Each zone and year is cached as a CSV.
* ``read_price_csv``: a CSV exported by hand from the platform's
  day-ahead prices page (no token needed), or one of the cached CSVs.

Since 1 October 2025 the day-ahead market clears in 15-minute periods; every
series is brought to hourly means, in UTC.
"""

import os
import re
import warnings
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

#: EIC codes of the bidding zones (ENTSO-E). The pilots: Spain, Portugal,
#: Italy North (Friuli-Venezia Giulia) and Greece (Crete, through the
#: mainland zone).
BIDDING_ZONES = {
    "ES": "10YES-REE------0",
    "PT": "10YPT-REN------W",
    "GR": "10YGR-HTSO-----Y",
    "FR": "10YFR-RTE------C",
    "DE_LU": "10Y1001A1001A82H",
    "IT_NORD": "10Y1001A1001A73I",
    "IT_CNOR": "10Y1001A1001A70O",
    "IT_CSUD": "10Y1001A1001A71M",
    "IT_SUD": "10Y1001A1001A788",
    "IT_CALA": "10Y1001C--00096J",
    "IT_SICI": "10Y1001A1001A75E",
    "IT_SARD": "10Y1001A1001A74G",
}

ENTSOE_API = "https://web-api.tp.entsoe.eu/api"

#: Environment variables the token is read from, in order.
TOKEN_VARIABLES = ("ENTSOE_API_KEY", "ENTSOE_TOKEN")

_RESOLUTIONS = {"PT15M": "15min", "PT30M": "30min", "PT60M": "60min", "P1D": "1D"}


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def _children(node, name):
    return [child for child in node if _local(child.tag) == name]


def _child(node, name):
    found = _children(node, name)
    return found[0] if found else None


def _text(node, path):
    for name in path.split("/"):
        node = _child(node, name) if node is not None else None
    return node.text.strip() if node is not None and node.text else None


def parse_entsoe_prices(content):
    """
    The day-ahead prices of an ENTSO-E ``Publication_MarketDocument``
    (document type A44) as an hourly ``pd.Series`` in EUR/MWh, indexed by the
    start of each hour in UTC.

    Every ``TimeSeries`` and ``Period`` is read at its own resolution; under
    curve type A03 a position left out repeats the one before. A zone that
    publishes several classification sequences keeps the first. Periods
    finer than an hour are averaged to it.

    An ``Acknowledgement_MarketDocument`` - the API's answer when there is
    no data or the request is wrong - raises ``ValueError`` with its reason.
    """
    root = ET.fromstring(content)
    if _local(root.tag).startswith("Acknowledgement"):
        reason = " ".join(filter(None, (_text(r, "text") for r in root.iter()
                                        if _local(r.tag) == "Reason")))
        raise ValueError(f"ENTSO-E answered without prices: {reason or 'no reason given'}")

    hourly = []
    for series in (n for n in root.iter() if _local(n.tag) == "TimeSeries"):
        sequence = _text(series, "classificationSequence_AttributeInstanceComponent.position")
        if sequence not in (None, "1"):
            continue
        curve = _text(series, "curveType") or "A01"
        for period in _children(series, "Period"):
            start = pd.Timestamp(_text(period, "timeInterval/start"))
            end = pd.Timestamp(_text(period, "timeInterval/end"))
            resolution = _text(period, "resolution")
            step = pd.Timedelta(_RESOLUTIONS.get(resolution, resolution))
            n = int(round((end - start) / step))
            values = np.full(n, np.nan)
            for point in _children(period, "Point"):
                position = int(_text(point, "position"))
                amount = _text(point, "price.amount")
                if amount is not None and 1 <= position <= n:
                    values[position - 1] = float(amount)
            index = pd.date_range(start, periods=n, freq=step)
            values = pd.Series(values, index=index)
            if curve == "A03":
                values = values.ffill()
            hourly.append(values.resample("1h").mean())
    if not hourly:
        raise ValueError("the ENTSO-E document holds no TimeSeries")
    prices = pd.concat(hourly).groupby(level=0).mean().sort_index()
    prices.index = prices.index.tz_convert("UTC")
    prices.name = "price_eur_mwh"
    return prices.dropna()


def _token(token):
    token = token or next((os.environ[v] for v in TOKEN_VARIABLES if os.environ.get(v)), None)
    if not token:
        raise RuntimeError(
            "the ENTSO-E API needs a security token: register on "
            "https://transparency.entsoe.eu, ask for one, and put it in ENTSOE_API_KEY - "
            "or export the prices from the platform's website and pass the CSV")
    return token


def _eic(zone):
    if zone in BIDDING_ZONES:
        return BIDDING_ZONES[zone]
    if re.fullmatch(r"10[A-Z0-9-]{14}", zone):
        return zone
    raise KeyError(f"unknown bidding zone {zone!r}; give one of {sorted(BIDDING_ZONES)} "
                   f"or an EIC code")


def cache_path(cache_dir, zone, year):
    return os.path.join(cache_dir, f"entsoe_day_ahead_{zone}_{year}.csv")


def download_entsoe_prices(zone, year, *, cache_dir=None, token=None, update=False,
                           session=None, timeout=60):
    """
    The hourly day-ahead prices of bidding ``zone`` (a key of
    ``BIDDING_ZONES`` or an EIC code) over calendar ``year`` in UTC, from the
    ENTSO-E API, one request per month. With ``cache_dir`` the series is
    kept as ``entsoe_day_ahead_<zone>_<year>.csv`` and read back from there
    unless ``update``.
    """
    path = cache_path(cache_dir, zone, year) if cache_dir else None
    if path and os.path.exists(path) and not update:
        return read_price_csv(path)

    import requests
    session = session or requests.Session()
    eic, key = _eic(zone), _token(token)
    months = pd.date_range(f"{year}-01-01", f"{year + 1}-01-01", freq="MS", tz="UTC")
    parts = []
    for start, end in zip(months[:-1], months[1:]):
        response = session.get(ENTSOE_API, timeout=timeout, params={
            "securityToken": key, "documentType": "A44",
            "in_Domain": eic, "out_Domain": eic,
            "periodStart": start.strftime("%Y%m%d%H%M"),
            "periodEnd": end.strftime("%Y%m%d%H%M"),
        })
        if response.status_code == 401:
            raise RuntimeError("ENTSO-E refused the security token (401)")
        try:
            parts.append(parse_entsoe_prices(response.content))
        except ValueError as exc:
            warnings.warn(f"{zone} {start:%Y-%m}: {exc}")
    if not parts:
        raise ValueError(f"no day-ahead prices for {zone} in {year}")
    prices = pd.concat(parts).groupby(level=0).mean()
    prices = prices[(prices.index >= months[0]) & (prices.index < months[-1])]
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        prices.rename_axis("time_utc").to_csv(path)
    return prices


def read_price_csv(path):
    """
    An hourly price series (EUR/MWh, UTC) from a CSV: one written by
    ``download_entsoe_prices`` (``time_utc``, ``price_eur_mwh``), or one
    exported from the ENTSO-E platform's day-ahead prices page - a ``MTU``
    column of ``"start - end"`` intervals, in UTC or CET/CEST as its header
    says, and a price column.
    """
    frame = pd.read_csv(path)
    columns = {c.lower(): c for c in frame.columns}
    time_column = next((columns[c] for c in columns if c.startswith(("time", "mtu", "datetime"))),
                       frame.columns[0])
    price_column = next((columns[c] for c in columns if "price" in c), None)
    if price_column is None:
        raise ValueError(f"{path}: no price column in {list(frame.columns)}")

    starts = frame[time_column].astype(str).str.split(" - ").str[0].str.strip()
    starts = starts.str.replace(r"\s*\((CET|CEST|UTC)\)$", "", regex=True)
    if starts.str.contains(r"(?:[+-]\d\d:?\d\d|Z)$", regex=True).all():
        times = pd.to_datetime(starts, utc=True)
    elif starts.str.match(r"\d\d\.\d\d\.\d{4}").all():
        times = pd.to_datetime(starts, format="%d.%m.%Y %H:%M")
    else:
        times = pd.to_datetime(starts)
    if times.dt.tz is None:
        if "utc" in time_column.lower():
            times = times.dt.tz_localize("UTC")
        else:
            times = (times.dt.tz_localize("Europe/Brussels", ambiguous="infer",
                                          nonexistent="shift_forward").dt.tz_convert("UTC"))
    values = pd.to_numeric(frame[price_column], errors="coerce")
    prices = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(times), name="price_eur_mwh")
    prices = prices.dropna().resample("1h").mean().dropna()
    prices.index.name = "time_utc"
    return prices


def load_prices(*, zone=None, years=None, csv=None, cache_dir=None, token=None):
    """
    The hourly prices a run is valued with: from ``csv`` (one path or
    several) when given, else downloaded for bidding ``zone`` and each of
    ``years``. Returns a ``pd.Series`` (EUR/MWh, hourly, UTC).
    """
    if csv:
        paths = [csv] if isinstance(csv, (str, os.PathLike)) else list(csv)
        prices = pd.concat([read_price_csv(p) for p in paths])
    else:
        if zone is None or not years:
            raise ValueError("give a csv, or a bidding zone and the years")
        prices = pd.concat([download_entsoe_prices(zone, int(y), cache_dir=cache_dir,
                                                   token=token)
                            for y in np.atleast_1d(years)])
    prices = prices.groupby(level=0).mean().sort_index()
    prices.name = "price_eur_mwh"
    return prices


def _aligned(prices, index):
    """
    The prices at each hour of ``index`` (hour starts, UTC): the same hour
    when the series covers it, else the series' mean for that month and
    hour of the day - so a weather year without prices of its own is still
    valued on the market's daily and seasonal shape.
    """
    hours = pd.DatetimeIndex(index).floor("1h")
    exact = prices.reindex(hours)
    if exact.notna().mean() >= 0.9:
        return exact.interpolate(limit_direction="both").to_numpy(), "hourly"
    profile = prices.groupby([prices.index.month, prices.index.hour]).mean()
    keys = pd.MultiIndex.from_arrays([hours.month, hours.hour])
    return profile.reindex(keys).to_numpy(), "month_hour"


def capture_price(prices, power):
    """
    ``(capture, baseload, alignment)`` of one output profile: ``power`` an
    hourly series (any unit, UTC; the stamp anywhere within its hour), the
    capture price Σ p·P / Σ P and the plain mean of the same aligned prices,
    in EUR/MWh. ``alignment`` says whether the prices were read hour by hour
    (``"hourly"``) or, the years not matching, as a month × hour profile
    (``"month_hour"``). The capture price over the baseload is the profile's
    value factor.
    """
    power = pd.Series(power).astype(float)
    price, alignment = _aligned(prices, power.index)
    weights = np.clip(power.to_numpy(), 0.0, None)
    ok = np.isfinite(price)
    if not ok.any() or weights[ok].sum() <= 0:
        return np.nan, np.nan, alignment
    capture = float(np.sum(price[ok] * weights[ok]) / weights[ok].sum())
    return capture, float(np.mean(price[ok])), alignment
