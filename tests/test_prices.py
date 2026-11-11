# -*- coding: utf-8 -*-
"""Day-ahead prices and capture prices (greenshadow.prices)."""

import warnings

import numpy as np
import pandas as pd
import pytest

from greenshadow import prices as gp
from greenshadow.parcel_pv import Economics, monte_carlo_draws, scenario_price, win_rates
from greenshadow.site_factors import (EnergyFactors, LossModel, compute_site_loss_factors,
                                      site_factors_for, weighted_chain)

from test_site_factors import LLEIDA, _synthetic_weather

NS = "urn:iec62325.351:tc57wg16:451-3:publicationdocument:7:3"


def _document(periods):
    """An A44 document; ``periods`` is ``[(start, end, resolution, {position: price}, curve)]``."""
    series = []
    for start, end, resolution, points, curve in periods:
        body = "".join(f"<Point><position>{p}</position><price.amount>{v}</price.amount>"
                       f"</Point>" for p, v in points.items())
        series.append(
            f"<TimeSeries><curveType>{curve}</curveType><Period><timeInterval>"
            f"<start>{start}</start><end>{end}</end></timeInterval>"
            f"<resolution>{resolution}</resolution>{body}</Period></TimeSeries>")
    return (f'<?xml version="1.0" encoding="UTF-8"?><Publication_MarketDocument xmlns="{NS}">'
            + "".join(series) + "</Publication_MarketDocument>").encode()


def test_parse_hourly_and_quarter_hourly():
    content = _document([
        # Hourly, curve A03: position 2 is left out and repeats position 1.
        ("2025-09-29T22:00Z", "2025-09-30T02:00Z", "PT60M", {1: 50, 3: 70, 4: 80}, "A03"),
        # Quarter-hourly: averaged to the hour.
        ("2025-09-30T22:00Z", "2025-09-30T23:00Z", "PT15M", {1: 10, 2: 20, 3: 30, 4: 40},
         "A01"),
    ])
    prices = gp.parse_entsoe_prices(content)
    assert str(prices.index.tz) == "UTC"
    assert prices.loc["2025-09-29 22:00"] == 50
    assert prices.loc["2025-09-29 23:00"] == 50
    assert prices.loc["2025-09-30 01:00"] == 80
    assert prices.loc["2025-09-30 22:00"] == 25


def test_acknowledgement_raises():
    content = (b'<Acknowledgement_MarketDocument xmlns="urn:x"><Reason><code>999</code>'
               b'<text>No matching data found</text></Reason></Acknowledgement_MarketDocument>')
    with pytest.raises(ValueError, match="No matching data"):
        gp.parse_entsoe_prices(content)


def test_no_token(monkeypatch):
    for variable in gp.TOKEN_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    with pytest.raises(RuntimeError, match="ENTSOE_API_KEY"):
        gp.download_entsoe_prices("ES", 2023)


def test_unknown_zone():
    with pytest.raises(KeyError):
        gp._eic("XX")
    assert gp._eic("10YES-REE------0") == "10YES-REE------0"


def test_website_export(tmp_path):
    path = tmp_path / "export.csv"
    path.write_text('"MTU (CET/CEST)","Day-ahead Price [EUR/MWh]","Currency","BZN|ES"\n'
                    '"01.01.2023 00:00 - 01.01.2023 01:00","10.5","EUR",""\n'
                    '"01.01.2023 01:00 - 01.01.2023 02:00","12.0","EUR",""\n'
                    '"01.07.2023 12:00 - 01.07.2023 13:00","-","EUR",""\n')
    prices = gp.read_price_csv(path)
    # CET is an hour ahead of UTC in winter; the missing price is dropped.
    assert prices.index[0] == pd.Timestamp("2022-12-31 23:00", tz="UTC")
    assert prices.tolist() == [10.5, 12.0]


class _Session:
    """Answers each monthly request with a flat price: the month's number."""

    def __init__(self):
        self.calls = 0

    def get(self, url, timeout, params):
        self.calls += 1
        start = pd.Timestamp(params["periodStart"], tz="UTC")
        end = pd.Timestamp(params["periodEnd"], tz="UTC")
        n = int((end - start) / pd.Timedelta("1h"))
        content = _document([(start.strftime("%Y-%m-%dT%H:%MZ"), end.strftime("%Y-%m-%dT%H:%MZ"),
                              "PT60M", {1: start.month}, "A03")])
        return type("Response", (), {"status_code": 200, "content": content})()


def test_download_and_cache(tmp_path):
    session = _Session()
    prices = gp.download_entsoe_prices("ES", 2023, cache_dir=tmp_path, token="t",
                                       session=session)
    assert session.calls == 12 and len(prices) == 8760
    assert prices.loc["2023-02-10 12:00"] == 2
    again = gp.download_entsoe_prices("ES", 2023, cache_dir=tmp_path, session=None)
    assert again.equals(prices.rename_axis("time_utc")) or np.allclose(again, prices)
    assert session.calls == 12


def _market(year=2023):
    """Cheap at midday, dear in the morning and the evening (the duck curve)."""
    index = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="1h", tz="UTC")
    hour = index.hour.to_numpy()
    return pd.Series(60.0 - 40.0 * np.exp(-((hour - 12) / 3.0) ** 2), index=index)


def test_capture_price_alignment():
    market = _market()
    midday = pd.Series((market.index.hour == 12).astype(float), index=market.index)
    capture, baseload, alignment = gp.capture_price(market, midday)
    assert alignment == "hourly" and capture == pytest.approx(20.0)
    assert baseload == pytest.approx(market.mean())
    # A weather year the prices do not cover is valued on their month × hour shape.
    other = midday.copy()
    other.index = other.index - pd.DateOffset(years=3)
    capture, _, alignment = gp.capture_price(market, other)
    assert alignment == "month_hour" and capture == pytest.approx(20.0)


@pytest.fixture(scope="module")
def priced_factors():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compute_site_loss_factors(_synthetic_weather(), *LLEIDA, years=2023,
                                         prices=_market(),
                                         mountings=("fixed", "vertical_EW", "single_axis"))


def test_capture_by_orientation(priced_factors):
    table = priced_factors
    assert (table.price_alignment == "hourly").all()
    assert table.baseload_price_eur_mwh.nunique() == 1
    south = site_factors_for(table, "fixed", 30.0, 180.0)
    fence = site_factors_for(table, "vertical_EW")
    tracker = site_factors_for(table, "single_axis")
    # Under a duck curve the fence, producing morning and evening, captures
    # most; a South table, peaking at noon, least.
    assert south.capture_price_eur_mwh < tracker.capture_price_eur_mwh \
        < fence.capture_price_eur_mwh < south.baseload_price_eur_mwh


def test_capture_reaches_the_chain(priced_factors):
    factors = EnergyFactors(LossModel(agricultural=True), priced_factors)
    east = factors.chain("fixed", 10.0, 90.0)
    west = factors.chain("fixed", 10.0, 270.0)
    tent = weighted_chain([east, west], [1.0, 3.0])
    expected = (east["capture_price_eur_mwh"] + 3 * west["capture_price_eur_mwh"]) / 4
    assert tent["capture_price_eur_mwh"] == pytest.approx(expected)
    # Without prices it is NaN, and the fixed price is used.
    plain = EnergyFactors(LossModel()).chain("fixed", 30.0, 180.0)
    assert np.isnan(plain["capture_price_eur_mwh"])


def test_scenario_price():
    record = {"capture_price_eur_mwh": 33.0}
    assert scenario_price(record, Economics()) == 40.0
    assert scenario_price(record, Economics(price_mode="capture")) == 33.0
    assert scenario_price({"capture_price_eur_mwh": np.nan},
                          Economics(price_mode="capture")) == 40.0
    with pytest.raises(ValueError):
        scenario_price(record, Economics(price_mode="spot"))


def test_win_rates_scale_each_scenario_price():
    economics = Economics()
    table = pd.DataFrame({"npv_eur": [100.0, 90.0], "energy_mwh": [1000.0, 1000.0],
                          "feasible": [True, True]})
    draws = monte_carlo_draws(300, economics, seed=2)
    plain, _ = win_rates(table, draws, economics)
    fixed, _ = win_rates(table.assign(price_eur_mwh=40.0), draws, economics)
    assert np.array_equal(plain, fixed)
    # The second earns more per MWh: dear prices favour it.
    captured, _ = win_rates(table.assign(price_eur_mwh=[30.0, 45.0]), draws, economics)
    assert captured[1] > plain[1]
