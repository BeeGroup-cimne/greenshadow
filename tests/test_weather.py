# -*- coding: utf-8 -*-
"""ERA5-Land through hypercadaster_ES: a second point of a cached degree square. Offline."""

import datetime as dt
import os

import polars as pl

from greenshadow import weather


def test_second_point_of_a_cached_square(tmp_path, monkeypatch):
    """The box cache holds another point: this one is loaded into its own directory."""
    calls = []

    def fake_load(data_dir, **kwargs):
        calls.append(data_dir)
        if data_dir == str(tmp_path):        # the shared cache, filtered down to nothing
            return pl.DataFrame({"time": [], "GHI": []})
        return pl.DataFrame({"time": [dt.datetime(2023, 1, 1)], "GHI": [0.0]})

    def no_radiation(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(weather, "load_ERA5Land", fake_load)
    monkeypatch.setattr(weather, "load_ERA5_radiation", no_radiation)
    out = weather.load_ERA5Land_with_direct_radiation(
        str(tmp_path), [39.004, 39.004], [-7.97, -7.97],
        [dt.datetime(2023, 1, 1), dt.datetime(2023, 12, 31)], "Europe/Lisbon")
    assert len(out) == 1
    assert calls == [str(tmp_path), os.path.join(str(tmp_path), "era5land_point_39.0_-8.0")]


# ---------------------------------------------------------------- hour stamps

def _frame(averaged):
    """A day of Lleida: the stored sun at the stamp, or 30 min before it."""
    import pandas as pd
    import pvlib

    times = pd.date_range("2023-06-21", periods=24, freq="1h", tz="UTC")
    sun = pvlib.solarposition.get_solarposition(
        times - pd.Timedelta(minutes=30 if averaged else 0), 41.67, 0.55)
    return pd.DataFrame({"time": times, "latitude": 41.67, "longitude": 0.55,
                         "sunElevation": sun["elevation"].to_numpy(),
                         "GHI": [float(i) for i in range(24)],
                         "airTemperature": [float(i) for i in range(24)]})


def test_weather_is_averaged():
    from greenshadow.shader import _weather_is_averaged

    assert not _weather_is_averaged(_frame(False))
    assert _weather_is_averaged(_frame(True))
    assert not _weather_is_averaged(_frame(False).drop(columns="sunElevation"))


def test_only_hour_means_move():
    # Temperature is ERA5's value at the stamp, GHI the mean of the hour
    # before it: at 12:00 the temperature is the 12:00 record, the GHI half
    # way between the 12:00 and 13:00 records (the hours ending at them).
    import pandas as pd

    from greenshadow.shader import _attach_weather

    target = pd.DataFrame({"datetime_utc": pd.to_datetime(["2023-06-21 12:00"], utc=True)})
    out = _attach_weather(target.copy(), _frame(False), lat=41.67, lon=0.55,
                          decomposition="weather")
    assert out["airTemperature"].iloc[0] == 12.0
    assert out["GHI"].iloc[0] == 12.5
    # A frame averaged over the hour ending at its stamp moves whole.
    out = _attach_weather(target.copy(), _frame(True), lat=41.67, lon=0.55,
                          decomposition="weather")
    assert out["airTemperature"].iloc[0] == 12.5
    assert out["GHI"].iloc[0] == 12.5


# ---------------------------------------------------------- GHI calibration

def test_calibrate_ghi():
    import pandas as pd
    import pytest

    frame = pd.DataFrame({
        "time": pd.to_datetime(["2023-01-01 00:00", "2023-01-15 12:00", "2023-02-01 00:00",
                                "2023-02-01 01:00", "2023-03-10 12:00"], utc=True),
        "GHI": [100.0] * 5, "GHI_ERA5": [100.0] * 5, "DNI": [50.0] * 5})
    factors = pd.Series([0.9, 1.1], index=pd.MultiIndex.from_tuples(
        [(2023, 1), (2023, 2)], names=["year", "month"]))
    out = weather.calibrate_ghi(frame, factors)
    # The stamp closes the hour it describes: 1 February 00:00 is January's.
    assert out["GHI"].tolist() == pytest.approx([100.0, 90.0, 90.0, 110.0, 100.0])
    assert out["DNI"].tolist() == pytest.approx([50.0, 45.0, 45.0, 55.0, 50.0])
    assert out["GHI_ERA5"].tolist() == [100.0] * 5            # only its beam share is used
    # 2022's last hour (stamped 2023-01-01 00:00) has no factor: unchanged.
    assert weather.calibrate_ghi(pl.from_pandas(frame), factors)["GHI"].to_list() == \
        pytest.approx([100.0, 90.0, 90.0, 110.0, 100.0])
    assert weather.calibrate_ghi(frame, factors.iloc[:0]) is frame
