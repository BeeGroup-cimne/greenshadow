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
