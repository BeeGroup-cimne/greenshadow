# -*- coding: utf-8 -*-
"""ERA5-Land weather gathering, reused from ``hypercadaster_ES.weather``.

greenshadow no longer maintains its own copy of the ERA5-Land downloader: the
hypercadaster_ES implementation is a superset of it (ARCO analysis-ready Zarr
priority path with cdsapi fallback, GRIB de-accumulation of GHI/precipitation,
province-scale cache tiles, surface-pressure backfill) and returns the same
canonical hourly polars frame consumed by :mod:`greenshadow.shader`.

What it does not carry is how the sunshine splits between beam and sky.
ERA5-Land only publishes the global ``ssrd``; the direct part has to be
modelled from it, and any model has to guess the clouds from the GHI alone.
ERA5 itself - the 0.25 degree reanalysis ERA5-Land is downscaled from - also
publishes ``fdir``, the all-sky direct radiation its own clouds let through,
and ``tcc``, the cloud cover. This module adds them, as the point time series
the Climate Data Store serves for ERA5 single levels, in the same shape as
hypercadaster's ERA5-Land time series:

* :func:`download_ERA5_radiation` fetches ``ssrd``, ``fdir`` and ``tcc`` for
  one point and a date range into a CSV cache.
* :func:`load_ERA5_radiation` reads it back as hourly W/m2.
* :func:`load_ERA5Land_with_direct_radiation` is ``load_ERA5Land`` plus those
  columns, ready for ``irradiance_decomposition="era5"`` in the solar tables.

And the corrected weather of hypercadaster_ES (``weather.point_weather``,
1.7.1): ERA5-Land brought to a point's height with the grid's own lapse rate,
to its distance from the sea, and - where there are weather stations, which
today means Catalonia's XEMA (and AEMET with a key) - to the stations' daily
extremes and their monthly wind, irradiance, rain and dew point:

* :func:`glo30_dem_dir` lays the Copernicus GLO-30 tiles out as the DEM
  directory those corrections read heights from.
* :func:`corrected_point_weather` is the hourly weather at given points and
  heights, for the PV temperature losses per elevation band.
* :func:`station_ghi_factors` and :func:`calibrate_ghi` bring the GHI to the
  stations' pyranometers by month, before the beam / sky split.

Docs: https://github.com/BeeGroup-cimne/hypercadaster_ES
"""
import datetime as dt
import os
import shutil
import sys
import zipfile

import numpy as np
import pandas as pd
import polars as pl

from hypercadaster_ES.weather import (
    cleaning_pipe,
    transformation_pipe,
    load_ERA5Land,
    download_ERA5Land,
    ERA5Land_variables,
    closest_station_with_data,
    station_timeseries,
    weather_statistics,
    get_municipality_weather,
    write_epw,
    municipality_epw,
)

__all__ = [
    "cleaning_pipe",
    "transformation_pipe",
    "load_ERA5Land",
    "download_ERA5Land",
    "ERA5Land_variables",
    "closest_station_with_data",
    "station_timeseries",
    "weather_statistics",
    "get_municipality_weather",
    "write_epw",
    "municipality_epw",
    "ERA5_RADIATION_VARIABLES",
    "download_ERA5_radiation",
    "load_ERA5_radiation",
    "load_ERA5Land_with_direct_radiation",
    "glo30_dem_dir",
    "corrected_point_weather",
    "station_ghi_factors",
    "calibrate_ghi",
]


#: ERA5 single-level variables fetched for the beam/sky split, and the column
#: each becomes. ``ssrd`` is fetched alongside ``fdir`` so the beam fraction
#: is taken between two fields of the same model on the same cell.
ERA5_RADIATION_VARIABLES = (
    {"CDSLongName": "surface_solar_radiation_downwards",
     "CDSShortName": "ssrd", "name": "GHI_ERA5"},
    {"CDSLongName": "total_sky_direct_solar_radiation_at_surface",
     "CDSShortName": "fdir", "name": "directHorizontal"},
    {"CDSLongName": "total_cloud_cover",
     "CDSShortName": "tcc", "name": "totalCloudCover"},
)

_ERA5_TIMESERIES = "reanalysis-era5-single-levels-timeseries"

#: ERA5 is published about five days behind real time.
_ERA5_LAG_DAYS = 5


def _era5_cell(value):
    """Snap a coordinate to the 0.25 degree ERA5 grid."""
    return round(round(float(value) * 4.0) / 4.0, 2)


def _era5_filename(data_dir, start, end, lat, lon):
    return f"{data_dir}/era5_radiation_{start:%Y-%m-%d}_{end:%Y-%m-%d}_{lat:.2f}_{lon:.2f}.csv"


def _cached_era5(data_dir, start, end, lat, lon):
    """An existing cache file for this cell that covers ``start``..``end``."""
    if not os.path.isdir(data_dir):
        return None

    for name in sorted(os.listdir(data_dir)):
        if not (name.startswith("era5_radiation_") and name.endswith(".csv")):
            continue
        try:
            _, _, first, last, cell_lat, cell_lon = name[:-4].split("_")
            first = dt.date.fromisoformat(first)
            last = dt.date.fromisoformat(last)
        except ValueError:
            continue
        if (abs(float(cell_lat) - lat) < 1e-6 and abs(float(cell_lon) - lon) < 1e-6
                and first <= start and last >= end):
            return os.path.join(data_dir, name)

    return None


def _requested_dates(ym_range):
    """First and last day of ``ym_range``, the last held back to ERA5's lag."""
    start = min(ym_range)
    end = max(ym_range)
    start = start.date() if isinstance(start, dt.datetime) else start
    end = end.date() if isinstance(end, dt.datetime) else end
    latest = dt.date.today() - dt.timedelta(days=_ERA5_LAG_DAYS)
    return start, min(end, latest)


def download_ERA5_radiation(data_dir, ym_range, lat, lon, *, update=False):
    """
    Download ERA5 ``ssrd``, ``fdir`` and ``tcc`` for one point as a CSV.

    Uses the Climate Data Store's ``reanalysis-era5-single-levels-timeseries``
    point product - one request, one small CSV - and needs the same
    ``~/.cdsapirc`` as the ERA5-Land download. The point is snapped to the
    0.25 degree ERA5 grid, so municipalities on the same cell share a file.
    A cached file covering the period is reused unless ``update``.

    Parameters
    ----------
    data_dir : str
        Cache directory; may be the ERA5-Land one, the names do not collide.
    ym_range : sequence of date or datetime
        Period to cover, from its earliest to its latest day.
    lat, lon : float
        Point of interest, degrees.

    Returns
    -------
    str
        Path of the CSV: ``valid_time`` plus the raw ``ssrd`` and ``fdir`` in
        J/m2 accumulated over the hour ending at ``valid_time``, and ``tcc``
        as a fraction.
    """
    import cdsapi

    start, end = _requested_dates(ym_range)
    lat, lon = _era5_cell(lat), _era5_cell(lon)

    cached = None if update else _cached_era5(data_dir, start, end, lat, lon)
    if cached is not None:
        return cached

    os.makedirs(data_dir, exist_ok=True)
    filename = _era5_filename(data_dir, start, end, lat, lon)
    archive = filename.replace(".csv", ".zip")

    sys.stderr.write(f"\tDownloading ERA5 direct radiation for {lat}, {lon}, "
                     f"{start} to {end}\n")

    client = cdsapi.Client()
    client.retrieve(_ERA5_TIMESERIES, {
        "variable": [item["CDSLongName"] for item in ERA5_RADIATION_VARIABLES],
        "location": {"longitude": lon, "latitude": lat},
        "date": [f"{start:%Y-%m-%d}/{end:%Y-%m-%d}"],
        "data_format": "csv",
    }).download(archive)

    scratch = f"{data_dir}/tmp_era5_radiation"
    os.makedirs(scratch, exist_ok=True)

    try:
        with zipfile.ZipFile(archive) as bundle:
            members = [name for name in bundle.namelist() if name.endswith(".csv")]
            bundle.extractall(scratch)

        # The service may split the variables across files; they share the
        # time and the cell, and are joined on them.
        combined = None
        for member in members:
            frame = pd.read_csv(os.path.join(scratch, member))
            if combined is None:
                combined = frame
            else:
                keys = [key for key in ("valid_time", "latitude", "longitude")
                        if key in frame.columns and key in combined.columns]
                combined = combined.merge(frame, on=keys, how="outer")

        if combined is None:
            raise RuntimeError(f"{archive} holds no CSV")

        combined.to_csv(filename, index=False)

    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        if os.path.exists(archive):
            os.remove(archive)

    return filename


def load_ERA5_radiation(data_dir, lat, lon, ym_range, *, update=False):
    """
    ERA5 global, direct and cloud cover for one point, hourly.

    Downloads first when nothing cached covers the period (see
    :func:`download_ERA5_radiation`).

    Returns
    -------
    pandas.DataFrame
        ``time`` (UTC, the ERA5 stamp: the **end** of the hour the radiation
        was accumulated over), ``GHI_ERA5`` and ``directHorizontal`` in W/m2
        averaged over that hour, ``totalCloudCover`` from 0 to 1, and the
        cell's ``latitude`` and ``longitude``.
    """
    path = download_ERA5_radiation(data_dir, ym_range, lat, lon, update=update)
    frame = pd.read_csv(path)

    frame["time"] = pd.to_datetime(frame["valid_time"]).dt.tz_localize("UTC")
    start, end = _requested_dates(ym_range)
    frame = frame[(frame["time"].dt.date >= start) & (frame["time"].dt.date <= end)]

    out = pd.DataFrame({"time": frame["time"].to_numpy()})
    for item in ERA5_RADIATION_VARIABLES:
        values = frame[item["CDSShortName"]].to_numpy(dtype=float)
        if item["CDSShortName"] in ("ssrd", "fdir"):
            values = values / 3600.0          # J/m2 over an hour -> mean W/m2
        out[item["name"]] = values.clip(min=0.0)

    for column in ("latitude", "longitude"):
        if column in frame:
            out[column + "_ERA5"] = frame[column].to_numpy()

    return out.reset_index(drop=True)


def load_ERA5Land_with_direct_radiation(data_dir, lat_range, lon_range, ym_range,
                                        tz_local, *, era5_data_dir=None,
                                        update=False, **kwargs):
    """
    ``load_ERA5Land``, with ERA5's own direct radiation and cloud cover joined.

    Everything ``load_ERA5Land`` returns is kept as it is - its 0.1 degree GHI
    stays the GHI. What is added, per hour, is ERA5's ``directHorizontal``,
    the ``GHI_ERA5`` it is a share of, and ``totalCloudCover``, taken at the
    centre of ``lat_range`` / ``lon_range``. With
    ``irradiance_decomposition="era5"`` the solar tables then split the
    ERA5-Land GHI by ERA5's own beam fraction instead of modelling it.

    ``era5_data_dir`` defaults to ``data_dir``; ``kwargs`` go to
    ``load_ERA5Land``. If the ERA5 download fails the ERA5-Land frame is
    returned without the extra columns and a warning is written, so the solar
    tables fall back to a modelled split rather than stopping the run.
    """
    weather = load_ERA5Land(
        data_dir=data_dir, lat_range=lat_range, lon_range=lon_range,
        ym_range=ym_range, tz_local=tz_local, update=update, **kwargs)

    lat = (min(lat_range) + max(lat_range)) / 2.0
    lon = (min(lon_range) + max(lon_range)) / 2.0

    if weather.is_empty() and kwargs.get("use_point_location", True):
        # hypercadaster_ES caches a point's series under its whole-degree box:
        # the first point asked for in a box is the one kept, and another
        # point of the same box filters it down to nothing. Each such point
        # gets its own cache directory.
        point_dir = os.path.join(data_dir, f"era5land_point_{lat:.1f}_{lon:.1f}")
        sys.stderr.write(f"\tERA5-Land: the cache of this degree square holds another "
                         f"point; loading {lat:.1f}, {lon:.1f} into {point_dir}\n")
        weather = load_ERA5Land(
            data_dir=point_dir, lat_range=lat_range, lon_range=lon_range,
            ym_range=ym_range, tz_local=tz_local, update=update, **kwargs)

    try:
        radiation = load_ERA5_radiation(
            era5_data_dir or data_dir, lat, lon, ym_range, update=update)
    except Exception as error:  # the CDS is a network service; degrade, do not die
        sys.stderr.write(f"\tWarning: ERA5 direct radiation unavailable ({error}); "
                         f"the beam/sky split will be modelled from GHI\n")
        return weather

    radiation = pl.from_pandas(
        radiation[["time", "GHI_ERA5", "directHorizontal", "totalCloudCover"]]
    ).with_columns(pl.col("time").dt.cast_time_unit("us").dt.convert_time_zone("UTC"))

    time_dtype = weather.schema["time"]
    radiation = radiation.with_columns(pl.col("time").cast(time_dtype))

    return weather.join(radiation, on="time", how="left")


# --------------------------------------------------------------------------- #
# Corrected weather (hypercadaster_ES.weather.point_weather)
# --------------------------------------------------------------------------- #

def glo30_dem_dir(bounds, tile_dir, out_dir, *, margin_deg=0.25):
    """
    The Copernicus GLO-30 tiles over ``bounds`` (lon0, lat0, lon1, lat1,
    EPSG:4326) and ``margin_deg`` around, downloaded once into ``tile_dir``
    (``pipelines.dem_terrain.download_copernicus_tiles``) and linked into
    ``{out_dir}/tiles/``: the layout hypercadaster_ES reads the heights of
    points and of ERA5-Land's 0.1 degree cells from. Returns ``out_dir``, or
    None when no tile covers the area.
    """
    from .pipelines.dem_terrain import download_copernicus_tiles

    lon0, lat0, lon1, lat1 = bounds
    tiles = download_copernicus_tiles(
        (lon0 - margin_deg, lat0 - margin_deg, lon1 + margin_deg, lat1 + margin_deg),
        tile_dir)
    if not tiles:
        return None
    links = os.path.join(out_dir, "tiles")
    os.makedirs(links, exist_ok=True)
    for tile in tiles:
        link = os.path.join(links, os.path.basename(tile))
        if not os.path.exists(link):
            os.symlink(os.path.abspath(tile), link)
    return out_dir


def corrected_point_weather(grid_dir, latitudes, longitudes, years, *, elevations=None,
                            dem_dir=None, census_dir=None, land=None, stations=None,
                            tz_local="Europe/Madrid"):
    """
    The hourly weather at each point, corrected by hypercadaster_ES
    (``weather.point_weather``): ERA5-Land's four grid points around it,
    brought to its height (``elevations``, with the cells' heights from
    ``dem_dir``, e.g. :func:`glo30_dem_dir`), to its distance from the sea
    (``census_dir``: Spain's census tracts, or ``land``: any land polygons;
    neither, no sea correction) and to the weather ``stations``
    (``hypercadaster_ES.station_correction.load_observations``; None, no
    station correction), and mixed bilinearly hour by hour.

    The ERA5-Land grid of each whole-degree box is cached in ``grid_dir`` in
    hypercadaster_ES' ``averaged`` mode: every column, the temperature too,
    describes the hour ending at its stamp (``shader._attach_weather`` tells
    such a frame from the sun it stores and moves it whole by -30 min).

    Returns a list of pandas frames, one per point, in the order given.
    """
    from hypercadaster_ES.weather import point_weather

    latitudes = [float(v) for v in np.atleast_1d(latitudes)]
    longitudes = [float(v) for v in np.atleast_1d(longitudes)]
    frame = point_weather(
        grid_dir, latitudes, longitudes, sorted({int(y) for y in years}),
        elevation=None if elevations is None else [float(v) for v in np.atleast_1d(elevations)],
        dem_dir=dem_dir, census_dir=census_dir, land=land, stations=stations,
        station_factors=stations is not None, mode="averaged", tz_local=tz_local)
    if frame.is_empty():
        raise RuntimeError("hypercadaster_ES.point_weather returned no weather")
    out = []
    for point in range(len(latitudes)):
        rows = frame.filter(pl.col("point") == point).drop("point").to_pandas()
        rows["time"] = pd.to_datetime(rows["time"], utc=True)
        out.append(rows)
    return out


def station_ghi_factors(grid_dir, latitude, longitude, years, *, stations, dem_dir=None,
                        tz_local="Europe/Madrid"):
    """
    The GHI factor of each month at a point: what the weather stations'
    pyranometers make of ERA5-Land's GHI there (hypercadaster_ES'
    ``station_factors``: per station and month the observed over the
    modelled irradiation, the network's median and the anomalies of the
    stations within ~10 km, fading to the median). A ``pandas.Series``
    indexed by (year, month); empty when the stations have no irradiance.

    Worked out as the ratio of the point's monthly GHI with and without the
    station factors, so it is the calibration alone, whatever ERA5-Land's
    interpolation to the point.
    """
    from hypercadaster_ES.weather import point_weather

    kwargs = dict(dem_dir=dem_dir, stations=stations, mode="averaged", tz_local=tz_local)
    years = sorted({int(y) for y in years})
    monthly = []
    for factors in (True, False):
        frame = point_weather(grid_dir, float(latitude), float(longitude), years,
                              station_factors=factors, **kwargs).to_pandas()
        # The month of the hour ending at each stamp, as the factors are.
        hour = pd.to_datetime(frame["time"], utc=True) - pd.Timedelta(minutes=30)
        monthly.append(frame["GHI"].groupby([hour.dt.year, hour.dt.month]).sum())
    ratio = (monthly[0] / monthly[1]).replace([np.inf, -np.inf], np.nan).dropna()
    ratio.index.names = ["year", "month"]
    if not ((ratio - 1.0).abs() > 1e-6).any():
        return ratio.iloc[:0]          # no pyranometer among the stations
    return ratio


def calibrate_ghi(weather, factors):
    """
    ``weather`` (an ERA5-Land frame, polars or pandas) with its ``GHI`` -
    and the ``DNI`` and ``DHI`` split from it, when there - multiplied by
    ``factors`` (:func:`station_ghi_factors`) by the month of the hour
    ending at each stamp; months without a factor are left as they are.
    ERA5's own ``GHI_ERA5`` and ``directHorizontal`` stay: only their ratio,
    the beam share, is used (``irradiance_decomposition="era5"``).
    """
    if factors is None or not len(factors):
        return weather
    polars = isinstance(weather, pl.DataFrame)
    frame = weather.to_pandas() if polars else weather.copy()
    hour = pd.to_datetime(frame["time"], utc=True) - pd.Timedelta(minutes=30)
    key = pd.MultiIndex.from_arrays([hour.dt.year, hour.dt.month])
    scale = factors.reindex(key).fillna(1.0).to_numpy(dtype=float)
    for column in ("GHI", "DNI", "DHI"):
        if column in frame:
            frame[column] = frame[column].to_numpy(dtype=float) * scale
    return pl.from_pandas(frame) if polars else frame
