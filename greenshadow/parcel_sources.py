# -*- coding: utf-8 -*-
"""
greenshadow.parcel_sources

Agricultural parcels from any region in one schema, so that the crop model
and the PV planners do not depend on SIGPAC: phase F4b of
``docs/pv_systems_costs_agrivoltaics_plan.md`` (§7.7).

``PARCEL_COLUMNS``, aligned with fiboa:

* ``parcel_id``, ``year``, ``geometry``;
* ``land_use_code`` and ``land_use_source``: the source's own code and the
  system it belongs to (``"sigpac"``, ``"fiboa:pt"`` ...);
* ``hcat_code``: the crop in the Hierarchical Crop and Agriculture Taxonomy
  (HCAT, EuroCrops), where the source gives it;
* ``crop_group``: the crop of the crop catalogue (``crop_light``) the
  parcel grows, and ``crop_source`` where that came from;
* ``is_agricultural``, ``is_permanent_crop``, ``irrigated``.

A ``CropSourceAdapter`` per region fills it:

* ``SigpacAdapter`` (Spain): SIGPAC recintos and FEGA's declared crops,
  keeping every SIGPAC column - the Catalan runs do not change.
* ``FiboaAdapter``: any fiboa GeoParquet with HCAT codes, read in place for
  the area's bounding box (DuckDB over HTTP). ``PortugalAdapter`` is IFAP's
  parcel identification as Fields of the World mirror it on source.coop.

HCAT codes map to the crop catalogue through
``greenshadow/data/crop_mappings/hcat.csv``, by their longest matching prefix
(``hcat_crop``).
"""

import hashlib
import pathlib
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

DATA_DIR = pathlib.Path(__file__).parent / "data"
HCAT_MAPPING_PATH = DATA_DIR / "crop_mappings" / "hcat.csv"

PARCEL_COLUMNS = (
    "parcel_id", "year", "land_use_code", "land_use_source", "hcat_code", "crop_group",
    "crop_source", "is_agricultural", "is_permanent_crop", "irrigated", "geometry",
)

#: SIGPAC uses of permanent crops.
SIGPAC_PERMANENT_USES = {"CF", "CI", "CS", "CV", "FF", "FL", "FS", "FV", "FY", "OC", "OF", "OP",
                         "OV", "VF", "VI", "VO"}


# ============================================================
# HCAT
# ============================================================

@lru_cache(maxsize=4)
def _hcat_table(path):
    table = pd.read_csv(path, dtype={"hcat_prefix": str, "crop": str}, keep_default_na=False)
    rows = {row.hcat_prefix: (row.crop or None, bool(row.agricultural), bool(row.permanent))
            for row in table.itertuples()}
    return rows


def hcat_crop(code, path=None):
    """
    ``(crop, is_agricultural, is_permanent)`` of an HCAT ``code`` (10 digits,
    as an int or a string): the row of the mapping with the longest prefix of
    it; ``(None, False, False)`` for a code that is not agriculture or none.
    """
    if code is None or pd.isna(code):
        return None, False, False
    digits = str(int(code)) if not isinstance(code, str) else code.strip()
    table = _hcat_table(str(path or HCAT_MAPPING_PATH))
    for length in range(len(digits), 1, -1):
        row = table.get(digits[:length])
        if row is not None:
            return row
    return None, False, False


# ============================================================
# ADAPTERS
# ============================================================

class CropSourceAdapter:
    """
    Where a region's agricultural parcels come from. ``load`` returns a
    GeoDataFrame with ``PARCEL_COLUMNS`` (plus whatever the source carries)
    in ``crs``.
    """

    name = "abstract"

    def load(self, *args, **kwargs):
        raise NotImplementedError


class SigpacAdapter(CropSourceAdapter):
    """
    Spain: the SIGPAC recintos of ``municipality_codes`` and, with
    ``declared_crops``, FEGA's declared crops of the campaign
    (``rural_parcels``). Every SIGPAC column is kept; ``crop_group`` is the
    declared crop (the main one) or the one the use stands for, the crop
    catalogue's ``declared`` deciding as the planner does.
    """

    name = "sigpac"

    def __init__(self, crop_catalogue=None, declared_crops=True):
        self.crop_catalogue = crop_catalogue
        self.declared_crops = declared_crops

    def load(self, municipality_codes, year, workdir, crs=None):
        from .rural_parcels import (SIGPAC_AGRICULTURAL_USES, attach_declared_crops,
                                    load_spanish_declared_crops,
                                    load_spanish_sigpac_parcels, sigpac_parcel_id)
        from .crop_light import load_crop_catalogue

        parcels = load_spanish_sigpac_parcels(municipality_codes, year, workdir, crs)
        if self.declared_crops:
            parcels = attach_declared_crops(
                parcels, load_spanish_declared_crops(municipality_codes, year, workdir, crs))
        catalogue = self.crop_catalogue or load_crop_catalogue()
        uses = parcels["uso_sigpac"].astype(str)
        irrigated = parcels.get("declared_irrigated")
        if irrigated is None or irrigated.isna().all():
            irrigated = pd.to_numeric(parcels.get("coef_regadio"), errors="coerce") > 0
        crops = []
        for _, parcel in parcels.iterrows():
            crop, source = catalogue.declared(
                parcel.get("uso_sigpac"), None,
                product=_value(parcel.get("declared_product")),
                secondary=_value(parcel.get("declared_secondary_product")))
            crops.append((crop.key.split("+")[0] if not crop.fallback else None, source))
        parcels["parcel_id"] = sigpac_parcel_id(parcels)
        parcels["year"] = year
        parcels["land_use_code"] = uses
        parcels["land_use_source"] = "sigpac"
        parcels["hcat_code"] = np.nan
        parcels["crop_group"] = [crop for crop, _ in crops]
        parcels["crop_source"] = [source for _, source in crops]
        parcels["is_agricultural"] = uses.isin(SIGPAC_AGRICULTURAL_USES).to_numpy()
        parcels["is_permanent_crop"] = uses.isin(SIGPAC_PERMANENT_USES).to_numpy()
        parcels["irrigated"] = irrigated.astype("boolean").to_numpy() if hasattr(
            irrigated, "astype") else irrigated
        return parcels


def _value(item):
    if item is None or (isinstance(item, float) and np.isnan(item)):
        return None
    return item


class FiboaAdapter(CropSourceAdapter):
    """
    Any fiboa GeoParquet with HCAT codes (``url``, a path or an https URL),
    read for an area's bounding box with DuckDB: the published file is
    queried in place through its per-feature ``bbox`` column, nothing else
    downloaded. The fields that intersect the area are cached under
    ``workdir``. ``source`` names the code system (``"fiboa:pt"``).
    """

    name = "fiboa"

    def __init__(self, url, source, *, country=""):
        self.url = url
        self.source = source
        self.country = country

    def query(self, bounds):
        import duckdb

        con = duckdb.connect()
        con.execute("INSTALL spatial; LOAD spatial;")
        if str(self.url).startswith("http"):
            con.execute("INSTALL httpfs; LOAD httpfs;")
        x0, y0, x1, y1 = bounds
        frame = con.execute(f"""
            SELECT id, "crop:code" AS crop_code, "hcat:code" AS hcat_code,
                   "hcat:name" AS hcat_name, "metrics:area" AS area_m2,
                   ST_AsWKB(geometry) AS wkb
            FROM read_parquet('{self.url}')
            WHERE bbox.xmin <= {x1} AND bbox.xmax >= {x0}
              AND bbox.ymin <= {y1} AND bbox.ymax >= {y0}""").fetchdf()
        geometry = gpd.GeoSeries.from_wkb(frame.pop("wkb").apply(bytes), crs=4326)
        return gpd.GeoDataFrame(frame, geometry=geometry, crs=4326)

    def load(self, area, year, workdir=None, crs=None, *, area_crs=4326):
        """
        The fields intersecting ``area`` (a polygon in ``area_crs``) of the
        file's edition ``year``, in the parcel schema.
        """
        area = gpd.GeoSeries([area], crs=area_crs).to_crs(4326).iloc[0]
        cache = None
        if workdir is not None:
            digest = hashlib.sha1(f"{self.url}|{area.wkb_hex}".encode()).hexdigest()[:12]
            cache = pathlib.Path(workdir) / f"{self.name}_{self.country or 'x'}_{year}_{digest}.parquet"
            if cache.exists():
                fields = gpd.read_parquet(cache)
                return fields.to_crs(crs) if crs else fields
        fields = self.query(area.bounds)
        fields = fields[fields.intersects(area)].reset_index(drop=True)
        mapped = [hcat_crop(code) for code in fields["hcat_code"]]
        fields["parcel_id"] = [f"{self.country}-{year}-{i}" for i in fields["id"]]
        fields["year"] = year
        fields["land_use_code"] = fields["crop_code"].astype(str).str.strip()
        fields["land_use_source"] = self.source
        fields["crop_group"] = [crop for crop, _, _ in mapped]
        fields["crop_source"] = np.where(fields["crop_group"].notna(), "declaration", None)
        fields["is_agricultural"] = [agri for _, agri, _ in mapped]
        fields["is_permanent_crop"] = [perm for _, _, perm in mapped]
        fields["irrigated"] = pd.array([pd.NA] * len(fields), dtype="boolean")
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            fields.to_parquet(cache)
        return fields.to_crs(crs) if crs else fields


#: IFAP's parcel identification (iSIP) as Fields of the World mirror it.
PORTUGAL_FIELDS_URL = ("https://data.source.coop/ftw/harmonized-field-data/pt/"
                       "year={year}/pt-{year}.parquet")


class PortugalAdapter(FiboaAdapter):
    """
    Portugal: IFAP's declared parcels (iSIP), 2017-2025 except 2024, from the
    Fields of the World GeoParquet mirror on source.coop, with HCAT codes. A
    fifth to a third of the fields before 2025 carry no crop code (a land
    cover only); use the latest edition.
    """

    name = "ifap"

    def __init__(self):
        super().__init__(PORTUGAL_FIELDS_URL, "fiboa:pt", country="PT")

    def load(self, area, year=2025, workdir=None, crs="EPSG:3763", *, area_crs=4326):
        self.url = PORTUGAL_FIELDS_URL.format(year=year)
        return super().load(area, year, workdir, crs, area_crs=area_crs)


def agricultural_parcels(parcels):
    """
    The agricultural parcels: ``is_agricultural`` where the parcels carry the
    common schema, SIGPAC's agricultural uses
    (``rural_parcels.filter_agricultural_parcels``) otherwise.
    """
    if "uso_sigpac" in parcels:
        from .rural_parcels import filter_agricultural_parcels
        return filter_agricultural_parcels(parcels)
    if "is_agricultural" not in parcels:
        raise KeyError("parcels need uso_sigpac (SIGPAC) or is_agricultural (parcel schema)")
    return parcels[parcels["is_agricultural"].astype("boolean").fillna(False).to_numpy()]
