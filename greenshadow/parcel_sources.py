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
* ``FVGAdapter`` (Friuli-Venezia Giulia, F9): the Italian cadastral parcels
  (``italian_cadastral_parcels``), their crop from the JRC's EU crop map
  (``eucropmap_crops``) where no declaration is open, the vineyards and
  orchards of the regional technical map, and the natural permanent
  meadows of LR 9/2005, which are left out of every plant.

Two optional columns say a parcel may not be built on: ``pv_excluded`` and
its ``exclusion_reason``; ``agricultural_parcels`` drops those parcels.

HCAT codes map to the crop catalogue through
``greenshadow/data/crop_mappings/hcat.csv``, by their longest matching prefix
(``hcat_crop``).
"""

import hashlib
import pathlib
import warnings
from functools import lru_cache

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

DATA_DIR = pathlib.Path(__file__).parent / "data"
HCAT_MAPPING_PATH = DATA_DIR / "crop_mappings" / "hcat.csv"
EUCROPMAP_MAPPING_PATH = DATA_DIR / "crop_mappings" / "eucropmap.csv"

#: The JRC's EU crop map (d'Andrimont et al.), 10 m, EPSG:3035, CC BY 4.0:
#: one GeoTIFF for the EU, read window by window over HTTP.
EUCROPMAP_URLS = {
    2018: "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EUCROPMAP/2018/"
          "EUCROPMAP_2018.tif",
    2022: "https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/EUCROPMAP/2022/"
          "EU_CropMap_22_v1_stratum_EU27-HR.tif",
}

#: Below this share of its pixels in one class, a parcel's crop from a map is
#: unknown and takes the pessimistic default profile (plan §7.7).
MIN_CROP_PURITY = 0.6

#: Italy's cadastral parcels, the Agenzia delle Entrate's INSPIRE WFS (CC BY
#: 4.0): GML 3.2 in RDN2008 geographic (EPSG:6706), latitude first.
ITALIAN_CADASTRE_WFS = "https://wfs.cartografia.agenziaentrate.gov.it/inspire/wfs/owfs01.php"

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
    (``rural_parcels.filter_agricultural_parcels``) otherwise; without those
    marked ``pv_excluded``.
    """
    if "pv_excluded" in parcels:
        parcels = parcels[~parcels["pv_excluded"].astype("boolean").fillna(False).to_numpy()]
    if "uso_sigpac" in parcels:
        from .rural_parcels import filter_agricultural_parcels
        return filter_agricultural_parcels(parcels)
    if "is_agricultural" not in parcels:
        raise KeyError("parcels need uso_sigpac (SIGPAC) or is_agricultural (parcel schema)")
    return parcels[parcels["is_agricultural"].astype("boolean").fillna(False).to_numpy()]


# ============================================================
# CROP MAPS
# ============================================================

@lru_cache(maxsize=2)
def _eucropmap_table(path):
    table = pd.read_csv(path, keep_default_na=False)
    return {int(row.code): (row.crop or None, bool(row.agricultural), bool(row.permanent))
            for row in table.itertuples()}


def eucropmap_class(code, path=None):
    """``(crop, is_agricultural, is_permanent)`` of an EU crop map class."""
    if code is None or pd.isna(code):
        return None, False, False
    return _eucropmap_table(str(path or EUCROPMAP_MAPPING_PATH)).get(int(code),
                                                                     (None, False, False))


def _crop_map_window(parcels, source, cache_path=None):
    """The crop map under ``parcels`` (array, transform, crs), cached as a GeoTIFF."""
    import rasterio
    from rasterio.windows import from_bounds

    if cache_path is not None and pathlib.Path(cache_path).exists():
        with rasterio.open(cache_path) as src:
            return src.read(1), src.transform, src.crs
    path = str(source)
    if path.startswith("http"):
        path = "/vsicurl/" + path
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path) as src:
            x0, y0, x1, y1 = parcels.to_crs(src.crs).total_bounds
            pad = 2 * abs(src.transform.a)
            window = from_bounds(x0 - pad, y0 - pad, x1 + pad, y1 + pad, src.transform)
            window = window.round_offsets().round_lengths()
            data = src.read(1, window=window, boundless=True, fill_value=0)
            transform, crs = src.window_transform(window), src.crs
            profile = dict(driver="GTiff", height=data.shape[0], width=data.shape[1], count=1,
                           dtype=data.dtype, crs=crs, transform=transform, compress="deflate")
    if cache_path is not None:
        pathlib.Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(cache_path, "w", **profile) as dst:
            dst.write(data, 1)
    return data, transform, crs


def eucropmap_crops(parcels, *, year=2022, source=None, cache_path=None,
                    min_purity=MIN_CROP_PURITY):
    """
    The crop of each parcel from the EU crop map of ``year`` (or the raster
    ``source``): ``eucropmap_code``, the class most of its pixels fall in;
    ``crop_purity``, their share; and ``crop_group``, ``is_agricultural`` and
    ``is_permanent_crop`` from ``crop_mappings/eucropmap.csv``. Below
    ``min_purity`` the crop is unknown (``crop_group`` None). A parcel
    smaller than a pixel takes the pixel under its centre.

    Returns a DataFrame aligned with ``parcels``.
    """
    from rasterio import features

    data, transform, crs = _crop_map_window(parcels, source or EUCROPMAP_URLS[year], cache_path)
    shapes = parcels.to_crs(crs).geometry.reset_index(drop=True)
    labels = features.rasterize(((geom, i + 1) for i, geom in enumerate(shapes)
                                 if geom is not None and not geom.is_empty),
                                out_shape=data.shape, transform=transform, fill=0,
                                dtype="int32")
    codes = np.zeros(len(shapes), dtype=int)
    purity = np.zeros(len(shapes))
    valid = (labels > 0) & (data > 0)
    if valid.any():
        pairs = pd.DataFrame({"parcel": labels[valid] - 1, "code": data[valid]})
        counts = pairs.groupby(["parcel", "code"]).size().rename("n").reset_index()
        totals = counts.groupby("parcel")["n"].transform("sum")
        counts["share"] = counts["n"] / totals
        top = counts.sort_values(["parcel", "n"]).groupby("parcel").tail(1)
        codes[top["parcel"].to_numpy()] = top["code"].to_numpy()
        purity[top["parcel"].to_numpy()] = top["share"].to_numpy()
    # Parcels no pixel centre falls in: the pixel under their centre.
    inverse = ~transform
    for i in np.flatnonzero(codes == 0):
        geom = shapes.iloc[i]
        if geom is None or geom.is_empty:
            continue
        col, row = inverse * (geom.representative_point().x, geom.representative_point().y)
        row, col = int(row), int(col)
        if 0 <= row < data.shape[0] and 0 <= col < data.shape[1] and data[row, col] > 0:
            codes[i], purity[i] = data[row, col], 1.0
    mapped = [eucropmap_class(code) if code else (None, False, False) for code in codes]
    crop = [c if p >= min_purity else None for (c, _, _), p in zip(mapped, purity)]
    return pd.DataFrame({
        "eucropmap_code": np.where(codes > 0, codes, np.nan),
        "crop_purity": np.where(codes > 0, purity, np.nan),
        "crop_group": crop,
        "is_agricultural": [agri for _, agri, _ in mapped],
        "is_permanent_crop": [perm for _, _, perm in mapped],
    }, index=parcels.index)


# ============================================================
# ITALY
# ============================================================

def _cadastre_tiles(area_4326, tile_deg):
    x0, y0, x1, y1 = area_4326.bounds
    for lon in np.arange(x0, x1, tile_deg):
        for lat in np.arange(y0, y1, tile_deg):
            tile = shapely.box(lon, lat, min(lon + tile_deg, x1), min(lat + tile_deg, y1))
            if tile.intersects(area_4326):
                yield tile


def italian_cadastral_parcels(area, *, area_crs="EPSG:6708", crs=None, cadastral_code=None,
                              cache_path=None, tile_deg=0.01, session=None, timeout=180):
    """
    The cadastral parcels over ``area`` (a polygon in ``area_crs``) from the
    Agenzia delle Entrate's WFS, requested in tiles of ``tile_deg`` and
    paged, retrying the service's timeouts: ``parcel_id`` (``IT-`` and the
    national cadastral reference: municipality, sheet, parcel),
    ``cadastral_code`` (the municipality's
    Belfiore code; with ``cadastral_code`` only that municipality's are
    kept), ``sheet`` and ``label``, in ``crs`` (default ``area_crs``).

    These are property parcels, not agricultural fields: one may hold
    several crops. The roads and waters the map also carries are left out.
    """
    import io

    import requests

    from .fvg_data import http_get

    crs = crs or area_crs
    if cache_path is not None and pathlib.Path(cache_path).exists():
        return gpd.read_parquet(cache_path).to_crs(crs)
    area_4326 = gpd.GeoSeries([area], crs=area_crs).to_crs(6706).iloc[0]
    session = session or requests.Session()

    def fetch(tile, depth=0):
        """The tile's parcels; a tile the service refuses is split in four."""
        x0, y0, x1, y1 = tile.bounds
        pages, start = [], 0
        while True:
            response = http_get(session, ITALIAN_CADASTRE_WFS, timeout=timeout, params={
                "SERVICE": "WFS", "VERSION": "2.0.0", "REQUEST": "GetFeature",
                "TYPENAMES": "CP:CadastralParcel", "SRSNAME": "urn:ogc:def:crs:EPSG::6706",
                # More than six decimals and the service answers "Richiesta
                # non valida".
                "BBOX": f"{y0:.6f},{x0:.6f},{y1:.6f},{x1:.6f},urn:ogc:def:crs:EPSG::6706",
                "COUNT": 5000, "STARTINDEX": start})
            if b"ServiceException" in response.content[:400]:
                # Some boxes are refused whole (a parcel the service cannot
                # write, it seems); their quarters mostly are not.
                if depth >= 3:
                    warnings.warn(f"cadastre: no parcels for {tile.bounds} "
                                  f"({response.text[:200]})")
                    return []
                mx, my = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                quarters = [shapely.box(x0, y0, mx, my), shapely.box(mx, y0, x1, my),
                            shapely.box(x0, my, mx, y1), shapely.box(mx, my, x1, y1)]
                return [page for q in quarters for page in fetch(q, depth + 1)]
            page = gpd.read_file(io.BytesIO(response.content))
            if len(page):
                pages.append(page)
            if len(page) < 5000:
                return pages
            start += 5000

    parts = [page for tile in _cadastre_tiles(area_4326, tile_deg) for page in fetch(tile)]
    if not parts:
        return gpd.GeoDataFrame({"parcel_id": []}, geometry=gpd.GeoSeries([], crs=crs))
    frame = pd.concat(parts, ignore_index=True)
    frame = gpd.GeoDataFrame(frame, geometry="geometry", crs=parts[0].crs)
    frame = frame.drop_duplicates("NATIONALCADASTRALREFERENCE")
    # Roads and waters (STRADA..., ACQUA...) are features of the map, not
    # parcels, and overlap them.
    frame = frame[~frame["LABEL"].astype(str).str.upper().str.startswith(("STRADA", "ACQUA"))]
    frame = frame[frame.intersects(area_4326)]
    reference = frame["NATIONALCADASTRALREFERENCE"].astype(str)
    out = gpd.GeoDataFrame({
        "parcel_id": ("IT-" + reference).to_numpy(),
        "cadastral_code": frame["ADMINISTRATIVEUNIT"].astype(str).to_numpy(),
        # Belfiore code (4), section (1), sheet (4), annex and development
        # (1 + 1), "." and the parcel: G969A0009A0.1 is sheet 0009, parcel 1.
        "sheet": reference.str.slice(5, 9).to_numpy(),
        "label": frame["LABEL"].astype(str).to_numpy(),
    }, geometry=frame.geometry.to_numpy(), crs=frame.crs).to_crs(crs)
    if cadastral_code is not None:
        out = out[out["cadastral_code"] == str(cadastral_code)]
    out = out.reset_index(drop=True)
    if cache_path is not None:
        pathlib.Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache_path)
    return out


class FVGAdapter(CropSourceAdapter):
    """
    Friuli-Venezia Giulia: the cadastral parcels of a municipality and what
    grows on them.

    * The crop is the EU crop map's (``eucropmap_crops``, 2022), the
      declarations (AGEA/SIAN, Eagle FVG's "Superfici ammissibili") not
      being open: ``crop_source`` ``"eucropmap_2022"``, with its
      ``crop_purity``.
    * A parcel mostly under a vineyard or an orchard of the regional
      technical map (CTRN, 1997-2003) is that permanent crop
      (``crop_source`` ``"ctrn"``): the crop map puts permanent crops in
      with woodland.
    * A parcel mostly on a natural permanent meadow of LR 9/2005 is
      ``pv_excluded`` (``exclusion_reason`` ``"prato_stabile"``): the law
      forbids ploughing and building on them.
    * ``authorised_pv_share``: the share of the parcel inside a PV or
      agrivoltaic plant authorised or being authorised (AUE) - for the
      cumulative-load indicators, not an exclusion.
    * ``critical_municipality``: the parcel is in a municipality where
      connecting is critical (``CER:COMUNI_CRITICI``); ``cp_area``: the
      primary substation area it lies in. Information for the connection,
      like the rest of it.
    """

    name = "fvg"

    def __init__(self, crop_map_year=2022, min_overlap=0.5):
        self.crop_map_year = crop_map_year
        self.min_overlap = min_overlap

    def load(self, area, year, workdir, crs="EPSG:6708", *, cadastral_code=None,
             area_crs="EPSG:6708"):
        from . import fvg_data

        workdir = pathlib.Path(workdir)
        cache = workdir / "fvg"
        parcels = italian_cadastral_parcels(
            area, area_crs=area_crs, crs=fvg_data.FVG_CRS, cadastral_code=cadastral_code,
            cache_path=workdir / f"cadastre_{cadastral_code or 'area'}.parquet")
        region = gpd.GeoSeries([area], crs=area_crs).to_crs(fvg_data.FVG_CRS)

        crops = eucropmap_crops(parcels, year=self.crop_map_year,
                                cache_path=workdir / f"eucropmap_{self.crop_map_year}.tif")
        for column in crops:
            parcels[column] = crops[column].to_numpy()
        parcels["crop_source"] = np.where(parcels["crop_group"].notna(),
                                          f"eucropmap_{self.crop_map_year}", None)
        parcels["land_use_code"] = [f"{int(c)}" if np.isfinite(c) else "" for c in
                                    parcels["eucropmap_code"]]
        parcels["land_use_source"] = f"eucropmap_{self.crop_map_year}"

        permanent = fvg_data.fvg_permanent_crops(region, cache_dir=cache)
        for crop in permanent["crop_group"].unique() if len(permanent) else ():
            share = fvg_data.overlap_share(parcels, permanent[permanent["crop_group"] == crop])
            hit = share >= self.min_overlap
            parcels.loc[hit, "crop_group"] = crop
            parcels.loc[hit, "crop_source"] = "ctrn"
            parcels.loc[hit, "is_agricultural"] = True
            parcels.loc[hit, "is_permanent_crop"] = True

        meadows = fvg_data.fvg_protected_meadows(region, cache_dir=cache)
        protected = fvg_data.overlap_share(parcels, meadows) >= self.min_overlap
        parcels["pv_excluded"] = protected
        parcels["exclusion_reason"] = np.where(protected, "prato_stabile", None)

        projects = fvg_data.fvg_pv_projects(region, cache_dir=cache)
        parcels["authorised_pv_share"] = fvg_data.overlap_share(parcels, projects)

        points = gpd.GeoDataFrame(geometry=parcels.geometry.representative_point(),
                                  crs=parcels.crs)
        for layer, column, value in (
                (fvg_data.fvg_critical_municipalities(cache_dir=cache), "critical_municipality",
                 "critical"),
                (fvg_data.fvg_substation_areas(region, buffer_m=5_000.0, cache_dir=cache),
                 "cp_area", "cp_area")):
            joined = gpd.sjoin(points, layer[[value, "geometry"]], how="left",
                               predicate="within")
            joined = joined[~joined.index.duplicated()]
            parcels[column] = joined[value].reindex(parcels.index).to_numpy()
        parcels["critical_municipality"] = parcels["critical_municipality"].astype(
            "boolean")

        parcels["year"] = year
        parcels["hcat_code"] = np.nan
        parcels["irrigated"] = pd.array([pd.NA] * len(parcels), dtype="boolean")
        return parcels.to_crs(crs)
