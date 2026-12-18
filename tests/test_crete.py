# -*- coding: utf-8 -*-
"""Crete (phase F10): partner package, cells, crops, DEM, grid helpers. Offline."""

import io
import zipfile

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, Point, box

from greenshadow import crete_data, parcel_sources
from greenshadow.grid_data import partner_hv_lines, read_node_capacity_csv
from greenshadow.pipelines import dem_terrain

CRS = "EPSG:2100"
X0, Y0 = 560_000.0, 3_880_000.0          # the Messara plain


def _shapefile_zip(frame, stem):
    """A zipped shapefile, as the partner ships each layer."""
    import tempfile
    import os

    with tempfile.TemporaryDirectory() as tmp:
        frame.to_file(os.path.join(tmp, f"{stem}.shp"))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as z:
            for name in os.listdir(tmp):
                z.write(os.path.join(tmp, name), f"{stem}/{name}")
    return buffer.getvalue()


def _package(path, layers):
    """The partner package: a zip of zipped shapefiles, named as theirs."""
    with zipfile.ZipFile(path, "w") as outer:
        for name, frame in layers.items():
            outer.writestr(f"GIS_Data_Crete_October_2026/{name}.zip",
                           _shapefile_zip(frame, name.split("/")[-1]))
    return path


def _frame(geoms, **columns):
    return gpd.GeoDataFrame(columns, geometry=geoms, crs=CRS)


@pytest.fixture
def package(tmp_path):
    cell = 100.0
    return _package(tmp_path / crete_data.PARTNER_ZIP_NAME, {
        # The East half named with a Greek capital epsilon, as delivered.
        "ProtectedAreas/Natura/Natura_Crete_Ε": _frame(
            [box(X0, Y0, X0 + 2 * cell, Y0 + cell)], SITECODE=["GR4320006"]),
        "ProtectedAreas/Natura/Natura_Crete_W": _frame(
            [box(X0 - 5000, Y0, X0 - 4000, Y0 + cell)], SITECODE=["GR4340001"]),
        "ProtectedAreas/Protected_Buildings/Archeological_places_Crete_Ε": _frame(
            [box(X0 + 3 * cell, Y0, X0 + 4 * cell, Y0 + cell)], NAME=["Phaistos"]),
        "Infrastructure_POIs/Roads/Roads_Crete_E": _frame(
            [LineString([(X0, Y0 + 400), (X0 + 1000, Y0 + 400)])], NAME=["road"]),
        "Infrastructure_POIs/Electricity_Grid_Topology/Operating_Power_Network_Crete_Ε":
            _frame([LineString([(X0, Y0 + 5000), (X0 + 9000, Y0 + 5000)]),
                    LineString([(X0, Y0 + 9000), (X0 + 9000, Y0 + 9000)])],
                   NAME=["Δίκτυο μεταφοράς ενέργειας"] * 2),
    })


def test_partner_layers(package):
    natura = crete_data.partner_layer(package, "natura2000")
    assert sorted(natura["half"]) == ["E", "W"] and str(natura.crs) == CRS
    assert crete_data.partner_layer(package.parent, "archaeological_sites")["NAME"].iloc[0] \
        == "Phaistos"
    with pytest.raises(KeyError):
        crete_data.partner_layer(package, "lakes")


def test_grid_cells():
    area = Point(X0 + 155, Y0 + 155).buffer(150)
    cells = parcel_sources.grid_cells(area, cell_m=100.0, crs=CRS, min_area_m2=2000.0)
    assert cells["parcel_id"].is_unique and cells.geometry.area.min() >= 2000.0
    # Aligned to multiples of the cell: the middle cell is whole.
    middle = cells[cells["parcel_id"] == f"CELL-{int(X0 // 100) + 1}_{int(Y0 // 100) + 1}"]
    assert middle.geometry.area.iloc[0] == pytest.approx(10_000.0)


def test_corine_crops():
    parcels = _frame([box(X0, Y0, X0 + 100, Y0 + 100), box(X0 + 100, Y0, X0 + 200, Y0 + 100),
                      box(X0 + 200, Y0, X0 + 300, Y0 + 100)])
    land = gpd.GeoDataFrame({"code": [223, 231, 311]},
                            geometry=[box(X0, Y0, X0 + 170, Y0 + 100),
                                      box(X0 + 170, Y0, X0 + 220, Y0 + 100),
                                      box(X0 + 220, Y0, X0 + 300, Y0 + 100)], crs=CRS)
    crops = parcel_sources.corine_crops(parcels, land)
    assert list(crops["corine_code"]) == [223, 223, 311]
    assert list(crops["corine_crop"]) == ["olive", "olive", None]
    assert list(crops["corine_agricultural"]) == [True, True, False]
    assert crops["corine_share"].iloc[1] == pytest.approx(0.7)


@pytest.mark.filterwarnings("ignore:the Crete partner package has no")
def test_crete_adapter(package, tmp_path, monkeypatch):
    """Cells, crop map + CORINE + OSM, greenhouses and the partner's exclusions."""
    area = box(X0, Y0, X0 + 600, Y0 + 100)

    def crop_map(parcels, **kwargs):            # all scrub (300) but a cereal cell
        n = len(parcels)
        out = pd.DataFrame({"eucropmap_code": [300.0] * n, "crop_purity": [1.0] * n,
                            "crop_group": [None] * n, "is_agricultural": [False] * n,
                            "is_permanent_crop": [True] * n}, index=parcels.index)
        cereal = parcels["parcel_id"].str.endswith(f"{int(X0 // 100) + 5}_{int(Y0 // 100)}")
        out.loc[cereal, ["eucropmap_code", "crop_group", "is_agricultural",
                         "is_permanent_crop"]] = [211.0, "cereal", True, False]
        return out

    corine = gpd.GeoDataFrame({"code": [223]}, geometry=[area], crs=CRS)
    landuse = gpd.GeoDataFrame({
        "osm_id": ["1", "2"], "landuse": ["vineyard", "greenhouse_horticulture"],
        "trees": [None, None], "crop": [None, None]},
        geometry=[box(X0 + 100, Y0, X0 + 200, Y0 + 100),
                  box(X0 + 200, Y0, X0 + 300, Y0 + 100)], crs=CRS)
    monkeypatch.setattr(parcel_sources, "eucropmap_crops", crop_map)
    monkeypatch.setattr(parcel_sources, "corine_land_cover", lambda *a, **k: corine)
    monkeypatch.setattr(crete_data, "crete_landuse", lambda *a, **k: landuse)

    parcels = parcel_sources.CreteAdapter().load(
        area, 2025, tmp_path / "parcels", partner_zip=package, osm_dir="osm")
    parcels = parcels.set_index("parcel_id")
    col = lambda i: f"CRE-{int(X0 // 100) + i}_{int(Y0 // 100)}"  # noqa: E731
    assert len(parcels) == 6
    assert parcels.loc[col(0), "crop_group"] == "olive"            # CORINE over the scrub
    assert parcels.loc[col(0), "crop_source"] == "corine_2018"
    assert parcels.loc[col(1), "crop_group"] == "vineyard"         # OSM, finer
    assert parcels.loc[col(2), "exclusion_reason"] == "greenhouse"
    assert parcels.loc[col(3), "exclusion_reason"] == "archaeological_sites"
    assert parcels.loc[col(5), "crop_group"] == "cereal"           # the map's arable crop
    assert parcels.loc[col(0), "natura2000_share"] == pytest.approx(1.0)
    assert parcels.loc[col(4), "natura2000_share"] == 0.0
    assert parcels.loc[col(0), "distance_to_road_m"] == pytest.approx(350.0)
    agricultural = parcel_sources.agricultural_parcels(parcels)
    assert col(2) not in agricultural.index and col(3) not in agricultural.index


def test_simplify_and_genitive(tmp_path, monkeypatch):
    assert crete_data.simplify_name("Δημοτική Ενότητα Τυμπακίου") == "τυμπακιου"
    assert crete_data.simplify_name("Tybakio Municipal Unit") == "tybakio"
    boundaries = gpd.GeoDataFrame({
        "osm_id": ["1", "2"], "name": ["Δήμος Φαιστού", "Δημοτική Ενότητα Τυμπακίου"],
        "name_en": ["Municipality of Festos", "Tybakio Municipal Unit"],
        "admin_level": [7, 8], "area_km2": [411.0, 156.0]},
        geometry=[box(0, 0, 2, 2), box(0, 0, 1, 1)], crs=CRS)
    boundaries.to_parquet(tmp_path / "crete_boundaries.parquet")
    pick = lambda name: crete_data.crete_area(name, "osm", tmp_path)["admin_level"].iloc[0]  # noqa
    assert pick("Festos") == 7 and pick("Φαιστός") == 7 and pick("Τυμπάκι") == 8
    with pytest.raises(KeyError):
        pick("Chania")


def test_contours_to_dem(tmp_path, capsys):
    import rasterio
    from rasterio.transform import from_origin

    rings = [shapely.LineString(Point(500, 500).buffer(r).exterior.coords)
             for r in (100, 200, 300, 400)]
    heights = [400.0, 300.0, 200.0, 100.0]
    gpd.GeoDataFrame({"ELEVATION": heights}, geometry=rings, crs=CRS).to_file(
        tmp_path / "contours.gpkg")
    contours = dem_terrain.read_contours(tmp_path / "contours.gpkg", crs=CRS)
    assert list(contours["elevation"]) == heights
    profile = dict(driver="GTiff", height=100, width=100, count=1, dtype="float32", crs=CRS,
                   transform=from_origin(0, 1000, 10, 10), nodata=dem_terrain.NODATA)
    with rasterio.open(tmp_path / "glo30.tif", "w", **profile) as dst:
        dst.write(np.full((1, 100, 100), 7.0, np.float32))
    share = dem_terrain.contours_to_dem(contours, tmp_path / "glo30.tif", tmp_path / "dem.tif",
                                        max_disagreement_m=None)
    with rasterio.open(tmp_path / "dem.tif") as src:
        dem = src.read(1)
    assert 0.4 < share < 0.6
    assert dem[50, 75] == pytest.approx(245.0, abs=2.0)     # r = 255 m, between 300 and 200
    assert dem[0, 0] == 7.0                                  # GLO-30 outside the contours

    # A mislabelled line (3,000 m on a 250 m slope) is dropped against GLO-30.
    cx = (np.arange(100) + 0.5) * 10
    r = np.hypot(*np.meshgrid(cx - 500, 500 - cx))
    with rasterio.open(tmp_path / "glo30.tif", "w", **profile) as dst:
        dst.write(np.maximum(500 - r, 0).astype(np.float32)[None])
    wrong = gpd.GeoDataFrame({"elevation": [3000.0]}, crs=CRS, geometry=[
        shapely.LineString(Point(500, 500).buffer(250).exterior.coords)])
    dem_terrain.contours_to_dem(pd.concat([contours, wrong], ignore_index=True),
                                tmp_path / "glo30.tif", tmp_path / "dem.tif")
    assert "1 of 5 contours dropped" in capsys.readouterr().err
    with rasterio.open(tmp_path / "dem.tif") as src:
        assert src.read(1)[50, 75] == pytest.approx(245.0, abs=2.0)


def test_copernicus_tiles():
    urls = dem_terrain.copernicus_tile_urls((24.7, 34.9, 25.1, 35.2))
    assert len(urls) == 4
    assert urls[0].endswith("Copernicus_DSM_COG_10_N34_00_E024_00_DEM.tif")


def test_partner_lines_and_capacity(package, tmp_path):
    partner = crete_data.partner_layer(package, "hv_lines")
    osm = gpd.GeoDataFrame({"line_id": ["osm:1"], "voltage_level": ["HV"]},
                           geometry=[LineString([(X0, Y0 + 5100), (X0 + 9000, Y0 + 5100)])],
                           crs=CRS)
    added, shared = partner_hv_lines(partner, osm)
    assert len(added) == 1 and shared.max() == pytest.approx(1.0)
    assert added["voltage_level"].iloc[0] == "HV" and added["line_id"].iloc[0] == "partner:1"

    pd.DataFrame({"Name": ["Moires"], "voltage_kv": [20], "available_mw": ["3,5"],
                  "lon": [24.87], "lat": [35.05]}).to_csv(tmp_path / "hedno_2026-11.csv",
                                                           index=False)
    nodes = read_node_capacity_csv(tmp_path / "hedno_2026-11.csv", crs=CRS, operator="HEDNO")
    assert nodes["available_mw"].iloc[0] == 3.5 and nodes["dso_code"].iloc[0] == "HEDNO"
    assert str(nodes.crs) == CRS and 3_870_000 < nodes.geometry.y.iloc[0] < 3_890_000


def test_regional_time_zones(tmp_path):
    from greenshadow.pipelines import CreteConfig, FVGConfig, PortugalConfig

    assert CreteConfig(wd=str(tmp_path), year=2023).tz_local == "Europe/Athens"
    assert FVGConfig(wd=str(tmp_path), year=2023).tz_local == "Europe/Rome"
    assert PortugalConfig(wd=str(tmp_path), year=2023).tz_local == "Europe/Lisbon"


def test_crete_default_dem_is_glo30(tmp_path):
    from greenshadow.pipelines import CreteConfig

    # GLO-30 alone by default, even with the partner's contours at hand.
    (tmp_path / "crete_files").mkdir()
    (tmp_path / "crete_files" / crete_data.CONTOURS_NAME).touch()
    assert not CreteConfig(wd=str(tmp_path), year=2023).contours_path
    # "partner" asks for them.
    assert CreteConfig(wd=str(tmp_path), year=2023, contours_path="partner").contours_path.endswith(
        f"crete_files/{crete_data.CONTOURS_NAME}")
    (tmp_path / "crete_files" / crete_data.CONTOURS_NAME).unlink()
    with pytest.raises(FileNotFoundError):
        CreteConfig(wd=str(tmp_path), year=2023, contours_path="partner")


def test_results_folder(tmp_path):
    from greenshadow.pipelines import CreteAreaPipeline, CreteConfig

    # With its name given: no lookup of the place in OSM.
    pipeline = CreteAreaPipeline("Tybakio", CreteConfig(wd=str(tmp_path), year=2023),
                                 name="Tybakio")
    assert pipeline.out_dir == str(tmp_path / "results" / "Greece" / "Tybakio")
    config = CreteConfig(wd=str(tmp_path), year=2023, results_dir=str(tmp_path / "out"))
    assert CreteAreaPipeline("Tybakio", config, name="Tybakio").out_dir == str(
        tmp_path / "out" / "Greece" / "Tybakio")


def test_hellenic_cadastre(tmp_path, monkeypatch):
    from shapely.geometry import box

    from greenshadow import hellenic_cadastre

    # A region's zip as data.gov.gr serves it: KAEK and the date of update.
    shp = tmp_path / "src" / "Periferia_Kritis_20261214.shp"
    shp.parent.mkdir()
    from shapely.geometry import Polygon

    bowtie = Polygon([(20, 0), (30, 10), (30, 0), (20, 10)])     # crosses itself
    gpd.GeoDataFrame({"KAEK": ["170380401002", "170380401004", "170380401005"],
                      "bLfSpnVr": ["2026-12-14", "2026-12-14", "2026-12-14"]},
                     geometry=[box(0, 0, 10, 10), box(100, 100, 110, 110), bowtie],
                     crs="EPSG:2100").to_file(shp)
    archive = tmp_path / "src.zip"
    with zipfile.ZipFile(archive, "w") as z:
        for f in shp.parent.iterdir():
            z.write(f, f.name)
    edition = {"value": "2026-12-15T14:37:18"}
    calls = []

    def resources(session=None, timeout=60):
        calls.append(1)
        return {"kritis": {"url": "https://example/periferia_kritis.zip", "size": None,
                           "last_modified": edition["value"], "name": "Crete"}}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_content(self, chunk_size):
            yield archive.read_bytes()

    class Session:
        downloads = 0

        def get(self, url, stream, timeout):
            Session.downloads += 1
            return Response()

    monkeypatch.setattr(hellenic_cadastre, "cadastre_resources", resources)
    cache = tmp_path / "greece_cadastre"
    parcels = hellenic_cadastre.cadastre_parcels(box(-5, -5, 50, 50), cache, region="kritis",
                                                 area_crs="EPSG:2100", session=Session())
    assert list(parcels["kaek"]) == ["170380401002", "170380401005"]
    assert parcels.is_valid.all() and parcels.crs.to_epsg() == 2100
    assert parcels.area.iloc[1] == pytest.approx(50.0)
    assert parcels["updated"].iloc[0] == "2026-12-14" and Session.downloads == 1
    # Within check_days, no listing asked; after it, a new edition downloads again.
    hellenic_cadastre.download_region("kritis", cache, session=Session())
    assert len(calls) == 1
    hellenic_cadastre.download_region("kritis", cache, session=Session(), check_days=0)
    assert Session.downloads == 1
    edition["value"] = "2027-01-15T10:00:00"
    hellenic_cadastre.download_region("kritis", cache, session=Session(), check_days=0)
    assert Session.downloads == 2
    with pytest.raises(ValueError):
        hellenic_cadastre.download_region("atlantis", cache)


def test_dem_source(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    from greenshadow.pipelines.dem_terrain import _tag_source, dem_source

    dem = tmp_path / "dem.tif"
    assert dem_source(str(dem)) is None
    with rasterio.open(dem, "w", driver="GTiff", width=2, height=2, count=1, dtype="float32",
                       crs="EPSG:2100", transform=from_origin(0, 2, 1, 1)) as dst:
        dst.write(np.zeros((1, 2, 2), dtype="float32"))
    assert dem_source(str(dem)) == "glo30"
    (tmp_path / "dem_glo30.tif").touch()           # an untagged DEM from contours
    assert dem_source(str(dem)) == "contours"
    _tag_source(str(dem), "glo30")
    assert dem_source(str(dem)) == "glo30"


class _Session:
    """Answers GET with what ``reply(url, params)`` returns, recording the calls."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def get(self, url, params=None, timeout=None):
        import requests

        self.calls.append(dict(params or {}))
        response = requests.Response()
        response.status_code = 200
        response._content = self.reply(url, params or {}).encode()
        return response


def test_crete_cadastre(tmp_path):
    """The Region's WFS read page by page, cached."""
    plots = _frame([box(X0 + 20 * i, Y0, X0 + 20 * i + 20, Y0 + 20) for i in range(5)],
                   kaek=[f"17063505001{i}" for i in range(5)], gid=list(range(5)))
    session = _Session(lambda url, p: plots.iloc[p["startIndex"]:p["startIndex"] + p["count"]]
                       .to_json())
    frame = crete_data.crete_cadastre(tmp_path, page=2, session=session)
    assert [c["startIndex"] for c in session.calls] == [0, 2, 4]
    assert session.calls[0]["typeNames"] == crete_data.CADASTRE_LAYER
    assert list(frame["kaek"]) == list(plots["kaek"]) and frame.crs == CRS
    again = crete_data.crete_cadastre(tmp_path, page=2, session=_Session(None))
    assert len(again) == 5                                   # from the cache


def test_overture_release():
    listing = ("<ListBucketResult><CommonPrefixes><Prefix>release/2026-09-23.1/</Prefix>"
               "</CommonPrefixes><CommonPrefixes><Prefix>release/2026-10-21.0/</Prefix>"
               "</CommonPrefixes></ListBucketResult>")
    assert crete_data.overture_release(_Session(lambda u, p: listing)) == "2026-10-21.0"


def test_crete_cadastre_cells_and_buildings():
    """The cadastre's parcels where it runs, cells over the rest, buildings cut out."""
    area = box(X0, Y0, X0 + 300, Y0 + 100)
    cadastre = _frame([box(X0, Y0, X0 + 60, Y0 + 100), box(X0 + 60, Y0, X0 + 100, Y0 + 100)],
                      kaek=["170635050013", "170635050014"])
    adapter = parcel_sources.CreteAdapter()
    parcels = adapter._parcels(area, CRS, None, cadastre)
    assert list(parcels["parcel_source"]) == ["hellenic_cadastre"] * 2 + ["grid_100m"] * 2
    assert parcels["parcel_id"].iloc[0] == "KAEK-170635050013"
    assert parcels.area.sum() == pytest.approx(area.area)    # no gap, no overlap
    parcels["pv_excluded"] = False
    parcels["exclusion_reason"] = None
    buildings = _frame([box(X0 + 5, Y0 + 5, X0 + 55, Y0 + 95),     # most of the first plot
                        box(X0 + 150, Y0 + 40, X0 + 170, Y0 + 60)])  # a house in a cell
    out = adapter._buildings(parcels, buildings).set_index("parcel_id")
    assert out.loc["KAEK-170635050013", "exclusion_reason"] == "buildings"
    cell = out.loc[f"CRE-{int(X0 // 100) + 1}_{int(Y0 // 100)}"]
    assert cell["building_share"] == pytest.approx(0.04)
    assert not cell["pv_excluded"] and cell.geometry.area == pytest.approx(9_600.0)
    assert out.loc["KAEK-170635050014", "building_share"] == 0.0


def test_share_of_invalid_polygons():
    """A polygon crossing itself still counts."""
    from shapely.geometry import Polygon

    bowtie = Polygon([(X0, Y0), (X0 + 100, Y0 + 100), (X0 + 100, Y0), (X0, Y0 + 100)])
    assert not bowtie.is_valid
    cells = _frame([box(X0, Y0, X0 + 100, Y0 + 100)], parcel_id=["A"])
    assert parcel_sources._share(cells, _frame([bowtie]))[0] == pytest.approx(0.5)
