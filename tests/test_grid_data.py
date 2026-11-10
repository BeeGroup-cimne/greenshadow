# -*- coding: utf-8 -*-
"""Grid data: OSM power features, capacity files, OSM <-> capacity matching."""

import json
import pathlib

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiLineString, Point, box

from greenshadow import grid_data as gd

DATA = pathlib.Path(__file__).resolve().parent / "data"
SAMPLE = DATA / "2026_11_04_R1299_sample.csv"
CRS = "EPSG:25831"

#: Where the sample's substations really are (lon, lat; the CNMC map's
#: geometry), by INE municipality code.
TRUE_LONLAT = {
    "25120": (0.475442, 41.684695),   # Raimat, Lleida
    "25053": (0.614986, 41.695079),   # Segrià, Benavent de Segrià
    "04079": (-2.598941, 36.813531),  # Aguadulce, Roquetas de Mar
    "35019": (-15.477883, 27.849152),  # Aldea Blanca, San Bartolomé de Tirajana
    "07040": (2.593379, 39.553667),   # Sant Agustí, Palma
}


@pytest.fixture(scope="module")
def municipalities():
    """A 6 km square around each true position stands in for the municipality."""
    points = gpd.GeoSeries([Point(*ll) for ll in TRUE_LONLAT.values()], crs=4326).to_crs(CRS)
    return gpd.GeoDataFrame({"municipality_code": list(TRUE_LONLAT)},
                            geometry=points.buffer(3000, cap_style="square"), crs=CRS)


# ------------------------------------------------------------------ voltages

@pytest.mark.parametrize("tag, expected", [
    ("220000;66000", (220.0, 66.0)),
    ("25000;25000", (25.0,)),
    ("380", (0.38,)),
    ("25", (25.0,)),
    ("25 kV", (25.0,)),
    ("low", ()),
    (None, ()),
    (132000, (132.0,)),
])
def test_parse_voltages(tag, expected):
    assert gd.parse_voltages(tag) == expected


def test_voltage_level():
    assert [gd.voltage_level(v) for v in (400, 66, 36, 25, 1, 0.4, np.nan)] == \
        ["HV", "HV", "MV", "MV", "MV", "LV", "unknown"]


# ------------------------------------------------------------------ capacity file

def test_capacity_file(municipalities):
    nodes = gd.read_capacity_csv(SAMPLE, crs=CRS, municipalities=municipalities)
    assert len(nodes) == 9
    assert list(nodes.columns) == list(gd.NODE_COLUMNS)
    assert (nodes["capacity_date"] == "2026-11-04").all()
    assert (nodes["dso_code"] == "R1-299").all()
    by_name = nodes.set_index("name")

    # Read by position: the names come from the last columns, not the first
    # "Provincia"/"Municipio" (which hold codes in this file).
    assert by_name.loc["SEGRIA", "municipality"].iloc[0] == "Benavent de Segrià"
    assert by_name.loc["SEGRIA", "municipality_code"].iloc[0] == "25053"
    assert by_name.loc["SEGRIA", "available_mw"].tolist() == [0.0, 1234.5]
    assert by_name.loc["SEGRIA", "free_positions"].iloc[0] == 2
    assert by_name.loc["RAIMAT", "transmission_node"].iloc[0] == "MONZON 220"
    assert by_name.loc["RAIMAT", "node_id"].tolist() == ["R1-299:498607@66", "R1-299:498607@25"]
    assert bool(by_name.loc["ALDEA_BLAN", "scc_limited"])
    assert bool(by_name.loc["FAR", "zero_node"]) and bool(by_name.loc["FAR", "reserved_node"])

    # Lleida's X/Y are in zone 30 (extended), Canarias' in 28, Palma's in 31.
    zones = by_name["utm_zone"]
    assert zones.loc["RAIMAT"].tolist() == [30, 30]
    assert zones.loc["SEGRIA"].tolist() == [30, 30]
    assert zones.loc["AGUADULC"] == 30
    assert zones.loc["ALDEA_BLAN"] == 28
    assert zones.loc["AGUSTI"] == 31
    placed = nodes.dropna(subset=["geometry"]).to_crs(4326).set_index("name")
    for name, code in (("RAIMAT", "25120"), ("SEGRIA", "25053"), ("AGUSTI", "07040"),
                       ("ALDEA_BLAN", "35019")):
        point = placed.loc[name, "geometry"]
        point = point.iloc[0] if isinstance(point, pd.Series) else point
        assert point.distance(Point(*TRUE_LONLAT[code])) < 1e-4, name

    # 50 km off its municipality in every zone: placed, but suspect.
    assert bool(by_name.loc["FAR", "coord_suspect"])
    assert not by_name.loc[["RAIMAT", "SEGRIA", "AGUSTI"], "coord_suspect"].any()
    # A municipality without a boundary: no geometry unless a default zone.
    assert by_name.loc["UNKNOWN", "geometry"] is None
    default = gd.read_capacity_csv(SAMPLE, crs=CRS, municipalities=municipalities,
                                   default_zone=30).set_index("name")
    assert default.loc["UNKNOWN", "utm_zone"] == 30
    assert default.loc["UNKNOWN", "geometry"] is not None


def test_capacity_file_needs_its_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a;b;c\n1;2;3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected the 21"):
        gd.read_capacity_csv(bad)


def test_cnmc_nodes():
    features = [
        {"attributes": {"GESTOR_RED": "R1-365", "DESCRIPCION": "ELECTRA REDENERGIA SL",
                        "MUNICIPIO": "Lleida", "SUBESTACION": "LLEIDA EST", "NIVEL_TENSION": 25,
                        "CAP_DISPONIBLE": 16.44, "CAP_COMPROMETIDA": 0, "CAP_OCUPADA": 2.97,
                        "CAP_ADMITIDA_NO_RESUELTA": 0, "NUDO_AFECCION_RDT": "MANGRANERS 220",
                        "NUDO_LIMITADO_SCC": 0, "NUDO_0": 0},
         "geometry": {"x": 0.6677526, "y": 41.6125254}},
    ]
    transmission = [
        {"attributes": {"GESTOR_RED": "R1-000", "SUBESTACION": "MANGRANERS", "NIVEL_TENSION": 220,
                        "CAP_DISPONIBLE_MPE": 0, "CAP_OCUPADA": 378.74, "CAP_COMPROMETIDA": 1,
                        "POSICIONES_LIBRES": 1},
         "geometry": {"x": 0.6685278, "y": 41.6119805}},
    ]
    dist = gd.cnmc_nodes(features, "2026-09", crs=CRS)
    trans = gd.cnmc_nodes(transmission, "2026-09", layer="generation_transmission", crs=CRS)
    assert dist.crs == CRS and list(dist.columns) == list(gd.NODE_COLUMNS)
    row = dist.iloc[0]
    assert (row.node_id, row.kind, row.available_mw, row.capacity_date) == \
        ("R1-365:LLEIDA EST@25", "primary_substation", 16.44, "2026-09")
    assert trans.iloc[0].kind == "transmission_substation" and trans.iloc[0].reserved_node

    # The distributors' own files come first; the CNMC fills in the rest.
    edist = dist.assign(dso_code="R1-299")
    both = gd.combine_capacity([edist], pd.concat([dist, edist]), trans)
    assert both["dso_code"].tolist() == ["R1-299", "R1-365", "R1-000"]
    assert both["capacity_source"].tolist()[0] == "cnmc:generation_distribution"


# ------------------------------------------------------------------ OSM

def _pyrosm_like(rows):
    """A frame shaped like pyrosm's get_data_by_custom_criteria output."""
    frame = pd.DataFrame([{k: v for k, v in r.items() if k != "geometry"} for r in rows])
    frame["tags"] = [json.dumps(r.get("tags_", {})) for r in rows]
    for column in ("substation", "transformer", "line"):
        if column not in frame:
            frame[column] = None
    return gpd.GeoDataFrame(frame.drop(columns=["tags_"], errors="ignore"),
                            geometry=[r["geometry"] for r in rows], crs=CRS)


SQUARE = [(0, 0), (100, 0), (100, 100), (0, 100), (0, 0)]


@pytest.fixture(scope="module")
def power():
    rows = [
        # A substation mapped as a closed way that comes back as a ring.
        dict(id=1, osm_type="way", power="substation", substation="distribution",
             geometry=LineString(SQUARE), tags_={"voltage": "110000;25000", "name": "SET Raimat"}),
        dict(id=2, osm_type="way", power="substation", substation="transmission",
             geometry=box(5000, 0, 5200, 200), tags_={"voltage": "220000", "name": "Mangraners"}),
        dict(id=3, osm_type="way", power="substation", substation="traction",
             geometry=box(9000, 0, 9100, 100), tags_={"voltage": "3000"}),
        dict(id=12, osm_type="way", power="substation", substation=None,
             geometry=box(8000, 0, 8100, 100), tags_={"voltage": "66000;3000",
                                                      "operator": "Adif"}),
        dict(id=4, osm_type="way", power="substation", substation=None,
             geometry=box(2000, 2000, 2010, 2010), tags_={}),
        # A transformer inside substation 1 and a kiosk on its own.
        dict(id=5, osm_type="node", power="transformer", geometry=Point(50, 50), tags_={}),
        dict(id=6, osm_type="node", power="transformer", geometry=Point(3000, 3000),
             tags_={"voltage:primary": "25000", "voltage:secondary": "400"}),
        # Poles: only the one with a transformer stays.
        dict(id=7, osm_type="node", power="pole", transformer="distribution",
             geometry=Point(4000, 3900), tags_={}),
        dict(id=8, osm_type="node", power="pole", geometry=Point(4100, 4000), tags_={}),
        # A line in pieces, as pyrosm returns ways; a minor line without voltage.
        dict(id=9, osm_type="way", power="line",
             geometry=MultiLineString([[(100, 50), (1000, 50)], [(1000, 50), (5000, 100)]]),
             tags_={"voltage": "25000"}),
        dict(id=10, osm_type="way", power="minor_line",
             geometry=LineString([(0, 1000), (1000, 1000)]), tags_={}),
        dict(id=11, osm_type="way", power="plant", geometry=box(6000, 6000, 6100, 6100),
             tags_={"plant:source": "solar", "name": "Parc solar"}),
    ]
    return gd._normalise_osm_power(_pyrosm_like(rows))


def test_osm_geometries(power):
    by_id = power.set_index("osm_id")
    assert by_id.loc["osm:way/1", "geometry"].geom_type == "Polygon"
    lines = power[power["power"].isin(["line", "cable", "minor_line"])]
    assert set(lines.geometry.geom_type) == {"LineString"}
    assert by_id.loc["osm:way/9", "geometry"].length == pytest.approx(
        900 + np.hypot(4000, 50))
    assert "osm:node/8" not in by_id.index and "osm:node/7" in by_id.index
    assert by_id.loc["osm:way/1", "voltage"] == "110000;25000"
    assert by_id.loc["osm:way/1", "name"] == "SET Raimat"


def test_osm_grid_layers(power):
    nodes, lines, substations, solar = gd.osm_grid_layers(power)
    assert list(nodes.columns) == list(gd.NODE_COLUMNS)
    kinds = nodes.groupby("osm_id")["kind"].first()
    assert kinds["osm:way/1"] == "primary_substation"
    assert kinds["osm:way/2"] == "transmission_substation"
    assert kinds["osm:way/4"] == "secondary_substation"   # small, no voltage
    assert kinds["osm:node/6"] == "secondary_substation"
    assert kinds["osm:node/7"] == "secondary_substation"
    assert "osm:way/3" not in kinds.index      # railway
    assert "osm:way/12" not in kinds.index     # railway, by its operator
    assert "osm:node/5" not in kinds.index     # inside substation 1
    raimat = nodes[nodes["osm_id"] == "osm:way/1"]
    assert raimat["node_id"].tolist() == ["osm:way/1@110", "osm:way/1@25"]
    assert raimat["voltage_level"].tolist() == ["HV", "MV"]
    assert raimat.geometry.iloc[0].equals(Point(50, 50))
    assert nodes.loc[nodes["osm_id"] == "osm:node/6", "voltage_kv"].tolist() == [25.0, 0.4]
    levels = lines.set_index("line_id")["voltage_level"]
    assert levels["osm:way/9"] == "MV" and levels["osm:way/10"] == "MV/LV"
    assert solar["osm_id"].tolist() == ["osm:way/11"]
    assert substations.set_index("osm_id").loc["osm:way/3", "kind"] is None

    quality = gd.osm_quality(nodes, lines, gpd.GeoDataFrame(
        {"municipality_code": ["A"]}, geometry=[box(0, -1000, 5000, 4000)], crs=CRS),
        min_mv_km_per_km2=0.5)
    row = quality.iloc[0]
    assert row.area_km2 == pytest.approx(25.0)
    assert row.mv_line_km == pytest.approx(lines.length.sum() / 1000, rel=1e-3)
    assert row.mv_km_per_km2 < 0.5 and row.mv_topology_incomplete
    assert row.n_primary == 1 and row.n_secondary == 3


# ------------------------------------------------------------------ matching

def _capacity(rows):
    frame = pd.DataFrame([dict(dict.fromkeys(gd.NODE_COLUMNS), **r) for r in rows])
    return gpd.GeoDataFrame(frame.drop(columns="geometry"),
                            geometry=[r["geometry"] for r in rows], crs=CRS)


def test_match_capacity_to_osm(power):
    nodes, _, substations, _ = gd.osm_grid_layers(power)
    capacity = _capacity([
        # Raimat, 120 m from its footprint; nearer to nothing else.
        dict(node_id="R1-299:498607@25", dso_code="R1-299", dso_id="498607", name="RAIMAT",
             voltage_kv=25.0, available_mw=3.0, geometry=Point(50, 220)),
        dict(node_id="R1-299:498607@66", dso_code="R1-299", dso_id="498607", name="RAIMAT",
             voltage_kv=66.0, available_mw=0.0, geometry=Point(50, 220)),
        # 1.5 km from anything: unmatched, kept where the file puts it.
        dict(node_id="R1-299:1@25", dso_code="R1-299", dso_id="1", name="LEJOS",
             voltage_kv=25.0, available_mw=5.0, geometry=Point(2500, -1500)),
        # Red Eléctrica's node at the same site as another distributor's.
        dict(node_id="R1-000:MANGRANERS@220", dso_code="R1-000", dso_id=None,
             name="MANGRANERS", voltage_kv=220.0, available_mw=0.0,
             geometry=Point(5100, 100)),
    ])
    matched, report = gd.match_capacity_to_osm(capacity, substations, max_distance_m=1000)
    assert matched.set_index("node_id")["osm_id"].to_dict() == {
        "R1-299:498607@25": "osm:way/1", "R1-299:498607@66": "osm:way/1",
        "R1-299:1@25": None, "R1-000:MANGRANERS@220": "osm:way/2"}
    raimat = report.set_index("site").loc["498607"]
    assert raimat.matched and raimat.distance_m == pytest.approx(120.0)
    assert raimat.name_similarity == 1.0
    assert not report.set_index("site").loc["1"].matched

    merged = gd.merge_nodes(nodes, matched, substations)
    raimat = merged[merged["osm_id"] == "osm:way/1"].set_index("voltage_kv")
    # 25 kV from the file at the substation's centroid; 66 kV only in the file;
    # 110 kV only in OSM, capacity unknown.
    assert sorted(raimat.index) == [25.0, 66.0, 110.0]
    assert raimat.loc[25.0, "available_mw"] == 3.0
    assert raimat.loc[25.0, "geometry"].equals(Point(50, 50))
    assert np.isnan(raimat.loc[110.0, "available_mw"])
    assert merged.set_index("node_id").loc["R1-299:1@25", "geometry"].equals(Point(2500, -1500))


def test_name_normalisation():
    assert gd.normalise_name("SET Raimat 66 kV") == "RAIMAT"
    assert gd.normalise_name("Subestació d'Albatàrrec") == "D ALBATARREC"
    assert gd.name_similarity("ALBATARREC", "Subestació d'Albatàrrec") == 1.0
    assert gd.name_similarity("MANGRANERS", "Subestació Els Magraners") > 0.7
    assert gd.name_similarity("RAIMAT", None) == 0.0


def test_build_and_write(tmp_path, power, municipalities):
    capacity = _capacity([
        dict(node_id="R1-299:498607@25", dso_code="R1-299", dso_id="498607", name="RAIMAT",
             voltage_kv=25.0, available_mw=3.0, capacity_source="sample",
             capacity_date="2026-11-04", geometry=Point(50, 220)),
        dict(node_id="R1-299:far@25", dso_code="R1-299", dso_id="far", name="FAR",
             voltage_kv=25.0, available_mw=3.0, geometry=Point(90_000, 0)),
    ])
    power = power.assign(osm_extract_date="2026-11-09")
    grid = gd.build_grid_data(box(0, 0, 100, 100), crs=CRS, power=power, capacity=capacity,
                              buffer_m=10_000, sources=["sample"],
                              quality_areas=gpd.GeoDataFrame(
                                  {"municipality_code": ["A"]},
                                  geometry=[box(0, 0, 5000, 5000)], crs=CRS))
    assert "R1-299:far@25" not in set(grid.nodes["node_id"])   # beyond the buffer
    assert grid.summary()["nodes with capacity"] == 1
    gd.write_grid_data(grid, tmp_path / "grid")
    for name in ("grid_nodes.gpkg", "grid_lines.gpkg", "osm_power.gpkg",
                 "capacity_match_report.csv", "osm_quality.csv", "SOURCES.txt"):
        assert (tmp_path / "grid" / name).exists(), name
    assert "OpenStreetMap contributors" in (tmp_path / "grid" / "SOURCES.txt").read_text()
    back = gd.read_grid_data(tmp_path / "grid")
    assert len(back.nodes) == len(grid.nodes)
    assert back.nodes["zero_node"].dtype == "boolean"
    assert set(back.lines.geometry.geom_type) == {"LineString"}


def test_sources_file():
    sources = gd.load_grid_sources()
    assert sources["geofabrik"] == {"FVG": "europe/italy/nord-est", "ALT": "europe/portugal",
                                    "CRE": "europe/greece"}
    assert gd.osm_subregion(pilot="ALT") == "europe/portugal"
    with pytest.raises(KeyError):
        gd.osm_subregion(pilot="XX")
    edist = sources["ES"]["distributors"][0]
    import re
    assert re.search(edist["file"], "/x/202611/2026_11_04_R1299_generación.csv").group(1) == \
        "2026_11_04"
    assert set(sources["ES"]["cnmc"]["layers"]) >= {"generation_distribution",
                                                    "generation_transmission"}


CATALONIA_CACHE = pathlib.Path("/mnt/data/greenshadow/hypercadaster_ES/os_maps/pbf_power/"
                               "cataluna.parquet")


@pytest.mark.skipif(not CATALONIA_CACHE.exists(), reason="no parsed OSM extract of Catalonia")
def test_catalonia_extract():
    """The real extract, as pyrosm read it: substations are areas, lines LineStrings."""
    power = gpd.read_parquet(CATALONIA_CACHE)
    lines = power[power["power"].isin(["line", "cable", "minor_line"])]
    assert set(lines.geometry.geom_type) == {"LineString"}
    ways = power[(power["power"] == "substation") & power["osm_id"].str.startswith("osm:way/")]
    assert ways.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).mean() > 0.99
