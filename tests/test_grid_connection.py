# -*- coding: utf-8 -*-
"""Grid connection: the level tree, costs, line losses, assignment and capacity (test 3)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, Point, box

from greenshadow.grid_connection import (
    GridConnector,
    allocate_sequential,
    connection_cost,
    connection_lines,
    grid_level,
    line_loss,
    voronoi_cells,
)
from greenshadow.grid_data import GridData, LINE_COLUMNS, NODE_COLUMNS
from greenshadow.parcel_pv import DEFAULT_SYSTEMS, Economics, _value
from greenshadow.pv_catalogue import load_catalogue
from greenshadow.rooftop_economics import value_rooftop_scenarios

CRS = "EPSG:25831"


@pytest.fixture(scope="module")
def rules():
    return load_catalogue().grid["ES"]


def _node(node_id, kind, kv, x, y, available_mw=np.nan, zero=False, date="2026-11-04"):
    row = dict.fromkeys(NODE_COLUMNS)
    level = "HV" if kv > 36 else "MV" if kv >= 1 else "unknown"
    row.update(node_id=node_id, kind=kind, voltage_kv=kv, voltage_level=level,
               name=node_id, available_mw=available_mw, zero_node=zero,
               capacity_date=date if np.isfinite(available_mw) else None,
               osm_id=None, geometry=Point(x, y))
    return row


def _grid(nodes, lines=()):
    nodes = gpd.GeoDataFrame(nodes, columns=list(NODE_COLUMNS), crs=CRS)
    line_rows = []
    for line_id, geometry, level in lines:
        row = dict.fromkeys(LINE_COLUMNS)
        row.update(line_id=line_id, power="line", voltage_level=level,
                   voltage_kv=25.0 if level == "MV" else 110.0, geometry=geometry)
        line_rows.append(row)
    lines = gpd.GeoDataFrame(line_rows, columns=list(LINE_COLUMNS), crs=CRS) if line_rows \
        else gpd.GeoDataFrame({c: [] for c in LINE_COLUMNS if c != "geometry"},
                              geometry=[], crs=CRS)
    return GridData(nodes=nodes, lines=lines)


#: A zero node 1 km east of the origin, one with 10 MW 5 km north, a CT
#: 300 m west, and a 220 kV node.
def _example():
    return _grid([
        _node("near@25", "primary_substation", 25.0, 1000, 0, available_mw=0.0),
        _node("near@66", "primary_substation", 66.0, 1000, 0, available_mw=30.0),
        _node("far@25", "primary_substation", 25.0, 0, 5000, available_mw=10.0),
        _node("ct", "secondary_substation", np.nan, -300, 0),
        _node("ree@220", "transmission_substation", 220.0, 8000, 0, available_mw=0.0),
    ])


SITE = box(-50, -50, 50, 50)


# ------------------------------------------------------------ the tree

def test_grid_level_at_the_edges(rules):
    assert grid_level(15.0, rules, internal=True) == "LV_internal"
    assert grid_level(15.01, rules, internal=True) == "LV"
    assert grid_level(15.0, rules) == "LV"   # a parcel has no building supply
    assert grid_level(100.0, rules) == "LV"
    assert grid_level(100.01, rules) == "MV"
    mv_max = rules["mv_max_kw"].central
    assert grid_level(mv_max, rules) == "MV"
    assert grid_level(mv_max + 0.01, rules) == "HV_out_of_scope"


def test_connection_cost(rules):
    assert connection_cost("LV_internal", 10, 100, rules) == 0.0
    lv = connection_cost("LV", 80, 200, rules)
    assert lv == pytest.approx(2500 + 60 * 200)
    mv = connection_cost("MV", 2000, 3000, rules)
    assert mv == pytest.approx(70_000 + 30_000 + 50_000 * 3 + 40_000)
    # Longer is dearer, buried dearer than overhead.
    assert connection_cost("MV", 2000, 4000, rules) > mv
    assert connection_cost("MV", 2000, 3000, rules, line_type="underground") > mv
    assert connection_cost("MV", 2000, 3000, rules, case="low") < mv \
        < connection_cost("MV", 2000, 3000, rules, case="high")
    assert np.isnan(connection_cost("HV_out_of_scope", 20_000, 1000, rules))


def test_line_loss_grows_with_distance(rules):
    near = line_loss("MV", 5000, 1000, rules)
    far = line_loss("MV", 5000, 10_000, rules)
    assert 0 < near < far
    assert far == pytest.approx(10 * near)
    # 5 MW over 10 km of LA-110 at 25 kV: 2.5 % at rated power, 1.5 % a year.
    assert far == pytest.approx(0.036 * 10_000 / 116.2 * 5e6 / 25e3 ** 2 * 0.6)
    assert line_loss("LV", 80, 300, rules) > line_loss("LV", 80, 100, rules)
    assert line_loss("LV_internal", 10, 100, rules) == 0.0


# ------------------------------------------------------------ assignment

def test_least_cost_skips_a_zero_node():
    connector = GridConnector(_example())
    choice = connector.connect(SITE, 2000.0)
    assert choice["grid_level"] == "MV"
    assert choice["connection_node_id"] == "far@25"
    assert choice["connected_share"] == 1.0
    assert not choice["grid_capacity_exceeded"]
    assert choice["connection_distance_m"] == pytest.approx(4950)
    assert choice["connection_length_m"] == pytest.approx(4950 * 1.3)
    assert choice["capacity_date"] == "2026-11-04"
    assert isinstance(choice["_geometry"], LineString)


def test_nearest_ignores_capacity_and_is_cut_to_it():
    choice = GridConnector(_example(), method="nearest").connect(SITE, 2000.0)
    assert choice["connection_node_id"] == "near@25"
    assert choice["connected_share"] == 0.0
    assert choice["grid_capacity_exceeded"]


def test_insufficient_capacity_limits_the_power():
    choice = GridConnector(_example()).connect(SITE, 5000.0)
    assert choice["connection_node_id"] == "far@25"   # nothing takes 5 MW...
    small = GridConnector(_grid([
        _node("a@25", "primary_substation", 25.0, 1000, 0, available_mw=2.0),
        _node("b@25", "primary_substation", 25.0, 3000, 0, available_mw=1.0),
    ])).connect(SITE, 5000.0)
    # ... so the roomiest takes what it can.
    assert small["connection_node_id"] == "a@25"
    assert small["connected_share"] == pytest.approx(0.4)
    assert small["grid_capacity_exceeded"]
    assert small["_connected_kw"] == pytest.approx(2000)


def test_low_voltage_takes_the_nearest_secondary_substation():
    connector = GridConnector(_example())
    choice = connector.connect(SITE, 80.0)
    assert choice["grid_level"] == "LV"
    assert choice["connection_node_id"] == "ct"
    assert choice["grid_capacity_unknown"] and choice["connected_share"] == 1.0
    assert choice["line_type"] == "underground"
    # None mapped within 500 m: an assumed run.
    far = connector.connect(box(5000, 5000, 5100, 5100), 80.0)
    assert far["connection_via"] == "assumed" and far["connection_distance_assumed"]
    assert far["connection_length_m"] == 150.0
    building = connector.connect(box(5000, 5000, 5010, 5010), 80.0, site="building")
    assert building["connection_length_m"] == 30.0
    assert connector.connect(SITE, 10.0, site="building")["grid_level"] == "LV_internal"


def test_high_voltage_is_out_of_scope_without_a_cost():
    connector = GridConnector(_example())
    choice = connector.connect(SITE, 20_000.0)
    assert choice["grid_level"] == "HV_out_of_scope"
    assert choice["connected_share"] == 0.0 and np.isnan(choice["connection_eur"])
    custom = GridConnector(_example(), hv_connection_eur=1e6).connect(SITE, 20_000.0)
    assert custom["connection_eur"] == 1e6
    assert custom["connection_node_id"] == "near@66"
    assert custom["connected_share"] == 1.0


def test_unpublished_substations_are_skipped_where_others_publish():
    nodes = [_node("osm@25", "primary_substation", 25.0, 500, 0),
             _node("pub@25", "primary_substation", 25.0, 4000, 0, available_mw=5.0)]
    assert GridConnector(_grid(nodes)).connect(SITE, 2000)["connection_node_id"] == "pub@25"
    only_osm = GridConnector(_grid(nodes[:1])).connect(SITE, 2000)
    assert only_osm["connection_node_id"] == "osm@25" and only_osm["grid_capacity_unknown"]


def _feeder_grid():
    """A substation at (0, 6000) with a 25 kV line running south past the site."""
    line = LineString([(0, 6000), (0, 3000), (400, 0), (400, -3000)])
    return _grid([_node("sub@25", "primary_substation", 25.0, 0, 6000, available_mw=8.0),
                  _node("other@25", "primary_substation", 25.0, -5000, 0, available_mw=8.0)],
                 [("l1", line, "MV")])


def test_least_cost_taps_a_line_and_feeder_traces_it():
    grid = _feeder_grid()
    choice = GridConnector(grid).connect(SITE, 2000)
    assert choice["connection_via"] == "line_tap"
    assert choice["connection_node_id"] == "sub@25"
    line = grid.lines.geometry.iloc[0]
    assert choice["connection_distance_m"] == pytest.approx(SITE.distance(line))
    assert choice["_geometry"].coords[-1] == pytest.approx(
        line.interpolate(line.project(choice["_geometry"].boundary.geoms[1])).coords[0])
    # Feeder: OSM's MV around the site is thin (6 km of line in a 5 km
    # circle is 0.08 km/km2), so it falls back to Voronoi.
    feeder = GridConnector(grid, method="feeder").connect(SITE, 2000)
    assert feeder["mv_topology_incomplete"]
    assert feeder["assignment_method"] == "voronoi"
    assert feeder["connection_node_id"] == "other@25"
    dense = GridConnector(grid, method="feeder", min_mv_km_per_km2=0.05).connect(SITE, 2000)
    assert dense["assignment_method"] == "feeder" and dense["connection_via"] == "line_tap"


def test_service_area_with_voronoi_fallback():
    grid = _example()
    areas = gpd.GeoDataFrame({"node_id": ["far@25"]}, geometry=[box(-100, -100, 100, 100)],
                             crs=CRS)
    connector = GridConnector(grid, method="service_area", service_areas=areas)
    assert connector.connect(SITE, 2000)["connection_node_id"] == "far@25"
    outside = connector.connect(box(900, -50, 950, 50), 2000)
    assert outside["assignment_method"] == "voronoi"
    assert outside["connection_node_id"] == "near@25"
    with pytest.raises(ValueError):
        GridConnector(grid, method="service_area")


def test_voronoi_cells():
    connector = GridConnector(_example())
    cells = voronoi_cells(connector, area=box(-10_000, -10_000, 10_000, 10_000))
    assert sorted(cells.node_id) == ["far@25", "near@25"]
    assert cells.geometry.area.sum() == pytest.approx(20_000 ** 2)
    owner = cells[cells.contains(Point(0, 4000))].node_id.iloc[0]
    assert owner == "far@25"


# ------------------------------------------------------------ sequential

def test_sequential_never_exceeds_a_node():
    grid = _grid([_node("a@25", "primary_substation", 25.0, 0, 0, available_mw=5.0),
                  _node("b@25", "primary_substation", 25.0, 6000, 0, available_mw=3.0)])
    connector = GridConnector(grid)
    sites = gpd.GeoDataFrame({"site": list("pqrst"), "p_ac_kw": [2000.0] * 5},
                             geometry=[box(x, 500, x + 100, 600) for x in range(5)], crs=CRS)
    connections, left = allocate_sequential(sites, connector, key_column="site")
    taken = connections.groupby("connection_node_id")["_connected_kw"].sum()
    assert taken["a@25"] <= 5000 + 1e-6 and taken["b@25"] <= 3000 + 1e-6
    # Two fit at a; the third moves to b, takes 1 MW of a's last; ...
    assert connections.connection_node_id.tolist()[:2] == ["a@25", "a@25"]
    assert connections.connection_node_id.iat[2] == "b@25"
    assert taken.sum() == pytest.approx(8000)
    assert connections.grid_capacity_exceeded.sum() >= 1
    assert left["a@25"] == pytest.approx(0) and left["b@25"] == pytest.approx(0)
    # Independently each would have had its pick of a.
    alone = [connector.connect(g, 2000.0)["connection_node_id"] for g in sites.geometry]
    assert set(alone) == {"a@25"}


# ------------------------------------------------------------ valuation

def _record():
    system = next(s for s in DEFAULT_SYSTEMS if s.key == "pv_fixed")
    return {"_system": system, "_crop": None, "peak_kwp": 2500.0, "p_ac_kw": 2000.0,
            "energy_mwh": 4000.0, "buildable_area_m2": 40_000.0, "fence_m": 800.0,
            "crop_area_frac": 0.0, "relative_crop_yield": 0.0, "loss_mv_line": 0.003,
            "loss_transformer": 0.0125,
            "pr_equivalent": 0.83, "scenario": "pv_fixed_NS_8m"}


def test_value_with_a_connection():
    catalogue = load_catalogue()
    economics = Economics()
    plain = _value(_record(), parcel_area_m2=50_000, baseline_margin=1000.0,
                   economics=economics, catalogue=catalogue)
    connector = GridConnector(_example())
    choice = connector.connect(SITE, 2000.0)
    connected = _value(_record(), parcel_area_m2=50_000, baseline_margin=1000.0,
                       economics=economics, catalogue=catalogue, connection=choice)
    assert connected["capex_grid_eur"] == pytest.approx(choice["connection_eur"])
    assert connected["capex_eur"] > plain["capex_eur"]
    # The line's loss replaces the constant one.
    expected = 4000.0 * (1 - choice["loss_grid_line"]) / (1 - 0.003)
    assert connected["energy_mwh"] == pytest.approx(expected)
    assert connected["loss_mv_line"] == pytest.approx(choice["loss_grid_line"])

    # Half the room: half the plant, the other half of the parcel as it is.
    half = dict(choice, connected_share=0.5)
    cut = _value(_record(), parcel_area_m2=50_000, baseline_margin=1000.0,
                 economics=economics, catalogue=catalogue, connection=half)
    assert cut["peak_kwp"] == pytest.approx(1250) and cut["layout_peak_kwp"] == 2500
    assert cut["agri_margin_eur_year"] == pytest.approx(500.0)

    none = dict(choice, connected_share=0.0)
    out = _value(_record(), parcel_area_m2=50_000, baseline_margin=1000.0,
                 economics=economics, catalogue=catalogue, connection=none)
    assert not out["grid_connectable"] and np.isnan(out["npv_eur"])


def test_rooftop_connection():
    modules = gpd.GeoDataFrame({
        "scenario": ["best"] * 2, "part_id": ["a", "b"], "mount": ["coplanar"] * 2,
        "peak_kw": [10.0, 200.0]}, geometry=[box(0, 0, 10, 10), box(100, 0, 140, 40)],
        crs=CRS)
    summary = pd.DataFrame({"scenario": ["best"] * 2, "part_id": ["a", "b"],
                            "peak_kw": [10.0, 200.0], "p_ac_kw": [8.0, 160.0],
                            "energy_kwh": [14_000.0, 290_000.0],
                            "loss_mv_line": [0.0, 0.003]})
    plain = value_rooftop_scenarios(modules, summary)
    out = value_rooftop_scenarios(modules, summary, grid=_example(),
                                  grid_sizing="max_production")
    assert out.grid_level.tolist() == ["LV_internal", "MV"]
    assert out.capex_grid_eur.iat[0] == 0.0
    assert out.capex_eur.iat[0] == pytest.approx(plain.capex_eur.iat[0])
    assert out.line_type.iat[1] == "underground"
    assert out.capex_grid_eur.iat[1] > 100_000
    assert out.lcoe_eur_mwh.iat[1] > plain.lcoe_eur_mwh.iat[1]
    assert list(out.columns[:6]) == list(summary.columns)

    # Capped at 100 kW the big roof stays at low voltage, and that is cheaper.
    best = value_rooftop_scenarios(modules, summary, grid=_example())
    assert best.grid_sizing.tolist() == ["max_production", "export_cap"]
    assert best.grid_level.iat[1] == "LV" and best.p_ac_kw.iat[1] == 100.0
    assert best.peak_kw.iat[1] == 200.0
    assert best.energy_kwh.iat[1] < out.energy_kwh.iat[1]
    assert best.lcoe_eur_mwh.iat[1] == pytest.approx(best.lcoe_eur_mwh_export_cap.iat[1])
    assert best.lcoe_eur_mwh_export_cap.iat[1] < best.lcoe_eur_mwh_max_production.iat[1]


def test_connection_lines_layer():
    connector = GridConnector(_example())
    choices = [connector.connect(SITE, 2000.0), connector.connect(SITE, 20_000.0)]
    table = pd.DataFrame(choices)
    layer = connection_lines(table, [c["_geometry"] for c in choices], CRS)
    assert len(layer) == 1 and layer.geometry.iloc[0].length == pytest.approx(4950)


def test_parcels_claim_capacity_in_order_of_merit():
    from greenshadow.parcel_pv import _claim_sequentially

    grid = _grid([_node("a@25", "primary_substation", 25.0, 0, 0, available_mw=3.0)])
    connector = GridConnector(grid)
    claims, best_rows = [], []
    for i, npv in enumerate((1e5, 3e5)):
        best_rows.append({"parcel_id": f"p{i}"})
        claims.append({"_row": i, "_score": npv, "_raw": _record(), "_area": 50_000.0,
                       "_baseline": 1000.0, "parcel_id": f"p{i}", "p_ac_kw": 2000.0,
                       "geometry": box(i * 200, 500, i * 200 + 100, 600),
                       "_export_cap": False})
    lines = _claim_sequentially(claims, best_rows, connector, criterion="npv",
                                economics=Economics(), catalogue=load_catalogue(),
                                parcel_id_column="parcel_id", crs=CRS)
    # The better parcel (p1) claims first and gets all it asks for.
    assert best_rows[1]["seq_connected_share"] == 1.0
    assert best_rows[0]["seq_connected_share"] == pytest.approx(0.5)
    assert best_rows[0]["seq_grid_capacity_exceeded"]
    connected = sum(row["seq_peak_kwp"] for row in best_rows) / 1.25
    assert connected == pytest.approx(3000.0)
    assert [line["capacity_mode"] for line in lines] == ["sequential"] * 2


# ------------------------------------------------------------ sizing, demand

def test_export_kept_curve():
    from greenshadow.site_factors import EXPORT_KEPT_FALLBACK, export_kept

    assert export_kept(None, 1.0) == 1.0 and export_kept(None, 0.0) == 0.0
    assert export_kept(None, 0.5) == pytest.approx(EXPORT_KEPT_FALLBACK[6])
    caps = np.linspace(0.01, 1.0, 50)
    kept = [export_kept(None, c) for c in caps]
    assert np.all(np.diff(kept) > 0)
    # Never more than the cap's share of the hours could carry, never less than the cap.
    assert all(c <= k <= 1.0 for c, k in zip(caps, kept))


def test_export_cap_connects_below():
    connector = GridConnector(_example(), export_curve=lambda c: 0.9)
    full = connector.connect(SITE, 2000.0)
    capped = connector.connect(SITE, 2000.0, export_cap=True)
    assert full["grid_sizing"] == "max_production" and full["grid_level"] == "MV"
    assert capped["grid_sizing"] == "export_cap" and capped["grid_level"] == "LV"
    assert capped["export_cap_kw"] == 100.0 and capped["export_kept"] == 0.9
    assert capped["_connected_kw"] == 100.0
    assert capped["connection_eur"] < full["connection_eur"]
    # Above medium voltage the cap is mv_max_kw.
    hv = connector.connect(SITE, 20_000.0, export_cap=True)
    assert hv["grid_level"] == "MV" and hv["export_cap_kw"] == 7500.0
    assert hv["connection_node_id"] == "far@25"
    assert hv["connected_share"] == pytest.approx(1.0)
    # Nothing to cap at low voltage.
    assert connector.connect(SITE, 80.0, export_cap=True)["grid_sizing"] == "max_production"


def test_unconstrained_and_demand():
    from greenshadow.grid_connection import connection_demand

    connector = GridConnector(_example(), respect_capacity=False)
    choice = connector.connect(SITE, 2000.0)
    # The cheapest, though it publishes nothing; flagged, not cut.
    assert choice["connection_node_id"] == "near@25"
    assert choice["connected_share"] == 1.0 and choice["grid_capacity_exceeded"]
    sites = pd.DataFrame([connector.connect(SITE, kw) for kw in (2000.0, 3000.0)])
    sites["connected_kw"] = [2000.0, 3000.0]
    demand = connection_demand(sites, connector)
    row = demand.set_index("node_id").loc["near@25"]
    assert row.n_sites == 2 and row.requested_mw == pytest.approx(5.0)
    assert row.available_mw == 0.0 and row.unmet_mw == pytest.approx(5.0)


def test_parcel_sizing_keeps_the_better():
    from greenshadow.parcel_pv import _value_sized

    connector = GridConnector(_example(), export_curve=lambda c: 0.2)
    options = dict(parcel_area_m2=50_000, baseline_margin=1000.0, economics=Economics(),
                   catalogue=load_catalogue())
    best, chosen = _value_sized(_record(), connector, SITE, key="p", sizing="best",
                                criterion="npv", **options)
    assert {"npv_eur_max_production", "npv_eur_export_cap"} <= set(best)
    assert best["npv_eur"] == max(best["npv_eur_max_production"], best["npv_eur_export_cap"])
    assert chosen["grid_sizing"] == best["grid_sizing"]
    capped, _ = _value_sized(_record(), connector, SITE, key="p", sizing="export_cap",
                             criterion="npv", **options)
    assert capped["p_ac_kw"] == 100.0 and capped["peak_kwp"] == 2500.0
    # The capped plant has no transformer: its energy is 0.2 of the layout's,
    # with the transformer's and MV line's losses given back and the LV line's taken.
    assert capped["loss_transformer"] == 0.0 and capped["loss_mv_line"] == 0.0
    assert capped["energy_mwh"] == pytest.approx(
        4000.0 * 0.2 / (1 - 0.0125) * (1 - capped["loss_grid_line"]) / (1 - 0.003))
    energy, _ = _value_sized(_record(), connector, SITE, key="p", sizing="best",
                             criterion="energy", **options)
    assert energy["grid_sizing"] == "max_production"
