# -*- coding: utf-8 -*-
"""Connection lines along the roads, shared by the plants of one connection point."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, box

from greenshadow.grid_connection import GridConnector, allocate_sequential
from greenshadow.grid_routes import RoadRouter, shared_routes
from test_grid_connection import CRS, _grid, _node

#: A road along y = 0 from x = 0 to 10 km, and a branch north at x = 5 km;
#: ways meet at a node, as in OSM.
ROADS = gpd.GeoDataFrame({"highway": ["secondary", "secondary", "track"]}, geometry=[
    LineString([(0, 0), (5000, 0)]), LineString([(5000, 0), (10_000, 0)]),
    LineString([(5000, 0), (5000, 4000)])], crs=CRS)


def test_router_follows_the_roads():
    router = RoadRouter(ROADS, segment_m=100.0)
    # From a parcel north of the branch's end to a point by the road's start:
    # down the branch and west along the road, not across the fields.
    site = box(4950, 4050, 5050, 4150)
    route = router.route(site, Point(0, 20))
    assert route.access_m == pytest.approx(50.0)
    assert route.length_m == pytest.approx(50.0 + 4000 + 5000 + 20)
    line = route.geometry(router.coords)
    assert line.coords[0] == (5000.0, 4050.0) and line.coords[-1] == (0.0, 20.0)
    assert Point(5000, 0).distance(line) < 1e-6
    # The same along the point's tree.
    assert router.route(site, Point(0, 20), root="point").length_m == pytest.approx(
        route.length_m)
    # Off the roads is shorter than going to them: no route.
    assert router.route(box(100, 300, 200, 400), Point(150, 600)) is None
    # A detour beyond max_detour: no route.
    assert RoadRouter(ROADS, max_detour=1.2).route(site, Point(0, 20)) is None


def test_connector_takes_the_route():
    grid = _grid([_node("sub", "primary_substation", 25.0, 0, 20, available_mw=50.0)])
    site = box(4950, 4050, 5050, 4150)
    straight = GridConnector(grid).connect(site, 2000.0)
    grid.roads = ROADS
    routed = GridConnector(grid).connect(site, 2000.0)
    assert not straight["connection_routed"] and routed["connection_routed"]
    assert routed["connection_length_m"] == pytest.approx(9070.0)
    assert routed["connection_distance_m"] == pytest.approx(straight["connection_distance_m"])
    assert routed["connection_eur"] > straight["connection_eur"]
    assert routed["_geometry"].length == pytest.approx(9070.0)
    assert routed["_point"].equals(Point(0, 20))


def test_plants_of_one_point_share_their_line():
    grid = _grid([_node("sub", "primary_substation", 25.0, 0, 20, available_mw=50.0)])
    grid.roads = ROADS
    connector = GridConnector(grid)
    # Three 2 MW plants up the branch, one 6 MW by the road's far end.
    sites = gpd.GeoDataFrame({"p_ac_kw": [2000.0, 2000.0, 2000.0, 6000.0]}, geometry=[
        box(5030, 3000, 5130, 3100), box(5030, 2000, 5130, 2100), box(5030, 1000, 5130, 1100),
        box(9000, 30, 9100, 130)], crs=CRS)
    connections, _ = allocate_sequential(sites, connector)
    shared, routes = shared_routes(sites, connections, connector)
    assert (shared["route_group_sites"] == 4).all()
    assert shared["route_group_mw"].iloc[0] == pytest.approx(12.0)
    # Each pays less than its own line, and the whole is the cost of one tree.
    own = connections["connection_eur"].astype(float)
    eur = shared["shared_connection_eur"].astype(float)
    assert (eur < own).all()
    assert (shared["route_shared_length_m"].astype(float) > 0).all()
    # The stretch from the junction to the substation carries all 12 MW in
    # two circuits (10 MW each at most); the branch's top carries one plant.
    trunk = routes[routes["n_sites"] == 4]
    assert trunk["flow_mw"].max() == pytest.approx(12.0) and (trunk["circuits"] == 2).all()
    assert routes.loc[routes["n_sites"] == 3, "flow_mw"].iloc[0] == pytest.approx(6.0)
    assert set(routes["connection_node_id"]) == {"sub"}
    line_eur_m = connector.rules["mv_line_overhead"].central / 1000.0
    tree_m = routes["length_m"] * routes["circuits"]
    fixed = 4 * connector.rules["step_up_substation"].central \
        + 2 * connector.rules["mv_connection_point"].central \
        + connector.rules["step_up_substation_extra_mva"].central * (1 + 1 + 1 + 5)
    assert eur.sum() == pytest.approx(fixed + line_eur_m * tree_m.sum(), rel=1e-6)
    # The shared loss is the flow's on every stretch a plant's energy runs.
    assert np.isfinite(shared["shared_loss_grid_line"].astype(float)).all()


def test_without_roads_nothing_is_shared():
    grid = _grid([_node("sub", "primary_substation", 25.0, 0, 20, available_mw=50.0)])
    connector = GridConnector(grid)
    sites = gpd.GeoDataFrame({"p_ac_kw": [2000.0]}, geometry=[box(5030, 3000, 5130, 3100)],
                             crs=CRS)
    connections, _ = allocate_sequential(sites, connector)
    shared, routes = shared_routes(sites, connections, connector)
    assert not len(routes) and shared["route_group"].isna().all()
    assert shared["shared_connection_eur"].iloc[0] == connections["connection_eur"].iloc[0]


def test_a_plant_alone_keeps_its_own_cost_and_loss():
    grid = _grid([_node("sub", "primary_substation", 25.0, 0, 20, available_mw=50.0)])
    grid.roads = ROADS
    connector = GridConnector(grid)
    sites = gpd.GeoDataFrame({"p_ac_kw": [3000.0]}, geometry=[box(5030, 3000, 5130, 3100)],
                             crs=CRS)
    connections, _ = allocate_sequential(sites, connector)
    shared, _ = shared_routes(sites, connections, connector)
    assert shared["route_group_sites"].iloc[0] == 1
    assert shared["route_shared_length_m"].iloc[0] == 0.0
    assert shared["route_length_m"].iloc[0] == pytest.approx(
        connections["connection_length_m"].iloc[0])
    for column in ("connection_eur", "connection_eur_low", "connection_eur_high",
                   "loss_grid_line"):
        assert float(shared[f"shared_{column}"].iloc[0]) == pytest.approx(
            float(connections[column].iloc[0]), rel=1e-9)
