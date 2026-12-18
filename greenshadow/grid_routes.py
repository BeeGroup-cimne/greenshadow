# -*- coding: utf-8 -*-
"""
greenshadow.grid_routes

The way a connection line takes to the grid: along the roads, as lines are
built, and shared by the plants that connect to the same point.

* ``load_osm_roads``: the drivable ways of OSM around an area, from the
  region's Geofabrik extract (GDAL's OSM driver, about 20 s for Crete).
* ``RoadRouter``: the roads as a graph, a vertex at least every
  ``segment_m``. A route runs straight from the site to the nearest vertex
  of the main road network, along the roads, and straight on to the
  connection point. There is no route (the connector keeps the straight
  line times its routing factor) when no road joins the two, when going to
  the roads is longer than the straight line, or when the route is more
  than ``max_detour`` times the straight line.
* ``shared_routes``: the medium-voltage plants connected to the same point
  share one tree of lines along the roads, each plant's shortest way to the
  point. Every segment carries the power of the plants behind it, in as
  many circuits as ``mv_circuit_max_kw`` needs. The line and the switchgear
  at the connection point are split between the plants by their power; the
  step-up substation stays each plant's own.

Precomputed information, like the rest of ``grid_connection``: reported
beside each site, never part of a scenario's value.
"""

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point

#: OSM ways no line follows: paths, steps, ways under construction.
EXCLUDED_HIGHWAYS = (
    "path", "footway", "steps", "cycleway", "pedestrian", "corridor", "bridleway",
    "construction", "proposed", "planned", "abandoned", "disused", "raceway", "platform",
    "elevator", "bus_stop", "via_ferrata", "escape",
)

#: What ``shared_routes`` adds to each site, beside ``CONNECTION_COLUMNS``.
SHARED_COLUMNS = (
    "route_group", "route_group_sites", "route_group_mw", "route_length_m",
    "route_shared_length_m", "shared_connection_eur", "shared_connection_eur_low",
    "shared_connection_eur_high", "shared_loss_grid_line",
)


# ============================================================
# ROADS
# ============================================================

def load_osm_roads(geofabrik_slug, osm_dir, area, *, crs, buffer_m=0.0):
    """
    The drivable ways (``highway`` other than ``EXCLUDED_HIGHWAYS``) of the
    Geofabrik extract ``geofabrik_slug`` within ``buffer_m`` of ``area`` (a
    shapely geometry in ``crs``), in ``crs``. The extract is the one
    hypercadaster_ES keeps in ``<osm_dir>/pbf/``, downloaded when missing.
    """
    import pyogrio

    name = geofabrik_slug.split("/")[-1]
    pbf = Path(osm_dir) / "pbf" / f"{name}-latest.osm.pbf"
    if not pbf.exists():
        from .grid_data import _hypercadaster

        pbf = _hypercadaster().downloaders.download_osm_pbf(str(osm_dir), geofabrik_slug,
                                                            skip_if_exists=True)
        if pbf is None:
            raise RuntimeError(f"could not download the OSM extract {geofabrik_slug}")
    zone = gpd.GeoSeries([shapely.buffer(area, buffer_m) if buffer_m else area], crs=crs)
    bbox = tuple(zone.to_crs(4326).total_bounds)
    roads = pyogrio.read_dataframe(str(pbf), layer="lines", columns=["highway"],
                                   where="highway IS NOT NULL", bbox=bbox)
    roads = roads[~roads["highway"].isin(EXCLUDED_HIGHWAYS)].to_crs(crs)
    roads = roads[roads.intersects(zone.iloc[0])]
    return roads[["highway", "geometry"]].reset_index(drop=True)


# ============================================================
# ROUTER
# ============================================================

@dataclass
class Route:
    """A way from a site to a connection point along the roads."""
    length_m: float
    access_m: float         # site to its road vertex, straight
    exit_m: float           # the point's road vertex to the point, straight
    vertices: np.ndarray    # road vertices, from the site's to the point's
    start: tuple            # where the line leaves the site
    end: tuple              # the connection point

    def geometry(self, coords):
        return LineString([self.start, *map(tuple, coords[self.vertices]), self.end])


class RoadRouter:
    """
    The roads (a GeoSeries or GeoDataFrame of lines, in a projected CRS) as
    an undirected graph whose vertices are the roads' own and one at least
    every ``segment_m``; sites snap to the main network, its largest
    connected component. ``route`` keeps the shortest-path trees of the
    last ``cache_size`` sources.
    """

    def __init__(self, roads, *, segment_m=150.0, max_detour=3.0, cache_size=32):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        geoms = getattr(roads, "geometry", roads)
        geoms = shapely.segmentize(np.asarray(geoms.values if hasattr(geoms, "values")
                                              else geoms), segment_m)
        geoms = shapely.get_parts(geoms)
        coords, owner = shapely.get_coordinates(geoms, return_index=True)
        vertices, index = np.unique(np.round(coords, 1), axis=0, return_inverse=True)
        index = index.ravel()
        same = owner[1:] == owner[:-1]
        u, v = index[:-1][same], index[1:][same]
        keep = u != v
        u, v = u[keep], v[keep]
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        pairs = np.unique(np.stack([lo, hi], axis=1), axis=0)
        n = len(vertices)
        weights = np.hypot(*(vertices[pairs[:, 0]] - vertices[pairs[:, 1]]).T)
        self.coords = vertices
        self.graph = coo_matrix((np.r_[weights, weights],
                                 (np.r_[pairs[:, 0], pairs[:, 1]],
                                  np.r_[pairs[:, 1], pairs[:, 0]])), shape=(n, n)).tocsr()
        self.max_detour = float(max_detour)
        _, labels = connected_components(self.graph, directed=False)
        main = np.flatnonzero(labels == np.bincount(labels).argmax()) if n else \
            np.zeros(0, dtype=int)
        self._main = main
        self._tree = shapely.STRtree(shapely.points(vertices[main]))
        self._paths = OrderedDict()
        self._cache_size = cache_size

    def __len__(self):
        return len(self.coords)

    def access(self, geometry):
        """``(vertex, distance_m)``: the main network's vertex nearest ``geometry``."""
        hit, distance = self._tree.query_nearest(geometry, return_distance=True, all_matches=False)
        return int(self._main[hit[0]]), float(distance[0])

    def tree(self, vertex):
        """Distances and predecessors from ``vertex`` over the whole network."""
        from scipy.sparse.csgraph import dijkstra

        if vertex in self._paths:
            self._paths.move_to_end(vertex)
            return self._paths[vertex]
        dist, pred = dijkstra(self.graph, directed=False, indices=vertex,
                              return_predecessors=True)
        self._paths[vertex] = (dist, pred)
        if len(self._paths) > self._cache_size:
            self._paths.popitem(last=False)
        return dist, pred

    def path(self, pred, vertex):
        """The vertices from ``vertex`` back to the root of ``pred``."""
        out = [vertex]
        while pred[out[-1]] >= 0:
            out.append(int(pred[out[-1]]))
        return np.asarray(out)

    def route(self, site, point, *, root=None):
        """
        The ``Route`` from ``site`` (a geometry) to ``point``, or None (see
        the module). ``root="point"`` walks the shortest-path tree of the
        point, so that the routes to one point share their segments;
        otherwise that of the site, which is reused by every point the site
        is routed to.
        """
        point = point if isinstance(point, Point) else Point(point)
        straight = float(shapely.distance(site, point))
        if not len(self._main) or straight <= 0:
            return None
        source, access = self.access(site)
        target, exit_ = self.access(point)
        if access + exit_ >= straight:
            return None
        if root == "point":
            dist, pred = self.tree(target)
            on_road = dist[source]
            vertices = self.path(pred, source) if np.isfinite(on_road) else None
        else:
            dist, pred = self.tree(source)
            on_road = dist[target]
            vertices = self.path(pred, target)[::-1] if np.isfinite(on_road) else None
        if vertices is None:
            return None
        length = access + float(on_road) + exit_
        if length > self.max_detour * straight:
            return None
        start = shapely.shortest_line(site, Point(self.coords[source])).coords[0] \
            if access > 0 else tuple(self.coords[source])
        return Route(length, access, exit_, vertices, start, point.coords[0])


# ============================================================
# SHARED LINES
# ============================================================

def _circuits(kw, circuit_max_kw):
    return np.maximum(1.0, np.ceil(np.asarray(kw, dtype=float) / circuit_max_kw - 1e-9))


def shared_routes(sites, connections, connector, *, group_prefix=""):
    """
    The shared medium-voltage lines of ``connections`` (one row per site of
    ``sites``, from ``grid_connection.allocate_sequential``: ``_point``,
    ``_connected_kw``, the level and line type) along ``connector.router``.

    Returns ``(columns, routes)``: ``SHARED_COLUMNS`` per site (index as
    ``sites``; a site not sharing keeps its own cost and loss), and the
    lines, one row per stretch carrying the same power: ``route_group``,
    ``connection_node_id``, ``line_type``, ``n_sites``, ``flow_mw``,
    ``circuits``, ``length_m``.
    """
    from .grid_connection import line_loss

    router = connector.router
    rules = connector.rules
    columns = pd.DataFrame(index=sites.index, columns=list(SHARED_COLUMNS), dtype=object)
    columns["route_length_m"] = connections["connection_length_m"]
    columns["shared_connection_eur"] = connections["connection_eur"]
    columns["shared_connection_eur_low"] = connections.get("connection_eur_low")
    columns["shared_connection_eur_high"] = connections.get("connection_eur_high")
    columns["shared_loss_grid_line"] = connections["loss_grid_line"]
    columns["route_shared_length_m"] = 0.0
    routes = []
    if router is None:
        return columns, gpd.GeoDataFrame(routes, geometry=[], crs=connector.crs)

    mv = connections[(connections["grid_level"] == "MV")
                     & connections["_point"].notna()
                     & (connections["_connected_kw"].astype(float) > 0)]
    circuit_max = rules["mv_circuit_max_kw"].central
    keys = [(round(p.x, 1), round(p.y, 1), t) for p, t in zip(mv["_point"], mv["line_type"])]
    for g, key in enumerate(dict.fromkeys(keys)):
        rows = mv.index[[k == key for k in keys]]
        point, line_type = Point(key[0], key[1]), key[2]
        found = {}
        for index in rows:
            route = router.route(sites.geometry.loc[index], point, root="point")
            if route is not None:
                found[index] = route
        if not found:
            continue
        group = f"{group_prefix}{connections.at[rows[0], 'connection_node_id']}#{g}"
        kw = pd.Series({i: float(connections.at[i, "_connected_kw"]) for i in found})
        total = kw.sum()

        # Flow and sites behind every road segment of the tree.
        lo, hi, flow, count = [], [], [], []
        for index, route in found.items():
            a, b = route.vertices[:-1], route.vertices[1:]
            lo.append(np.minimum(a, b))
            hi.append(np.maximum(a, b))
            flow.append(np.full(len(a), kw[index]))
            count.append(np.ones(len(a)))
        lo, hi = np.concatenate(lo), np.concatenate(hi)
        edges, inverse = np.unique(np.stack([lo, hi], axis=1), axis=0, return_inverse=True)
        inverse = inverse.ravel()
        edge_kw = np.bincount(inverse, weights=np.concatenate(flow), minlength=len(edges))
        edge_n = np.bincount(inverse, weights=np.concatenate(count), minlength=len(edges))
        edge_m = np.hypot(*(router.coords[edges[:, 0]] - router.coords[edges[:, 1]]).T)
        edge_circuits = _circuits(edge_kw, circuit_max)
        lookup = {(int(a), int(b)): i for i, (a, b) in enumerate(edges)}
        exit_m = next(iter(found.values())).exit_m
        exit_circuits = float(_circuits(total, circuit_max))

        # Every plant's stretches of the tree.
        own = {index: np.array([lookup[(min(a, b), max(a, b))] for a, b in
                                zip(route.vertices[:-1], route.vertices[1:])], dtype=int)
               for index, route in found.items()}

        for case, suffix in (("central", ""), ("low", "_low"), ("high", "_high")):
            line_eur_m = rules[f"mv_line_{line_type}"].pick(case) / 1000.0
            bay = rules["mv_connection_point"].pick(case) * exit_circuits
            step_up = rules["step_up_substation"].pick(case)
            extra = rules["step_up_substation_extra_mva"].pick(case)
            # Each stretch's line, per kW it carries.
            eur_per_kw = line_eur_m * edge_m * edge_circuits / edge_kw
            for index, route in found.items():
                p = kw[index]
                eur = (step_up + extra * max(0.0, p / 1000.0 - 1.0)
                       + line_eur_m * route.access_m
                       + (line_eur_m * exit_m * exit_circuits + bay) * p / total
                       + p * float(eur_per_kw[own[index]].sum()))
                columns.at[index, f"shared_connection_eur{suffix}"] = eur

        # The Joule loss is R·P/V²: in proportion to the power and the length
        # of each circuit, so one reference gives every stretch's.
        unit = line_loss("MV", 1000.0, 1000.0, rules, line_type=line_type,
                         i2r_ratio=connector.i2r_ratio, catalogue=connector.catalogue) / 1e6
        edge_loss = unit * edge_kw / edge_circuits * edge_m
        exit_loss = unit * total / exit_circuits * exit_m
        for index, route in found.items():
            e = own[index]
            loss = unit * kw[index] * route.access_m + exit_loss + float(edge_loss[e].sum())
            columns.loc[index, ["route_group", "route_group_sites", "route_group_mw",
                                "route_length_m", "route_shared_length_m",
                                "shared_loss_grid_line"]] = [
                group, len(found), total / 1000.0, route.length_m,
                float(edge_m[e][edge_n[e] > 1].sum()) + (exit_m if len(found) > 1 else 0.0),
                loss]
            if route.access_m > 0:
                routes.append({"route_group": group, "flow_kw": kw[index], "n_sites": 1,
                               "circuits": 1.0, "geometry": LineString(
                                   [route.start, tuple(router.coords[route.vertices[0]])])})
        if exit_m > 0:
            root = int(next(iter(found.values())).vertices[-1])
            routes.append({"route_group": group, "flow_kw": total, "n_sites": len(found),
                           "circuits": exit_circuits, "geometry": LineString(
                               [tuple(router.coords[root]), point.coords[0]])})
        # The road segments, merged into stretches of the same flow.
        stretch = pd.DataFrame({"flow_kw": edge_kw, "n_sites": edge_n, "circuits": edge_circuits})
        for (flow_kw, n, circuits), members in stretch.groupby(
                ["flow_kw", "n_sites", "circuits"]).groups.items():
            parts = [LineString(router.coords[edges[i]]) for i in members]
            merged = shapely.line_merge(shapely.MultiLineString(parts))
            for line in shapely.get_parts(merged):
                routes.append({"route_group": group, "flow_kw": flow_kw, "n_sites": int(n),
                               "circuits": circuits, "geometry": line})
        for row in routes:
            if "connection_node_id" not in row:
                row.update(connection_node_id=connections.at[rows[0], "connection_node_id"],
                           line_type=line_type)

    if not routes:
        return columns, gpd.GeoDataFrame({"route_group": []}, geometry=[], crs=connector.crs)
    lines = gpd.GeoDataFrame(routes, geometry="geometry", crs=connector.crs)
    lines["flow_mw"] = lines.pop("flow_kw") / 1000.0
    lines["length_m"] = lines.geometry.length
    lines = lines[["route_group", "connection_node_id", "line_type", "n_sites", "flow_mw",
                   "circuits", "length_m", "geometry"]]
    return columns, lines
