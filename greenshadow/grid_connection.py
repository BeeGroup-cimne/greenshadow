# -*- coding: utf-8 -*-
"""
greenshadow.grid_connection

Where a building or a parcel connects to the grid, what the connection costs
and how much of the plant the published capacity lets in: phase F3b of
``docs/pv_systems_costs_agrivoltaics_plan.md`` (section 6).

The level follows from the plant's AC power and its country's rules in the PV
catalogue (``grid_level``): inside the building up to the self-consumption
exemption, low voltage up to ``lv_max_kw``, medium voltage up to
``mv_max_kw``, and above that high voltage, which is not modelled. A
low-voltage plant runs a cable to the nearest secondary substation mapped
within ``lv_search_radius_m``, or, with none mapped, an assumed length to the
network. A medium-voltage plant builds a step-up substation and a line to a
connection point within ``mv_search_radius_m``: the medium-voltage busbar of a
primary substation, or a tap on one of its medium-voltage lines.

``GridConnector`` picks that point for each site by one of five methods
(``METHODS``):

* ``"least_cost"`` (default): the cheapest candidate whose published
  capacity takes the plant (or whose capacity is unknown); with none, the one
  with most room, and the plant is cut to it.
* ``"nearest"``: the nearest substation or line tap, whatever its capacity.
* ``"voronoi"``: the nearest substation - the one whose Voronoi cell the
  site is in (``voronoi_cells`` draws them).
* ``"service_area"``: the substation whose official service area holds the
  site, where such polygons exist; Voronoi elsewhere.
* ``"feeder"``: the nearest point of a medium-voltage line, traced to the
  substation it leaves from; Voronoi where OSM's medium-voltage grid around
  the site is too thin to trust.

Every method limits the plant to its node's capacity: ``connected_share`` is
the part of it the node takes, zero at a node without capacity ("nudo 0").
Published capacity is neither additive nor simultaneous, so a site is never
"connectable", only "within the capacity published on" ``capacity_date``.
``allocate_sequential`` connects a set of sites one after another, taking
each one's power off its node, which answers how much fits in an area. With
``respect_capacity=False`` the capacity limits nothing - the grid as it
would have to be - and ``connection_demand`` totals, per node, what the
sites ask of it against what it publishes: where new capacity would pay.

A plant above a level's limit can connect at full power or keep its
modules and cap its inverters and export at the limit of the level below
(``export_cap``: 100 kW for a medium-voltage plant, ``mv_max_kw`` for a
high-voltage one), connecting there and losing the energy above the cap
(``export_kept``); ``grid_sizing`` on a result says which.

The connection line's Joule loss (``line_loss``) grows with its length.

With roads (``GridData.roads``, or ``roads=``) the line follows them
(``grid_routes.RoadRouter``): its length is the route's, and the least-cost
choice weighs every candidate by it; without a road between, it is the
straight line times ``routing_factor`` (``connection_routed`` says which).
``grid_routes.shared_routes`` then lets the plants of one connection point
share their lines.

All of it is precomputed information (``connection_columns``): the
planners report it beside each scenario and never let it change a
scenario's value or the choice of the best one - assessing a selection of
sites with its connection is left to whoever selects them.
"""

from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString

try:
    from .pv_catalogue import CASES, load_catalogue
    from .site_factors import cable_loss, export_kept
except ImportError:  # running from a checkout without the package installed
    from greenshadow.pv_catalogue import CASES, load_catalogue
    from greenshadow.site_factors import cable_loss, export_kept


LEVELS = ("LV_internal", "LV", "MV", "HV_out_of_scope")
METHODS = ("least_cost", "nearest", "voronoi", "service_area", "feeder")
CAPACITY_MODES = ("independent", "sequential", "unconstrained")
SITE_KINDS = ("building", "parcel")

#: What ``GridConnector.connect`` adds to a scenario.
CONNECTION_COLUMNS = (
    "grid_level", "assignment_method", "connection_node_id", "connection_via",
    "connection_distance_m", "connection_length_m", "connection_distance_assumed",
    "node_available_mw", "capacity_date", "line_type", "connected_share",
    "grid_capacity_exceeded", "grid_capacity_unknown", "mv_topology_incomplete",
    "grid_rules_assumed", "connection_eur", "loss_grid_line",
    "grid_sizing", "grid_requested_kw", "export_cap_kw", "export_kept", "connection_routed",
)

#: Node attributes some regions publish beside (or instead of) a capacity,
#: copied to every connection to that node as ``node_<column>``: the room
#: for new load (Spain, Portugal: for a plant with its own consumption, or
#: storage), the share of the year its HV/MV transformers fed power back up
#: (Italy), and the primary substation's area of influence.
NODE_FLAG_COLUMNS = ("demand_available_mw", "reverse_flow_1pct", "reverse_flow_5pct",
                     "cp_area")

#: Line type of a medium-voltage connection by site: buried in town, on
#: poles across the fields.
DEFAULT_LINE_TYPES = {"building": "underground", "parcel": "overhead"}


# ============================================================
# RULES
# ============================================================

def grid_level(p_ac_kw, rules, *, internal=False, case="central"):
    """
    The connection level of a plant of ``p_ac_kw`` under ``rules`` (one
    country's ``Catalogue.grid``): ``"LV_internal"`` up to the
    self-consumption exemption when the plant is ``internal`` to a building
    already connected, ``"LV"`` up to ``lv_max_kw``, ``"MV"`` up to
    ``mv_max_kw``, ``"HV_out_of_scope"`` above. Each limit is inclusive.
    """
    if internal and p_ac_kw <= rules["self_consumption_exempt_kw"].pick(case):
        return "LV_internal"
    if p_ac_kw <= rules["lv_max_kw"].pick(case):
        return "LV"
    if p_ac_kw <= rules["mv_max_kw"].pick(case):
        return "MV"
    return "HV_out_of_scope"


def connection_cost(level, p_ac_kw, length_m, rules, *, line_type="overhead", case="central"):
    """
    Capital cost of the connection works, EUR: nothing inside a building; at
    low voltage the fixed connection (protection box, meter, fees) and the
    cable in its trench; at medium voltage the step-up substation (sized by
    MVA above the first), the line and the switchgear at the connection
    point. NaN at high voltage.
    """
    def rule(key):
        return rules[key].pick(case)

    if level == "LV_internal":
        return 0.0
    if level == "LV":
        return rule("lv_connection_fixed") + rule("lv_cable_trench") * length_m
    if level == "MV":
        mva = p_ac_kw / 1000.0
        line = rule(f"mv_line_{line_type}")
        return (rule("step_up_substation") + rule("step_up_substation_extra_mva") * max(0.0, mva - 1.0)
                + line * length_m / 1000.0 + rule("mv_connection_point"))
    return np.nan


def line_loss(level, p_ac_kw, length_m, rules, *, line_type="overhead", i2r_ratio=0.6,
              catalogue=None):
    """
    Annual Joule loss of the connection line, as a share of the energy: the
    three-phase aluminium line of ``rules`` at rated power
    (``site_factors.cable_loss``) times ``i2r_ratio``, the annual loss over
    the loss at rated power. Zero inside a building and at high voltage.
    """
    if level == "LV":
        voltage = rules["lv_voltage_v"].central
        section = rules["lv_cable_section_mm2"].central
    elif level == "MV":
        voltage = rules["mv_voltage_kv"].central * 1000.0
        section = rules[f"mv_{line_type}_section_mm2"].central
    else:
        return 0.0
    if not (p_ac_kw > 0 and length_m > 0):
        return 0.0
    path = getattr(catalogue, "path", catalogue) or None
    loss = cable_loss(p_ac_kw * 1000.0, length_m, voltage, section, material="aluminium",
                      phases=3, catalogue=path)["loss_frac"]
    return float(loss * i2r_ratio)


# ============================================================
# THE GRID AS CANDIDATES
# ============================================================

def _available_kw(nodes):
    """Published room in kW; 0 at a zero node, NaN where unknown."""
    kw = pd.to_numeric(nodes["available_mw"], errors="coerce").to_numpy(dtype=float) * 1000.0
    zero = nodes["zero_node"].astype("boolean").fillna(False).to_numpy(dtype=bool) \
        if "zero_node" in nodes else np.zeros(len(nodes), dtype=bool)
    kw[zero] = 0.0
    return kw


def _components(geoms, tolerance_m):
    """Connected components of ``geoms`` that touch within ``tolerance_m``."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(geoms)
    if not n:
        return np.zeros(0, dtype=int)
    tree = shapely.STRtree(geoms)
    left, right = tree.query(geoms, predicate="dwithin", distance=tolerance_m)
    graph = coo_matrix((np.ones(len(left)), (left, right)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


@dataclass(frozen=True)
class _Candidate:
    node: int           # row of the connector's node table
    via: str            # "substation" or "line_tap"
    point: object       # where the connection line ends
    distance_m: float


class GridConnector:
    """
    The grid of a region (``grid_data.GridData``, or a frame of nodes),
    ready to connect sites to it.

    Parameters
    ----------
    grid : GridData or GeoDataFrame
        Its ``nodes`` (``grid_data.NODE_COLUMNS``) and ``lines``. A frame of
        nodes alone has no lines: no line taps, and the medium-voltage
        topology counts as incomplete.
    method : str, default "least_cost"
        One of ``METHODS``.
    catalogue : Catalogue or path, optional
        Where the connection rules and costs are; the default catalogue.
    country : str, default "ES"
        Whose rules (``Catalogue.grid_rules``); a country without its own
        takes Spain's and flags ``grid_rules_assumed``.
    service_areas : GeoDataFrame, optional
        Official service areas, with the ``node_id`` of the node that serves
        each; needed by ``method="service_area"``.
    hv_connection_eur : float, optional
        A cost of one's own for a high-voltage connection, to the nearest
        high-voltage node; without it a plant above ``mv_max_kw`` is not
        connected.
    i2r_ratio : float, optional
        Annual Joule loss over the loss at rated power, for the line loss;
        the catalogue's ``ac_i2r_ratio_fallback`` by default.
    unpublished_nodes : bool, optional
        Whether medium-voltage busbars with no published capacity are
        candidates. By default only where no node of the region has any: in
        Spain every distributor publishes every substation's, so one missing
        is a customer's or a generator's own.
    min_mv_km_per_km2, quality_radius_m : float
        OSM's medium-voltage grid is taken as incomplete around a site when
        it has less than this many km of line per km² within
        ``quality_radius_m`` (``grid_data.osm_quality`` uses the same
        threshold per municipality).
    feeder_snap_m : float
        A medium-voltage line leaves from a substation when it passes this
        close to its point.
    crs : optional
        The sites' CRS (metric), the grid's own by default.
    respect_capacity : bool, default True
        False: the published capacity limits nothing (every plant connects
        whole to its cheapest candidate), but is still reported - the
        grid as the sites would need it.
    export_curve : callable, optional
        ``cap_pu -> share of the AC energy kept`` under an export limit of
        ``cap_pu`` of the plant's rating (``EnergyFactors.export_kept``);
        the fallback curve of ``site_factors.export_kept`` by default.
    roads : GeoDataFrame, optional
        The roads the lines follow (``grid_routes.load_osm_roads``); the
        grid's ``roads`` by default. Without them, straight lines.
    route_options : dict, optional
        For ``grid_routes.RoadRouter`` (``segment_m``, ``max_detour``).
    """

    def __init__(self, grid, *, method="least_cost", catalogue=None, country="ES",
                 service_areas=None, hv_connection_eur=None, i2r_ratio=None,
                 unpublished_nodes=None, min_mv_km_per_km2=0.5, quality_radius_m=5000.0,
                 feeder_snap_m=200.0, crs=None, respect_capacity=True, export_curve=None,
                 roads=None, route_options=None):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, not {method!r}")
        if method == "service_area" and service_areas is None:
            raise ValueError("method='service_area' needs service_areas")
        if catalogue is None or isinstance(catalogue, str):
            catalogue = load_catalogue(catalogue)
        self.catalogue = catalogue
        self.method = method
        self.country = country
        self.rules, self.rules_assumed = catalogue.grid_rules(country)
        self.hv_connection_eur = hv_connection_eur
        self.i2r_ratio = (catalogue.loss("ac_i2r_ratio_fallback") if i2r_ratio is None
                          else float(i2r_ratio))
        self.min_mv_km_per_km2 = min_mv_km_per_km2
        self.quality_radius_m = quality_radius_m
        self.respect_capacity = respect_capacity
        self.export_curve = export_curve or (lambda cap_pu: export_kept(None, cap_pu))

        nodes = getattr(grid, "nodes", grid)
        lines = getattr(grid, "lines", None)
        if crs is not None:
            nodes = nodes.to_crs(crs)
            lines = lines.to_crs(crs) if lines is not None else None
        self.crs = nodes.crs
        nodes = nodes[nodes.geometry.notna()].reset_index(drop=True)
        self.nodes = nodes
        self.available_kw = _available_kw(nodes)
        self.capacity_date = nodes["capacity_date"].astype(object).where(
            nodes["capacity_date"].notna(), None).to_numpy() if "capacity_date" in nodes \
            else np.full(len(nodes), None)
        points = nodes.geometry.values
        kind = nodes["kind"].to_numpy()
        level = nodes["voltage_level"].to_numpy()

        published = np.isfinite(self.available_kw)
        if unpublished_nodes is None:
            unpublished_nodes = not published.any()
        mv = (kind == "primary_substation") & (level == "MV")
        if not unpublished_nodes:
            mv &= published
        self._lv = np.flatnonzero(kind == "secondary_substation")
        self._mv = np.flatnonzero(mv)
        self._hv = np.flatnonzero(level == "HV")
        self._trees = {name: shapely.STRtree(points[rows]) for name, rows in
                       (("lv", self._lv), ("mv", self._mv), ("hv", self._hv))}

        self.lines = None
        self._mv_lines = gpd.GeoSeries([], crs=self.crs)
        self._line_feeds = np.zeros(0, dtype=int)
        if lines is not None and len(lines):
            self.lines = lines
            mv_lines = lines[lines["voltage_level"] == "MV"].geometry.reset_index(drop=True)
            self._mv_lines = mv_lines
            self._line_feeds = self._trace_feeders(mv_lines, feeder_snap_m)
        self._line_tree = shapely.STRtree(self._mv_lines.values)

        self.service_areas = None
        if service_areas is not None:
            areas = service_areas.to_crs(self.crs)
            by_id = {node_id: i for i, node_id in enumerate(nodes["node_id"])}
            areas = areas[areas["node_id"].isin(by_id)]
            self.service_areas = (shapely.STRtree(areas.geometry.values), areas.geometry.values,
                                  np.array([by_id[n] for n in areas["node_id"]], dtype=int))
        self._cache = {}
        roads = roads if roads is not None else getattr(grid, "roads", None)
        self._roads = None if roads is None or not len(roads) else roads.to_crs(self.crs)
        self._route_options = route_options or {}
        self._router = None

    @property
    def router(self):
        """The ``grid_routes.RoadRouter`` of the roads, built on first use; or None."""
        if self._router is None and self._roads is not None:
            from .grid_routes import RoadRouter
            self._router = RoadRouter(self._roads, **self._route_options)
        return self._router

    def _route(self, geometry, candidate, key):
        """The ``grid_routes.Route`` to ``candidate`` along the roads, or None."""
        if self.router is None or candidate.distance_m <= 0:
            return None
        cache_key = (key, "route", candidate.point.wkb)
        if key is not None and cache_key in self._cache:
            return self._cache[cache_key]
        route = self.router.route(geometry, candidate.point)
        if key is not None:
            self._cache[cache_key] = route
        return route

    def _length(self, geometry, candidate, key):
        """The line's length to ``candidate``: the route's, else straight times the factor."""
        route = self._route(geometry, candidate, key)
        return route.length_m if route is not None else candidate.distance_m * self._routing()

    # ------------------------------------------------------------ topology

    def _trace_feeders(self, mv_lines, snap_m):
        """
        For each medium-voltage line, the node row (``self._mv``) of the
        substation its connected network leaves from - the nearest to the
        network of those it reaches - or -1.
        """
        feeds = np.full(len(mv_lines), -1, dtype=int)
        if not len(mv_lines) or not len(self._mv):
            return feeds
        component = _components(mv_lines.values, 5.0)
        points = self.nodes.geometry.values[self._mv]
        line_idx, node_idx = shapely.STRtree(mv_lines.values).query(
            points, predicate="dwithin", distance=snap_m)[::-1]
        best = {}
        for line, node in zip(line_idx, node_idx):
            distance = mv_lines.values[line].distance(points[node])
            c = component[line]
            # Among the substations a network reaches, the one with
            # published room first, then the closest.
            key = (not np.isfinite(self.available_kw[self._mv[node]]), distance)
            if c not in best or key < best[c][0]:
                best[c] = (key, self._mv[node])
        for line, c in enumerate(component):
            if c in best:
                feeds[line] = best[c][1]
        return feeds

    def mv_topology_incomplete(self, geometry):
        """Whether OSM's medium-voltage grid within ``quality_radius_m`` is too thin."""
        if not len(self._mv_lines):
            return True
        circle = geometry.centroid.buffer(self.quality_radius_m)
        hits = self._line_tree.query(circle, predicate="intersects")
        km = sum(self._mv_lines.values[i].intersection(circle).length for i in hits) / 1000.0
        density = km / (circle.area / 1e6)
        return bool(not density >= self.min_mv_km_per_km2)

    # ------------------------------------------------------------ candidates

    def _nearby(self, tree_name, geometry, radius):
        rows = {"lv": self._lv, "mv": self._mv, "hv": self._hv}[tree_name]
        hits = self._trees[tree_name].query(geometry, predicate="dwithin", distance=radius)
        points = self.nodes.geometry.values
        return [_Candidate(int(rows[i]), "substation", points[rows[i]],
                           float(geometry.distance(points[rows[i]]))) for i in hits]

    def _taps(self, geometry, radius):
        """The nearest point of each traced network of lines within ``radius``, per feeding node."""
        hits = self._line_tree.query(geometry, predicate="dwithin", distance=radius)
        best = {}
        for i in hits:
            node = self._line_feeds[i]
            if node < 0:
                continue
            line = self._mv_lines.values[i]
            distance = float(geometry.distance(line))
            if node not in best or distance < best[node].distance_m:
                point = shapely.shortest_line(line, geometry).coords[0]
                best[node] = _Candidate(int(node), "line_tap", shapely.Point(point), distance)
        return list(best.values())

    def _service_area_node(self, geometry):
        tree, polygons, node_rows = self.service_areas
        hits = tree.query(geometry.representative_point(), predicate="within")
        if not len(hits):
            return None
        row = int(node_rows[hits[0]])
        point = self.nodes.geometry.values[row]
        return _Candidate(row, "substation", point, float(geometry.distance(point)))

    def candidates(self, geometry, level, key=None):
        """
        Every connection point a site could take at ``level``: within the
        radius of its level, substations and (at medium voltage) taps on the
        lines traced to one. Cached by ``key``.
        """
        cache_key = (key, level)
        if key is not None and cache_key in self._cache:
            return self._cache[cache_key]
        if level == "LV":
            found = self._nearby("lv", geometry, self.rules["lv_search_radius_m"].central)
        elif level == "MV":
            radius = self.rules["mv_search_radius_m"].central
            found = self._nearby("mv", geometry, radius) + self._taps(geometry, radius)
        elif level == "HV_out_of_scope":
            found = self._nearby("hv", geometry, self.rules["mv_search_radius_m"].central)
        else:
            found = []
        if key is not None:
            self._cache[cache_key] = found
        return found

    def initial_capacity(self):
        """``{node row: kW}`` for every node with published capacity."""
        return {i: kw for i, kw in enumerate(self.available_kw) if np.isfinite(kw)}

    # ------------------------------------------------------------ choice

    def _room(self, candidate, remaining):
        if not self.respect_capacity:
            return np.nan
        if remaining is not None and candidate.node in remaining:
            return remaining[candidate.node]
        return self.available_kw[candidate.node]

    def export_cap_kw(self, p_ac_kw, site="parcel"):
        """
        The export limit of the ``"export_cap"`` sizing - the limit of the
        level below the plant's - or None where it connects at low voltage.
        """
        level = grid_level(p_ac_kw, self.rules, internal=site == "building")
        if level == "MV":
            return self.rules["lv_max_kw"].central
        if level == "HV_out_of_scope":
            return self.rules["mv_max_kw"].central
        return None

    def _choose(self, found, geometry, level, p_ac_kw, remaining, line_type, key):
        """``(candidate, method actually used)``."""
        if not found:
            return None, self.method
        method = self.method
        if level != "MV":
            return min(found, key=lambda c: c.distance_m), method
        substations = [c for c in found if c.via == "substation"]
        if method == "service_area":
            chosen = self._service_area_node(geometry)
            if chosen is not None:
                return chosen, method
            method = "voronoi"
        if method == "feeder":
            taps = [c for c in found if c.via == "line_tap"]
            if taps and not self._incomplete(geometry, key):
                return min(taps, key=lambda c: c.distance_m), method
            method = "voronoi"
        if method == "voronoi":
            pool = substations or found
            return min(pool, key=lambda c: c.distance_m), method
        if method == "nearest":
            return min(found, key=lambda c: c.distance_m), method

        # least_cost: the cheapest that takes the plant; else the roomiest.
        def cost(c):
            return connection_cost(level, p_ac_kw, self._length(geometry, c, key), self.rules,
                                   line_type=line_type)

        rooms = [self._room(c, remaining) for c in found]
        fits = [c for c, room in zip(found, rooms) if not np.isfinite(room) or room >= p_ac_kw]
        if fits:
            return min(fits, key=cost), method
        return max(zip(found, rooms), key=lambda cr: (cr[1], -cost(cr[0])))[0], method

    def _routing(self):
        return self.rules["routing_factor"].central

    def _incomplete(self, geometry, key):
        cache_key = (key, "incomplete")
        if key is not None and cache_key in self._cache:
            return self._cache[cache_key]
        value = self.mv_topology_incomplete(geometry)
        if key is not None:
            self._cache[cache_key] = value
        return value

    def connect(self, geometry, p_ac_kw, *, site="parcel", key=None, remaining=None,
                line_type=None, export_cap=False):
        """
        Connect one plant of ``p_ac_kw`` on ``geometry`` (a building or
        parcel ``site``). ``key`` caches the site's candidates and OSM
        quality across its scenarios; ``remaining`` (``{node row: kW}``, from
        ``initial_capacity``) is the room left at each node, for the
        sequential mode. ``export_cap`` caps a plant above low voltage at the
        limit of the level below (``export_cap_kw``) and connects it there;
        ``export_kept`` is then the share of its energy delivered.

        Returns ``CONNECTION_COLUMNS`` plus ``connection_eur_low`` /
        ``_high`` and, privately, ``_node`` (the node row or None),
        ``_point`` (the connection point or None), ``_geometry`` (the
        connection line, along the roads or straight, or None) and
        ``_connected_kw``, the AC power connected.
        """
        if site not in SITE_KINDS:
            raise ValueError(f"site must be one of {SITE_KINDS}")
        cap = self.export_cap_kw(p_ac_kw, site) if export_cap else None
        sizing = {"grid_sizing": "max_production", "grid_requested_kw": p_ac_kw,
                  "export_cap_kw": np.nan, "export_kept": 1.0}
        if cap is not None:
            sizing = {"grid_sizing": "export_cap", "grid_requested_kw": cap,
                      "export_cap_kw": cap, "export_kept": self.export_curve(cap / p_ac_kw)}
            p_ac_kw = cap
        out = self._connect(geometry, p_ac_kw, site, key, remaining, line_type)
        out.update(sizing)
        return out

    def _connect(self, geometry, p_ac_kw, site, key, remaining, line_type):
        level = grid_level(p_ac_kw, self.rules, internal=site == "building")
        line_type = line_type or DEFAULT_LINE_TYPES[site]
        out = dict.fromkeys(CONNECTION_COLUMNS)
        out.update(grid_level=level, assignment_method=self.method, line_type=None,
                   connection_distance_assumed=False, grid_capacity_exceeded=False,
                   grid_capacity_unknown=True, grid_rules_assumed=self.rules_assumed,
                   mv_topology_incomplete=self._incomplete(geometry, key),
                   node_available_mw=np.nan, connected_share=1.0, loss_grid_line=0.0,
                   connection_distance_m=0.0, connection_length_m=0.0,
                   connection_routed=False, _node=None, _geometry=None, _point=None)

        if level == "LV_internal":
            out.update(connection_via="building", assignment_method=None,
                       grid_capacity_unknown=False, **self._costs(level, p_ac_kw, 0.0, None))
            out["_connected_kw"] = p_ac_kw
            return out

        found = self.candidates(geometry, level, key)
        if level == "HV_out_of_scope" and self.hv_connection_eur is None:
            found = []
        chosen, method = self._choose(found, geometry, level, p_ac_kw, remaining,
                                      line_type, key)
        out["assignment_method"] = method

        if chosen is None:
            if level == "LV":
                # No secondary substation mapped near: an assumed run to the
                # low-voltage network.
                length = self.rules[f"lv_length_{site}_m"].central
                out.update(connection_via="assumed", connection_distance_assumed=True,
                           connection_length_m=length, line_type="underground",
                           loss_grid_line=line_loss(level, p_ac_kw, length, self.rules,
                                                    i2r_ratio=self.i2r_ratio,
                                                    catalogue=self.catalogue),
                           **self._costs(level, p_ac_kw, length, "underground"))
                out["_connected_kw"] = p_ac_kw
                return out
            # Nothing to connect a medium- or high-voltage plant to.
            out.update(connection_via=None, connected_share=0.0, assignment_method=None,
                       connection_eur=np.nan, connection_eur_low=np.nan,
                       connection_eur_high=np.nan, loss_grid_line=np.nan,
                       connection_distance_m=np.nan, connection_length_m=np.nan)
            out["_connected_kw"] = 0.0
            return out

        node = chosen.node
        route = self._route(geometry, chosen, key) if level != "HV_out_of_scope" else None
        length = route.length_m if route is not None else chosen.distance_m * self._routing()
        room = self._room(chosen, remaining)
        known = np.isfinite(room)
        share = 1.0 if not known or p_ac_kw <= 0 else float(np.clip(room / p_ac_kw, 0.0, 1.0))
        published = self.available_kw[node]
        if level == "LV":
            line_type = "underground"
        start = shapely.shortest_line(geometry, chosen.point).coords[0] \
            if chosen.distance_m > 0 else chosen.point.coords[0]
        connected = p_ac_kw * share
        out.update(
            connection_node_id=self.nodes["node_id"].iat[node],
            connection_via=chosen.via,
            connection_distance_m=chosen.distance_m,
            connection_length_m=length,
            node_available_mw=self.available_kw[node] / 1000.0,
            capacity_date=self.capacity_date[node],
            line_type=line_type,
            connected_share=share,
            # Unconstrained, it still says whether the node publishes enough.
            grid_capacity_exceeded=bool(known and share < 1.0) or bool(
                not self.respect_capacity and np.isfinite(published)
                and published < p_ac_kw),
            grid_capacity_unknown=not np.isfinite(published),
            loss_grid_line=line_loss(level if level != "HV_out_of_scope" else "HV",
                                     connected, length, self.rules, line_type=line_type,
                                     i2r_ratio=self.i2r_ratio, catalogue=self.catalogue),
            connection_routed=route is not None,
            _node=node,
            _point=chosen.point,
            _geometry=route.geometry(self.router.coords) if route is not None
            else LineString([start, chosen.point.coords[0]]),
        )
        out.update({f"node_{column}": self.nodes[column].iat[node]
                    for column in NODE_FLAG_COLUMNS if column in self.nodes})
        out.update(self._costs(level, connected, length, line_type))
        out["_connected_kw"] = connected
        return out

    def _costs(self, level, p_ac_kw, length_m, line_type):
        if level == "HV_out_of_scope":
            value = float(self.hv_connection_eur)
            return {"connection_eur": value, "connection_eur_low": value,
                    "connection_eur_high": value}
        values = {case: connection_cost(level, p_ac_kw, length_m, self.rules,
                                        line_type=line_type or "overhead", case=case)
                  for case in CASES}
        return {"connection_eur": values["central"], "connection_eur_low": values["low"],
                "connection_eur_high": values["high"]}


# ============================================================
# PRECOMPUTED COLUMNS
# ============================================================

#: Columns of the export-capped variant, as ``cap_<column>``.
CAP_COLUMNS = ("grid_level", "connection_node_id", "connection_distance_m", "connection_eur",
               "connection_eur_low", "connection_eur_high", "node_available_mw",
               "connected_share", "grid_capacity_exceeded", "loss_grid_line")


def connection_columns(connector, geometry, p_ac_kw, peak_kwp=None, *, site="parcel",
                       key=None):
    """
    Everything a site's connection is precomputed with, for whoever assesses
    it later - the planners never let it change a scenario's value or the
    choice of the best one:

    * at full power: ``CONNECTION_COLUMNS`` (level, node, distance and
      length, cost in its three variants, line loss, published room,
      ``connected_share`` and the capacity flags), ``connected_kw`` and
      ``connection_eur_per_kwp``;
    * above low voltage, the export-capped variant (``export_cap_kw``,
      ``export_kept``, ``cap_<column>`` of ``CAP_COLUMNS``).

    Returns ``(columns, choice)``, ``choice`` being the full-power
    ``connect`` result (with its connection line).
    """
    full = connector.connect(geometry, p_ac_kw, site=site, key=key)
    columns = {name: value for name, value in full.items()
               if not name.startswith("_") and name not in ("export_cap_kw", "export_kept",
                                                            "grid_sizing")}
    columns["connected_kw"] = full["_connected_kw"]
    columns["connection_eur_per_kwp"] = (full["connection_eur"] / peak_kwp
                                         if peak_kwp and peak_kwp > 0 else np.nan)
    if connector.export_cap_kw(p_ac_kw, site) is not None:
        capped = connector.connect(geometry, p_ac_kw, site=site, key=key, export_cap=True)
        columns["export_cap_kw"] = capped["export_cap_kw"]
        columns["export_kept"] = capped["export_kept"]
        columns.update({f"cap_{name}": capped[name] for name in CAP_COLUMNS})
    return columns, full


# ============================================================
# SEQUENTIAL CAPACITY
# ============================================================

def allocate_sequential(sites, connector, *, p_ac_column="p_ac_kw", site="parcel",
                        key_column=None, export_cap_column=None):
    """
    Connect ``sites`` (a GeoDataFrame, in the order they claim capacity -
    best first) one after another, each taking its connected power off its
    node's published room, so that no node takes more than it publishes.

    With ``"least_cost"`` a site whose cheapest node is full moves to the
    next cheapest with room; with the other methods it keeps its node and
    is cut to what is left there (``grid_capacity_exceeded``).

    ``export_cap_column`` says which sites take the ``"export_cap"``
    sizing.

    Returns ``(connections, remaining)``: one row per site with
    ``CONNECTION_COLUMNS`` (index as ``sites``), and the room left
    (``{node_id: kW}``).
    """
    remaining = connector.initial_capacity()
    rows = []
    for index, row in sites.iterrows():
        key = row[key_column] if key_column else None
        capped = bool(row[export_cap_column]) if export_cap_column else False
        choice = connector.connect(row.geometry, float(row[p_ac_column]), site=site, key=key,
                                   remaining=remaining, export_cap=capped)
        node = choice["_node"]
        if node is not None and node in remaining:
            remaining[node] = max(0.0, remaining[node] - choice["_connected_kw"])
        rows.append(choice)
    connections = pd.DataFrame(rows, index=sites.index)
    left = {connector.nodes["node_id"].iat[node]: kw for node, kw in remaining.items()}
    return connections, left


def connection_demand(table, connector, *, requested="grid_requested_kw",
                      connected="connected_kw"):
    """
    Per node: what the sites of ``table`` (one row each, with
    ``connection_node_id``, ``requested`` and ``connected`` kW) ask of it
    against what it publishes - ``n_sites``, ``requested_mw``,
    ``connected_mw``, ``available_mw`` and ``unmet_mw`` (requested beyond
    the published room; all of it at an unpublished node is not counted).
    Run unconstrained, it maps where new capacity would be taken up.
    """
    rows = table[table["connection_node_id"].notna()]
    if not len(rows):
        return gpd.GeoDataFrame({"node_id": []}, geometry=[], crs=connector.crs)
    grouped = rows.groupby("connection_node_id").agg(
        n_sites=(requested, "size"), requested_kw=(requested, "sum"),
        connected_kw=(connected, "sum"))
    nodes = connector.nodes.set_index("node_id")
    available = connector.available_kw[
        [connector.nodes.index[connector.nodes["node_id"] == n][0] for n in grouped.index]]
    out = pd.DataFrame({
        "node_id": grouped.index,
        "name": nodes.loc[grouped.index, "name"].values,
        "voltage_kv": nodes.loc[grouped.index, "voltage_kv"].values,
        "n_sites": grouped["n_sites"].values,
        "requested_mw": grouped["requested_kw"].values / 1000.0,
        "connected_mw": grouped["connected_kw"].values / 1000.0,
        "available_mw": available / 1000.0,
    })
    out["unmet_mw"] = np.clip(out["requested_mw"] - out["available_mw"], 0.0, None)
    return gpd.GeoDataFrame(out, geometry=nodes.loc[grouped.index].geometry.values,
                            crs=connector.crs).sort_values("unmet_mw", ascending=False)


# ============================================================
# MAPS
# ============================================================

def voronoi_cells(connector, area=None):
    """
    The Voronoi cells of the medium-voltage substations ``connector`` would
    connect to, clipped to ``area``: what ``method="voronoi"`` assigns. One
    row per substation, with its nodes' ids, name and published room.
    """
    rows = connector._mv
    if not len(rows):
        return gpd.GeoDataFrame({"node_id": []}, geometry=[], crs=connector.crs)
    nodes = connector.nodes.iloc[rows]
    groups = {}
    for row, (_, node) in zip(rows, nodes.iterrows()):
        groups.setdefault(node.geometry.wkb, []).append(row)
    points = [connector.nodes.geometry.values[members[0]] for members in groups.values()]
    extent = area if area is not None else shapely.MultiPoint(points).buffer(
        connector.rules["mv_search_radius_m"].central)
    if len(points) > 1:
        cells = list(shapely.voronoi_polygons(shapely.MultiPoint(points),
                                              extend_to=extent).geoms)
    else:
        cells = [extent]
    out = []
    for members, point in zip(groups.values(), points):
        cell = next(c for c in cells if c.intersects(point))
        room = connector.available_kw[members]
        out.append({
            "node_id": ";".join(connector.nodes["node_id"].iat[m] for m in members),
            "name": connector.nodes["name"].iat[members[0]],
            "available_mw": float(np.nansum(room)) / 1000.0 if np.isfinite(room).any()
            else np.nan,
            "geometry": cell.intersection(extent),
        })
    return gpd.GeoDataFrame(out, geometry="geometry", crs=connector.crs)


def connection_lines(table, geometries, crs):
    """
    The ``connection_lines`` layer: the line from each site to its
    connection point, along the roads or straight (``geometries``, aligned with ``table``), with the
    connection columns of ``table``. Rows without a line are left out.
    """
    keep = [g is not None for g in geometries]
    columns = [c for c in table.columns if c in CONNECTION_COLUMNS or not c.startswith("_")]
    frame = table.loc[keep, columns].copy()
    return gpd.GeoDataFrame(frame, geometry=[g for g in geometries if g is not None], crs=crs)


# ============================================================
# SCREENING WITHOUT IRRADIATION
# ============================================================

def screen_parcels(parcels, connector, *, kwp_per_ha=1000.0, dc_ac_ratio=1.25, setback_m=5.0,
                   min_area_m2=2000.0, max_kwp=None, sizing="max_production",
                   id_column="parcel_id"):
    """
    Where a region's parcels would connect, before any irradiation is
    computed: each parcel of at least ``min_area_m2`` gets a nominal plant
    of ``kwp_per_ha`` on its area inside ``setback_m`` (a fixed PV field
    is about 1,000 kWp/ha, an agrivoltaic layout 430-860), at most
    ``max_kwp`` - by default the largest plant medium voltage takes
    (``mv_max_kw`` times ``dc_ac_ratio``), so a large pasture is screened as
    one such plant on part of it (``nominal_capped``) - and is connected
    three ways:

    * on its own (``connector`` as given): level, node, distance, cost per
      kW, connected share;
    * claiming capacity in turn, the cheapest connection per kW first
      (``seq_*``);
    * unconstrained - capacity limiting nothing - for the demand per node
      (``connection_demand``): where new capacity would be taken up.

    ``sizing`` is ``"max_production"`` or ``"export_cap"`` (the cap of the
    level below for every plant above low voltage).

    Returns ``(sites, lines, demand)``: the parcels with those columns, the
    straight connection lines of the independent pass, and the per-node
    demand of the unconstrained one. Every parcel built at once is a
    ceiling, not a forecast: the demand says where the room would run out
    first.
    """
    if sizing not in ("max_production", "export_cap"):
        raise ValueError("sizing must be 'max_production' or 'export_cap'")
    sites = parcels.to_crs(connector.crs)
    sites = sites[sites.geometry.area >= min_area_m2].copy()
    buildable = sites.geometry.buffer(-setback_m).area
    sites["buildable_area_m2"] = buildable.to_numpy()
    if max_kwp is None:
        max_kwp = connector.rules["mv_max_kw"].central * dc_ac_ratio
    nominal = buildable.to_numpy() / 10_000.0 * kwp_per_ha
    sites["nominal_capped"] = nominal > max_kwp
    sites["peak_kwp"] = np.minimum(nominal, max_kwp)
    sites["p_ac_kw"] = sites["peak_kwp"] / dc_ac_ratio
    sites = sites[sites["p_ac_kw"] > 0]
    capped = sizing == "export_cap"
    keys = sites[id_column] if id_column in sites else pd.Series(sites.index, index=sites.index)

    rows, lines = [], []
    for (index, site), key in zip(sites.iterrows(), keys):
        choice = connector.connect(site.geometry, site["p_ac_kw"], key=key, export_cap=capped)
        rows.append({k: v for k, v in choice.items() if not k.startswith("_")}
                    | {"connected_kw": choice["_connected_kw"]})
        if choice["_geometry"] is not None:
            lines.append({id_column: key, **{c: choice[c] for c in CONNECTION_COLUMNS},
                          "geometry": choice["_geometry"]})
    independent = pd.DataFrame(rows, index=sites.index)
    sites = pd.concat([sites, independent], axis=1)
    sites["connection_eur_per_kw"] = sites["connection_eur"] / sites["grid_requested_kw"]

    order = sites.assign(_cost=sites["connection_eur_per_kw"].fillna(np.inf)) \
        .sort_values("_cost", kind="stable")
    order["_cap"] = capped
    order["_key"] = keys.reindex(order.index).to_numpy()
    sequential, _ = allocate_sequential(order, connector, key_column="_key",
                                        export_cap_column="_cap")
    for column in ("connection_node_id", "connected_share", "grid_capacity_exceeded",
                   "_connected_kw"):
        name = "seq_connected_kw" if column == "_connected_kw" else f"seq_{column}"
        sites[name] = sequential[column].reindex(sites.index)

    free = GridConnector.__new__(GridConnector)
    free.__dict__.update(connector.__dict__)
    free.respect_capacity = False
    unconstrained = pd.DataFrame(
        [free.connect(site.geometry, site["p_ac_kw"], key=key, export_cap=capped)
         for (_, site), key in zip(sites.iterrows(), keys)], index=sites.index)
    unconstrained["connected_kw"] = unconstrained["_connected_kw"]
    demand = connection_demand(unconstrained, connector)
    line_frame = gpd.GeoDataFrame(lines, geometry="geometry", crs=connector.crs) if lines \
        else gpd.GeoDataFrame({id_column: []}, geometry=[], crs=connector.crs)
    return gpd.GeoDataFrame(sites, geometry="geometry", crs=connector.crs), line_frame, demand
