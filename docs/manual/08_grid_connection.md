# 8. Grid connection

**Precomputed, never assessed.** greenshadow works out where every roof and
parcel scenario would connect, at what level, how far, at what cost, with
what line loss, and how much of the plant the node's published capacity
would take. All of it goes in separate columns beside the scenario. None of
it changes the scenario's costs, energy, NPV or LCOE, nor which scenario is a
parcel's best. The grid item of the capex is only
`Economics.fixed_project_cost_eur`, zero by default.

Assessing a connection belongs to whoever selects the sites: for instance a
web viewer where someone picks a parcel and every field of theirs, draws the
connection from there, and evaluates the best system for that selection with
these columns. This was decided on 2026-11-10, and parcel clustering was
dropped with it.

Details: [grid_data.md](../grid_data.md) (the data) and
[grid_connection.md](../grid_connection.md) (the connection).

## Grid data

[`grid_data.build_grid_data`](../../greenshadow/grid_data.py), with
[`grid_data.load_spanish_capacity`](../../greenshadow/grid_data.py) in Spain
and [`grid_data.load_portuguese_grid`](../../greenshadow/grid_data.py) in
Portugal, gathers:

- **Topology.** OpenStreetMap substations, transformers and lines, with
  their voltages, gives one node per voltage of each substation. OSM maps
  the high and medium voltage well and few MV/LV transformers.
  `osm_quality` measures the MV line density per municipality.
- **Capacity.** What the grid operators publish: in Spain each
  distributor's access-capacity file per substation and voltage, plus the
  CNMC's map; in Portugal E-REDES's open data. Each figure is matched to its
  OSM substation by name, distance and voltage
  (`capacity_match_report.csv`).

![Grid around Alpicat](../images/manual/grid_map_alpicat.png)

*Figure: the parcels of Alpicat (grey), the lines by level, the OSM MV/LV
transformers, and the substations that publish capacity (square size: MW
free). Source: `grid/grid_nodes.gpkg`, `grid/grid_lines.gpkg`.*

![OSM quality](../images/manual/osm_quality_alpicat.png)

*Figure: OSM's medium-voltage line density in the municipalities within 5 km
of Alpicat. Below 0.5 km/km² the MV topology is taken as incomplete, and a
site there is flagged `mv_topology_incomplete`. Source: `grid/osm_quality.csv`.*

## Level and connection point

![Decision tree](../images/manual/grid_decision_tree.svg)

*Figure: the level by AC power and what each level costs, with the Spanish
rules of the catalogue. Source: catalogue `grid.ES`.*

The rules by country (Italy, Portugal and Greece take Spain's until they have
their own, flagged `grid_rules_assumed`):

<!-- BEGIN GENERATED: grid_rules -->
| Rule | Unit | ES | IT | PT | GR |
|---|---|---|---|---|---|
| `self_consumption_exempt_kw` | kW | 15.0 | as ES | as ES | as ES |
| `lv_max_kw` | kW | 100.0 | as ES | as ES | as ES |
| `mv_max_kw` | kW | 7,500.0 (5,000.0–10,000.0) | as ES | as ES | as ES |
| `mv_voltage_kv` | kV | 25.0 | as ES | as ES | as ES |
| `lv_cable_trench` | EUR/m | 60.0 (40.0–90.0) | as ES | as ES | as ES |
| `lv_connection_fixed` | EUR | 2,500.0 (1,000.0–5,000.0) | as ES | as ES | as ES |
| `step_up_substation` | EUR | 70,000.0 (50,000.0–100,000.0) | as ES | as ES | as ES |
| `step_up_substation_extra_mva` | EUR/MVA | 30,000.0 (20,000.0–45,000.0) | as ES | as ES | as ES |
| `mv_line_overhead` | EUR/km | 50,000.0 (35,000.0–70,000.0) | as ES | as ES | as ES |
| `mv_line_underground` | EUR/km | 110,000.0 (80,000.0–150,000.0) | as ES | as ES | as ES |
| `mv_connection_point` | EUR | 40,000.0 (20,000.0–60,000.0) | as ES | as ES | as ES |
| `lv_search_radius_m` | m | 500.0 | as ES | as ES | as ES |
| `mv_search_radius_m` | m | 15,000.0 | as ES | as ES | as ES |
| `routing_factor` | - | 1.3 | as ES | as ES | as ES |
| `lv_length_building_m` | m | 30.0 | as ES | as ES | as ES |
| `lv_length_parcel_m` | m | 150.0 | as ES | as ES | as ES |
| `lv_voltage_v` | V | 400.0 | as ES | as ES | as ES |
| `lv_cable_section_mm2` | mm2 | 240.0 | as ES | as ES | as ES |
| `mv_overhead_section_mm2` | mm2 | 116.2 | as ES | as ES | as ES |
| `mv_underground_section_mm2` | mm2 | 240.0 | as ES | as ES | as ES |
| `mv_circuit_max_kw` | kW | 10,000.0 (8,000.0–12,000.0) | as ES | as ES | as ES |
<!-- END GENERATED: grid_rules -->

[`grid_connection.GridConnector`](../../greenshadow/grid_connection.py) picks
the connection point by one of five methods. Each picks the point for both
the low and the medium voltage:

- **`least_cost`** (default): at medium voltage, the cheapest candidate whose
  published capacity takes the plant, or whose capacity is unknown, else the
  roomiest; at low voltage, the nearest MV/LV transformer;
- **`nearest`**: the nearest substation or line tap, whatever its capacity;
- **`voronoi`**: the substation whose Voronoi cell the site is in;
- **`service_area`**: the substation whose official service area holds the
  site;
- **`feeder`**: the nearest tap on an MV line, traced to its substation.

![Assignment](../images/manual/grid_assignment_alpicat.png)

*Figure: left, the Voronoi cells of the MV nodes and the parcels they take;
right, the least-cost line of each parcel's best plant. Every Alpicat MV
connection goes to Lleida Est, the only nearby busbar with room. Source:
`grid/voronoi_cells.gpkg`, layer `connection_lines` of `parcel_pv.gpkg`.*

**Cost and loss.** Each level's cost is built from the catalogue rules
([`grid_connection.connection_cost`](../../greenshadow/grid_connection.py)):
- **LV:** a fixed connection plus a trench per metre;
- **MV:** a step-up substation per MVA, a line per km (overhead for parcels,
  underground for buildings) and the switchgear at the connection point.

The line follows the roads (OSM's, [grid_connection.md](../grid_connection.md)
§2.1): its length is the route's, or the straight distance times 1.3 where
no road joins the two. In the sequential mode the plants that connect to
one point share their line, and each pays its share of every stretch by
its power (§2.2 there). The loss
([`grid_connection.line_loss`](../../greenshadow/grid_connection.py)) is
the aluminium conductor's I²R at rated power times the site's annual I²R
ratio.

## Capacity

The published capacity of a node is neither additive nor simultaneous.
Three modes read it:

- **`independent`**: each scenario sees its node's whole room, as a capacity
  map does. `connected_share` is the part of the plant it would take.
- **`sequential`**: the parcels' best scenarios claim capacity in order of NPV
  and take it off their node
  ([`grid_connection.allocate_sequential`](../../greenshadow/grid_connection.py)).
  The `seq_*` columns say how much really fits. Nothing is valued again.
- **`unconstrained`**: capacity limits nothing.
  [`grid_connection.connection_demand`](../../greenshadow/grid_connection.py)
  totals what every parcel's best asks of each node, against what the node
  publishes. That points at where new substations would be taken up.

![Demand](../images/manual/grid_demand_alpicat.png)

*Figure: what the best plants of Alpicat's parcels ask of each MV node, what
the node publishes, and what fits claiming capacity in turn. Source: layer
`connection_demand` of `parcel_pv.gpkg`.*

**Export cap or maximum production.** A plant above a level's limit is also
precomputed capped at the limit of the level below. The `export_cap_kw`
and `export_kept` columns give the energy it keeps, read off the site's
hourly AC profile, and the `cap_*` columns its connection. The cap is a real
limit today; maximum production is what the site would deliver with room on
the grid. Which to take is the assessment's call.
