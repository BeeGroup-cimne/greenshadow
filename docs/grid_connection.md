# Grid connection: where each roof and parcel connects, and what it costs

`greenshadow.grid_connection` connects each rooftop and parcel scenario to the grid that [grid_data.md](grid_data.md) gathers:
- at which **level** the plant connects, from its AC power;
- to which **connection point**, by one of five methods;
- what the connection **costs**, and the **line loss** on the way;
- how much of the plant the node's **published capacity** takes.

It is phase F3b of the [plan](pv_systems_costs_agrivoltaics_plan.md) (§6.1, §6.3). The planners use it when given a grid (`grid=`), and the pipeline gives them the one of its grid stage ([pipelines.md](pipelines.md)).

**Precomputed, not assessed** (decision of 2026-11-10). All of this is information computed for every building and parcel scenario, beside it (`connection_columns`). It never changes a scenario's costs, energy or value, nor which scenario is a parcel's best: the grid item of the capex is only `Economics.fixed_project_cost_eur`, zero by default. Assessing a connection belongs to whoever selects the sites. A web viewer, say, where someone picks a parcel and every field of theirs, draws the connection from there, and evaluates the best system for that selection with these columns.

## 1. The level, by AC power

`grid_level(p_ac_kw, rules)` with each country's rules from the [catalogue](pv_catalogue_table.md) (`grid.ES`; Italy, Portugal and Greece take Spain's and flag `grid_rules_assumed`):

| AC power | Level | What is costed |
|---|---|---|
| ≤ 15 kW, on a building | `LV_internal` | Nothing: the plant uses the building's own supply |
| ≤ 100 kW | `LV` | Fixed connection (protection box, meter, fees, 2,500 €) + cable in trench (60 €/m) to the nearest secondary substation |
| ≤ `mv_max_kw` (7.5 MW; 5-10 MW) | `MV` | Step-up substation (70 k€ for the first MVA, 30 k€ per MVA more) + 25 kV line (overhead 50 k€/km, underground 110 k€/km) + switchgear at the connection point (40 k€) |
| above | `HV_out_of_scope` | Not modelled: not connected, unless a cost of one's own is given (`hv_connection_eur`) |

Each limit is inclusive: 15 kW is `LV_internal`, 100 kW is `LV`. A parcel has no building supply, so a 10 kW parcel is `LV`. Every cost has a low, central and high value, reported as `connection_eur` and its `_low`/`_high` ends; none of them enters the plant's capex.

## 2. Candidates

Within a search radius per level (`lv_search_radius_m` 500 m, `mv_search_radius_m` 15 km):

- **Low voltage:** the secondary substations (MV/LV) of OSM. OSM maps few of them; where none lies within 500 m, a building is taken to be 30 m from the network (it is on a street) and a parcel 150 m (`connection_via="assumed"`, `connection_distance_assumed`).
- **Medium voltage:**
  - the medium-voltage busbar of each primary substation (one node per voltage, [grid_data.md](grid_data.md) §2.2);
  - a **tap** on a medium-voltage line, where OSM's line network reaches a substation (a line passing within 200 m of its point). The tap takes that substation's capacity. Of the substations a network reaches, the one with published capacity, then the closest, is taken as its feeder. A line that reaches none is not a candidate: its capacity cannot be known.
- **Published or not.** In Spain every distributor publishes every substation's capacity. So where any node of the region has published capacity, a busbar without it is left out: it is a customer's or a generator's own substation. Where none does, all are candidates with unknown capacity (`unpublished_nodes` overrides).
- **High voltage:** the nodes above 36 kV, only with `hv_connection_eur`.

The distance (`connection_distance_m`) is the straight one, from the site (a parcel's outline, a building's modules) to the point. The line's length (`connection_length_m`) is the route's along the roads (§2.1); without one, the distance times `routing_factor` (1.3). `connection_routed` says which.

### 2.1 Along the roads

Lines are built along roads and tracks, so the connection follows them ([`grid_routes.py`](../greenshadow/grid_routes.py)):

- **Roads:** OSM's drivable ways around the run, as far as the grid (`grid_buffer_m`), read from the region's Geofabrik extract (`load_osm_roads`: every `highway` but paths, footways, steps, cycleways, ways under construction ...; about 20 s for Crete) and kept in `grid/roads.parquet`.
- **Graph:** `RoadRouter`, the ways as an undirected graph with a vertex at least every 150 m; sites snap to the main network, its largest connected component.
- **Route:** straight from the site to its nearest road vertex, along the roads by the shortest way, straight on to the connection point. The least-cost method weighs every candidate by its route.
- **No route**, and the straight line times `routing_factor` instead, when no road joins the two, when going to the roads is longer than the straight line, or when the route is more than three times the straight line.
- Over Tybakio's parcels (2026-12-18), all 13,779 of the best's connections are routed, at a median 1.18 times the straight line; over Heraklion's, 99.9 %.
- `PipelineConfig.grid_routes=False` keeps the straight lines.

### 2.2 Shared lines

In the sequential mode (§4) the medium-voltage plants that connect to the same point share their line (`shared_routes`):

- **Grouping:** by connection point, so within the capacity the node publishes, since the sequential mode gives each node no more than that. A node without published capacity (Greece, Italy) limits nothing, and all its plants form one group: at Tybakio 13,779 plants, 5.3 GW, in one tree to the Tympaki busbar. A plant tapping a medium-voltage line has a point of its own and shares nothing (most of Heraklion's 479 groups).
- **Tree:** each plant's shortest way to the point; the ways merge where they meet. Every stretch carries the power of the plants behind it, in as many circuits as `mv_circuit_max_kw` (10 MW: an LA-110 line at 25 kV, about 12 MVA, planned at 80 %) needs.
- **Cost:** each stretch's line is split between the plants on it by their power, and so are the stretch from the road to the point and the switchgear there (one bay per circuit). The step-up substation and the plant's own way to the road stay its own. The shares add up to the cost of the tree.
- **Loss:** a plant's energy loses on every stretch it runs the loss of the power flowing there (I²R is proportional to the power and the length of each circuit).
- A plant alone on its point keeps its own cost and loss.

## 3. Methods

`GridConnector(grid, method=...)`:

| Method | Medium voltage | Low voltage |
|---|---|---|
| `least_cost` (default) | The cheapest candidate whose published capacity takes the plant, or whose capacity is unknown. With none, the one with most room (`connected_share` < 1) | The nearest secondary substation |
| `nearest` | The nearest substation or tap, whatever its capacity | Same |
| `voronoi` | The nearest substation: the one whose Voronoi cell the site is in (`voronoi_cells` draws them) | Same |
| `service_area` | The substation whose official service area (`service_areas`, with `node_id`) holds the site; Voronoi elsewhere | Same |
| `feeder` | The nearest tap, traced to its substation; Voronoi where OSM's MV grid around the site is too thin | Same |

`assignment_method` says which method gave each site its point, fallbacks included. `mv_topology_incomplete` flags a site with less than 0.5 km of medium-voltage line per km² within 5 km. It is the same threshold `osm_quality` applies per municipality ([grid_data.md](grid_data.md) §2.3), measured around the site.

## 4. Capacity

`connected_share` is the part of the plant the node's published room would take: 1 where the capacity is unknown or enough, room ÷ AC power where it is not (`grid_capacity_exceeded`), 0 at a node with none. With `least_cost`, the candidate chosen is the cheapest that takes the plant, or the roomiest. The plant is never cut: the share is reported, for the assessment.

**Modes.** Published capacity is neither additive nor simultaneous: connecting one plant takes room from the node and its neighbours.
- `independent`: every scenario's connection sees its node's whole published room, as a capacity map does. This is what the scenario table holds.
- `sequential` (the pipeline's default, `grid_capacity_mode`): the parcels' best scenarios claim capacity in order of the ranking criterion (best NPV first), each taking its connected power off its node (`allocate_sequential`). With `least_cost`, a site whose cheapest node is full moves to the next cheapest with room; with the other methods it keeps its node and gets what is left. No node ever takes more than it publishes. The `seq_*` columns of `parcel_pv_best` give the node and how much fits (`seq_connected_kw`, `seq_connected_share`); nothing is valued again. This answers "how much really fits here?".
- `unconstrained`: capacity limits no connection; every plant goes to its cheapest candidate, still flagged `grid_capacity_exceeded` where its node publishes less.

**Demand per node.** `connection_demand` totals, for each node, what the parcels' best ask of it (`requested_mw`) against what it publishes (`available_mw`); `unmet_mw` is the gap. Run unconstrained, it points at the substations where new capacity would be taken up. It is written as the `connection_demand` layer of `parcel_pv.gpkg` (`parcels_gdf.attrs["connection_demand"]`).

None of this makes a site "connectable". The capacity is that published on `capacity_date`, it is indicative, and the CNMC says its map is not binding.

## 5. Export cap or maximum production

A plant above a level's limit has two ways to connect, and both are precomputed:

- **At full power**, at its own level. A 150 kW AC roof builds a step-up substation and a medium-voltage line. These are the unprefixed columns.
- **Export-capped:** it keeps its modules, but caps its inverters and export at the limit of the level below (100 kW for a medium-voltage plant, `mv_max_kw` for a high-voltage one) and connects there.
  - The energy above the cap is lost: `export_kept` is the share delivered, read off the site's hourly AC profile (`export_kept_<percent>` columns of the site factors, on the fixed South 30° class; a Lleida 2023 curve without weather).
  - A plant at 1.5 times the cap keeps about 85 % of its energy, at twice the cap about 71 %.
  - The columns are `export_cap_kw`, `export_kept` and the `cap_*` connection (`cap_grid_level`, `cap_connection_eur` ...).

The cap is a real limit today. Maximum production is what the site would deliver if the grid had room for it, which is the question the `unconstrained` mode asks (§4). Which to choose is the assessment's call.

## 6. Line loss

`line_loss(level, p_ac_kw, length_m, rules)` is the Joule loss of the connection line ([pv_losses.md](pv_losses.md) §3), on a three-phase aluminium conductor:

| Level | Voltage | Section |
|---|---|---|
| LV | 400 V | 240 mm² |
| MV overhead | 25 kV | 116.2 mm² (LA-110) |
| MV underground | 25 kV | 240 mm² |

- The loss at rated power is multiplied by the site's annual I²R ratio (`ac_i2r_ratio` of the site factors; the catalogue's 0.6 without them).
- The loss grows with the length: 5 MW over 10 km of LA-110 loses 2.5 % at rated power, 1.5 % over the year.
- It is reported as `loss_grid_line` (and `cap_loss_grid_line`). The scenario's energy keeps the loss chain's constant medium-voltage line loss (0.3 %, [pv_losses.md](pv_losses.md)).

## 7. Roofs and parcels

**Parcels.** `plan_parcel_pv_scenarios(grid=..., grid_assignment=..., grid_capacity_mode=..., grid_options=...)` precomputes the connection of every scenario of every parcel:
- The connection columns (`connection_columns`: `CONNECTION_COLUMNS`, `connected_kw`, `connection_eur_per_kwp`, and the `cap_*` variant) are added to `parcel_pv_scenarios.csv`.
- `parcel_pv_best` gains `best_grid_level`, `best_connection_node_id`, `best_connection_eur`, `best_cap_connection_eur` ..., and the `seq_*` columns.
- Medium-voltage lines are overhead.
- The `connection_lines` layer of `parcel_pv.gpkg` has one line per parcel and capacity mode (`capacity_mode`), along the roads where routed.
- In the sequential mode, `parcel_pv_best` also gains `seq_connection_length_m`, `seq_connection_routed` and the shared line's `seq_route_group` (the node and point), `seq_route_group_sites`, `seq_route_group_mw`, `seq_route_length_m`, `seq_route_shared_length_m`, `seq_shared_connection_eur` (`_low`, `_high`) and `seq_shared_loss_grid_line`; the `connection_routes` layer has the shared lines, one row per stretch carrying the same power (`n_sites`, `flow_mw`, `circuits`, `length_m`), drawn wider as they carry more.

**Roofs.** `value_rooftop_scenarios(modules, summary, grid=...)` precomputes each building scenario's connection as a building (its costs and LCOE stay the plant's):
- up to 15 kW through its own supply, then LV;
- medium-voltage lines are underground.
- The site is the convex hull of the building's modules.
- Roofs are connected independently only.

**Pipeline.** `PipelineConfig.grid_assignment` (`least_cost`) and `grid_capacity_mode` (`sequential`), with `--grid-assignment` and `--grid-capacity-mode` in the Catalonia CLI. The grid stage also writes `grid/voronoi_cells.gpkg`.

## 8. Alpicat (November 2026)

Parcels with the 2025 declarations, 2023 weather, `least_cost`, sequential, grid of [grid_data.md](grid_data.md) §4. Every figure here is precomputed information: none enters the scenarios' values.

**Where the scenarios connect.** 8,513 scenarios on 823 parcels:
- **6,273 at medium voltage.** All of them connect to **Lleida Est 25 kV** (Electra Redenergia, 16.44 MW published), 8–13.5 km away. The e-distribución busbars nearer (Raimat, Segrià, Lleida, Magraners, Albatàrrec) publish 0 MW. Median connection: 1,693 €/kWp.
- **2,184 at low voltage.** OSM maps no secondary substation within 500 m of any parcel, so every run is the assumed 150 m. Median connection: 162 €/kWp.
- **56 above 7.5 MW AC.** Their export-capped variant connects at medium voltage.
- 673 parcels' best has an export-capped variant (`cap_*`): 100 kW at low voltage, beside its full-power medium-voltage connection.

**Claiming capacity in turn.** The parcels' best ask 655 MW, and 25 MW fit:
- Lleida Est's 16.44 MW, to the first three parcels;
- the rest at low voltage, where capacity is not published.

**Demand per node, every best connected unconstrained:**

| Node | Asked, MW | Published, MW |
|---|---|---|
| Segrià 25 kV | 355 | 0 |
| Raimat 25 kV | 138 | 0 |
| Lleida 25 kV | 42 | 0 |
| Lleida Est 25 kV | 20 | 16.4 |

That is where new capacity would be taken up.

**Roofs** (the F2 roof plan, 1,338 buildings, `best`):
- 706 connect through the building's own supply;
- 545 at low voltage (assumed 30 m, 4,300 €);
- 87 above 100 kW AC at medium voltage, to Lleida Est by a buried line (a median 1.68 M€). Their export-capped variant connects at 100 kW, low voltage.

Their costs and LCOE are the plant's alone.

## 9. Screening without irradiation

`screen_parcels(parcels, connector, kwp_per_ha=1000, sizing=...)` shows where a region's parcels would connect before any irradiation is computed, for regions without a terrain pipeline (Portugal, [parcel_sources.md](parcel_sources.md) §4).
- **Nominal plant.** Each parcel of at least 2,000 m² gets a nominal plant of `kwp_per_ha` on its area inside a 5 m setback. A fixed PV field is about 1,000 kWp/ha; agrivoltaic layouts are 430–860 in Alpicat.
- **Cap.** The plant is capped at the largest plant medium voltage takes (`nominal_capped`).
- **Three ways to connect:**
  - each on its own;
  - claiming capacity in turn, the cheapest connection per kW first (`seq_*`);
  - unconstrained, for `connection_demand`.

With every parcel built, the totals are a ceiling, not a forecast. They show where the room runs out first.

## 10. Limitations

- **Routes follow OSM's roads**, not field edges or the distributor's own corridors; where OSM lacks a track the route detours, or falls back to the straight line times 1.3.
- **Shared lines** are drawn for the parcels' best in the sequential mode only; roofs, and the other modes, keep each plant's own line. A node with no published capacity groups every plant that reaches it, however many: in Crete up to 5.3 GW in one tree, the demand rather than a feasible grid.
- **Taps are approximate.**
  - A tap's feeder is the substation its OSM network reaches, so the network must be mapped from end to end.
  - Around Alpicat OSM has almost no medium-voltage line, so taps rarely appear.
- **Low-voltage capacity is never published**, and secondary substations are sparse in OSM, so low-voltage plants are flagged `grid_capacity_unknown`.
- **Sizing to the grid** is precomputed as an export cap at the level below; a smaller layout is not tried. Grouping a holding's parcels behind one connection is left to the assessment, which knows the selection.
- **The export curve** is the fixed South 30° class's for every plant; trackers and East-West tents have flatter profiles and lose a little less. Roofs use the fallback curve.
- **The sequential mode** covers the parcels' best scenarios, not the roofs. It claims capacity in order of merit, which is one order among many, and it does not model a connection's effect on neighbouring nodes.
- **Costs are estimates** to calibrate with distributors' budgets. The access guarantee (40 €/kW) is a deposit returned on connection and is not costed.
- **Service areas:** no official ones are read for Spain. The method is there for E-REDES (Portugal) and the *cabine primarie* (Italy) once their adapters exist (phase F4b).
