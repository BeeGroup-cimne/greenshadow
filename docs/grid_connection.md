# Grid connection: where each roof and parcel connects, and what it costs

`greenshadow.grid_connection` connects each rooftop and parcel scenario to the grid that [grid_data.md](grid_data.md) gathers:
- at which **level** the plant connects, from its AC power;
- to which **connection point**, by one of five methods;
- what the connection **costs**, and the **line loss** on the way;
- how much of the plant the node's **published capacity** takes.

It is phase F3b of the [plan](pv_systems_costs_agrivoltaics_plan.md) (§6.1, §6.3). The planners use it when given a grid (`grid=`), and the pipeline gives them the one of its grid stage ([pipelines.md](pipelines.md)). Without a grid, nothing changes: the grid item is `Economics.fixed_project_cost_eur`, zero by default.

## 1. The level, by AC power

`grid_level(p_ac_kw, rules)` with each country's rules from the [catalogue](pv_catalogue_table.md) (`grid.ES`; Italy, Portugal and Greece take Spain's and flag `grid_rules_assumed`):

| AC power | Level | What is costed |
|---|---|---|
| ≤ 15 kW, on a building | `LV_internal` | Nothing: the plant uses the building's own supply |
| ≤ 100 kW | `LV` | Fixed connection (protection box, meter, fees, 2,500 €) + cable in trench (60 €/m) to the nearest secondary substation |
| ≤ `mv_max_kw` (7.5 MW; 5-10 MW) | `MV` | Step-up substation (70 k€ for the first MVA, 30 k€ per MVA more) + 25 kV line (overhead 50 k€/km, underground 110 k€/km) + switchgear at the connection point (40 k€) |
| above | `HV_out_of_scope` | Not modelled: not connected, unless a cost of one's own is given (`hv_connection_eur`) |

Each limit is inclusive: 15 kW is `LV_internal`, 100 kW is `LV`. A parcel has no building supply, so a 10 kW parcel is `LV`. Every cost has a low, central and high value; the planners cost the connection in the three variants with the rest of the plant (`capex_grid_eur`, and the `_low`/`_high` totals).

## 2. Candidates

Within a search radius per level (`lv_search_radius_m` 500 m, `mv_search_radius_m` 15 km):

- **Low voltage:** the secondary substations (MV/LV) of OSM. OSM maps few of them; where none lies within 500 m, a building is taken to be 30 m from the network (it is on a street) and a parcel 150 m (`connection_via="assumed"`, `connection_distance_assumed`).
- **Medium voltage:**
  - the medium-voltage busbar of each primary substation (one node per voltage, [grid_data.md](grid_data.md) §2.2);
  - a **tap** on a medium-voltage line, where OSM's line network reaches a substation (a line passing within 200 m of its point). The tap takes that substation's capacity. Of the substations a network reaches, the one with published capacity, then the closest, is taken as its feeder. A line that reaches none is not a candidate: its capacity cannot be known.
- **Published or not.** In Spain every distributor publishes every substation's capacity. So where any node of the region has published capacity, a busbar without it is left out: it is a customer's or a generator's own substation. Where none does, all are candidates with unknown capacity (`unpublished_nodes` overrides).
- **High voltage:** the nodes above 36 kV, only with `hv_connection_eur`.

The distance is from the site (a parcel's outline, a building's modules) to the point; the line's length is that times `routing_factor` (1.3). The connection line in the outputs is the straight one, from the point of the site nearest the connection.

## 3. Methods

`GridConnector(grid, method=...)`:

| Method | Medium voltage | Low voltage |
|---|---|---|
| `least_cost` (default) | The cheapest candidate whose published capacity takes the plant, or whose capacity is unknown. With none, the one with most room, and the plant is cut to it | The nearest secondary substation |
| `nearest` | The nearest substation or tap, whatever its capacity | Same |
| `voronoi` | The nearest substation: the one whose Voronoi cell the site is in (`voronoi_cells` draws them) | Same |
| `service_area` | The substation whose official service area (`service_areas`, with `node_id`) holds the site; Voronoi elsewhere | Same |
| `feeder` | The nearest tap, traced to its substation; Voronoi where OSM's MV grid around the site is too thin | Same |

`assignment_method` says which method gave each site its point, fallbacks included. `mv_topology_incomplete` flags a site with less than 0.5 km of medium-voltage line per km² within 5 km. It is the same threshold `osm_quality` applies per municipality ([grid_data.md](grid_data.md) §2.3), measured around the site.

## 4. Capacity

**Every method limits the plant to its node's capacity.** `connected_share` is the part of the plant the node takes: 1 where the capacity is unknown or enough, room ÷ AC power where it is not (`grid_capacity_exceeded`), 0 at a node with none. Valuing a scenario cut to a share *s* of its plant:
- power, energy, fence and monitored area are *s* times the layout's;
- the rest of the parcel is left as it is, earning its baseline margin;
- fixed costs (soft costs' fixed part, microclimate station, the connection) do not shrink.

`peak_kwp` and `energy_mwh` are then what is connected, and `layout_peak_kwp` and `layout_energy_mwh` what the layout holds. A scenario with *s* = 0 is not valued (`grid_connectable` False, NaN economics), so it is never ranked.

**Two modes.** Published capacity is neither additive nor simultaneous: connecting one plant takes room from the node and its neighbours.
- `independent`: every scenario sees each node's whole published room, as a capacity map does. This is what the scenario table holds.
- `sequential` (the pipeline's default, `grid_capacity_mode`): the parcels' best scenarios claim capacity in order of the ranking criterion (best NPV first). Each one takes its connected power off its node (`allocate_sequential`). With `least_cost`, a site whose cheapest node is full moves to the next cheapest with room; with the other methods it keeps its node and is cut to what is left. Each is then valued again: the `seq_*` columns of `parcel_pv_best`. No node ever takes more than it publishes. This answers "how much really fits here?".

- `unconstrained`: capacity limits nothing; every plant connects whole to its cheapest candidate, still flagged `grid_capacity_exceeded` where its node publishes less. The parcels' best then show what the area would take if the grid had room.

**Demand per node.** `connection_demand` totals, for each node, what the parcels' best ask of it (`requested_mw`) against what it publishes (`available_mw`): `unmet_mw` is the gap. Run unconstrained, it points at the substations where new capacity would be taken up. It is written as the `connection_demand` layer of `parcel_pv.gpkg` (`parcels_gdf.attrs["connection_demand"]`).

Neither mode makes a site "connectable". The capacity is that published on `capacity_date`, it is indicative, and the CNMC says its map is not binding.

## 5. Grid sizing: export cap or maximum production

A plant above a level's limit has two ways to connect (`grid_sizing`):

- `max_production`: at full power, at its own level: a 150 kW AC roof builds a step-up substation and a medium-voltage line.
- `export_cap`: it keeps its modules but caps its inverters and export at the limit of the level below (100 kW for a medium-voltage plant, `mv_max_kw` for a high-voltage one) and connects there. The energy above the cap is lost: `export_kept` is the share delivered, read off the site's hourly AC profile (`export_kept_<percent>` columns of the site factors, on the fixed South 30° class; a Lleida 2023 curve without weather). A plant at 1.5 times the cap keeps about 85 % of its energy, at twice the cap about 71 %.
- `best` (the default): the planners value both and keep the better one - parcels by the ranking criterion, roofs by LCOE - reporting both (`npv_eur_max_production`, `npv_eur_export_cap`; `lcoe_eur_mwh_max_production`, `lcoe_eur_mwh_export_cap`).

The cap is a real limit today. Maximum production is what the site would deliver if the grid had room for it, which is the question the `unconstrained` mode asks (§4).

## 6. Line loss

`line_loss(level, p_ac_kw, length_m, rules)` is the Joule loss of the connection line ([pv_losses.md](pv_losses.md) §3), on a three-phase aluminium conductor:

| Level | Voltage | Section |
|---|---|---|
| LV | 400 V | 240 mm² |
| MV overhead | 25 kV | 116.2 mm² (LA-110) |
| MV underground | 25 kV | 240 mm² |

- The loss at rated power is multiplied by the site's annual I²R ratio (`ac_i2r_ratio` of the site factors; the catalogue's 0.6 without them).
- The loss grows with the length: 5 MW over 10 km of LA-110 loses 2.5 % at rated power, 1.5 % over the year.
- With the loss chain on, it replaces the catalogue's constant medium-voltage line loss (0.3 %) and adds one to low-voltage plants: `loss_grid_line`, and `loss_mv_line` for medium voltage.
- With the deprecated `performance_ratio` the energy is not touched.

## 7. Roofs and parcels

**Parcels.** `plan_parcel_pv_scenarios(grid=..., grid_assignment=..., grid_capacity_mode=..., grid_options=...)` connects every scenario of every parcel:
- The connection columns (`CONNECTION_COLUMNS`) are added to `parcel_pv_scenarios.csv`.
- `parcel_pv_best` gains `best_grid_level`, `best_connection_node_id`, `best_connected_share`, `best_capex_grid_eur` ..., and the `seq_*` columns.
- Medium-voltage lines are overhead.
- The `connection_lines` layer of `parcel_pv.gpkg` has one line per parcel and capacity mode (`capacity_mode`).

**Roofs.** `value_rooftop_scenarios(modules, summary, grid=...)` connects each building scenario as a building:
- up to 15 kW through its own supply, then LV;
- medium-voltage lines are underground.
- The site is the convex hull of the building's modules.
- Roofs are connected independently only.

**Pipeline.** `PipelineConfig.grid_assignment` (`least_cost`) and `grid_capacity_mode` (`sequential`), with `--grid-assignment` and `--grid-capacity-mode` in the Catalonia CLI. The grid stage also writes `grid/voronoi_cells.gpkg`.

## 8. Alpicat (November 2026)

Parcels with the loss chain on the 2023 weather, `least_cost`, sequential, grid of [grid_data.md](grid_data.md) §4. Without the grid, for comparison: the same run with `grid=None`.

**Where the scenarios connect.** 39,934 scenarios on 837 parcels:
- **30,338 at medium voltage.** All of them connect to **Lleida Est 25 kV** (Electra Redenergia, 16.44 MW published), 8.3–13.5 km away (median 11.1 km). The e-distribución busbars nearer (Raimat, Segrià, Lleida, Magraners, Albatàrrec) publish 0 MW. Median connection cost 0.84 M€; median line loss 0.16 %.
- **9,399 at low voltage.** OSM maps no secondary substation within 500 m of any parcel, so every run is the assumed 150 m (11,500 €); median line loss 0.45 %.
- **197 above 7.5 MW AC**, not connected. One 62 ha parcel has no other scenario and gets no best.
- OSM's medium-voltage grid is incomplete around every parcel, so there are no line taps.

**What it changes.**

| | Without grid | With grid, independent | With grid, sequential |
|---|---|---|---|
| Parcels whose best has NPV > 0 | 801 | 291 (269 LV, 22 MV) | 272 |
| Their peak power, MWp | 795 | 161 | 49 |
| Best is agrivoltaic | 354 | 417 | - |

- The best scenario changes on 52 % of the parcels. The median NPV of the best goes from +77 k€ to −9 k€.
- Small parcels win with low-voltage layouts: the median parcel whose best is LV has 0.44 ha, the median MV one 1.95 ha.
- In the sequential mode Lleida Est's 16.44 MW go to the three parcels of highest NPV: two whole (8.0 and 7.8 MWp) and one at 53 %. Every other medium-voltage best is left at a full node and is not built.

**Grid sizing and unconstrained** (same parcels):

| | Max production only | `grid_sizing="best"` | Unconstrained, `best` |
|---|---|---|---|
| Parcels whose best has NPV > 0 | 291 | 424 | 491 |
| Their peak power, MWp | 161 | 207 | 412 |
| Sequential: parcels / MWp | 272 / 49 | 403 / 76 | - |

- With `best`, 488 parcels' best is export-capped at 100 kW (median 163 kWp, keeping 93 % of their energy).
- Unconstrained, the parcels' best ask Segrià's 25 kV busbar for 199 MW, Raimat's for 82 MW and Lleida's for 27 MW. All three publish 0 MW: that is where new capacity would be taken up.

**Roofs** (the F2 roof plan, 1,338 buildings, `best`):

| Level | Buildings | MWp | Median connection | Median LCOE without → with grid, €/MWh |
|---|---|---|---|---|
| `LV_internal` (≤ 15 kW) | 706 | 6.1 | 0 | 75.6 → 75.6 |
| `LV` | 545 | 21.1 | 4,300 € (assumed 30 m) | 57.9 → 67.1 |
| `MV` | 87 | 27.3 | 1.68 M€ (buried, to Lleida Est) | 47.8 → 559 |

With `grid_sizing="max_production"`, the 87 roofs above 100 kW AC pay a buried 25 kV line of about 13 km. A real one would limit its export to 100 kW or self-consume, which the max-production tree alone does not model; with `grid_sizing="best"` they do (below).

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

- **Distances are straight lines** times a routing factor, not routes along roads or field edges.
- **Taps are approximate.**
  - A tap's feeder is the substation its OSM network reaches, so the network must be mapped from end to end.
  - Around Alpicat OSM has almost no medium-voltage line, so taps rarely appear.
- **Low-voltage capacity is never published**, and secondary substations are sparse in OSM, so low-voltage plants are flagged `grid_capacity_unknown`.
- **Sizing to the grid** is an export cap at the level below, or the plant cut to its node's room; a smaller layout is not tried. A parcel only has its full-parcel layouts to choose from; aggregating parcels behind one connection (plan §6.4) is phase F6.
- **The export curve** is the fixed South 30° class's for every plant; trackers and East-West tents have flatter profiles and lose a little less. Roofs use the fallback curve.
- **A plant cut to its node's room keeps its level and line**, sized for the whole layout. A 2 MW plant cut to 50 kW still pays a step-up substation.
- **The sequential mode** covers the parcels' best scenarios, not the roofs. It claims capacity in order of merit, which is one order among many, and it does not model a connection's effect on neighbouring nodes.
- **Costs are estimates** to calibrate with distributors' budgets. The access guarantee (40 €/kW) is a deposit returned on connection and is not costed.
- **Service areas:** no official ones are read for Spain. The method is there for E-REDES (Portugal) and the *cabine primarie* (Italy) once their adapters exist (phase F4b).
