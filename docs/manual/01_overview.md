# 1. Overview

greenshadow works out the sun each square metre of a municipality gets. It
does so from LiDAR, the cadastre, the agricultural parcels and the hourly
weather. On that, it lays out photovoltaics:

- on every **roof plane** ([chapter 3](03_rooftop_systems.md));
- on every **agricultural parcel**: PV fields that replace the farm, and
  agrivoltaics that keep it ([chapter 4](04_parcel_systems.md)).

Every layout is a **scenario**. A scenario's energy comes from the irradiance
bases and the loss chain. Its cost comes from the PV catalogue, and its value
from a cash-flow model. On parcels it also has the light the crop keeps and
the rules that judge whether the farm survives. Its grid connection is worked
out too, but kept apart: it is information for whoever assesses a selection
of roofs and parcels, and it never changes a scenario's value or which one is
best ([chapter 8](08_grid_connection.md)).

## The chain

```mermaid
flowchart TD
    A[Area of interest] --> W[Weather<br/>ERA5-Land + ERA5 fdir]
    A --> L[LiDAR, cadastre]
    A --> P[Parcels<br/>SIGPAC, FEGA declarations, fiboa]
    A --> G[Grid data<br/>OSM + published capacities]
    L --> DM[Digital models, roof planes, crop rows]
    W --> SUN[Sun table]
    DM --> E[Irradiance bases<br/>fourier_poa, vertical, tracking]
    SUN --> E
    W --> SF[Site loss factors]
    CAT[(PV catalogue<br/>modules, losses, costs, grid rules)] --> LC
    SF --> LC[Loss chain]
    CAT --> CO[Costs]
    CROPS[(Crop catalogue<br/>response, calendar, frameworks)] --> CL
    E --> RPV[Rooftop scenarios]
    E --> PPV[Parcel scenarios]
    P --> PPV
    LC --> RPV
    LC --> PPV
    CO --> EC[Economics<br/>NPV, IRR, LCOE, LER]
    RPV --> EC
    PPV --> CL[Crop light<br/>traced across the rows]
    CL --> R[R and the 40 % rule]
    PPV --> EC
    R --> SEL[Selection<br/>best, best that keeps the farm, Pareto, win rate]
    EC --> SEL
    G --> GC[Connection<br/>level, point, cost, capacity]
    RPV -.-> GC
    PPV -.-> GC
    GC -. precomputed, never selects .-> OUT[(Outputs)]
    SEL --> OUT
```

The upper half is the terrain pipeline, documented in [docs/](../README.md).
This manual covers the boxes from the catalogues down.

## Scenario names

A scenario has the same name on every roof or parcel, so one layer compares
them all.

- **Roofs:**
  - `coplanar`: modules flush with an inclined plane;
  - `rack_05`, `rack_10`, `rack_15`: single-orientation racks on a flat
    plane, by tilt, facing the side of the building nearest the South;
  - `tent_10`, `tent_15`: double-orientation tents on a flat plane, along an
    axis of the building;
  - `best`: the per-plane optimum, the only one that covers a whole roof with
    both kinds of plane.
- **Parcels:** `<system>_<direction>_<pitch>m[_<crop>]`, for example
  `pv_fixed_EW_9.3m` or `apv_overhead_NS_7.0m_cereal`. Two other forms exist:
  - dual-axis trackers stand on a lattice: `pv_dual_axis_points_30x34m`;
  - systems built into an existing plantation go over or between every k-th
    crop row: `apv_rows_overhead_k1`.

  The crop is the one that sets the pitch. A crop with a second crop in the
  year shows both, as in `cereal+maize`.

## The outputs

```mermaid
flowchart LR
    subgraph Roofs
        M[pv_modules.gpkg<br/>layer per scenario: poa_coplanar ... poa_best<br/>one polygon per module]
        S[pv_building_summary.csv<br/>building × scenario: energy, losses, capex, LCOE,<br/>connection columns]
        SR[site_loss_factors_roofs.csv]
    end
    subgraph Parcels
        T[parcel_pv.gpkg<br/>ppv_&lt;scenario&gt;: one polygon per table or tracker<br/>ppv_best, ppv_best_compliant ...<br/>parcel_pv_best: one row per parcel<br/>connection_lines, connection_demand]
        C[parcel_pv_scenarios.csv<br/>parcel × scenario: energy, losses, capex, NPV,<br/>light, R, frameworks, win rate, connection]
        X[parcel_pv_crop_system_matrix.csv]
        SP[site_loss_factors_parcels.csv]
    end
    subgraph Grid
        GN[grid/grid_nodes.gpkg, grid_lines.gpkg,<br/>voronoi_cells.gpkg, osm_quality.csv]
    end
```

**How to read them.** The CSVs are long: a building or a parcel appears once
per scenario, so filter to one scenario (`best` on roofs) before summing.
Where a column comes in three ends, `_low` and `_high` are the cheap and dear
ends of the catalogue's ranges, and the plain column is the central case.
`parcel_pv_best` gives each parcel's choices in one row:

- **`best_*`**: the best scenario by NPV, with `best_viable` saying whether
  even that beats leaving the parcel as it is;
- **`pv_field_*`, `agrivoltaic_*`, `existing_rows_*`**: the best of each
  kind;
- **`best_compliant_*`**: the best scenario that keeps the farm;
- **`npv_sacrificed_eur`**: what keeping the farm costs;
- **`best_win_rate`**: how robust that choice is.

The `connection_*`, `grid_*`, `export_cap_*`, `cap_*` and `seq_*` columns are
the precomputed connection. They are inputs for a later assessment, not part
of the value.

Alpicat, the reference run ([example_run_alpicat.md](../example_run_alpicat.md)):

<!-- BEGIN GENERATED: alpicat_summary_alpicat -->
| Alpicat (2023 weather, run of the F6 code) | Value |
|---|---|
| Parcels laid out / scenarios | 823 / 8,513 |
| Parcels whose best has NPV > 0 | 764 (813 MWp); best kinds: pv_field 758, agrivoltaic 6 |
| Parcels with a scenario that keeps the farm (feasible) | 730 |
| ... of which with NPV > 0 | 363 (242 MWp) |
| NPV given up to keep the farm, median | 101 k€ |
| Win rate of the best / of the best feasible, median | 0.83 / 1.00 |
| Roofs: buildings / peak power / energy | 1,338 / 53.09 MWp / 67.41 GWh/year |
| Roofs: median LCOE | 65 €/MWh |
<!-- END GENERATED: alpicat_summary_alpicat -->
