# Grid data: substations, lines and access capacity

`greenshadow.grid_data` gathers the electricity grid around a site:
- where the substations, transformers and lines are;
- how much generation each node can still take, and how much new load, as
  published.

The grid is built once for each pilot's whole region and each run clips its
own from it (§1.1). The sources of every pilot, how they are reached and what
has to be placed by hand are listed in [pilot_data_sources.md](pilot_data_sources.md).

Phase F3b of the [plan](pv_systems_costs_agrivoltaics_plan.md) (§6) uses this to connect each roof and parcel scenario to a node and cost the connection. This phase (F3a) only builds and writes the layers.

## 1. What goes in, what comes out

| In | From |
|---|---|
| Topology | OpenStreetMap: the Geofabrik `.osm.pbf` extract of the region |
| Access capacity, Spain | The distributors' monthly files in the CNMC's normalised format, for generation and for demand, and the CNMC's national capacity map (distribution and Red Eléctrica's transmission nodes, generation and demand) |
| Access capacity, Portugal | E-REDES: room for generation, the load of each HV/MV substation, the MV/LV stations |
| Municipal boundaries | The INE census tracts that hypercadaster_ES downloads |

The sources are listed in [`greenshadow/data/grid_sources.yaml`](../greenshadow/data/grid_sources.yaml).

`build_grid_data(area, crs=..., power=..., capacity=...)` returns a `GridData`. `write_grid_data` writes it, and the pipeline (`load_grid` hook, [pipelines.md](pipelines.md)) puts it under `{wd}/results/{country}/{name}/grid/`:

| File | Content |
|---|---|
| `grid_nodes.gpkg` | One point per substation **and voltage**, with its capacity when published (`NODE_COLUMNS`, §5) |
| `grid_lines.gpkg` | OSM's lines and cables (`LINE_COLUMNS`) |
| `osm_power.gpkg` | OSM layers `substations` (footprints, `kind`), `lines` and `solar` (solar plants already mapped), each with `osm_extract_date` |
| `capacity_match_report.csv` | Each capacity substation and the OSM substation it was matched to, or not |
| `osm_quality.csv` | OSM's grid coverage in each municipality around (§2.3) |
| `SOURCES.txt` | The capacity sources with their dates, and the OSM attribution |

Everything within `grid_buffer_m` of the area (15 km by default) is kept. Plan §6.2.1 suggested 2 km, but F3b looks for medium-voltage connection points up to 15 km away (§6.3). A parcel may also connect to a substation in the next municipality.

### 1.1 One grid per region

The grid is not assembled municipality by municipality. `regional_grid(pilot, build, grid_data_dir=...)` builds it once for the pilot's whole region and its 15 km around, and keeps it in `{grid_data_dir}/regions/<pilot>/` (`{wd}/grid_capacity/regions/` by default): the same files as a run's `grid/`, plus `osm_quality.gpkg` (each municipality's polygon) and `REGION.json` (when it was built, from what, its sources and summary). Each run's `load_grid` takes its surroundings from it with `clip_grid(grid, area, buffer_m)`: the nodes within the buffer, the lines, substations and solar plants touching it, the quality of the municipalities touching it and the match report's rows of the substations kept.

| Key | Region | Boundary (`region_municipalities`) |
|---|---|---|
| `CAT` | Catalonia | The INE municipalities of provinces 08, 17, 25 and 43 (hypercadaster_ES's census tracts) |
| `ALT` | Alto Alentejo | The district of Portalegre, its 15 municipalities (E-REDES); a Portuguese run outside it gets its own district, `PT-<district>` (`portuguese_region`) |
| `FVG` | Friuli-Venezia Giulia | Its 215 comuni (regional WFS) |
| `CRE` | Crete | Its municipalities in OSM |

The regions are listed under `regions` in `grid_sources.yaml`. A Spanish run in an autonomous community without a region is still built for its own surroundings.

Why:
- every source is downloaded once per region, not once per municipality;
- capacity is matched to OSM once, with every candidate substation of the region. A substation just outside a site's buffer can no longer take the match of a similarly named one inside it. In FVG 36 of the 39 listed substations are matched over the region, against 8 within 15 km of Pradamano;
- every run of a region sees the same nodes.

It is built again when it is older than `grid_max_age_days` (31: the capacities are published monthly or quarterly), when its inputs change (the buffer, the capacity sources, HEDNO's file) or with `--grid-refresh`. The region's full match report stays in its folder.

| Region | Built in | Nodes | With generation capacity | With demand capacity | Lines |
|---|---|---|---|---|---|
| Catalonia | 36 s | 2,255 | 543 | 540 | 9,842 km |
| Alto Alentejo | 23 s | 3,324 | 30 | 15 | 6,946 km |
| Friuli-Venezia Giulia | 12 s | 8,819 | 0 | 0 | 7,706 km |
| Crete | 6 s | 53 | 0 | 0 | 1,267 km |

Each run then reads the region in about a second. Clipped back to Alpicat, Avis, Pradamano and Tympaki, the regional grids give the same nodes and lines as the per-municipality builds did, now with the demand capacity.

## 2. Topology: OpenStreetMap

### 2.1 Reading the extract

The method is the one hypercadaster_ES uses for its points of interest: a local extract read with pyrosm, not Overpass queries.

`load_subregion_power(subregion_slug, osm_dir)` works in four steps:

1. **Download.** `hypercadaster_ES.downloaders.download_osm_pbf` fetches the extract once into `<osm_dir>/pbf/`. In Spain, `hypercadaster_ES.utils.cadaster_code_to_geofabrik_subregion` picks the extract from the cadastral code: Catalonia is `europe/spain/cataluna`, 261 MB. For the other pilots, `grid_sources.yaml` lists `FVG: europe/italy/nord-est`, `ALT: europe/portugal` and `CRE: europe/greece`; Crete has no extract of its own. Each slug was checked on 2026-11-09 to return `application/octet-stream`.
2. **Parse.** One pyrosm pass with `get_data_by_custom_criteria` over `power=substation|line|cable|minor_line|transformer|pole|plant|generator`, keeping nodes, ways and relations. The `TAG_COLUMNS` (`voltage`, `voltage:primary`, `voltage:secondary`, `substation`, `operator`, `name`, `location`, `plant:source` ...) are expanded from the tags.
3. **Geometry.**
   - pyrosm returns a way as a MultiLineString of its node-to-node segments (a median of 7 pieces per line in Catalonia, up to 550). They are merged back with `linemerge`, so lines come out as LineStrings.
   - A substation mapped as a closed way that comes back as a ring is closed into a Polygon.
   - Poles are kept only when they carry a transformer.
4. **Cache.** The result goes to `<osm_dir>/pbf_power/<subregion>.parquet` and to memory. Catalonia parses in about 70 s once: 9,670 features. After that, reading the cache takes a second.

### 2.2 Nodes and lines

`osm_grid_layers(power)` turns the features into nodes and lines.

**Substation kinds:**
- **Transmission:** tagged `substation=transmission`, or a top voltage of 220 kV or more (Spain's transmission levels).
- **Primary (HV/MV):** tagged `distribution`, or a top voltage above 36 kV.
- **Secondary (MV/LV):** tagged `minor_distribution`, or a top voltage of 36 kV or less.
- **No voltage and no tag:** classed by footprint, with under 400 m² counting as secondary.
- **Left out:** railway (`traction`, or a railway operator such as Adif or FGC, since untagged ones exist), `transition`, `converter`, `generation` and `industrial` substations. A generator does not connect to them.

**Nodes:**
- There is one row per voltage, at the substation's centroid. `"110000;25000"` gives two rows, at 110 and 25 kV.
- Transformers outside a mapped substation, and poles with a transformer, are secondary substations, with their `voltage:primary` and `voltage:secondary`.

**Voltages** (`parse_voltages`):
- OSM gives volts; several levels are separated by `;`.
- A number below 100 is read as kV (`"25"`), and so is one written with a `kV` unit.
- Words such as `"low"` are skipped.

**Levels** (`voltage_level`): HV above 36 kV, MV from 1 kV, LV below. A minor line without a voltage is `"MV/LV"`.

### 2.3 How complete it is

OSM is nearly complete for high voltage and the large substations, and patchy below. In the Catalonia extract (November 2026):

| | |
|---|---|
| HV line | 6,271 km |
| MV line | 1,625 km, plus 674 km of minor lines without a voltage |
| Line without a voltage | 1,223 km |
| Transmission / primary / secondary substations | 122 / 176 / 1,582 |
| Solar plants and generators already mapped | 2,357 |

A distribution grid has medium voltage almost everywhere it has customers, so 1,625 km for all of Catalonia is a small part of it.

`osm_quality` measures this per municipality:
- `mv_km_per_km2`: MV line per km², minor lines without a voltage included;
- `voltage_tagged_share`: the share of line length that has a voltage;
- the substation counts;
- `mv_topology_incomplete`: true when `mv_km_per_km2` is below `min_mv_km_per_km2`, 0.5 by default.

The 0.5 threshold is an assumption, roughly half of what a rural distribution grid carries. Only 41 of Catalonia's 947 municipalities reach it, and 504 have no MV line mapped at all. Where the flag is set, F3b connects medium voltage to the substation, not to a line.

## 3. Capacity: Spain

### 3.1 The distributors' files

Since the CNMC resolution of 2025-04-30 (BOE 2025-05-19), every distributor publishes its generation access capacity in the same format, so one reader covers them all: `read_capacity_csv(source)`.

**Format:**
- `;`-separated, decimal commas, UTF-8 with BOM (cp1252 is tried too). An XLSX file also works.
- One row per substation and voltage above 1 kV. These are AT/AT and AT/MT busbars, not MV/LV transformers.
- 21 columns, read **by position**, because the file repeats *Provincia* and *Municipio*: `CAPACITY_CSV_COLUMNS`.
- In e-distribución's file the first *Provincia* and *Municipio* columns hold the INE codes (`25`, `25120`), and the last two hold the names.
- *Capacidad comprometida*, *Nudo limitado por Scc* and *Nudo 0\** are flags (`reserved_node`, `scc_limited`, `zero_node`).
- `capacity_date` is taken from the file name (`2026_11_04_R1299_generación.csv` gives 2026-11-04).

**Demand files.** Since the same resolution the distributors also publish their access capacity for demand, monthly, in a format of 19 columns (`DEMAND_CSV_COLUMNS`): *Capacidad firme disponible*, *comprometida*, *de acceso firme de demanda ocupada*, *admitida y no evaluada*, positions and *Nudo 0\**, without the transmission node and the Scc flag. `read_capacity_csv` tells one from the other by its header (`kind=` forces it) and fills `demand_available_mw`, `demand_occupied_mw`, `demand_pending_mw`, `demand_reserved_node`, `demand_zero_node`, `demand_source` and `demand_date` instead of the generation columns. e-distribución's November 2026 demand file has the same 1,853 rows and the same ids as its generation file.

**UTM zone.** The file gives X/Y without a zone or datum, so the zone is inferred per row:
- Each row is projected from ETRS89 zones 28 to 31 and placed in the zone that lands in its declared municipality. `municipalities` is a GeoDataFrame of INE codes and polygons; `spanish_municipalities` dissolves hypercadaster's census tracts into one.
- More than `tolerance_m` (1 km) outside the municipality in every zone: `coord_suspect=True`, placed in the nearest zone.
- Municipality not among those given: no geometry, unless `default_zone` is set.

On e-distribución's November 2026 file (1,853 rows), all 357 Catalan rows are in zone 30 (Lleida's X ≈ 790,000 is zone 30 extended), as is most of Spain; the Canaries are in 28 and Baleares in 31. One row is suspect (Níjar, Almería). The 1,838 rows that pair with the CNMC map by name and voltage land within 0.1 mm of the CNMC's own geometry.

**Download.** `latest_dso_file(distributor, kind=...)` finds the newest file on the distributor's page (`page` and `file` pattern in `grid_sources.yaml`, `demand_page` and `demand_file` for demand) and downloads it into `cache_dir`. e-distribución's page and file downloaded with plain HTTP in November 2026. If a server only answers a browser, download the file by hand and pass its path.

### 3.2 The CNMC map

The CNMC's national map of access capacities ("Capacidades de generación", ArcGIS Experience `0dac803d644f41519fdd11da11ef10ae`) was checked on 2026-11-09:
- Its configuration is public, and so are its FeatureServer layers. They are queried without a token, paged 2,000 features at a time.
- Each layer gives its points in latitude and longitude; there is no zone to infer.
- The layers used are `Generacion_en_Distribucion` (6,143 nodes), `Generacion_en_Transporte` (937, Red Eléctrica's), `Demanda_en_Distribucion` (6,182), `Demanda_en_Transporte_v2` (937) and `Capacidad_Periodo` (the month: `102026` on 2026-11-24).
- The CNMC states that the map is not binding. The item states no licence.

`fetch_cnmc_capacity(layer)` reads a whole layer and caches it as `cnmc_<layer>_<YYYY-MM>.json`. Offline, the newest cached month is used. For Red Eléctrica's nodes the available capacity is the one for power-park modules (`CAP_DISPONIBLE_MPE`), which covers PV; for demand, the capacity without the CEP criteria (`CAP_DEMANDA_NOCEP`). Its CEP variants and the storage capacities (`CAP_ALM_*`) are not read.

`combine_capacity` and `load_spanish_capacity(grid_sources)` merge the sources, for generation and for demand alike:
- the distributors' own files first;
- the CNMC map's distribution nodes, for distributors without a file;
- Red Eléctrica's transmission nodes from the CNMC.

`attach_demand` then puts each demand row on its generation node: the same distributor and voltage, and the same id of the distributor's (its files) or, where there is none, the same name (the CNMC map). A demand row without a generation counterpart stays a node of its own, its generation capacity unknown. In Catalonia 532 nodes have both, 11 only generation and 8 only demand.

`grid_sources` takes a distributor code (`"R1-299"`: its generation file, and its demand file where the YAML gives the page), a file or URL (generation or demand by its header), or `"cnmc"` (the four layers). None means every distributor in the YAML, then the CNMC. A source that fails is skipped with a warning.

### 3.3 Matching capacity to OSM

`match_capacity_to_osm` pairs each capacity substation (all its voltage rows) with an OSM footprint, one to one within each distributor.

**Score:**
- distance to the footprint, from 1 at 0 m to 0 at `max_distance_m` (1 km); beyond that the pair is not a candidate;
- name similarity: no accents, no `SET`/`ST`/`SE`/`Subestació`/voltages, 1 when one name contains the other;
- the share of the file's voltages that OSM also has (0.5 when OSM has none).

The three are weighted 0.5 / 0.3 / 0.2, and the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) maximises the total. Matching within each distributor lets Red Eléctrica's 220 kV bay and e-distribución's 25 kV busbar at the same site share one footprint.

`merge_nodes`:
- moves a matched capacity row to its footprint's centroid;
- drops the OSM rows at the voltages it covers;
- keeps OSM's other voltages with unknown capacity;
- keeps an unmatched capacity row where its file puts it.

## 4. Alpicat (November 2026)

Within 15 km of Alpicat:
- 310 km of line.
- 37 nodes: 2 transmission, 13 primary and 22 secondary. 14 nodes have a published capacity.
- All 8 capacity substations matched an OSM footprint, 7 of them on their exact name. Lleida Est, from the CNMC, matched at 213 m.

| Node | kV | Available MW | Occupied MW | Source |
|---|---|---|---|---|
| Raimat (e-distribución) | 66 / 25 | 0 / 0 | 0 / 16.8 | e-distribución 2026-11-04 |
| Segrià | 110 / 25 | 0 / 0 | 0 / 39.4 | 〃 |
| Lleida | 110 / 25 | 0 / 0 | 12.0 / 0.6 | 〃 |
| Magraners | 132 / 66 / 25 | 0 / 0 / 0 | 0 / 14.6 / 27.0 | 〃 |
| Albatàrrec | 25 | 0 | 86.5 | 〃 |
| Lleida Est (Electra Redenergia) | 132 / 25 | **65.5 / 16.4** | 0 / 3.0 | CNMC 2026-09 |
| Albatàrrec, Mangraners (Red Eléctrica) | 220 | 0 | 310.6, 378.7 | CNMC 2026-09 |

Every e-distribución node around Alpicat publishes no free capacity for generation. The only capacity left within 15 km belongs to a small distributor, Electra Redenergia, at Lleida Est.

The demand side (built over the region, 2026-11-24) says the same: every e-distribución node has no firm room for new load (0 MW; occupied 20.6 MW at Lleida 25 kV, 37.4 at Segrià, 73.1 at Albatàrrec, 113.3 at Magraners 25 kV), nor have Red Eléctrica's two 220 kV nodes. Lleida Est has 73.7 MW at 132 kV and 12.6 at 25 kV (CNMC, 2026-10).

OSM maps no medium-voltage line in Alpicat. Lleida has 0.19 km/km², and all 22 secondary substations within the buffer are in the city. Every municipality around is `mv_topology_incomplete`.

## 4b. Capacity: Portugal

`load_portuguese_grid(area, crs="EPSG:3763", osm_dir=..., cache_dir=...)` builds the same `GridData` for mainland Portugal (phase F4b). The E-REDES datasets are listed under `PT` in `grid_sources.yaml`.

- **Topology.** OSM's Geofabrik extract `europe/portugal`: 408 MB, parsed once in about 6 minutes into 181,176 power features. It is much denser than Catalonia's, with 65,325 minor lines.
- **Capacity.** E-REDES's open data (Opendatasoft, CC BY 4.0), dataset `capacidade-rececao-rnd`. It covers 470 HV/MV substations, updated quarterly, with the room for generation at each MV busbar (30, 15, 10 kV) and on the HV side. Each value comes from the latest quarter, or from the yearly report (RARI) where the quarter is blank; a "-" means the substation has no such busbar.
  - The dataset has **no coordinates**, only each substation's name and municipality. `eredes_capacity_nodes` therefore places each one on the OSM substation with the most similar name within 5 km of its municipality, which needs a similarity of at least 0.75. E-REDES's own municipality polygons are used for this (`portuguese_municipalities`).
  - A substation without a match is left out and listed in `capacity_match_report.csv`.
  - Room is in MVA and is taken as MW (unit power factor).
- **Demand.** E-REDES's `carga-na-subestacao` gives, for each HV/MV substation, its natural load, installed and guaranteed (firm) transformation and the room left for load (`disponibilidade`), in winter and summer, for the last year (2025: 397 substations, all sharing the capacity's installation code). `eredes_substation_load` keeps the worse season: `demand_available_mw` is the firm room, `demand_occupied_mw` the natural load, `rating_mva` the installed transformation. It is the transformers', so it is repeated on each MV busbar of the substation and not to be added up. A medium voltage the load names (`60/30/15`) but the capacity marks "-" gets a node of its own, its generation room unknown.
- **Secondary substations.** E-REDES publishes its 72,434 MV/LV transformer stations with coordinates (`postos-transformacao-distribuicao`). `eredes_secondary_nodes` takes those within the buffer, and they replace OSM's few. No room is published for them, but what is connected is: `rating_mva` (the transformer), `utilisation` (its use as a band of the rating, `"20%-39%"`), `contracted_mw` (the load contracted below it, kVA taken as kW), `generation_mw` (connected generation) and `n_customers` (`"<20"` where E-REDES withholds the count). Around Avis, of 735 stations, all have their rating, 240 their contracted load and 5 their generation; 385 are used under 20 % and 2 above 80 %.
- The plan expected E-REDES to publish its MV lines' service areas. It does not, so assignment goes by distance as in Spain.

Around Avis (15 km, clipped from Alto Alentejo, 2026-11-24): 742 nodes, 735 of them transformer stations, and 1,828 km of lines. Three E-REDES substations are matched:

| Substation | Generation room, MV / HV (MVA) | Room for load (MVA) | Natural load (MVA) | Installed (MVA) |
|---|---|---|---|---|
| Maranhão | 4 / 6.9 | 0 | 18.0 | 20 |
| Alter do Chão | 0 / 0 | 3.9 | 6.1 | 10 |
| Ponte de Sor | 0 / 0 | 16.5 | 15.9 | 40 |

The run is described in [parcel_sources.md](parcel_sources.md) §4.

## 4c. Friuli-Venezia Giulia (Italy)

`load_fvg_grid(area, crs="EPSG:6708", osm_dir=..., cache_dir=...)` builds the
grid for the FVG pipeline (phase F9, plan §14.1). Italy publishes **no access
capacity per node**, so `available_mw` is NaN and every connection says
`grid_capacity_unknown`. What is open instead:

- **Topology.** OSM's Geofabrik extract `europe/italy/nord-est`: 598 MB,
  parsed once in about 5 minutes into 45,499 power features.
- **MV busbars.** OSM tags most primary substations (cabine primarie) with
  their 132 kV only. In Italy they are HV/MV by definition, so
  `assume_mv_kv=20` adds a 20 kV node (`osm_grid_layers(assume_mv_kv=)`).
  20 kV is e-distribuzione's usual MV. Without that node an MV plant would
  find nothing to connect to.
- **Reverse power flow**
  ([`italian_reverse_flow`](../greenshadow/grid_data.py),
  [`match_reverse_flow`](../greenshadow/grid_data.py)). e-distribuzione
  lists every HV/MV section where power flowed back up to the HV grid for at
  least 1 % and 5 % of the hours of the year: 1,729 sections in all of Italy
  for 2025, 66 in FVG.
  - **Reading the list:** `helpers/extract_reverse_flow.py` turns the PDF
    into `data/grid/it_reverse_flow_2025.csv`.
  - **Matching:** each listed substation is matched to an OSM primary
    substation by name, on Italian prefixes (`CP`, `cabina primaria`,
    `sottostazione` …).
  - **Flags:** a match gives `reverse_flow_1pct` / `reverse_flow_5pct` on
    every node of the substation. Unlisted primary substations get False;
    Terna's transmission substations get NaN, as they are not the
    distributor's.
  - **Meaning:** a reversing substation already has more generation than
    load below it.
- **Areas of influence.** The GSE's area of each primary substation
  (`CER:AREECONVENZIONALI_CP`, regional GeoServer) gives each node its
  `cp_area`.
- **The connection columns.** `node_reverse_flow_1pct`,
  `node_reverse_flow_5pct` and `node_cp_area` go with every connection to
  such a node (`grid_connection.NODE_FLAG_COLUMNS`). They reach the parcel's
  best as `best_node_*`.
- **Critical municipalities.** These ("comuni con criticità per
  collegamento", `CER:COMUNI_CRITICI`, 32 of 215) are a property of the
  parcel (`critical_municipality`), not of the node.
- **Not read:**
  - the e-distribuzione and Terna presentations of 21/04/2026, which are
    regional figures: 485 MW of hosting capacity in 2025, 65 red and 136
    orange municipalities;
  - Terna's Econnextion requests.

**Around Pradamano (15 km):**
- **Nodes:** 2,161, of which 2,134 are OSM's MV/LV transformers, 13 primary
  substations (with their assumed 20 kV) and 3 of Terna's.
- **Lines:** 1,542 km.
- **Reverse flow:** 8 of the 39 listed FVG substations are matched; the
  others are farther than 15 km. Udine Sud, Tavagnacco and Cormons reversed
  at least 1 % of the time; Manzano, Cividale, Stradalta, Palmanova and
  Reana at least 5 %.

## 4d. Crete (Greece)

`load_crete_grid(area, crs="EPSG:2100", osm_dir=..., partner_lines=...,
capacity_csv=...)` builds the grid for the Cretan pipeline (phase F10, plan
§14.2).

- **Topology.** OSM's Geofabrik extract `europe/greece`: 343 MB, parsed once
  in about 2 minutes into 23,640 power features (504 substations, 1,427
  lines in all of Greece).
- **MV busbars.** As in FVG, `assume_mv_kv=20` adds HEDNO's 20 kV to the
  HV/MV substations OSM tags with their 150 kV only.
- **The partner's transmission lines** (`Operating_Power_Network_Crete`, 13
  lines of the regional spatial plan, no voltage): those OSM lacks are added
  as `partner:<n>` HV lines (`partner_hv_lines`: less than half their length
  within 300 m of an OSM HV line).
- **HEDNO's margins for renewables.** HEDNO (ΔΕΔΔΗΕ) publishes them per
  HV/MV substation and MV line in its WebAPE viewer, loaded from the
  viewer's own JSON service. Reading that service automatically needs
  HEDNO's leave, which has not been asked yet. An export of the margins
  (CSV or XLSX with `name`, `voltage_kv`, `available_mw`, `lon`, `lat`;
  optionally `occupied_mw`, `capacity_date`) is read by
  `read_node_capacity_csv` and matched to OSM's substations like a Spanish
  distributor's file (`capacity_csv`, `--hedno-csv`). Without it
  `available_mw` is unknown.
- **Quality.** OSM's coverage per municipal unit (`osm_quality`).

**Around Tympaki (15 km):**
- **Nodes:** 4: two HV/MV substations, each with its 150 kV and its
  assumed 20 kV.
- **Lines:** 414 km, all HV; OSM has no MV line in the ten municipal units
  around (`mv_topology_incomplete` everywhere), so every MV connection is
  routed to a substation.
- **Partner lines:** 3 within 15 km, 1 of them not in OSM.

## 5. Node columns

| Column | Meaning |
|---|---|
| `node_id` | `<distributor>:<its id>@<kV>` (`R1-299:498607@25`), or `osm:<type>/<id>@<kV>` |
| `kind` | `transmission_substation`, `primary_substation`, `secondary_substation` |
| `voltage_kv`, `voltage_level` | One row per voltage; HV / MV / LV / unknown |
| `available_mw`, `occupied_mw`, `admitted_pending_mw` | Published capacity for generation; NaN where unknown |
| `demand_available_mw`, `demand_occupied_mw`, `demand_pending_mw`, `demand_reserved_node`, `demand_zero_node` | The same for demand: the room for new load (§3.1, §3.2, §4b) |
| `demand_source`, `demand_date` | Where the demand side comes from and its date |
| `rating_mva`, `utilisation`, `contracted_mw`, `generation_mw`, `n_customers` | The transformers, where published (E-REDES, §4b) |
| `reserved_node`, `zero_node`, `scc_limited`, `transmission_node` | The file's flags; `transmission_node` is the transmission node that limits it |
| `occupied_positions`, `free_positions` | Bays |
| `dso_code`, `dso_id`, `municipality_code`, `municipality` | Who and where |
| `capacity_source`, `capacity_date` | Traceability: the file or CNMC layer, and its date |
| `coord_suspect`, `utm_zone` | The zone inferred for a file's X/Y (§3.1) |
| `osm_id`, `match_distance_m`, `match_score` | The OSM substation matched (§3.3) |
| `reverse_flow_1pct`, `reverse_flow_5pct`, `cp_area` | Italy only (§4c): reverse power flow in the year, the primary substation's area |

## 6. Limitations

* **Indicative capacities.** The published capacities are neither additive nor simultaneous: connecting one generator reduces the capacity of the nodes around it. F3b assigns them in sequence (`capacity_mode="sequential"`) for that reason. They also expire monthly; the date is on every node.
* **Demand capacity in Spain and Portugal only.** Italy and Greece publish none per node. Every connection carries its node's `node_demand_available_mw` (and a parcel's best `best_node_demand_available_mw`), for a plant with its own consumption or storage; it is reported, not used to size anything.
* **Capacity in Spain and Portugal only.**
  - **Italy:** flags instead of capacity (§4c).
  - **Greece:** HEDNO's margins map (WebAPE) awaits the partner's
    permission to read it automatically (plan §14.2).
  - **Matching by name:** Portugal's capacities and Italy's reverse flow are
    placed on OSM by name, so a substation that OSM names differently, or
    does not map, is missed.
* **No CTs in the capacity files.** The capacity files list substations, not MV/LV transformers. Low-voltage connections in F3b go to OSM's secondary substations, which are rare outside cities.
* **No feeder topology.** OSM lines are not split into feeders, and lines are not snapped to substations. The `feeder` method of F3b needs both, and the MV coverage above makes it moot around Alpicat.
* **Map data:** © OpenStreetMap contributors, ODbL 1.0. The attribution is in `SOURCES.txt`.
