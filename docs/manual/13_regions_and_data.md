# 13. Regions and data

greenshadow's PV and agrivoltaic layer runs on any region whose parcels,
crops and grid it can read. Terrain is the other half: the irradiation
rasters need LiDAR or, without it, a DEM. The four pilots stand as follows
(November 2026):

| Pilot | Terrain and irradiation | Parcels and crops | Grid topology | Grid capacity | Status |
|---|---|---|---|---|---|
| Catalonia (Spain), e.g. Alpicat | ICGC LiDAR, full pipeline | SIGPAC recintos and FEGA's declared crops, `cultivo_declarado` of the previous campaign ([data_sources.md](../data_sources.md)) | OSM, Geofabrik `cataluna` | Distributors' files and the CNMC map, matched to OSM | End to end |
| Alentejo (Portugal), e.g. Avis | DGT LiDAR, full pipeline per freguesia (`pipelines/portugal.py`); the LAZ come from DGT's data centre (CDD) with the user's account (`pt_data.download_dgt_lidar`); the CDD's 25 cm orthophotos through `dgt_orthophoto`; roofs from the LiDAR, their use from Overture's buildings | IFAP's iSIP through the Fields of the World fiboa GeoParquet, HCAT crops ([parcel_sources.md](../parcel_sources.md)) | OSM, Geofabrik `portugal` | E-REDES open data: substation capacity, placed on OSM by name; MV/LV transformer stations | Parcels and grid end to end (also as a nominal-plant screening, `helpers/screen_parcels_grid.py`); LiDAR downloaded for Ervedal (2026-11-20); roofs wired, run on Ervedal's village only |
| Friuli-Venezia Giulia (Italy), e.g. Pradamano | Regional LiDAR 2017–2020 (IRDAT 11647), full pipeline; the LAZ tiles are downloaded from IRDAT's share on the region's Nextcloud (credentials in the environment) | Italian cadastre (Agenzia delle Entrate WFS); crop from the EU crop map 2022, vineyards and orchards from the regional map; protected meadows left out ([parcel_sources.md](../parcel_sources.md) §5) | OSM, Geofabrik `nord-est`, with an assumed 20 kV busbar on primary substations | None published per node: e-distribuzione's reverse power flow 2025 and the primary substations' areas, critical municipalities ([grid_data.md](../grid_data.md) §4c) | End to end (Pradamano, 2023, first run 2026-11-17); the survey's unclassified points are read as low vegetation, or the vineyards have no canopy. Roofs from the LiDAR, their use from Overture's buildings, no roof imagery. Grid rules default to Spain's |
| Crete (Greece), e.g. Tympaki | No LiDAR: a DEM, the partner's contours or the Copernicus GLO-30 (`pipelines/crete.py`) | The Hellenic Cadastre's parcels (data.gov.gr), square cells where there are none, or HMU's; Overture's buildings cut out; crop from the EU crop map, CORINE 2018 and OSM; greenhouses, archaeological sites and waters left out; the partner's protected areas reported ([parcel_sources.md](../parcel_sources.md) §6) | OSM, Geofabrik `greece`, with an assumed 20 kV busbar, plus the partner's transmission lines | HEDNO's margins only from an export: its viewer needs HEDNO's leave ([grid_data.md](../grid_data.md) §4d) | End to end on GLO-30 (the partner's contours with `--contours`). Grid rules default to Spain's |

The plan's map of data coverage by pilot is not drawn: this table carries
the same information. Every source of each pilot, how it is reached (API,
WFS, STAC, WebDAV, a file), who may use it, and the files and credentials to
put in the working directory by hand are listed in
[pilot_data_sources.md](../pilot_data_sources.md).

**The grid, by region.** The grid is downloaded and matched once for each
pilot's whole region - Catalonia, Alto Alentejo (the district of
Portalegre), Friuli-Venezia Giulia, Crete - with 15 km around, and kept in
`{wd}/grid_capacity/regions/`; each run clips its own from it. Each node
carries what its operator publishes for generation and for demand: both in
Spain (the distributors' files and the CNMC's map) and in Portugal (E-REDES's
reception capacity and the substations' firm room for load, and the
transformer stations' rating, use and contracted load); neither in Italy nor
in Greece ([grid_data.md](../grid_data.md) §1.1).

## Friuli-Venezia Giulia

The FVG pipeline (`python -m greenshadow.pipelines fvg Pradamano ...`,
[pipelines.md](../pipelines.md) §5) reads everything from open services but the
LiDAR tiles, which come from IRDAT's password-protected share.

**Parcels and crops**
([`parcel_sources.FVGAdapter`](../../greenshadow/parcel_sources.py)):
- **Parcels:** property parcels of the cadastre.
- **Crop:** the class of the EU crop map most of each parcel's pixels fall
  in. Below 60 % purity it is unknown, and the parcel takes the pessimistic
  default.
- **Vineyards and orchards:** taken from the regional technical map, since
  the crop map counts them as woodland.
- **Excluded:** natural permanent meadows protected by regional law 9/2005.
- **Information only:**
  - the share of each parcel inside a PV or agrivoltaic project authorised,
    or being authorised, by the region (`authorised_pv_share`);
  - whether its municipality is one where connecting is critical.

The projects themselves are written to `fvg_pv_projects.gpkg`, for the
cumulative-load indicators of the use case: the share of farmland committed
against the 3 % ceiling of regional law 2/2025.

**Grid**
([`grid_data.load_fvg_grid`](../../greenshadow/grid_data.py)). Italy
publishes no access capacity per node, so every connection is precomputed
with `grid_capacity_unknown`. It also carries what is published:
- whether its primary substation fed power back to the HV grid for 1 % or
  5 % of the hours of 2025 (`node_reverse_flow_*`). This is e-distribuzione's
  list, matched to OSM by name.
- the substation's area (`node_cp_area`).

**Prices:** the Italy North bidding zone (`IT_NORD`).

**Pradamano (Udine), November 2026:**

<!-- BEGIN GENERATED: fvg_pradamano -->
|  | Value |
|---|---|
| Municipality | Pradamano (ISTAT 030080, cadastral G969), 1,629 ha |
| Cadastral parcels | 4,422 on 1,404 ha |
| Crop from | eucropmap_2022 1,211, ctrn 131 |
| Agricultural parcels | 1,560 on 1,007 ha |
| By crop | maize 434, grazing 290, cereal 264, unknown 252, vineyard 129, soy 121, forage 68, stone_fruit 2 |
| Left out (protected meadows) | 54 |
| Partly inside an authorised project | 74 |
| Connection critical in the municipality | yes |
| Authorised projects within 15 km | 99 (pv_field 81, agrivoltaic 18), 773 MWp declared |
| LiDAR tiles (with the 500 m buffer) | 160, flown 2020-06-23 |
| Grid within 15 km | 2,161 nodes (13 primary substations), 1,542 km of lines |
| Reverse power flow 2025 | 8 primary substations at 1 % of the hours or more (Cividale, Cormons CP, Manzano, Palmanova, Reana CP, Stradalta, Tavagnacco, Udine Sud); 5 of them at 5 % |
<!-- END GENERATED: fvg_pradamano -->

## Crete

The Cretan pipeline (`python -m greenshadow.pipelines crete Tybakio ...`,
[pipelines.md](../pipelines.md) §5) is the first without LiDAR, and the
first whose parcels are not anyone's.

**Terrain.** A bare elevation model at 10 m stands in for both surfaces
(`pipelines/dem_terrain.py`):
- **Copernicus DEM GLO-30**, the default, from the AWS open data bucket,
  warped to the Greek Grid. Below 30 m it adds no detail; the 10 m grid only
  lets the planner lay rows on a hectare.
- **The partner's contour lines**, every 20 m, converted from their DWG
  (`helpers/dwg_contours.py`): linear interpolation on the triangulation of
  their vertices, GLO-30 outside them, only with `--contours`. They leave
  flat terraces between equal lines and wrong heights where a line is
  mislabelled, so GLO-30 alone is the default since December 2026. Being
  bare terrain, they make the Messara plain flatter than GLO-30, which
  carries the olive trees, the greenhouses and, in the towns, the
  buildings. A DEM records its source (`dem_source`); a run on the other
  one builds the terrain, the sky view factor, the hillshades and the
  irradiation again.
- **What it cannot see:** trees, buildings and greenhouses. There is no
  canopy, no crop rows, no shade from a neighbour's olive trees, and no
  roofs. The mountains' shade is kept: the DEM reaches 5 km around the area.

**Parcels and crops**
([`parcel_sources.CreteAdapter`](../../greenshadow/parcel_sources.py)):
- **Parcels:** the Hellenic Cadastre's, downloaded from data.gov.gr
  (`hellenic_cadastre`; 1.59 million parcels in Crete, the farmland
  included: Tybakio is covered whole). 100 m cells where there are none,
  and everywhere in the runs made before December 2026, when only the
  towns' parcels were open (the Region of Crete's map service, now the
  fallback). A cell is a unit of land, not a farm: its NPV is what a plant
  on that hectare would earn. Most cadastral plots are under the layouts'
  0.2 ha minimum (29 % of Tybakio's reach it, holding 77 % of the area).
- **Buildings:** Overture's footprints, OSM's and those Microsoft learnt
  from imagery, cut out of the parcels; a parcel at least half built is
  left out.
- **Crop:** the EU crop map for arable crops; CORINE Land Cover 2018 where
  the map sees scrub, which is where Crete's olive groves are; OSM's
  orchards, vineyards and meadows where it has them.
- **Excluded:** greenhouses (no system of the catalogue goes over one), and
  the partner's archaeological sites, lakes and transitional waters.
- **Information only:** the share of each cell in Natura 2000, protected
  areas and their zones, ecological corridors, flood zones and habitats,
  and its distance to the road network.

**Grid**
([`grid_data.load_crete_grid`](../../greenshadow/grid_data.py)). OSM, an
assumed 20 kV busbar on its HV/MV substations, and the partner's
transmission lines OSM lacks. HEDNO's margins for renewables enter only as
an export (`--hedno-csv`); without it every connection is precomputed with
`grid_capacity_unknown`.

**Prices:** the Greek bidding zone (`GR`).

**Tympaki municipal unit (Heraklion), November 2026:**

<!-- BEGIN GENERATED: crete_tybakio -->
|  | Value |
|---|---|
| Area | Tympaki municipal unit (Δημοτική Ενότητα Τυμπακίου), 15,613 ha |
| Parcels | 64,735 the cadastre's, 1 cells of 100 m |
| Crop from | corine_2018 47,218, none 10,296, osm 4,289, osm_greenhouse 1,533, eucropmap_2022 985, osm_farmland 326, osm_orchard_assumed_olive 84, osm_meadow 5 |
| Agricultural parcels | 48,528 on 9,356 ha |
| By crop | olive 30,321, unknown 16,147, cereal 861, vineyard 797, grazing 341, forage 43, grain_legumes 18 |
| Left out | archaeological sites 4,880, buildings 1,852, greenhouse 1,533, transitional waters 1 |
| Mostly in Natura 2000 / flood zones | 3,570 / 4,173 |
| Buildings (Overture) | 14,636 (OpenStreetMap 8,893, Microsoft 5,743); cut out of 11,550 parcels (437 ha) |
| DEM | 10 m, 2,200 × 3,786 cells (the area and 5 km around); the partner's contours on 0% of the cells, GLO-30 the rest |
| Grid within 15 km | 4 nodes (2 substations), 7 lines on 414 km, 1 of them the partner's |
| Parcels laid out | 14,411, 14,277 with a positive NPV (pv_field 14,246, agrivoltaic 31) |
| Their best | 7,068 MWp, 10,482 GWh/year |
<!-- END GENERATED: crete_tybakio -->

**Reading the result.** The run of 2026-12-18 lays out the cadastre's
parcels (data.gov.gr). PV fields are the best system on almost every
parcel: on olive groves, whose margin is low, they out-earn every
agrivoltaic system. Keeping the farm changes that: with the crop's
production at 60 % or more, 5,020 parcels still have a feasible system,
3,488 of them with a positive NPV (579 MWp).

- **Small plots:** 46,880 of the 64,734 plots are under the layouts'
  0.2 ha minimum (3,654 ha) and get no scenario, and every plot keeps its
  own setbacks. The parcels laid out cover 6,198 ha, against 9,614 ha of
  100 m cells in the run before, and give 10,482 GWh/year against 17,230.
  These are plots as they are owned; neighbours building together would
  lay out more.
- **Grid:** Greece publishes no capacity per node, so nothing limits what
  connects. Along the roads, the parcels' best share one tree of lines to
  the 20 kV busbar at Tympaki: 13,779 plants, 5.3 GW, up to 533 circuits on
  the last stretch. That is the size of the demand, not a feasible grid.
- **Earlier runs:** on 100 m cells and the partner's contours (November
  2026) the median fixed south-facing yield was 1,652 kWh/kWp on flat
  cells and 1,480 on slopes over 20°, and cutting the buildings out took
  7 % of the peak power. The Heraklion municipal unit, whose town has had
  cadastral parcels since November, changed little with data.gov.gr's:
  8,631 parcels with a positive NPV and 9,751 GWh/year (9,759 before).

## Adding a region

All the region-specific pieces come in through a few interfaces:

1. **Parcels.** Write a `CropSourceAdapter`
   ([`parcel_sources.CropSourceAdapter`](../../greenshadow/parcel_sources.py))
   that fills the common schema (`PARCEL_COLUMNS`, aligned with fiboa). A
   fiboa GeoParquet with HCAT codes needs only
   [`parcel_sources.FiboaAdapter`](../../greenshadow/parcel_sources.py).
   Where no declaration is open, the EU crop map gives a crop with its
   purity
   ([`parcel_sources.eucropmap_crops`](../../greenshadow/parcel_sources.py)).
   Mark the parcels that may not be built on with `pv_excluded`.
2. **Crops.** Map the region's crop codes to the crop catalogue. HCAT is
   mapped by longest prefix (`crop_mappings/hcat.csv`), Spain's FEGA products
   by `crop_mappings/es_fega_producto.csv`. Give `crops.yaml` the region's
   calendars and margins where they differ.
3. **Grid.** Add the operator's capacity source to `grid_sources.yaml` and a
   reader in `grid_data`, and the country's connection rules under `grid` in
   the PV catalogue.
4. **Terrain.** Add a pipeline subclass for the region's LiDAR or DEM
   ([pipelines.md](../pipelines.md)). A classified point cloud goes through
   [`lidar_terrain.build_lidar_terrain`](../../greenshadow/pipelines/lidar_terrain.py),
   as in Catalonia and FVG.
