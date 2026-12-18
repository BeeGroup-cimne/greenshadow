# Parcels from any region

`greenshadow.parcel_sources` reads agricultural parcels into one schema, so that the crop model ([crop_light.md](crop_light.md)) and the parcel planner ([parcel_pv.md](parcel_pv.md)) do not depend on SIGPAC. It is phase F4b of the [plan](pv_systems_costs_agrivoltaics_plan.md) (§7.7).

## 1. The schema

`PARCEL_COLUMNS`, aligned with [fiboa](https://fiboa.org):

| Column | Meaning |
|---|---|
| `parcel_id`, `year`, `geometry` | The parcel, the edition it comes from |
| `land_use_code`, `land_use_source` | The source's own code and its system (`"sigpac"`, `"fiboa:pt"` ...) |
| `hcat_code` | The crop in HCAT (Hierarchical Crop and Agriculture Taxonomy, EuroCrops), where the source gives it |
| `crop_group`, `crop_source` | The crop of the crop catalogue the parcel grows, and where that came from (`declaration`, `land_use`) |
| `is_agricultural`, `is_permanent_crop`, `irrigated` | What the planners filter and flag on |
| `pv_excluded`, `exclusion_reason` | Optional: the parcel may not be built on (a protected meadow in FVG) |

`agricultural_parcels(parcels)` keeps the agricultural ones: by `is_agricultural` in the schema, by SIGPAC use otherwise. It drops those marked `pv_excluded`.

The parcel planner takes either form:
- **Identity:** `parcel_id` when present, the SIGPAC id otherwise.
- **Land use:** `uso_sigpac`, or `land_use_code`.
- **Crop:** a parcel's declared crop is, in order, the FEGA declaration (Spain), its `crop_group`, then the crop of its SIGPAC use.
- **Baseline margin:** outside SIGPAC it is the declared crop's own margin from `crops.yaml`.

## 2. Adapters

A `CropSourceAdapter` per source fills the schema.

- **`SigpacAdapter` (Spain).** SIGPAC recintos and FEGA's declared crops ([data_sources.md](data_sources.md) §3), every SIGPAC column kept. `crop_group` is the main declared crop, or the one the use stands for. The Catalan runs do not change: the Alpicat parcels give the same 7,081 scenarios, identical in every column.
- **`FiboaAdapter`.** Any fiboa GeoParquet with HCAT codes, local or over https. It is queried in place with DuckDB through the file's per-feature `bbox` column, for the area's bounding box only. The fields that intersect the area are cached under `workdir`.
- **`FVGAdapter` (Friuli-Venezia Giulia, F9).** The Italian cadastral parcels, a crop from the EU crop map, and the region's own layers (§5).
- **`PortugalAdapter`.** IFAP's parcel identification (iSIP, every declared field with its crop), editions 2017–2023 and 2025, as Fields of the World mirror it on source.coop (`ftw/harmonized-field-data/pt`, one 1.3 GB GeoParquet per year). Avis reads in about 11 s. Before 2025 a fifth to a third of the fields carry no crop code, so use the latest edition. Attribute the data to IFAP.

## 3. HCAT to the crop catalogue

[`crop_mappings/hcat.csv`](../greenshadow/data/crop_mappings/hcat.csv) maps HCAT codes by their **longest matching prefix** (`hcat_crop`), so one row covers a whole branch and a more specific one overrides it:

- cereals → cereal; grain maize, millet and sorghum → maize; dry pulses → grain legumes; beans → soy;
- fodder and temporary grass → forage; permanent pasture → grazing;
- vegetables, potatoes and cucurbits → vegetables; strawberries → berries;
- orchards → stone fruit, except apples, pears and quinces → apple and pear;
- nuts → almond; olives → olive; vineyards → vineyard;
- **oak → grazing**: the montado, pasture grazed under cork and holm oak;
- citrus, nurseries and other permanent crops: agricultural, no profile yet;
- fallow: agricultural, no crop this year;
- shrubland and every other tree: not agricultural.

The same table serves any fiboa or EuroCrops country.

## 4. Running a Portuguese municipality

Portugal has no terrain pipeline yet: the DGT LiDAR, or a DEM pipeline for regions without one, is deferred. Its parcels cannot be laid out on irradiation rasters. Their parcel and grid half runs end to end in the meantime:

```
python helpers/screen_parcels_grid.py Avis --out /mnt/data2/greenshadow/results/Portugal/Avis
```

It runs four steps:
1. reads the municipality's fields (`PortugalAdapter`) and keeps the agricultural ones;
2. builds the grid around it (`grid_data.load_portuguese_grid`, [grid_data.md](grid_data.md) §4);
3. screens every parcel's nominal plant ([grid_connection.md](grid_connection.md) §8);
4. writes `grid/`, `screening.gpkg` (layers `parcels`, `connection_lines`, `connection_demand`) and `screening_summary.txt`.

**Avis (2025 fields, November 2026 grid):**
- **Fields:** 11,611 declared, 11,146 agricultural. By crop: grazing 8,000 (pasture and montado), olive 1,652, no profile 1,000, grain legumes 119, vineyard 111, cereal 75 ...
- **Screened:** the 8,321 parcels of at least 2,000 m², at 1 MWp/ha. Each plant is capped at the largest medium-voltage plant, which affects 1,500 parcels. All 8,321 connect at medium or low voltage.
- **Grid:** 745 nodes, including E-REDES's 738 transformer stations within 15 km, and 1,827 km of lines. Three E-REDES substations are matched to OSM.
  - Maranhão (in Avis) publishes the only room: 4 MVA at 30 kV.
  - Alter do Chão's 30 kV busbar publishes 0.
- **Sequential:** claiming capacity in turn, 32 MW connect: Maranhão's 4 and what goes to the transformer stations at low voltage.
- **Ceiling:** with every parcel built, Maranhão would be asked 22 GW and Alter do Chão 0.5 GW. That is a ceiling, not a forecast. It says that all of Avis's medium-voltage demand converges on one substation with 4 MVA of room.

## 5. Friuli-Venezia Giulia

`FVGAdapter().load(area, year, workdir, crs, cadastral_code=...)` builds the
parcels of a municipality from four open sources. The FVG pipeline calls it
([pipelines.md](pipelines.md) §5).

**Parcels: the Italian cadastre**
([`italian_cadastral_parcels`](../greenshadow/parcel_sources.py)).
- **Source:** the Agenzia delle Entrate's INSPIRE WFS (`CP:CadastralParcel`,
  CC BY 4.0). It serves GML 3.2 in RDN2008 (EPSG:6706), latitude first, and
  is read in tiles of 0.01°.
- **The service's quirks:**
  - it refuses boxes with more than six decimals;
  - it refuses a few whole boxes ("Richiesta non valida"), so a refused box
    is split into quarters, down to three levels;
  - it times out now and then, so requests are retried.
- **Identity:** `parcel_id` is `IT-` plus the national cadastral reference,
  e.g. `G969A0009A0.1`. That is the municipality's Belfiore code, the
  section, the sheet (`sheet`, `0009`), annex and development, then the
  parcel.
- **Left out:** the roads and waters (`STRADA…`, `ACQUA…`), which overlap the
  parcels.
- **Property, not fields:** these are property parcels, so one may hold
  several crops.

**Crop: the EU crop map**
([`eucropmap_crops`](../greenshadow/parcel_sources.py)).
- **Why a map:** the declarations (AGEA/SIAN; "Superfici ammissibili" in
  Eagle FVG) have no open download.
- **Source:** the JRC's EUCROPMAP 2022 (10 m, EPSG:3035, CC BY 4.0). It is
  read window by window from the EU-wide GeoTIFF over HTTP, and cached as
  `eucropmap_2022.tif`.
- **Per parcel:** the class most of its pixels fall in, with that share as
  `crop_purity`. A parcel smaller than a pixel takes the pixel under it.
- **Below 0.6 purity** the crop is unknown, and the parcel takes the
  pessimistic default profile (plan §7.7).
- **Mapping to the catalogue**
  ([`crop_mappings/eucropmap.csv`](../greenshadow/data/crop_mappings/eucropmap.csv)):
  wheat, barley, rye, oats and triticale → cereal; maize → maize; soya →
  soy; pulses → grain legumes; fodder → forage; grassland → grazing; root
  crops → vegetables.
- **No profile:** sunflower and rice.
- **Not agricultural:** class 300, "woodland and shrubland (incl. permanent
  crops)", and the artificial, bare, water and wetland classes.

**Region overrides** (`fvg_data`, the region's GeoServer).
- **Permanent crops:** a parcel at least half under a vineyard or orchard of
  the regional technical map (CTRN 1:5000, first edition, flown 1997–2003)
  takes that crop (`crop_source = "ctrn"`). The crop map lumps permanent
  crops in with woodland.
- **Protected meadows:** a parcel at least half on a natural permanent
  meadow of regional law 9/2005 (`SITI_PROT:PRATISTABILI`) is `pv_excluded`
  (`exclusion_reason = "prato_stabile"`). The law forbids ploughing them.
- **Planned projects:** `authorised_pv_share` is the share of the parcel
  inside a PV or agrivoltaic plant authorised, or being authorised, under
  the regional energy authorisation (AUE, `RIS_ENERG:imp_ftv_agriftv`). It
  is information for cumulative indicators, not an exclusion.
- **Connection context:** `critical_municipality` (`CER:COMUNI_CRITICI`,
  "comuni con criticità per collegamento") and `cp_area` (the primary
  substation's area of influence) also travel with the parcel into
  `parcel_pv_best`.

**Pradamano, Udine (November 2026):**
- **Parcels:** 4,422 cadastral parcels on 1,404 ha of the municipality's
  1,629 ha. They read in 25 s, or about 4 minutes when the service is slow.
- **Crops:** 1,211 take their crop from the crop map and 131 from the CTRN
  (129 vineyards, 2 orchards).
- **Agricultural:** 1,560 parcels on 1,007 ha. By crop: maize 434, grazing
  290, cereal 264, unknown 252, vineyard 129, soy 121, forage 68.
- **Excluded:** 54 parcels on protected meadows.
- **Planned projects:** 74 parcels lie partly inside one.

## 6. Crete

`CreteAdapter().load(area, year, workdir, crs, partner_zip=..., osm_dir=...)`
builds the parcels of a Cretan area. The Cretan pipeline calls it
([pipelines.md](pipelines.md) §5).

**Parcels: the cadastre's where it runs, square cells over the rest, or
HMU's.**
- **The cadastre's parcels** ([`hellenic_cadastre`](../greenshadow/hellenic_cadastre.py)):
  the Hellenic Cadastre's parcels where the cadastre is in operation
  («Γεωτεμάχια, όρια και ΚΑΕΚ των περιοχών του λειτουργούντος
  Κτηματολογίου»), published on data.gov.gr as one zipped shapefile per
  region (EPSG:2100; `KAEK` and the date of each parcel's last update).
  - **Download:** automatic. `download_region` finds the region's file in
    the dataset's listing (data.gov.gr's CKAN API) and keeps it as
    `{wd}/greece_cadastre/periferia_<region>.zip` (Crete, `kritis`: 213 MB),
    with the edition in `periferia_<region>.json`. The listing is asked
    again after 7 days, and a newer edition is downloaded again; offline,
    the file on disk is used. The 13 regions are in `REGIONS`; the Crete
    pipeline takes `cadastre_region="kritis"`.
  - **Read:** in place, by the area's bounding box (`cadastre_parcels`,
    about 12 s for a municipal unit).
  - **Coverage:** the edition of 14 December 2026 has 1,592,168 parcels in
    Crete, the farmland included. Tybakio's municipal unit is covered
    whole (64,648 parcels on 156.1 of its 156.2 km², median 1,088 m²);
    Heraklion's municipality has 49,750. 29 % of Tybakio's parcels reach
    the layouts' 0.2 ha minimum, holding 77 % of the area; the smaller
    ones get no scenario.
  - **`parcel_id`:** `KAEK-<kaek>`, the 12-digit cadastral code; a parcel
    in pieces keeps one id per piece.
  - **Terms:** free to reproduce citing «Πηγή δεδομένων: Ν.Π.Δ.Δ.
    ΕΛΛΗΝΙΚΟ ΚΤΗΜΑΤΟΛΟΓΙΟ»; not to be altered or resold
    (https://www.ktimatologio.gr/oroi-xrisis).
  - **Fallback:** when the download fails and nothing is on disk, the
    Region of Crete's WFS ([`crete_data.crete_cadastre`](../greenshadow/crete_data.py),
    `gisvec:tsp_pol_kaek_geotemachia_202405`, May 2024): 158,842 parcels,
    the towns and Gavdos only (378 km² of the island's 8,300), cached as
    `crete_data/crete_cadastre_<layer>.parquet`. The cadastre's own INSPIRE
    services (`gis.ktimanet.gr/inspire/...`) answered 404 in November 2026.
    OPEKEPE's LPIS stays view-only.
- **The cells** ([`grid_cells`](../greenshadow/parcel_sources.py)), over the
  rest of the area: 100 m squares aligned to multiples of 100 m in the
  Greek Grid (EPSG:2100), clipped to the area; slivers under 0.2 ha are
  dropped. `parcel_id` is `CRE-<column>_<row>` from the lower-left corner,
  in hundreds of metres.
- **HMU's parcels** replace both when given as a file (`parcels_path`, any
  polygons; `parcel_id` kept if present). `parcel_source` says which
  (`hellenic_cadastre`, `grid_100m` or the file's name); `cadastre=False`
  (`--no-cadastre`) makes cells everywhere.

**Buildings: Overture's footprints, cut out of the parcels.**
- **Source** ([`crete_data.overture_buildings`](../greenshadow/crete_data.py)):
  the buildings theme of Overture Maps, read in place from its public S3
  bucket with DuckDB by bounding box (the latest release unless
  `overture_release` names one), cached per release and area. It merges
  OSM's footprints with those Microsoft learnt from Bing imagery, without
  duplicates. Over Tybakio: 32,369 buildings, 14,988 from OSM (3,396 of them
  greenhouses) and 17,381 from Microsoft, in a minute. Licences: ODbL (OSM),
  CDLA Permissive 2.0 (Microsoft).
- **Columns:** `building_id`, `source`, `class` (OSM's tag: `greenhouse`,
  `house` ...), `height`, `num_floors`, `roof_shape` (rarely filled in
  Crete) and `release`; written with the run as `parcels/buildings.parquet`.
- **On the parcels:** `building_share`, the share of each parcel under
  them. A parcel at least half built is excluded (`exclusion_reason`
  `"buildings"`); from the rest the footprints are cut out, so the layouts
  keep their setback from them and the parcel's area, the 40 % rule's
  included, is the open ground. `buildings=False` (`--no-buildings`) skips
  them.
- **Why Overture, not the Region's:** the Region publishes only its own
  buildings and a few Copernicus emergency maps; the cadastre has no open
  building layer.

**Heraklion municipal unit** (`crete Heraklion --admin-level 8`, 2023), with
the cadastre's parcels from the Region's WFS (before data.gov.gr's):
- **Parcels:** 48,616 of the cadastre's on 6,147 ha (median 273 m²) and
  4,723 cells on the hills around; they follow the field boundaries on the
  orthophoto.
- **Buildings:** 37,970 (OSM 22,608, Microsoft 15,362); 16,912 parcels left
  out as mostly built, 3,825 on archaeological sites (Knossos).
- **Agricultural:** 16,313 parcels on 7,141 ha, 12,474 of them the
  cadastre's; olive 7,661, vineyard 3,188, unknown 5,382.
- **Laid out:** 8,825 (most cadastral plots are under the layouts' 0.2 ha
  minimum), 8,618 with a positive NPV, 4,849 of them cadastral: 6,851 MWp,
  9,759 GWh/year; 4,849 keep 60 % of the crop. On GLO-30 and the corrected
  weather (2026-12-17); on the partner's contours it was 8,573 with a
  positive NPV, 7,033 MWp and 10,082 GWh/year.

**Crop: three sources, finest last.**
1. **The EU crop map** (`eucropmap_crops`, §5): the arable crops at 10 m.
2. **CORINE Land Cover 2018** ([`corine_crops`](../greenshadow/parcel_sources.py)),
   where the map sees no farming or no crop. The map puts olive groves in
   its class 300 with the scrub; CORINE has them (223).
   - **Source:** the EEA's public map service, the vector layer queried by
     box (`corine_land_cover`), cached as `corine_2018.parquet`. Its minimum
     mapping unit is 25 ha.
   - **Per parcel:** the class covering most of it (`corine_code`,
     `corine_share`); below 0.6 the crop is unknown.
   - **Mapping** ([`crop_mappings/corine.csv`](../greenshadow/data/crop_mappings/corine.csv)):
     223 olive groves → olive, 221 vineyards → vineyard, 231 pastures →
     grazing. Arable land (211, 212), fruit trees (222, mostly citrus in
     Crete), the mixed classes (241–243) and agro-forestry (244) are
     agricultural with no crop.
3. **OSM** (`crete_data.crete_landuse`), where most of a parcel lies in one
   of its polygons:
   - orchards by their `trees` tag (`OSM_ORCHARD_TREES`): olive, almond,
     apple and pear, stone fruit; an orchard without the tag is taken for
     an olive grove (`crop_source = "osm_orchard_assumed_olive"`), as most
     of Crete's are;
   - vineyards → vineyard; meadows → grazing; farmland → agricultural, the
     crop as the map says.

**Greenhouses** (OSM `landuse=greenhouse_horticulture` and
`building=greenhouse`): `pv_excluded`, `exclusion_reason = "greenhouse"`.
No system of the catalogue goes over a greenhouse. `greenhouse_share` is
kept.

**The partner's layers** (`GIS_Data_Crete_October_2026.zip`, read in place
by `crete_data.partner_layer`):
- **Excluding** (`CRETE_EXCLUDING_LAYERS`), at half the parcel or more:
  archaeological sites, lakes and transitional waters.
- **Reported** as `<layer>_share` (`CRETE_FLAG_LAYERS`), since permits weigh
  them case by case: Natura 2000, protected areas, designated areas and
  their zones, peripheral zones, ecological corridors, flood zones, bird
  habitats and critical bird habitats, habitat types, species habitats.
- **`distance_to_road_m`:** from the parcel to the partner's road network.

**Tympaki municipal unit, Heraklion (2026-12-18, the cadastre of
data.gov.gr):**
- **Parcels:** 64,734 of the cadastre's and one 100 m cell where it has
  none; 48,527 agricultural (9,356 ha).
- **Crops:** CORINE gives 47,217 parcels, OSM 4,289 (and 1,533
  greenhouses), the crop map 985. Among the agricultural parcels: olive
  30,321, unknown 16,146, cereal 861, vineyard 797, grazing 341.
- **Excluded:** 4,880 parcels on archaeological sites (Phaistos and its
  surroundings), 1,852 mostly built, 1,533 under greenhouses.
- **Flags:** 3,570 parcels are mostly in Natura 2000, 4,173 in flood zones.
- **Planned** on GLO-30 and ERA5-Land 2023 with the corrections of
  [pv_losses.md](pv_losses.md) §2.1: 102,263 scenarios over 14,411 parcels
  (46,880 plots are under the 0.2 ha minimum); 14,277 with a positive NPV,
  7,068 MWp and 10,482 GWh/year; the best is a PV field on 14,246 and
  agrivoltaics on 31 (manual chapter 13).
- **Before** (2026-12-17, 100 m cells, 15,842 of them): 10,013 cells with
  a positive NPV, 11,763 MWp and 17,230 GWh/year on 9,614 ha laid out,
  against 6,198 ha now. On the partner's contours (November 2026) the
  cells gave 17,344 GWh/year.

**Heraklion municipal unit, with data.gov.gr's cadastre (2026-12-18):**
49,171 of the cadastre's parcels and 4,605 cells on the hills it does not
cover; 8,836 laid out, 8,631 with a positive NPV, 4,921 of them cadastral:
6,846 MWp, 9,751 GWh/year; 4,864 keep 60 % of the crop. Little changes
from the Region's WFS: the town was covered by both.

## 7. Limitations

- The crop is the declared one in Spain and Portugal. IFAP's crop code is the
  year's declaration, mapped through HCAT.
- `irrigated` is unknown in the Portuguese and FVG data.
- Parcel PV in Portugal needs the DGT LiDAR: the Portuguese pipeline (`python -m greenshadow.pipelines portugal`, [pipelines.md](pipelines.md) §5) lays out and values the IFAP fields of a freguesia once its LAZ are on disk. Without them, the screening above uses a nominal density instead of layouts and irradiation.
- **In FVG the crop is a classification, not a declaration.**
  - It is from 2022, and its accuracy varies by crop.
  - Vineyards and orchards come from a survey 25 years old.
  - A cadastral parcel is not a field.

  Reading the declared crops needs APEFVG to give access to AGEA/SIAN or to
  Eagle FVG's layer.
- **In Crete the parcels are cells and the crop a land cover.** CORINE's
  25 ha unit blurs mixed land, and OSM maps a small part of the olive
  groves (20,500 ha of orchards on the island). The declarations (OPEKEPE)
  are not open; HMU's parcels and crops would replace both (plan §14.2).
