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
python helpers/screen_parcels_grid.py Avis --out /mnt/data/greenshadow/Avis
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

## 6. Limitations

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
- Crete has no adapter: its declarations (OPEKEPE) are not open, and HMU has
  not sent its parcels (plan §14.2).
