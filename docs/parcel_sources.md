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

`agricultural_parcels(parcels)` keeps the agricultural ones: by `is_agricultural` in the schema, by SIGPAC use otherwise.

The parcel planner takes either form:
- **Identity:** `parcel_id` when present, the SIGPAC id otherwise.
- **Land use:** `uso_sigpac`, or `land_use_code`.
- **Crop:** a parcel's declared crop is, in order, the FEGA declaration (Spain), its `crop_group`, then the crop of its SIGPAC use.
- **Baseline margin:** outside SIGPAC it is the declared crop's own margin from `crops.yaml`.

## 2. Adapters

A `CropSourceAdapter` per source fills the schema.

- **`SigpacAdapter` (Spain).** SIGPAC recintos and FEGA's declared crops ([data_sources.md](data_sources.md) §3), every SIGPAC column kept. `crop_group` is the main declared crop, or the one the use stands for. The Catalan runs do not change: the Alpicat parcels give the same 7,081 scenarios, identical in every column.
- **`FiboaAdapter`.** Any fiboa GeoParquet with HCAT codes, local or over https. It is queried in place with DuckDB through the file's per-feature `bbox` column, for the area's bounding box only. The fields that intersect the area are cached under `workdir`.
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

## 5. Limitations

- The crop is the declared one; IFAP's crop code is the year's declaration, mapped through HCAT.
- `irrigated` is unknown in the Portuguese data.
- Parcel PV in Portugal waits for a terrain pipeline; the screening uses a nominal density instead of layouts and irradiation.
- Friuli-Venezia Giulia and Crete have no adapter. Their declarations (AGEA/SIAN, OPEKEPE) are not open; plan question 4.
