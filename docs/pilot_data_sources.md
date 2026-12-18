# Data sources by pilot

What each pilot reads, from whom, how it is fetched, who may fetch it, and
what has to be put in the working directory by hand. `{wd}` is the working
directory of the runs (`--wd`, `/mnt/data2/greenshadow` here). Everything not
listed in §6 is downloaded on first use and cached under `{wd}`.

How a source is fetched (column **Connection**):

| Connection | What it means |
|---|---|
| REST API | JSON over HTTPS: ArcGIS FeatureServer, Opendatasoft, ENTSO-E's API |
| WFS | OGC Web Feature Service (GeoServer), paged |
| STAC | A STAC catalogue behind a login, its files read by HTTP range requests |
| ATOM | An ATOM feed of zipped files |
| HTTP | A plain file download, or a page whose newest file is picked |
| Range requests | Cloud-optimised files read in place through GDAL's `/vsicurl/` |
| S3 / GeoParquet | Public object storage read with DuckDB or HTTPS, no account |
| WebDAV | A password-protected Nextcloud share |
| Manual | A file someone gives us, placed in `{wd}` (§6) |

How it may be used (column **Access**): *open* (no account: the licence is
given where the provider states one), *free account* (open data behind a
registration), *on request* (granted to the project), *partner* (the pilot
partner's own data).

## 1. Every pilot

| Data | Provider, dataset | Connection | Description | Access | Cached in |
|---|---|---|---|---|---|
| Grid topology | OpenStreetMap, Geofabrik extract of the region (`cataluna`, `portugal`, `italy/nord-est`, `greece`) | HTTP (`.osm.pbf`, read with pyrosm) | Substations, transformers, lines and cables, solar plants already mapped | Open, ODbL 1.0 | `{wd}/hypercadaster_ES/os_maps/` |
| Hourly weather | Copernicus ERA5-Land and ERA5 single levels | CDS API, or the ARCO Zarr store | Irradiance (global, direct), temperature, wind, cloud cover at one point | Free account: `~/.cdsapirc` | `{wd}/weather/` |
| Day-ahead prices | ENTSO-E Transparency Platform | REST API | Hourly prices of the bidding zone (`ES`, `PT`, `IT_NORD`, `GR`), for `price_mode="capture"` | Free account: token in `ENTSOE_API_KEY` (or an export, `--price-csv`) | `{wd}/prices/` |
| Wind resource | Global Wind Atlas 3 (DTU, World Bank), 250 m | HTTP, the atlas' country API (`wind.download_gwa`) | Mean wind speed and power density at 10-200 m, IEC class I-III capacity factors, Weibull A and k, air density | Open, CC BY 4.0 | `{wd}/global_wind_atlas/<ISO3>/` |
| Land cover | ESA WorldCover 2021 v200, 10 m | AWS S3, public (3 x 3 degree tiles) | Water, tree cover and built-up for the visibility | Open, CC BY 4.0 | `{wd}/worldcover/` |
| Surface beyond the area | Copernicus DEM GLO-30 | S3 (public bucket) | Ground and surface of the visibility within 20 km | Open | `{wd}/copernicus_dem/` |
| Building footprints and uses | Overture Maps (OSM and Microsoft's ML buildings) | S3 / GeoParquet (DuckDB) | Footprints with their OSM use; roofs' use outside Spain, buildings cut out of Crete's parcels, the turbines' setback | Open, ODbL | `{wd}/pt_data`, `{wd}/fvg_data`, `{wd}/crete_data`, each run's `wind/` |

## 2. Catalonia (Spain)

| Data | Provider, dataset | Connection | Description | Access | Cached in |
|---|---|---|---|---|---|
| LiDAR | ICGC, territorial LiDAR (`lidar-territorial`) | HTTP (1 km LAZ tiles from the tile index) | Classified point cloud: DSM, DTM, vegetation, roofs | Open, CC BY 4.0 | `{wd}/icgc/` |
| Orthophoto | ICGC, territorial orthophoto 25 cm, one GeoPackage per year | Range requests | Roof imagery for the obstacle detector | Open, CC BY 4.0 | `{wd}/icgc_orthophoto/` |
| Municipality, cadastre, census tracts | Spanish cadastre (INSPIRE) and INE census tracts, through `hypercadaster_ES` | ATOM / HTTP | Municipal boundary, building footprints; the municipalities that place the capacity files' X/Y | Open | `{wd}/hypercadaster_ES/` |
| Parcels | FEGA, SIGPAC recintos | ATOM | Agricultural parcels and their use | Open | `{wd}/results/Spain/{area}/rural_parcels/` |
| Declared crops | FEGA, SIGC *cultivo declarado* | ATOM | The crops declared in the CAP application, previous campaign | Open, CC BY 4.0 | `{wd}/results/Spain/{area}/rural_parcels/` |
| Protected areas | MITECO, Natura 2000 and ENP | HTTP | Flags on the parcels (`tag_preserved_areas`) | Open | `{wd}/preserved_areas/` |
| Generation capacity | e-distribución, monthly file in the CNMC's normalised format (`*_R1299_generación.csv`) | HTTP (newest file on the page) | Room for generation per substation and voltage above 1 kV | Open | `{wd}/grid_capacity/` |
| Demand capacity | e-distribución, monthly file (`*_R1299_demanda.csv`) | HTTP (newest file on the page) | Firm room for new load per substation and voltage | Open | `{wd}/grid_capacity/` |
| Generation and demand capacity, other distributors and Red Eléctrica | CNMC, national map of access capacities: `Generacion_en_Distribucion`, `Generacion_en_Transporte`, `Demanda_en_Distribucion`, `Demanda_en_Transporte_v2` | REST API (ArcGIS FeatureServer) | The same per node for every distributor without a file read, and Red Eléctrica's transmission nodes | Open; not binding, no licence stated | `{wd}/grid_capacity/cnmc_*.json` |

## 3. Alto Alentejo (Portugal)

| Data | Provider, dataset | Connection | Description | Access | Cached in |
|---|---|---|---|---|---|
| LiDAR | DGT, national survey 2024, through its data centre (CDD) | STAC | Classified LAZ, 50 cm / 2 m DSM and DTM | Free account: `DGT_CDD_USERNAME`, `DGT_CDD_PASSWORD` | `{wd}/lidar_dgt/` |
| Orthophoto | DGT CDD, `ORTOS-{year}` (25 cm from 2018) | STAC + range requests | Roof imagery | Free account (same) | `{wd}/dgt_orthophoto/` |
| Municipality / parish | DGT, CAOP 2025 | REST API (ArcGIS) | The area of a concelho or freguesia | Open | `{wd}/pt_data/` |
| Parcels and crops | IFAP iSIP, through Fields of the World (fiboa GeoParquet, HCAT crops) | HTTP (source.coop) | Declared fields and their crop | Open | `{wd}/results/Portugal/{area}/parcels/` |
| Generation capacity | E-REDES, `capacidade-rececao-rnd` | REST API (Opendatasoft) | Room for generation per HV/MV substation, MV busbars and HV side; quarterly; by name, no coordinates | Open, CC BY 4.0 | `{wd}/grid_capacity/` |
| Demand capacity | E-REDES, `carga-na-subestacao` | REST API (Opendatasoft) | Load of each HV/MV substation, winter and summer: firm room for load, natural load, installed transformation; yearly | Open, CC BY 4.0 | `{wd}/grid_capacity/` |
| MV/LV transformer stations | E-REDES, `postos-transformacao-distribuicao` | REST API (Opendatasoft) | 72,434 stations with coordinates, rating, use band, contracted load, connected generation, customers | Open, CC BY 4.0 | `{wd}/grid_capacity/` |
| Municipalities and districts | E-REDES, `municipalities-portugal` | REST API (Opendatasoft) | To place the capacity by municipality; the district is the grid's region | Open, CC BY 4.0 | `{wd}/grid_capacity/` |

## 4. Friuli-Venezia Giulia (Italy)

| Data | Provider, dataset | Connection | Description | Access | Cached in |
|---|---|---|---|---|---|
| LiDAR and DTM | Regione FVG / IRDAT, LiDAR 2017–2020 (IRDAT 11647) | WebDAV (Nextcloud share, files fetched by name) | Classified LAZ and the DTM; all of FVG but the province of Trieste | On request: `FVG_LAS_SHARE`, `FVG_LAS_PASSWORD`, `FVG_DTM_SHARE`, `FVG_DTM_PASSWORD` | `{wd}/lidar_fvg/` |
| Municipalities, tile index | Regione FVG GeoServer (`UNITA_AMM:COMUNI_FVG_2020`, `GRIGLIEGEO:*`) | WFS | The comune, the LiDAR and DTM tiles to fetch | Open | `{wd}/fvg_data/` |
| Parcels | Agenzia delle Entrate, INSPIRE cadastre | WFS | Cadastral parcels | Open | `{wd}/results/Italy/{area}/parcels/` |
| Crops | JRC, EU crop map 2022 | HTTP (raster) | The crop of each parcel, with its purity | Open | `{wd}/fvg_data/` |
| Vineyards and orchards | Regione FVG, CTRN 1:5000 (`USO_SUOLO:VIGNETI_CTRN_ED1`, `FRUTTETI_CTRN_ED1`) | WFS | Permanent crops the crop map misses | Open | `{wd}/fvg_data/` |
| Protected meadows | Regione FVG, `SITI_PROT:PRATISTABILI` (regional law 9/2005) | WFS | Parcels left out | Open | `{wd}/fvg_data/` |
| Authorised PV projects | Regione FVG, `RIS_ENERG:imp_ftv_agriftv` | WFS | Plants authorised or being authorised: cumulative load | Open | `{wd}/fvg_data/` |
| Primary substations' areas | GSE, through the regional GeoServer (`CER:AREECONVENZIONALI_CP`) | WFS | The area each HV/MV substation serves (`cp_area`) | Open | `{wd}/fvg_data/` |
| Critical municipalities | Regione FVG (`CER:COMUNI_CRITICI`) | WFS | Municipalities where connecting is critical; the 215 comuni are also the grid's region | Open | `{wd}/fvg_data/` |
| Reverse power flow | e-distribuzione, list of HV/MV sections with reverse flow (`Inversioni_di_flusso_2025`) | Manual, once: PDF → CSV in the repository (`greenshadow/data/grid/it_reverse_flow_2025.csv`) | Primary substations that fed power back up 1 % / 5 % of the hours: a generation-saturation flag, not a capacity | Open (published PDF) | in the repository |
| Generation and demand capacity per node | — | — | Not published in Italy | — | — |

## 5. Crete (Greece)

| Data | Provider, dataset | Connection | Description | Access | Cached in |
|---|---|---|---|---|---|
| Partner's GIS package | HMU, `GIS_Data_Crete_October_2026.zip` (layer list in `GISLayers_Crete_October2026.xlsx`) | Manual | Protected areas, Natura 2000, corridors, flood zones, archaeological sites, waters, roads, the regional plan's transmission lines | Partner | `{wd}/crete_files/` |
| DEM | Copernicus DEM GLO-30 | S3 (public bucket) | The terrain (the default); the heights of the weather corrections | Open | `{wd}/copernicus_dem/` |
| Contour lines | HMU, `Crete_Isolines.dwg` (every 20 m) | Manual, converted with `helpers/dwg_contours.py` | The DEM with `--contours`, GLO-30 outside them (GLO-30 alone is better: off by default) | Partner | `{wd}/crete_files/Crete_Isolines.gpkg` |
| Municipalities, municipal units | OpenStreetMap (Greek extract), admin levels 7 and 8 | HTTP (`.osm.pbf`) | The area of a run; the municipalities are the grid's region | Open, ODbL 1.0 | `{wd}/crete_data/` |
| Parcels | Hellenic Cadastre, «Γεωτεμάχια, όρια και ΚΑΕΚ» where the cadastre is in operation, data.gov.gr (one zipped shapefile per region; Crete 213 MB, 1.59 million parcels) | HTTP, found in the dataset's CKAN listing, downloaded again when a newer edition is out (`hellenic_cadastre`) | Cadastral parcels with their KAEK; 100 m cells where there are none | Open, citing «Πηγή δεδομένων: Ν.Π.Δ.Δ. ΕΛΛΗΝΙΚΟ ΚΤΗΜΑΤΟΛΟΓΙΟ»; no resale | `{wd}/greece_cadastre/` |
| Parcels (fallback) | Region of Crete map service, the same cadastre in the towns and Gavdos only (May 2024) | WFS | When data.gov.gr fails and nothing is on disk | Open | `{wd}/crete_data/` |
| Crops | JRC EU crop map 2022, CORINE Land Cover 2018 (EEA), OSM | HTTP (raster), REST API (ArcGIS), `.osm.pbf` | Arable crops, olive groves (scrub in the crop map), orchards, vineyards, greenhouses | Open | `{wd}/crete_data/` |
| HEDNO's margins for renewables | HEDNO (ΔΕΔΔΗΕ), WebAPE viewer | Manual: an export (`--hedno-csv`); the viewer's service needs HEDNO's leave | Room per HV/MV substation (optionally for demand too) | On request | anywhere (§6) |
| HMU's parcels | HMU | Manual (`--parcels-file`) | Agricultural parcels, to replace the cells | Partner, not received yet | anywhere |

## 6. Put by hand in the working directory

| Pilot | File | Where | Needed | How to get it |
|---|---|---|---|---|
| Crete | `GIS_Data_Crete_October_2026.zip` | `{wd}/crete_files/` (or `--partner-zip`) | Yes for protected areas, roads and the partner's lines; without it the run warns and goes on | From HMU |
| Crete | `Crete_Isolines.gpkg` | `{wd}/crete_files/` (or `--contours PATH`) | No: only for `--contours`; GLO-30 alone is the default | `Crete_Isolines.dwg` from HMU, converted with `helpers/dwg_contours.py --crs EPSG:2100` (its own venv) |
| Crete | HEDNO's margins, CSV or XLSX with `name`, `voltage_kv`, `available_mw`, `lon`, `lat` (optionally `occupied_mw`, `demand_available_mw`, `demand_occupied_mw`, `capacity_date`) | e.g. `{wd}/grid_capacity/hedno_margins.csv`, passed with `--hedno-csv` | No: capacity unknown otherwise | An export from HEDNO, once it gives its leave |
| Crete | HMU's parcels | anywhere, `--parcels-file` | No: cadastre and cells otherwise | From HMU |
| FVG | `Inversioni_di_flusso_<year>_FVG.pdf` | `{wd}/fvg_folder/` | Only to update the list: the 2025 CSV is in the repository | e-distribuzione's yearly list, through `helpers/extract_reverse_flow.py` |
| Alto Alentejo | LAZ tiles | `{wd}/lidar_dgt/` | Only if the CDD download is not used | DGT's CDD, collection LAZ |
| Catalonia | A distributor's capacity file | `{wd}/grid_capacity/`, passed with `--grid-source <path>` | Only if its server refuses a script | The distributor's page (CNMC normalised format, generation or demand) |
| Spain outside Catalonia | PNOA orthophoto sheets | anywhere, `local_orthophoto` | For roof imagery | CNIG download centre |

Credentials, not files:

| Variable or file | For | Pilot |
|---|---|---|
| `~/.cdsapirc` | ERA5 and ERA5-Land | All |
| `ENTSOE_API_KEY` (or `ENTSOE_TOKEN`) | Day-ahead prices; not needed with `--price-csv` | All, `price_mode="capture"` |
| `DGT_CDD_USERNAME`, `DGT_CDD_PASSWORD` | DGT's LiDAR and orthophotos | Alto Alentejo |
| `FVG_LAS_SHARE`, `FVG_LAS_PASSWORD`, `FVG_DTM_SHARE`, `FVG_DTM_PASSWORD` | IRDAT's LiDAR and DTM shares | FVG |

## 7. The grid, by region

The grid is downloaded and assembled for each pilot's **whole region**, not
municipality by municipality: Catalonia (its four provinces), Alto Alentejo
(the district of Portalegre), Friuli-Venezia Giulia (its 215 comuni) and
Crete (the island), each with 15 km around. It is kept in
`{wd}/grid_capacity/regions/<CAT|ALT|FVG|CRE>/`, and every run clips its
surroundings from it ([grid_data.md](grid_data.md) §1.1).

What each node publishes:

| Pilot | Generation | Demand | Transformers |
|---|---|---|---|
| Catalonia | Room per substation and voltage (e-distribución's file, the CNMC map for the others, Red Eléctrica's from the CNMC) | The same, from the demand files and layers | — |
| Alto Alentejo | Room per HV/MV substation, MV busbars and HV side (E-REDES) | Firm room for load per HV/MV substation (E-REDES) | MV/LV stations: rating, use band, contracted load, connected generation |
| FVG | Not published: reverse power flow 1 % / 5 % as a flag | Not published | — |
| Crete | Only from HEDNO's export | Only if the export carries it | — |
