# 13. Regions and data

greenshadow's PV and agrivoltaic layer runs on any region whose parcels,
crops and grid it can read. Terrain is the other half: the irradiation
rasters need LiDAR or a DEM pipeline. The four pilots stand as follows
(November 2026):

| Pilot | Terrain and irradiation | Parcels and crops | Grid topology | Grid capacity | Status |
|---|---|---|---|---|---|
| Catalonia (Spain), e.g. Alpicat | ICGC LiDAR, full pipeline | SIGPAC recintos and FEGA's declared crops, `cultivo_declarado` of the previous campaign ([data_sources.md](../data_sources.md)) | OSM, Geofabrik `cataluna` | Distributors' files and the CNMC map, matched to OSM | End to end |
| Alentejo (Portugal), e.g. Avis | Deferred: DGT LiDAR or a DEM pipeline | IFAP's iSIP through the Fields of the World fiboa GeoParquet, HCAT crops ([parcel_sources.md](../parcel_sources.md)) | OSM, Geofabrik `portugal` | E-REDES open data: substation capacity, placed on OSM by name; MV/LV transformer stations | Parcels and grid only: nominal-plant screening (`helpers/screen_parcels_grid.py`) |
| Friuli-Venezia Giulia (Italy) | Deferred | No adapter: declarations (AGEA/SIAN) not open | OSM, Geofabrik `nord-est` listed | Waiting for partner data (GSE primary substations, Terna) | Not started; grid rules default to Spain's |
| Crete (Greece) | Deferred | No adapter: declarations (OPEKEPE) not open | OSM, Geofabrik `greece` listed | Nothing open (HEDNO) | Not started; grid rules default to Spain's |

The plan's map of data coverage by pilot is not drawn: this table carries
the same information.

## Adding a region

All the region-specific pieces come in through a few interfaces:

1. **Parcels.** Write a `CropSourceAdapter`
   ([`parcel_sources.CropSourceAdapter`](../../greenshadow/parcel_sources.py))
   that fills the common schema (`PARCEL_COLUMNS`, aligned with fiboa). A
   fiboa GeoParquet with HCAT codes needs only
   [`parcel_sources.FiboaAdapter`](../../greenshadow/parcel_sources.py).
2. **Crops.** Map the region's crop codes to the crop catalogue. HCAT is
   mapped by longest prefix (`crop_mappings/hcat.csv`), Spain's FEGA products
   by `crop_mappings/es_fega_producto.csv`. Give `crops.yaml` the region's
   calendars and margins where they differ.
3. **Grid.** Add the operator's capacity source to `grid_sources.yaml` and a
   reader in `grid_data`, and the country's connection rules under `grid` in
   the PV catalogue.
4. **Terrain.** Add a pipeline subclass for the region's LiDAR or DEM
   ([pipelines.md](../pipelines.md)).
