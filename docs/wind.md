# Wind: the Global Wind Atlas and a reference turbine

[`greenshadow/wind.py`](../greenshadow/wind.py) adds wind beside the PV in every pilot: the Global Wind Atlas' indicators on every parcel, and the catalogue's reference turbine placed over the area and valued like a PV scenario. The pipelines run it as their wind stage ([pipelines.md](pipelines.md) §2). It is reported apart from the PV and never enters a parcel's choice.

## 1. The Global Wind Atlas

The Global Wind Atlas 3 (DTU and the World Bank; 250 m; CC BY 4.0) is downloaded per country (`ES`, `PT`, `IT`, `GR`) once into `{wd}/global_wind_atlas/<ISO3>/` (`download_gwa`, the atlas' country API) and cut to each run's area into `wind/gwa_<column>.tif` (`clip_gwa`):

| Column | GWA layer | Heights |
|---|---|---|
| `wind_speed_{h}m` | Mean wind speed, m/s | 10, 50, 100, 150, 200 m |
| `power_density_{h}m` | Mean power density, W/m² | 50, 100, 150, 200 m |
| `cf_iec1`, `cf_iec2`, `cf_iec3` | Capacity factor of a generic IEC class I, II, III turbine (gross) | the atlas' hub |
| `weibull_a_{h}m`, `weibull_k_{h}m` | Weibull scale and shape | 100, 150 m |
| `air_density_100m` | Air density, kg/m³ | 100 m |

The atlas' Weibull layers come without a CRS; they share the others' grid (EPSG:4326). Its ruggedness index is not served by the API. Every parcel gets every column at its representative point (`sample_gwa`).

## 2. The reference turbine

The catalogue's `wind` section ([`pv_catalogue_2026.yaml`](../greenshadow/data/pv_catalogue_2026.yaml), `Turbine.from_catalogue`):

| Key | Central (low-high) | |
|---|---|---|
| `rated_kw`, `rotor_m`, `hub_m` | 5,600 kW, 160 m, 120 m (tip 200 m) | A current onshore 5-6 MW class |
| `capex_eur_kw` | 1,350 (1,100-1,650) EUR/kW | |
| `opex_eur_kw_year` | 45 (35-60) EUR/kW/year | |
| `lifetime_years`, `degradation_per_year` | 25 years, 0.2 %/year | |
| `losses` | 15 % (10-20 %) | Wakes, availability, electrical, off the atlas' gross CF |
| `setback_buildings_m` | 500 m (300-1,000) | From every building of 30 m² or more (`min_building_area_m2`) |
| `spacing_rotors` | 4 rotors (640 m) | Between turbines |
| `max_slope_deg`, `min_capacity_factor` | 15°, 0.20 (gross) | Where a turbine may stand |
| `iec1_min_speed`, `iec2_min_speed` | 8.5, 7.5 m/s | The class by the mean speed at 100 m (IEC 61400-1) |

## 3. Siting

`wind_scenarios` places turbines over the area, not parcel by parcel - a turbine's spacing spans many parcels:
1. **Eligible land** (`eligible_land`): the parcels not excluded for archaeological sites, waters, greenhouses or buildings, less 500 m around every building (Overture's footprints, kept in `wind/`).
2. **Candidates**: a 50 m grid of points over it, on slopes up to 15° (the DEM's), with a gross capacity factor of at least 0.20.
3. **Greedy, best first** (`place_turbines`): the candidates by capacity factor, each taken when no turbine stands within 640 m.

A parcel holds the turbines that fall in it.

## 4. Energy and value

`value_turbines`:
- **Class and capacity factor:** the IEC class by the mean speed at 100 m, and the atlas' gross capacity factor for it (`iec_class`, `capacity_factor`); `wind_speed_hub`, the mean speed at the hub, linear between the atlas' heights.
- **Energy:** `rated_kw × capacity_factor × 8,760 h × (1 − losses)`.
- **Value:** `parcel_pv.project_cashflows` over the turbine's lifetime and degradation, at `wind_price_eur_mwh` (`PipelineConfig`; by default the PV's fixed price - 40 EUR/MWh in Spain is solar's capture, and wind captures more: set it). `capex_eur`, `opex_eur_year`, `npv_eur`, `irr`, `lcoe_eur_mwh`, and their `_low` / `_high` ends from the cost ranges.

## 5. Outputs

`wind.gpkg`:
- `wind_turbines`: one point per turbine - `turbine_id`, the parcel it stands in, the GWA columns, the value columns, and its visibility at 50-200 m within 1-20 km ([visibility.md](visibility.md)).
- `wind_parcels`: every parcel with the GWA columns and its turbines' totals (`n_turbines`, `turbine_mw`, `energy_mwh`, `npv_eur`).

`wind/gwa_*.tif`: the atlas cut to the area. The QGIS project has a **Wind** group: the turbines with their capacity factor, the parcels by mean speed at 100 m, and the atlas' speed, power density and class II capacity factor.

## 6. Tybakio (December 2026)

The Messara is not windy: a median 4.1 m/s at 100 m over the parcels (2.7-11.1). 48 turbines fit on the windy edges and ridges with a gross capacity factor of 0.20 or more: 269 MW, 664 GWh/year, median CF 0.33 (27 class III, 7 II, 14 I). Their median LCOE is 62.5 EUR/MWh; 23 come under 60. At the PV's 40 EUR/MWh none pays.

## 7. Limitations

- **The atlas' capacity factors are generic** IEC-class turbines at its own hub, not the reference turbine's power curve at 120 m.
- **No wind direction:** the spacing is a circle of 4 rotors; a real layout spaces more along the prevailing wind.
- **No wakes beyond the flat 15 %**, no noise, shadow flicker, radar, airport or landscape rules, and no grid connection for the turbines yet.
- **One price:** wind's capture price is not computed from the hourly prices.
