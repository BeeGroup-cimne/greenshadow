# 15. Wind potential

Every pilot gets its wind beside the PV
([`greenshadow/wind.py`](../../greenshadow/wind.py); the reference is
[wind.md](../wind.md)): the Global Wind Atlas on every parcel, and the
catalogue's reference turbine placed over the area and valued like a PV
scenario. It is reported apart from the PV: it never enters a parcel's
scenarios or the choice of its best, as the grid connection does not.

## The resource: the Global Wind Atlas

The Global Wind Atlas 3 (DTU and the World Bank, 250 m, CC BY 4.0) is
downloaded per country once and cut to each run's area. Every parcel gets
every layer at its representative point.

<!-- BEGIN GENERATED: wind_gwa_layers -->
| Column | Global Wind Atlas layer |
|---|---|
| `wind_speed_10m` | `wind-speed/10` |
| `wind_speed_50m` | `wind-speed/50` |
| `wind_speed_100m` | `wind-speed/100` |
| `wind_speed_150m` | `wind-speed/150` |
| `wind_speed_200m` | `wind-speed/200` |
| `power_density_50m` | `power-density/50` |
| `power_density_100m` | `power-density/100` |
| `power_density_150m` | `power-density/150` |
| `power_density_200m` | `power-density/200` |
| `cf_iec1` | `capacity-factor_IEC1` |
| `cf_iec2` | `capacity-factor_IEC2` |
| `cf_iec3` | `capacity-factor_IEC3` |
| `weibull_a_100m` | `combined-Weibull-A/100` |
| `weibull_a_150m` | `combined-Weibull-A/150` |
| `weibull_k_100m` | `combined-Weibull-k/100` |
| `weibull_k_150m` | `combined-Weibull-k/150` |
| `air_density_100m` | `air-density/100` |
<!-- END GENERATED: wind_gwa_layers -->

- **Speed and power density** at several heights say where the wind is;
  the power density weighs the strong winds more (it goes with the cube of
  the speed).
- **The capacity factors** are those the atlas works out for a generic
  turbine of each IEC class, gross of wakes and availability.
- **Weibull A and k** describe the distribution of the speed, for a power
  curve of one's own.

## The reference turbine

A current onshore turbine of the 5-6 MW class, its siting rules and its
costs, from the catalogue's `wind` section:

<!-- BEGIN GENERATED: wind_turbine -->
| Key | Central (low–high) | Unit | Source | Date |
|---|---|---|---|---|
| `rated_kw` | 5,600.0000 | kW | estimate | 2026-12 |
| `rotor_m` | 160.0000 | m | estimate | 2026-12 |
| `hub_m` | 120.0000 | m | estimate | 2026-12 |
| `capex_eur_kw` | 1,350.0000 (1,100.0000–1,650.0000) | EUR/kW | estimate | 2026-12 |
| `opex_eur_kw_year` | 45.0000 (35.0000–60.0000) | EUR/kW/year | estimate | 2026-12 |
| `lifetime_years` | 25.0000 | year | estimate | 2026-12 |
| `degradation_per_year` | 0.0020 | - | estimate | 2026-12 |
| `losses` | 0.1500 (0.1000–0.2000) | - | estimate | 2026-12 |
| `setback_buildings_m` | 500.0000 (300.0000–1,000.0000) | m | estimate | 2026-12 |
| `min_building_area_m2` | 30.0000 | m2 | estimate | 2026-12 |
| `spacing_rotors` | 4.0000 | - | estimate | 2026-12 |
| `max_slope_deg` | 15.0000 | deg | estimate | 2026-12 |
| `footprint_ha` | 0.5000 | ha | estimate | 2026-12 |
| `min_capacity_factor` | 0.2000 (0.1500–0.2500) | - | estimate | 2026-12 |
| `iec1_min_speed` | 8.5000 | m/s | iec_61400_1 | 2019-02 |
| `iec2_min_speed` | 7.5000 | m/s | iec_61400_1 | 2019-02 |
<!-- END GENERATED: wind_turbine -->

## Siting: over the area, best first

A turbine's spacing spans many parcels, so the turbines are placed over the
whole area, not parcel by parcel:

1. **Eligible land:** the parcels not excluded for archaeological sites,
   waters, greenhouses or buildings, less `setback_buildings_m` (500 m)
   around every building of 30 m² or more (Overture's footprints).
2. **Candidates:** a 50 m grid of points on it, on slopes up to 15° and with
   a gross capacity factor of at least 0.20.
3. **Best first:** by capacity factor, each taken when no turbine stands
   within `spacing_rotors` rotors (4 × 160 m = 640 m).

A parcel holds the turbines that fall in it (`wind_parcels.n_turbines`).

## Energy and value

- **Class:** IEC I from 8.5 m/s of mean speed at 100 m, II from 7.5 m/s,
  III below; the capacity factor is the atlas' for that class.
- **Energy:** rated power × capacity factor × 8,760 h × (1 − `losses`), the
  losses (15 %) standing for wakes, availability and the electrical chain.
- **Value:** the cash flows of [chapter 11](11_economics.md) over 25 years
  with 0.2 %/year of degradation, at `wind_price_eur_mwh`. By default that
  is the PV's fixed price, and 40 EUR/MWh is what solar captures in Spain;
  wind sells more of its energy at night and in winter and captures more,
  so set the price for the region. NPV, IRR and LCOE come with their low and
  high ends from the cost ranges.

## How visible the turbines are

Every turbine placed gets its visibility ([visibility.md](../visibility.md)):
the share of the land within 1, 5, 10 and 20 km from which its top is seen
at 50, 100, 150 and 200 m, by someone on the ground, past the terrain,
trees, buildings and the Earth's curvature. The same is computed for every
parcel and on a 100 m map of the area, so a site's wind can be weighed
against how far it would be seen.

## The pilots

<!-- BEGIN GENERATED: wind_pilots -->
| Run | Median wind at 100 m, m/s | Turbines | GWh/year | Median CF (gross) | IEC classes | Median LCOE, EUR/MWh | Tip seen from, within 20 km |
|---|---|---|---|---|---|---|---|
| Greece / Tybakio | 4.1 | 48 (269 MW) | 664 | 0.33 | 1: 14, 2: 7, 3: 27 | 62.5 | 21.1 % |
<!-- END GENERATED: wind_pilots -->

![The mean wind speed at 100 m over Tympaki, and the reference turbines placed](../images/manual/wind_tybakio.png)

- **Crete, Tympaki:** the Messara is a sheltered plain, its parcels at a
  median 4.1 m/s at 100 m; the turbines go to its windy edges and the
  ridges around, where the speed reaches 11 m/s.
- **Every run:** the turbines are a ceiling on what the eligible land
  holds, not a project; the grid connection of the turbines is not
  precomputed yet.

## Outputs

| File | What |
|---|---|
| `wind.gpkg`, layer `wind_turbines` | One point per turbine: the parcel it stands in, the atlas' layers there, class, capacity factor, hub speed, energy, capex, opex, NPV, IRR, LCOE (with their ends), visibility at 50-200 m within 1-20 km |
| `wind.gpkg`, layer `wind_parcels` | Every parcel with the atlas' layers and its turbines' totals (`n_turbines`, `turbine_mw`, `energy_mwh`, `npv_eur`) |
| `wind/gwa_*.tif` | The atlas cut to the area |

In the QGIS project, the **Wind** group shows the turbines, the parcels by
mean speed at 100 m and the atlas' speed, power density and class II
capacity factor.

## Limitations

- The atlas' capacity factors are generic IEC-class turbines at its own
  hub, not the reference turbine's power curve at 120 m.
- No wind direction: the spacing is a circle; a real layout spaces more
  along the prevailing wind.
- Wakes are a flat 15 %. Noise, shadow flicker, radar, airports and
  landscape rules are not applied; only the setback from buildings is.
- One price: wind's capture price is not worked out from the hourly prices.
