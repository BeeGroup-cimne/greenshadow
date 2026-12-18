# Appendix: parameters

Every value of the PV catalogue (`greenshadow/data/pv_catalogue_2026.yaml`)
and the crop catalogue (`greenshadow/data/crops.yaml`), with its range, unit,
source and date. All tables are generated; to change a value, edit the YAML
and run `python helpers/build_manual.py`. Module technologies and formats are
in [chapter 2](02_modules.md), the frameworks in
[chapter 10](10_compliance_and_selection.md).

## Costs

EUR without VAT, Spain. Per Wp or W AC where the unit says so.

<!-- BEGIN GENERATED: appendix_costs -->
| Key | Central (low–high) | Unit | Source | Date |
|---|---|---|---|---|
| `module_topcon_bifacial` | 0.1200 (0.1100–0.1400) | EUR/Wp | sunstore_2026_10 | 2026-10 |
| `module_topcon_mono` | 0.1300 (0.1200–0.1500) | EUR/Wp | sunstore_2026_10 | 2026-10 |
| `module_full_black` | 0.1450 (0.1300–0.1700) | EUR/Wp | sunstore_2026_10 | 2026-10 |
| `module_semi_transparent` | 0.3500 (0.2500–0.5000) | EUR/Wp | estimate | 2026-11 |
| `module_margin` | 0.2000 (0.1000–0.3500) | fraction | estimate | 2026-11 |
| `inverter_hybrid_small` | 0.1000 (0.0900–0.1300) | EUR/Wac | sunstore_2026_10 | 2026-10 |
| `inverter_string_small` | 0.0550 (0.0500–0.0700) | EUR/Wac | sunstore_2026_10 | 2026-10 |
| `inverter_string_large` | 0.0250 (0.0220–0.0400) | EUR/Wac | sunstore_2026_10 | 2026-10 |
| `structure_roof_coplanar_tile` | 0.0700 (0.0500–0.1000) | EUR/Wp | estimate | 2026-11 |
| `structure_roof_coplanar_sheet` | 0.0400 (0.0300–0.0600) | EUR/Wp | estimate | 2026-11 |
| `structure_roof_flat_south` | 0.0800 (0.0600–0.1100) | EUR/Wp | estimate | 2026-11 |
| `structure_roof_flat_ew` | 0.0600 (0.0500–0.0800) | EUR/Wp | estimate | 2026-11 |
| `structure_ground_fixed` | 0.0650 (0.0500–0.0800) | EUR/Wp | it_guidelines_2022 | 2022-06 |
| `structure_single_axis` | 0.1100 (0.0900–0.1400) | EUR/Wp | estimate | 2026-11 |
| `structure_dual_axis` | 0.2500 (0.2000–0.3200) | EUR/Wp | estimate | 2026-11 |
| `structure_grazing` | 0.0800 (0.0700–0.1000) | EUR/Wp | estimate | 2026-11 |
| `structure_overhead_low` | 0.1750 (0.1300–0.2200) | EUR/Wp | it_guidelines_2022 | 2022-06 |
| `structure_overhead_high` | 0.4500 (0.3200–0.6000) | EUR/Wp | it_guidelines_2022 | 2022-06 |
| `structure_overhead_tracking` | 0.5500 (0.4000–0.7500) | EUR/Wp | estimate | 2026-11 |
| `structure_vertical_bifacial` | 0.1300 (0.1000–0.1600) | EUR/Wp | estimate | 2026-11 |
| `bos_roof` | 0.0800 (0.0600–0.1200) | EUR/Wp | estimate | 2026-11 |
| `bos_ground` | 0.0400 (0.0300–0.0600) | EUR/Wp | estimate | 2026-11 |
| `civil_ground` | 0.1500 (0.1000–0.1800) | EUR/Wp | it_guidelines_2022 | 2022-06 |
| `civil_overhead` | 0.3000 (0.2000–0.3500) | EUR/Wp | it_guidelines_2022 | 2022-06 |
| `labour_roof_residential` | 0.2200 (0.1500–0.3000) | EUR/Wp | estimate | 2026-11 |
| `labour_roof_commercial` | 0.1500 (0.1000–0.2000) | EUR/Wp | estimate | 2026-11 |
| `roof_works` | 0.0500 (0.0300–0.0800) | EUR/Wp | estimate | 2026-11 |
| `fence` | 18.0000 (12.0000–25.0000) | EUR/m | estimate | 2026-11 |
| `soft_fixed` | 1,500.0000 (800.0000–3,000.0000) | EUR | estimate | 2026-11 |
| `soft_share` | 0.0500 (0.0300–0.0800) | fraction | estimate | 2026-11 |
| `access_guarantee` | 40.0000 | EUR/kW | rd_244_2019 | 2026-11 |
| `monitoring_report` | 200.0000 (100.0000–300.0000) | EUR/report | it_guidelines_2022 | 2022-06 |
| `monitoring_report_area` | 35.0000 (20.0000–50.0000) | EUR/ha | it_guidelines_2022 | 2022-06 |
| `microclimate_station` | 7,000.0000 | EUR | it_guidelines_2022 | 2022-06 |
| `om_roof` | 15.0000 (10.0000–20.0000) | EUR/kWp/year | estimate | 2026-11 |
| `om_ground` | 11.0000 (8.0000–14.0000) | EUR/kWp/year | estimate | 2026-11 |
| `om_tracker` | 14.0000 (12.0000–18.0000) | EUR/kWp/year | estimate | 2026-11 |
| `om_agrivoltaic_factor` | 0.8700 | fraction | it_guidelines_2022 | 2022-06 |
| `inverter_replacement` | 0.7000 (0.5000–1.0000) | fraction | estimate | 2026-11 |
| `insurance` | 0.0035 (0.0025–0.0050) | 1/year | estimate | 2026-11 |
<!-- END GENERATED: appendix_costs -->

## Losses

<!-- BEGIN GENERATED: appendix_losses -->
| Key | Central (low–high) | Unit | Source | Date |
|---|---|---|---|---|
| `soiling` | 0.0200 (0.0150–0.0300) | - | estimate | 2026-11 |
| `soiling_agricultural` | 0.0300 (0.0200–0.0400) | - | estimate | 2026-11 |
| `iam_fallback` | 0.9700 | - | estimate | 2026-11 |
| `temperature_fallback` | 0.9500 | - | estimate | 2026-11 |
| `clipping_fallback` | 0.0050 | - | estimate | 2026-11 |
| `dc_i2r_ratio_fallback` | 0.5500 | - | estimate | 2026-11 |
| `ac_i2r_ratio_fallback` | 0.6000 | - | estimate | 2026-11 |
| `mismatch` | 0.0100 (0.0050–0.0200) | - | estimate | 2026-11 |
| `mismatch_bifacial_extra` | 0.0050 | - | estimate | 2026-11 |
| `dc_cable_target_stc` | 0.0150 | - | rebt_itc_bt_40 | 2026-11 |
| `ac_cable_target_stc` | 0.0100 (0.0050–0.0150) | - | rebt_itc_bt_40 | 2026-11 |
| `inverter_efficiency_hybrid_small` | 0.9750 | - | estimate | 2026-11 |
| `inverter_efficiency_string_small` | 0.9750 | - | estimate | 2026-11 |
| `inverter_efficiency_string_large` | 0.9830 | - | estimate | 2026-11 |
| `inverter_efficiency_central` | 0.9850 | - | estimate | 2026-11 |
| `transformer` | 0.0125 (0.0100–0.0150) | - | estimate | 2026-11 |
| `mv_line` | 0.0030 (0.0010–0.0050) | - | estimate | 2026-11 |
| `availability_fixed` | 0.9900 | - | estimate | 2026-11 |
| `availability_tracker` | 0.9850 | - | estimate | 2026-11 |
| `degradation_per_year` | 0.0040 (0.0030–0.0050) | 1/year | estimate | 2026-11 |
<!-- END GENERATED: appendix_losses -->

## Economies of scale and design rules

<!-- BEGIN GENERATED: appendix_scale_design -->
| Key | Central (low–high) | Unit | Source | Date |
|---|---|---|---|---|
| `scale.exponent` | 0.125 (0.100–0.150) | - | estimate | 2026-11 |
| `scale.reference_kwp` | 100.000 | kWp | estimate | 2026-11 |
| `scale.factor_min` | 0.500 | - | estimate | 2026-11 |
| `scale.factor_max` | 2.000 | - | estimate | 2026-11 |
| `design.inverter_small_max_kw` | 30.000 | kW | estimate | 2026-11 |
| `design.residential_max_kwp` | 30.000 | kWp | estimate | 2026-11 |
| `design.monitoring_period_years` | 1.000 | year | it_guidelines_2022 | 2022-06 |
| `design.inverter_replacement_year` | 13.000 (12.000–15.000) | year | estimate | 2026-11 |
<!-- END GENERATED: appendix_scale_design -->

## Thermal model and cables

<!-- BEGIN GENERATED: appendix_thermal_cables -->
Thermal model (PVsyst, W/m²K and W/m³sK):

| Class | Uc | Uv |
|---|---|---|
| `free_standing` | 29.0 | 0.0 |
| `semi_integrated` | 20.0 | 0.0 |
| `integrated` | 15.0 | 0.0 |

Cable resistivity at operating temperature:

| Material | ρ | Unit |
|---|---|---|
| `copper` | 0.0225 | ohm mm2/m |
| `aluminium` | 0.0360 | ohm mm2/m |

Commercial sections:

| section_mm2 | copper_a |
|---|---|
| 1.5 | 30.0 |
| 2.5 | 41.0 |
| 4.0 | 55.0 |
| 6.0 | 70.0 |
| 10.0 | 98.0 |
| 16.0 | 132.0 |
| 25.0 | 176.0 |
| 35.0 | 218.0 |
| 50.0 | 276.0 |
| 70.0 | 347.0 |
| 95.0 | 416.0 |
| 120.0 | 488.0 |
| 150.0 | 566.0 |
| 185.0 | 644.0 |
| 240.0 | 775.0 |
<!-- END GENERATED: appendix_thermal_cables -->

## Grid connection rules by country

<!-- BEGIN GENERATED: appendix_grid -->
| Rule | Unit | ES | IT | PT | GR |
|---|---|---|---|---|---|
| `self_consumption_exempt_kw` | kW | 15.0 | as ES | as ES | as ES |
| `lv_max_kw` | kW | 100.0 | as ES | as ES | as ES |
| `mv_max_kw` | kW | 7,500.0 (5,000.0–10,000.0) | as ES | as ES | as ES |
| `mv_voltage_kv` | kV | 25.0 | as ES | as ES | as ES |
| `lv_cable_trench` | EUR/m | 60.0 (40.0–90.0) | as ES | as ES | as ES |
| `lv_connection_fixed` | EUR | 2,500.0 (1,000.0–5,000.0) | as ES | as ES | as ES |
| `step_up_substation` | EUR | 70,000.0 (50,000.0–100,000.0) | as ES | as ES | as ES |
| `step_up_substation_extra_mva` | EUR/MVA | 30,000.0 (20,000.0–45,000.0) | as ES | as ES | as ES |
| `mv_line_overhead` | EUR/km | 50,000.0 (35,000.0–70,000.0) | as ES | as ES | as ES |
| `mv_line_underground` | EUR/km | 110,000.0 (80,000.0–150,000.0) | as ES | as ES | as ES |
| `mv_connection_point` | EUR | 40,000.0 (20,000.0–60,000.0) | as ES | as ES | as ES |
| `lv_search_radius_m` | m | 500.0 | as ES | as ES | as ES |
| `mv_search_radius_m` | m | 15,000.0 | as ES | as ES | as ES |
| `routing_factor` | - | 1.3 | as ES | as ES | as ES |
| `lv_length_building_m` | m | 30.0 | as ES | as ES | as ES |
| `lv_length_parcel_m` | m | 150.0 | as ES | as ES | as ES |
| `lv_voltage_v` | V | 400.0 | as ES | as ES | as ES |
| `lv_cable_section_mm2` | mm2 | 240.0 | as ES | as ES | as ES |
| `mv_overhead_section_mm2` | mm2 | 116.2 | as ES | as ES | as ES |
| `mv_underground_section_mm2` | mm2 | 240.0 | as ES | as ES | as ES |
| `mv_circuit_max_kw` | kW | 10,000.0 (8,000.0–12,000.0) | as ES | as ES | as ES |
<!-- END GENERATED: appendix_grid -->

## Wind

The reference turbine and its siting rules ([chapter 15](15_wind_potential.md)).

<!-- BEGIN GENERATED: appendix_wind -->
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
<!-- END GENERATED: appendix_wind -->

## Crops

Threshold and slope of the shade response: central (low–high). The
pessimistic response takes the low threshold and the high slope. The months
are those the crop is in the field. The margin is used only when a scenario
changes the crop. The pitches are by system.

<!-- BEGIN GENERATED: appendix_crops -->
| Crop | Group | Threshold | Slope | Months | Margin €/ha | Light at m | SIGPAC uses | Pitches m |
|---|---|---|---|---|---|---|---|---|
| `default` | – | 0.15 (0.1–0.2) | 0.6 (0.42–0.78) | 3, 4, 5, 6, 7, 8, 9, 10 | – | 0.0 | – | apv_interspace 10; apv_overhead 7; apv_vertical_bifacial 10 |
| `cereal` | low_tolerance | 0.1 (0.05–0.15) | 0.9 (0.63–1.17) | 11, 12, 1, 2, 3, 4, 5, 6 | 300 | 0.0 | TA | apv_interspace 10, 12; apv_overhead 7; apv_single_axis 10, 12; apv_vertical_bifacial 10, 12; apv_overhead_st 7; apv_overhead_tracking 7, 9 |
| `maize` | unsuited | 0.05 (0–0.1) | 1 (0.7–1.3) | 5, 6, 7, 8, 9 | 700 | 0.0 | – | apv_interspace 10, 12; apv_overhead 7; apv_single_axis 10, 12; apv_vertical_bifacial 10, 12; apv_overhead_st 7; apv_overhead_tracking 7, 9 |
| `grain_legumes` | medium_tolerance | 0.15 (0.1–0.2) | 0.6 (0.42–0.78) | 11, 12, 1, 2, 3, 4, 5, 6 | 350 | 0.0 | – | apv_interspace 10, 12; apv_overhead 7; apv_single_axis 10, 12; apv_vertical_bifacial 10, 12; apv_overhead_st 7; apv_overhead_tracking 7, 9 |
| `forage` | medium_tolerance | 0.15 (0.1–0.2) | 0.6 (0.42–0.78) | 3, 4, 5, 6, 7, 8, 9, 10 | 500 | 0.0 | – | apv_interspace 8, 10; apv_overhead 6, 8; apv_single_axis 8, 10; apv_vertical_bifacial 8, 10; apv_overhead_st 6, 8; apv_overhead_tracking 7, 9 |
| `vegetables` | tolerant | 0.25 (0.2–0.3) | 0.5 (0.35–0.65) | 3, 4, 5, 6, 7, 8, 9, 10, 11 | 3,000 | 0.0 | TH | apv_interspace 6, 8; apv_overhead 5, 7; apv_single_axis 8, 10; apv_overhead_st 5, 7; apv_overhead_low 5, 7; apv_overhead_tracking 6, 8 |
| `apple_pear` | tolerant | 0.3 (0.25–0.35) | 0.4 (0.28–0.52) | 4, 5, 6, 7, 8, 9, 10 | 2,000 | 1.5 | CI, CF, CS | – |
| `stone_fruit` | medium_tolerance | 0.2 (0.15–0.25) | 0.5 (0.35–0.65) | 3, 4, 5, 6, 7, 8, 9 | 2,500 | 1.5 | FY, FF | – |
| `almond` | low_tolerance | 0.15 (0.1–0.2) | 0.6 (0.42–0.78) | 2, 3, 4, 5, 6, 7, 8, 9 | 800 | 1.5 | FS, FL | apv_interspace 7 |
| `olive` | medium_tolerance | 0.2 (0.15–0.25) | 0.5 (0.35–0.65) | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 | 800 | 1.5 | OV, OF, OC | apv_interspace 7 |
| `vineyard` | tolerant | 0.25 (0.2–0.3) | 0.4 (0.28–0.52) | 4, 5, 6, 7, 8, 9 | 1,500 | 0.8 | VI, VF, VO, CV | apv_interspace 7.5, 9; apv_overhead_low 6, 8 |
| `berries` | very_tolerant | 0.3 (0.25–0.35) | 0.4 (0.28–0.52) | 4, 5, 6, 7, 8, 9 | 6,000 | 0.0 | – | apv_overhead 5, 7; apv_overhead_st 5, 7; apv_overhead_low 5, 7; apv_overhead_tracking 6, 8 |
| `grazing` | tolerant | 0.3 (0.25–0.35) | 0.3 (0.21–0.39) | 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 | 80 | 0.0 | PS, PR, PA | apv_grazing own |
| `soy` | medium_tolerance | 0.15 (0.1–0.2) | 0.6 (0.42–0.78) | 5, 6, 7, 8, 9 | 600 | 0.0 | – | apv_interspace 10, 12; apv_overhead 7; apv_single_axis 10, 12; apv_vertical_bifacial 10, 12; apv_overhead_st 7; apv_overhead_tracking 7, 9 |
<!-- END GENERATED: appendix_crops -->

## Sources

<!-- BEGIN GENERATED: appendix_sources -->
| Key | Source | URL |
|---|---|---|
| `iec_61400_1` | IEC 61400-1:2019, wind turbine classes by reference wind speed | – |
| `global_wind_atlas` | Global Wind Atlas 3 (DTU, World Bank), CC BY 4.0 | https://globalwindatlas.info |
| `estimate` | Starting estimate, to be calibrated with installer quotes | – |
| `sunstore_2026_10` | sun.store PV Index, October 2026 (via PV Tech) | https://www.pv-tech.org/european-solar-module-and-inverter-prices-rose-in-october/ |
| `it_guidelines_2022` | MITE, CREA, GSE, ENEA, RSE - Linee Guida in materia di Impianti Agrivoltaici, June 2022 (section 4) | – |
| `fraunhofer_2020` | Fraunhofer ISE - Agrivoltaics, opportunities for agriculture and the energy transition (2020) | – |
| `module_format_2023` | Manufacturers' agreement on the 2382 x 1134 mm rectangular-wafer module format, July 2023 | https://www.pv-tech.org/industry-updates/leading-manufacturers-reach-consensus-on-initiative-for-standardization-of-dimensions-for-rectangular-silicon-wafer-modules/ |
| `datasheets_2026` | TOPCon module datasheets, 2026 (indicative power per format) | – |
| `pvsyst_defaults` | PVsyst default thermal loss factors (Uc, Uv) | – |
| `rd_244_2019` | Spain RD 244/2019 (self-consumption; 15 kW and 100 kW thresholds) and RD 1183/2020 (access and connection) | – |
| `rebt_itc_bt_40` | Spain REBT ITC-BT-40 (low-voltage generating installations; voltage drop) | – |
| `fega_cd` | FEGA - Cultivo declarado SIGC, Atom download service (CC BY 4.0), https://www.fega.gob.es/atom/es.fega.sigpac.xml | – |
| `laub_2022` | Laub, Pataczek, Feuerbacher et al. (2022), Contrasting yield responses at varying levels of shade suggest different suitability of crops for dual land-use systems, Agronomy for Sustainable Development 42 | – |
| `it_guidelines_2022` | MITE, CREA, GSE, ENEA, RSE - Linee Guida in materia di Impianti Agrivoltaici, June 2022 | – |
| `cat_2024` | Generalitat de Catalunya - instrucció tècnica sobre instal·lacions agrivoltaiques (2024) | – |
| `din_91434` | DIN SPEC 91434:2021-05 Agri-Photovoltaik-Anlagen - Anforderungen an die landwirtschaftliche Hauptnutzung | – |
| `estimate` | Starting estimate, to be calibrated | – |
<!-- END GENERATED: appendix_sources -->
