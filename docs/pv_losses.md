# PV losses: from the plane of array to the grid

**Status: implemented (2026-11-09)**, phase F1 of
[pv_systems_costs_agrivoltaics_plan.md](pv_systems_costs_agrivoltaics_plan.md).
Module: `greenshadow.site_factors`; constants in
`greenshadow/data/pv_catalogue_2026.yaml` (`greenshadow.pv_catalogue`).

Until this phase both PV planners multiplied the annual POA by a single
`performance_ratio` of 0.80. They now apply an explicit chain of losses,
some constant and some worked out from the site's hourly weather, and report
each one.

## 1. The chain

    E_ac = H_poa · A_mod · η_STC
           · (1 − l_soiling) · f_IAM · f_temp · (1 − l_LID) · (1 − l_mismatch)
           · (1 − l_dc_cable) · η_inv · (1 − l_clip) · (1 − l_ac_cable)
           · availability
           · (1 − l_trafo) · (1 − l_mv_line)          ← plant over the LV limit only

`H_poa` is the annual POA each pixel already gets from the irradiance bases
(shading, sky view and bifacial gain included); the chain turns it into the
energy delivered at the connection point. Its product is reported as
`pr_equivalent`: the performance ratio the chain is worth, on the module's
STC power and its POA.

| Term | Kind | Default (central) | Where it comes from |
|---|---|---|---|
| Soiling | constant | 2 %; 3 % on parcels (tillage dust) | catalogue `losses.soiling`, `soiling_agricultural` |
| Incidence angle, `f_IAM` | per site and orientation | 0.95–0.99 | pvlib `iam.physical` on the beam, Marion's integral on sky and ground diffuse |
| Temperature, `f_temp` | per site and orientation | 0.94–0.97 | PVsyst cell temperature from ERA5-Land air temperature and wind, (Uc, Uv) by mounting |
| LID / LeTID | constant | 1 % | module technology (`topcon_mono`) |
| Mismatch | constant | 1 %, +0.5 % bifacial | catalogue |
| DC cable | per site | 1.5 % at STC × annual I²R ratio | cable sized to the target drop; §3 |
| Inverter | by class | 0.975 small string, 0.983 large string, 0.985 central | European efficiency |
| Clipping | per site and orientation | 0–1 % at DC/AC 1.25 | DC energy above the inverter rating |
| AC cable | per site | 1 % at rated AC × annual I²R ratio | §3 |
| Availability | constant | 99 % fixed, 98.5 % trackers | catalogue |
| Transformer | plant | 1.25 % | only above `grid.ES.lv_max_kw` (100 kW AC) |
| MV line | plant | 0.3 % | idem; distance-based from phase F3b |

Every constant comes in three variants. `LossModel(case="high")` takes the
lossy end of every range, `"low"` the other; any constant can be overridden
(`LossModel(soiling=0.05)`).

## 2. Site factors

`compute_site_loss_factors(weather_df, lat, lon, losses=...)` works out the
hourly terms once per run, on an unshaded reference panel of each orientation
class, from the same hourly weather and the same GHI split
(`irradiance_decomposition`) as the solar tables:

* fixed panels in tilt classes of 10° and azimuth classes of 45°, each for
  the thermal classes of the catalogue (`free_standing` Uc = 29,
  `semi_integrated` 20, `integrated` 15 W/m²K);
* a horizontal North-South single-axis tracker, backtracking at GCR 0.35;
* a dual-axis tracker;
* vertical bifacial fences facing East-West and South-North (bifaciality
  0.75).

Isotropic sky, as the bases. Each class gives `f_iam`, `f_temp`, `l_clip`,
`dc_i2r_ratio`, `ac_i2r_ratio`, `cell_temp_p95`, `poa_kwh_m2` and the
`export_kept_<percent>` curve - the share of the AC energy delivered under an
export limit of that percentage of the rating, which the grid connection's
export cap uses ([grid_connection.md](grid_connection.md) §5); the
planners take the class nearest to each module's orientation and write the
table they used (`site_loss_factors_roofs.csv`, `site_loss_factors_parcels.csv`
in the pipeline). It takes 3–5 s for a year.

Without weather the planners use the catalogue's constant fallbacks
(`iam_fallback` 0.97, `temperature_fallback` 0.95, `clipping_fallback` 0.5 %,
I²R ratios 0.55 / 0.60); without `airTemperature` only the temperature falls
back, with a warning.

Alpicat, 2023, ERA5-Land with the DISC split:

| Orientation | f_IAM | f_temp | Clipping | DC I²R ratio | Cell T p95 | POA kWh/m² | PR, parcel | PR, roof |
|---|---|---|---|---|---|---|---|---|
| Fixed South 30°, free-standing | 0.971 | 0.959 | 0.4 % | 0.59 | 54 °C | 2052 | 0.832 | 0.847 |
| Fixed South 30°, semi-integrated | 0.971 | 0.938 | 0.2 % | 0.57 | 63 °C | 2052 | – | 0.830 |
| Fixed South-East 20°, semi-integrated | 0.965 | 0.940 | 0.1 % | 0.54 | 62 °C | 1919 | – | 0.829 |
| Horizontal | 0.950 | 0.961 | 0.0 % | 0.51 | 53 °C | 1760 | 0.820 | 0.834 |
| Single-axis tracker | 0.978 | 0.957 | 0.1 % | 0.59 | 55 °C | 2232 | 0.835 | – |
| Dual-axis tracker | 0.990 | 0.954 | 1.1 % | 0.67 | 56 °C | 2679 | 0.831 | – |
| Vertical bifacial, East-West | 0.947 | 0.972 | 0.0 % | 0.44 | 48 °C | 1828 | 0.824 | – |

"Parcel" is `LossModel(agricultural=True)` with a plant over 100 kW AC
(transformer and line included); "roof" is
`LossModel(inverter_class="string_small")` at low voltage. Both sit inside
the plan's acceptance ranges (fixed South 30° field 0.78–0.85, residential
coplanar roof 0.75–0.83), the roof near the top of its range.

## 3. Cables

`cable_loss(power_w, length_m, voltage_v, section_mm2, material, phases)`:
`R = ρ·L/S` with ρ at operating temperature (copper 0.0225, aluminium 0.036
Ω·mm²/m); DC there and back, ΔP/P = 2·R·I/V; three-phase,
ΔP/P = R·P/(V²·cos²φ). `size_cable(...)` returns the smallest commercial
section of the catalogue that carries the current and keeps the drop within
`max_drop`.

Joule losses grow with the square of the power, so over a year a cable loses
less than its rated-power loss: `l_annual = l_STC · Σ p² / Σ p`, with `p` the
hourly power in units of the rated one (`annual_i2r_ratio`). At Alpicat that
ratio is 0.5–0.6 on the DC side of fixed panels. Until the cable lengths are
laid out (phase F2, with the BOS costs), the chain takes the cable sized
exactly to its target loss.

## 4. In the planners

* `plan_pv_strings_in_buildings`: coplanar modules are `semi_integrated`,
  racks `free_standing`; `LossModel(inverter_class="string_small")` by
  default. The transformer and line are applied per building, once its AC
  power (`peak_kw / dc_ac_ratio`) is known, after the module size and the
  layouts have been chosen. The summary gets `p_ac_kw`, `pr_equivalent` and
  every `loss_*` weighted by energy; each module its `pr_equivalent`.
* `plan_parcel_pv_scenarios`: everything `free_standing`;
  `LossModel(agricultural=True)` by default; trackers take the tracker
  availability, overhead structures and vertical fences the bifacial
  mismatch. The transformer and line are applied per scenario's plant. The
  scenario table gets the same columns.
* Both take `losses=`, `weather_df=` (or a precomputed `site_factors=`),
  `irradiance_decomposition=`, `weather_years=` and `site_factors_path=`;
  the pipeline passes the run's weather, decomposition and year.
* `performance_ratio=` is deprecated: given a number it replaces the whole
  chain, as before, with a `DeprecationWarning`. With 0.80 the results are
  those of the planners before this phase (checked on Alpicat, §5).

## 5. Validation

* Tests (`tests/test_site_factors.py`): a textbook DC cable and a three-phase
  line; the cable sizing; the I²R ratio; the catalogue reads; the cases order
  the PR; on Alpicat's 2023 weather, `f_temp` of a ventilated rack in
  (0.92, 0.97), the DC I²R ratio in (0.4, 0.7) and the PR within the plan's
  ranges; the rooftop planner reproduces `performance_ratio=0.80` exactly and
  its energy with the chain is `H_poa · A · η · pr_equivalent`.
* Alpicat, with `performance_ratio=0.80`, against the planners before this
  phase on the same inputs: the 6,702 building-scenario rows of the roofs
  and the 39,941 parcel scenarios are identical, column for column; the new
  columns are added (`loss_*` NaN).
* Alpicat with the chain, against the old 0.80:
  * roofs (`best`, 1,333 buildings, 49.5 MWp): PR 0.811–0.835 (5th–95th
    percentile, median 0.821), 62.7 GWh/year instead of 61.4 (+2.2 %); 77
    buildings are over 100 kW AC and take the transformer and line; one
    building changes module size. Median losses: temperature 5.7 %,
    incidence angle 4.8 % (many flat-laid racks), inverter 2.5 %, soiling
    2 %, LID, mismatch and availability 1 % each, cables 1.3 %;
  * parcels: PR 0.82–0.84 by system, energy 2–5 % higher, and the best
    scenario by NPV changes on 4.5 % of the parcels.

## 6. Limitations

* One reference panel per orientation class: the hourly shape of a shaded
  pixel is not its own, only its annual total. A pixel shaded in the
  morning has a different temperature and clipping profile than the
  reference.
* Hourly means underestimate clipping (cloud-edge peaks last minutes).
* ERA5-Land wind is at 10 m; with the default Uv = 0 it does not enter the
  PVsyst model.
* The rear of vertical fences heats the cell like the front.
* Cable lengths are not yet laid out (F2); the transformer's no-load losses
  are a share of the energy rather than a constant per hour.
