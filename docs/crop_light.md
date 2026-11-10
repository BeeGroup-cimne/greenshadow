# Light on the crop and the 40 % rule

How much light a PV layout leaves the crop, what the crop yields with it, and whether the parcel keeps enough of its farming. The modules involved:
- `greenshadow.crop_light`: the light tracer, the crop catalogue and the frameworks;
- `greenshadow.parcel_pv`: puts them on every scenario and picks the best one that keeps the farm.

It is phase F4 of the [plan](pv_systems_costs_agrivoltaics_plan.md) (§7). `plan_parcel_pv_scenarios(agronomy="traced")` is the default. `agronomy="legacy"` keeps the cover-based estimate of [parcel_pv.md](parcel_pv.md) §4 as it was.

## 1. Light traced across the rows

PV rows are long and repeat every pitch, so what reaches a point of the ground depends only on where it lies across the pitch. `ground_light(section, pitch, sun)` works in that cross section:

- **The row** is a few straight segments, centred on `u = 0`:
  - a fixed table (`fixed_section`: one face with its low edge towards the face's azimuth, or a tent of two);
  - a vertical fence (`vertical_section`);
  - a single-axis tracker turning hour by hour (`tracker_section`: true tracking towards the sun in the cross section, backtracking at its `gcr`, limited to ±60°).
- **The ground** is 50 strips across one pitch.
- **Beam.** For each daylight hour, a ray from each strip towards the sun crosses `n` panels of the periodic rows, counted in closed form from where each segment's shadow falls. The strip gets `DNI · sin(altitude) · τⁿ`.
- **Sky diffuse.** The sky is a half circle in the cross section, cut into 90 directions. Each direction brings `½ sin θ dθ` of an isotropic sky (Hottel's crossed strings) times `τⁿ` for the panels it crosses.
- **Transmittance.** `τ` is the module technology's from the [PV catalogue](pv_catalogue_table.md): 0 for opaque modules, 0.02 between the cells of a bifacial glass-glass module.
- **Calendar.** Only the hours of the crop's months count (§2): a winter cereal loses more under the low winter sun than the yearly mean says.
- **Height.** The light is taken at the crop's `eval_height_m`: the ground for field crops, mid-canopy for trees. Only what stands above that height shades it.

The hours come from the weather the planner already reads for the loss chain (`hourly_sun`, DNI and DHI split as the solar tables split them). Without weather, a clear-sky year at the site is used, which overstates the beam and so the shade.

`ground_light` returns the reduction `1 − light / open field` on each strip. `light_summary` gives:
- `par_reduction_mean`: the mean over the cropped strips;
- `par_reduction_p10`: the reduction the worst tenth of them exceed, for homogeneity.

Which strips are cropped (`cropped_strips`) depends on the layout:

| Layout | Cropped strips | Cropped share of the built area (`crop_area_frac`) |
|---|---|---|
| Overhead, grazing | All | `1 − land_loss_frac` (posts) |
| Interspace, single-axis, vertical | Clear of the table and its machinery buffers | `1 − (plan + 2 · buffer) / pitch` |
| Over an existing plantation's rows | The tree lines under the tables (canopy width) | `1 − land_loss_frac` |
| In an existing plantation's alleys | The tree lines either side | 1 |

Dual-axis trackers are PV fields only and are not traced.

**Checks** (`tests/test_crop_light.py`):
- With `τ = 1`, the reduction is 0.
- A high horizontal panel averages exactly its cover of the beam, and its cover of the sky to within 1 %.
- The beam shadow matches `pvlib.bifacial.utils._unshaded_ground_fraction` within 0.5 % for single sun positions.
- Between low interspace rows the crop strip loses less than the cover, and in summer at most half of it.
- Vertical bifacial fences leave 72 % of the light at 8 m and 79 % at 10 m, against the 75-80 % of field trials.

## 2. The crop catalogue

[`greenshadow/data/crops.yaml`](../greenshadow/data/crops.yaml), read by `load_crop_catalogue()`. Each crop has:
- a **shade response**, `threshold` and `slope`, each low/central/high. The pessimistic response is the low threshold with the high slope; until calibrated, that is the central threshold − 0.05 and the slope + 30 %;
- its **calendar** by region;
- its **gross margin** by region;
- the **SIGPAC uses** it stands in for when nothing is declared, and whether irrigated;
- its **tolerance group**, the **height** its light is taken at, and the **pitches** its machinery needs under each system.

| Crop | SIGPAC uses | Threshold / slope (central) | Months | Pitches |
|---|---|---|---|---|
| Winter cereal, winter oilseeds | TA | 0.10 / 0.9 | Nov–Jun | interspace, single axis, vertical 10–12 m; overhead 7 m |
| Maize, sorghum, other summer crops | — | 0.05 / 1.0 | May–Sep | as cereal |
| Winter grain legumes and vetches | — | 0.15 / 0.6 | Nov–Jun | as cereal |
| Alfalfa, forage | — | 0.15 / 0.6 | Mar–Oct | 8–10 m; overhead 6–8 m |
| Leafy vegetables | TH | 0.25 / 0.5 | Mar–Nov | interspace 6–8 m; overhead 5–7 m; single axis 8–10 m |
| Apple and pear | CI, CF, CS | 0.30 / 0.4 | Apr–Oct | existing rows only |
| Peach, nectarine, cherry, plum | FY, FF | 0.20 / 0.5 | Mar–Sep | existing rows only |
| Almond, nuts | FS, FL | 0.15 / 0.6 | Feb–Sep | interspace 7 m |
| Olive | OV, OF, OC | 0.20 / 0.5 | all year | interspace 7 m |
| Vineyard | VI, VF, VO, CV | 0.25 / 0.4 | Apr–Sep | interspace 7.5–9 m |
| Berries | — | 0.30 / 0.4 | Apr–Sep | overhead 5–7 m |
| Sheep grazing | PS, PR, PA | 0.30 / 0.3 | all year | grazing under a field |
| Soybean (Friuli-Venezia Giulia) | — | 0.15 / 0.6 | May–Sep | as cereal |

The F5 systems (§7) are listed too: semi-transparent overhead under the field crops, vegetables and berries at the overhead pitches; low overhead under vineyards (6–8 m), vegetables and berries (5–7 m); the overhead tracker under field crops (7–9 m), vegetables and berries (6–8 m).

A crop without a profile takes the default's **pessimistic** response (0.10 / 0.78) and its pitches, flagged `crop_profile_fallback`.

**Yield.** The response is applied **strip by strip** and averaged over the cropped strips: `relative_crop_yield` (central) and `relative_crop_yield_low` (pessimistic). A layout that shades one strip heavily and leaves the rest is worse than its mean reduction says.

## 3. The declared crop

`crop_assignment="declared"` is the default. Each parcel is laid out only with its declared crop (`CropCatalogue.declared`), and the crop earns what the parcel earns today: its margin is the parcel's baseline margin (`SIGPAC_USE_MARGIN_EUR_HA`). A scenario is valued by what the panels take from the farm, not by a change of crop. `crop_source` says where the crop came from:

1. **`declaration`.** The parcels carry the CAP declarations (`rural_parcels.attach_declared_crops`, [data_sources.md](data_sources.md) §3; the Catalonia pipeline attaches them). The product code `PARC_PRODUCTO` maps to a crop through [`crop_mappings/es_fega_producto.csv`](../greenshadow/data/crop_mappings/es_fega_producto.csv), the products table of `crops.yaml`. That table maps 350 of FEGA's 889 codes: barley 5 → cereal, nectarine 106 → stone fruit, pear 108 → apple and pear, maize 4 → maize ...
   - **Second crop.** `CULTSECUN_PRODUCTO` (barley, then maize) becomes the profile's `secondary`. Each crop is traced over its own months and the two yields are averaged.
   - **Mixed recinto.** A dominant crop covering less than 60 % of its recinto's declared area takes its pessimistic response (`MIN_CROP_PURITY`).
2. **`land_use`.** Where nothing is declared, or the code maps to no crop (fallow, forestry, ornamentals, citrus ...), the crop of the SIGPAC use stands in:
   - TA → cereal, irrigated or not. Alpicat's 2025 declarations: 161 ha of barley, 94 % irrigated, against 13 ha of maize.
   - FY → stone fruit (nectarine, peach and paraguayo are 194 of Alpicat's 302 declared fruit hectares).
   - PR/PS/PA → grazing, OV → olive, and so on.
3. A crop without a profile takes the default's pessimistic response (`crop_profile_fallback`).

A plantation with detected rows is that same declared crop, traced at mid-canopy. The parcel table carries `declared_product_name` and `declared_secondary_name`.

`crop_assignment="catalogue"` lays out every crop of the catalogue at its own margin. This explores what changing the crop would do; the plan's `allow_crop_change` is not implemented.

## 4. The 40 % rule

The parcel's relative agricultural production is over the **whole parcel** (decision of 2026-11-09):

```
R = [ (S_tot − S_build) + S_build · crop_area_frac · y_rel ] / S_tot
```

- `S_build` is the built area: the buildable area, cut to the share the grid takes when there is one ([grid_connection.md](grid_connection.md) §4).
- `relative_agri_production` uses the central yield; `relative_agri_production_low` the pessimistic one.
- **`agri_loss_limit_ok`**: `relative_agri_production_low ≥ 0.60`, at most 40 % of the production lost. This is also the Catalan criterion.
- A PV field keeps only the ground outside it.

The farm's margin follows the same rule: today's margin per hectare on the open ground and on the cropped share of the built area times its yield (at its own margin with `crop_assignment="catalogue"`). `agri_share`, which the `ler` criterion adds, is `R`.

## 5. Frameworks

`compliance_flags` gives `compliant_<framework>` for each scenario. The thresholds are under `frameworks` in `crops.yaml`; check the texts in force before relying on them. Relative production is always the pessimistic one. Land loss (`land_loss_parcel_frac`) is the share of the parcel that structures and machinery buffers take from farming. A PV field meets none.

| Framework | Conditions |
|---|---|
| `user_40` | `R_low ≥ 0.60` |
| `cat_2024` (Catalan technical instruction) | `R_low ≥ 0.60`; land loss ≤ 15 % on supports ≥ 2.1 m, ≤ 20 % on low ones |
| `it_2022` (Italian guidelines, requirements A–B) | Farmed share ≥ 70 %; `laor ≤ 0.40`; `fv_ratio ≥ 0.60`. `it_2022_advanced` adds a clearance ≥ 2.1 m (crops) or ≥ 1.3 m (livestock) |
| `din_91434` | `R_low ≥ 0.66`; land loss ≤ 10 % (category I, overhead ≥ 2.1 m) or ≤ 15 % (category II) |

`laor` and `fv_ratio` are reported on every scenario:
- `laor` is the panels' ground cover × built area / parcel.
- `fv_ratio` is the scenario's layout energy over `fv_standard_mwh`: the parcel's own South-facing fixed field (`pv_fixed`, East-West rows, 30° ≈ latitude − 10°) at the standard 20 % efficiency. It is NaN on a parcel too small for that field.

`cap_eligible` equals `agri_loss_limit_ok` for now. Spain's CAP eligibility of agrivoltaics (RD 1048/2022 as amended, BOE 15-10-2025) has its requirements still to be developed.

## 6. Choosing the scenario

A scenario is **feasible** when all of these hold:
- it is agrivoltaic and meets the 40 % rule on the pessimistic response;
- its land loss is within `land_loss_framework`'s limit (`cat_2024` by default);
- the grid takes it (`grid_connectable`).

The parcel's ranking is unchanged (`best`, and the best of each kind), and its best feasible scenario is added:
- **`best_compliant_*`** on `parcel_pv_best`, with its tables in the layer `ppv_best_compliant`;
- **`npv_sacrificed_eur`**: the best PV field's NPV minus the best feasible one's. It is what keeping the farm costs.
- `best_relative_agri_production_low`, `best_agri_loss_limit_ok` and `best_feasible` say whether the unconstrained best keeps the farm;
- `n_compliant` counts the parcel's feasible scenarios;
- `pareto` marks the scenarios no other beats on energy, pessimistic `R` and NPV at once.

The robustness of plan §7.6 holds by construction: the best feasible scenario is chosen with central costs and must keep the farm on the pessimistic response. The Monte Carlo `win_rate` is phase F6.

**The crop × system matrix** (`crop_system_matrix`, written to `parcel_pv_crop_system_matrix.csv` and `parcels_gdf.attrs["crop_system_matrix"]`) takes every crop of the catalogue under every agrivoltaic system, direction and pitch it lists. Each row gives:
- the traced light lost and the yields;
- `R_low` on the run's typical parcel (its median built share), and whether that meets the rule;
- the median specific yield of that layout in the run;
- the median NPV where the run laid out that crop.

It is informative: each parcel is laid out with its declared crop.

## 7. Semi-transparent modules and agricultural-priority tracking

Phase F5 adds four systems ([parcel_pv.md](parcel_pv.md) §2). All four are laid out only with the traced agronomy.

- **Semi-transparent modules** (`apv_overhead_st`, and `apv_rows_overhead_st` over an existing orchard's rows in place of its hail net). The catalogue's `semi_transparent_30` module spaces its cells to let 30 % of the light through:
  - its efficiency is the opaque module's times 0.7, so a plant makes 30 % less per module (`efficiency_scale`), and its peak power falls with it;
  - the tracer lets `τ = 0.30` through each panel the light crosses;
  - the module costs 0.35 €/Wp of its own power, against 0.12 for an opaque bifacial one.
- **Low overhead** (`apv_overhead_low`, 2.75 m): the Italian guidelines' structure for low permanent crops, at 0.175 €/Wp against 0.45 for the 4.5 m one. It is listed under vineyards, berries and vegetables.
- **Agricultural-priority tracking** (`apv_overhead_tracking`): a horizontal N-S tracker 5 m up, over the crop, of the IRTA Mollerussa pilot's type, following the policy of plan §7.4.
  - The tracker follows the sun, backtracking.
  - In a share of the daylight hours of the crop's months it turns **edge-on** to the sun, as far as its ±60° limit lets it, to let the light through. Those hours are the ones with the most beam on the ground (`agri_priority_rotation`).
  - The share is the **least that keeps the parcel's pessimistic production at the 40 % rule's limit**, found by bisection (`_agri_priority`, 10 steps). It is none where tracking already keeps the rule, and all the crop's hours where even that does not.
  - The energy the policy gives up is the plane-of-array irradiation lost by turning away (`tracker_energy_factor`: beam by the angle to the sun in the cross section, sky by the tilt). It is applied to the scenario's energy, and `agri_mode_share` reports the share.
  - Under a winter cereal, a quarter of its hours edge-on cuts the light lost from 0.46 to 0.33 at 18 % of the energy. All of them cut it to 0.09 at half the energy; the tracker keeps tracking outside the crop's months.

## 8. Alpicat (2023)

Parcels with the 2025 declarations, 2023 weather, grid connection with `least_cost`, sequential, `grid_sizing="best"`. The comparison is the same run before F4: every crop of the catalogue at its own margin, light from the cover.

**Scenarios.**
- 7,081 scenarios on 823 parcels, against 39,934 when every crop was tried.
- The crop comes from the 2025 declarations on 372 parcels and from the land use on 377: cereal 231, grazing 174, olive 63, almond 18, barley then maize 15, forage 13 ..., and the plantations already there.
- 14 small parcels (0.2–0.56 ha), mostly PR, now have no scenario. Only vertical fences at cereal or forage pitches fitted them, and grazing lists none.

**Light and production** (medians over the agrivoltaic scenarios):

| System | Light lost | Yield, central / pessimistic | `R_low` | Meet the 40 % rule |
|---|---|---|---|---|
| Grazing under a field | 0.59 | 0.91 / 0.87 | 0.89 | 100 % |
| Interspace | 0.09 | 0.98 / 0.95 | 0.68 | 76 % |
| Overhead, 4.5 m | 0.50 | 0.72 / 0.58 | 0.66 | 59 % |
| Single-axis | 0.27 | 0.86 / 0.76 | 0.64 | 70 % |
| Vertical bifacial | 0.18 | 0.92 / 0.84 | 0.81 | 100 % |
| Over existing rows | 0.55 | 0.83 / 0.79 | 0.82 | 95 % |
| In existing alleys | 0.00 | 1.00 / 1.00 | 1.00 | 100 % |

- Under overhead tables tilted South, a winter cereal loses about half its light against a plan cover of 0.32: the panels face the low winter sun.
- Interspace rows take little light from the strip between them, but their land loss lowers `R`.
- Tables down the alleys stand below mid-canopy and do not shade it.

**Frameworks.** Of the 7,081 scenarios:

| Framework | Scenarios that meet it |
|---|---|
| `user_40` | 3,309 |
| `cat_2024` | 2,303 (these are the feasible ones) |
| `din_91434` | 2,006 |
| `it_2022` | 1,035 (644 advanced) |

**Choice.**
- The unconstrained best is a PV field on 730 parcels and agrivoltaics on 93.
- 297 parcels have a best with NPV > 0 (185 MWp), against 424 before F4. The catalogue mode valued a switch to vegetables or berries at their margins; the declared crop earns what the parcel earns today.
- The unconstrained best keeps the farm (`R_low ≥ 0.6`) on 152 parcels and is feasible on 25.
- 728 parcels have a feasible scenario, mostly over existing rows (276), interspace (175), grazing (167) and vertical fences (90). Only 69 of them have NPV > 0 (9.4 MWp: 62 TA, 7 PR).
- Keeping the farm costs a median 124 k€ of NPV against the best PV field (`npv_sacrificed_eur`).
- Against the run with the land use alone, the declarations change the best feasible scenario on 28 % of the parcels.

**Matrix** (typical parcel, 71 % built):
- Vertical fences keep `R_low` at 0.80–0.89 for every field crop.
- Overhead tables leave cereal at 0.60, on the limit, and maize at 0.53.
- Single-axis trackers keep 0.61–0.70.
- Interspace keeps 0.56–0.72, depending on the pitch the crop's machinery needs.

**The F5 systems** (same run). They add 1,432 scenarios: semi-transparent overhead on 272 parcels, the overhead tracker on 267, semi-transparent tables over 310 existing orchards, and low overhead on 5 (Alpicat has few vegetable parcels).

| System | `R_low` | Meet the rule | LCOE €/MWh | NPV, median |
|---|---|---|---|---|
| Overhead, opaque | 0.66 | 59 % | 86 | −388 k€ |
| Overhead, semi-transparent | 0.76 | 88 % | 101 | −339 k€ |
| Overhead tracker, agricultural priority | 0.72 | 100 % | 75 | −211 k€ |
| Low overhead | 0.82 | 100 % | 70 | −114 k€ |
| Over existing rows, opaque | 0.82 | 95 % | 103 | −769 k€ |
| Over existing rows, semi-transparent | 0.89 | 99 % | 127 | −668 k€ |

- **Semi-transparent tables over the orchards** take 0.39 of the trees' light instead of 0.55. They become the best feasible scenario on 185 parcels, 93 keeping the opaque ones.
- **The tracker** meets the rule by tracking alone on all but 19 of its 534 scenarios. A single portrait module 5 m up at 7–9 m pitch takes 0.37 of the light, and the policy turns edge-on for at most 12 % of the crop's hours.
- **None of the F5 systems has a positive NPV** at 40 €/MWh. The parcels with a feasible scenario of positive NPV stay at 69 (9.4 MWp).

## 9. Limitations

- **Infinite rows.** The light coming in along the rows near their ends, the panels' reflections, and the crop's own canopy are left out. The reduction is that of the whole solar spectrum, taken as PAR's.
- **Response curves.** They are literature starting points with ±0.05 / ±30 % variants. Quality (fruit size and colour) is not modelled.
- **The declared crop** is the previous campaign's (FEGA publishes one year behind), and the dominant line of each recinto. Where nothing is declared, the land use stands in (FY is stone fruit, TA cereal). The product table maps codes to 14 crops; citrus, tropical fruit, aromatic herbs and the rest fall back to the land use until they get a profile.
- **Agricultural-priority tracking** chooses its hours by the beam on the ground, not by the crop's light saturation hour by hour. Its energy loss comes from a simple plane-of-array model, not from the tracking basis. The policy targets the parcel's buildable share, a little above the built one.
- **Semi-transparent modules** are costed at an estimate (0.25–0.50 €/Wp); no hail-net saving is counted.
- **Monte Carlo** `win_rate` is phase F6.
- **`fv_standard`** needs the parcel's own South-facing fixed field. Without it, `fv_ratio` is NaN and `it_2022` fails.
