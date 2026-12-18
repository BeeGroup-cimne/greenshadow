# 10. Compliance and selection

## Frameworks

Each agrivoltaic scenario is checked against the rules in `crops.yaml`
([`crop_light.compliance_flags`](../../greenshadow/crop_light.py),
`compliant_<framework>` columns). The thresholds are starting points: check
the texts in force before relying on them.

<!-- BEGIN GENERATED: frameworks -->
| Framework | What it is | Thresholds | Source |
|---|---|---|---|
| `user_40` | This project - at most 40 % of the parcel's production lost | `min_relative_production` 0.6 | – |
| `cat_2024` | Catalan technical instruction on agrivoltaics | `min_relative_production` 0.6; `max_land_loss_high` 0.15; `max_land_loss_low` 0.2; `high_clearance_m` 2.1 | cat_2024 |
| `it_2022` | Italian guidelines (MITE et al. 2022), requirements A and B; C for "advanced" | `min_agri_area_share` 0.7; `max_laor` 0.4; `min_fv_ratio` 0.6; `standard_efficiency` 0.2; `advanced_clearance_crop_m` 2.1; `advanced_clearance_livestock_m` 1.3 | it_guidelines_2022 |
| `din_91434` | DIN SPEC 91434 - category I (overhead) or II (interspace) | `max_land_loss_cat1` 0.1; `max_land_loss_cat2` 0.15; `min_relative_production` 0.66; `cat1_clearance_m` 2.1 | din_91434 |
<!-- END GENERATED: frameworks -->

The flags are judged on these quantities:
- **Relative production:** always `R_low`, the pessimistic one.
- **Land loss** (`land_loss_parcel_frac`): the share of the parcel that
  structures and machinery buffers take from farming.
- **`laor`:** the panels' ground cover over the parcel.
- **`fv_ratio`:** the scenario's energy over the parcel's own South-facing
  fixed field at the standard 20 % efficiency.

A PV field meets none of the frameworks.

## Choosing the scenario

The ranking itself does not change: each parcel's **best** scenario is the
one with the highest NPV (`criterion="npv"`; LCOE, IRR and LER are the
alternatives), and so is the best of each kind
([`parcel_pv.plan_parcel_pv_scenarios`](../../greenshadow/parcel_pv.py)).
`best_viable` says whether even the best beats leaving the parcel as it is.

A scenario is **feasible** when all three hold:
- it is agrivoltaic;
- it meets the 40 % rule on the pessimistic response;
- its land loss is within the limit of `land_loss_framework` (`cat_2024`).

The best feasible scenario is the parcel's **`best_compliant_*`**, with its
tables in the layer `ppv_best_compliant`. `npv_sacrificed_eur` is what keeping
the farm costs against the best PV field. `pareto` marks the scenarios that
no other beats on energy, `R_low` and NPV at once. The grid takes no part in
any of this ([chapter 8](08_grid_connection.md)).

![Pareto front](../images/manual/pareto_alpicat.png)

*Figure: every scenario of Alpicat's showcase parcel, energy against `R_low`,
coloured by NPV. Circles mark the Pareto front, crosses the feasible
scenarios. Source: `parcel_pv_scenarios.csv`.*

**The crop × system matrix**
([`parcel_pv.crop_system_matrix`](../../greenshadow/parcel_pv.py)) is for
information. It takes every crop of the catalogue under every agrivoltaic
system, direction and pitch it lists, on the run's typical parcel, and asks
which combinations keep the farm.

![Crop × system](../images/manual/crop_system_matrix_alpicat.png)

*Figure: `R_low` of each crop under each system, the best direction and pitch,
at Alpicat's median built share. Bold: within the 40 % rule. Source:
`parcel_pv_crop_system_matrix.csv`.*

## Visibility, beside the choice

Every scenario is reported with how visible it would be
([visibility.md](../visibility.md)): `visible_pct_1km` to
`visible_pct_20km`, the share of the land within that radius from which
the top of its structure (`height_m`: 1-2 m for a low fixed table, 3-4 m
for a tracker or a fence, 6 m for an overhead system) is seen by someone on
the ground, past the terrain, the trees and the buildings. The best gets
`best_visible_pct_*`. Like the grid connection it is information for whoever
selects among the sites; it changes no value and no choice here.

## Robustness: the win rate

A choice made at central costs and prices can flip when they move. Each of
the 200 Monte Carlo draws
([`parcel_pv.monte_carlo_draws`](../../greenshadow/parcel_pv.py)) takes one
value of each uncertainty for every scenario and parcel at once, as one
market would:
- a quantile of every cost range;
- an electricity price, triangular 30–40–54 €/MWh;
- a crop response, from central towards pessimistic.

NPV is linear in each, so it is moved, not recomputed
([`parcel_pv.win_rates`](../../greenshadow/parcel_pv.py)). A price draw
scales every scenario's own price by the draw over the fixed price, so
under capture prices the market moves but each profile keeps its value
relative to the others. `win_rate` is the
share of draws in which a scenario has the parcel's highest NPV.
`win_rate_compliant` is the same among the feasible scenarios.

![Win rate](../images/manual/win_rate_alpicat.png)

*Figure: win rate of each Alpicat parcel's best scenario, and of its best
feasible one among the feasible. Source: `parcel_pv.gpkg`, layer
`parcel_pv_best`.*
