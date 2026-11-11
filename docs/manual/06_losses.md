# 6. Losses

The planners turn a module's annual plane-of-array irradiation into the
energy delivered at the connection point through a chain of losses
([pv_losses.md](../pv_losses.md),
[`site_factors.loss_chain`](../../greenshadow/site_factors.py)):

    E = H_poa · A · η_STC · (1 − l_soiling) · f_IAM · f_temp · (1 − l_LID) · (1 − l_mismatch)
        · (1 − l_dc_cable) · η_inv · (1 − l_clip) · (1 − l_ac_cable) · availability
        · (1 − l_transformer) · (1 − l_mv_line)            (the last two only above 100 kW AC)

The product of the factors is the scenario's `pr_equivalent`. The terms are
of three kinds.

- **Constant terms** come from the catalogue, each with low, central and high
  values (appendix): soiling, LID, mismatch, inverter efficiency by class,
  availability, transformer and MV line.
- **Per-site terms** are worked out once per run from the hourly weather on
  an unshaded panel of each orientation class
  ([`site_factors.compute_site_loss_factors`](../../greenshadow/site_factors.py)):
  - incidence-angle losses (pvlib's physical IAM on the beam, Marion's
    integral on the diffuse);
  - temperature (PVsyst cell model, with (Uc, Uv) by mounting);
  - clipping above the inverter at DC/AC 1.25;
  - the annual I²R ratio that scales the cable losses.
- **The connection line's loss** is reported with the precomputed connection,
  but not applied to the value ([chapter 8](08_grid_connection.md)).

With the catalogue's constant site factors, which stand in for any site
without weather, the chain is worth:

<!-- BEGIN GENERATED: loss_chain_fallback -->
| Loss | Fixed, monofacial | Bifacial | Tracker |
|---|---|---|---|
| soiling | 3.00% | 3.00% | 3.00% |
| iam | 3.00% | 3.00% | 3.00% |
| temperature | 5.00% | 5.00% | 5.00% |
| lid | 1.00% | 1.00% | 1.00% |
| mismatch | 1.00% | 1.50% | 1.00% |
| dc cable | 0.83% | 0.83% | 0.83% |
| inverter | 1.70% | 1.70% | 1.70% |
| clipping | 0.50% | 0.50% | 0.50% |
| ac cable | 0.60% | 0.60% | 0.60% |
| availability | 1.00% | 1.00% | 1.50% |
| transformer | 1.25% | 1.25% | 1.25% |
| mv line | 0.30% | 0.30% | 0.30% |
| **PR equivalent** | **0.823** | **0.819** | **0.819** |
<!-- END GENERATED: loss_chain_fallback -->

With Alpicat's 2023 weather, for the main mountings of a parcel plant:

![Loss waterfall](../images/manual/loss_waterfall_alpicat.png)

*Figure: energy left after each term, from 100 % of the POA times the
module's STC efficiency to the connection point, for an 800 kW AC agricultural
plant (3 % soiling). Source: `site_loss_factors_parcels.csv` and
`site_factors.loss_chain`.*

## Temperature

The cell temperature is the PVsyst model's,
`T_c = T_air + G (α (1 − η)) / (U_c + U_v · wind)`, with the thermal class
of the mounting:
- free-standing racks and trackers;
- semi-integrated modules flush with a roof, which are poorly ventilated;
- integrated modules.

`f_temp` is the irradiance-weighted mean of `1 + γ (T_c − 25)`.

![Cell temperature](../images/manual/cell_temperature_alpicat.png)

*Figure: distribution of the cell temperature of a South 30° panel over the
hours it produces, weighted by irradiance, for the two thermal classes. Source:
ERA5-Land 2023 at Alpicat, pvlib `pvsyst_cell`, catalogue (Uc, Uv).*

## Clipping

With 1.25 kWp of modules per kW of inverter, the inverter caps the few hours
when the array gives more than its rating. Those hours carry little energy.

![Clipping](../images/manual/clipping_alpicat.png)

*Figure: the hourly DC power of a South 30° array, sorted, against the
inverter's limit. Source: Alpicat 2023 weather.*

## Cables

The DC and AC cables are sized to a target loss at rated power: 1.5 % DC and
1 % AC. Over the year they lose that times the annual I²R ratio `Σp²/Σp` of
the hourly power, about 0.5 for a fixed array
([`site_factors.annual_i2r_ratio`](../../greenshadow/site_factors.py)).
[`site_factors.cable_loss`](../../greenshadow/site_factors.py) and
[`site_factors.size_cable`](../../greenshadow/site_factors.py) give the loss
and the voltage drop of a given run.

![Cable loss](../images/manual/cable_loss.png)

*Figure: Joule loss at rated power against length and section, for a DC string
and a three-phase LV feeder. Source: `site_factors.cable_loss`, the catalogue's
copper resistivity at operating temperature.*
