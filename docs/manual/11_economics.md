# 11. Economics

Every parcel scenario is valued over the plant's life in real terms
([`parcel_pv.project_cashflows`](../../greenshadow/parcel_pv.py)), with the
assumptions of `Economics`:

<!-- BEGIN GENERATED: economics_defaults -->
| Parameter | Default |
|---|---|
| `electricity_price_eur_mwh` | 40.000 |
| `price_escalation` | 0.000 |
| `discount_rate` | 0.060 |
| `lifetime_years` | 30 |
| `degradation_per_year` | 0.004 |
| `fixed_project_cost_eur` | 0.000 |
<!-- END GENERATED: economics_defaults -->

## Cash flows

Year 0 is the capex. Each year `t` = 1 … N then carries:

    CF_t = E · (1 − d)^(t−1) · p · (1 + e)^(t−1) − opex − one-off_t + Δagri

- `E` is the first year's energy, after the loss chain.
- `d` is the yearly degradation.
- `p` is the electricity price and `e` its real escalation.
- The one-off cost is the inverters' replacement in its year.
- `Δagri` is what the farm earns with the plant minus what the parcel earns
  today. It is negative for a PV field, which ends the farming, and small
  for an agrivoltaic plant that keeps it.

From the cash flows:

    NPV  = −capex + Σ CF_t / (1 + r)^t
    IRR  : the rate at which NPV = 0
    LCOE = (capex + Σ (opex + one-off_t) / (1 + r)^t) / Σ E_t / (1 + r)^t
    payback: the first year the cumulative cash flow turns positive

The LCOE leaves out the farm. The `ler` criterion ranks by the land
equivalent ratio: the scenario's energy over the parcel's best PV field's,
plus `R`.

![Cash flows](../images/manual/cashflows.png)

*Figure: yearly cash flows of the catalogue's 1 MWp fixed PV field at a
round yield, with the cumulative discounted sum. Source: `describe_catalogue`
reference costs, `project_cashflows`, `Economics()` defaults.*

<!-- BEGIN GENERATED: cashflow_example -->
| Item | Value |
|---|---|
| Capex | 452 k€ |
| Running cost | 12.6 k€/year |
| Inverter replacement | 14 k€ in year 13 |
| Energy, year 1 | 1,650 MWh |
| NPV | 240 k€ |
| IRR | 10.74% |
| LCOE | 29.0 €/MWh |
| Payback | 8.6 years |
<!-- END GENERATED: cashflow_example -->

**Roofs** are valued without self-consumption (decision of 2026-11-09):
[`rooftop_economics.value_rooftop_scenarios`](../../greenshadow/rooftop_economics.py)
gives capex, opex and LCOE, with no NPV and no load profiles. The plan's
figure of self-consumption against power is therefore not drawn.

## LCOE by system

![LCOE by system](../images/manual/lcoe_by_system_alpicat.png)

*Figure: LCOE of every Alpicat scenario by system (boxes: quartiles;
whiskers: 1.5 × the interquartile range), against figure 14 of the Italian
guidelines: 55–69 €/MWh for fixed ground PV and 73–93 for agrivoltaics, at
2022 prices. Source: `parcel_pv_scenarios.csv`.*

Module prices have fallen since 2022, so the levels are lower. The order
still holds, and so does the agrivoltaic premium. That premium is highest
for the 4.5 m overhead structures and low for interspace and vertical rows,
which cost about what a PV field does.
