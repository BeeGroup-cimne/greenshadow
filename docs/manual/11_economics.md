# 11. Economics

Every parcel scenario is valued over the plant's life in real terms
([`parcel_pv.project_cashflows`](../../greenshadow/parcel_pv.py)), with the
assumptions of `Economics`:

<!-- BEGIN GENERATED: economics_defaults -->
| Parameter | Default |
|---|---|
| `electricity_price_eur_mwh` | 40.000 |
| `price_mode` | fixed |
| `price_escalation` | 0.000 |
| `discount_rate` | 0.060 |
| `lifetime_years` | 30 |
| `degradation_per_year` | 0.004 |
| `fixed_project_cost_eur` | 0.000 |
<!-- END GENERATED: economics_defaults -->

## Electricity price

By default every MWh sells at one fixed, configured price
(`electricity_price_eur_mwh`, `--price`). It stands for what a solar plant
captures on the market, not the year's mean price: in Spain in 2025 solar
captured just under 40 €/MWh.

With `price_mode="capture"` (`--price-mode capture`) each scenario earns its
own **capture price** instead: the day-ahead price of each hour, weighted by
what its mounting produces in that hour.

    p_capture = Σ_h p_h · P_h / Σ_h P_h

A plant that peaks at midday sells when every other plant does, and
captures less than one that produces in the morning and the evening. A
vertical bifacial fence on North-South rows faces East and West, and is the
clearest case.

The hourly profile `P_h` is the AC output of each orientation class at the
site's reference point. It is the same hourly simulation that gives the loss
factors ([chapter 6](06_losses.md)), and is written in
`site_loss_factors_parcels.csv`
([`site_factors.compute_site_loss_factors`](../../greenshadow/site_factors.py),
columns `capture_price_eur_mwh` and `baseload_price_eur_mwh`). A tent or a
plant with several faces takes the energy-weighted mean of its faces' prices.
Each scenario reports the price it is valued at (`price_eur_mwh`), next to
its `capture_price_eur_mwh`.

The prices are the ENTSO-E Transparency Platform's day-ahead prices for the
region's bidding zone ([`prices`](../../greenshadow/prices.py)):

<!-- BEGIN GENERATED: price_zones -->
| Zone | EIC code | Pilot |
|---|---|---|
| `ES` | `10YES-REE------0` | Catalonia (Alpicat) |
| `PT` | `10YPT-REN------W` | Alto Alentejo |
| `GR` | `10YGR-HTSO-----Y` | Crete (through the mainland zone) |
| `FR` | `10YFR-RTE------C` |  |
| `DE_LU` | `10Y1001A1001A82H` |  |
| `IT_NORD` | `10Y1001A1001A73I` | Friuli-Venezia Giulia |
| `IT_CNOR` | `10Y1001A1001A70O` |  |
| `IT_CSUD` | `10Y1001A1001A71M` |  |
| `IT_SUD` | `10Y1001A1001A788` |  |
| `IT_CALA` | `10Y1001C--00096J` |  |
| `IT_SICI` | `10Y1001A1001A75E` |  |
| `IT_SARD` | `10Y1001A1001A74G` |  |
<!-- END GENERATED: price_zones -->

There are two ways to get them:
- **The API**
  ([`prices.download_entsoe_prices`](../../greenshadow/prices.py)) needs a
  free security token, asked for on the platform once registered and put in
  `ENTSOE_API_KEY`. Each zone and year is cached in `{wd}/prices`.
- **A CSV exported from the platform's website**
  ([`prices.read_price_csv`](../../greenshadow/prices.py), `--price-csv`)
  needs no token.

Since October 2025 the day-ahead market clears in 15-minute periods. Every
series is averaged to the hour, in UTC. The prices are those of the weather
year, hour by hour. When they do not cover it, their mean by month and hour
of the day is used, which keeps the market's daily and seasonal shape but
loses the cloudy days.

Some things the capture price leaves out:
- The agricultural-priority tracking of `apv_overhead_tracking` changes its
  profile, but is valued on that of an ordinary tracker.
- The export cap is not priced.
- Roofs have no revenue, so the price does not apply to them.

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
