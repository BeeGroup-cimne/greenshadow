# 7. Costs

Every plant is costed item by item from the PV catalogue
([`pv_catalogue.estimate_capex`](../../greenshadow/pv_catalogue.py),
[`pv_catalogue.estimate_opex`](../../greenshadow/pv_catalogue.py)). Each item
has a low, a central and a high value, a unit, a source and a date
(appendix). The planners report the central case and, for capex, LCOE and
NPV, the cheap and dear ends (`_low`, `_high`), which take the matching end of
every item at once. The full table of every system costed at a reference size
is [pv_catalogue_table.md](../pv_catalogue_table.md), built by
`helpers/build_catalogue_table.py`.

## Capital cost

    capex = modules · (1 + margin · k(P)) + inverter + structure + BOS
            + civil (+ labour · k(P)) + fence + monitoring + soft
    soft  = soft_fixed + soft_share · k(P) · (everything above)

- **Modules** are priced by technology (`module_topcon_mono`,
  `module_topcon_bifacial`, `module_full_black` for homes,
  `module_semi_transparent`), in €/Wp, plus the installer's margin.
- **Inverters** are priced in €/W AC: small strings up to 30 kW AC, large
  strings above.
- **Structure** depends on the system (`structure_*`). A roof that mixes
  mountings is costed by the share of its kWp on each.
- **BOS** covers cables, protections and the transformer station inside the
  plant (`bos_roof`, `bos_ground`).
- **Civil** is `civil_ground`, or `civil_overhead` under a cropped structure
  at least 2.1 m high; on roofs, work at height (`roof_works`) plus labour.
- **Fence** is costed per metre of perimeter, for PV fields and grazing.
- **Monitoring**: agrivoltaic plants get a microclimate station.
- **Soft costs** are permitting, engineering and management.
- **The grid connection** is not in the capex ([chapter 8](08_grid_connection.md)).

**Economies of scale.** The margin on modules, the labour and the soft-cost
share grow per Wp on a small plant:
`k(P) = (P / 100 kWp)^−b`, with `b` = 0.125 (0.10–0.15), clipped to 0.5–2
([`pv_catalogue.scale_factor`](../../greenshadow/pv_catalogue.py)).

![Capex by system](../images/manual/capex_by_system.png)

*Figure: capex by item of every system at its reference size, central, with
the low–high range of the total. Tick labels are coloured by kind. Source:
`pv_catalogue.describe_catalogue`.*

![Capex against size](../images/manual/capex_vs_size.png)

*Figure: central capex per Wp against the plant's size. A roof is costed
with all-black modules and the residential labour rate up to 30 kWp, so the
curve drops there. It drops again at 37.5 kWp (30 kW AC), where small string
inverters give way to large ones. Parcels are fenced at 0.5 MWp/ha. Source:
`pv_catalogue.estimate_capex`.*

**Against the Italian guidelines.** The 2022 guidelines put overhead
agrivoltaics over arable crops at about 1.6 times a fixed ground plant, and
low overhead over permanent crops at about 1.25. The catalogue gives:

<!-- BEGIN GENERATED: it_ratios -->
| System | Key | Capex €/Wp | Ratio to fixed | Italian guidelines |
|---|---|---|---|---|
| Overhead, arable crops | `apv_overhead` | 0.992 | 2.19 | 1.60 |
| Low overhead, permanent crops | `apv_overhead_low` | 0.707 | 1.56 | 1.25 |
| Ground-mounted fixed | `pv_fixed` | 0.452 | 1.00 | 1.00 |
<!-- END GENERATED: it_ratios -->

The order holds, but both overhead structures come out dearer relative to
the fixed plant than in the guidelines. The modules, which every system pays
alike, cost far less in 2026 than in 2022, so the structure and the site
works weigh more in the ratio. The catalogue's structure prices are the
guidelines' own ranges.

## Running cost

    opex = O&M · P · f_agri + insurance · capex + agronomic reports / their period

- **O&M** covers ground, trackers and roofs, in €/kWp/year. An agrivoltaic
  plant does not pay for weeding (`om_agrivoltaic_factor`).
- **Insurance** is a share of the capex each year.
- **Monitoring**: an agrivoltaic plant's agronomic report is costed per
  report plus per hectare, spread over its period.
- **Inverter replacement**: the inverters are replaced once, in year 13
  (12–15), at 70 % (50–100 %) of their first cost. This counts in the NPV and
  the LCOE like the O&M
  ([`pv_catalogue.inverter_replacement`](../../greenshadow/pv_catalogue.py)).

The values, their sources and dates are in the
[appendix](appendix_parameters.md). Most are starting estimates to calibrate
against partner quotes (plan question 4).
