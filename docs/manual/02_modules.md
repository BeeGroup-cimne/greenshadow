# 2. Modules

The PV catalogue (`greenshadow/data/pv_catalogue_2026.yaml`, read by
[`pv_catalogue.load_catalogue`](../../greenshadow/pv_catalogue.py)) separates
**what a module is made of** from **how big it is**. A technology gives the
efficiency, the bifaciality, the light the module lets through, the
temperature coefficient, the light-induced degradation and the cost key. A
format gives the size and the power.

## Technologies

<!-- BEGIN GENERATED: module_technologies -->
| Key | Technology | Efficiency | Bifaciality | Transmittance | γ %/K | LID | Cost key | Use |
|---|---|---|---|---|---|---|---|---|
| `topcon_mono` | n-type TOPCon, glass-backsheet, opaque | 0.230 (0.225–0.235) | 0.00 | 0.00 | -0.30 | 0.010 (0.005–0.015) | `module_topcon_mono` | Roofs, fixed ground mounts |
| `topcon_bifacial` | n-type TOPCon, glass-glass, bifacial | 0.230 (0.225–0.235) | 0.80 (0.75–0.85) | 0.02 | -0.30 | 0.010 (0.005–0.015) | `module_topcon_bifacial` | Ground, trackers, overhead, vertical fences |
| `semi_transparent_20` | Glass-glass with spaced cells, 20 % transmittance | 0.184 (0.180–0.188) | 0.70 (0.60–0.80) | 0.20 | -0.30 | 0.010 (0.005–0.015) | `module_semi_transparent` | Overhead agrivoltaics over light-demanding crops |
| `semi_transparent_30` | Glass-glass with spaced cells, 30 % transmittance | 0.161 (0.158–0.164) | 0.70 (0.60–0.80) | 0.30 | -0.30 | 0.010 (0.005–0.015) | `module_semi_transparent` | Overhead agrivoltaics over light-demanding crops |
| `semi_transparent_40` | Glass-glass with spaced cells, 40 % transmittance | 0.138 (0.135–0.141) | 0.70 (0.60–0.80) | 0.40 | -0.30 | 0.010 (0.005–0.015) | `module_semi_transparent` | Overhead agrivoltaics over light-demanding crops |
<!-- END GENERATED: module_technologies -->

- **Opaque TOPCon** (`topcon_mono`) is the reference module. The planners'
  `module_efficiency` is its efficiency, and every other technology is
  scaled against it
  ([`parcel_pv._efficiency_scale`](../../greenshadow/parcel_pv.py)).
- **Bifacial glass-glass** (`topcon_bifacial`) is used on trackers, overhead
  structures and vertical fences. The system adds its rear-side gain: a
  `bifacial_gain` on the front's irradiation for tilted tables, and the
  `bifaciality` of the rear face for a vertical fence
  ([chapter 4](04_parcel_systems.md)).
- **Semi-transparent** modules (`semi_transparent_20/30/40`) space their
  cells so that τ of the light passes between them:
  - the module makes `1 − τ` of the opaque one's power, since its efficiency
    is the opaque one's times `1 − τ`;
  - the light tracer lets τ through each panel the sun crosses
    ([chapter 9](09_crop_light_and_yield.md)).

  Only `semi_transparent_30` is used by the default systems.

![Semi-transparent cells](../images/manual/semi_transparent_cells.svg)

*Figure: the cells of one 2382 × 1134 mm module, drawn so that the glass
between them is τ of the area. Source: catalogue technologies.*

## Formats

<!-- BEGIN GENERATED: module_formats -->
| Format | Length mm | Width mm | Area m² | Power Wp | Cells | Segment | Replaces | Enabled |
|---|---|---|---|---|---|---|---|---|
| `1762x1134` | 1,762 | 1,134 | 2.00 | 462 (450–475) | 48 x 210R (or 54 x 182) | residential | 1.78x1.14 | yes |
| `2278x1134` | 2,278 | 1,134 | 2.58 | 590 (580–600) | 72 x 182 | commercial and ground | 2.20x1.14 | yes |
| `2382x1134` | 2,382 | 1,134 | 2.70 | 632 (620–645) | 66 x 210R | ground and agrivoltaics (2023 standard format) | 2.30x1.14 | yes |
| `1722x1134` | 1,722 | 1,134 | 1.95 | 437 (430–445) | 54 x 182 | residential (older) | – | no |
| `2384x1303` | 2,384 | 1,303 | 3.11 | 700 (690–715) | 66 x 210 | utility (heavy for roofs and overhead structures) | – | no |
<!-- END GENERATED: module_formats -->

The roof planner tries 2382, 2278 and 1762 × 1134 mm modules and keeps, for
each building, the one that yields most. Most of Alpicat's roofs end up with the
1762 mm module, the residential format. The parcel planner lays out the
2382 × 1134 mm one
([`dimensionate.DEFAULT_MODULES`](../../greenshadow/dimensionate.py)).

![Module formats to scale](../images/manual/module_formats.svg)

*Figure: the catalogue's formats drawn to scale, with their central power.
Source: catalogue formats.*

![Power by format and technology](../images/manual/module_power.png)

*Figure: module power by format and technology. The bars are central values
and the whiskers the low–high range. A technology's power is the format's
power scaled by its efficiency over the reference module's. Source: catalogue
formats and technologies.*
