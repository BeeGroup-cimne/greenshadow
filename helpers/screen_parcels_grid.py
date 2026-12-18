# -*- coding: utf-8 -*-
"""
Parcels and grid of a mainland Portuguese municipality, end to end: the
declared fields (IFAP, through the Fields of the World GeoParquet), their
crops, the grid (OSM and E-REDES), and where each agricultural parcel's
nominal plant would connect (greenshadow.grid_connection.screen_parcels).
Irradiation needs terrain this region has no pipeline for yet; this is the
parcel and grid half.

    python helpers/screen_parcels_grid.py Avis --out /mnt/data2/greenshadow/results/Portugal/Avis \\
        [--year 2025] [--kwp-per-ha 1000] [--sizing max_production|export_cap]

The grid is clipped from the district's, built whole once under
--grid-dir/regions/ (grid_data.regional_grid) and shared with the pipelines.

Writes under --out: parcels/ (the fields' cache), grid/ (grid_data's layers),
screening.gpkg (layers parcels, connection_lines, connection_demand) and
screening_summary.txt.
"""

import argparse
import pathlib
import sys
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from greenshadow.grid_connection import GridConnector, screen_parcels  # noqa: E402
from greenshadow.grid_data import (  # noqa: E402
    clip_grid,
    load_portuguese_grid,
    portuguese_municipalities,
    portuguese_region,
    region_area,
    regional_grid,
    write_grid_data,
)
from greenshadow.parcel_sources import PortugalAdapter, agricultural_parcels  # noqa: E402

CRS = "EPSG:3763"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("municipality", help="concelho name, as E-REDES writes it (Avis)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--kwp-per-ha", type=float, default=1000.0)
    parser.add_argument("--sizing", default="max_production",
                        choices=("max_production", "export_cap"))
    parser.add_argument("--osm-dir", default="/mnt/data2/greenshadow/hypercadaster_ES/os_maps")
    parser.add_argument("--grid-dir", default="/mnt/data2/greenshadow/grid_capacity",
                        help="where the regions' grids and the E-REDES downloads are kept")
    parser.add_argument("--grid-refresh", action="store_true",
                        help="build the district's grid again, even if it is recent")
    args = parser.parse_args(argv)
    warnings.simplefilter("ignore")

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = pathlib.Path(args.grid_dir)
    towns = portuguese_municipalities(crs=CRS, cache_dir=cache)
    town = towns[towns["municipality"].str.lower() == args.municipality.lower()]
    if town.empty:
        parser.error(f"no municipality {args.municipality!r}")
    area = town.geometry.iloc[0]

    fields = PortugalAdapter().load(area, args.year, out / "parcels", CRS, area_crs=CRS)
    parcels = agricultural_parcels(fields)
    key, name, district = portuguese_region(area, towns)
    region = regional_grid(
        key, lambda: load_portuguese_grid(region_area(district), crs=CRS, osm_dir=args.osm_dir,
                                          cache_dir=cache),
        grid_data_dir=cache, inputs={"buffer_m": 15_000.0, "crs": CRS},
        refresh=args.grid_refresh, name=name)
    grid = clip_grid(region, area, 15_000.0, note=f"Clipped from the grid of {name}")
    write_grid_data(grid, out / "grid")

    connector = GridConnector(grid, country="PT")
    sites, lines, demand = screen_parcels(parcels, connector, kwp_per_ha=args.kwp_per_ha,
                                          sizing=args.sizing)
    published = demand[demand["available_mw"].notna()] if len(demand) else demand
    secondary = demand[demand["available_mw"].isna()] if len(demand) else demand
    path = out / "screening.gpkg"
    if path.exists():
        path.unlink()
    sites.to_file(path, layer="parcels", driver="GPKG")
    if len(lines):
        lines.to_file(path, layer="connection_lines", driver="GPKG")
    if len(demand):
        demand.to_file(path, layer="connection_demand", driver="GPKG")

    summary = [
        f"{args.municipality}: {len(fields)} declared fields, {len(parcels)} agricultural, "
        f"{len(sites)} screened ({sites['peak_kwp'].sum() / 1000:.0f} MWp at "
        f"{args.kwp_per_ha:g} kWp/ha, {args.sizing})",
        "Crops: " + ", ".join(f"{k} {v}" for k, v in
                              parcels["crop_group"].fillna("none").value_counts().items()),
        f"Grid: {grid.summary()}",
        "Levels: " + ", ".join(f"{k} {v}" for k, v in sites["grid_level"].value_counts().items()),
        f"Connected each on its own (each sees a node's whole room): "
        f"{sites['connected_kw'].sum() / 1000:.1f} MW; claiming capacity in turn, cheapest "
        f"connection first: {sites['seq_connected_kw'].sum() / 1000:.1f} MW",
        f"Nominal plants capped at the largest MV plant: {int(sites['nominal_capped'].sum())}",
        "Demand on the substations that publish capacity (unconstrained, every parcel built):",
        published.drop(columns="geometry").round(2).to_string(index=False)
        if len(published) else "-",
        f"Demand on {len(secondary)} MV/LV transformer stations (capacity not published): "
        f"{secondary['requested_mw'].sum():.1f} MW from {int(secondary['n_sites'].sum())} parcels",
        "", "Sources:", *grid.sources,
        f"Fields: IFAP iSIP {args.year} via Fields of the World (source.coop), HCAT crops",
    ]
    (out / "screening_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
