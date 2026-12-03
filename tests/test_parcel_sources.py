# -*- coding: utf-8 -*-
"""The parcel schema, its adapters, HCAT crops, and Portugal's grid (phase F4b)."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, box

from greenshadow.crop_light import load_crop_catalogue
from greenshadow.grid_connection import GridConnector, screen_parcels
from greenshadow.grid_data import (GridData, LINE_COLUMNS, NODE_COLUMNS, _quarter,
                                   eredes_capacity_nodes, eredes_substation_load,
                                   name_similarity)
from greenshadow.parcel_pv import _declared_crop
from greenshadow.parcel_sources import (FiboaAdapter, PARCEL_COLUMNS, agricultural_parcels,
                                        hcat_crop)

CRS = "EPSG:3763"


@pytest.mark.parametrize("code,expected", [
    (3301010400, ("cereal", True, False)),        # barley
    (3301010600, ("maize", True, False)),
    (3301020600, ("grain_legumes", True, False)),  # peas
    (3302000000, ("grazing", True, False)),        # permanent pasture
    (3306060000, ("grazing", True, False)),        # oak: montado
    (3306050000, (None, False, False)),            # eucalyptus
    (3303050000, ("olive", True, True)),
    (3303010200, ("apple_pear", True, True)),
    (3303011100, ("stone_fruit", True, True)),     # peach
    (3303040000, (None, True, True)),              # citrus, no profile
    (3301110000, (None, True, False)),             # fallow
    ("3303030100", ("almond", True, True)),
    (None, (None, False, False)),
    (pd.NA, (None, False, False)),
])
def test_hcat_crop(code, expected):
    assert hcat_crop(code) == expected


def test_every_hcat_crop_is_in_the_catalogue():
    from greenshadow.parcel_sources import HCAT_MAPPING_PATH
    table = pd.read_csv(HCAT_MAPPING_PATH, dtype=str, keep_default_na=False)
    assert set(table.crop) - {""} <= set(load_crop_catalogue().crops)


@pytest.fixture
def fiboa_file(tmp_path):
    """Three fields in fiboa columns, one of them outside the area."""
    fields = gpd.GeoDataFrame({
        "id": ["a", "b", "c"],
        "crop:code": ["101", "75", "3"],
        "hcat:code": [3303050000, 3306050000, 3301010400],
        "hcat:name": ["olive_plantations", "eucalyptus", "barley"],
        "metrics:area": [1e4, 2e4, 3e4],
    }, geometry=[box(-7.9, 39.0, -7.899, 39.001), box(-7.89, 39.0, -7.889, 39.001),
                 box(-7.0, 39.0, -6.999, 39.001)], crs=4326)
    path = tmp_path / "fields.parquet"
    fields.to_parquet(path, write_covering_bbox=True)
    return path


def test_fiboa_adapter(fiboa_file, tmp_path):
    pytest.importorskip("duckdb")
    adapter = FiboaAdapter(str(fiboa_file), "fiboa:test", country="XX")
    area = box(-7.95, 38.95, -7.85, 39.05)
    fields = adapter.load(area, 2025, workdir=tmp_path / "cache", crs=CRS)
    assert sorted(fields["id"]) == ["a", "b"]
    assert set(PARCEL_COLUMNS) <= set(fields.columns)
    by_id = fields.set_index("id")
    assert by_id.at["a", "crop_group"] == "olive" and by_id.at["a", "is_permanent_crop"]
    assert not by_id.at["b", "is_agricultural"]
    assert by_id.at["a", "parcel_id"] == "XX-2025-a"
    assert by_id.at["a", "land_use_source"] == "fiboa:test"
    assert fields.crs == CRS
    assert list(agricultural_parcels(fields)["id"]) == ["a"]
    # The second call reads the cache.
    assert len(adapter.load(area, 2025, workdir=tmp_path / "cache", crs=CRS)) == 2


def test_agricultural_parcels_needs_a_schema():
    with pytest.raises(KeyError):
        agricultural_parcels(gpd.GeoDataFrame({"x": [1]}, geometry=[box(0, 0, 1, 1)]))


def test_schema_parcels_take_their_crop_group():
    catalogue = load_crop_catalogue()
    parcel = pd.Series({"crop_group": "olive", "crop_source": "declaration",
                        "land_use_code": "101"})
    assert _declared_crop(parcel, catalogue) == (catalogue.crops["olive"], "declaration")
    unknown = pd.Series({"crop_group": None, "land_use_code": "999"})
    crop, source = _declared_crop(unknown, catalogue)
    assert crop.fallback and source == "land_use"
    # SIGPAC parcels with a declaration still go by the product code.
    sigpac = pd.Series({"uso_sigpac": "TA", "declared_product": 5.0, "crop_group": "cereal"})
    assert _declared_crop(sigpac, catalogue)[0].key == "cereal"


# ------------------------------------------------------------ Portugal's grid

def _substations():
    frame = gpd.GeoDataFrame({
        "osm_id": ["osm:way/1", "osm:way/2", "osm:way/3"],
        "kind": ["primary_substation", "primary_substation", "secondary_substation"],
        "substation": ["distribution"] * 3,
        "voltages_kv": ["60;30", "60;15", ""],
        "name": ["Subestação do Maranhão", "Subestação de Avis", "PT 123"],
        "operator": ["E-REDES"] * 3,
    }, geometry=[box(0, 0, 50, 50), box(9000, 0, 9050, 50), box(500, 500, 510, 510)], crs=CRS)
    return frame


def _municipalities():
    return gpd.GeoDataFrame({"municipality_code": ["1203"], "municipality": ["Avis"]},
                            geometry=[box(-1000, -1000, 10000, 10000)], crs=CRS)


def _record(name, mt30="-", mt15="-", at="0", quarter="3T2026"):
    return {"codigo": f"C-{name}", "instalacao": name, "concelho": "Avis",
            "tipo_de_instalacao": "SE AT",
            "capacidade_de_recepcao_mt_30kv_mva_ultimo_trimestre": mt30,
            "capacidade_de_recepcao_mt_15kv_mva_ultimo_trimestre": mt15,
            "capacidade_de_recepcao_mt_10kv_mva_ultimo_trimestre": "-",
            "capacidade_de_recepcao_at_mva_ultimo_trimestre": at,
            "capacidade_de_recepcao_mt_30kv_mva_rari": "9",
            "potencia_de_ligacao_ligado_mva_ultimo_trimestre": "12.5",
            "potencia_de_ligacao_comprometido_mva_ultimo_trimestre": "1",
            "potencia_de_ligacao_em_confirmacao_mva_ultimo_trimestre": "0.5",
            "data_ultimo_trimestre": quarter}


def test_eredes_nodes_are_placed_by_name():
    records = [_record("MARANHÃO", mt30="4", at="6.9"), _record("AVIS", mt15="0"),
               _record("NOWHERE", mt30="3")]
    nodes, report = eredes_capacity_nodes(records, _substations(), _municipalities())
    assert report.matched.tolist() == [True, True, False]
    rows = nodes.set_index("node_id")
    assert rows.at["EREDES:C-MARANHÃO@30", "available_mw"] == 4.0
    assert rows.at["EREDES:C-MARANHÃO@60", "available_mw"] == 6.9
    assert rows.at["EREDES:C-MARANHÃO@30", "osm_id"] == "osm:way/1"
    assert rows.at["EREDES:C-MARANHÃO@30", "admitted_pending_mw"] == 1.5
    assert rows.at["EREDES:C-AVIS@15", "zero_node"]
    assert rows.at["EREDES:C-AVIS@15", "capacity_date"] == "2026-Q3"
    assert "EREDES:C-AVIS@30" not in rows.index   # "-": no 30 kV busbar
    assert rows.at["EREDES:C-MARANHÃO@30", "geometry"].equals(Point(25, 25))


def test_eredes_substation_load():
    load = eredes_substation_load([
        {"ano": "2024", "codigo_da_instalacao": "C-MARANHÃO", "tensao": "60/30",
         "disponibilidade": 9.0, "carga_natural": 1.0, "potencia_instalada": 20.0},
        {"ano": "2025", "codigo_da_instalacao": "C-MARANHÃO", "tensao": "60/30",
         "inverno_verao": "Inverno", "disponibilidade": 1.5, "carga_natural": 16.4,
         "potencia_instalada": 20.0},
        {"ano": "2025", "codigo_da_instalacao": "C-MARANHÃO", "tensao": "60/30",
         "inverno_verao": "Verão", "disponibilidade": 0.0, "carga_natural": 17.9,
         "potencia_instalada": 20.0},
        {"ano": "2025", "codigo_da_instalacao": "C-AVIS", "tensao": "60/30/15",
         "inverno_verao": "Inverno", "disponibilidade": 3.0, "carga_natural": 6.0,
         "potencia_instalada": 10.0},
    ])
    # The latest year, the worse season.
    assert load["C-MARANHÃO"]["demand_available_mw"] == 0.0
    assert load["C-MARANHÃO"]["demand_occupied_mw"] == 17.9
    assert load["C-MARANHÃO"]["mv_kv"] == (30.0,) and load["C-AVIS"]["mv_kv"] == (30.0, 15.0)

    records = [_record("MARANHÃO", mt30="4", at="6.9"), _record("AVIS", mt15="0")]
    nodes, _ = eredes_capacity_nodes(records, _substations(), _municipalities(), load=load)
    rows = nodes.set_index("node_id")
    assert rows.at["EREDES:C-MARANHÃO@30", "demand_available_mw"] == 0.0
    assert rows.at["EREDES:C-MARANHÃO@30", "rating_mva"] == 20.0
    assert rows.at["EREDES:C-MARANHÃO@30", "demand_date"] == "2025"
    assert np.isnan(rows.at["EREDES:C-MARANHÃO@60", "demand_available_mw"])   # HV side
    # Avis publishes no 30 kV room ("-"), but its transformers feed 30 kV.
    assert np.isnan(rows.at["EREDES:C-AVIS@30", "available_mw"])
    assert rows.at["EREDES:C-AVIS@30", "demand_available_mw"] == 3.0
    assert rows.at["EREDES:C-AVIS@15", "demand_available_mw"] == 3.0


def test_quarter_and_names():
    assert _quarter("3T2026") == "2026-Q3" and _quarter("2025") == "2025"
    assert name_similarity("MARANHÃO", "Subestação do Maranhão") == 1.0


# ------------------------------------------------------------ screening

def _grid():
    nodes = []
    for node_id, kind, kv, x, mw in (("A@30", "primary_substation", 30.0, 0, 3.0),
                                     ("B@15", "primary_substation", 15.0, 6000, 0.0),
                                     ("pt", "secondary_substation", np.nan, 300, np.nan)):
        row = dict.fromkeys(NODE_COLUMNS)
        row.update(node_id=node_id, kind=kind, voltage_kv=kv,
                   voltage_level="MV" if kind == "primary_substation" else "MV/LV",
                   name=node_id, available_mw=mw, zero_node=mw == 0, geometry=Point(x, 0))
        nodes.append(row)
    nodes = gpd.GeoDataFrame(nodes, columns=list(NODE_COLUMNS), crs=CRS)
    lines = gpd.GeoDataFrame({c: [] for c in LINE_COLUMNS if c != "geometry"},
                             geometry=[], crs=CRS)
    return GridData(nodes=nodes, lines=lines)


def test_screen_parcels():
    parcels = gpd.GeoDataFrame({"parcel_id": ["small", "p1", "p2", "tiny"]}, geometry=[
        box(250, 0, 300, 40), box(1000, 0, 1300, 200), box(3000, 0, 3150, 100),
        box(0, 0, 10, 10)], crs=CRS)
    sites, lines, demand = screen_parcels(parcels, GridConnector(_grid(), country="PT"))
    assert "tiny" not in set(sites.parcel_id)                  # under 2,000 m2
    by_id = sites.set_index("parcel_id")
    assert by_id.at["small", "grid_level"] == "LV"
    assert by_id.at["small", "connection_node_id"] == "pt"
    assert by_id.at["p1", "grid_level"] == "MV"
    # Claiming capacity in turn, A's 3 MW are never exceeded.
    taken = sites.groupby("seq_connection_node_id")["seq_connected_kw"].sum()
    assert taken.get("A@30", 0) <= 3000 + 1e-6
    assert set(lines.parcel_id) >= {"small", "p1", "p2"}
    # Unconstrained, the demand on each node against what it publishes.
    row = demand.set_index("node_id").loc["A@30"]
    assert row.requested_mw > 3.0 and row.unmet_mw == pytest.approx(row.requested_mw - 3.0)
    huge = gpd.GeoDataFrame({"parcel_id": ["huge"]}, geometry=[box(0, 2000, 2000, 4000)], crs=CRS)
    big, _, _ = screen_parcels(huge, GridConnector(_grid()))
    assert big.nominal_capped.iat[0] and big.p_ac_kw.iat[0] == pytest.approx(7500.0)
    assert big.grid_level.iat[0] == "MV"
    capped, _, _ = screen_parcels(parcels, GridConnector(_grid()), sizing="export_cap")
    assert (capped.grid_level != "MV").all()
