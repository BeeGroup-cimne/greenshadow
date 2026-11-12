# -*- coding: utf-8 -*-
"""Mainland Portugal's area and LiDAR sources (greenshadow.pt_data). Offline."""

import json
import os

import laspy
import numpy as np
import pytest
from shapely.geometry import box

from greenshadow import pt_data


class _Session:
    def __init__(self):
        self.params = None

    def get(self, url, params, timeout):
        self.params = params
        feature = {"type": "Feature", "properties": {
            "dtmnfr": "120305", "freguesia": "Ervedal", "designacao_simplificada": "Ervedal",
            "municipio": "Avis", "area_ha": 3807.48},
            "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1000, 0], [1000, 1000],
                                                             [0, 1000], [0, 0]]]}}
        text = json.dumps({"type": "FeatureCollection", "features": [feature]})
        return type("R", (), {"text": text, "status_code": 200,
                              "raise_for_status": lambda self: None})()


def test_caop_area(tmp_path):
    session = _Session()
    place = pt_data.caop_area("Avis", "Ervedal", session=session, cache_dir=tmp_path)
    assert "designacao_simplificada='Ervedal'" in session.params["where"]
    assert place["code"].iloc[0] == "120305" and place.geometry.area.iloc[0] == 1e6
    assert str(place.crs) == pt_data.PT_CRS
    pt_data.caop_area("Avis", "120305", session=session)
    assert "dtmnfr='120305'" in session.params["where"]
    # Cached: no session needed.
    assert pt_data.caop_area("Avis", "Ervedal", cache_dir=tmp_path)["code"].iloc[0] == "120305"


def _laz(path, x0, y0, size=100.0):
    header = laspy.LasHeader(point_format=6, version="1.4")
    header.scales = (0.01, 0.01, 0.01)
    header.offsets = (x0, y0, 0.0)
    las = laspy.LasData(header)
    las.x = np.array([x0, x0 + size])
    las.y = np.array([y0, y0 + size])
    las.z = np.array([100.0, 101.0])
    las.write(path)


def test_laz_index_and_coverage(tmp_path):
    _laz(tmp_path / "LAZ-163556-a.laz", 0, 0)
    _laz(tmp_path / "other_name.laz", 100, 0)
    _laz(tmp_path / "far.laz", 5000, 5000)
    paths, coverage = pt_data.laz_paths_over(box(0, 0, 200, 100), tmp_path)
    assert sorted(os.path.basename(p) for p in paths) == ["LAZ-163556-a.laz", "other_name.laz"]
    assert coverage == pytest.approx(1.0)
    _, half = pt_data.laz_paths_over(box(0, 0, 400, 100), tmp_path)
    assert half == pytest.approx(0.5)
    assert (tmp_path / "laz_index.json").exists()
    assert len(pt_data.laz_index(tmp_path)) == 3        # from the index file


def test_download_needs_the_downloader_and_an_account(tmp_path, monkeypatch):
    monkeypatch.delenv(pt_data.DOWNER_VARIABLE, raising=False)
    with pytest.raises(FileNotFoundError, match="dgtcd_downer"):
        pt_data.download_dgt_lidar(box(0, 0, 10, 10), tmp_path)
    downer = tmp_path / "dgtcd_downer.py"
    downer.write_text("def download(**kw): return {}\n")
    monkeypatch.delenv(pt_data.USERNAME_VARIABLE, raising=False)
    with pytest.raises(RuntimeError, match=pt_data.USERNAME_VARIABLE):
        pt_data.download_dgt_lidar(box(0, 0, 10, 10), tmp_path, downer=str(downer))


def test_download_runs_the_downloader(tmp_path, monkeypatch):
    """A stand-in dgtcd_downer: the password reaches it through the environment only."""
    downer = tmp_path / "tool" / "dgtcd_downer.py"
    downer.parent.mkdir()
    downer.write_text(
        "import json, os, sys\n"
        "def download(bbox, username, password, collections, output_dir, delay, workers):\n"
        "    assert password == 'secret' and 'secret' not in ' '.join(sys.argv)\n"
        "    with open(os.path.join(output_dir, 'args.json'), 'w') as f:\n"
        "        json.dump({'bbox': bbox, 'collections': collections}, f)\n"
        "    return {'downloaded': 1, 'skipped': 0, 'failed': 0}\n")
    monkeypatch.setenv(pt_data.USERNAME_VARIABLE, "me@mail.pt")
    monkeypatch.setenv(pt_data.PASSWORD_VARIABLE, "secret")
    out = tmp_path / "laz"
    result = pt_data.download_dgt_lidar(box(-80000, -60000, -70000, -50000), out,
                                        buffer_m=500, downer=str(downer))
    assert result == {"downloaded": 1, "skipped": 0, "failed": 0}
    args = json.loads((out / "args.json").read_text())
    lon0, lat0, lon1, lat1 = args["bbox"]
    assert -9.5 < lon0 < lon1 < -6 and 37 < lat0 < lat1 < 42 and args["collections"] == ["LAZ"]


def test_pipeline_area_file_and_missing_lidar(tmp_path):
    import geopandas as gpd
    from greenshadow.pipelines.portugal import PortugalAreaPipeline, PortugalConfig

    area = tmp_path / "Maranhao_test.gpkg"
    gpd.GeoDataFrame(geometry=[box(-20000, -70000, -19000, -69000)],
                     crs=pt_data.PT_CRS).to_file(area, driver="GPKG")
    config = PortugalConfig(wd=str(tmp_path), year=2023, area_path=str(area),
                            download_lidar=False, aoi_buffer_m=100.0)
    pipeline = PortugalAreaPipeline("Avis", config)
    assert pipeline.name == "Maranhao_test"
    assert -9 < pipeline.area().centroid.x < -7
    with pytest.raises(FileNotFoundError, match="cover 0%"):
        pipeline.build_terrain(pipeline.area())
    # With LAZ covering the area and its buffer they are found.
    _laz(tmp_path / "lidar_dgt.laz", -20200, -70200, size=1400)
    (tmp_path / "lidar_dgt").mkdir()
    (tmp_path / "lidar_dgt.laz").rename(tmp_path / "lidar_dgt" / "tile.laz")
    assert len(pipeline._laz_paths()) == 1
