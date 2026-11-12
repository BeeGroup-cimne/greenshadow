# -*- coding: utf-8 -*-
"""The manual (docs/manual/) is what helpers/build_manual.py makes of the code today (F7)."""

import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_manual", ROOT / "helpers" / "build_manual.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_manual_is_up_to_date():
    builder = _builder()
    problems = builder.check(builder.Context(builder.DEFAULT_ALPICAT, builder.DEFAULT_PRADAMANO,
                                            builder.DEFAULT_TYBAKIO))
    assert not problems, "run python helpers/build_manual.py:\n" + "\n".join(problems)


def test_every_system_has_a_card():
    builder = _builder()
    text = (builder.MANUAL / "04_parcel_systems.md").read_text(encoding="utf-8")
    for system in builder._parcel_systems():
        assert f"### `{system.key}`" in text
    text = (builder.MANUAL / "03_rooftop_systems.md").read_text(encoding="utf-8")
    for system in builder._roof_systems():
        assert f"### `{system.key}`" in text


def test_check_reports_a_stale_table(tmp_path, monkeypatch):
    builder = _builder()
    chapter = tmp_path / "99_test.md"
    chapter.write_text("<!-- BEGIN GENERATED: frameworks -->\nstale\n"
                       "<!-- END GENERATED: frameworks -->\n"
                       "![x](../images/manual/missing.png)\n", encoding="utf-8")
    monkeypatch.setattr(builder, "MANUAL", tmp_path)
    problems = builder.check(builder.Context(None))
    assert any("'frameworks' is out of date" in p for p in problems)
    assert any("missing.png does not exist" in p for p in problems)
