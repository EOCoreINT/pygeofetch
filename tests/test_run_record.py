"""pygeofetch.utils.run_record: results.json, numbered figures, checks, raster helpers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pygeofetch.utils.run_record import RunRecord, read_raster, write_geotiff


def test_record_writes_the_file_every_time(tmp_path):
    run = RunRecord(tmp_path, show=False)
    assert run.record("relief_m", 310, "m") == 310
    data = json.loads((tmp_path / "results.json").read_text())
    assert data == {"values": {"relief_m": {"value": 310, "unit": "m"}}, "figures": {}}
    assert run.get("relief_m") == 310 and run.get("missing", "x") == "x"
    assert (tmp_path / "figures").is_dir() and (tmp_path / "outputs").is_dir()


def test_figures_keep_their_number(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    run = RunRecord(tmp_path, show=False)
    p1 = run.save_fig(plt.figure(), "study_area", "first")
    p2 = run.save_fig(plt.figure(), "map", "second")
    again = run.save_fig(plt.figure(), "study_area", "first, again")
    assert (
        p1.name == "fig_01_study_area.png"
        and p2.name == "fig_02_map.png"
        and again == p1
    )
    assert run.figures["study_area"] == {"n": 1, "caption": "first, again"}
    assert run.get("_figures") == 2 and run.all_figures_saved()


def test_resume_and_checks(tmp_path):
    run = RunRecord(tmp_path, show=False)
    run.record("a", 1)
    resumed = RunRecord(tmp_path, show=False, resume=True)
    assert resumed.get("a") == 1
    fresh = RunRecord(tmp_path, show=False)
    assert fresh.get("a") is None
    checks = fresh.checks({"ok": np.bool_(True), "bad": 0})
    assert checks == {"ok": True, "bad": False} and fresh.get("checks") == checks


def test_geotiff_round_trip(tmp_path):
    pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    a = np.arange(12, dtype=float).reshape(3, 4)
    a[1, 1] = np.nan
    path = write_geotiff(
        a, tmp_path / "out" / "a.tif", from_origin(16.0, 48.3, 0.01, 0.01)
    )
    b = read_raster(path)
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.allclose(
        a[~np.isnan(a)], b[~np.isnan(b)]
    )
