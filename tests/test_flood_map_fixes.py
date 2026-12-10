"""
Regression tests for flood_map defects listed in AUDIT.md (P1.2-P1.4).

All rasters are synthetic and grid-agnostic: no study area is encoded.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.processing.sar import SARProcessor  # noqa: E402

CRS = "EPSG:32631"
PIX = 10.0


def _write(path, data, transform=None, crs=CRS, nodata=None):
    profile = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": transform or from_origin(400000.0, 5000000.0, PIX, PIX),
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype("float32"), 1)
    return str(path)


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1), src.nodata


# ── P1.2 explicit change threshold ───────────────────────────────────────


class TestChangeThresholdDb:
    """reference 10 dB, input 6 dB -> a 4 dB drop."""

    @pytest.fixture
    def pair(self, tmp_path):
        ref = _write(tmp_path / "ref.tif", np.full((8, 8), 10.0))
        post = _write(tmp_path / "post.tif", np.full((8, 8), 6.0))
        return ref, post

    def test_drop_larger_than_threshold_is_flagged(self, pair, tmp_path):
        ref, post = pair
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            r = SARProcessor().flood_map(
                post, reference=ref, change_threshold_db=3.0,
                output=str(tmp_path / "m3.tif"),
            )
        assert r.success, r.error
        mask, _ = _read(r.output_path)
        assert (mask == 1).all()
        assert r.metadata["change_threshold_db"] == 3.0
        assert r.metadata["change_threshold_source"] == "change_threshold_db"

    def test_drop_smaller_than_threshold_is_not_flagged(self, pair, tmp_path):
        ref, post = pair
        r = SARProcessor().flood_map(
            post, reference=ref, change_threshold_db=5.0,
            output=str(tmp_path / "m5.tif"),
        )
        assert r.success, r.error
        mask, _ = _read(r.output_path)
        assert (mask == 0).all()

    def test_explicit_threshold_is_independent_of_absolute_threshold(
        self, pair, tmp_path
    ):
        ref, post = pair
        r = SARProcessor().flood_map(
            post, reference=ref, threshold=-40.0, change_threshold_db=3.0,
            output=str(tmp_path / "m.tif"),
        )
        mask, _ = _read(r.output_path)
        assert (mask == 1).all()  # legacy rule would have needed a 20 dB drop

    def test_legacy_coupling_still_works_but_warns(self, pair, tmp_path):
        ref, post = pair
        with pytest.warns(DeprecationWarning, match=r"abs\(threshold \* 0.5\)"):
            r = SARProcessor().flood_map(
                post, reference=ref, threshold=-6.0,
                output=str(tmp_path / "legacy.tif"),
            )
        assert r.success, r.error
        mask, _ = _read(r.output_path)
        assert (mask == 1).all()  # 4 dB drop > abs(-6 * 0.5) = 3 dB
        assert r.metadata["change_threshold_source"].startswith("legacy")

    def test_absolute_mode_never_warns(self, pair, tmp_path):
        _, post = pair
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            r = SARProcessor().flood_map(post, threshold=7.0,
                                         output=str(tmp_path / "abs.tif"))
        mask, _ = _read(r.output_path)
        assert (mask == 1).all()

    @pytest.mark.parametrize("bad", [-1.0, float("nan")])
    def test_invalid_change_threshold_fails(self, pair, tmp_path, bad):
        ref, post = pair
        r = SARProcessor().flood_map(post, reference=ref, change_threshold_db=bad,
                                     output=str(tmp_path / "bad.tif"))
        assert not r.success
        assert "change_threshold_db" in r.error

    def test_cli_exposes_flag(self, pair, tmp_path):
        from click.testing import CliRunner

        from pygeofetch.cli.sar_commands import sar

        ref, post = pair
        out = tmp_path / "cli.tif"
        res = CliRunner().invoke(
            sar,
            ["flood-map", post, "-r", ref, "--change-threshold-db", "3", "-o", str(out)],
        )
        assert res.exit_code == 0, res.output
        mask, _ = _read(out)
        assert (mask == 1).all()
