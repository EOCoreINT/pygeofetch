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
                post,
                reference=ref,
                change_threshold_db=3.0,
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
            post,
            reference=ref,
            change_threshold_db=5.0,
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
            post,
            reference=ref,
            threshold=-40.0,
            change_threshold_db=3.0,
            output=str(tmp_path / "m.tif"),
        )
        mask, _ = _read(r.output_path)
        assert (mask == 1).all()  # legacy rule would have needed a 20 dB drop

    def test_legacy_coupling_still_works_but_warns(self, pair, tmp_path):
        ref, post = pair
        with pytest.warns(DeprecationWarning, match=r"abs\(threshold \* 0.5\)"):
            r = SARProcessor().flood_map(
                post,
                reference=ref,
                threshold=-6.0,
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
            r = SARProcessor().flood_map(
                post, threshold=7.0, output=str(tmp_path / "abs.tif")
            )
        mask, _ = _read(r.output_path)
        assert (mask == 1).all()

    @pytest.mark.parametrize("bad", [-1.0, float("nan")])
    def test_invalid_change_threshold_fails(self, pair, tmp_path, bad):
        ref, post = pair
        r = SARProcessor().flood_map(
            post,
            reference=ref,
            change_threshold_db=bad,
            output=str(tmp_path / "bad.tif"),
        )
        assert not r.success
        assert "change_threshold_db" in r.error

    def test_cli_exposes_flag(self, pair, tmp_path):
        from click.testing import CliRunner

        from pygeofetch.cli.sar_commands import sar

        ref, post = pair
        out = tmp_path / "cli.tif"
        res = CliRunner().invoke(
            sar,
            [
                "flood-map",
                post,
                "-r",
                ref,
                "--change-threshold-db",
                "3",
                "-o",
                str(out),
            ],
        )
        assert res.exit_code == 0, res.output
        mask, _ = _read(out)
        assert (mask == 1).all()


# ── P1.3 nodata is never classified ──────────────────────────────────────


class TestFloodMapNodata:
    def _scene(self):
        data = np.full((10, 10), -20.0)  # all water in absolute mode
        data[5:, 5:] = -5.0  # land quadrant
        return data

    def test_input_nodata_corner_is_255_absolute_mode(self, tmp_path):
        data = self._scene()
        data[:3, :3] = -9999.0
        post = _write(tmp_path / "post.tif", data, nodata=-9999.0)
        r = SARProcessor().flood_map(
            post, threshold=-15.0, output=str(tmp_path / "m.tif")
        )
        assert r.success, r.error
        mask, nd = _read(r.output_path)
        assert nd == 255
        assert (mask[:3, :3] == 255).all()
        valid = mask != 255
        assert set(np.unique(mask[valid])) <= {0, 1}
        md = r.metadata
        assert md["nodata_pixels"] == 9
        assert md["water_pixels"] + md["land_pixels"] + md["nodata_pixels"] == 100
        assert md["land_pixels"] == int((mask == 0).sum()) == 25

    def test_nan_input_is_255(self, tmp_path):
        data = self._scene()
        data[0, :] = np.nan
        post = _write(tmp_path / "post.tif", data)  # no declared nodata
        r = SARProcessor().flood_map(
            post, threshold=-15.0, output=str(tmp_path / "m.tif")
        )
        mask, _ = _read(r.output_path)
        assert (mask[0, :] == 255).all()
        assert r.metadata["nodata_pixels"] == 10

    def test_reference_nodata_is_intersected(self, tmp_path):
        pre = np.full((10, 10), 10.0)
        pre[:, :2] = -9999.0  # reference missing a strip
        post = np.full((10, 10), 2.0)  # 8 dB drop everywhere
        ref = _write(tmp_path / "pre.tif", pre, nodata=-9999.0)
        p = _write(tmp_path / "post.tif", post)
        for direction in ("decrease", "increase", "both"):
            r = SARProcessor().flood_map(
                p,
                reference=ref,
                change_threshold_db=3.0,
                detect_direction=direction,
                output=str(tmp_path / f"m_{direction}.tif"),
            )
            assert r.success, r.error
            mask, _ = _read(r.output_path)
            assert (mask[:, :2] == 255).all(), direction
            assert r.metadata["nodata_pixels"] == 20
            # percentages are of valid pixels only
            if direction == "decrease":
                assert r.metadata["water_pct"] == 100.0
            if direction == "increase":
                assert r.metadata["water_pct"] == 0.0
                assert (mask[:, 2:] == 0).all()


class TestPipelineMasksNodata:
    """The other SAR pipelines declared nodata=255 but wrote nodata as 0."""

    def _dn(self, value, nodata_corner):
        rng = np.random.default_rng(7)
        dn = np.abs(rng.normal(value, 5.0, (30, 30)))
        dn[:6, :6] = -9999.0 if nodata_corner else dn[:6, :6]
        return dn

    def test_change_detection_mask_marks_nodata_255(self, tmp_path):
        from pygeofetch.sar.pipelines import change_detection_pipeline

        pre = _write(tmp_path / "pre.tif", self._dn(500.0, True), nodata=-9999.0)
        post = _write(tmp_path / "post.tif", self._dn(100.0, False), nodata=-9999.0)
        res = change_detection_pipeline(
            SARProcessor(),
            pre,
            post,
            change_threshold_db=3.0,
            output_dir=tmp_path / "out",
        )
        assert res.success, res.error
        mask, nd = _read(res.metadata["change_mask_path"])
        assert nd == 255
        assert (mask[:6, :6] == 255).all()
        assert set(np.unique(mask[mask != 255])) <= {0, 1}
        assert res.metadata["n_nodata_pixels"] >= 36

    def test_cfar_mask_marks_nodata_255(self, tmp_path):
        from pygeofetch.sar.pipelines import bright_target_detection_pipeline

        dn = _write(tmp_path / "dn.tif", self._dn(100.0, True), nodata=-9999.0)
        res = bright_target_detection_pipeline(
            SARProcessor(), dn, output_dir=tmp_path / "out"
        )
        assert res.success, res.error
        mask, _ = _read(res.metadata["detection_mask_path"])
        assert (mask[:6, :6] == 255).all()


# ── P1.4 spatial alignment ───────────────────────────────────────────────

X0, Y0 = 400000.0, 5000000.0


def _sample(field, x0, y0, shape=(40, 40)):
    """Sample a map-coordinate field at the pixel centres of a grid."""
    rows, cols = np.mgrid[0 : shape[0], 0 : shape[1]]
    x = x0 + (cols + 0.5) * PIX
    y = y0 - (rows + 0.5) * PIX
    return field(x, y)


def _blob_db(x, y):
    cx, cy, s = X0 + 205.0, Y0 - 195.0, 40.0
    power = 1.0 + 9.0 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * s * s))
    return 10 * np.log10(power)


def _centroid_px(db):
    """Power-weighted centroid (row, col) of finite pixels."""
    w = np.where(np.isfinite(db), 10 ** (db / 10) - 1.0, 0.0)
    rows, cols = np.mgrid[0 : db.shape[0], 0 : db.shape[1]]
    return np.array([(w * rows).sum() / w.sum(), (w * cols).sum() / w.sum()])


def _square_db(x, y):
    inside = (np.abs(x - (X0 + 200.0)) < 80.0) & (np.abs(y - (Y0 - 200.0)) < 80.0)
    return np.where(inside, -10.0, 0.0)


class TestCollocate:
    def test_two_pixel_offset_is_removed(self, tmp_path):
        """Acceptance: grids offset by 2 px align to < 0.5 px after collocation."""
        from pygeofetch.processing.preprocessor import Preprocessor

        a = _write(tmp_path / "a.tif", _sample(_blob_db, X0, Y0))
        b = _write(
            tmp_path / "b.tif",
            _sample(_blob_db, X0 + 2 * PIX, Y0 - 2 * PIX),
            transform=from_origin(X0 + 2 * PIX, Y0 - 2 * PIX, PIX, PIX),
        )
        a_arr, _ = _read(a)
        b_raw, _ = _read(b)
        # Same shape, so shape-only handling would leave a 2 px offset.
        raw_shift = np.abs(_centroid_px(b_raw) - _centroid_px(a_arr))
        assert np.all(raw_shift > 1.5)

        res = Preprocessor().collocate(
            [b], master=a, input_scale="db", output_dir=tmp_path / "out"
        )
        assert res.success, res.error
        out, _ = _read(res.metadata["outputs"][0])
        shift = np.abs(_centroid_px(out) - _centroid_px(a_arr))
        assert np.all(shift < 0.5), shift
        ok = np.isfinite(out)
        np.testing.assert_allclose(out[ok], a_arr[ok], atol=1e-4)
        # Pixels outside the moved raster's footprint are NaN, not zero.
        assert np.isnan(out[:2, :]).all() and np.isnan(out[:, :2]).all()

    def test_db_is_interpolated_in_linear_power(self, tmp_path):
        from pygeofetch.processing.grid import read_on_grid

        stripes = np.tile(np.array([0.0, -10.0]), (6, 6))  # 6 x 12
        src = _write(tmp_path / "s.tif", stripes)
        target = _write(
            tmp_path / "t.tif",
            np.zeros((6, 11)),
            transform=from_origin(400000.0 + PIX / 2, 5000000.0, PIX, PIX),
        )
        out, info = read_on_grid(src, target, input_scale="db")
        assert info["resampled"] and info["input_scale"] == "db"
        expected = 10 * np.log10((1.0 + 0.1) / 2)  # -2.596 dB, not -5 dB
        np.testing.assert_allclose(out[2:4, 2:9], expected, atol=1e-6)

    def test_unknown_domain_refuses_to_guess(self, tmp_path):
        from pygeofetch.processing.grid import read_on_grid

        src = _write(tmp_path / "s.tif", np.ones((5, 5)))
        target = _write(
            tmp_path / "t.tif",
            np.ones((5, 5)),
            transform=from_origin(400005.0, 5000000.0, PIX, PIX),
        )
        with pytest.raises(ValueError, match="input_scale"):
            read_on_grid(src, target)

    def test_units_tag_is_used(self, tmp_path):
        from pygeofetch.processing.grid import read_on_grid

        src = _write(tmp_path / "s.tif", np.zeros((5, 5)))
        with rasterio.open(src, "r+") as ds:
            ds.update_tags(UNITS="dB")
        target = _write(
            tmp_path / "t.tif",
            np.ones((5, 5)),
            transform=from_origin(400005.0, 5000000.0, PIX, PIX),
        )
        _, info = read_on_grid(src, target)
        assert info["input_scale"] == "db"
        assert info["input_scale_source"] == "UNITS tag"

    def test_categorical_uses_nearest(self, tmp_path):
        from pygeofetch.processing.grid import read_on_grid

        classes = np.tile(np.array([0.0, 1.0, 2.0]), (6, 4))
        src = _write(tmp_path / "c.tif", classes)
        target = _write(
            tmp_path / "t.tif",
            np.zeros((6, 11)),
            transform=from_origin(400000.0 + PIX / 3, 5000000.0, PIX, PIX),
        )
        out, info = read_on_grid(src, target, input_scale="categorical")
        assert info["resampling"] == "nearest"
        assert set(np.unique(out[np.isfinite(out)])) <= {0.0, 1.0, 2.0}


class TestFloodMapAlignment:
    def _pair(self, tmp_path):
        # Permanent dark square present on both dates; reference on a grid
        # offset by 2 px. Correctly aligned, nothing changed.
        pre = _write(
            tmp_path / "pre.tif",
            _sample(_square_db, X0 + 2 * PIX, Y0 - 2 * PIX),
            transform=from_origin(X0 + 2 * PIX, Y0 - 2 * PIX, PIX, PIX),
        )
        post = _write(tmp_path / "post.tif", _sample(_square_db, X0, Y0))
        return pre, post

    def test_offset_reference_is_reprojected(self, tmp_path):
        pre, post = self._pair(tmp_path)
        r = SARProcessor().flood_map(
            post,
            reference=pre,
            change_threshold_db=3.0,
            detect_direction="both",
            output=str(tmp_path / "m.tif"),
        )
        assert r.success, r.error
        mask, _ = _read(r.output_path)
        assert not (mask == 1).any()  # no false change from misregistration
        assert (mask[:2, :] == 255).all() and (mask[:, :2] == 255).all()
        assert r.metadata["reference_alignment"]["mode"] == "reprojected"

    def test_legacy_shape_mode_warns_and_misregisters(self, tmp_path):
        pre, post = self._pair(tmp_path)
        with pytest.warns(DeprecationWarning, match="align='shape'"):
            r = SARProcessor().flood_map(
                post,
                reference=pre,
                change_threshold_db=3.0,
                detect_direction="both",
                align="shape",
                output=str(tmp_path / "m.tif"),
            )
        mask, _ = _read(r.output_path)
        assert (mask == 1).sum() > 0  # the old behaviour: edge strips flagged

    def test_strict_mode_fails_clearly(self, tmp_path):
        pre, post = self._pair(tmp_path)
        r = SARProcessor().flood_map(
            post,
            reference=pre,
            change_threshold_db=3.0,
            align="strict",
            output=str(tmp_path / "m.tif"),
        )
        assert not r.success
        assert "not on the input grid" in r.error

    def test_same_grid_is_read_directly(self, tmp_path):
        post = _write(tmp_path / "post.tif", _sample(_square_db, X0, Y0))
        pre = _write(tmp_path / "pre.tif", _sample(_square_db, X0, Y0))
        r = SARProcessor().flood_map(
            post, reference=pre, change_threshold_db=3.0, output=str(tmp_path / "m.tif")
        )
        assert r.metadata["reference_alignment"] == {"mode": "same grid"}

    def test_ungeoreferenced_shape_mismatch_fails(self, tmp_path):
        from rasterio.transform import Affine

        ident = Affine.identity()
        post = _write(
            tmp_path / "post.tif", np.zeros((8, 8)), transform=ident, crs=None
        )
        pre = _write(
            tmp_path / "pre.tif", np.zeros((10, 10)), transform=ident, crs=None
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # NotGeoreferencedWarning
            r = SARProcessor().flood_map(
                post,
                reference=pre,
                change_threshold_db=3.0,
                output=str(tmp_path / "m.tif"),
            )
        assert not r.success
        assert "align='shape'" in r.error
