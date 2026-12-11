"""
Regression and known-answer tests for despeckle / multilook (AUDIT.md P1.5).

Speckle is simulated as Gamma-distributed intensity with a known equivalent
number of looks L: I = mu * G, G ~ Gamma(shape=L, scale=1/L), so that
E[I] = mu and ENL = mean² / var = L. No real scene is involved.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.processing.sar import SARProcessor  # noqa: E402

TRANSFORM = from_origin(400000.0, 5000000.0, 10.0, 10.0)


def _write(path, data, units=None, nodata=None):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:32631",
        transform=TRANSFORM,
        nodata=nodata,
    ) as dst:
        dst.write(data.astype("float32"), 1)
        if units:
            dst.update_tags(UNITS=units)
    return path


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1).astype(np.float64), src.tags(), src.nodata, src.transform


def _enl(x):
    x = x[np.isfinite(x)]
    return x.mean() ** 2 / x.var()


def _speckle(shape, looks, mu=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return mu * rng.gamma(shape=looks, scale=1.0 / looks, size=shape)


class TestDomain:
    def test_simulated_enl_is_what_we_think(self):
        assert _enl(_speckle((300, 300), 4)) == pytest.approx(4.0, rel=0.05)

    def test_boxcar_enl_grows_with_window_area(self, tmp_path):
        """Averaging N independent L-look pixels gives ENL ~ N·L."""
        looks, window = 2, 5
        src = _write(
            tmp_path / "s.tif", _speckle((300, 300), looks), units="linear power"
        )
        r = SARProcessor().despeckle(
            src, filter="boxcar", window=window, output=str(tmp_path / "o.tif")
        )
        assert r.success, r.error
        out, *_ = _read(r.output_path)
        interior = out[window:-window, window:-window]
        assert _enl(interior) == pytest.approx(looks * window * window, rel=0.15)

    @pytest.mark.parametrize(
        "filt", ["boxcar", "lee", "enhanced_lee", "frost", "gamma"]
    )
    def test_db_and_linear_inputs_give_identical_results(self, tmp_path, filt):
        power = _speckle((60, 60), 3, mu=0.05, seed=1)
        lin = _write(tmp_path / "lin.tif", power, units="linear power")
        db = _write(tmp_path / "db.tif", 10 * np.log10(power), units="dB")
        p = SARProcessor()
        r_lin = p.despeckle(
            lin, filter=filt, num_looks=3, output=str(tmp_path / "a.tif")
        )
        r_db = p.despeckle(db, filter=filt, num_looks=3, output=str(tmp_path / "b.tif"))
        out_lin, t_lin, *_ = _read(r_lin.output_path)
        out_db, t_db, *_ = _read(r_db.output_path)
        np.testing.assert_allclose(10 * np.log10(out_lin), out_db, atol=1e-4)
        assert t_lin["UNITS"] == "linear power" and t_db["UNITS"] == "dB"
        assert r_db.metadata["input_scale_source"] == "UNITS tag"

    def test_amplitude_input_is_filtered_as_power(self, tmp_path):
        power = _speckle((40, 40), 3, seed=2)
        lin = _write(tmp_path / "lin.tif", power)
        amp = _write(tmp_path / "amp.tif", np.sqrt(power))
        p = SARProcessor()
        a = p.despeckle(
            lin,
            filter="lee",
            num_looks=3,
            input_scale="linear",
            output=str(tmp_path / "a.tif"),
        )
        b = p.despeckle(
            amp,
            filter="lee",
            num_looks=3,
            input_scale="amplitude",
            output=str(tmp_path / "b.tif"),
        )
        np.testing.assert_allclose(
            _read(b.output_path)[0] ** 2, _read(a.output_path)[0], rtol=1e-4
        )

    def test_untagged_input_warns(self, tmp_path):
        src = _write(tmp_path / "s.tif", _speckle((10, 10), 2))
        with pytest.warns(DeprecationWarning, match="input scale unknown"):
            r = SARProcessor().despeckle(src, output=str(tmp_path / "o.tif"))
        assert r.metadata["input_scale_source"].startswith("assumed")

    def test_raw_dn_is_refused(self, tmp_path):
        src = _write(tmp_path / "s.tif", np.ones((5, 5)) * 100, units="DN")
        r = SARProcessor().despeckle(src, output=str(tmp_path / "o.tif"))
        assert not r.success and "calibrate it first" in r.error


class TestNodata:
    @pytest.mark.parametrize(
        "filt", ["boxcar", "lee", "enhanced_lee", "frost", "gamma"]
    )
    def test_nodata_does_not_bias_neighbours(self, tmp_path, filt):
        """A constant field next to a nodata block must stay constant."""
        data = np.full((30, 30), 0.2)
        data[:, :10] = -9999.0
        src = _write(tmp_path / "s.tif", data, units="linear power", nodata=-9999.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            r = SARProcessor().despeckle(
                src, filter=filt, window=7, output=str(tmp_path / "o.tif")
            )
        assert r.success, r.error
        out, _, nd, _ = _read(r.output_path)
        assert nd == -9999.0
        assert (out[:, :10] == -9999.0).all()
        np.testing.assert_allclose(out[:, 10:], 0.2, rtol=1e-6)

    def test_nan_holes_are_not_zero_filled(self, tmp_path):
        data = np.full((20, 20), 1.0)
        data[8:12, 8:12] = np.nan
        src = _write(tmp_path / "s.tif", 10 * np.log10(data), units="dB")
        r = SARProcessor().despeckle(
            src, filter="boxcar", window=5, output=str(tmp_path / "o.tif")
        )
        out, _, nd, _ = _read(r.output_path)
        ring = np.zeros_like(out, dtype=bool)
        ring[6:14, 6:14] = True
        ring[8:12, 8:12] = False
        np.testing.assert_allclose(out[ring], 0.0, atol=1e-6)  # 0 dB, not pulled down
        assert (out[8:12, 8:12] == nd).all()


class TestMultilook:
    def test_averages_power_and_scales_transform(self, tmp_path):
        power = _speckle((40, 60), 1, seed=3)
        src = _write(tmp_path / "s.tif", 10 * np.log10(power), units="dB")
        r = SARProcessor().multilook(
            src, looks_range=3, looks_azimuth=2, output=str(tmp_path / "ml.tif")
        )
        assert r.success, r.error
        out, tags, _, t = _read(r.output_path)
        assert out.shape == (20, 20)
        expected = 10 * np.log10(power.reshape(20, 2, 20, 3).mean(axis=(1, 3)))
        np.testing.assert_allclose(out, expected, atol=1e-4)
        assert t.a == pytest.approx(30.0) and t.e == pytest.approx(-20.0)
        assert tags["UNITS"] == "dB"

    def test_enl_grows_by_number_of_looks(self, tmp_path):
        src = _write(
            tmp_path / "s.tif", _speckle((300, 300), 1, seed=4), units="linear power"
        )
        r = SARProcessor().multilook(src, 3, 3, output=str(tmp_path / "ml.tif"))
        out, *_ = _read(r.output_path)
        assert _enl(out) == pytest.approx(9.0, rel=0.15)

    def test_mostly_invalid_blocks_are_nodata(self, tmp_path):
        data = np.full((4, 4), 1.0)
        data[:2, :2] = np.nan
        data[2, 2] = np.nan
        src = _write(tmp_path / "s.tif", data, units="linear power")
        r = SARProcessor().multilook(
            src, 2, 2, output=str(tmp_path / "ml.tif"), min_valid_fraction=0.75
        )
        out, _, nd, _ = _read(r.output_path)
        assert out[0, 0] == nd  # 0 of 4 valid
        assert out[1, 1] == pytest.approx(1.0)  # 3 of 4 valid
        assert out[0, 1] == pytest.approx(1.0)
