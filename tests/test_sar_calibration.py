"""
Regression and known-answer tests for SAR radiometric calibration
(AUDIT.md P1.1).

A synthetic Sentinel-1 GRD product is built in a temporary folder: a uint16
measurement TIFF with GCPs, a calibration annotation and a noise annotation.
The LUTs are linear in line and pixel, which the extractor's bilinear LUT
interpolation reproduces exactly, so the analytic sigma0 / gamma0 is known
at every pixel. No real scene or study area is involved.
"""

from __future__ import annotations

import os
import warnings
import zipfile

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.control import GroundControlPoint  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.processing.sar import SARProcessor  # noqa: E402
from pygeofetch.sar.extraction import (  # noqa: E402
    GRDExtractor,
    georeference_via_gcps_if_needed,
)

H, W = 60, 80
LINES = [0, 30, H - 1]
PIXELS = [0, 40, W - 1]
SAFE = "S1A_IW_GRDH_1SDV_20200101T000000_20200101T000025_030000_036000_ABCD.SAFE"


def a_sigma(line, pix):
    return 500.0 + 2.0 * pix + 1.0 * line


def a_gamma(line, pix):
    return 480.0 + 1.5 * pix + 0.0 * line


def noise(line, pix):
    return (100.0 + pix) * (1.0 + 0.2 * line / (H - 1))


def _gcps():
    pts = []
    for r in (0, H // 2, H - 1):
        for c in (0, W // 2, W - 1):
            pts.append(
                GroundControlPoint(
                    row=r, col=c, x=10.0 + c * 1e-4, y=50.0 - r * 1e-4, z=0.0
                )
            )
    return pts


def _dn():
    rng = np.random.default_rng(42)
    dn = rng.integers(50, 400, size=(H, W)).astype(np.uint16)
    dn[:4, :5] = 0  # no-data corner
    return dn


def _cal_xml():
    vecs = []
    for ln in LINES:
        px = np.array(PIXELS, dtype=float)
        vecs.append(
            '<calibrationVector><line>%d</line><pixel count="3">%s</pixel>'
            "<sigmaNought>%s</sigmaNought><betaNought>%s</betaNought>"
            "<gamma>%s</gamma><dn>%s</dn></calibrationVector>"
            % (
                ln,
                " ".join(str(int(p)) for p in px),
                " ".join(f"{a_sigma(ln, p):.6f}" for p in px),
                " ".join("470.0" for _ in px),
                " ".join(f"{a_gamma(ln, p):.6f}" for p in px),
                " ".join("1.0" for _ in px),
            )
        )
    return (
        '<calibration><calibrationVectorList count="%d">%s'
        "</calibrationVectorList></calibration>" % (len(vecs), "".join(vecs))
    )


def _noise_xml():
    rng_vecs = []
    for ln in (0, H - 1):
        rng_vecs.append(
            "<noiseRangeVector><line>%d</line><pixel>%s</pixel>"
            "<noiseRangeLut>%s</noiseRangeLut></noiseRangeVector>"
            % (
                ln,
                " ".join(str(p) for p in PIXELS),
                " ".join(f"{100.0 + p:.6f}" for p in PIXELS),
            )
        )
    az = (
        "<noiseAzimuthVector><firstAzimuthLine>0</firstAzimuthLine>"
        "<firstRangeSample>0</firstRangeSample>"
        f"<lastAzimuthLine>{H - 1}</lastAzimuthLine>"
        f"<lastRangeSample>{W - 1}</lastRangeSample>"
        f"<line>0 {H - 1}</line><noiseAzimuthLut>1.0 1.2</noiseAzimuthLut>"
        "</noiseAzimuthVector>"
    )
    return (
        "<noise><noiseRangeVectorList>%s</noiseRangeVectorList>"
        "<noiseAzimuthVectorList>%s</noiseAzimuthVectorList></noise>"
        % ("".join(rng_vecs), az)
    )


@pytest.fixture
def product(tmp_path):
    """A synthetic GRD .SAFE.zip and its DN array."""
    dn = _dn()
    meas = tmp_path / "meas.tiff"
    with rasterio.open(
        meas, "w", driver="GTiff", height=H, width=W, count=1, dtype="uint16"
    ) as dst:
        dst.gcps = (_gcps(), "EPSG:4326")
        dst.write(dn, 1)
    zpath = tmp_path / f"{SAFE}.zip"
    stem = "s1a-iw-grd-vv-20200101t000000-20200101t000025-030000-036000-001"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.write(meas, f"{SAFE}/measurement/{stem}.tiff")
        zf.writestr(f"{SAFE}/annotation/calibration/calibration-{stem}.xml", _cal_xml())
        zf.writestr(f"{SAFE}/annotation/calibration/noise-{stem}.xml", _noise_xml())
    return zpath, dn


def _truth_on_output_grid(tmp_path, dn, lut_fn, out_db=True):
    """Analytic value in radar geometry, georeferenced the same way."""
    rows, cols = np.mgrid[0:H, 0:W].astype(float)
    power = dn.astype(float) ** 2 - noise(rows, cols)
    value = power / lut_fn(rows, cols) ** 2
    value[dn == 0] = np.nan
    if out_db:
        value = 10 * np.log10(value)
    radar = tmp_path / "truth_radar.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with rasterio.open(
            radar,
            "w",
            driver="GTiff",
            height=H,
            width=W,
            count=1,
            dtype="float32",
            nodata=float("nan"),
        ) as dst:
            dst.gcps = (_gcps(), "EPSG:4326")
            dst.write(value.astype("float32"), 1)
    with rasterio.open(georeference_via_gcps_if_needed(radar)) as src:
        return src.read(1)


def _read(path):
    with rasterio.open(path) as src:
        return src.read(1), src.tags(), src.crs


# ── Sentinel-1 product route (real LUTs) ─────────────────────────────────


class TestProductCalibration:
    def test_sigma0_matches_analytic_lut_truth(self, product, tmp_path):
        zpath, dn = product
        r = SARProcessor().calibrate(
            zpath, output_type="sigma0", output=str(tmp_path / "s0.tif")
        )
        assert r.success, r.error
        got, tags, crs = _read(r.output_path)
        truth = _truth_on_output_grid(tmp_path, dn, a_sigma)
        assert crs is not None
        assert got.shape == truth.shape
        both = np.isfinite(got) & np.isfinite(truth)
        assert both.sum() > 0.9 * np.isfinite(truth).sum()
        assert np.max(np.abs(got[both] - truth[both])) < 0.01  # dB
        assert np.array_equal(np.isnan(got), np.isnan(truth))
        assert tags["CALIBRATION"] == "sigma0" and tags["UNITS"] == "dB"
        assert r.metadata["radiometrically_calibrated"] is True
        assert r.metadata["approximate"] is False

    def test_gamma0_uses_the_product_gamma_lut(self, product, tmp_path):
        zpath, dn = product
        r = SARProcessor().calibrate(
            zpath, output_type="gamma0", in_db=False, output=str(tmp_path / "g0.tif")
        )
        assert r.success, r.error
        got, tags, _ = _read(r.output_path)
        truth = _truth_on_output_grid(tmp_path, dn, a_gamma, out_db=False)
        both = np.isfinite(got) & np.isfinite(truth)
        np.testing.assert_allclose(got[both], truth[both], rtol=2e-3)
        assert tags["UNITS"] == "linear power"
        assert "per-pixel" in r.metadata["incidence_angle_source"]

    def test_dn_zero_is_nodata_not_a_value(self, product, tmp_path):
        zpath, _ = product
        out = GRDExtractor("VV").extract_sigma0(zpath, tmp_path / "x")
        got, _, _ = _read(out)
        assert np.isnan(got).any()
        assert np.isfinite(got).sum() > 0

    def test_bare_measurement_band_is_refused(self, product, tmp_path):
        """Acceptance: no LUT access -> error, not a silent DN²."""
        zpath, _ = product
        band = GRDExtractor("VV").extract_band(zpath, tmp_path / "band")
        r = SARProcessor().calibrate(band, output=str(tmp_path / "bad.tif"))
        assert not r.success
        assert "calibration LUTs" in r.error
        assert not (tmp_path / "bad.tif").exists()

    def test_already_calibrated_raster_is_refused(self, product, tmp_path):
        zpath, _ = product
        s0 = GRDExtractor("VV").extract_sigma0(zpath, tmp_path / "x")
        r = SARProcessor().calibrate(s0, output=str(tmp_path / "again.tif"))
        assert not r.success
        assert "already calibrated" in r.error


# ── Generic rasters ──────────────────────────────────────────────────────


def _generic(tmp_path, values, nodata=None):
    path = tmp_path / "dn.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=values.shape[0],
        width=values.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:32631",
        nodata=nodata,
        transform=from_origin(400000, 5000000, 10, 10),
    ) as dst:
        dst.write(values.astype("float32"), 1)
    return path


class TestGenericCalibration:
    def test_explicit_constant_gives_known_sigma0(self, tmp_path):
        dn = np.full((5, 5), 200.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            # rasterio 1.4 with affine 3 warns inside rasterio itself; not ours
            warnings.filterwarnings(
                "ignore", message="Use `@` matmul", category=PendingDeprecationWarning
            )
            r = SARProcessor().calibrate(
                _generic(tmp_path, dn),
                in_db=True,
                calibration_constant=100.0,
                output=str(tmp_path / "o.tif"),
            )
        assert r.success, r.error
        got, tags, _ = _read(r.output_path)
        np.testing.assert_allclose(got, 10 * np.log10(4.0), atol=1e-5)
        assert tags["CALIBRATION"] == "sigma0"

    def test_missing_constant_warns_and_flags_output(self, tmp_path):
        dn = np.full((5, 5), 10.0)
        with pytest.warns(DeprecationWarning, match="NOT a calibrated"):
            r = SARProcessor().calibrate(
                _generic(tmp_path, dn), in_db=False, output=str(tmp_path / "o.tif")
            )
        assert r.success
        assert r.metadata["radiometrically_calibrated"] is False
        got, _, _ = _read(r.output_path)
        np.testing.assert_allclose(got, 100.0)  # legacy DN² preserved

    @pytest.mark.parametrize("bad", [0.0, -1.0, float("nan")])
    def test_bad_constant_fails(self, tmp_path, bad):
        r = SARProcessor().calibrate(
            _generic(tmp_path, np.ones((3, 3))),
            calibration_constant=bad,
            output=str(tmp_path / "o.tif"),
        )
        assert not r.success

    def test_gamma0_divides_by_cos_incidence(self, tmp_path):
        """gamma0 = sigma0 / cos(theta) (the old code multiplied)."""
        dn = np.full((4, 4), 10.0)
        r = SARProcessor().calibrate(
            _generic(tmp_path, dn),
            output_type="gamma0",
            in_db=False,
            calibration_constant=1.0,
            incidence_angle=60.0,
            output=str(tmp_path / "g.tif"),
        )
        got, _, _ = _read(r.output_path)
        np.testing.assert_allclose(got, 100.0 / 0.5, rtol=1e-6)
        assert r.metadata["approximate"] is False

    def test_beta0_divides_by_sin_incidence(self, tmp_path):
        dn = np.full((4, 4), 10.0)
        r = SARProcessor().calibrate(
            _generic(tmp_path, dn),
            output_type="beta0",
            in_db=False,
            calibration_constant=1.0,
            incidence_angle=30.0,
            output=str(tmp_path / "b.tif"),
        )
        got, _, _ = _read(r.output_path)
        np.testing.assert_allclose(got, 100.0 / 0.5, rtol=1e-6)

    def test_per_pixel_incidence_raster(self, tmp_path):
        dn = np.full((4, 6), 10.0)
        theta = np.tile(np.linspace(30, 45, 6), (4, 1))
        inc = tmp_path / "inc.tif"
        with rasterio.open(
            inc,
            "w",
            driver="GTiff",
            height=4,
            width=6,
            count=1,
            dtype="float32",
            crs="EPSG:32631",
            transform=from_origin(400000, 5000000, 10, 10),
        ) as dst:
            dst.write(theta.astype("float32"), 1)
        r = SARProcessor().calibrate(
            _generic(tmp_path, dn),
            output_type="gamma0",
            in_db=False,
            calibration_constant=1.0,
            incidence_angle=inc,
            output=str(tmp_path / "g.tif"),
        )
        assert r.success, r.error
        got, _, _ = _read(r.output_path)
        np.testing.assert_allclose(got, 100.0 / np.cos(np.deg2rad(theta)), rtol=1e-5)

    def test_fixed_incidence_needs_opt_in(self, tmp_path):
        dn = np.full((3, 3), 10.0)
        src = _generic(tmp_path, dn)
        with pytest.warns(UserWarning, match="FIXED incidence"):
            r = SARProcessor().calibrate(
                src,
                output_type="gamma0",
                approximate=True,
                calibration_constant=1.0,
                in_db=False,
                output=str(tmp_path / "a.tif"),
            )
        assert r.metadata["approximate"] is True
        got, _, _ = _read(r.output_path)
        np.testing.assert_allclose(got, 100.0 / np.cos(np.deg2rad(38.0)), rtol=1e-6)

        with pytest.warns(DeprecationWarning, match="deprecated"):
            SARProcessor().calibrate(
                src,
                output_type="gamma0",
                calibration_constant=1.0,
                output=str(tmp_path / "b.tif"),
            )

        r = SARProcessor().calibrate(
            src,
            output_type="gamma0",
            approximate=False,
            calibration_constant=1.0,
            output=str(tmp_path / "c.tif"),
        )
        assert not r.success and "incidence" in r.error

    def test_nodata_is_kept(self, tmp_path):
        dn = np.full((4, 4), 10.0)
        dn[0, 0] = -9999.0
        r = SARProcessor().calibrate(
            _generic(tmp_path, dn, nodata=-9999.0),
            calibration_constant=1.0,
            output=str(tmp_path / "o.tif"),
        )
        got, _, _ = _read(r.output_path)
        assert got[0, 0] == -9999.0


# ── Pipelines skip re-calibration (1.1d) ─────────────────────────────────


class TestPipelinesDetectCalibratedInput:
    def test_extract_sigma0_output_is_not_recalibrated(self, product, tmp_path):
        from pygeofetch.sar.pipelines import standard_grd_preprocessing_pipeline

        zpath, _ = product
        s0 = GRDExtractor("VV").extract_sigma0(zpath, tmp_path / "x")
        res = standard_grd_preprocessing_pipeline(
            SARProcessor(), s0, output_dir=tmp_path / "p"
        )
        assert res.success, res.error
        assert res.metadata["input_is_calibrated"] is True
        assert [st.operation for st in res.stages] == ["despeckle:lee"]

    def test_linear_calibrated_input_ends_in_db(self, product, tmp_path):
        from pygeofetch.sar.pipelines import standard_grd_preprocessing_pipeline

        zpath, _ = product
        s0 = GRDExtractor("VV").extract_sigma0(zpath, tmp_path / "x", out_db=False)
        res = standard_grd_preprocessing_pipeline(
            SARProcessor(), s0, output_dir=tmp_path / "p"
        )
        assert res.success, res.error
        _, tags, _ = _read(res.final_output)
        assert tags["UNITS"] == "dB"

    def test_quantity_mismatch_fails(self, product, tmp_path):
        from pygeofetch.sar.pipelines import standard_grd_preprocessing_pipeline

        zpath, _ = product
        s0 = GRDExtractor("VV").extract_sigma0(zpath, tmp_path / "x")
        res = standard_grd_preprocessing_pipeline(
            SARProcessor(), s0, output_type="gamma0", output_dir=tmp_path / "p"
        )
        assert not res.success
        assert "already calibrated as 'sigma0'" in res.error


def test_cli_calibrate_with_constant(tmp_path):
    from click.testing import CliRunner

    from pygeofetch.cli.sar_commands import sar

    src = _generic(tmp_path, np.full((4, 4), 200.0))
    out = tmp_path / "cli.tif"
    res = CliRunner().invoke(
        sar, ["calibrate", str(src), "--calibration-constant", "100", "-o", str(out)]
    )
    assert res.exit_code == 0, res.output
    got, tags, _ = _read(out)
    np.testing.assert_allclose(got, 10 * np.log10(4.0), atol=1e-5)


def test_product_calibration_sidecar_names_lut_and_product(product, tmp_path):
    from pygeofetch.processing import provenance

    zpath, _ = product
    r = SARProcessor().calibrate(
        zpath, output_type="gamma0", output=str(tmp_path / "g0.tif")
    )
    assert r.success, r.error
    doc = provenance.read_sidecar(r.output_path)
    assert doc["operation"] == "sar.calibrate"
    assert doc["ancillary"]["calibration_lut"] == "gamma"
    assert doc["ancillary"]["source_product"] == os.path.basename(zpath)
    assert doc["inputs"][0]["role"] == "product"
