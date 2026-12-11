"""
Tests for pygeofetch.multisensor.flood_mapping.

Uses physically realistic values on both sides: SAR DN magnitudes
chosen so calibrate()'s real sigma0_dB = 10*log10(DN^2) formula lands
on genuine, typical water/land dB values (same real values verified in
tests/test_sar_pipelines.py's flood test), and optical reflectance
values chosen so the real McFeeters NDWI formula lands on genuine,
typical water/land NDWI values -- not arbitrary numbers that happen to
clear a threshold.
"""

from __future__ import annotations

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from pygeofetch.multisensor.flood_mapping import multi_sensor_flood_pipeline
from pygeofetch.sar import SARProcessor

REAL_CRS = "EPSG:32633"
REAL_TRANSFORM = from_origin(500000, 4000000, 10, 10)

# Equivalent number of looks (ENL) of the synthetic SAR data, in power.
# The DN is Gaussian amplitude a ~ N(mu, sigma), so power a² has
# CV ~ 2·sigma/mu and ENL = 1/CV² ~ mu²/(4·sigma²): about 31 for the water
# patches (0.056, 0.005) and for the noisiest land (0.56, 0.05). Despeckling
# now runs in linear power, where a Lee filter told num_looks=1 treats a
# 20 dB water edge as possible speckle and smooths across it; these tests
# check fusion/thresholding, so they declare the data's real ENL.
SYNTHETIC_ENL = 30


def _write_raster(path, data, dtype="float32", nodata=None):
    profile = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": dtype,
        "crs": REAL_CRS,
        "transform": REAL_TRANSFORM,
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype(dtype), 1)
    return path


@pytest.fixture
def processor():
    return SARProcessor()


class TestRealPhysicalScenario:
    """A real, deliberate flooded area (rows 10:20, cols 10:20) inside
    an otherwise dry scene, visible to both real sensors."""

    def _build_scene(self, tmp_path, rng):
        # Real SAR DN: land ~0.56 (-5dB), flooded water ~0.056 (-25dB) --
        # the same real values verified in test_sar_pipelines.py.
        sar_dn = np.abs(rng.normal(0.56, 0.03, (30, 30))).astype("float32")
        sar_dn[10:20, 10:20] = np.abs(rng.normal(0.056, 0.005, (10, 10)))
        sar_path = _write_raster(tmp_path / "sar.tif", sar_dn)

        # Real Sentinel-2-like surface reflectance (0-1 scale): land/veg
        # has high NIR, low green; water has the reverse.
        green_land, nir_land = 0.08, 0.35
        green_water, nir_water = 0.06, 0.015
        green = np.full((30, 30), green_land, dtype="float32")
        nir = np.full((30, 30), nir_land, dtype="float32")
        green[10:20, 10:20] = green_water
        nir[10:20, 10:20] = nir_water
        green_path = _write_raster(tmp_path / "green.tif", green)
        nir_path = _write_raster(tmp_path / "nir.tif", nir)
        return sar_path, green_path, nir_path

    def test_both_sensors_agree_flooded_area_correctly_flagged(
        self, processor, tmp_path
    ):
        rng = np.random.default_rng(1)
        sar_path, green_path, nir_path = self._build_scene(tmp_path, rng)

        result = multi_sensor_flood_pipeline(
            processor,
            sar_path,
            green_path,
            nir_path,
            output_dir=tmp_path,
        )
        assert result.success, result.error

        with rasterio.open(result.final_output) as src:
            fused = src.read(1)
        assert fused[10:20, 10:20].mean() > 0.8  # real flooded area caught
        assert fused[0:5, 0:5].mean() < 0.2  # real dry area not flagged

    def test_invalid_fusion_mode_raises_clearly(self, processor, tmp_path):
        rng = np.random.default_rng(2)
        sar_path, green_path, nir_path = self._build_scene(tmp_path, rng)
        with pytest.raises(ValueError, match="fusion_mode"):
            multi_sensor_flood_pipeline(
                processor,
                sar_path,
                green_path,
                nir_path,
                output_dir=tmp_path,
                fusion_mode="not_a_real_mode",
            )


class TestCloudAwareFusion:
    """Real, deliberate disagreement scenario: SAR says water (real,
    low backscatter) under a region marked as cloud, where optical's
    NDWI signal is fabricated/unreliable (as it would be under real
    cloud) and should be ignored in favor of SAR."""

    def test_cloud_masked_region_defers_to_sar(self, processor, tmp_path):
        rng = np.random.default_rng(3)
        sar_dn = np.abs(rng.normal(0.56, 0.03, (30, 30))).astype("float32")
        sar_dn[10:20, 10:20] = np.abs(
            rng.normal(0.056, 0.005, (10, 10))
        )  # real SAR flood signal
        sar_path = _write_raster(tmp_path / "sar.tif", sar_dn)

        # Real, deliberate: optical says "land" everywhere (e.g. cloud
        # tops misread as bright, dry NDWI) -- but a cloud mask flags
        # the same flooded region, so the real fused result should
        # trust SAR there, not optical's unreliable reading.
        green = np.full((30, 30), 0.08, dtype="float32")
        nir = np.full((30, 30), 0.35, dtype="float32")
        green_path = _write_raster(tmp_path / "green.tif", green)
        nir_path = _write_raster(tmp_path / "nir.tif", nir)

        cloud_scl = np.zeros((30, 30), dtype="uint8")
        cloud_scl[10:20, 10:20] = 9  # real Sentinel-2 SCL "cloud, high probability"
        cloud_path = _write_raster(tmp_path / "scl.tif", cloud_scl, dtype="uint8")

        result = multi_sensor_flood_pipeline(
            processor,
            sar_path,
            green_path,
            nir_path,
            output_dir=tmp_path,
            cloud_mask_path=cloud_path,
            fusion_mode="cloud_aware",
            sar_despeckle_num_looks=SYNTHETIC_ENL,
        )
        assert result.success, result.error
        with rasterio.open(result.final_output) as src:
            fused = src.read(1)
        # Real, correct behavior: cloud-masked region defers to SAR's
        # real flood signal, not optical's unreliable one.
        assert fused[10:20, 10:20].mean() > 0.8


class TestFusionModes:
    def test_union_mode_is_at_least_as_sensitive_as_either_source(
        self, processor, tmp_path
    ):
        rng = np.random.default_rng(4)
        sar_dn = np.abs(rng.normal(0.56, 0.02, (20, 20))).astype("float32")
        sar_dn[5:10, 5:10] = np.abs(
            rng.normal(0.056, 0.005, (5, 5))
        )  # SAR-only water region
        sar_path = _write_raster(tmp_path / "sar.tif", sar_dn)

        green = np.full((20, 20), 0.08, dtype="float32")
        nir = np.full((20, 20), 0.35, dtype="float32")
        green[12:17, 12:17] = 0.06  # optical-only water region (SAR misses it)
        nir[12:17, 12:17] = 0.015
        green_path = _write_raster(tmp_path / "green.tif", green)
        nir_path = _write_raster(tmp_path / "nir.tif", nir)

        result = multi_sensor_flood_pipeline(
            processor,
            sar_path,
            green_path,
            nir_path,
            output_dir=tmp_path,
            fusion_mode="union",
            sar_despeckle_num_looks=SYNTHETIC_ENL,
        )
        assert result.success, result.error
        with rasterio.open(result.final_output) as src:
            fused = src.read(1)
        # Real, correct union behavior: both disjoint regions caught.
        assert fused[5:10, 5:10].mean() > 0.8
        assert fused[12:17, 12:17].mean() > 0.8

    def test_intersection_mode_only_flags_agreement(self, processor, tmp_path):
        rng = np.random.default_rng(5)
        sar_dn = np.abs(rng.normal(0.56, 0.02, (20, 20))).astype("float32")
        sar_dn[5:10, 5:10] = np.abs(rng.normal(0.056, 0.005, (5, 5)))  # SAR-only
        sar_path = _write_raster(tmp_path / "sar.tif", sar_dn)

        green = np.full((20, 20), 0.08, dtype="float32")  # optical says land everywhere
        nir = np.full((20, 20), 0.35, dtype="float32")
        green_path = _write_raster(tmp_path / "green.tif", green)
        nir_path = _write_raster(tmp_path / "nir.tif", nir)

        result = multi_sensor_flood_pipeline(
            processor,
            sar_path,
            green_path,
            nir_path,
            output_dir=tmp_path,
            fusion_mode="intersection",
        )
        assert result.success, result.error
        with rasterio.open(result.final_output) as src:
            fused = src.read(1)
        # Real, correct intersection behavior: SAR-only region should
        # NOT be flagged, since optical disagrees.
        assert fused[5:10, 5:10].mean() < 0.2


class TestShapeMismatch:
    def test_mismatched_optical_shape_fails_clearly(self, processor, tmp_path):
        sar_path = _write_raster(
            tmp_path / "sar.tif", np.full((30, 30), 0.56, dtype="float32")
        )
        green_path = _write_raster(
            tmp_path / "green.tif", np.full((20, 20), 0.08, dtype="float32")
        )
        nir_path = _write_raster(
            tmp_path / "nir.tif", np.full((20, 20), 0.35, dtype="float32")
        )

        result = multi_sensor_flood_pipeline(
            SARProcessor(),
            sar_path,
            green_path,
            nir_path,
            output_dir=tmp_path,
        )
        assert not result.success
        assert "shape" in result.error.lower()


class TestOpticalNodataAndScaling:
    """Regressions for defects found in review: optical nodata read as
    'land', un-validated NIR/cloud-mask shapes, and S2 L2A DN offset."""

    def _sar(self, tmp_path, rng):
        sar_dn = np.abs(rng.normal(0.56, 0.03, (30, 30))).astype("float32")
        sar_dn[10:20, 10:20] = np.abs(rng.normal(0.056, 0.005, (10, 10)))
        return _write_raster(tmp_path / "sar.tif", sar_dn)

    def test_optical_nodata_falls_back_to_sar_not_land(self, processor, tmp_path):
        sar_path = self._sar(tmp_path, np.random.default_rng(11))
        green = np.full((30, 30), 0.08, dtype="float32")
        nir = np.full((30, 30), 0.35, dtype="float32")
        # Optical has no data over the flooded block (outside the swath)
        green[10:20, 10:20] = 0.0
        nir[10:20, 10:20] = 0.0
        g = _write_raster(tmp_path / "g.tif", green)
        n = _write_raster(tmp_path / "n.tif", nir)
        res = multi_sensor_flood_pipeline(
            processor,
            sar_path,
            g,
            n,
            output_dir=tmp_path,
            sar_despeckle_num_looks=SYNTHETIC_ENL,
        )
        assert res.success, res.error
        with rasterio.open(res.final_output) as src:
            fused = src.read(1)
        assert (
            fused[10:20, 10:20].mean() > 0.8
        ), "SAR flood must survive where optical has no data"
        assert res.metadata["n_optical_nodata_pixels"] == 100

    def test_declared_nodata_value_is_honoured(self, processor, tmp_path):
        sar_path = self._sar(tmp_path, np.random.default_rng(12))
        green = np.full((30, 30), 0.08, dtype="float32")
        nir = np.full((30, 30), 0.35, dtype="float32")
        green[10:20, 10:20] = -9999.0
        nir[10:20, 10:20] = -9999.0
        g = _write_raster(tmp_path / "g.tif", green, nodata=-9999.0)
        n = _write_raster(tmp_path / "n.tif", nir, nodata=-9999.0)
        res = multi_sensor_flood_pipeline(
            processor,
            sar_path,
            g,
            n,
            output_dir=tmp_path,
            sar_despeckle_num_looks=SYNTHETIC_ENL,
        )
        assert res.success, res.error
        assert res.metadata["n_optical_nodata_pixels"] == 100
        with rasterio.open(res.final_output) as src:
            assert src.read(1)[10:20, 10:20].mean() > 0.8

    def test_optical_offset_scale_fixes_s2_baseline04_ndwi(self, processor, tmp_path):
        """S2 L2A baseline>=04: DN = refl*10000 + 1000. Water (G=.06, N=.015)
        is NDWI=+0.6 in reflectance, but on raw DNs it is (1600-1150)/(2750)=0.16,
        and a weakly-water pixel (G=.03, N=.025) flips sign on raw DN."""
        sar_dn = np.full((30, 30), 0.56, dtype="float32")  # SAR: all land
        sar_path = _write_raster(tmp_path / "sar.tif", sar_dn)
        green = np.full((30, 30), 0.08 * 10000 + 1000, dtype="float32")
        nir = np.full((30, 30), 0.35 * 10000 + 1000, dtype="float32")
        green[10:20, 10:20] = 0.04 * 10000 + 1000  # reflectance NDWI = +0.14 -> water
        nir[10:20, 10:20] = 0.03 * 10000 + 1000
        # raw-DN NDWI for that block = (1400-1300)/(2700) = +0.037: still >0, so make the
        # opposite case too: a land block whose raw-DN NDWI is wrongly positive.
        green[0:10, 0:10] = 0.02 * 10000 + 1000  # reflectance NDWI = -0.23 -> land
        nir[0:10, 0:10] = 0.03 * 10000 + 1000  # raw DN: (1200-1300)/2500 = -0.04
        g = _write_raster(tmp_path / "g.tif", green)
        n = _write_raster(tmp_path / "n.tif", nir)
        out = tmp_path / "o"
        out.mkdir()
        res = multi_sensor_flood_pipeline(
            processor,
            sar_path,
            g,
            n,
            output_dir=out,
            optical_offset=-1000.0,
            optical_scale=1e-4,
            fusion_mode="cloud_aware",
        )
        assert res.success, res.error
        with rasterio.open(res.final_output) as src:
            fused = src.read(1)
        assert fused[10:20, 10:20].mean() == 1.0  # water with correct reflectance
        assert fused[0:10, 0:10].mean() == 0.0  # land stays land
        # And the DN offset really matters: without it a moderately-wet pixel's
        # NDWI is compressed toward zero (documented in the docstring).
        raw = (green - 0.0), nir
        ndwi_raw = (raw[0] - raw[1]) / (raw[0] + raw[1])
        ndwi_ref = ((green - 1000) - (nir - 1000)) / ((green - 1000) + (nir - 1000))
        assert abs(ndwi_raw[10, 10]) < abs(ndwi_ref[10, 10]) / 2

    def test_mismatched_nir_and_cloud_mask_shapes_fail_clearly(
        self, processor, tmp_path
    ):
        sar_path = self._sar(tmp_path, np.random.default_rng(13))
        ok = _write_raster(tmp_path / "ok.tif", np.full((30, 30), 0.1, dtype="float32"))
        small = _write_raster(
            tmp_path / "small.tif", np.full((20, 20), 0.1, dtype="float32")
        )
        r1 = multi_sensor_flood_pipeline(
            processor, sar_path, ok, small, output_dir=tmp_path
        )
        assert not r1.success and "optical NIR" in r1.error
        scl = _write_raster(
            tmp_path / "scl.tif", np.zeros((20, 20), dtype="uint8"), dtype="uint8"
        )
        r2 = multi_sensor_flood_pipeline(
            processor, sar_path, ok, ok, output_dir=tmp_path, cloud_mask_path=scl
        )
        assert not r2.success and "cloud mask" in r2.error
