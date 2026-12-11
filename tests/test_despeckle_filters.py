"""
Known-answer tests for the speckle filter formulas (AUDIT.md P1.6).

Speckle: I = mu * G, G ~ Gamma(L, 1/L) (L-look intensity, ENL = L).
Reference behaviour from the literature:

* Averaging N independent L-look pixels gives ENL = N·L (the boxcar
  ceiling); a weighted mean with non-uniform weights stays below it.
* In homogeneous areas (Ci <= Cu) Lee, enhanced Lee and Gamma-MAP return the
  local mean, so they smooth strongly there.
* Strong edges and point targets (Ci >= Cmax) are kept.

Bounds below leave margin over values measured on these synthetic fields.
"""

from __future__ import annotations

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.processing.sar import SARProcessor  # noqa: E402

L, W = 4, 7
ADAPTIVE = ["lee", "enhanced_lee", "frost", "gamma"]


def _write(path, data):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:32631",
        transform=from_origin(0, 0, 10, 10),
    ) as dst:
        dst.write(data.astype("float32"), 1)
        dst.update_tags(UNITS="linear power")
    return path


def _filter(tmp_path, data, name, legacy=False, tag="x"):
    src = _write(tmp_path / f"in_{tag}.tif", data)
    r = SARProcessor().despeckle(
        src,
        filter=name,
        window=W,
        num_looks=L,
        legacy=legacy,
        output=str(tmp_path / f"out_{tag}.tif"),
    )
    assert r.success, r.error
    with rasterio.open(r.output_path) as s:
        return s.read(1).astype(np.float64)


def _enl(x):
    return x.mean() ** 2 / x.var()


@pytest.fixture(scope="module")
def homogeneous():
    return np.random.default_rng(0).gamma(L, 1.0 / L, (300, 300))


@pytest.fixture(scope="module")
def step():
    mu = np.ones((120, 120))
    mu[:, 60:] = 100.0  # 20 dB edge
    return mu, mu * np.random.default_rng(1).gamma(L, 1.0 / L, mu.shape)


INNER = slice(W, -W)


class TestHomogeneous:
    def test_lee_smooths_homogeneous_areas(self, tmp_path, homogeneous):
        out = _filter(tmp_path, homogeneous, "lee")[INNER, INNER]
        legacy = _filter(tmp_path, homogeneous, "lee", legacy=True, tag="l")[
            INNER, INNER
        ]
        # Legacy weight was ~0.5 in homogeneous areas: ENL ~15 instead of ~100.
        assert _enl(out) > 0.4 * W * W * L
        assert _enl(out) > 4 * _enl(legacy)

    @pytest.mark.parametrize("name", ADAPTIVE)
    def test_enl_increases_but_not_beyond_boxcar(self, tmp_path, homogeneous, name):
        out = _filter(tmp_path, homogeneous, name, tag=name)[INNER, INNER]
        assert 0.4 * W * W * L < _enl(out) <= 1.05 * W * W * L

    def test_legacy_frost_exceeded_the_averaging_limit(self, tmp_path, homogeneous):
        legacy = _filter(tmp_path, homogeneous, "frost", legacy=True, tag="fl")
        assert _enl(legacy[INNER, INNER]) > 1.1 * W * W * L  # the old global blur

    @pytest.mark.parametrize(
        "name,tol",
        [("lee", 0.01), ("enhanced_lee", 0.01), ("frost", 0.01), ("gamma", 0.03)],
    )
    def test_mean_is_preserved(self, tmp_path, homogeneous, name, tol):
        out = _filter(tmp_path, homogeneous, name, tag=f"m{name}")[INNER, INNER]
        assert out.mean() == pytest.approx(homogeneous[INNER, INNER].mean(), rel=tol)


class TestStructure:
    @pytest.mark.parametrize(
        "name,max_err",
        [("lee", 0.01), ("enhanced_lee", 0.01), ("gamma", 0.01), ("frost", 0.25)],
    )
    def test_edges_are_preserved(self, tmp_path, step, name, max_err):
        mu, img = step
        out = _filter(tmp_path, img, name, tag=f"e{name}")
        band = (slice(10, -10), slice(57, 63))  # 3 px either side of the edge
        err = np.mean((out[band] > 10) != (mu[band] > 10))
        box = _filter(tmp_path, img, "boxcar", tag="ebox")
        box_err = np.mean((box[band] > 10) != (mu[band] > 10))
        assert err < max_err
        assert err < box_err

    @pytest.mark.parametrize("name", ADAPTIVE)
    def test_point_target_is_kept(self, tmp_path, name):
        img = np.random.default_rng(2).gamma(L, 1.0 / L, (41, 41))
        img[20, 20] = 1000.0
        out = _filter(tmp_path, img, name, tag=f"p{name}")
        assert out[20, 20] > 0.95 * 1000.0


def test_legacy_flag_warns(tmp_path):
    img = np.random.default_rng(3).gamma(L, 1.0 / L, (20, 20))
    with pytest.warns(DeprecationWarning, match="pre-2.8.0"):
        _filter(tmp_path, img, "lee", legacy=True)


def test_damping_must_be_positive(tmp_path):
    src = _write(tmp_path / "s.tif", np.ones((9, 9)))
    r = SARProcessor().despeckle(
        src, filter="frost", damping=0, output=str(tmp_path / "o.tif")
    )
    assert not r.success and "damping" in r.error
