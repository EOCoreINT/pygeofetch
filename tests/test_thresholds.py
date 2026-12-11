"""
Automatic thresholds (AUDIT.md P3.2).

Reference: the "oracle" threshold, the one that misclassifies fewest pixels
given the true labels of a synthetic scene. Scenes are speckled like SAR:
4-look gamma intensities for water (-20 dB) and land (-9 dB), thresholded
in dB.
"""

from __future__ import annotations

import numpy as np
import pytest

from pygeofetch.processing import thresholds as T


def _scene(frac, n=400, looks=4, water_db=-20.0, land_db=-9.0, seed=1, shift=150):
    rng = np.random.default_rng(seed)
    lab = np.zeros((n, n), bool)
    r = int(n * np.sqrt(frac))
    lab[:r, :r] = True
    lab = np.roll(lab, (shift, shift), (0, 1))
    mu = np.where(lab, 10 ** (water_db / 10), 10 ** (land_db / 10))
    return 10 * np.log10(mu * rng.gamma(looks, 1 / looks, size=mu.shape)), lab


def _oracle(x, lab):
    ts = np.linspace(-35, 0, 3501)
    err = np.array([((x < t) != lab).mean() for t in ts])
    return ts[int(np.argmin(err))], float(err.min())


def _err(x, lab, t):
    return float(((x < t) != lab).mean())


# ── histogram methods ────────────────────────────────────────────────────


def test_symmetric_mixture_otsu_and_ki_find_the_midpoint():
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(-20, 2, 50_000), rng.normal(-8, 2, 50_000)])
    assert T.otsu(v) == pytest.approx(-14.0, abs=0.2)
    assert T.kittler_illingworth(v) == pytest.approx(-14.0, abs=0.2)


@pytest.mark.parametrize("method", ["otsu", "ki"])
def test_empty_gap_gives_its_middle(method):
    """Any split in an empty gap scores the same: take the middle, not the edge."""
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.uniform(-21, -19, 5000), rng.uniform(-9, -7, 5000)])
    assert T.threshold(v, method).threshold == pytest.approx(-14.0, abs=0.1)


def test_ki_finds_the_minimum_error_point_of_unequal_classes():
    rng = np.random.default_rng(0)
    v = np.concatenate([rng.normal(-20, 1, 30_000), rng.normal(-8, 3, 70_000)])
    bayes = T.bayes_threshold(
        {"mean_low": -20, "std_low": 1, "mean_high": -8, "std_high": 3}, 0.3
    )
    assert T.kittler_illingworth(v) == pytest.approx(bayes, abs=0.3)


def test_mixture_fit_recovers_components():
    rng = np.random.default_rng(2)
    v = np.concatenate([rng.normal(-19, 1.5, 20_000), rng.normal(-9, 2.5, 80_000)])
    m = T.gaussian_mixture(v)
    assert m["weight_low"] == pytest.approx(0.2, abs=0.01)
    assert m["mean_low"] == pytest.approx(-19, abs=0.1)
    assert m["std_high"] == pytest.approx(2.5, abs=0.1)
    assert m["ashman_d"] == pytest.approx(
        np.sqrt(2) * 10 / np.sqrt(1.5**2 + 2.5**2), rel=0.03
    )


def test_one_gaussian_is_not_bimodal_by_mixture_but_is_by_hard_split():
    v = np.random.default_rng(3).normal(-10, 2, 50_000)
    assert (
        T.class_statistics(v, T.otsu(v))["ashman_d"] > 2
    )  # why a hard split can't be used
    assert T.gaussian_mixture(v)["ashman_d"] < 2


@pytest.mark.parametrize("method", ["otsu", "ki"])
def test_degenerate_inputs(method):
    with pytest.raises(T.NotBimodalError):
        T.threshold(np.full(100, -10.0), method)
    with pytest.raises(T.NotBimodalError):
        T.threshold([np.nan] * 100, method)
    with pytest.raises(ValueError):
        T.threshold(np.arange(100.0), "median")


def test_nan_is_ignored():
    x, _ = _scene(0.3)
    y = x.copy()
    y[::7] = np.nan
    assert T.threshold(y, "ki").threshold == pytest.approx(
        T.threshold(x, "ki").threshold, abs=0.2
    )


# ── split-based ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("frac", [0.4, 0.15, 0.03, 0.005])
def test_split_based_is_close_to_the_oracle(frac):
    x, lab = _scene(frac)
    _, e_oracle = _oracle(x, lab)
    r = T.split_based(x, tile=50)
    # measured excess 0.4-0.6 % of the scene: the classes are not Gaussian in dB
    assert _err(x, lab, r.threshold) <= e_oracle + 0.008
    assert r.diagnostics["tiles_used"] >= 1 and r.method == "split"


def test_scene_prior_beats_balanced_when_water_is_rare():
    x, lab = _scene(0.03)
    scene = T.split_based(x, tile=50, prior="scene")
    balanced = T.split_based(x, tile=50, prior="balanced")
    assert balanced.threshold == pytest.approx(scene.diagnostics["pooled_threshold"])
    assert _err(x, lab, scene.threshold) < 0.6 * _err(x, lab, balanced.threshold)
    assert scene.diagnostics["scene_fraction_low"] == pytest.approx(0.03, abs=0.015)


def test_split_based_works_when_edges_fall_on_tile_boundaries():
    x, lab = _scene(0.25, shift=0)  # water block edge exactly at tile edges
    r = T.split_based(x, tile=50)
    assert _err(x, lab, r.threshold) < 0.03


def test_split_based_refuses_a_scene_without_water():
    x = 10 * np.log10(np.random.default_rng(4).gamma(4, 0.25, (400, 400)) * 0.1)
    with pytest.raises(T.NotBimodalError, match="bimodal"):
        T.split_based(x)


def test_split_based_ignores_invalid_tiles():
    x, lab = _scene(0.15)
    y = x.copy()
    y[:, :200] = np.nan
    r = T.split_based(y, tile=50)
    assert np.isfinite(r.threshold)
    with pytest.raises(T.NotBimodalError):
        T.split_based(np.full((300, 300), np.nan))


# ── processor and CLI ────────────────────────────────────────────────────


@pytest.fixture
def rasters(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    x, lab = _scene(0.15)
    out = {}
    for name, data, units in (
        ("db", x, "dB"),
        ("lin", 10 ** (x / 10), "linear power"),
        ("flat", np.full(x.shape, -10.0), "dB"),
    ):
        p = tmp_path / f"{name}.tif"
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            width=x.shape[1],
            height=x.shape[0],
            count=1,
            dtype="float32",
            crs="EPSG:32630",
            transform=from_origin(0, 0, 10, 10),
            nodata=-9999,
        ) as d:
            d.write(data.astype("float32"), 1)
            d.update_tags(UNITS=units)
        out[name] = p
    return out


def test_processor_threshold_is_in_db_whatever_the_scale(rasters):
    from pygeofetch.processing.sar import SARProcessor

    a = SARProcessor().threshold(rasters["db"], "ki")
    b = SARProcessor().threshold(rasters["lin"], "ki")
    assert a.success and b.success
    assert a.metadata["threshold_db"] == pytest.approx(
        b.metadata["threshold_db"], abs=0.01
    )
    assert b.metadata["input_scale"] == "linear"
    s = SARProcessor().threshold(rasters["db"])  # default split
    assert s.metadata["method"] == "split" and -18 < s.metadata["threshold_db"] < -13


def test_processor_threshold_fails_without_two_classes(rasters):
    from pygeofetch.processing.sar import SARProcessor

    r = SARProcessor().threshold(rasters["flat"])
    assert not r.success and "bimodal" in r.error


def test_cli_threshold(rasters):
    from click.testing import CliRunner

    from pygeofetch.cli.sar_commands import sar

    res = CliRunner().invoke(sar, ["threshold", str(rasters["db"]), "--method", "ki"])
    assert res.exit_code == 0 and "dB" in res.output
    res = CliRunner().invoke(sar, ["threshold", str(rasters["flat"])])
    assert res.exit_code == 1
