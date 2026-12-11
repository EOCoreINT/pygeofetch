"""
Multitemporal stacks (AUDIT.md P3.5): composites in linear power, the
Quegan-Yu filter, maximum flood extent and persistence.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("scipy")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.processing.grid import GridMismatchError  # noqa: E402
from pygeofetch.sar import multitemporal as mt  # noqa: E402


def _write(
    path, data, units="dB", origin=(500000.0, 4500000.0), nodata=None, dtype="float32"
):
    data = np.asarray(data)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype=dtype,
        crs="EPSG:32630",
        transform=from_origin(origin[0], origin[1], 10, 10),
        nodata=nodata,
    ) as d:
        d.write(data.astype(dtype), 1)
        if units:
            d.update_tags(UNITS=units)
    return path


def _read(path, band=1):
    with rasterio.open(path) as s:
        return s.read(band), s.tags()


# ── composites ───────────────────────────────────────────────────────────


def test_mean_of_db_inputs_is_taken_in_power(tmp_path):
    a = _write(tmp_path / "a.tif", np.full((20, 20), -10.0))
    b = _write(tmp_path / "b.tif", np.full((20, 20), -20.0))
    r = mt.temporal_composite([a, b], tmp_path / "m.tif", "mean")
    out, tags = _read(tmp_path / "m.tif")
    expected = 10 * np.log10((0.1 + 0.01) / 2)  # -12.6 dB, not the dB mean -15
    np.testing.assert_allclose(out, expected, atol=1e-4)
    assert tags["UNITS"] == "dB" and tags["COMPOSITE_DOMAIN"] == "linear power"
    assert r.metadata["alignment"] == ["same grid", "same grid"]


def test_mixed_scales_and_output_scale(tmp_path):
    a = _write(tmp_path / "a.tif", np.full((10, 10), -10.0))
    b = _write(tmp_path / "b.tif", np.full((10, 10), 0.01), units="linear power")
    mt.temporal_composite([a, b], tmp_path / "m.tif", "mean", out_scale="linear")
    out, tags = _read(tmp_path / "m.tif")
    np.testing.assert_allclose(out, 0.055, rtol=1e-5)
    assert tags["UNITS"] == "linear power"


@pytest.mark.parametrize(
    "method,expected", [("median", -15.0), ("min", -20.0), ("max", -10.0)]
)
def test_order_statistics(tmp_path, method, expected):
    paths = [
        _write(tmp_path / f"{v}.tif", np.full((5, 5), float(v)))
        for v in (-10, -15, -20)
    ]
    mt.temporal_composite(paths, tmp_path / "o.tif", method)
    np.testing.assert_allclose(_read(tmp_path / "o.tif")[0], expected, atol=1e-4)


def test_nodata_and_min_observations(tmp_path):
    a = np.full((4, 4), -10.0)
    b = np.full((4, 4), -10.0)
    b[0, 0] = np.nan
    pa, pb = _write(tmp_path / "a.tif", a), _write(tmp_path / "b.tif", b)
    mt.temporal_composite([pa, pb], tmp_path / "m1.tif", "mean")
    assert _read(tmp_path / "m1.tif")[0][0, 0] == pytest.approx(-10.0)
    r = mt.temporal_composite([pa, pb], tmp_path / "m2.tif", "mean", min_observations=2)
    assert np.isnan(_read(tmp_path / "m2.tif")[0][0, 0])
    assert r.metadata["observations_min"] == 1


def test_inputs_on_another_grid_are_reprojected_or_refused(tmp_path):
    a = _write(tmp_path / "a.tif", np.full((20, 20), -10.0))
    b = _write(
        tmp_path / "b.tif", np.full((20, 20), -20.0), origin=(500020.0, 4500000.0)
    )
    r = mt.temporal_composite([a, b], tmp_path / "m.tif", "mean")
    assert r.metadata["alignment"] == ["same grid", "reprojected"]
    out = _read(tmp_path / "m.tif")[0]
    assert np.isclose(
        out[5, 0], -10.0, atol=1e-4
    )  # b does not cover the first 2 columns
    assert np.isclose(out[5, 10], 10 * np.log10(0.055), atol=1e-4)
    with pytest.raises(GridMismatchError):
        mt.temporal_composite([a, b], tmp_path / "s.tif", "mean", align="strict")


def test_composite_writes_provenance(tmp_path):
    a = _write(tmp_path / "a.tif", np.full((5, 5), -10.0))
    b = _write(tmp_path / "b.tif", np.full((5, 5), -12.0))
    mt.temporal_composite([a, b], tmp_path / "m.tif", "median")
    side = json.loads((tmp_path / "m.tif.json").read_text())
    assert side["operation"] == "sar.temporal_composite"
    assert {i["role"] for i in side["inputs"]} == {"date0", "date1"}


# ── Quegan-Yu ────────────────────────────────────────────────────────────


def _speckle_stack(tmp_path, n_dates, mu_dates, field=None, looks=1, size=200, seed=0):
    rng = np.random.default_rng(seed)
    field = np.full((size, size), 1.0) if field is None else field
    paths = []
    for k in range(n_dates):
        img = mu_dates[k] * field * rng.gamma(looks, 1 / looks, (size, size))
        paths.append(_write(tmp_path / f"d{k}.tif", img, units="linear power"))
    return paths


def _enl(x):
    x = x[np.isfinite(x)]
    return x.mean() ** 2 / x.var()


def test_quegan_yu_multiplies_the_looks_and_keeps_each_dates_level(tmp_path):
    n = 8
    mu = [0.1 * (1 + 0.5 * k) for k in range(n)]  # every date at its own level
    paths = _speckle_stack(tmp_path, n, mu)
    r = mt.quegan_yu(paths, tmp_path / "qy", window=9, out_scale="linear")
    outs = r.metadata["outputs"]
    assert len(outs) == n
    for k, o in enumerate(outs):
        x = _read(o)[0][10:-10, 10:-10]
        assert x.mean() == pytest.approx(mu[k], rel=0.02)
        assert _enl(x) > 0.8 * n  # 1-look input: ENL ~ 1 before
    assert _enl(_read(paths[0])[0]) < 1.2


def test_quegan_yu_keeps_static_edges_sharp(tmp_path):
    """A step edge present on every date stays sharp; a 9x9 boxcar blurs it."""
    field = np.ones((200, 200))
    field[:, 100:] = 10.0
    paths = _speckle_stack(tmp_path, 12, [0.05] * 12, field=field)
    mt.quegan_yu(paths, tmp_path / "qy", window=9, out_scale="linear")
    qy = _read(tmp_path / "qy" / "d0_qy.tif")[0]
    near_dark, near_bright = qy[20:-20, 98].mean(), qy[20:-20, 101].mean()
    assert near_dark == pytest.approx(0.05, rel=0.15)
    assert near_bright == pytest.approx(0.5, rel=0.15)
    box = mt._local_mean(_read(paths[0])[0].astype(float), 9)
    assert box[20:-20, 98].mean() > 2 * 0.05  # the boxcar smears the bright side in


def test_quegan_yu_nodata(tmp_path):
    paths = _speckle_stack(tmp_path, 3, [0.1] * 3, size=40)
    data = _read(paths[1])[0]
    data[:5] = np.nan
    _write(paths[1], data, units="linear power")
    r = mt.quegan_yu(paths, tmp_path / "qy", window=5)
    o1 = _read(r.metadata["outputs"][1])[0]
    o0 = _read(r.metadata["outputs"][0])[0]
    assert np.isnan(o1[:5]).all() and np.isfinite(o1[5:]).all()
    assert np.isfinite(
        o0
    ).all()  # other dates still filtered there, from the dates seen


def test_quegan_yu_arguments(tmp_path):
    paths = _speckle_stack(tmp_path, 2, [0.1] * 2, size=20)
    with pytest.raises(ValueError):
        mt.quegan_yu(paths, tmp_path / "q", window=4)
    with pytest.raises(ValueError):
        mt.quegan_yu(paths[:1], tmp_path / "q")


# ── flood extent over time ───────────────────────────────────────────────


def _masks(tmp_path):
    m = [
        np.array([[1, 0, 255], [0, 0, 255]]),
        np.array([[1, 1, 255], [0, 255, 255]]),
        np.array([[0, 1, 0], [0, 255, 255]]),
    ]
    return [
        _write(tmp_path / f"m{i}.tif", a, units=None, nodata=255, dtype="uint8")
        for i, a in enumerate(m)
    ]


def test_max_extent(tmp_path):
    r = mt.max_extent(_masks(tmp_path), tmp_path / "max.tif")
    out, _ = _read(tmp_path / "max.tif")
    np.testing.assert_array_equal(out, [[1, 1, 0], [0, 0, 255]])
    assert r.metadata["water_pixels"] == 2 and r.metadata["nodata_pixels"] == 1


def test_persistence(tmp_path):
    mt.persistence(_masks(tmp_path), tmp_path / "p.tif")
    freq, _ = _read(tmp_path / "p.tif", 1)
    obs, _ = _read(tmp_path / "p.tif", 2)
    np.testing.assert_allclose(freq[0], [2 / 3, 2 / 3, 0.0])
    np.testing.assert_allclose(freq[1, :2], [0.0, 0.0])
    assert np.isnan(freq[1, 2])
    np.testing.assert_array_equal(obs[0], [3, 3, 1])
    np.testing.assert_array_equal(obs[1, :2], [3, 1])


def test_masks_must_be_binary(tmp_path):
    bad = _write(
        tmp_path / "bad.tif",
        np.array([[0, 2], [1, 1]]),
        units=None,
        nodata=255,
        dtype="uint8",
    )
    with pytest.raises(ValueError, match="other than 0, 1"):
        mt.max_extent([bad], tmp_path / "x.tif")


# ── client and CLI ───────────────────────────────────────────────────────


def test_client_and_cli(tmp_path):
    from click.testing import CliRunner

    from pygeofetch.cli.sar_commands import sar
    from pygeofetch.processing.sar import SARProcessor

    a = _write(tmp_path / "a.tif", np.full((10, 10), -10.0))
    b = _write(tmp_path / "b.tif", np.full((10, 10), -20.0))
    assert SARProcessor().temporal_composite([a, b], tmp_path / "c.tif").success
    run = CliRunner().invoke
    assert (
        run(
            sar,
            [
                "composite",
                str(a),
                str(b),
                "-o",
                str(tmp_path / "c2.tif"),
                "--method",
                "max",
            ],
        ).exit_code
        == 0
    )
    assert (
        run(sar, ["quegan-yu", str(a), str(b), "-o", str(tmp_path / "q")]).exit_code
        == 0
    )
    masks = [str(p) for p in _masks(tmp_path)]
    assert (
        run(sar, ["max-extent", *masks, "-o", str(tmp_path / "mx.tif")]).exit_code == 0
    )
    assert (
        run(sar, ["persistence", *masks, "-o", str(tmp_path / "ps.tif")]).exit_code == 0
    )
    assert (tmp_path / "q" / "a_qy.tif").exists() and (tmp_path / "ps.tif").exists()


# ── client.preprocess.composite (the general one) ────────────────────────


def _pre():
    from pygeofetch.processing.preprocessor import Preprocessor

    return Preprocessor()


def test_preprocess_composite_db_mean_in_power(tmp_path):
    a = _write(tmp_path / "a.tif", np.full((8, 8), -10.0))
    b = _write(tmp_path / "b.tif", np.full((8, 8), -20.0))
    r = _pre().composite([a, b], "mean", str(tmp_path / "m.tif"))
    assert r.success and r.metadata["domain"] == "linear power"
    out, tags = _read(tmp_path / "m.tif")
    np.testing.assert_allclose(out, 10 * np.log10(0.055), atol=1e-4)
    assert tags["UNITS"] == "dB"


def test_preprocess_composite_legacy_db_mean_warns(tmp_path):
    a = _write(tmp_path / "a.tif", np.full((8, 8), -10.0))
    b = _write(tmp_path / "b.tif", np.full((8, 8), -20.0))
    with pytest.warns(DeprecationWarning, match="dB"):
        r = _pre().composite([a, b], "mean", str(tmp_path / "m.tif"), legacy=True)
    assert r.success
    np.testing.assert_allclose(_read(tmp_path / "m.tif")[0], -15.0, atol=1e-5)


def test_preprocess_composite_untagged_is_unchanged(tmp_path, recwarn):
    a = _write(tmp_path / "a.tif", np.full((8, 8), 0.2), units=None)
    b = _write(tmp_path / "b.tif", np.full((8, 8), 0.6), units=None)
    r = _pre().composite([a, b], "mean", str(tmp_path / "m.tif"))
    np.testing.assert_allclose(_read(tmp_path / "m.tif")[0], 0.4, atol=1e-6)
    assert r.metadata["domain"] == "as given"
    assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]


def test_preprocess_composite_reprojects_offset_inputs(tmp_path):
    a = _write(tmp_path / "a.tif", np.full((10, 10), 1.0), units=None)
    b = _write(
        tmp_path / "b.tif",
        np.full((10, 10), 3.0),
        units=None,
        origin=(500050.0, 4500000.0),
    )
    r = _pre().composite([a, b], "mean", str(tmp_path / "m.tif"))
    assert r.metadata["alignment"] == ["same grid", "reprojected"]
    out = _read(tmp_path / "m.tif")[0]
    assert out[5, 0] == pytest.approx(1.0) and out[5, 8] == pytest.approx(2.0)
    with pytest.raises(GridMismatchError):
        _pre().composite.__wrapped__(
            _pre(), [a, b], "mean", str(tmp_path / "s.tif"), align="strict"
        )


def test_preprocess_composite_ungeoreferenced_falls_back_with_warning(tmp_path):
    import warnings

    from rasterio.errors import NotGeoreferencedWarning

    warnings.simplefilter("ignore", NotGeoreferencedWarning)
    paths = []
    for name, shape, v in (("a", (10, 10), 1.0), ("b", (5, 5), 3.0)):
        p = tmp_path / f"{name}.tif"
        with rasterio.open(
            p,
            "w",
            driver="GTiff",
            width=shape[1],
            height=shape[0],
            count=1,
            dtype="float32",
        ) as d:
            d.write(np.full(shape, v, "float32"), 1)
        paths.append(p)
    with pytest.warns(DeprecationWarning, match="not georeferenced"):
        r = _pre().composite(paths, "mean", str(tmp_path / "m.tif"))
    assert r.success and r.metadata["alignment"][1] == "shape (unchecked)"
