"""
Flood classification v2 (AUDIT.md P3.1), on a synthetic event with speckle
in VV and VH: a permanent lake, a new flood, a built-up patch whose
backscatter rises (double bounce) and a radar shadow (dark on both dates).
16 looks: change detection runs on despeckled images (Quegan-Yu,
multilooking); one test shows what raw 4-look data costs.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("scipy")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.sar import flood as F  # noqa: E402

H = W = 300
LAKE = (slice(20, 80), slice(20, 80))
FLOOD = (slice(150, 250), slice(50, 200))
URBAN = (slice(20, 60), slice(200, 260))
SHADOW = (slice(260, 290), slice(230, 290))
# (pre, post) dB per polarisation
LEVELS = {
    "vv": {
        "land": (-9, -9),
        "lake": (-21, -21),
        "flood": (-9, -20),
        "urban": (-7, -1),
        "shadow": (-24, -24),
    },
    "vh": {
        "land": (-16, -16),
        "lake": (-27, -27),
        "flood": (-16, -26),
        "urban": (-12, -6),
        "shadow": (-30, -30),
    },
}


def _truth(name):
    t = np.zeros((H, W), bool)
    t[{"lake": LAKE, "flood": FLOOD, "urban": URBAN, "shadow": SHADOW}[name]] = True
    return t


def _image(pol, date, seed, looks=16):
    db = np.full((H, W), float(LEVELS[pol]["land"][date]))
    for name, sl in (
        ("lake", LAKE),
        ("flood", FLOOD),
        ("urban", URBAN),
        ("shadow", SHADOW),
    ):
        db[sl] = LEVELS[pol][name][date]
    rng = np.random.default_rng(seed)
    return 10 * np.log10(10 ** (db / 10) * rng.gamma(looks, 1 / looks, (H, W)))


def _write(
    path, data, units="dB", origin=(500000.0, 4500000.0), dtype="float32", nodata=None
):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=W,
        height=H,
        count=1,
        dtype=dtype,
        crs="EPSG:32630",
        transform=from_origin(*origin, 10, 10),
        nodata=nodata,
    ) as d:
        d.write(np.asarray(data).astype(dtype), 1)
        if units:
            d.update_tags(UNITS=units)
    return path


@pytest.fixture(scope="module")
def event(tmp_path_factory):
    d = tmp_path_factory.mktemp("event")
    files = {}
    for i, (pol, date) in enumerate((("vv", 0), ("vv", 1), ("vh", 0), ("vh", 1))):
        name = f"{'pre' if date == 0 else 'post'}_{pol}"
        files[name] = _write(d / f"{name}.tif", _image(pol, date, seed=i))
    mask = np.zeros((H, W), np.uint8)
    mask[SHADOW] = 1  # shadow, as terrain_correct(mask=True) writes it
    files["mask"] = _write(d / "mask.tif", mask, units=None, dtype="uint8", nodata=255)
    return files


def _read(p):
    with rasterio.open(p) as s:
        return s.read(1), s.tags()


def _scores(classes, cls, truth):
    hit = classes == cls
    tp = (hit & truth).sum()
    return tp / max(truth.sum(), 1), tp / max(hit.sum(), 1)  # recall, precision


def test_classes_with_automatic_thresholds(event, tmp_path):
    r = F.flood_classify(
        event["post_vv"],
        tmp_path / "c.tif",
        pre=event["pre_vv"],
        layover_shadow_mask=event["mask"],
        min_area_m2=2000,
    )
    c, tags = _read(tmp_path / "c.tif")
    rec, prec = _scores(c, F.FLOOD, _truth("flood"))
    assert rec > 0.97 and prec > 0.97
    rec, prec = _scores(c, F.PERMANENT, _truth("lake"))
    assert rec > 0.97 and prec > 0.9
    assert (c[_truth("shadow")] == F.NODATA).all()
    assert not (c == F.INCREASE).any()  # not asked for
    th = r.metadata["thresholds"]
    assert (
        th["post_vv"]["source"] == "split-based"
        and -20 < th["post_vv"]["threshold_db"] < -10
    )
    assert th["change_vv"]["threshold_db"] < 0
    assert r.metadata["layover_shadow_masked_pixels"] == _truth("shadow").sum()
    assert r.metadata["area_km2"]["open flood water"] == pytest.approx(
        1.5, rel=0.05
    )  # 100x150 px
    assert "open flood water" in tags["CLASSES"]


def test_shadow_reads_as_permanent_water_without_the_mask(event, tmp_path):
    F.flood_classify(event["post_vv"], tmp_path / "c.tif", pre=event["pre_vv"])
    c, _ = _read(tmp_path / "c.tif")
    assert (c[_truth("shadow")] == F.PERMANENT).mean() > 0.95


def test_increase_class(event, tmp_path):
    F.flood_classify(
        event["post_vv"],
        tmp_path / "raw.tif",
        pre=event["pre_vv"],
        detect_increase=True,
        increase_db=3.0,
    )
    raw, _ = _read(tmp_path / "raw.tif")
    F.flood_classify(
        event["post_vv"],
        tmp_path / "c.tif",
        pre=event["pre_vv"],
        detect_increase=True,
        increase_db=3.0,
        min_area_m2=2000,
    )
    c, _ = _read(tmp_path / "c.tif")
    rec, prec = _scores(c, F.INCREASE, _truth("urban"))
    assert rec > 0.95 and prec > 0.95
    # without the unit, single speckle pixels above +3 dB pass too
    assert _scores(raw, F.INCREASE, _truth("urban"))[1] < prec


def test_dual_polarisation(event, tmp_path):
    r = F.flood_classify(
        event["post_vv"],
        tmp_path / "both.tif",
        pre=event["pre_vv"],
        post_vh=event["post_vh"],
        pre_vh=event["pre_vh"],
        combine="both",
        min_area_m2=2000,
    )
    c, _ = _read(tmp_path / "both.tif")
    rec, prec = _scores(c, F.FLOOD, _truth("flood"))
    assert rec > 0.95 and prec > 0.98
    assert {"post_vv", "post_vh", "change_vv", "change_vh"} <= set(
        r.metadata["thresholds"]
    )
    F.flood_classify(
        event["post_vv"],
        tmp_path / "either.tif",
        pre=event["pre_vv"],
        post_vh=event["post_vh"],
        pre_vh=event["pre_vh"],
        combine="either",
    )
    e, _ = _read(tmp_path / "either.tif")
    assert (e == F.FLOOD).sum() >= (c == F.FLOOD).sum()
    F.flood_classify(
        event["post_vv"],
        tmp_path / "vh.tif",
        pre=event["pre_vv"],
        post_vh=event["post_vh"],
        pre_vh=event["pre_vh"],
        combine="vh",
    )
    assert _scores(_read(tmp_path / "vh.tif")[0], F.FLOOD, _truth("flood"))[0] > 0.95


def test_post_only(event, tmp_path):
    F.flood_classify(event["post_vv"], tmp_path / "c.tif")
    c, _ = _read(tmp_path / "c.tif")
    dark = _truth("flood") | _truth("lake") | _truth("shadow")
    rec, prec = _scores(
        c, F.FLOOD, dark
    )  # without pre, all dark surfaces are one class
    assert rec > 0.97 and prec > 0.95
    with pytest.raises(ValueError, match="pre-event"):
        F.flood_classify(event["post_vv"], tmp_path / "x.tif", detect_increase=True)


def test_given_thresholds_and_ratio_output(event, tmp_path):
    r = F.flood_classify(
        event["post_vv"],
        tmp_path / "c.tif",
        pre=event["pre_vv"],
        threshold_db=-15.0,
        change_db=-5.0,
        ratio_output=tmp_path / "r.tif",
    )
    th = r.metadata["thresholds"]
    assert th["post_vv"] == {"source": "given", "threshold_db": -15.0}
    assert th["change_vv"]["threshold_db"] == -5.0
    ratio, tags = _read(tmp_path / "r.tif")
    post, _ = _read(event["post_vv"])
    pre, _ = _read(event["pre_vv"])
    np.testing.assert_allclose(ratio, post - pre, atol=1e-4)
    assert tags["UNITS"] == "dB"
    side = json.loads((tmp_path / "c.tif.json").read_text())
    assert any(o["path"].endswith("r.tif") for o in side["outputs"])
    with pytest.raises(ValueError, match="decrease"):
        F.flood_classify(
            event["post_vv"], tmp_path / "c.tif", pre=event["pre_vv"], change_db=2.0
        )


def test_scene_without_water_fails_rather_than_guessing(tmp_path):
    from pygeofetch.processing.thresholds import NotBimodalError

    rng = np.random.default_rng(9)
    dry = _write(tmp_path / "dry.tif", 10 * np.log10(0.12 * rng.gamma(4, 0.25, (H, W))))
    with pytest.raises(NotBimodalError, match="Pass a threshold"):
        F.flood_classify(dry, tmp_path / "c.tif")


def test_pre_event_without_water_uses_the_post_threshold(event, tmp_path):
    rng = np.random.default_rng(5)
    pre = _write(tmp_path / "pre.tif", 10 * np.log10(0.12 * rng.gamma(4, 0.25, (H, W))))
    r = F.flood_classify(event["post_vv"], tmp_path / "c.tif", pre=pre)
    assert "post-event threshold" in r.metadata["thresholds"]["pre_vv"]["source"]


def test_pre_on_another_grid_is_reprojected(event, tmp_path):
    pre, _ = _read(event["pre_vv"])
    shifted = _write(
        tmp_path / "pre_shift.tif",
        np.roll(pre, -2, axis=1),
        origin=(500020.0, 4500000.0),
    )  # same ground, origin 2 px east
    r = F.flood_classify(
        event["post_vv"], tmp_path / "c.tif", pre=shifted, min_area_m2=2000
    )
    assert r.metadata["alignment"]["pre"] == "reprojected"
    c, _ = _read(tmp_path / "c.tif")
    assert _scores(c, F.FLOOD, _truth("flood"))[0] > 0.97
    assert (c[:, :2] == F.NODATA).all()  # the pre-event raster starts 2 px east


def test_linear_inputs(event, tmp_path):
    post, _ = _read(event["post_vv"])
    pre, _ = _read(event["pre_vv"])
    lp = _write(tmp_path / "post.tif", 10 ** (post / 10), units="linear power")
    lq = _write(tmp_path / "pre.tif", 10 ** (pre / 10), units="linear power")
    F.flood_classify(lp, tmp_path / "lin.tif", pre=lq, threshold_db=-15, change_db=-5)
    F.flood_classify(
        event["post_vv"],
        tmp_path / "db.tif",
        pre=event["pre_vv"],
        threshold_db=-15,
        change_db=-5,
    )
    np.testing.assert_array_equal(
        _read(tmp_path / "lin.tif")[0], _read(tmp_path / "db.tif")[0]
    )


def test_arguments(event, tmp_path):
    with pytest.raises(ValueError):
        F.flood_classify(event["post_vv"], tmp_path / "c.tif", combine="any")
    with pytest.raises(ValueError):
        F.flood_classify(event["post_vv"], tmp_path / "c.tif", combine="vh")
    with pytest.raises(ValueError):
        F.flood_classify(event["post_vv"], tmp_path / "c.tif", pre_vh=event["pre_vh"])


def test_client_and_cli(event, tmp_path):
    from click.testing import CliRunner

    from pygeofetch.cli.sar_commands import sar
    from pygeofetch.processing.sar import SARProcessor

    r = SARProcessor().flood_classify(
        event["post_vv"], tmp_path / "c.tif", pre=event["pre_vv"]
    )
    assert r.success
    res = CliRunner().invoke(
        sar,
        [
            "flood-classify",
            str(event["post_vv"]),
            "-o",
            str(tmp_path / "k.tif"),
            "--pre",
            str(event["pre_vv"]),
            "--layover-shadow-mask",
            str(event["mask"]),
            "--increase",
            "3",
            "--min-area",
            "2000",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "open flood water" in res.output
    c, _ = _read(tmp_path / "k.tif")
    assert set(np.unique(c)) <= {0, 1, 2, 3, 255}


def test_raw_four_look_speckle_costs_flood_recall(tmp_path):
    """Why the docs say to despeckle first."""
    post = _write(tmp_path / "post.tif", _image("vv", 1, 1, looks=4))
    pre = _write(tmp_path / "pre.tif", _image("vv", 0, 0, looks=4))
    F.flood_classify(post, tmp_path / "c.tif", pre=pre)
    rec4, _ = _scores(_read(tmp_path / "c.tif")[0], F.FLOOD, _truth("flood"))
    assert 0.8 < rec4 < 0.95
