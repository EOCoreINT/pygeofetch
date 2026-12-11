"""
Validation and exposure (AUDIT.md P4): rasterize, accuracy (wall-to-wall
and the Olofsson et al. 2014 sample-based estimator), exposure statistics
and the Sentinel-2 water reference, on synthetic data.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import box  # noqa: E402

from pygeofetch.processing.exposure import exposure  # noqa: E402
from pygeofetch.processing.rasterize import rasterize_vector  # noqa: E402
from pygeofetch.validation import accuracy as A  # noqa: E402
from pygeofetch.validation.optical_reference import water_reference  # noqa: E402

UTM = "EPSG:32630"
X0, Y0 = 500000.0, 4500000.0


def _tif(path, data, transform=None, crs=UTM, nodata=None, tags=None):
    data = np.asarray(data)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform or from_origin(X0, Y0, 10, 10),
        nodata=nodata,
    ) as d:
        d.write(data, 1)
        if tags:
            d.update_tags(**tags)
    return path


def _read(p):
    with rasterio.open(p) as s:
        return s.read(1)


def _gdf(geoms, crs=UTM, **cols):
    return gpd.GeoDataFrame(cols, geometry=list(geoms), crs=crs)


# ── 4.1 rasterize ────────────────────────────────────────────────────────


def test_rasterize_reprojects_and_respects_extent(tmp_path):
    like = _tif(tmp_path / "like.tif", np.zeros((100, 100), np.float32))
    poly = box(X0 + 200, Y0 - 600, X0 + 500, Y0 - 300)  # 30 x 30 px
    wgs = _gdf([poly]).to_crs(4326)
    wgs.to_file(tmp_path / "ref.geojson")
    extent = _gdf([box(X0, Y0 - 500, X0 + 1000, Y0)])  # northern half mapped
    r = rasterize_vector(
        tmp_path / "ref.geojson", like, tmp_path / "r.tif", extent=extent
    )
    a = _read(tmp_path / "r.tif")
    assert abs((a == 1).sum() - 30 * 20) <= 40  # north part of the square, edges ±1 px
    assert (a[50:] == 255).all() and set(np.unique(a[:50])) == {0, 1}
    assert r.metadata["outside_extent_pixels"] == 5000
    zones = _gdf(
        [box(X0, Y0 - 1000, X0 + 500, Y0), box(X0 + 500, Y0 - 1000, X0 + 1000, Y0)],
        code=[7, 9],
    )
    rasterize_vector(zones, like, tmp_path / "z.tif", attribute="code")
    z = _read(tmp_path / "z.tif")
    assert (z[:, :50] == 7).all() and (z[:, 50:] == 9).all()
    with pytest.raises(ValueError, match="CRS"):
        rasterize_vector(gpd.GeoDataFrame(geometry=[poly]), like, tmp_path / "x.tif")


# ── 4.2 accuracy ─────────────────────────────────────────────────────────


def test_metrics_of_a_known_matrix():
    m = A.metrics([[50, 10], [5, 35]], ["land", "water"])  # rows map, columns reference
    w = m["classes"]["water"]
    assert m["overall_accuracy"] == pytest.approx(0.85)
    assert w["users_accuracy"] == pytest.approx(35 / 40)
    assert w["producers_accuracy"] == pytest.approx(35 / 45)
    assert w["iou"] == pytest.approx(35 / 50)
    assert w["f1"] == pytest.approx(70 / 85)
    pe = (60 * 55 + 40 * 45) / 100**2
    assert m["kappa"] == pytest.approx((0.85 - pe) / (1 - pe))
    assert m["mcc"] == pytest.approx((35 * 50 - 5 * 10) / np.sqrt(40 * 45 * 60 * 55))
    with pytest.raises(ValueError, match="empty"):
        A.metrics(np.zeros((2, 2)), ["a", "b"])


def test_assess_flood_classes_against_binary_reference(tmp_path):
    pred = np.zeros((100, 100), np.uint8)
    pred[20:60, 20:60] = 1  # flood
    pred[0:10, :] = 2  # permanent water
    pred[90:, :] = 255  # no data
    ref = np.zeros((100, 100), np.uint8)
    ref[20:60, 25:60] = 1  # 200 px of flood the map over-calls
    ref[0:10, :] = 1
    ref[60:65, 20:60] = 1  # 200 px the map missed
    ref[:, 99] = 255  # reference no data column
    p = _tif(tmp_path / "p.tif", pred, nodata=255)
    q = _tif(tmp_path / "q.tif", ref, nodata=255)
    classes = dict(
        prediction_classes={"dry": [0, 3], "water": [1, 2]},
        reference_classes={"dry": [0], "water": [1]},
    )
    r = A.assess(p, q, output=tmp_path / "acc.json", **classes)
    m = r.metadata
    cm = np.array(m["matrix_pixels"])
    assert cm[1, 0] == 200 and cm[0, 1] == 200  # commission, omission
    assert m["pixels_no_data_map"] == 1000 - 10  # last column of the band is NaN in ref
    assert m["pixels_no_data_reference"] == 90
    np.testing.assert_allclose(
        np.array(m["matrix_km2"]), cm * 1e-4, rtol=2e-3
    )  # UTM scale
    assert json.loads((tmp_path / "acc.json").read_text())["labels"] == ["dry", "water"]
    # scoring only new flooding: leave permanent water out
    ex = _tif(tmp_path / "ex.tif", (pred == 2).astype(np.uint8))
    r2 = A.assess(p, q, exclude=ex, **classes)
    assert r2.metadata["pixels_excluded"] == 990
    assert r2.metadata["classes"]["water"]["iou"] == pytest.approx(1400 / 1800)
    with pytest.raises(ValueError, match="names differ"):
        A.assess(
            p,
            q,
            prediction_classes={"a": [0], "b": [1]},
            reference_classes={"dry": [0], "water": [1]},
        )


def test_assess_weights_by_ground_area_on_geographic_grids(tmp_path):
    t = from_origin(10.0, 70.0, 0.5, 0.5)  # 70N to 20N: pixel areas differ ~2.7x
    pred = np.zeros((100, 4), np.uint8)
    ref = np.zeros((100, 4), np.uint8)
    pred[:10, 0] = 1  # error near 70N (small pixels)
    ref[-10:, 0] = 1  # error near 20N (large pixels)
    p = _tif(tmp_path / "p.tif", pred, t, "EPSG:4326", nodata=255)
    q = _tif(tmp_path / "q.tif", ref, t, "EPSG:4326", nodata=255)
    m = A.assess(p, q).metadata
    cm = np.array(m["matrix_km2"])
    assert (
        np.array(m["matrix_pixels"])[1, 0] == np.array(m["matrix_pixels"])[0, 1] == 10
    )
    # same pixel count, ground ratio cos(22.5°)/cos(67.5°) = 2.41
    assert cm[0, 1] / cm[1, 0] == pytest.approx(2.41, rel=0.02)


def test_area_estimate_reproduces_olofsson_2014_example():
    """Olofsson et al. (2014), RSE 148:42-57, section 5 worked example."""
    counts = [[66, 0, 5, 4], [0, 55, 8, 12], [1, 0, 153, 11], [2, 1, 9, 313]]
    areas_ha = [18000, 13500, 288000, 580500]
    r = A.area_estimate(
        counts, areas_ha, ["deforestation", "gain", "forest", "non-forest"]
    )
    d = r["classes"]["deforestation"]
    assert d["area"] == pytest.approx(21158, abs=1)
    assert d["area_ci"] == pytest.approx(6158, abs=5)
    assert d["users_accuracy"] == pytest.approx(0.88)
    assert d["producers_accuracy"] == pytest.approx(0.75, abs=0.005)
    assert r["classes"]["gain"]["area"] == pytest.approx(11686, abs=1)
    assert r["classes"]["gain"]["area_ci"] == pytest.approx(3756, abs=5)
    assert r["overall_accuracy"] == pytest.approx(0.947, abs=0.001)
    assert sum(c["area"] for c in r["classes"].values()) == pytest.approx(sum(areas_ha))
    with pytest.raises(ValueError):
        A.area_estimate([[1, 0], [0, 5]], [1, 1])


def test_stratified_sample(tmp_path):
    m = np.zeros((200, 200), np.uint8)
    m[:20, :20] = 1
    m[-5:, :] = 255
    p = _tif(tmp_path / "m.tif", m, nodata=255)
    pts, strata = A.stratified_sample(
        p, {0: 50, 1: 30}, seed=3, output=tmp_path / "s.csv"
    )
    assert sum(q["map_class"] == 1 for q in pts) == 30 and len(pts) == 80
    assert all(m[q["row"], q["col"]] == q["map_class"] for q in pts)
    assert strata[1]["area_km2"] == pytest.approx(0.04, rel=2e-3)
    again, _ = A.stratified_sample(p, {0: 50, 1: 30}, seed=3)
    assert again == pts
    A.stratified_sample(p, 10, output=tmp_path / "s.geojson")
    assert len(gpd.read_file(tmp_path / "s.geojson")) == 20


# ── 4.3 exposure ─────────────────────────────────────────────────────────


@pytest.fixture()
def hazard(tmp_path):
    h = np.zeros((100, 100), np.uint8)
    h[:, :30] = 1  # 0.3 km² flood in the west
    h[:, 90:] = 255  # 0.1 km² no data in the east
    return _tif(tmp_path / "h.tif", h, nodata=255)


def test_exposure_areas_zones_and_landcover(hazard, tmp_path):
    zones = _gdf(
        [box(X0, Y0 - 1000, X0 + 500, Y0), box(X0 + 500, Y0 - 1000, X0 + 1000, Y0)],
        name=["west", "east"],
    )
    lc = np.full((100, 100), 40, np.uint8)
    lc[:50, :] = 50
    r = exposure(
        hazard,
        tmp_path / "e.csv",
        zones=zones,
        zone_field="name",
        landcover=_tif(tmp_path / "lc.tif", lc, nodata=0),
    )
    west, east = r.metadata["zones"]
    assert west["zone"] == "west"
    assert west["exposed_km2"] == pytest.approx(
        0.3, rel=2e-3
    )  # UTM areal scale ~0.9996²
    assert east["exposed_km2"] == 0 and east["no_data_km2"] == pytest.approx(
        0.1, rel=2e-3
    )
    assert west["exposed_km2_built-up"] == pytest.approx(0.15, rel=2e-3)
    assert west["exposed_km2_cropland"] == pytest.approx(0.15, rel=2e-3)
    assert west["exposed_fraction_of_mapped"] == pytest.approx(0.6)
    assert (tmp_path / "e.csv").read_text().startswith("zone,")


@pytest.mark.parametrize(
    "pop_res", [100.0, 5.0]
)  # coarser and finer than the 10 m hazard
def test_population_is_counted_once(hazard, tmp_path, pop_res):
    n = int(1000 / pop_res)
    per_km2 = 2000.0
    pop = np.full((n, n), per_km2 * (pop_res / 1000) ** 2, np.float32)
    pp = _tif(
        tmp_path / "pop.tif", pop, from_origin(X0, Y0, pop_res, pop_res), nodata=-1
    )
    t = exposure(hazard, population=pp).metadata
    tot = t["total"]
    assert tot["population_exposed"] == pytest.approx(0.3 * per_km2, rel=0.01)
    assert tot["population_unmapped"] == pytest.approx(0.1 * per_km2, rel=0.01)
    assert tot["population_mapped"] + tot["population_unmapped"] == pytest.approx(
        pop.sum(), rel=0.01
    )
    assert ("density" in t["population_method"]) == (pop_res == 100.0)


def test_web_mercator_areas_are_ground_areas(tmp_path):
    from pyproj import Transformer

    x, y = Transformer.from_crs(4326, 3857, always_xy=True).transform(10, 60)
    h = _tif(
        tmp_path / "h.tif",
        np.ones((50, 50), np.uint8),
        from_origin(x, y, 20, 20),
        "EPSG:3857",
        nodata=255,
    )
    nominal = 50 * 50 * 400 / 1e6
    got = exposure(h).metadata["total"]["exposed_km2"]
    assert got == pytest.approx(nominal / 4, rel=0.01)  # sec²(60°) = 4


# ── 4.4 Sentinel-2 water reference ───────────────────────────────────────


def _s2(tmp_path, offset=0):
    rng = np.random.default_rng(0)
    green = np.full((200, 200), 600.0)
    swir = np.full((100, 100), 2200.0)  # 20 m band
    green[50:120, 50:150] = 900.0  # water: green above SWIR
    swir[25:60, 25:75] = 150.0
    green += rng.normal(0, 30, green.shape)
    swir += rng.normal(0, 30, swir.shape)
    g = _tif(
        tmp_path / "B03.tif",
        np.clip(green - offset, 1, None).astype(np.uint16),
        nodata=0,
    )
    s = _tif(
        tmp_path / "B11.tif",
        np.clip(swir - offset, 1, None).astype(np.uint16),
        from_origin(X0, Y0, 20, 20),
        nodata=0,
    )
    truth = np.zeros((200, 200), bool)
    truth[50:120, 50:150] = True
    return g, s, truth


def test_water_reference_mndwi_with_scl(tmp_path):
    g, s, truth = _s2(tmp_path)
    scl = np.full((100, 100), 4, np.uint8)
    scl[:10, :] = 9  # cloud
    sc = _tif(tmp_path / "SCL.tif", scl, from_origin(X0, Y0, 20, 20))
    r = water_reference(g, s, tmp_path / "w.tif", scl=sc)
    w = _read(tmp_path / "w.tif")
    assert (w[:20] == 255).all() and r.metadata["scl_masked_pixels"] == 20 * 200
    inner = truth.copy()
    inner[48:52], inner[118:122], inner[:, 48:52], inner[:, 148:152] = (False,) * 4
    assert (w[inner] == 1).all()
    assert ((w == 1) & ~truth).sum() < 0.01 * (~truth).sum()
    assert r.metadata["threshold_source"] == "split-based"


def test_water_reference_needs_the_boa_offset(tmp_path):
    """Baseline >= 04.00 DNs carry +1000. The sign of the index does not
    change (threshold 0 is safe), but its magnitude shrinks toward 0, so any
    other threshold, automatic ones included, needs offset=-1000."""
    g, s, truth = _s2(tmp_path, offset=-1000)
    for thr in (0.0, 0.3):
        water_reference(g, s, tmp_path / "ok.tif", threshold=thr, offset=-1000)
        water_reference(g, s, tmp_path / "bad.tif", threshold=thr)
        ok, bad = _read(tmp_path / "ok.tif"), _read(tmp_path / "bad.tif")
        assert (ok[truth] == 1).mean() > 0.95
        if thr == 0.0:
            np.testing.assert_array_equal(ok, bad)
        else:
            assert (bad[truth] == 1).mean() < 0.05  # water index 0.24 instead of 0.71


def test_water_reference_without_water_fails(tmp_path):
    from pygeofetch.processing.thresholds import NotBimodalError

    rng = np.random.default_rng(1)
    g = _tif(
        tmp_path / "g.tif", (600 + rng.normal(0, 30, (200, 200))).astype(np.uint16)
    )
    s = _tif(
        tmp_path / "s.tif", (2200 + rng.normal(0, 30, (200, 200))).astype(np.uint16)
    )
    with pytest.raises(NotBimodalError, match="threshold=0.0"):
        water_reference(g, s, tmp_path / "w.tif")


# ── client and CLI ───────────────────────────────────────────────────────


def test_client_and_cli(hazard, tmp_path):
    from click.testing import CliRunner

    from pygeofetch.cli.postprocess_commands import post
    from pygeofetch.processing.postprocessor import PostProcessor

    assert PostProcessor().exposure(hazard).success
    _gdf([box(X0, Y0 - 1000, X0 + 300, Y0)]).to_file(tmp_path / "ref.geojson")
    run = CliRunner().invoke
    res = run(
        post,
        [
            "rasterize",
            str(tmp_path / "ref.geojson"),
            str(hazard),
            "-o",
            str(tmp_path / "ref.tif"),
        ],
    )
    assert res.exit_code == 0, res.output
    res = run(
        post,
        [
            "accuracy",
            str(hazard),
            str(tmp_path / "ref.tif"),
            "-o",
            str(tmp_path / "a.json"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "OA 1.0000" in res.output
    res = run(post, ["exposure", str(hazard), "-o", str(tmp_path / "e.csv")])
    assert res.exit_code == 0 and "exposed 0.300" in res.output, res.output
