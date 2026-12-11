"""
Terrain flattening, local incidence angle and layover/shadow masks
(AUDIT.md P2.4, P2.5), on the synthetic acquisition of tests/s1_synthetic.py.

Checks against geometry worked out by hand, not against the code itself:

* forward geolocation agrees with the synthetic scene's own forward model;
* flat ground: gamma0_T / beta0 = tan(incidence) (Small 2011 reduces to the
  ellipsoid gamma0), no layover or shadow;
* planes tilted in range by 15°: local incidence = incidence -/+ 15°, and
  A_beta / A_gamma = tan(local incidence);
* a 300 m ridge with a 60° foreslope and a 75° back slope at 30° incidence:
  layover reaches H·cot(incidence) in front of the crest and shadow ends
  H·tan(incidence) behind it;
* the product route (gamma0_T, mask, LIA files, provenance) and the CLI.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("pyproj")
from pyproj import Transformer  # noqa: E402

from pygeofetch.sar import geocoding as geo  # noqa: E402
from pygeofetch.sar import rtc  # noqa: E402

from . import s1_synthetic as syn  # noqa: E402
from . import test_terrain_correction as tc  # noqa: E402

_radar_raster, _write_dem = tc._radar_raster, tc._write_dem
geom, table, product = tc.geom, tc.table, tc.product  # shared fixtures


@pytest.fixture(scope="module")
def orbit(geom):
    return geo.Orbit.from_geometry(geom)


@pytest.fixture(scope="module")
def range_axis(geom, table):
    """Horizontal distance (m) along ground range, away from the track, from
    the scene centre; and the incidence angle there (degrees)."""
    tm = 0.5 * syn.H * syn.DT
    pts = [
        syn.forward(tm, float(geom.slant_range(s * syn.DR, tm)), 0.0)[:2]
        for s in (syn.W / 2 - 50, syn.W / 2 + 50)
    ]
    crs = geo.utm_crs_for(*pts[0])
    tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    (x0, y0), (x1, y1) = [tr.transform(*p) for p in pts]
    n = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / n, (y1 - y0) / n
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def dist(lon, lat):
        x, y = tr.transform(lon, lat)
        return (np.asarray(x) - xc) * ux + (np.asarray(y) - yc) * uy

    lonc, latc = 0.5 * (pts[0][0] + pts[1][0]), 0.5 * (pts[0][1] + pts[1][1])
    rc = geo.radar_coordinates(
        np.array([lonc]), np.array([latc]), np.zeros(1), geom, table
    )
    up = geo.ecef_from_geodetic(latc, lonc, 0.0)
    inc = math.degrees(math.acos(float(-rc["look"][0] @ (up / np.linalg.norm(up)))))
    return dist, inc


def _beta_raster(path):
    p = _radar_raster(path, np.ones((syn.H, syn.W)))
    with rasterio.open(p, "r+") as ds:
        ds.update_tags(CALIBRATION="beta0")
    return p


def _run(tmp_path, geom, orbit, fn, name, **kw):
    dem = _write_dem(tmp_path / f"{name}_dem.tif", geom, fn=fn)
    out = tmp_path / f"{name}.tif"
    paths = {
        "mask": tmp_path / f"{name}_mask.tif",
        "lia": tmp_path / f"{name}_lia.tif",
        "anf": tmp_path / f"{name}_anf.tif",
    }
    meta = rtc.geocode_rtc(
        _beta_raster(tmp_path / f"{name}_beta.tif"),
        geom,
        orbit,
        dem,
        out,
        mask_output=paths["mask"],
        lia_output=paths["lia"],
        anf_output=paths["anf"],
        **kw,
    )
    arrays = {}
    for k, p in [("gamma", out)] + list(paths.items()):
        with rasterio.open(p) as s:
            arrays[k] = s.read(1)
            transform, crs = s.transform, s.crs
    rr, cc = np.mgrid[0 : arrays["gamma"].shape[0], 0 : arrays["gamma"].shape[1]]
    x = transform.c + (cc + 0.5) * transform.a
    y = transform.f + (rr + 0.5) * transform.e
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    arrays["lon"], arrays["lat"] = np.asarray(lon), np.asarray(lat)
    return meta, arrays


def _interior(a, geom, table, height, margin=2.0):
    """Output pixels at least `margin` radar pixels inside the radar raster."""
    ok = np.isfinite(a["gamma"])
    rc = geo.radar_coordinates(
        a["lon"][ok], a["lat"][ok], height(a["lon"][ok], a["lat"][ok]), geom, table
    )
    edge = np.minimum.reduce(
        [rc["line"], syn.H - 1 - rc["line"], rc["sample"], syn.W - 1 - rc["sample"]]
    )
    sel = np.zeros_like(ok)
    sel[ok] = edge > margin
    return sel


# ── geometry ─────────────────────────────────────────────────────────────


def test_ground_point_matches_scene_forward_model(geom, table):
    for line, sample, h in [
        (0, 0, 0.0),
        (50, 40, 0.0),
        (350, 260, 1200.0),
        (399, 299, -50.0),
    ]:
        t = line * syn.DT
        R = float(geom.slant_range(sample * syn.DR, t))
        P = rtc.ground_point(np.array([t]), R, h, table)[0]
        lon, lat, _ = syn.forward(t, R, h)
        assert np.linalg.norm(P - geo.ecef_from_geodetic(lat, lon, h)) < 1e-3


def test_geodetic_from_ecef_round_trip():
    lat, lon, h = (
        np.array([0.0, 45.3, -71.2, 89.9]),
        np.array([0.0, -3.7, 120.0, 10.0]),
        np.array([0.0, 1200.0, -30.0, 5000.0]),
    )
    la, lo, hh = rtc.geodetic_from_ecef(geo.ecef_from_geodetic(lat, lon, h))
    np.testing.assert_allclose(la, lat, atol=1e-9)
    np.testing.assert_allclose(lo, lon, atol=1e-9)
    np.testing.assert_allclose(hh, h, atol=1e-4)


def test_beta_area_is_slant_pixel_area(geom, table):
    ba = rtc.BetaArea(geom, table, 0, 0, syn.H, syn.W)
    # azimuth ground spacing ~ satellite ground speed x line interval (~10 m),
    # slant spacing = ground spacing x sin(incidence)
    a = ba(np.array([200.0]), np.array([150.0]))[0]
    assert (
        10.0 * syn.DR * math.sin(math.radians(25))
        < a
        < 10.5 * syn.DR * math.sin(math.radians(35))
    )


# ── flattening ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("oversample", [1, 2])
def test_flat_ground_gamma0T_is_beta0_tan_incidence(
    tmp_path, geom, orbit, table, oversample
):
    flat = lambda lo, la, g=None: np.full(np.shape(lo), 200.0)  # noqa: E731
    meta, a = _run(tmp_path, geom, orbit, flat, "flat", oversample=oversample)
    assert meta["flattening_oversample"] == oversample
    ok = np.isfinite(a["gamma"])
    assert ok.sum() > 0.8 * syn.H * syn.W
    ratio = a["gamma"][ok] / np.tan(np.radians(a["lia"][ok]))  # beta0 = 1
    assert np.abs(ratio - 1).max() < 1e-3  # 0.004 dB, radar edges included
    np.testing.assert_allclose(a["anf"][ok], a["gamma"][ok], rtol=1e-6)
    assert meta["mask_counts"]["clear"] == meta["mask_counts"]["mapped"]
    assert set(np.unique(a["mask"])) <= {rtc.MASK_CLEAR, rtc.MASK_NODATA}
    assert 25 < np.nanmin(a["lia"]) and np.nanmax(a["lia"]) < 40
    with rasterio.open(tmp_path / "flat.tif") as s:
        assert s.tags()["CALIBRATION"] == "gamma0_T"
        assert "Small 2011" in s.tags()["TERRAIN_FLATTENING"]


@pytest.mark.parametrize("slope_deg", [15.0, -15.0])
def test_range_slope_local_incidence_and_area(
    tmp_path, geom, orbit, table, range_axis, slope_deg
):
    """Positive slope faces the sensor (height rises away from the track)."""
    dist, inc = range_axis
    k = math.tan(math.radians(slope_deg))

    def plane(lo, la, g=None):
        return 800.0 + k * dist(lo, la)

    meta, a = _run(tmp_path, geom, orbit, plane, f"slope{slope_deg:+.0f}")
    sel = _interior(a, geom, table, plane)
    lia = a["lia"][sel]
    # incidence varies across the swath; compare at the centre column of ranges
    d = dist(a["lon"][sel], a["lat"][sel])
    centre = np.abs(d) < 30
    assert np.mean(lia[centre]) == pytest.approx(inc - slope_deg, abs=0.3)
    # A_beta / A_gamma = tan(local incidence) for a slope in range
    np.testing.assert_allclose(a["anf"][sel], np.tan(np.radians(lia)), rtol=2e-3)
    assert meta["mask_counts"]["shadow"] == meta["mask_counts"]["layover"] == 0


# ── layover and shadow ───────────────────────────────────────────────────


def test_ridge_layover_and_shadow_extents(tmp_path, geom, orbit, table, range_axis):
    dist, inc = range_axis
    H = 300.0
    d_foot = -H / math.tan(math.radians(60))  # foreslope 60° > incidence: layover
    d_back = H / math.tan(math.radians(75))  # back slope 75° > 90° - incidence: shadow

    def ridge(lo, la, g=None):
        d = dist(lo, la)
        return 100.0 + np.where(
            d < d_foot,
            0.0,
            np.where(
                d < 0,
                H * (d - d_foot) / -d_foot,
                np.where(d < d_back, H * (1 - d / d_back), 0.0),
            ),
        )

    meta, a = _run(tmp_path, geom, orbit, ridge, "ridge")
    sel = a["mask"] != rtc.MASK_NODATA
    d = dist(a["lon"][sel], a["lat"][sel])
    m = a["mask"][sel]
    layover = (m & rtc.MASK_LAYOVER) > 0
    shadow = (m & rtc.MASK_SHADOW) > 0
    t = math.radians(inc)
    lay_start = -H / math.tan(t)  # ground in front of the crest overlaid by it
    sh_end = H * math.tan(t)  # where the ray grazing the crest meets the ground

    # the whole foreslope and the ground it overlays, and nothing nearer; the
    # coverage count steps from 3 to 1 over about a radar pixel at the fold
    # edges (slope foot = farthest range of the fold, crest = nearest)
    fold_edges = (np.abs(d - d_foot) < 20) | (d > -20)
    assert layover[(d > lay_start + 30) & ~fold_edges].all()
    assert not layover[d < lay_start - 30].any()
    # the back slope and the ground hidden behind it, and nothing farther
    # (the foot of the back slope is the look-angle fold's edge: one pixel)
    assert shadow[(d > 15) & (d < sh_end - 30) & (np.abs(d - d_back) > 10)].all()
    assert not shadow[d > sh_end + 30].any()
    assert not (layover | shadow)[d > sh_end + 30].any()
    assert not shadow[d < -10].any()
    # LIA (unsigned): the foreslope's normal is tilted past the line of sight
    # by 60° - incidence; the back slope faces away (> 90°)
    lia = a["lia"][sel]
    # (more than a DEM cell, ~30 m at 1", from the slope breaks, which the
    # DEM's bilinear interpolation rounds off)
    np.testing.assert_allclose(
        lia[(d > d_foot + 40) & (d < -40)], 60.0 - inc, atol=0.25
    )
    assert np.all(lia[(d > 10) & (d < d_back - 10)] > 90.0)


def test_flatten_needs_beta0(tmp_path, geom, orbit):
    dem = _write_dem(tmp_path / "dem.tif", geom)
    sig = _radar_raster(tmp_path / "s.tif", np.ones((syn.H, syn.W)))
    with rasterio.open(sig, "r+") as ds:
        ds.update_tags(CALIBRATION="sigma0")
    with pytest.raises(ValueError, match="beta0"):
        rtc.geocode_rtc(sig, geom, orbit, dem, tmp_path / "o.tif")
    # without flattening any calibration is geocoded, with the geometry layers
    meta = rtc.geocode_rtc(
        sig,
        geom,
        orbit,
        dem,
        tmp_path / "o.tif",
        flatten=False,
        mask_output=tmp_path / "m.tif",
    )
    assert meta["terrain_flattened"] is False
    with rasterio.open(tmp_path / "o.tif") as s:
        assert s.tags()["CALIBRATION"] == "sigma0"
        assert np.nanmax(np.abs(s.read(1) - 1.0)) < 1e-6


def test_matches_geocode_grd_without_flattening(tmp_path, geom, orbit):
    dem = _write_dem(tmp_path / "dem.tif", geom)
    vals = np.add.outer(np.arange(syn.H), 2.0 * np.arange(syn.W)) + 1.0
    r = _radar_raster(tmp_path / "r.tif", vals)
    geo.geocode_grd(r, geom, orbit, dem, tmp_path / "a.tif")
    rtc.geocode_rtc(r, geom, orbit, dem, tmp_path / "b.tif", flatten=False)
    with rasterio.open(tmp_path / "a.tif") as a, rasterio.open(tmp_path / "b.tif") as b:
        assert a.transform == b.transform
        x, y = a.read(1), b.read(1)
    both = np.isfinite(x) & np.isfinite(y)
    assert both.sum() > 0.99 * np.isfinite(x).sum()
    # float32 output: older numpy/scipy/rasterio (CI on Python 3.10) differ by up to ~2e-4
    np.testing.assert_allclose(y[both], x[both], rtol=5e-4)


def test_disk_accumulators_match_memory(tmp_path, geom, orbit, range_axis, monkeypatch):
    """Large scenes keep the simulation on disk; results must not change."""
    dist, _ = range_axis

    def plane(lo, la, g=None):
        return 500.0 + 0.2 * dist(lo, la)

    _, mem = _run(tmp_path, geom, orbit, plane, "mem")
    monkeypatch.setattr(rtc, "_MEMMAP_PIXELS", 10)
    _, disk = _run(tmp_path, geom, orbit, plane, "disk")
    for k in ("gamma", "mask", "lia"):
        np.testing.assert_array_equal(disk[k], mem[k])
    assert not list(tmp_path.glob(".rtc_*"))  # work files removed


# ── product route ────────────────────────────────────────────────────────


def test_product_gamma0T_with_layers(product, tmp_path):
    from pygeofetch.processing.sar import SARProcessor

    z, dem = product
    out = tmp_path / "g.tif"
    r = SARProcessor().terrain_correct(
        z,
        out,
        output_type="gamma0_T",
        in_db=False,
        dem=dem,
        orbit="annotation",
        remove_noise=False,
        mask=True,
        incidence_angle=True,
    )
    assert r.success and r.metadata["terrain_flattened"]
    mask, lia = tmp_path / "g_mask.tif", tmp_path / "g_lia.tif"
    assert r.metadata["mask"] == str(mask) and r.metadata["incidence_angle"] == str(lia)
    with rasterio.open(out) as s, rasterio.open(lia) as l_, rasterio.open(mask) as m_:
        g, inc, mk = s.read(1), l_.read(1), m_.read(1)
        assert s.tags()["CALIBRATION"] == "gamma0_T"
        assert s.tags()["CALIBRATION_LUT"] == "betaNought"
        assert m_.dtypes[0] == "uint8" and m_.nodata == rtc.MASK_NODATA
    ok = np.isfinite(g)
    assert ok.mean() > 0.25 and np.all(mk[ok] != rtc.MASK_NODATA)
    assert np.all(np.isfinite(inc[ok]))
    side = json.loads(out.with_suffix(".tif.json").read_text())
    roles = {(f["role"], f["path"].split("/")[-1]) for f in side["outputs"]}
    assert ("output", "g_mask.tif") in roles and ("output", "g_lia.tif") in roles
    assert side["parameters"]["output_type"] == "gamma0_T"


def test_plain_product_route_unchanged(product, tmp_path):
    """Without gamma0_T or layers terrain_correct still uses geocode_grd."""
    from pygeofetch.processing.sar import SARProcessor

    z, dem = product
    r = SARProcessor().terrain_correct(
        z, tmp_path / "s.tif", dem=dem, orbit="annotation", remove_noise=False
    )
    assert "terrain_flattened" not in r.metadata and r.metadata["mask"] is None


def test_cli_gamma0T(product, tmp_path):
    from click.testing import CliRunner

    from pygeofetch.cli.sar_commands import sar

    z, dem = product
    res = CliRunner().invoke(
        sar,
        [
            "terrain-correct",
            str(z),
            "-o",
            str(tmp_path / "c.tif"),
            "--dem",
            str(dem),
            "--orbit",
            "annotation",
            "--no-noise-removal",
            "--output-type",
            "gamma0_T",
            "--mask",
            "--lia",
            "--resolution",
            "20",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "c_mask.tif").exists() and (tmp_path / "c_lia.tif").exists()
