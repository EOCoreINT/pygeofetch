"""
Range-Doppler terrain correction for GRD (AUDIT.md P2.3).

Reference geometry: tests/s1_synthetic.py (analytic orbit, ellipsoid ground
range). Checks:

* backward geocoding agrees with the independent scalar solver of
  pygeofetch.insar.geolocation and with the scene's forward geolocation;
* relief displacement is h / tan(incidence);
* round trip (acceptance): radar rasters holding their own row/column
  numbers are terrain-corrected; every output pixel must read back the
  radar position of its ground point within 0.1 px;
* the product route (calibration + DEM + orbit) on a synthetic .SAFE.zip,
  including AOI crops.

Optional (PYGEOFETCH_TC_GRD=<GRD .SAFE.zip>): geolocation-grid residuals on
a real product.
"""

from __future__ import annotations

import math
import os
import zipfile
from datetime import timedelta

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("pyproj")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.sar import geocoding as geo  # noqa: E402

from . import s1_synthetic as syn  # noqa: E402


@pytest.fixture(scope="module")
def geom():
    return syn.make_geometry()


@pytest.fixture(scope="module")
def table(geom):
    return geo.Orbit.from_geometry(geom).tabulate(-5.0, 5.0)


def plane_height(lon, lat, geom):
    w, s, e, n = syn.footprint(geom)
    return 400.0 + 15000.0 * (lon - 0.5 * (w + e)) + 9000.0 * (lat - 0.5 * (s + n))


def _write_dem(path, geom, height_tag="ellipsoidal", fn=None, margin=0.03):
    w, s, e, n = syn.footprint(geom, margin)
    res = 1.0 / 3600.0
    width, rows = int((e - w) / res) + 1, int((n - s) / res) + 1
    lon = w + (np.arange(width) + 0.5) * res
    lat = n - (np.arange(rows) + 0.5) * res
    lo, la = np.meshgrid(lon, lat)
    h = (fn or plane_height)(lo, la, geom)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=rows,
        count=1,
        dtype="float64",
        crs="EPSG:4326",
        transform=from_origin(w, n, res, res),
    ) as d:
        d.write(h, 1)
        if height_tag:
            d.update_tags(HEIGHT=height_tag)
    return path


# ── geometry ─────────────────────────────────────────────────────────────


def test_matches_independent_scalar_solver(geom, table):
    from pygeofetch.insar.geolocation import (
        find_zero_doppler_time,
        interpolate_orbit_state,
    )

    rng = np.random.default_rng(0)
    w, s, e, n = syn.footprint(geom)
    lon, lat = rng.uniform(w, e, 25), rng.uniform(s, n, 25)
    h = rng.uniform(0, 1500, 25)
    rc = geo.radar_coordinates(lon, lat, h, geom, table)
    times, pos, vel = syn.orbit_vectors()
    pos, vel = [tuple(p) for p in pos], [tuple(v) for v in vel]
    for i in range(25):
        P = tuple(geo.ecef_from_geodetic(lat[i], lon[i], h[i]))
        tz = find_zero_doppler_time(times, pos, vel, P, syn.T0 + timedelta(seconds=0.3))
        S, _ = interpolate_orbit_state(times, pos, vel, tz, degree=7)
        R = math.dist(P, S)
        # invert the analytic ground->slant polynomial independently (bisection)
        lo, hi = -2e4, 2e4
        for _ in range(100):
            g = 0.5 * (lo + hi)
            if np.polynomial.polynomial.polyval(g, geom.conversions[0].grsr) < R:
                lo = g
            else:
                hi = g
        line = (tz - syn.T0).total_seconds() / syn.DT
        assert rc["line"][i] == pytest.approx(line, abs=2e-3)  # 1 µs datetime steps
        assert rc["sample"][i] == pytest.approx(g / syn.DR, abs=1e-4)
    assert rc["valid"].all()


def test_geolocation_grid_residuals_vanish(geom, table):
    chk = geo.geolocation_grid_check(geom, table)
    assert chk["points"] == 25
    assert chk["line_max_px"] < 1e-3 and chk["pixel_max_px"] < 1e-3


def test_relief_displacement_is_h_over_tan_incidence(geom, table):
    w, s, e, n = syn.footprint(geom)
    lon, lat = np.full(3, 0.5 * (w + e)), np.linspace(s, n, 3)
    flat = geo.radar_coordinates(lon, lat, np.zeros(3), geom, table)
    high = geo.radar_coordinates(lon, lat, np.full(3, 1000.0), geom, table)
    up = geo.ecef_from_geodetic(lat, lon, 0.0)
    up /= np.linalg.norm(up, axis=1)[:, None]
    inc = np.arccos(np.einsum("ij,ij->i", -flat["look"], up))
    expected = -1000.0 / np.tan(inc) / syn.DR  # towards the sensor
    np.testing.assert_allclose(high["sample"] - flat["sample"], expected, rtol=2e-3)
    # Along track it moves too, by h·tan(0.19°) ≈ 3.3 m: the geodetic vertical
    # differs from the geocentric direction by ~0.19° at 45° latitude.
    assert np.max(np.abs(high["line"] - flat["line"])) < 0.5


def test_conversion_polynomials_are_consistent(geom):
    chk = geom.conversion_check()
    assert chk["roundtrip_m"] < 1e-3 and chk["near_range_m"] < 1e-3


def test_annotation_roundtrip(geom, table):
    parsed = geo.parse_grd_annotation(syn.annotation_xml(geom))
    assert (parsed.n_lines, parsed.n_samples) == (syn.H, syn.W)
    assert parsed.polarisation == "VV" and parsed.pass_direction == "Ascending"
    assert parsed.geolocation_grid["line"].size == 25
    t2 = geo.Orbit.from_geometry(parsed).tabulate(-5.0, 5.0)
    rng = np.random.default_rng(1)
    w, s, e, n = syn.footprint(geom)
    lon, lat, h = rng.uniform(w, e, 50), rng.uniform(s, n, 50), rng.uniform(0, 900, 50)
    a = geo.radar_coordinates(lon, lat, h, geom, table)
    b = geo.radar_coordinates(lon, lat, h, parsed, t2)
    np.testing.assert_allclose(a["line"], b["line"], atol=1e-4)
    np.testing.assert_allclose(a["sample"], b["sample"], atol=1e-4)


def test_slc_annotation_is_refused():
    with pytest.raises(ValueError, match="not a GRD"):
        geo.parse_grd_annotation("<product><imageAnnotation/></product>")


def test_orbit_outside_coverage_raises(geom):
    with pytest.raises(ValueError, match="outside the orbit"):
        geo.Orbit.from_geometry(geom).lagrange([1000.0])


# ── round trip through a raster ──────────────────────────────────────────


def _radar_raster(path, values, units="linear power"):
    import warnings

    from rasterio.errors import NotGeoreferencedWarning

    warnings.simplefilter("ignore", NotGeoreferencedWarning)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=values.shape[1],
        height=values.shape[0],
        count=1,
        dtype="float64",
    ) as d:
        d.write(values, 1)
        d.update_tags(UNITS=units)
    return path


@pytest.fixture(scope="module")
def ramp_outputs(tmp_path_factory, geom):
    """Terrain-correct rasters holding row+1 and col+1; return the outputs."""
    d = tmp_path_factory.mktemp("tc")
    rows, cols = np.mgrid[0 : syn.H, 0 : syn.W].astype(np.float64)
    dem = _write_dem(d / "dem.tif", geom)
    orb = geo.Orbit.from_geometry(geom)
    out = {}
    for name, arr in (("row", rows + 1.0), ("col", cols + 1.0)):
        meta = geo.geocode_grd(
            _radar_raster(d / f"{name}.tif", arr),
            geom,
            orb,
            dem,
            d / f"{name}_tc.tif",
            resolution=10.0,
        )
        out[name] = d / f"{name}_tc.tif"
        out["meta"] = meta
    return out


def test_round_trip_within_a_tenth_of_a_pixel(ramp_outputs, geom, table):
    from pyproj import Transformer

    with (
        rasterio.open(ramp_outputs["row"]) as a,
        rasterio.open(ramp_outputs["col"]) as b,
    ):
        row, col, t, crs = a.read(1) - 1.0, b.read(1) - 1.0, a.transform, a.crs
        assert a.tags()["TERRAIN_CORRECTED"].startswith("range-Doppler")
    ok = np.isfinite(row) & np.isfinite(col)
    # 10 m output pixels; the radar image covers about H x W pixels of 10 m x 10 m
    assert ok.sum() > 0.8 * syn.H * syn.W
    # independent check at sampled output pixels: their ground point -> radar
    rr, cc = np.nonzero(ok)
    pick = np.random.default_rng(2).choice(rr.size, 400, replace=False)
    rr, cc = rr[pick], cc[pick]
    x, y = t.c + (cc + 0.5) * t.a, t.f + (rr + 0.5) * t.e
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    lon, lat = np.asarray(lon), np.asarray(lat)
    ref = geo.radar_coordinates(lon, lat, plane_height(lon, lat, geom), geom, table)
    assert np.max(np.abs(row[rr, cc] - ref["line"])) < 0.1
    assert np.max(np.abs(col[rr, cc] - ref["sample"])) < 0.1


def test_round_trip_against_forward_geolocation(ramp_outputs, geom):
    """Points simulated forward from radar (t, R, h) land back on their pixel."""
    from pyproj import Transformer

    with (
        rasterio.open(ramp_outputs["row"]) as a,
        rasterio.open(ramp_outputs["col"]) as b,
    ):
        row, col, t, crs = a.read(1) - 1.0, b.read(1) - 1.0, a.transform, a.crs
    to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    worst = 0.0
    for line, sample in [(50, 40), (200, 150), (350, 260), (120, 220)]:
        tt = line * syn.DT
        R = float(geom.slant_range(sample * syn.DR, tt))
        # the ground point on the DEM surface seen at (line, sample)
        h = 400.0
        for _ in range(20):
            lon, lat, _ = syn.forward(tt, R, h)
            h = float(plane_height(lon, lat, geom))
        x, y = to_map.transform(lon, lat)
        c, r = (x - t.c) / t.a, (y - t.f) / t.e
        r, c = r - 0.5, c - 0.5  # pixel-centre coordinates
        r0, c0 = int(np.floor(r)), int(np.floor(c))
        fr, fc = r - r0, c - c0

        def bil(a):
            return (1 - fr) * ((1 - fc) * a[r0, c0] + fc * a[r0, c0 + 1]) + fr * (
                (1 - fc) * a[r0 + 1, c0] + fc * a[r0 + 1, c0 + 1]
            )

        worst = max(worst, abs(bil(row) - line), abs(bil(col) - sample))
    # output grid sampling adds interpolation error on top of geocoding: 10 m pixels
    assert worst < 0.1


def test_output_grid_and_metadata(ramp_outputs, geom):
    meta = ramp_outputs["meta"]
    assert meta["crs"] == geo.utm_crs_for(
        *np.mean(np.reshape(syn.footprint(geom), (2, 2)), 0)
    )
    assert meta["dem_height"] == "ellipsoid"
    assert meta["geolocation_grid_check"]["pixel_max_px"] < 1e-3
    with rasterio.open(ramp_outputs["row"]) as a:
        assert a.res == (10.0, 10.0)
        assert a.crs.to_string() == meta["crs"]


def test_dem_height_is_required_and_orthometric_is_converted(
    tmp_path, geom, monkeypatch
):
    orb = geo.Orbit.from_geometry(geom)
    radar = _radar_raster(tmp_path / "r.tif", np.ones((syn.H, syn.W)))
    untagged = _write_dem(tmp_path / "u.tif", geom, height_tag=None)
    with pytest.raises(ValueError, match="HEIGHT"):
        geo.geocode_grd(radar, geom, orb, untagged, tmp_path / "o.tif")

    # orthometric DEM + constant 50 m geoid == ellipsoidal DEM 50 m higher
    from pygeofetch.processing import geoid

    monkeypatch.setattr(geoid, "get_geoid_grid", lambda *a, **k: "unused")
    monkeypatch.setattr(
        geoid,
        "geoid_undulation",
        lambda lon, lat, *a, **k: np.full(np.shape(lon), 50.0),
    )
    rows = np.mgrid[0 : syn.H, 0 : syn.W][0].astype(np.float64) + 1.0
    radar = _radar_raster(tmp_path / "rows.tif", rows)
    ortho = _write_dem(tmp_path / "o_dem.tif", geom, "orthometric")
    ell = _write_dem(
        tmp_path / "e_dem.tif",
        geom,
        "ellipsoidal",
        fn=lambda lo, la, g: plane_height(lo, la, g) + 50.0,
    )
    a = geo.geocode_grd(radar, geom, orb, ortho, tmp_path / "a.tif")
    b = geo.geocode_grd(radar, geom, orb, ell, tmp_path / "b.tif")
    assert a["dem_height"] == "orthometric"
    with rasterio.open(tmp_path / "a.tif") as x, rasterio.open(tmp_path / "b.tif") as y:
        np.testing.assert_allclose(x.read(1), y.read(1), atol=1e-4)


def test_db_input_is_resampled_in_power(tmp_path, geom):
    orb = geo.Orbit.from_geometry(geom)
    stripes = np.where(np.arange(syn.W) % 2 == 0, 0.0, -10.0)[None, :].repeat(syn.H, 0)
    radar = _radar_raster(tmp_path / "db.tif", stripes, units="dB")
    dem = _write_dem(tmp_path / "dem.tif", geom)
    meta = geo.geocode_grd(radar, geom, orb, dem, tmp_path / "o.tif")
    assert meta["input_scale"] == "db" and meta["output_scale"] == "db"
    with rasterio.open(tmp_path / "o.tif") as s:
        v = s.read(1)
        assert s.tags()["UNITS"] == "dB"
    v = v[np.isfinite(v)]
    # power interpolation never goes below the darker stripe; dB mean of 1 and 0.1
    assert v.min() >= -10.0 - 1e-4 and v.max() <= 1e-4
    assert v.max() > -1.0 and v.min() < -9.0


# ── product route ────────────────────────────────────────────────────────


A_CAL = 600.0


def _dn():
    rows, cols = np.mgrid[0 : syn.H, 0 : syn.W]
    dn = 200 + (rows // 4) + 2 * (cols // 3)
    return dn.astype(np.uint16)


@pytest.fixture(scope="module")
def product(tmp_path_factory, geom):
    d = tmp_path_factory.mktemp("safe")
    safe = "S1A_IW_GRDH_1SDV_20210601T120000_20210601T120001_000001_000001_ABCD.SAFE"
    stem = "s1a-iw-grd-vv-20210601t120000-20210601t120001-000001-000001-001"
    meas = d / "m.tiff"
    from rasterio.control import GroundControlPoint

    g = geom.geolocation_grid
    gcps = [
        GroundControlPoint(
            row=float(g["line"][i]),
            col=float(g["pixel"][i]),
            x=float(g["lon"][i]),
            y=float(g["lat"][i]),
            z=float(g["height"][i]),
        )
        for i in range(g["line"].size)
    ]
    with rasterio.open(
        meas, "w", driver="GTiff", width=syn.W, height=syn.H, count=1, dtype="uint16"
    ) as m:
        m.gcps = (gcps, "EPSG:4326")  # products carry the geolocation grid as GCPs
        m.write(_dn(), 1)
    lines, pix = [0, syn.H // 2, syn.H - 1], [0, syn.W // 2, syn.W - 1]
    vec = "".join(
        f'<calibrationVector><line>{ln}</line><pixel count="3">'
        + " ".join(map(str, pix))
        + "</pixel>"
        + "".join(
            f"<{k}>" + " ".join(f"{A_CAL:.1f}" for _ in pix) + f"</{k}>"
            for k in ("sigmaNought", "betaNought", "gamma", "dn")
        )
        + "</calibrationVector>"
        for ln in lines
    )
    cal = f'<calibration><calibrationVectorList count="3">{vec}</calibrationVectorList></calibration>'
    z = d / f"{safe}.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.write(meas, f"{safe}/measurement/{stem}.tiff")
        zf.writestr(f"{safe}/annotation/{stem}.xml", syn.annotation_xml(geom))
        zf.writestr(f"{safe}/annotation/calibration/calibration-{stem}.xml", cal)
    dem = _write_dem(d / "dem.tif", geom)
    return z, dem


def test_product_terrain_correct(product, geom, table, tmp_path):
    from pyproj import Transformer

    from pygeofetch.processing.provenance import read_sidecar
    from pygeofetch.processing.sar import SARProcessor

    z, dem = product
    r = SARProcessor().terrain_correct(
        z,
        tmp_path / "tc.tif",
        dem=dem,
        orbit="annotation",
        remove_noise=False,
        in_db=False,
    )
    assert r.success, r.error
    m = r.metadata
    assert m["orbit_kind"] == "annotation" and m["calibration_lut"] == "sigmaNought"
    assert m["geolocation_grid_check"]["line_max_px"] < 1e-3
    with rasterio.open(r.output_path) as s:
        out, t, crs, tags = s.read(1), s.transform, s.crs, s.tags()
    assert tags["CALIBRATION"] == "sigma0" and tags["UNITS"] == "linear power"
    assert tags["TERRAIN_CORRECTED"].startswith("range-Doppler")
    assert "RADAR_ROW_OFFSET" not in tags
    sigma = _dn().astype(np.float64) ** 2 / A_CAL**2
    rr, cc = np.nonzero(np.isfinite(out))
    pick = np.random.default_rng(3).choice(rr.size, 300, replace=False)
    rr, cc = rr[pick], cc[pick]
    x, y = t.c + (cc + 0.5) * t.a, t.f + (rr + 0.5) * t.e
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    lon, lat = np.asarray(lon), np.asarray(lat)
    ref = geo.radar_coordinates(lon, lat, plane_height(lon, lat, geom), geom, table)
    expect = geo._bilinear_strict(sigma, ref["line"], ref["sample"])
    # float32 output: older numpy/scipy/rasterio (CI on Python 3.10) differ by up to ~2e-4
    np.testing.assert_allclose(out[rr, cc], expect, rtol=5e-4)
    doc = read_sidecar(r.output_path)
    assert doc["operation"] == "sar.terrain_correct"
    assert [i["role"] for i in doc["inputs"]] == ["product", "dem"]
    assert doc["ancillary"]["orbit_kind"] == "annotation"


def test_aoi_crop_matches_full_scene(product, geom, tmp_path):
    from pygeofetch.processing.sar import SARProcessor

    z, dem = product
    sar = SARProcessor()
    w, s, e, n = syn.footprint(geom)
    aoi = (w + 0.3 * (e - w), s + 0.3 * (n - s), w + 0.7 * (e - w), s + 0.7 * (n - s))
    full = sar.terrain_correct(
        z, tmp_path / "full.tif", dem=dem, orbit="annotation", remove_noise=False
    )
    crop = sar.terrain_correct(
        z,
        tmp_path / "crop.tif",
        dem=dem,
        orbit="annotation",
        remove_noise=False,
        aoi_bbox=aoi,
    )
    assert full.success and crop.success, (full.error, crop.error)
    with rasterio.open(full.output_path) as a, rasterio.open(crop.output_path) as b:
        assert a.crs == b.crs
        # both grids are snapped to multiples of 10 m: the crop is a sub-grid
        dx = (b.transform.c - a.transform.c) / 10.0
        dy = (a.transform.f - b.transform.f) / 10.0
        assert dx == int(dx) and dy == int(dy)
        A = a.read(1)[int(dy) : int(dy) + b.height, int(dx) : int(dx) + b.width]
        B = b.read(1)
    both = np.isfinite(A) & np.isfinite(B)
    assert both.sum() > 1000
    # float32 output: older numpy/scipy/rasterio (CI on Python 3.10) differ by up to ~2e-4
    np.testing.assert_allclose(B[both], A[both], rtol=5e-4)


def test_bad_inputs(tmp_path, product):
    from pygeofetch.processing.sar import SARProcessor

    z, dem = product
    sar = SARProcessor()
    r = sar.terrain_correct(tmp_path / "missing.zip")
    assert not r.success and "SAFE.zip" in r.error
    r = sar.terrain_correct(z, output_type="gamma1", dem=dem, orbit="annotation")
    assert not r.success and "output_type" in r.error
    r = sar.terrain_correct(z, polarisation="VH", dem=dem, orbit="annotation")
    assert not r.success and "VH" in r.error


# ── optional: a real product ─────────────────────────────────────────────

REAL = os.environ.get("PYGEOFETCH_TC_GRD")


@pytest.mark.skipif(not REAL, reason="set PYGEOFETCH_TC_GRD to a GRD .SAFE.zip")
def test_real_product_geolocation_grid():
    """The annotation's geolocation grid is reproduced within a pixel."""
    g = geo.parse_grd_geometry(REAL, os.environ.get("PYGEOFETCH_TC_POL", "VV"))
    tab = geo.Orbit.from_geometry(g).tabulate(
        -10.0, g.n_lines * g.azimuth_time_interval + 10.0
    )
    chk = geo.geolocation_grid_check(g, tab)
    assert g.conversion_check()["roundtrip_m"] < 0.5
    assert chk["line_max_px"] < 1.0 and chk["pixel_max_px"] < 1.0, chk


def test_cli_terrain_correct(product, tmp_path):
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
            "--resolution",
            "20",
        ],
    )
    assert res.exit_code == 0, res.output
    with rasterio.open(tmp_path / "c.tif") as s:
        assert s.res == (20.0, 20.0) and s.tags()["UNITS"] == "dB"
