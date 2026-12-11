"""
Capabilities the Sentinel-1 flood case study needs on top of P0-P6, on
synthetic data: slice-aware GRD stacks (P5.2), Otsu−k·StDev and the
bimodality test, the threshold sensitivity ensemble, the VV/VH disagreement
class, re-flooding in persistence, per-date area series, slope/sea/layer
masks with an area report, ENL, vector exposure and the agreement map.
"""

from __future__ import annotations

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
gpd = pytest.importorskip("geopandas")
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import LineString, Point, box, mapping  # noqa: E402

from pygeofetch.models.satellite_data import SatelliteData  # noqa: E402

AOI = (22.0, 39.3, 23.0, 39.8)


def _tif(path, data, transform=None, crs="EPSG:32634", nodata=None, units=None):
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
        transform=transform or from_origin(500000, 4400000, 10, 10),
        nodata=nodata,
    ) as d:
        d.write(data, 1)
        if units:
            d.update_tags(UNITS=units)
    return path


def _read(p, band=1):
    with rasterio.open(p) as s:
        return s.read(band)


# ── P5.2 slice-aware stacks ──────────────────────────────────────────────


def _scene(date, time, track, direction, geom, slice_no, platform="S1A", pid=None):
    return SatelliteData(
        id=pid
        or f"{platform}_IW_GRDH_1SDV_{date.replace('-', '')}T{time.replace(':', '')}_{slice_no}",
        provider="copernicus",
        satellite="Sentinel-1A",
        datetime=f"{date}T{time}Z",
        geometry=mapping(geom),
        product_type="GRD",
        polarisation="VV+VH",
        pass_direction=direction.lower(),
        relative_orbit=track,
        instrument_mode="IW",
        slice_number=slice_no,
    )


@pytest.fixture()
def items():
    south, north = box(21.5, 38.9, 23.5, 39.55), box(21.4, 39.55, 23.4, 40.2)
    out = []
    for d in ("2023-08-26", "2023-09-07", "2023-09-19"):
        out += [
            _scene(d, "16:24:10", 102, "ASCENDING", south, 9),
            _scene(d, "16:24:35", 102, "ASCENDING", north, 10),
        ]
    out.append(
        _scene("2023-09-01", "04:31:00", 7, "DESCENDING", box(21, 39, 24, 40), 4)
    )
    out.append(_scene("2023-09-13", "04:31:00", 7, "DESCENDING", south, 4))  # half only
    # the same slice again under a reprocessed product id
    out.append(
        _scene(
            "2023-09-07",
            "16:24:35",
            102,
            "ASCENDING",
            north,
            10,
            pid="S1A_IW_GRDH_1SDV_20230907T162435_10_reprocessed",
        )
    )
    return out


def test_acquisitions_keep_both_slices(items):
    from pygeofetch.sar.grd_stack import group_acquisitions

    acqs = {(a.date, a.track): a for a in group_acquisitions(items, AOI)}
    a = acqs[("2023-09-07", 102)]
    assert len(a.slices) == 2 and len(a.duplicates) == 1
    assert a.coverage == pytest.approx(1.0, abs=1e-6)
    assert a.best_slice_coverage == pytest.approx(0.5, abs=0.02)  # each slice ~half
    row = a.row()
    assert (
        row["n_slices"] == 2 and row["slices"] == "9,10" and row["pass"] == "ASCENDING"
    )


def test_select_stack_picks_the_geometry_and_explains_drops(items):
    from pygeofetch.sar.grd_stack import check_pair, select_stack

    sel = select_stack(items, AOI)
    assert (sel.track, sel.direction) == (102, "ASCENDING")
    assert sel.dates == ["2023-08-26", "2023-09-07", "2023-09-19"]
    reasons = {r["date"]: why for r, why in sel.dropped}
    assert "other geometry" in reasons["2023-09-01"]
    assert "coverage" in reasons["2023-09-13"]
    check_pair(sel.acquisitions["2023-08-26"], sel.acquisitions["2023-09-07"])
    desc = select_stack(items, AOI, track=7, direction="descending", min_coverage=0.4)
    with pytest.raises(ValueError, match="track"):
        check_pair(desc.acquisitions["2023-09-01"], sel.acquisitions["2023-09-07"])
    with pytest.raises(ValueError, match="not before"):
        check_pair(sel.acquisitions["2023-09-07"], sel.acquisitions["2023-08-26"])
    assert {r["kept"] for r in sel.table()} == {True, False}


# ── thresholds ───────────────────────────────────────────────────────────


def test_otsu_kstd_and_bimodality():
    from pygeofetch.processing import thresholds as T

    rng = np.random.default_rng(0)
    land = rng.normal(-9, 1.5, 95000)
    water = rng.normal(-21, 1.5, 5000)
    v = np.r_[land, water]
    t = T.otsu(v)
    low = v[v < t]
    assert T.otsu_kstd(v, 1.0) == pytest.approx(t - low.std(), abs=1e-9)
    assert T.otsu_kstd(v, 1.0, spread="image") == pytest.approx(t - v.std(), abs=1e-9)
    b = T.bimodality(np.r_[rng.normal(-9, 1.5, 70000), rng.normal(-21, 1.5, 30000)])
    assert b["admissible"] and b["ashman_d"] > 2 and b["bimodality_coefficient"] > 5 / 9
    rare = T.bimodality(v)
    assert not rare["admissible"] and rare["minor_weight"] < 0.1
    uni = T.bimodality(rng.normal(-9, 1.5, 100000))
    assert not uni["admissible"]
    r = T.threshold(v, "otsu_kstd", k=0.5)
    assert r.diagnostics["k"] == 0.5 and r.threshold > T.otsu_kstd(v, 1.0)


def test_client_threshold_reports_bimodality(tmp_path):
    from pygeofetch.processing.sar import SARProcessor

    rng = np.random.default_rng(1)
    img = rng.normal(-9, 1.5, (200, 200))
    img[:60] = rng.normal(-21, 1.5, (60, 200))
    p = _tif(tmp_path / "x.tif", img.astype(np.float32), units="dB")
    r = SARProcessor().threshold(p, "otsu_kstd", k=1.0)
    assert r.success and r.metadata["bimodality"]["admissible"]
    assert (
        r.metadata["threshold_db"]
        < SARProcessor().threshold(p, "otsu").metadata["threshold_db"]
    )


# ── flood: disagreement class, sensitivity ───────────────────────────────


@pytest.fixture()
def event(tmp_path):
    import tests.test_flood_classify as tf

    f = {}
    for i, (pol, date) in enumerate((("vv", 0), ("vv", 1), ("vh", 0), ("vh", 1))):
        img = tf._image(pol, date, seed=i)
        if pol == "vh" and date == 1:
            img[100:150, 230:290] -= 10  # VH-only darkening: disagreement there
        f[f"{'pre' if date == 0 else 'post'}_{pol}"] = tf._write(
            tmp_path / f"{pol}{date}.tif", img
        )
    return f, tf


def test_disagreement_class(event, tmp_path):
    from pygeofetch.sar import flood as F

    f, tf = event
    r = F.flood_classify(
        f["post_vv"],
        tmp_path / "c.tif",
        pre=f["pre_vv"],
        post_vh=f["post_vh"],
        pre_vh=f["pre_vh"],
        disagreement=True,
        ratio_output=tmp_path / "rv.tif",
        ratio_vh_output=tmp_path / "rh.tif",
    )
    c = _read(tmp_path / "c.tif")
    assert (c[100:150, 230:290] == F.DISAGREE).mean() > 0.9
    assert (c[tf.FLOOD] == F.FLOOD).mean() > 0.95
    assert r.metadata["area_km2"]["VV/VH disagree"] > 0
    assert (tmp_path / "rh.tif").exists() and r.metadata["ratio_vh_output"]
    with pytest.raises(ValueError, match="both polarisations"):
        F.flood_classify(
            f["post_vv"], tmp_path / "x.tif", pre=f["pre_vv"], disagreement=True
        )


def test_sensitivity_ensemble(event, tmp_path):
    from pygeofetch.sar import flood as F

    f, tf = event
    m = np.zeros((tf.H, tf.W), np.uint8)
    m[tf.SHADOW] = 1
    mask = _tif(
        tmp_path / "m.tif",
        m,
        transform=from_origin(500000, 4500000, 10, 10),
        crs="EPSG:32630",
        nodata=255,
    )
    r = F.flood_sensitivity(
        f["post_vv"], f["pre_vv"], exclude=[mask], output_csv=tmp_path / "s.csv"
    )
    rows = r.metadata["rows"]
    fams = {x["family"] for x in rows}
    assert fams == {"change", "absolute", "auto"} and len(rows) >= 10
    assert r.metadata["unobservable_pct"] == pytest.approx(
        100 * tf._truth("shadow").mean(), abs=0.01
    )
    truth_km2 = tf._truth("flood").sum() * 100 / 1e6
    auto = {x["method"]: x for x in rows if x["family"] == "auto"}
    assert auto["split"]["flooded_km2"] == pytest.approx(truth_km2, rel=0.05)
    assert r.metadata["spread_km2"]["range"] >= 0
    assert (tmp_path / "s.csv").read_text().startswith("family,method")


# ── persistence: re-flooding, area series ────────────────────────────────


def test_reflooding_and_area_series(tmp_path):
    from pygeofetch.sar.multitemporal import area_series, persistence

    seqs = {"wdw": (1, 0, 1), "wuw": (1, 255, 1), "dww": (0, 1, 1), "wdd": (1, 0, 0)}
    stack = np.zeros((3, 1, 4), np.uint8)
    for j, seq in enumerate(seqs.values()):
        stack[:, 0, j] = seq
    paths = [_tif(tmp_path / f"m{i}.tif", stack[i], nodata=255) for i in range(3)]
    persistence(paths, tmp_path / "p.tif")
    with rasterio.open(tmp_path / "p.tif") as s:
        wet, reflood = s.read(3)[0], s.read(4)[0]
    assert list(reflood) == [1, 0, 0, 0]  # an unobserved date is not a dry one
    assert list(wet) == [2, 2, 2, 1]
    rows = area_series(paths, labels=["a", "b", "c"])
    assert [round(r["water_km2"] * 1e6) for r in rows] == [300, 100, 300]
    assert rows[1]["unobserved_pct"] == pytest.approx(25)


# ── masks ────────────────────────────────────────────────────────────────


def test_slope_projected_and_geographic(tmp_path):
    from pygeofetch.processing import masks as M

    x = np.arange(100) * 10.0
    z = np.tile(x * np.tan(np.radians(20)), (100, 1)).astype(
        np.float32
    )  # 20° ramp east
    dem = _tif(tmp_path / "dem.tif", z)
    M.slope(dem, tmp_path / "s.tif")
    s = _read(tmp_path / "s.tif")
    assert np.allclose(s[5:-5, 5:-5], 20, atol=1e-3)
    # geographic: 1 arc-second spacing at 39.5°N, ramp of 10° along longitude
    dx = 6378137 * np.cos(np.radians(39.5)) * np.radians(1 / 3600)
    zg = np.tile(np.arange(100) * dx * np.tan(np.radians(10)), (100, 1)).astype(
        np.float32
    )
    demg = _tif(
        tmp_path / "demg.tif",
        zg,
        from_origin(22.0, 39.5 + 50 / 3600, 1 / 3600, 1 / 3600),
        crs="EPSG:4326",
    )
    M.slope(demg, tmp_path / "sg.tif")
    assert np.allclose(_read(tmp_path / "sg.tif")[5:-5, 5:-5], 10, atol=0.1)


def test_layer_sea_masks_and_report(tmp_path):
    from pygeofetch.processing import masks as M

    wc = np.full((100, 100), 40, np.uint8)
    wc[:, 90:] = 80  # sea along the east edge
    wc[40:60, 40:60] = 80  # inland lake
    wc[0:10, 0:20] = 50  # built-up
    dem = np.full((100, 100), 45.0, np.float32)
    dem[:, 85:] = 0.0
    w = _tif(tmp_path / "wc.tif", wc, nodata=0)
    d = _tif(tmp_path / "dem.tif", dem)
    water = M.from_layer(w, tmp_path / "water.tif", None, None, values=[80]).output_path
    M.sea(tmp_path / "sea.tif", like=w, water=water, dem=d)
    sea = _read(tmp_path / "sea.tif")
    assert sea[:, 90:].all() and not sea[40:60, 40:60].any()
    M.from_layer(w, tmp_path / "built.tif", None, None, values=[50])
    rows = M.mask_report(
        {
            "sea": tmp_path / "sea.tif",
            "built-up": tmp_path / "built.tif",
            "water (incl. sea)": water,
        },
        like=w,
    )
    by = {r["mask"]: r for r in rows}
    assert by["sea"]["removed_pct"] == pytest.approx(10)
    assert by["built-up"]["cumulative_pct"] == pytest.approx(12)
    assert by["water (incl. sea)"]["removed_pct"] == pytest.approx(14)
    assert by["water (incl. sea)"]["cumulative_pct"] == pytest.approx(16)  # lake adds 4
    assert by["observable"]["cumulative_pct"] == pytest.approx(84)


# ── ENL ──────────────────────────────────────────────────────────────────


def test_enl(tmp_path):
    from pygeofetch.sar.quality import enl

    rng = np.random.default_rng(2)
    img = 0.1 * rng.gamma(4.4, 1 / 4.4, (300, 300))
    p = _tif(tmp_path / "lin.tif", img.astype(np.float32), units="linear power")
    assert enl(p, window=(0, 200, 0, 200))["enl"] == pytest.approx(4.4, rel=0.05)
    q = _tif(tmp_path / "db.tif", (10 * np.log10(img)).astype(np.float32), units="dB")
    assert enl(q, bbox=(500000, 4398000, 502000, 4400000))["enl"] == pytest.approx(
        4.4, rel=0.05
    )


# ── vector exposure, agreement map ───────────────────────────────────────


def test_vector_exposure(tmp_path):
    from pygeofetch.processing.exposure import vector_exposure

    h = np.zeros((100, 100), np.uint8)
    h[:, :50] = 1  # west half flooded
    h[:, 90:] = 255  # east strip no data
    hz = _tif(tmp_path / "h.tif", h, nodata=255)
    x0, y0 = 500000, 4400000
    pts = gpd.GeoDataFrame(
        geometry=[
            Point(x0 + 100, y0 - 500),
            Point(x0 + 700, y0 - 500),
            Point(x0 + 950, y0 - 500),
        ],
        crs="EPSG:32634",
    )
    r = vector_exposure(hz, pts, name="buildings")
    assert (r["n_exposed"], r["n_unobserved"]) == (1, 1)
    road = gpd.GeoDataFrame(
        geometry=[LineString([(x0, y0 - 300), (x0 + 800, y0 - 300)])], crs="EPSG:32634"
    )
    r = vector_exposure(hz, road)
    assert r["exposed_length_km"] == pytest.approx(0.5, rel=2e-3)
    fields = gpd.GeoDataFrame(
        geometry=[box(x0 + 300, y0 - 400, x0 + 700, y0 - 200)], crs="EPSG:32634"
    )
    r = vector_exposure(hz, fields)
    assert r["exposed_area_km2"] == pytest.approx(0.04, rel=0.01)


def test_agreement_map(tmp_path):
    from pygeofetch.validation.accuracy import assess

    pred = np.zeros((10, 10), np.uint8)
    ref = np.zeros((10, 10), np.uint8)
    pred[:5, :5] = 1
    ref[:5, 2:7] = 1
    pred[9] = 255
    p = _tif(tmp_path / "p.tif", pred, nodata=255)
    q = _tif(tmp_path / "q.tif", ref, nodata=255)
    assess(p, q, agreement_output=tmp_path / "a.tif")
    a = _read(tmp_path / "a.tif")
    assert (
        (a[:5, 2:5] == 1).all() and (a[:5, :2] == 2).all() and (a[:5, 5:7] == 3).all()
    )
    assert (a[9] == 255).all() and (a[6:9] == 0).all()
