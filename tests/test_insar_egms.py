"""pygeofetch.insar.egms: product choice, reading, cell-by-cell comparison, site audit and verdicts (no network)."""

from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("rasterio")
pytest.importorskip("pyproj")

from pyproj import Transformer  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.insar import egms  # noqa: E402
from pygeofetch.utils.run_record import write_geotiff  # noqa: E402

AOI = (16.18, 48.12, 16.58, 48.32)
L2B = "EGMS_L2b_073_0123_IW1_VV_2020_2025_1.zip"
L3U = "EGMS_L3_E47N28_100km_U_2020_2025_1.zip"


def test_product_choice_and_release():
    assert egms.egms_wanted(L2B, AOI, 73)
    assert not egms.egms_wanted(L2B, AOI, 22)
    assert egms.egms_wanted(L3U, AOI, 73)  # Vienna is in tile E47N28
    assert not egms.egms_wanted(
        "EGMS_L3_E47N28_100km_E_2020_2025_1.zip", AOI, 73
    )  # East, not Up
    assert not egms.egms_wanted(
        "EGMS_L3_E40N20_100km_U_2020_2025_1.zip", AOI, 73
    )  # far away
    assert (
        egms.egms_release_of(L2B) == "2020-2025"
        and egms.egms_release_of("x.zip") is None
    )
    files = [
        L2B,
        L3U,
        "EGMS_L2b_073_0123_IW1_VV_2019_2023_1.zip",
        "egms-archive-links.txt",
    ]
    asc, up = egms.split_products(files, 73, release="2020-2025")
    assert [p.name for p in asc] == [L2B] and [p.name for p in up] == [L3U]


def _egms_zip(path, lon, lat, rel_vel, period_vel, dates):
    """An L2b-like zip: one CSV in ETRS89-LAEA with a mean velocity and a displacement column per date."""
    e, n = Transformer.from_crs(4326, 3035, always_xy=True).transform(lon, lat)
    t = np.array([(d - dates[0]).days / 365.25 for d in dates])
    df = pd.DataFrame(
        {
            "pid": np.arange(len(lon)),
            "easting": e,
            "northing": n,
            "mean_velocity": rel_vel,
            "mean_velocity_std": 0.5,
        }
    )
    for d, ti in zip(dates, t):
        df[d.strftime("%Y%m%d")] = period_vel * ti
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("EGMS_L2b_073_0123_IW1_VV_2020_2025_1.csv", df.to_csv(index=False))
    return path


@pytest.fixture
def scene(tmp_path):
    rng = np.random.default_rng(3)
    lon = rng.uniform(16.2, 16.56, 4000)
    lat = rng.uniform(48.14, 48.30, 4000)
    truth = np.where(
        (lon - 16.4) ** 2 + (lat - 48.2) ** 2 < 0.0004, -8.0, 0.0
    )  # a subsiding patch
    dates = list(pd.date_range("2022-06-01", "2024-06-01", freq="12D"))
    outside = np.array([[15.0, 47.0]])  # dropped: outside the box
    z = _egms_zip(
        tmp_path / L2B,
        np.r_[lon, outside[:, 0]],
        np.r_[lat, outside[:, 1]],
        rel_vel=np.r_[truth + 3.0, 0.0],
        period_vel=np.r_[truth, 0.0],
        dates=dates,
    )
    # the map: the same truth on a 0.004° grid, plus an offset of +1.5 and noise
    cell = 0.004
    glon = np.arange(AOI[0] + cell / 2, AOI[2], cell)
    glat = np.arange(AOI[3] - cell / 2, AOI[1], -cell)
    LON, LAT = np.meshgrid(glon, glat)
    grid_truth = np.where((LON - 16.4) ** 2 + (LAT - 48.2) ** 2 < 0.0004, -8.0, 0.0)
    vmap = grid_truth + 1.5 + rng.normal(0, 1.0, grid_truth.shape)
    vmap[:5] = np.nan
    tif = write_geotiff(
        vmap, tmp_path / "los.tif", from_origin(AOI[0], AOI[3], cell, cell)
    )
    return z, tif, lon, lat, truth


def test_load_points_uses_the_study_period(scene):
    z, *_, truth = scene
    pts = egms.load_egms_points([z], AOI, period=("2023-01-01", "2024-01-01"))
    assert len(pts) == len(truth)  # the point outside the box is gone
    assert pts.egms_vel.to_numpy() == pytest.approx(pts.egms_vel_period.to_numpy())
    assert np.allclose(
        np.sort(pts.egms_vel.unique()), [-8.0, 0.0], atol=1e-6
    )  # the period slope, not the release
    assert "2023-01-01 to 2024-01-01" in pts.attrs["period"]
    whole = egms.load_egms_points([z], AOI)
    assert (
        np.allclose(np.sort(whole.egms_vel.unique()), [-5.0, 3.0])
        and whole.attrs["period"] == "its whole release"
    )
    few = egms.load_egms_points(
        [z], AOI, period=("2023-01-01", "2023-03-01")
    )  # under 20 dates: release velocity
    assert np.allclose(np.sort(few.egms_vel.unique()), [-5.0, 3.0])


def test_compare_removes_the_offset_and_scores(scene):
    z, tif, *_ = scene
    pts = egms.load_egms_points([z], AOI, period=("2023-01-01", "2024-01-01"))
    comp = egms.compare_to_egms(tif, pts)
    m = comp.metrics
    assert m["datum_offset_mm_yr"] == pytest.approx(1.5, abs=0.15)
    assert m["nmad_mm_yr"] == pytest.approx(1.0, abs=0.15)  # the map's noise
    assert m["within_5mm_yr_pct"] > 99 and m["matched_cells"] == len(comp.cells)
    assert "pearson_r_bulk" not in m and "spearman_rho_bulk" not in m
    assert {"sbas_aligned", "diff_aligned"} <= set(comp.cells.columns)
    assert comp.cells.n_egms_pts.sum() == len(comp.points)
    none = egms.compare_to_egms(tif, pts.iloc[:5])
    assert none.metrics is None


def test_audit_and_verdicts(scene):
    z, *_ = scene
    pts = egms.load_egms_points([z], AOI, period=("2023-01-01", "2024-01-01"))
    sites = [
        {"name": "reference", "lon": 16.25, "lat": 48.25, "value": 0.0},
        {"name": "real", "lon": 16.40, "lat": 48.20, "value": -9.0},
        {"name": "artifact", "lon": 16.50, "lat": 48.28, "value": -15.0},
        {"name": "nothing near", "lon": 16.30, "lat": 48.121, "value": -12.0},
    ]
    audit = egms.audit_sites(
        pts, sites, radius_m=1000, lat0_deg=48.22
    )  # sparse test points: a wider radius
    assert list(audit.columns)[-1] == "egms_points_within_1000m"
    assert audit.loc[1, "egms_median_mm_yr"] == pytest.approx(-8.0)
    verdicts = egms.site_verdicts(audit, [None, False, True, False])
    assert verdicts[0] == ""
    assert verdicts[1] == "confirmed by EGMS"
    assert verdicts[2] == "not seen by EGMS: likely processing error; sparse patch"
    assert verdicts[3] == "unverified (too few EGMS points)"


def test_links_file_and_fetch_without_network(tmp_path):
    (tmp_path / "egms").mkdir()
    for name in (L2B, L3U):  # already downloaded
        with zipfile.ZipFile(tmp_path / "egms" / name, "w") as zf:
            zf.writestr("a.csv", "x\n1\n")
    links = tmp_path / "egms-archive-links.txt"
    links.write_text(
        "\n".join(
            f"https://egms.example/{n}?token=abc"
            for n in (
                L2B,
                L3U,
                "EGMS_L2b_022_0001_IW2_VV_2020_2025_1.zip",
                "EGMS_L2b_073_0123_IW1_VV_2019_2023_1.zip",
            )
        )
    )
    source, todo = egms.list_egms_products(AOI, client=None, links_file=links)
    assert source == "saved links (egms-archive-links.txt)" and len(todo) == 4
    dl = egms.fetch_egms(
        AOI, 73, tmp_path / "egms", search_dirs=[tmp_path], verbose=False
    )
    assert dl.release == "2020-2025" and sorted(p.name for p in dl.files) == sorted(
        [L2B, L3U]
    )
    assert not dl.table.downloaded_now.any()


def test_expired_links_say_so(tmp_path):
    class Resp:
        status_code = 403
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Client:
        def stream(self, *a, **k):
            return Resp()

    with pytest.raises(RuntimeError, match="expired"):
        egms._fetch_one(Client(), "https://x", tmp_path / L2B)


def test_no_source_is_explained(monkeypatch):
    monkeypatch.setattr(egms, "clms_service_key", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="Download links"):
        egms.list_egms_products(AOI, client=None)
