"""pygeofetch.viz.ground_motion: every figure draws from simulated results and saves through RunRecord (no network)."""

from __future__ import annotations

from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
gpd = pytest.importorskip("geopandas")
pytest.importorskip("rasterio")

import matplotlib  # noqa: E402

matplotlib.use("Agg")

from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import LineString, Point, Polygon, box  # noqa: E402

from pygeofetch.insar import results as res  # noqa: E402
from pygeofetch.insar.egms import EGMSComparison  # noqa: E402
from pygeofetch.insar.mapgrid import MapGrid  # noqa: E402
from pygeofetch.insar.timeseries import TimeSeriesResult  # noqa: E402
from pygeofetch.utils.run_record import RunRecord, write_geotiff  # noqa: E402
from pygeofetch.viz import ground_motion as F  # noqa: E402

AOI = (16.18, 48.12, 16.58, 48.32)


@pytest.fixture(scope="module")
def grid():
    return MapGrid(AOI, 600.0)


@pytest.fixture
def run(tmp_path):
    return RunRecord(tmp_path, show=False)


def _saved(run, fig):
    path = run.save_fig(fig)
    assert path.exists() and path.stat().st_size > 1000
    assert run.figures[fig.name]["caption"] == fig.caption
    return path


def test_save_fig_takes_a_report_figure_and_needs_a_caption(run):
    import matplotlib.pyplot as plt

    rf = F.ReportFigure(plt.figure(), "x", "a caption")
    assert run.save_fig(rf).name == "fig_01_x.png"
    assert (
        run.save_fig(rf, caption="new").name == "fig_01_x.png"
        and run.figures["x"]["caption"] == "new"
    )
    with pytest.raises(ValueError):
        run.save_fig(plt.figure(), "y")


def test_study_area_orbit_and_baselines(run, tmp_path):
    country = gpd.GeoDataFrame(geometry=[box(15.5, 47.5, 17.2, 48.8)], crs=4326)
    region = gpd.GeoDataFrame(geometry=[box(16.2, 48.1, 16.6, 48.3)], crs=4326)
    rivers = gpd.GeoDataFrame(
        geometry=[LineString([(16.0, 48.4), (16.7, 48.0)])], crs=4326
    )
    towns = gpd.GeoDataFrame(
        {"name": ["A", "B"]}, geometry=[Point(16.3, 48.2), Point(16.5, 48.25)], crs=4326
    )
    dem = write_geotiff(
        np.random.default_rng(0).uniform(150, 500, (40, 60)),
        tmp_path / "dem.tif",
        from_origin(16.1, 48.4, 0.01, 0.01),
    )
    f = F.study_area(
        AOI, country, region, dem, rivers=rivers, towns=towns, rivers_label="the Danube"
    )
    assert "the Danube and towns" in f.caption
    _saved(run, f)

    frame = Polygon(
        [(15.0, 47.5), (17.9, 47.9), (17.5, 49.6), (14.5, 49.2)]
    )  # an ascending frame, tilted
    geom = F.viewing_geometry(frame, AOI, "ASCENDING")
    assert -20 < geom.heading_deg < 0 and geom.look_deg == pytest.approx(
        geom.heading_deg + 90
    )
    assert (
        300 < geom.nadir_offset_km < 380 and geom.track_mid[0] < 15.0
    )  # west of the frame
    bursts = gpd.GeoDataFrame(
        {"burst_id": ["073_1_IW1", "073_2_IW2"], "subswath": ["IW1", "IW2"]},
        geometry=[box(16.1, 48.1, 16.45, 48.35), box(16.4, 48.1, 16.7, 48.35)],
        crs=4326,
    )
    _saved(
        run,
        F.orbit_and_bursts(
            AOI,
            frame,
            bursts,
            geom,
            73,
            "ASCENDING",
            countries=country,
            swath_cover={"IW1": 70.0, "IW2": 45.0},
            rivers=rivers,
        ),
    )

    dates = [
        (date(2023, 1, 8) + timedelta(days=12 * i)).isoformat()
        for i in range(10)
        if i != 4
    ]
    bl = pd.DataFrame({"date": dates, "bperp_m": np.linspace(-40, 60, len(dates))})
    acq = F.acquisitions_and_baselines(bl)
    assert acq.info == {"revisit_days_median": 12, "gaps_over_12_days": [24]}
    assert "12-, 24- and 36-day pairs" in acq.caption
    _saved(run, acq)


def test_stack_figures(run, grid):
    rng = np.random.default_rng(1)
    h, w = grid.shape
    coverage = np.zeros((h, w), int)
    coverage[:, : w // 2 + 3] += 1
    coverage[:, w // 2 - 3 :] += 2
    seam = pd.DataFrame(
        {
            "overlap_cells": rng.integers(100, 300, 20),
            "seam_offset_rad": rng.normal(0, 0.05, 20),
        }
    )
    _saved(run, F.subswath_merge(coverage, seam, AOI))

    pairs = pd.DataFrame(
        {
            "formed": True,
            "days": np.repeat([12, 24, 36], 6),
            "consistency_median": rng.uniform(0.2, 0.6, 18),
        }
    )
    _saved(
        run,
        F.interferograms(
            rng.uniform(-np.pi, np.pi, (h, w)),
            ("2023-01-08", "2023-01-20"),
            rng.uniform(0, 1, (h, w)),
            pairs,
            grid,
        ),
    )

    seq = {
        o: SimpleNamespace(n_closures=5 * o, mean_angle=rng.uniform(0, 0.6, (h, w)))
        for o in (2, 3)
    }
    whole = SimpleNamespace(
        used=[SimpleNamespace(median_abs_rad=x) for x in rng.uniform(0, 0.3, 15)]
    )
    _saved(run, F.closure(seq, (2, 3), whole, grid))

    stat = rng.uniform(0, 1, (h, w))
    cm = SimpleNamespace(
        statistic_map=stat,
        threshold_rad=0.5,
        judged=np.ones((h, w), bool),
        mask=stat < 0.5,
    )
    _saved(run, F.closure_mask(cm, grid, 2, ref_lonlat=(16.3, 48.2)))


def _results(grid, seed=2):
    rng = np.random.default_rng(seed)
    h, w = grid.shape
    n = 12
    dates = [(date(2023, 1, 8) + timedelta(days=12 * i)).isoformat() for i in range(n)]
    t = np.arange(n) * 12 / 365.25
    yy, xx = np.mgrid[:h, :w]
    rate = -0.015 * np.exp(-((yy - h / 2) ** 2 + (xx - w / 3) ** 2) / 8.0)
    disp = (t[:, None, None] * rate[None] + rng.normal(0, 0.0005, (n, h, w))).astype(
        np.float32
    )
    tc = t - t.mean()
    vel = np.tensordot(tc, disp - disp.mean(0), axes=([0], [0])) / np.sum(tc**2)
    ts = TimeSeriesResult(
        dates=dates,
        displacement=disp,
        velocity=vel.astype(np.float32),
        residual_rms=np.zeros((h, w), np.float32),
        reference_date=dates[0],
        metadata={},
    )
    incidence = np.full((h, w), 35.0)
    vertical = res.los_to_vertical(1e3 * ts.velocity, incidence)
    vertical[:3, :3] = np.nan
    return ts, incidence, vertical


def test_results_figures(run, grid, monkeypatch):
    ts, incidence, vertical = _results(grid)
    sites = res.fastest_sites(vertical, grid.lon, grid.lat, n=3)
    assert len(sites)
    f = F.vertical_velocity(
        vertical,
        grid,
        sites,
        ts,
        incidence,
        0.0,
        ref_lonlat=(16.25, 48.28),
        ref_box=(16.24, 48.27, 16.26, 48.29),
        title="Test: vertical velocity",
        period_label="2023",
    )
    assert f.caption.startswith("Vertical velocity in 2023")
    _saved(run, f)
    none = F.vertical_velocity(
        np.zeros_like(vertical),
        grid,
        res.fastest_sites(np.zeros_like(vertical), grid.lon, grid.lat),
        ts,
        incidence,
    )
    _saved(run, F.ReportFigure(none.figure, "no_sites", none.caption))

    cx = pytest.importorskip("contextily")
    pytest.importorskip("xyzservices")
    monkeypatch.setattr(
        cx, "add_basemap", lambda *a, **k: None
    )  # no tiles from the network in tests
    boundary = gpd.GeoDataFrame(geometry=[box(16.2, 48.13, 16.55, 48.3)], crs=4326)
    gm = F.ground_motion_map(
        vertical,
        grid,
        sites,
        (16.25, 48.28),
        (16.24, 48.27, 16.26, 48.29),
        ref_value=0.0,
        boundary=boundary,
        city="Testville",
        dates=(ts.dates[0], ts.dates[-1], len(ts.dates)),
        track=73,
        cell_m=600,
        reference_area_km=1.0,
        period_label="2023",
    )
    assert sum(gm.info["class_shares_pct"].values()) == pytest.approx(100, abs=0.3)
    assert gm.info["robust_scatter_mm_yr"] == pytest.approx(
        res.robust_scatter(vertical), abs=0.01
    )
    _saved(run, gm)


def test_egms_comparison_figure(run, grid):
    rng = np.random.default_rng(4)
    h, w = grid.shape
    n = 400
    cells = pd.DataFrame(
        {
            "row": rng.integers(0, h, n),
            "col": rng.integers(0, w, n),
            "egms_vel": rng.normal(0, 1, n),
        }
    )
    cells["sbas_aligned"] = cells.egms_vel + rng.normal(0, 2, n)
    cells["diff_aligned"] = cells.sbas_aligned - cells.egms_vel
    comp = EGMSComparison(
        cells=cells,
        metrics={
            "matched_cells": n,
            "datum_offset_mm_yr": 1.1,
            "nmad_mm_yr": 2.0,
            "within_5mm_yr_pct": 98.0,
        },
        period="2023-01-01 to 2024-01-01",
    )
    f = F.egms_comparison(
        comp,
        grid,
        "egms_comparison_asc_los",
        "ascending LOS (L2b)",
        (16.3, 48.2),
        ref_is_area=True,
        study_label="This study (2023)",
    )
    assert f.caption == (
        "This study (2023) against EGMS ascending LOS (L2b), after removing one constant offset (+1.1 mm/yr). "
        "EGMS velocity over: 2023-01-01 to 2024-01-01."
    )
    _saved(run, f)
