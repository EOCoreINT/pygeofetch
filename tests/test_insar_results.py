"""pygeofetch.insar.results: reference area, quality masks, datum, vertical, fastest sites, classes."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from pygeofetch.insar import results as res
from pygeofetch.insar.timeseries import TimeSeriesResult, velocity_std_error


def _ts(disp, dates):
    t = np.array([(date.fromisoformat(d) - date.fromisoformat(dates[0])).days / 365.25 for d in dates])
    tc = t - t.mean()
    vel = np.tensordot(tc, disp - disp.mean(0), axes=([0], [0])) / np.sum(tc**2)
    return TimeSeriesResult(dates=dates, displacement=disp.astype(np.float32), velocity=vel.astype(np.float32),
                            residual_rms=np.zeros(disp.shape[1:], np.float32), reference_date=dates[0], metadata={})


def _scene(n=20, h=80, w=90, seed=1):
    """Stable ground with noise, a subsiding bowl (-20 mm/yr) and a noisy, inconsistent strip on the left."""
    rng = np.random.default_rng(seed)
    dates = [(date(2023, 1, 8) + timedelta(days=12 * i)).isoformat() for i in range(n)]
    t = np.arange(n) * 12 / 365.25
    yy, xx = np.mgrid[:h, :w]
    bowl = -0.020 * np.exp(-((yy - 40) ** 2 + (xx - 60) ** 2) / 30.0)
    noise = rng.normal(0, 0.001, (n, h, w))
    noise[:, :, :15] *= 6                                            # noisy strip
    disp = t[:, None, None] * bowl[None] + noise
    disp -= disp[0]
    consistency = np.full((h, w), 0.9)
    consistency[:, :15] = 0.3
    return _ts(disp, dates), consistency, bowl


def test_reference_area_is_stable_well_measured_ground():
    ts, cons, bowl = _scene()
    area = res.select_reference_area(ts, cons, size_km=0.66, cell_m=60)          # 11 x 11 cells
    r, c = area.centre_row_col
    assert area.half_size == 5 and area.n_cells == 121
    assert c - 5 >= 15                                                # not in the noisy strip
    assert np.abs(bowl[area.mask]).max() < 0.002                      # clear of the bowl


def test_rereference_shifts_velocity_by_a_constant_and_zeroes_the_area():
    ts, cons, _ = _scene()
    # as SBAS returns it: every date relative to one (noisy) reference pixel
    ts = _ts(ts.displacement - ts.displacement[:, 60:61, 30:31], ts.dates)
    area = res.select_reference_area(ts, cons, size_km=0.66, cell_m=60)
    new = res.rereference(ts, area)
    shift = new.velocity - ts.velocity
    assert np.nanstd(shift) < 1e-6                                    # one constant for every cell
    assert np.allclose(new.displacement[:, area.mask].mean(axis=1), 0, atol=1e-7)
    assert new.metadata["reference_area"]["cells"] == area.n_cells
    # a single-pixel reference copies its noise into every cell; the area mean does not
    assert np.nanmedian(velocity_std_error(new)) < 0.8 * np.nanmedian(velocity_std_error(ts))


def test_no_reference_area_raises():
    ts, cons, _ = _scene()
    with pytest.raises(RuntimeError):
        res.select_reference_area(ts, cons, size_km=0.66, cell_m=60, max_abs_velocity_mm_yr=-1)


def test_box_lonlat_runs_north_to_south_rows():
    area = res.ReferenceArea(mask=np.zeros((10, 10), bool), centre_row_col=(5, 5), half_size=2, velocity_spread_mm_yr=0)
    lon = np.linspace(16.0, 16.9, 10)
    lat = np.linspace(48.9, 48.0, 10)                                 # row 0 = north
    w, s, e, n = area.box_lonlat(lon, lat)
    assert w < e and s < n
    assert area.centre_lonlat(lon, lat) == (pytest.approx(16.5), pytest.approx(48.4))


def test_quality_mask_counts():
    v = np.full((30, 30), np.nan)
    v[:15, :15] = 0.0                                                 # a measured block ...
    v[22:24, 22:24] = 1.0                                             # ... and a 2 x 2 island far from it
    sigma = np.ones((30, 30))
    sigma[5:7, 5:7] = 5.0                                             # 4 uncertain cells inside the block
    q = res.quality_mask(v, sigma, max_sigma_mm_yr=2.0, min_neighbours=8)
    assert q.unreliable.sum() == 4
    assert q.isolated[22:24, 22:24].all() and q.isolated.sum() == 4
    assert np.isnan(q.velocity[q.unreliable | q.isolated]).all()
    n_had = np.isfinite(v).sum()
    assert q.masked_by_sigma_pct == pytest.approx(100 * 4 / n_had)
    assert q.isolated_pct == pytest.approx(100 * 4 / n_had)
    keep = res.quality_mask(v, sigma)
    assert np.array_equal(np.isnan(keep.velocity), np.isnan(v)) and keep.masked_by_sigma_pct is None


def test_map_datum_and_vertical():
    v = np.array([[1.0, 2.0], [3.0, np.nan]])
    assert res.map_datum(v) == 2.0 and res.map_datum(v, "reference") == 0.0
    with pytest.raises(ValueError):
        res.map_datum(v, "mean")
    vert = res.los_to_vertical(np.array([[1.0, 1.0]]), np.array([[0.0, 60.0]]))
    assert vert == pytest.approx(np.array([[1.0, 2.0]]))


def test_fastest_sites_finds_the_bowl_and_flags_a_sparse_patch():
    h, w = 60, 80
    yy, xx = np.mgrid[:h, :w]
    vert = -18 * np.exp(-((yy - 20) ** 2 + (xx - 20) ** 2) / 20.0)
    vert[45:, 55:] = np.nan                                           # an almost empty corner ...
    vert[50, 60] = vert[51, 60] = -30.0                               # ... with two extreme cells in it
    lon, lat = np.linspace(16.2, 16.6, w), np.linspace(48.3, 48.1, h)
    sites = res.fastest_sites(vert, lon, lat, n=5)
    assert len(sites) == 2                                            # the rest of the map is above -2 mm/yr
    sparse = sites[sites.sparse_patch]
    dense = sites[~sites.sparse_patch]
    assert (sparse.row.iloc[0], sparse.col.iloc[0]) in {(50, 60), (51, 60)}
    assert sparse.valid_cells_of_25.iloc[0] == 2
    assert (dense.row.iloc[0], dense.col.iloc[0]) == (20, 20) and dense.valid_cells_of_25.iloc[0] == 25
    assert list(sites.columns) == ["lon", "lat", "vertical_mm_yr", "valid_cells_of_25", "sparse_patch", "row", "col"]
    empty = res.fastest_sites(np.zeros((10, 10)), lon[:10], lat[:10])
    assert empty.empty and "sparse_patch" in empty.columns


def test_vertical_history_applies_datum_and_incidence():
    n = 5
    dates = [(date(2023, 1, 1) + timedelta(days=73 * i)).isoformat() for i in range(n)]
    disp = np.zeros((n, 3, 3))
    disp[:, 1, 1] = np.arange(n) * 0.001                              # 1 mm per step
    ts = _ts(disp, dates)
    s = res.vertical_history(ts, 1, 1, np.full((3, 3), 60.0), datum_mm_yr=0.0)
    assert s.to_numpy() == pytest.approx(2 * np.arange(n))           # / cos 60° = x 2
    s0 = res.vertical_history(ts, 0, 0, 0.0, datum_mm_yr=5.0)
    assert s0.iloc[-1] == pytest.approx(-5 * (73 * 4) / 365.25)


def test_classes_cover_everything():
    v = np.array([-20, -7, -3, 0, 3, 7, np.nan])
    shares = res.classify_motion(v)
    assert sum(shares.values()) == pytest.approx(100)
    assert all(s == pytest.approx(100 / 6) for s in shares.values())
    assert res.robust_scatter(np.array([0.0, 1, -1, 100])) == pytest.approx(1.4826 * 1.0)


def test_quality_mask_keeps_float32():
    v = np.zeros((10, 10), np.float32)
    q = res.quality_mask(v, np.ones((10, 10)), max_sigma_mm_yr=2.0, min_neighbours=8)
    assert q.velocity.dtype == np.float32
