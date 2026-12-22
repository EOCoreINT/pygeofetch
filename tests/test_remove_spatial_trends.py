"""remove_spatial_trends: per-date ramp and elevation term removed from an SBAS time series."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from pygeofetch.insar import remove_spatial_trends, velocity_std_error
from pygeofetch.insar.timeseries import TimeSeriesResult


def _result(disp, dates):
    t = np.array(
        [
            (date.fromisoformat(d) - date.fromisoformat(dates[0])).days / 365.25
            for d in dates
        ]
    )
    tc = t - t.mean()
    vel = np.tensordot(tc, disp - disp.mean(0), axes=([0], [0])) / np.sum(tc**2)
    return TimeSeriesResult(
        dates=dates,
        displacement=disp.astype(np.float32),
        velocity=vel.astype(np.float32),
        residual_rms=np.zeros(disp.shape[1:], np.float32),
        reference_date=dates[0],
        metadata={},
    )


def _setup(n=10, h=40, w=50, seed=0):
    rng = np.random.default_rng(seed)
    dates = [(date(2023, 1, 8) + timedelta(days=12 * i)).isoformat() for i in range(n)]
    t = np.arange(n) * 12 / 365.25
    lon, lat = np.meshgrid(np.linspace(16.18, 16.58, w), np.linspace(48.32, 48.12, h))
    elev = 150 + 300 * np.exp(-((lon - 16.25) ** 2 + (lat - 48.22) ** 2) / 0.003)
    # ground: stable, with one local subsidence bowl of -20 mm/yr
    bowl = -0.02 * np.exp(-((lon - 16.45) ** 2 + (lat - 48.2) ** 2) / 0.0002)
    signal = t[:, None, None] * bowl
    # per-date errors: a random quadratic surface plus a random elevation term
    err = np.zeros((n, h, w))
    for i in range(1, n):
        a = rng.normal(0, 0.004, 6)
        X, Y = (lon - lon.mean()) / lon.std(), (lat - lat.mean()) / lat.std()
        err[i] = (
            a[0]
            + a[1] * X
            + a[2] * Y
            + a[3] * X**2
            + a[4] * Y**2
            + a[5] * X * Y
            + rng.normal(0, 2e-5) * (elev - 150)
        )
    return dates, lon, lat, elev, signal, err


def test_removes_ramp_and_elevation_but_keeps_a_local_bowl():
    dates, lon, lat, elev, signal, err = _setup()
    res = _result(signal + err, dates)
    out = remove_spatial_trends(
        res, x=lon, y=lat, elevation=elev, ramp="quadratic", reference_pixel=(0, 0)
    )
    truth = _result(signal - signal[:, :1, :1], dates).velocity
    before = np.abs(res.velocity - res.velocity[0, 0] - truth).max()
    after = np.abs(out.velocity - truth).max()
    assert before > 5e-3  # the errors bias the velocity by more than 5 mm/yr ...
    assert after < 1e-3  # ... and are gone after the correction, the bowl kept
    assert out.velocity.min() < -0.015  # the bowl is still about -20 mm/yr
    np.testing.assert_allclose(out.displacement[:, 0, 0], 0, atol=1e-7)
    meta = out.metadata["spatial_trends"]
    assert meta["terms"] == ["offset", "x", "y", "x2", "y2", "xy", "elevation"]
    assert meta["n_fit_cells"] < lon.size  # the bowl's fastest cells are not fitted


def test_linear_ramp_only_and_nan_cells():
    dates, lon, lat, elev, signal, _ = _setup()
    n = len(dates)
    ramp = np.arange(n)[:, None, None] * 0.001 * (lon - lon.mean()) / lon.std()
    disp = signal + ramp
    disp[:, 5, 5] = np.nan
    out = remove_spatial_trends(_result(disp, dates), x=lon, y=lat, ramp="linear")
    assert np.isnan(out.velocity[5, 5])
    ok = np.isfinite(out.velocity)
    bowl_v = _result(signal, dates).velocity
    # only a constant may differ (no reference pixel given)
    d = (out.velocity - bowl_v)[ok]
    assert np.ptp(d) < 1e-3


def test_input_checks():
    dates, lon, lat, elev, signal, err = _setup()
    res = _result(signal, dates)
    with pytest.raises(ValueError, match="nothing to remove"):
        remove_spatial_trends(res, ramp=None)
    with pytest.raises(ValueError, match="ramp must be"):
        remove_spatial_trends(res, ramp="cubic")
    with pytest.raises(ValueError, match="shape"):
        remove_spatial_trends(res, elevation=elev[:-1])


def test_velocity_std_error_matches_the_textbook_formula():
    rng = np.random.default_rng(5)
    n = 25
    dates = [(date(2023, 1, 8) + timedelta(days=12 * i)).isoformat() for i in range(n)]
    t = np.arange(n) * 12 / 365.25
    noise = np.array([0.001, 0.004])  # 1 mm and 4 mm per date
    disp = -0.01 * t[:, None, None] + rng.normal(0, 1, (n, 1, 2)) * noise[None, None, :]
    disp[3, 0, 0] = np.nan
    disp_ok = disp.copy()
    disp_ok[3, 0, 0] = 0.0
    sig = velocity_std_error(_result(disp, dates))
    assert np.isnan(sig[0, 0])
    # numpy's own regression standard error for the complete pixel
    x = t
    y = disp[:, 0, 1]
    coef, cov = np.polyfit(x, y, 1, cov="unscaled")
    resid = y - np.polyval(coef, x)
    expected = np.sqrt(np.sum(resid**2) / (n - 2) * cov[0, 0])
    assert sig[0, 1] == pytest.approx(expected, rel=1e-5)
    assert (
        0.5 * 0.004 / np.sqrt(np.sum((t - t.mean()) ** 2))
        < sig[0, 1]
        < 2 * 0.004 / np.sqrt(np.sum((t - t.mean()) ** 2))
    )
