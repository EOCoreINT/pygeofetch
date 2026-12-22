"""
Three faults of SBASTimeSeries.invert found on a real Sentinel-1 stack (Vienna 2023, 30 dates, 43 pairs), where the
map disagreed with EGMS and its five "fastest-subsiding" sites (-130 to -220 mm/yr) sat on ground EGMS sees as stable:

1. A pixel whose usable pairs no longer link every date was still solved: the dates fall into two groups, the offset
   between them is arbitrary, and it came out as a step of -90 to -170 mm. All five hotspots were such pixels.
2. The unwrapping-error correction wrapped the closure phase before counting cycles, so it never corrected anything.
3. The DEM-error correction regressed the inversion's residuals on B_perp: the DEM term closes around every
   triangle, so the inversion had already taken it up, and the regression only spread noise and unwrapping errors
   (a +-15 mm/yr ramp on the Vienna map); it was also applied in some pairs of a pixel and not in others.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from pygeofetch.insar.timeseries import (
    InterferogramPair,
    SBASTimeSeries,
    _network_connected,
)

WAVELENGTH = 0.05546576
TO_RAD = 4 * np.pi / WAVELENGTH


def _dates(n):
    return [(date(2023, 1, 8) + timedelta(days=12 * i)).isoformat() for i in range(n)]


def _pairs(truth, idx, dates, coh=None, bperp=None, extra=None):
    """Pairs whose phase is exactly the truth's difference (plus ``extra[k]`` rad for pair k)."""
    h, w = truth.shape[1:]
    out = []
    for k, (i, j) in enumerate(idx):
        phase = ((truth[j] - truth[i]) * TO_RAD).astype(np.float64)
        if extra is not None and k in extra:
            phase = phase + extra[k]
        c = np.full((h, w), 0.9, np.float32) if coh is None else coh[k]
        b = 0.0 if bperp is None else float(bperp[j] - bperp[i])
        out.append(
            InterferogramPair(dates[i], dates[j], phase.astype(np.float32), c, b)
        )
    return out


def test_network_connected():
    assert _network_connected(np.array([[0, 1], [1, 2], [2, 3]]), 4)
    assert not _network_connected(np.array([[0, 1], [2, 3], [0, 1]]), 4)
    assert not _network_connected(np.array([[0, 1], [1, 2]]), 4)  # date 3 has no pair


def test_split_network_pixel_is_left_out():
    """Enough pairs to solve, but none across dates 2|3: NaN, not a series with an arbitrary step."""
    n, h, w = 6, 4, 5
    dates = _dates(n)
    idx = [(i, i + 1) for i in range(n - 1)] + [
        (i, i + 2) for i in range(n - 2)
    ]  # 9 pairs, 5 unknowns
    rng = np.random.default_rng(0)
    truth = np.cumsum(rng.normal(0, 0.003, (n, h, w)), axis=0)
    truth -= truth[0]
    coh = [np.full((h, w), 0.9, np.float32) for _ in idx]
    for k, (i, j) in enumerate(idx):
        if (
            i <= 2 < j
        ):  # (1,3), (2,3), (2,4): the only links between {0,1,2} and {3,4,5}
            coh[k][
                2, 3
            ] = 0.1  # 6 pairs left at (2, 3): more than the 5 unknowns, yet split
    pairs = _pairs(truth, idx, dates, coh=coh)

    res = SBASTimeSeries(wavelength_m=WAVELENGTH).invert(
        pairs,
        coherence_threshold=0.3,
        correct_unwrap=False,
        correct_dem=False,
        reference_pixel=(0, 0),
    )
    assert np.isnan(res.velocity[2, 3])
    assert np.all(np.isnan(res.displacement[1:, 2, 3]))
    assert res.metadata["n_pixels_split_network"] == 1
    ok = np.ones((h, w), bool)
    ok[2, 3] = False
    expected = truth - truth[:, :1, :1]
    np.testing.assert_allclose(res.displacement[:, ok], expected[:, ok], atol=1e-5)


def test_weighted_inversion_also_leaves_split_pixels_out():
    n, h, w = 6, 3, 3
    dates = _dates(n)
    idx = [(i, i + 1) for i in range(n - 1)] + [(i, i + 2) for i in range(n - 2)]
    truth = np.zeros((n, h, w))
    coh = [np.full((h, w), 0.9, np.float32) for _ in idx]
    for k, (i, j) in enumerate(idx):
        if i <= 2 < j:
            coh[k][1, 1] = 0.0  # weighted: a zero coherence is "no observation"
    res = SBASTimeSeries(wavelength_m=WAVELENGTH).invert_weighted(
        _pairs(truth, idx, dates, coh=coh),
        correct_unwrap=False,
        correct_dem=False,
        reference_pixel=(0, 0),
    )
    assert np.isnan(res.velocity[1, 1])
    assert res.metadata["n_pixels_split_network"] == 1


def _triangle_network(n):
    """Every pair (i, i+1) and (i, i+2): each pair sits in at least one triangle."""
    return [(i, i + 1) for i in range(n - 1)] + [(i, i + 2) for i in range(n - 2)]


def test_unwrap_correction_removes_a_cycle_error():
    n, h, w = 7, 6, 6
    dates = _dates(n)
    idx = _triangle_network(n)
    t = np.arange(n) * 12 / 365.25
    truth = (-0.02 * t)[:, None, None] * np.ones((n, h, w))  # -20 mm/yr everywhere ...
    truth[:, 3:, 3:] += (-0.01 * t)[:, None, None]  # ... -30 mm/yr in one corner
    bad = idx.index((3, 4))
    coh = [np.full((h, w), 0.9, np.float32) for _ in idx]
    coh[bad][:] = 0.4  # the erroneous pair is the least coherent of its triangles
    error = np.zeros((h, w))
    error[3:, 3:] = 2 * np.pi  # one cycle too many in the corner of pair (3, 4)
    # and every pair carries its own arbitrary 2*pi*m constant, as SNAPHU output does
    extra = {
        k: 2 * np.pi * (k % 3 - 1) + (error if k == bad else 0) for k in range(len(idx))
    }
    pairs = _pairs(truth, idx, dates, coh=coh, extra=extra)
    sbas = SBASTimeSeries(wavelength_m=WAVELENGTH)
    kw = dict(coherence_threshold=0.3, correct_dem=False, reference_pixel=(0, 0))

    plain = sbas.invert(pairs, correct_unwrap=False, **kw)
    fixed = sbas.invert(pairs, correct_unwrap=True, **kw)
    expected = 1e3 * (truth - truth[:, :1, :1])
    assert (
        np.max(np.abs(1e3 * plain.displacement - expected)) > 1
    )  # the error is visible without correction
    np.testing.assert_allclose(1e3 * fixed.displacement, expected, atol=1e-3)
    # the caller's pairs are left as they were
    assert np.allclose(
        pairs[bad].unwrapped_phase[3:, 3:] - extra[bad][3:, 3:],
        ((truth[4] - truth[3]) * TO_RAD)[3:, 3:],
        atol=1e-4,
    )


def test_dem_error_is_removed_from_the_time_series():
    n, h, w = 12, 5, 4
    dates = _dates(n)
    idx = _triangle_network(n)
    t = np.arange(n) * 12 / 365.25
    rng = np.random.default_rng(1)
    bperp = np.r_[0.0, rng.uniform(-120, 120, n - 1)]
    velocity = np.linspace(0, -0.012, h * w).reshape(
        h, w
    )  # 0 at the reference pixel, down to -12 mm/yr
    gamma = rng.normal(
        0, 4e-5, (h, w)
    )  # m per m of baseline: a few metres of DEM error
    gamma[0, 0] = 0.0  # the reference pixel
    truth = t[:, None, None] * velocity + bperp[:, None, None] * gamma
    pairs = _pairs(truth, idx, dates, bperp=bperp)
    sbas = SBASTimeSeries(wavelength_m=WAVELENGTH)
    kw = dict(coherence_threshold=0.3, correct_unwrap=False, reference_pixel=(0, 0))

    raw = sbas.invert(pairs, correct_dem=False, **kw)
    res = sbas.invert(pairs, correct_dem=True, **kw)
    np.testing.assert_allclose(res.metadata["dem_error_gamma"], gamma, atol=1e-8)
    np.testing.assert_allclose(res.displacement, t[:, None, None] * velocity, atol=1e-6)
    np.testing.assert_allclose(res.velocity, velocity, atol=1e-6)
    assert (
        np.max(np.abs(raw.displacement - res.displacement)) > 1e-3
    )  # it did change something
    np.testing.assert_array_equal(res.residual_rms, raw.residual_rms)
    assert res.metadata["dem_error"]["applied"]


def test_dem_error_correction_keeps_nan_pixels_and_skips_without_baselines():
    n, h, w = 8, 3, 3
    dates = _dates(n)
    idx = _triangle_network(n)
    truth = np.zeros((n, h, w))
    coh = [np.full((h, w), 0.9, np.float32) for _ in idx]
    for c in coh:
        c[2, 2] = 0.05  # no usable pair: NaN before and after
    sbas = SBASTimeSeries(wavelength_m=WAVELENGTH)
    bperp = np.linspace(-80, 80, n)
    res = sbas.invert(
        _pairs(truth, idx, dates, coh=coh, bperp=bperp),
        coherence_threshold=0.3,
        correct_unwrap=False,
        reference_pixel=(0, 0),
    )
    assert np.isnan(res.velocity[2, 2])
    assert np.isfinite(res.velocity[np.arange(h) != 2]).all()

    flat = sbas.invert(
        _pairs(truth, idx, dates),
        coherence_threshold=0.3,
        correct_unwrap=False,
        reference_pixel=(0, 0),
    )
    assert flat.metadata["dem_error"]["applied"] is False
    assert flat.metadata["dem_error"]["bperp_std_m"] == pytest.approx(0.0)


def test_dem_error_correction_refuses_unsigned_baselines():
    """|B_perp| per pair (what perpendicular_baseline() returns) is not a difference of per-date baselines."""
    n, h, w = 12, 3, 3
    dates = _dates(n)
    idx = _triangle_network(n)
    t = np.arange(n) * 12 / 365.25
    bperp = np.r_[0.0, np.random.default_rng(4).uniform(-120, 120, n - 1)]
    velocity = np.full((h, w), -0.006)
    velocity[0, 0] = 0.0
    truth = t[:, None, None] * velocity
    pairs = _pairs(truth, idx, dates, bperp=bperp)
    for p in pairs:
        p.perpendicular_baseline_m = abs(p.perpendicular_baseline_m)
    res = SBASTimeSeries(wavelength_m=WAVELENGTH).invert(
        pairs, coherence_threshold=0.3, correct_unwrap=False, reference_pixel=(0, 0)
    )
    assert res.metadata["dem_error"]["applied"] is False
    assert "not differences" in res.metadata["dem_error"]["skipped_because"]
    np.testing.assert_allclose(
        res.velocity, velocity, atol=1e-6
    )  # the velocity is left alone


def test_unwrap_correction_leaves_noise_near_pi_alone():
    """A closure of about pi is noise, not a known number of cycles: nothing is shifted."""
    n, h, w = 5, 3, 3
    dates = _dates(n)
    idx = _triangle_network(n)
    truth = np.zeros((n, h, w))
    noise = np.zeros((h, w))
    noise[1, 1] = 0.97 * np.pi
    pairs = _pairs(truth, idx, dates, extra={idx.index((1, 2)): noise})
    out = SBASTimeSeries(wavelength_m=WAVELENGTH)._correct_unwrapping_errors(
        pairs, dates, reference_pixel=(0, 0)
    )
    for a, b in zip(pairs, out):
        np.testing.assert_allclose(a.unwrapped_phase, b.unwrapped_phase, atol=1e-6)


def test_weighted_inversion_dem_correction():
    n, h, w = 10, 3, 3
    dates = _dates(n)
    idx = _triangle_network(n)
    t = np.arange(n) * 12 / 365.25
    bperp = np.r_[0.0, np.random.default_rng(2).uniform(-100, 100, n - 1)]
    gamma = np.full((h, w), 3e-5)
    gamma[0, 0] = 0.0
    velocity = np.full((h, w), -0.005)
    velocity[0, 0] = 0.0
    truth = t[:, None, None] * velocity + bperp[:, None, None] * gamma
    res = SBASTimeSeries(wavelength_m=WAVELENGTH).invert_weighted(
        _pairs(truth, idx, dates, bperp=bperp),
        correct_unwrap=False,
        correct_dem=True,
        reference_pixel=(0, 0),
    )
    np.testing.assert_allclose(res.velocity, velocity, atol=1e-6)
