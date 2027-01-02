"""
SBAS inversion groups pixels by their valid-pair pattern. With tens of pairs
nearly every pixel has its own pattern, so the per-group work must not touch
the whole grid: the stack used to be copied once per group (pair axis indexed
before the pixels), about 15 minutes per inversion on a 372 x 495 grid with
43 pairs. These tests pin the grouping and check the solution against an
independent per-pixel least-squares solve.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from pygeofetch.insar.timeseries import (
    InterferogramPair,
    SBASTimeSeries,
    _pattern_groups,
    _valid_pair_groups,
)

WAVELENGTH = 0.05546576


def test_pattern_groups_match_np_where():
    rng = np.random.default_rng(3)
    pattern = rng.integers(0, 7, size=(13, 17)).astype(np.int64)
    groups = list(_pattern_groups(pattern))
    assert [int(v) for v, _, _ in groups] == sorted(np.unique(pattern).tolist())
    for value, rows, cols in groups:
        r, c = np.where(pattern == value)
        np.testing.assert_array_equal(rows, r)  # same pixels, same (row-major) order
        np.testing.assert_array_equal(cols, c)
    assert sum(len(r) for _, r, _ in groups) == pattern.size


@pytest.mark.parametrize("n_pairs", [1, 62, 63, 64, 65, 130, 200])
def test_valid_pair_groups_keep_every_pair(n_pairs):
    rng = np.random.default_rng(n_pairs)
    # few distinct patterns, which differ in the last pairs as well
    patterns = rng.random((6, n_pairs)) < 0.5
    patterns[1] = patterns[0]
    patterns[1, -1] = ~patterns[0, -1]
    which = rng.integers(0, 6, size=(9, 11))
    usable = np.moveaxis(patterns[which], -1, 0)
    seen = np.zeros(which.shape, dtype=int)
    keys = []
    for valid, rows, cols in _valid_pair_groups(usable):
        seen[rows, cols] += 1
        expected = np.zeros(n_pairs, dtype=bool)
        expected[valid] = True
        assert (usable[:, rows, cols] == expected[:, None]).all()
        keys.append(tuple(valid))
    assert (seen == 1).all()
    assert len(set(keys)) == len(keys)  # one group per pattern


def _stack(h, w, n_dates=8, seed=0, low=0.05):
    rng = np.random.default_rng(seed)
    dates = [
        (date(2023, 1, 8) + timedelta(days=12 * i)).isoformat() for i in range(n_dates)
    ]
    idx = [(i, i + 1) for i in range(n_dates - 1)] + [
        (i, i + 2) for i in range(n_dates - 2)
    ]
    truth = np.cumsum(rng.normal(0, 0.004, (n_dates, h, w)), axis=0)
    truth -= truth[0]
    pairs = []
    for k, (i, j) in enumerate(idx):
        coh = rng.uniform(low, 0.95, (h, w)).astype(np.float32)  # many patterns
        coh[0, 0] = 0.95  # reference pixel, coherent in every pair
        phase = ((truth[j] - truth[i]) * 4 * np.pi / WAVELENGTH).astype(np.float32)
        phase += rng.normal(0, 0.1, (h, w)).astype(np.float32)
        pairs.append(InterferogramPair(dates[i], dates[j], phase, coh, 30.0 * (k % 3)))
    return dates, idx, pairs


def _reference_solution(dates, idx, pairs, threshold):
    """Per-pixel weighted least squares, written out without any grouping."""
    n_dates = len(dates)
    h, w = pairs[0].unwrapped_phase.shape
    out = np.full((n_dates, h, w), np.nan)
    out[0] = 0.0
    A = np.zeros((len(idx), n_dates))
    for k, (i, j) in enumerate(idx):
        A[k, i], A[k, j] = -1, 1
    for r in range(h):
        for c in range(w):
            coh = np.array([p.coherence[r, c] for p in pairs], dtype=np.float64)
            use = coh >= threshold
            if use.sum() < n_dates - 1:
                continue
            Au = A[use][:, 1:]
            b = np.array([p.unwrapped_phase[r, c] for p in pairs], dtype=np.float64)[
                use
            ]
            b = b * WAVELENGTH / (4 * np.pi)
            wgt = coh[use] ** 2
            M = Au.T @ (wgt[:, None] * Au)
            if np.linalg.matrix_rank(M) < n_dates - 1:
                continue
            out[1:, r, c] = np.linalg.solve(M, Au.T @ (wgt * b))
    return out


# 8 dates: 13 pairs. 45 dates: 87 pairs, more than the 64 bits of an int64
@pytest.mark.parametrize("n_dates", [8, 45])
def test_grouped_inversion_matches_per_pixel_solve(n_dates):
    dates, idx, pairs = _stack(
        9, 11, n_dates=n_dates, low=0.05 if n_dates == 8 else 0.28
    )
    s = SBASTimeSeries(wavelength_m=WAVELENGTH)
    res = s._invert_native(pairs, coherence_threshold=0.3)
    ref = _reference_solution(dates, idx, pairs, 0.3)
    got = np.asarray(res.displacement, dtype=np.float64)
    both = np.isfinite(ref) & np.isfinite(got)
    assert both.sum() > 0.5 * ref.size
    # solved pixels agree with the per-pixel solve (float32 output)
    np.testing.assert_allclose(got[both], ref[both], atol=2e-6)


@pytest.mark.parametrize("fn", ["invert", "invert_weighted"])
def test_inversion_runs_with_many_groups(fn):
    _, _, pairs = _stack(40, 50, n_dates=10)
    res = getattr(SBASTimeSeries(wavelength_m=WAVELENGTH), fn)(
        pairs, coherence_threshold=0.3, reference_pixel=(0, 0)
    )
    assert res.displacement.shape == (10, 40, 50)
    assert np.isfinite(res.displacement).any()


@pytest.mark.parametrize("fn", ["invert", "invert_weighted"])
@pytest.mark.parametrize("bad_pairs", [[63], [66, 67, 68, 69]])
def test_bad_pairs_do_not_bias_a_network_of_more_than_64_pairs(fn, bad_pairs):
    """A single int64 key lost the pairs after the 64th: low-coherence ones came back in, good ones were dropped."""
    n_dates, velocity = 37, -0.02
    dates = [
        (date(2023, 1, 8) + timedelta(days=12 * i)).isoformat() for i in range(n_dates)
    ]
    idx = [(i, i + 2) for i in range(n_dates - 2)]
    idx += [(i, i + 1) for i in range(n_dates - 1)]
    pairs = []
    for k, (i, j) in enumerate(idx):
        d = velocity * 12 * (j - i) / 365.25
        phase = np.zeros((3, 3), dtype=np.float32)
        phase[:, 1:] = d * 4 * np.pi / WAVELENGTH
        coh = np.full((3, 3), 0.8, dtype=np.float32)
        if k in bad_pairs:
            coh[2, 2], phase[2, 2] = np.nan, 50.0
            coh[1, 1] = 0.05
            if fn == "invert":  # below the threshold, so it must not count
                phase[1, 1] = 50.0
        pairs.append(InterferogramPair(dates[i], dates[j], phase, coh, 0.0))
    res = getattr(SBASTimeSeries(wavelength_m=WAVELENGTH), fn)(
        pairs, reference_pixel=(0, 0), correct_unwrap=False, correct_dem=False
    )
    np.testing.assert_allclose(res.velocity[:, 1:], velocity, atol=1e-5)
