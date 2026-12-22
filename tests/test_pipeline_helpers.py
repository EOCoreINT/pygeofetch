"""Pair planning, sub-swath merge and seam check, binned cache, and the elevation fit on a grid."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from pygeofetch.insar.atmosphere import (
    elevation_phase_fit,
    smooth_valid,
    smoothing_sigma_px,
)
from pygeofetch.insar.mapgrid import (
    MapGrid,
    load_binned,
    merge_pixels,
    save_binned,
    seam_offset,
    swath_coverage,
)
from pygeofetch.insar.stack_selection import plan_synchronized_pairs


def _dates(n=8):
    return [(date(2023, 1, 8) + timedelta(days=12 * i)).isoformat() for i in range(n)]


def test_pairs_within_span_and_sync():
    d = _dates()
    offsets = {(a, b): 1.0 for i, a in enumerate(d) for b in d[i + 1 :]}
    offsets[(d[0], d[1])] = 9.0  # out of sync: dropped
    plan = plan_synchronized_pairs(d, offsets, max_span_days=36, max_sync_ms=5.0)
    assert len(plan.candidates) == 7 + 6 + 5 - 0 and (d[0], d[1]) not in plan.pairs
    assert all(
        (date.fromisoformat(b) - date.fromisoformat(a)).days <= 36
        for a, b in plan.pairs
    )
    assert plan.bridges == [] and plan.pairs == sorted(plan.pairs)
    row = plan.table[plan.table.pair == f"{d[0]}_{d[1]}"].iloc[0]
    assert row.sync_ms == 9.0 and not row.used and not row.bridge


def test_split_network_is_bridged_with_the_best_synchronised_pair():
    d = _dates(6)
    offsets = {(a, b): 1.0 for i, a in enumerate(d) for b in d[i + 1 :]}
    for a in d[:3]:  # every pair across the middle is out of sync
        for b in d[3:]:
            offsets[(a, b)] = 8.0
    offsets[(d[2], d[4])] = 6.0  # ... this one least
    plan = plan_synchronized_pairs(d, offsets, max_span_days=36, max_sync_ms=5.0)
    assert plan.bridges == [(d[2], d[4])] and (d[2], d[4]) in plan.pairs
    assert bool(plan.table.set_index("pair").loc[f"{d[2]}_{d[4]}", "bridge"])
    with pytest.raises(RuntimeError):
        plan_synchronized_pairs(
            d, {k: v for k, v in offsets.items() if v < 5}, max_span_days=36
        )


def _binned(phase, coh, n):
    return {"phase": phase, "phase_coherence": coh, "coherence": coh, "n": n}


def test_coverage_and_seam_offset():
    h, w = 10, 12
    n1 = np.zeros((h, w), int)
    n1[:, :8] = 3
    n2 = np.zeros((h, w), int)
    n2[:, 6:] = 2
    phase = np.random.default_rng(0).uniform(-np.pi, np.pi, (h, w))
    a = _binned(phase, np.full((h, w), 0.8), n1)
    b = _binned(phase - 0.2, np.full((h, w), 0.6), n2)
    cov = swath_coverage(a, b)
    assert set(np.unique(cov)) == {1, 2, 3} and (cov == 3).sum() == 2 * h
    s = seam_offset(a, b)
    assert s == {
        "overlap_cells": 2 * h,
        "seam_offset_rad": pytest.approx(0.2),
        "agreement": pytest.approx(1.0),
    }
    merged = merge_pixels(
        [
            {"phase": np.zeros(3), "lon": np.ones(3)},
            {"phase": np.ones(2), "lon": np.zeros(2)},
        ]
    )
    assert merged["phase"].tolist() == [0, 0, 0, 1, 1]


def test_binned_cache_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    binned = {
        ("2023-01-08", "2023-01-20"): _binned(
            rng.normal(size=(4, 5)), rng.uniform(size=(4, 5)), np.ones((4, 5), int)
        )
    }
    assert (
        save_binned(tmp_path / "b.npz", {}) is None
        and load_binned(tmp_path / "missing.npz") == {}
    )
    path = save_binned(tmp_path / "b.npz", binned)
    back = load_binned(path)
    assert back.keys() == binned.keys()
    for f in ("phase", "phase_coherence", "coherence", "n"):
        assert np.array_equal(
            back[("2023-01-08", "2023-01-20")][f],
            binned[("2023-01-08", "2023-01-20")][f],
        )


def test_elevation_fit_removes_a_height_term_and_keeps_local_motion():
    grid = MapGrid((16.18, 48.12, 16.58, 48.32), 200.0)
    h, w = grid.shape
    yy, xx = np.mgrid[:h, :w]
    dem = 150 + 300 * np.exp(
        -((xx - w * 0.3) ** 2 + (yy - h * 0.5) ** 2) / (0.08 * w * w)
    )
    bowl = -1.5 * np.exp(
        -((xx - w * 0.75) ** 2 + (yy - h * 0.4) ** 2) / 15.0
    )  # local motion, small
    unw = 0.01 * (dem - 150) + bowl + np.random.default_rng(2).normal(0, 0.05, (h, w))
    unw[:5, :5] = np.nan
    sigma = smoothing_sigma_px(grid, 2000.0)
    assert sigma[0] == pytest.approx(10, rel=0.01) and sigma[1] == pytest.approx(
        10, rel=0.02
    )
    out, info = elevation_phase_fit(unw, dem, sigma)
    assert info["applied"] and info["rad_per_100m"] == pytest.approx(1.0, abs=0.1)
    assert np.isnan(out[:5, :5]).all()
    assert np.nanstd(out - bowl) < 0.3 * np.nanstd(
        unw - bowl
    )  # the height term is gone ...
    assert (
        out[int(h * 0.4), int(w * 0.75)] - np.nanmedian(out) < -1.0
    )  # ... the bowl is still there
    flat, info2 = elevation_phase_fit(
        np.random.default_rng(3).normal(0, 1, (h, w)), dem, sigma
    )
    assert not info2["applied"]


def test_smooth_valid_ignores_gaps():
    f = np.ones((30, 30))
    f[10:20, 10:20] = np.nan
    s = smooth_valid(f, 3)
    assert np.allclose(s[np.isfinite(f)], 1.0) and np.isnan(s[15, 15])
