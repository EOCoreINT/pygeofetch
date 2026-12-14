"""Tests for the per pixel closure tools: sequential_closure, closure_mask, check_reference and the
``mask=`` option of SBASTimeSeries.invert / invert_weighted.

The synthetic stacks carry three regions:

* clean: the date signal only (plus a little noise in some tests), so every closure is about zero;
* biased patch: short pairs carry a bias the long pairs do not share (non-conservative phase, as soil moisture or
  crops leave it), so closures are steadily non-zero;
* noisy region: independent noise per pair and no bias, so closures scatter around zero.
"""

import os
import re
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from pygeofetch.insar import (
    ClosureMask,
    check_reference,
    closure_mask,
    sequential_closure,
    triplet_closure,
)
from pygeofetch.insar.timeseries import InterferogramPair, SBASTimeSeries

H, W = 40, 50
PATCH = (slice(5, 15), slice(5, 15))
NOISY = (slice(25, 38), slice(30, 48))
# bias by pair length in steps: short pairs carry more than long ones, so closures do not cancel
BIAS = {1: 0.30, 2: 0.10, 3: 0.05}


def _dates(n):
    d0 = date(2026, 1, 1)
    return [(d0 + timedelta(days=12 * i)).isoformat() for i in range(n)]


def _wrap(x):
    return np.angle(np.exp(1j * x))


def _stack(n_dates=16, max_step=3, noise=0.0, noisy_sd=0.0, bias=True, seed=0):
    """{(d1, d2): {"phase", "phase_coherence"}}: date signal + patch bias + noise."""
    rng = np.random.default_rng(seed)
    dates = _dates(n_dates)
    date_phase = [rng.uniform(-np.pi, np.pi, (H, W)) for _ in dates]
    stack = {}
    for i in range(n_dates):
        for k in range(1, max_step + 1):
            j = i + k
            if j >= n_dates:
                continue
            ph = date_phase[j] - date_phase[i]
            if bias:
                ph[PATCH] += BIAS[k]
            if noise:
                ph = ph + rng.normal(0, noise, (H, W))
            if noisy_sd:
                ph[NOISY] += rng.normal(0, noisy_sd, ph[NOISY].shape)
            stack[(dates[i], dates[j])] = {
                "phase": _wrap(ph),
                "phase_coherence": np.full((H, W), 0.9),
            }
    return stack


def _clean_cells():
    m = np.ones((H, W), dtype=bool)
    m[PATCH] = False
    m[NOISY] = False
    return m


# ---------------------------------------------------------------------------------------------------------------
# sequential_closure
# ---------------------------------------------------------------------------------------------------------------


def test_closure_values_follow_the_bias_and_grow_with_the_order():
    stack = _stack()
    for order, expected in ((2, 2 * BIAS[1] - BIAS[2]), (3, 3 * BIAS[1] - BIAS[3])):
        r = sequential_closure(stack, order=order)
        assert r.n_closures == 16 - order
        for name in ("mean_angle", "mean_abs", "rms"):
            stat = r.statistic(name)
            assert np.allclose(stat[PATCH], expected, atol=1e-9)
            assert np.allclose(stat[_clean_cells()], 0.0, atol=1e-9)
    assert (
        3 * BIAS[1] - BIAS[3] > 2 * BIAS[1] - BIAS[2]
    )  # the bias grows with the order


def test_order_2_equals_triplet_closure_exactly():
    stack = _stack(noise=0.2, noisy_sd=0.5, seed=3)
    r = sequential_closure(stack, order=2, keep_maps=True)
    dates = r.dates
    assert len(r.maps) == len(dates) - 2
    for i in range(len(dates) - 2):
        a, b, c = dates[i : i + 3]
        ref = triplet_closure(stack[(a, b)], stack[(b, c)], stack[(a, c)])
        got = r.maps[(a, b, c)]
        assert np.array_equal(np.isnan(got), np.isnan(ref))
        assert np.array_equal(
            got[~np.isnan(got)], ref[~np.isnan(ref)].astype(np.float32)
        )


def test_running_sums_equal_statistics_from_the_maps():
    stack = _stack(noise=0.3, seed=5)
    for k in list(stack)[::4]:  # some cells not counted in some closures
        stack[k]["phase_coherence"] = stack[k]["phase_coherence"].copy()
        stack[k]["phase_coherence"][:3, :] = 0.1
    r = sequential_closure(stack, order=3, keep_maps=True)
    cube = np.stack([r.maps[c.dates] for c in r.used]).astype(np.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        count = np.isfinite(cube).sum(axis=0)
        mean_abs = np.nanmean(np.abs(cube), axis=0)
        rms = np.sqrt(np.nanmean(cube**2, axis=0))
        mean_angle = np.abs(
            np.angle(
                np.nansum(np.exp(1j * np.nan_to_num(cube)) * np.isfinite(cube), axis=0)
            )
        )
    assert np.array_equal(r.count_map, count)
    has = count > 0
    assert (~has).sum() == 0 or np.isnan(r.mean_abs[~has]).all()
    assert np.allclose(r.mean_abs[has], mean_abs[has], atol=1e-6)
    assert np.allclose(r.rms[has], rms[has], atol=1e-6)
    assert np.allclose(r.mean_angle[has], mean_angle[has], atol=1e-6)


def test_noise_cancels_in_mean_angle_but_not_in_rms():
    stack = _stack(noisy_sd=0.3, seed=11)
    r = sequential_closure(stack, order=2)
    noisy_angle = r.mean_angle[NOISY]
    noisy_rms = r.rms[NOISY]
    assert np.median(noisy_angle) < 0.2
    assert np.median(noisy_rms) > 0.4
    m_angle = closure_mask(r, threshold=0.4)
    m_rms = closure_mask(r, statistic="rms", threshold=0.4)
    assert (
        m_angle.mask[PATCH].sum() == 0 and m_rms.mask[PATCH].sum() == 0
    )  # the patch is flagged by both
    assert (
        ~m_angle.mask[NOISY]
    ).mean() < 0.05  # noise alone is hardly flagged by mean_angle ...
    assert (~m_rms.mask[NOISY]).mean() > 0.8  # ... but is by rms
    assert m_angle.mask[_clean_cells()].all()


def test_missing_short_pair_the_chain_steps_over_the_gap():
    stack = _stack(n_dates=8, bias=False)
    d = _dates(8)
    del stack[(d[2], d[3])]
    r = sequential_closure(stack, order=2, keep_maps=True)
    spans = [c.dates for c in r.used]
    assert (d[1], d[2], d[4]) in spans and (
        d[2],
        d[4],
        d[5],
    ) in spans  # d2 hops along its 2-step pair
    for (
        span
    ) in (
        spans
    ):  # every pair a closure used is in the stack, and the closure is still about zero
        assert (
            all((a, b) in stack for a, b in zip(span, span[1:]))
            and (span[0], span[-1]) in stack
        )
        assert np.allclose(r.maps[span][np.isfinite(r.maps[span])], 0.0, atol=1e-5)


def test_interleaved_network_follows_the_shortest_pairs():
    """Dates 6 days apart, pairs of 12 and 24 days only (as the Mexico City stack): neighbours in the date list
    are never paired, so the chains must follow the 12 day pairs."""
    rng = np.random.default_rng(4)
    d0 = date(2026, 6, 17)
    dates = [(d0 + timedelta(days=6 * i)).isoformat() for i in range(12)]
    date_phase = {d: rng.uniform(-np.pi, np.pi, (H, W)) for d in dates}
    stack = {}
    for i, a in enumerate(dates):
        for k, bias in ((2, 0.3), (4, 0.1)):
            if i + k < len(dates):
                b = dates[i + k]
                ph = date_phase[b] - date_phase[a]
                ph[PATCH] += bias
                stack[(a, b)] = {
                    "phase": _wrap(ph),
                    "phase_coherence": np.full((H, W), 0.9),
                }
    r = sequential_closure(stack, order=2)
    assert (
        r.n_closures == 8
    )  # starts 0..7: a -> a+12 d -> a+24 d, closed by the 24 day pair
    assert all(
        (date.fromisoformat(c.dates[1]) - date.fromisoformat(c.dates[0])).days == 12
        for c in r.used
    )
    assert np.allclose(r.mean_angle[PATCH], 0.5, atol=1e-9)
    assert np.allclose(r.mean_angle[_clean_cells()], 0.0, atol=1e-9)
    # no 36 day pair: every order 3 chain lacks its long pair, or runs out of pairs near the end
    r3 = sequential_closure(stack, order=3)
    assert r3.n_closures == 0
    assert all(
        "missing long pair" in c.skipped or "chain ends" in c.skipped
        for c in r3.skipped
    )
    assert sum("missing long pair" in c.skipped for c in r3.skipped) == 6


def test_long_pair_missing_for_the_order_is_skipped():
    stack = _stack(n_dates=8, max_step=2)  # no 3-step pairs: order 3 cannot close
    r = sequential_closure(stack, order=3)
    assert r.n_closures == 0 and len(r.skipped) == 7
    assert sum("missing long pair" in c.skipped for c in r.skipped) == 5
    assert any("no closure of order 3" in w for w in r.warnings)
    assert np.isnan(r.mean_angle).all()


def test_nan_and_low_consistency_are_not_counted_and_mask_is_honoured():
    stack = _stack(n_dates=8)
    first = next(iter(stack))
    stack[first]["phase"][0, 0] = np.nan
    for k in stack:
        stack[k]["phase_coherence"] = stack[k]["phase_coherence"].copy()
    stack[first]["phase_coherence"][1, 1] = 0.2
    keep = np.ones((H, W), dtype=bool)
    keep[2, 2] = False
    r = sequential_closure(stack, order=2, mask=keep)
    full = sequential_closure(stack, order=2, min_consistency=None)
    assert r.count_map[0, 0] == r.count_map[3, 3] - 1
    assert r.count_map[1, 1] == r.count_map[3, 3] - 1
    assert r.count_map[2, 2] == 0 and np.isnan(r.mean_angle[2, 2])
    assert (
        full.count_map[1, 1] == full.count_map[3, 3]
    )  # min_consistency=None counts it


def test_interferogram_pairs_are_wrapped_back():
    stack = _stack(n_dates=8, noise=0.2, seed=2)
    rng = np.random.default_rng(1)
    pairs = {
        k: InterferogramPair(
            reference_date=k[0],
            secondary_date=k[1],
            unwrapped_phase=v["phase"] + 2 * np.pi * rng.integers(-3, 4, (H, W)),
            coherence=v["phase_coherence"],
            perpendicular_baseline_m=0.0,
        )
        for k, v in stack.items()
    }
    a = sequential_closure(stack, order=2)
    b = sequential_closure(pairs, order=2)
    assert np.array_equal(a.count_map, b.count_map)
    assert np.allclose(a.mean_angle, b.mean_angle, atol=1e-9, equal_nan=True)


def test_bad_arguments_are_refused():
    stack = _stack(n_dates=6)
    for order in (1, 2.0, True, "2"):
        with pytest.raises(ValueError, match="order"):
            sequential_closure(stack, order=order)
    with pytest.raises(ValueError, match="empty"):
        sequential_closure({})
    with pytest.raises(ValueError, match="mask shape"):
        sequential_closure(stack, mask=np.ones((3, 3), dtype=bool))
    k = next(iter(stack))
    stack[k] = {"phase": np.zeros((5, 5)), "phase_coherence": np.ones((5, 5))}
    with pytest.raises(ValueError, match="another grid"):
        sequential_closure(stack, order=2)
    with pytest.raises(ValueError, match="statistic"):
        sequential_closure(_stack(n_dates=6)).statistic("median")


def test_to_dict_is_json_ready():
    import json

    d = sequential_closure(_stack(n_dates=6), order=2).to_dict()
    json.dumps(d)
    assert d["order"] == 2 and d["n_closures"] == 4
    assert abs(d["median_mean_angle_rad"]) < 1e-9


# ---------------------------------------------------------------------------------------------------------------
# closure_mask
# ---------------------------------------------------------------------------------------------------------------


def test_automatic_threshold_flags_the_patch_and_little_else():
    r = sequential_closure(_stack(noise=0.05, seed=7), order=2)
    m = closure_mask(r)
    assert isinstance(m, ClosureMask)
    assert m.settings["threshold_source"].startswith("automatic")
    assert 0 < m.threshold_rad < 0.2
    assert not m.mask[PATCH].any()
    assert (~m.mask[_clean_cells()]).mean() < 0.05
    assert m.n_judged == H * W and m.n_unjudged == 0
    assert "flagged" in m.summary() and "threshold" in m.summary()


def test_floor_and_given_threshold():
    r = sequential_closure(_stack(noise=0.05, seed=7), order=2)
    floored = closure_mask(r, min_threshold=0.3)
    assert (
        floored.threshold_rad == 0.3 and "floor" in floored.settings["threshold_source"]
    )
    assert not floored.mask[PATCH].any() and floored.mask[_clean_cells()].all()
    given = closure_mask(r, threshold=1.0)
    assert given.threshold_rad == 1.0 and given.mask.all()
    for bad in (-0.1, float("nan")):
        with pytest.raises(ValueError, match="threshold"):
            closure_mask(r, threshold=bad)


def test_unjudged_pixels_kept_or_dropped():
    stack = _stack(n_dates=8)
    for k in stack:
        stack[k]["phase_coherence"] = stack[k]["phase_coherence"].copy()
        stack[k]["phase_coherence"][:4, :] = 0.1  # never counted: no closure there
    r = sequential_closure(stack, order=2)
    keep = closure_mask(r, threshold=0.4)
    drop = closure_mask(r, threshold=0.4, unjudged="drop")
    assert keep.n_unjudged == 4 * W
    assert keep.mask[:4, :].all() and not drop.mask[:4, :].any()
    assert not keep.judged[:4, :].any()
    strict = closure_mask(
        r, threshold=0.4, min_closures=7
    )  # 6 closures at most with 8 dates
    assert (
        strict.n_judged == 0 and strict.mask.all() and np.isnan(strict.fraction_flagged)
    )
    auto = closure_mask(r, min_closures=7)
    assert np.isnan(auto.threshold_rad) and any("no pixel" in w for w in auto.warnings)
    with pytest.raises(ValueError, match="unjudged"):
        closure_mask(r, unjudged="maybe")
    with pytest.raises(ValueError, match="min_closures"):
        closure_mask(r, min_closures=0)


def test_closure_mask_to_dict():
    import json

    m = closure_mask(sequential_closure(_stack(n_dates=8), order=2), threshold=0.4)
    d = m.to_dict()
    json.dumps(d)
    assert d["n_flagged"] == 100 and d["n_kept"] == H * W - 100


# ---------------------------------------------------------------------------------------------------------------
# check_reference
# ---------------------------------------------------------------------------------------------------------------


def test_check_reference_statuses():
    stack = _stack(n_dates=8)
    for k in stack:
        stack[k]["phase_coherence"] = stack[k]["phase_coherence"].copy()
        stack[k]["phase_coherence"][39, 49] = 0.1
    # a second, weaker patch: kept, but above half the threshold
    for k in stack:
        stack[k]["phase"] = stack[k]["phase"].copy()
        steps = round((date.fromisoformat(k[1]) - date.fromisoformat(k[0])).days / 12)
        stack[k]["phase"][20, 20] = _wrap(stack[k]["phase"][20, 20] + 0.6 * BIAS[steps])
    m = closure_mask(sequential_closure(stack, order=2), threshold=0.4)
    assert check_reference(m, (30, 5)).status == "ok"
    assert check_reference(m, (30, 5)).ok
    masked = check_reference(m, (8, 8))
    assert masked.status == "masked" and "copied to every pixel" in masked.message
    assert check_reference(m, (20, 20)).status == "high"
    assert check_reference(m, (39, 49)).status == "unjudged"
    assert check_reference(m.mask, (8, 8)).status == "masked"
    assert check_reference(m.mask, (30, 5)).status == "ok"
    with pytest.raises(ValueError, match="outside"):
        check_reference(m, (H, 0))


# ---------------------------------------------------------------------------------------------------------------
# SBASTimeSeries.invert / invert_weighted with mask=
# ---------------------------------------------------------------------------------------------------------------


def _sbas_pairs(n_dates=8, seed=0):
    """Unwrapped pairs of a linear motion; coherence highest in the biased patch (for the auto reference test)."""
    rng = np.random.default_rng(seed)
    dates = _dates(n_dates)
    t = np.arange(n_dates) * 12 / 365.25
    rate = rng.normal(0, 3.0, (H, W))  # rad per year
    coh = np.full((H, W), 0.8)
    coh[PATCH] = 0.95
    pairs = []
    for i in range(n_dates):
        for k in (1, 2, 3):
            j = i + k
            if j >= n_dates:
                continue
            ph = rate * (t[j] - t[i]) + rng.normal(0, 0.05, (H, W))
            ph[PATCH] += BIAS[k]
            pairs.append(
                InterferogramPair(
                    reference_date=dates[i],
                    secondary_date=dates[j],
                    unwrapped_phase=ph,
                    coherence=coh.copy(),
                    perpendicular_baseline_m=float(rng.normal(0, 50)),
                )
            )
    return pairs


def _closure_mask_for(pairs):
    return closure_mask(
        sequential_closure(
            {(p.reference_date, p.secondary_date): p for p in pairs}, order=2
        ),
        threshold=0.4,
    )


@pytest.mark.parametrize("method", ["invert", "invert_weighted"])
def test_inversion_without_mask_is_unchanged(method):
    pairs = _sbas_pairs()
    a = getattr(SBASTimeSeries(), method)(pairs, reference_pixel=(30, 5))
    b = getattr(SBASTimeSeries(), method)(pairs, reference_pixel=(30, 5), mask=None)
    assert np.array_equal(a.displacement, b.displacement, equal_nan=True)
    assert np.array_equal(a.velocity, b.velocity, equal_nan=True)
    assert "closure_mask" not in b.metadata


@pytest.mark.parametrize("method", ["invert", "invert_weighted"])
@pytest.mark.parametrize("as_array", [False, True])
def test_masked_pixels_are_nan_and_the_rest_identical(method, as_array):
    pairs = _sbas_pairs()
    cm = _closure_mask_for(pairs)
    assert not cm.mask[PATCH].any() and cm.mask.sum() == H * W - 100
    mask = cm.mask if as_array else cm
    plain = getattr(SBASTimeSeries(), method)(pairs, reference_pixel=(30, 5))
    masked = getattr(SBASTimeSeries(), method)(
        pairs, reference_pixel=(30, 5), mask=mask
    )
    ref_col = masked.dates.index(masked.reference_date)
    others = [i for i in range(len(masked.dates)) if i != ref_col]
    assert np.isnan(masked.displacement[others][:, ~cm.mask]).all()
    assert np.isnan(masked.velocity[~cm.mask]).all()
    assert np.array_equal(
        masked.displacement[:, cm.mask], plain.displacement[:, cm.mask], equal_nan=True
    )
    assert np.array_equal(
        masked.velocity[cm.mask], plain.velocity[cm.mask], equal_nan=True
    )
    info = masked.metadata["closure_mask"]
    assert info["n_masked"] == 100
    assert info["reference_check"]["status"] == "ok"
    if not as_array:
        assert info["threshold_rad"] == 0.4


@pytest.mark.parametrize("method", ["invert", "invert_weighted"])
def test_reference_pixel_in_the_mask_is_refused(method):
    pairs = _sbas_pairs()
    cm = _closure_mask_for(pairs)
    with pytest.raises(ValueError, match="dropped by the closure mask"):
        getattr(SBASTimeSeries(), method)(pairs, reference_pixel=(8, 8), mask=cm)
    with pytest.raises(ValueError, match="dropped by the mask"):
        getattr(SBASTimeSeries(), method)(pairs, reference_pixel=(8, 8), mask=cm.mask)


def test_reference_pixel_with_high_closure_warns():
    pairs = _sbas_pairs()
    cm = closure_mask(
        sequential_closure(
            {(p.reference_date, p.secondary_date): p for p in pairs}, order=2
        ),
        threshold=0.8,  # patch closure about 0.5 is kept, but above half of 0.8
    )
    assert cm.mask[8, 8]
    with pytest.warns(UserWarning, match="fairly high closure"):
        res = SBASTimeSeries().invert(pairs, reference_pixel=(8, 8), mask=cm)
    assert res.metadata["closure_mask"]["reference_check"]["status"] == "high"


def test_weighted_auto_reference_is_chosen_among_kept_pixels():
    pairs = _sbas_pairs()
    cm = _closure_mask_for(pairs)
    plain = SBASTimeSeries().invert_weighted(
        pairs
    )  # highest coherence: inside the patch
    masked = SBASTimeSeries().invert_weighted(pairs, mask=cm)
    pix = tuple(masked.metadata["closure_mask"]["reference_check"]["pixel"])
    assert cm.mask[pix]
    assert (
        np.isfinite(plain.velocity).any()
        and np.isfinite(masked.velocity[cm.mask]).all()
    )


def test_bad_masks_are_refused():
    pairs = _sbas_pairs()
    with pytest.raises(TypeError, match="boolean"):
        SBASTimeSeries().invert(pairs, mask=np.ones((H, W)))
    with pytest.raises(ValueError, match="mask shape"):
        SBASTimeSeries().invert(pairs, mask=np.ones((3, 3), dtype=bool))


# ---------------------------------------------------------------------------------------------------------------
# Real data (skipped unless the Mexico City grid cache is available)
# ---------------------------------------------------------------------------------------------------------------

_GRID_CACHE = os.environ.get("PYGEOFETCH_MEXICO_GRID_CACHE")


@pytest.mark.skipif(
    not _GRID_CACHE,
    reason="set PYGEOFETCH_MEXICO_GRID_CACHE to the Mexico City grid_cache folder",
)
def test_mexico_city_sequential_closure():
    folder = Path(_GRID_CACHE)
    stack = {}
    for f in sorted(folder.glob("S1_2026-*_120m.npz")):
        m = re.search(r"(\d{4}-\d\d-\d\d)_(\d{4}-\d\d-\d\d)_120m", f.name)
        z = np.load(f)
        stack[(m[1], m[2])] = {
            "phase": z["phase"],
            "phase_coherence": z["phase_coherence"],
        }
    assert len(stack) == 36
    # the stack is interleaved (dates 6 days apart, pairs of 12 and 24 days): order 2 chains follow the 12 day
    # pairs and close on the 24 day pair; there is no 36 day pair, so order 3 cannot close
    r = sequential_closure(stack, order=2)
    assert r.n_closures >= 15
    m = closure_mask(r)
    # a city: few pixels stand out; the mask must not throw away most of the scene
    assert m.n_judged > 1000
    assert m.fraction_flagged < 0.15
    r3 = sequential_closure(stack, order=3)
    assert r3.n_closures == 0 and any(
        "missing long pair" in c.skipped for c in r3.skipped
    )
