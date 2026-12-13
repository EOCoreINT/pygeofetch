"""Tests for the wrapped triplet-closure diagnostic (pygeofetch.insar.closure)."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pygeofetch.insar import (
    ClosureResult,
    find_triplets,
    stack_closure,
    triplet_closure,
)

SHAPE = (60, 80)
DATES = [f"2026-07-{d:02d}" for d in (1, 13, 25)] + [
    f"2026-08-{d:02d}" for d in (6, 18, 30)
]


def _wrap(x):
    return np.angle(np.exp(1j * x))


def _date_fields(rng, n=len(DATES)):
    """One smooth phase field per date (motion, atmosphere...): what real signal looks like."""
    yy, xx = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    return [
        rng.normal() * xx / 10
        + rng.normal() * yy / 15
        + rng.normal(scale=0.3, size=SHAPE).cumsum(1) / 10
        for _ in range(n)
    ]


def _pairs(max_step=3):
    return [
        (DATES[i], DATES[j])
        for i in range(len(DATES))
        for j in range(i + 1, min(i + 1 + max_step, len(DATES)))
    ]


def _stack(rng, noise=0.05, consistency=0.9, pair_error=None, date_error=None):
    fields = _date_fields(rng)
    if date_error is not None:
        fields = [f + e for f, e in zip(fields, date_error)]
    idx = {d: i for i, d in enumerate(DATES)}
    out = {}
    for a, b in _pairs():
        ph = fields[idx[b]] - fields[idx[a]] + rng.normal(scale=noise, size=SHAPE)
        if pair_error and (a, b) in pair_error:
            ph = ph + pair_error[(a, b)]
        out[(a, b)] = {
            "phase": _wrap(ph),
            "phase_coherence": np.full(SHAPE, consistency),
        }
    return out


def _burst_pattern(k=1, burst_rows=15):
    """A wrong ESD fold: k fringes per burst along track, ramps inside bursts and steps at the seams."""
    rows = np.arange(SHAPE[0])[:, None] * np.ones(SHAPE)
    return 2 * np.pi * k * (rows % burst_rows) / burst_rows


# ---- find_triplets ------------------------------------------------------------------------------------------------


def test_find_triplets_counts_and_order():
    pairs = [("a", "b"), ("b", "c"), ("a", "c"), ("c", "d"), ("b", "d")]
    assert find_triplets(pairs) == [("a", "b", "c"), ("b", "c", "d")]
    assert find_triplets(list(reversed(pairs))) == find_triplets(pairs)
    assert find_triplets(pairs + pairs) == find_triplets(pairs)


def test_find_triplets_never_reverses_a_pair():
    # a -> b -> c -> a closes only if (c, a) were turned into (a, c)
    assert find_triplets([("a", "b"), ("b", "c"), ("c", "a")]) == []


def test_find_triplets_on_a_stack():
    # 6 dates, each joined to the next 1-3: triplets (i, j, k) with j-i <= 3, k-j <= 3, k-i <= 3
    expected = sum(
        1
        for i in range(6)
        for j in range(i + 1, 6)
        for k in range(j + 1, 6)
        if k - i <= 3
    )
    assert len(find_triplets(_pairs())) == expected


# ---- the closure itself -------------------------------------------------------------------------------------------


def test_clean_stack_closes():
    r = stack_closure(_stack(np.random.default_rng(1)))
    assert r.n_triplets == len(find_triplets(_pairs()))
    assert r.median_abs_rad < 0.1  # three pairs of 0.05 rad noise


def test_error_shared_by_every_pair_of_a_date_cancels():
    # the limitation: a date-wide error that every pair carries as a difference is invisible to closure
    rng = np.random.default_rng(2)
    err = [np.zeros(SHAPE)] * 2 + [_burst_pattern(2)] + [np.zeros(SHAPE)] * 3
    r = stack_closure(_stack(rng, date_error=err))
    assert r.median_abs_rad < 0.1


def test_error_in_one_pair_is_found():
    bad = (DATES[1], DATES[3])
    r = stack_closure(
        _stack(np.random.default_rng(3), pair_error={bad: _burst_pattern(1)}),
        keep_maps="worst",
    )
    hit = [
        t
        for t in r.used
        if bad
        in (
            (t.dates[0], t.dates[1]),
            (t.dates[1], t.dates[2]),
            (t.dates[0], t.dates[2]),
        )
    ]
    clean = [t for t in r.used if t not in hit]
    assert hit and clean
    assert (
        min(t.median_abs_rad for t in hit) > 1.0
    )  # ramp of one fringe per burst: median |closure| ~ pi/2
    assert max(t.median_abs_rad for t in clean) < 0.15
    assert r.worst(1)[0] in hit
    (key,) = r.maps
    assert key == r.worst(1)[0].dates and r.maps[key].dtype == np.float32


def test_wrapping():
    ab = {"phase": np.full(SHAPE, np.pi - 0.05), "phase_coherence": np.ones(SHAPE)}
    bc = {"phase": np.full(SHAPE, np.pi - 0.05), "phase_coherence": np.ones(SHAPE)}
    ac = {"phase": np.full(SHAPE, -0.2), "phase_coherence": np.ones(SHAPE)}
    # (pi - 0.05) + (pi - 0.05) + 0.2 = 2 pi + 0.1 -> 0.1
    np.testing.assert_allclose(triplet_closure(ab, bc, ac), 0.1, atol=1e-12)


def test_masking_and_skipping():
    rng = np.random.default_rng(4)
    st = _stack(rng)
    low = (DATES[0], DATES[1])
    cons = np.full(SHAPE, 0.9)
    cons[:, : SHAPE[1] - 1] = (
        0.1  # one consistent column of 60 cells: fewer than min_cells
    )
    st[low] = {**st[low], "phase_coherence": cons}
    r = stack_closure(st)
    skipped = [
        t for t in r.skipped if t.dates[:2] == low or (t.dates[0], t.dates[2]) == low
    ]
    assert skipped and all(
        t.n_cells == SHAPE[0] and "consistent cells" in t.skipped for t in skipped
    )
    assert np.isnan(skipped[0].median_abs_rad)
    assert r.n_triplets + len(r.skipped) == len(find_triplets(_pairs()))


def test_nan_cells_are_not_counted():
    st = _stack(np.random.default_rng(5))
    for v in st.values():
        v["phase"] = v["phase"].copy()
        v["phase"][:30] = np.nan
    r = stack_closure(st)
    assert all(t.n_cells == 30 * SHAPE[1] for t in r.used)


def test_all_masked_and_no_triplet():
    st = _stack(np.random.default_rng(6), consistency=0.1)
    r = stack_closure(st)
    assert r.n_triplets == 0 and np.isnan(r.median_abs_rad) and len(r.skipped) > 0
    r2 = stack_closure({(DATES[0], DATES[1]): st[(DATES[0], DATES[1])]})
    assert r2.n_triplets == 0 and r2.warnings


def test_min_consistency_none_counts_every_finite_cell():
    r = stack_closure(
        _stack(np.random.default_rng(7), consistency=0.0), min_consistency=None
    )
    assert r.used and all(t.n_cells == SHAPE[0] * SHAPE[1] for t in r.used)


def test_common_mask_across_two_stacks():
    rng = np.random.default_rng(8)
    a, b = _stack(rng), _stack(rng)
    one = (DATES[2], DATES[3])
    cons = np.full(SHAPE, 0.9)
    cons[:, :40] = 0.0
    b[one] = {**b[one], "phase_coherence": cons}
    alone = stack_closure(a)
    common = stack_closure(a, mask_stacks=[a, b])
    t_alone = {t.dates: t.n_cells for t in alone.used}
    t_common = {t.dates: t.n_cells for t in common.used}
    touched = [d for d in t_common if one in ((d[0], d[1]), (d[1], d[2]), (d[0], d[2]))]
    assert touched and all(t_common[d] == SHAPE[0] * 40 < t_alone[d] for d in touched)


def test_result_exports():
    r = stack_closure(_stack(np.random.default_rng(9)))
    assert isinstance(r, ClosureResult)
    d = r.to_dict()
    assert d["n_triplets"] == r.n_triplets and d["settings"]["min_consistency"] == 0.3
    assert len(d["triplets"]) == len(r.triplets)
    pd = pytest.importorskip("pandas")
    df = r.to_dataframe()
    assert isinstance(df, pd.DataFrame) and len(df) == len(r.triplets)


# ---- inputs -------------------------------------------------------------------------------------------------------


def test_interferogram_result_like_input():
    rng = np.random.default_rng(10)
    st = {
        p: SimpleNamespace(
            interferogram=np.exp(1j * v["phase"]).astype(np.complex64),
            coherence=v["phase_coherence"],
        )
        for p, v in _stack(rng).items()
    }
    assert stack_closure(st).median_abs_rad < 0.1


def test_pairs_on_different_grids_are_refused():
    st = _stack(np.random.default_rng(11))
    first = (DATES[0], DATES[1])
    st[first] = {"phase": np.zeros((10, 10)), "phase_coherence": np.ones((10, 10))}
    with pytest.raises(ValueError, match="grid"):
        stack_closure(st)


def test_bad_keep_maps():
    with pytest.raises(ValueError):
        stack_closure({}, keep_maps="all")


# ---- the paper's rule: identical to the Mexico City notebook's closure() -------------------------------------------


def _notebook_closure(stack, mask_stacks=None, coh_min=0.3):
    """Verbatim logic of closure() in mexico_city_pygeofetch.ipynb (pygeofetch paper, experiment E5)."""

    def triplets(pairs):
        s = set(pairs)
        return [
            (a, b, c)
            for (a, b) in pairs
            for (b2, c) in pairs
            if b2 == b and (a, c) in s
        ]

    mask_stacks = mask_stacks or [stack]
    vals = []
    shared = set(stack)
    for m in mask_stacks:
        shared &= set(m)
    shape = next(iter(stack.values()))["phase"].shape
    for a, b, c in triplets(sorted(shared)):
        ok = np.ones(shape, bool)
        for m in mask_stacks:
            for p in ((a, b), (b, c), (a, c)):
                ok &= m[p]["phase_coherence"] > coh_min
        if ok.sum() <= 100:
            continue
        z = np.exp(
            1j
            * (stack[(a, b)]["phase"] + stack[(b, c)]["phase"] - stack[(a, c)]["phase"])
        )
        ok &= np.isfinite(z)
        if ok.sum() <= 100:
            continue
        vals.append(float(np.median(np.abs(np.angle(z[ok])))))
    return (float(np.median(vals)) if vals else np.nan), len(vals)


@pytest.mark.parametrize("seed", range(6))
def test_matches_the_notebook_rule(seed):
    rng = np.random.default_rng(100 + seed)
    st = _stack(
        rng,
        noise=0.4,
        pair_error={
            (DATES[seed % 3], DATES[seed % 3 + 2]): _burst_pattern(1 + seed % 2)
        },
    )
    for v in st.values():  # varied consistency and some gaps, like real grids
        v["phase_coherence"] = rng.uniform(0, 1, SHAPE)
        v["phase"] = np.where(rng.uniform(size=SHAPE) < 0.05, np.nan, v["phase"])
    other = _stack(rng)
    for v in other.values():
        v["phase_coherence"] = rng.uniform(0, 1, SHAPE)
    for masks in (None, [st, other]):
        med, n = _notebook_closure(st, masks)
        r = stack_closure(st, mask_stacks=masks)
        assert r.n_triplets == n
        np.testing.assert_allclose(r.median_abs_rad, med, rtol=0, atol=0)


# ---- real data: the Mexico City grids of the paper (skipped unless the data drive is connected) ---------------------

_GRID_CACHE = os.environ.get("PYGEOFETCH_MEXICO_GRID_CACHE")


@pytest.mark.skipif(
    not _GRID_CACHE,
    reason="set PYGEOFETCH_MEXICO_GRID_CACHE to the Mexico City grid_cache folder",
)
def test_mexico_city_reproduces_the_paper():
    import re

    folder = Path(_GRID_CACHE)

    def load(prefix):
        out = {}
        for f in sorted(folder.glob(f"{prefix}_2026-*_120m.npz")):
            m = re.search(r"(\d{4}-\d\d-\d\d)_(\d{4}-\d\d-\d\d)_120m", f.name)
            z = np.load(f)
            out[(m[1], m[2])] = {
                "phase": z["phase"],
                "phase_coherence": z["phase_coherence"],
            }
        return out

    pgf, hyp3 = load("S1"), load("HyP3")
    assert len(pgf) == len(hyp3) == 36
    # paper, experiment E5 (results/e5_hyp3_like_for_like.json): 0.12 and 0.13 rad over 17 triplets,
    # 0.12 and 0.12 on one common mask
    r_pgf, r_hyp3 = stack_closure(pgf), stack_closure(hyp3)
    assert r_pgf.n_triplets == r_hyp3.n_triplets == 17
    assert round(r_pgf.median_abs_rad, 2) == 0.12
    assert round(r_hyp3.median_abs_rad, 2) == 0.13
    both = [pgf, hyp3]
    assert round(stack_closure(pgf, mask_stacks=both).median_abs_rad, 2) == 0.12
    assert round(stack_closure(hyp3, mask_stacks=both).median_abs_rad, 2) == 0.12
    # before the crop-origin fix (interferograms of ifg_s1_part7): closure caught the half-pixel defect, 1.14 rad
    before = load("S1-ifg_s1_part7")
    if before:
        r_before = stack_closure(before)
        assert r_before.n_triplets == 17
        assert round(r_before.median_abs_rad, 2) == 1.14
