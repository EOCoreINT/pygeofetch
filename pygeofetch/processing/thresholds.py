"""
Automatic thresholds for two-class images (water / not water, change / no
change), pure numpy.

* :func:`otsu`: maximises the between-class variance of the histogram
  (Otsu 1979).
* :func:`kittler_illingworth`: minimum-error threshold for two Gaussian
  classes (Kittler & Illingworth 1986), the usual choice for SAR backscatter
  in dB, whose classes are close to Gaussian and of unequal spread.
* :func:`split_based`: thresholds computed only where the image is clearly
  bimodal (after Martinis et al. 2009 and Chini et al. 2017). The image is cut
  into tiles; a two-Gaussian mixture is fitted to each (EM), and a tile is
  kept when the components are well separated, Ashman's D above
  ``min_ashman_d`` (2: separated), and each holds at least ``min_fraction``
  of the tile. (D must come from fitted components: splitting a single
  Gaussian at a threshold always gives D of about 2.7.) The pixels of the
  kept tiles are pooled and thresholded. This works when water is a few
  percent of a scene, where a global histogram has no second mode.

  The pooled tiles hold the two classes in similar amounts, so their
  threshold suits balanced classes; applied to a scene that is mostly land
  it flags too much of land's dark tail. With ``prior="scene"`` (default)
  the threshold is moved to where the two fitted classes are equally likely
  given the scene's own water fraction (estimated from the classification,
  iterated). On speckled 4-look scenes with 0.5-15 % water this cut the
  misclassified fraction from about 2 % to 0.6-1.4 %.

Backscatter thresholds are found in dB. No method falls back to a fixed
value: when no bimodal tile exists :func:`split_based` raises
:class:`NotBimodalError`, and the caller decides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

METHODS = ("otsu", "ki", "split", "otsu_kstd")


class NotBimodalError(ValueError):
    """The values do not hold two separable classes."""


@dataclass
class ThresholdResult:
    threshold: float
    method: str
    n_samples: int
    diagnostics: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "threshold": self.threshold,
            "method": self.method,
            "n_samples": self.n_samples,
            **self.diagnostics,
        }


def _clean(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size < 16:
        raise NotBimodalError(f"only {v.size} finite values")
    return v


def _histogram(v, bins, value_range):
    lo, hi = value_range if value_range else (float(v.min()), float(v.max()))
    if not hi > lo:
        raise NotBimodalError("all values are equal")
    counts, edges = np.histogram(v, bins=bins, range=(lo, hi))
    centres = 0.5 * (edges[:-1] + edges[1:])
    return counts.astype(np.float64), centres, edges


def _plateau_centre(score, best_is_max: bool) -> int:
    """Index of the best score; if it is tied over a run of bins (an empty
    histogram gap between well separated classes), the middle of that run."""
    k = int(np.argmax(score) if best_is_max else np.argmin(score))
    best = score[k]
    tie = np.abs(score - best) <= 1e-9 * max(abs(best), 1.0)
    lo = hi = k
    while lo > 0 and tie[lo - 1]:
        lo -= 1
    while hi < score.size - 1 and tie[hi + 1]:
        hi += 1
    return (lo + hi) // 2


def otsu(values, bins: int = 256, value_range: Optional[tuple] = None) -> float:
    """Otsu threshold: the bin edge maximising the between-class variance."""
    v = _clean(values)
    h, c, edges = _histogram(v, bins, value_range)
    p = h / h.sum()
    w0 = np.cumsum(p)
    m = np.cumsum(p * c)
    mt = m[-1]
    w1 = 1.0 - w0
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 - m) ** 2 / (w0 * w1)
    between[~np.isfinite(between)] = -1
    k = _plateau_centre(between[:-1], best_is_max=True)
    return float(edges[k + 1])  # class 0: values below this edge


def kittler_illingworth(
    values,
    bins: int = 256,
    value_range: Optional[tuple] = None,
    min_fraction: float = 0.01,
) -> float:
    """
    Minimum-error threshold (Kittler & Illingworth 1986): minimises
    ``J(t) = 1 + 2 [P1 ln s1 + P2 ln s2] - 2 [P1 ln P1 + P2 ln P2]`` over the
    histogram, both classes holding at least ``min_fraction`` of the values
    (J tends to spurious minima at the ends otherwise).
    """
    v = _clean(values)
    h, c, edges = _histogram(v, bins, value_range)
    n = h.sum()
    p1 = np.cumsum(h) / n
    s1 = np.cumsum(h * c)
    q1 = np.cumsum(h * c * c)
    p2 = 1.0 - p1
    tot, totq = s1[-1], q1[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mu1 = s1 / (p1 * n)
        mu2 = (tot - s1) / (p2 * n)
        var1 = q1 / (p1 * n) - mu1**2
        var2 = (totq - q1) / (p2 * n) - mu2**2
        bw2 = (c[1] - c[0]) ** 2 / 12.0  # floor: one bin's quantisation variance
        var1, var2 = np.maximum(var1, bw2), np.maximum(var2, bw2)
        J = (
            1
            + (p1 * np.log(var1) + p2 * np.log(var2))
            - 2 * (p1 * np.log(p1) + p2 * np.log(p2))
        )
    ok = (p1 >= min_fraction) & (p2 >= min_fraction) & np.isfinite(J)
    ok[-1] = False
    if not ok.any():
        raise NotBimodalError("no split leaves both classes populated")
    J[~ok] = np.inf
    return float(edges[_plateau_centre(J, best_is_max=False) + 1])


def gaussian_mixture(
    values, iterations: int = 100, tol: float = 1e-7, bins: int = 256
) -> dict:
    """
    Two-component Gaussian mixture by EM on the values' histogram (``bins``
    bins: cost independent of the number of values), started from the Otsu
    split. Returns weight, mean and std of the low and high components and
    Ashman's D between them.
    """
    v = _clean(values)
    n, centres, edges = _histogram(v, bins, None)
    x = centres
    bw2 = (edges[1] - edges[0]) ** 2 / 12.0
    t = otsu(v, bins=64)
    lo = x < t
    if n[lo].sum() < 2 or n[~lo].sum() < 2:
        raise NotBimodalError("Otsu split leaves an empty class")

    def moments(wt):
        s = wt.sum() + 1e-300
        m = (wt * x).sum() / s
        return s, m, np.sqrt((wt * (x - m) ** 2).sum() / s + bw2)

    s0, m0, d0 = moments(n * lo)
    s1, m1, d1 = moments(n * ~lo)
    w = np.array([s0, s1]) / n.sum()
    mu, sd = np.array([m0, m1]), np.array([d0, d1])
    prev = -np.inf
    for _ in range(iterations):
        dens = w / sd * np.exp(-0.5 * ((x[:, None] - mu) / sd) ** 2)
        tot = dens.sum(axis=1) + 1e-300
        ll = float((n * np.log(tot)).sum())
        g = n[:, None] * dens / tot[:, None]
        for k in (0, 1):
            nk, mu[k], sd[k] = moments(g[:, k])
            w[k] = nk
        w = w / w.sum()
        if abs(ll - prev) < tol * abs(ll):
            break
        prev = ll
    i, j = np.argsort(mu)
    d = float(np.sqrt(2.0) * abs(mu[j] - mu[i]) / np.sqrt(sd[i] ** 2 + sd[j] ** 2))
    return {
        "weight_low": float(w[i]),
        "mean_low": float(mu[i]),
        "std_low": float(sd[i]),
        "weight_high": float(w[j]),
        "mean_high": float(mu[j]),
        "std_high": float(sd[j]),
        "ashman_d": d,
    }


def class_statistics(values, threshold: float) -> dict:
    """Means, spreads and proportions of the two classes split at
    ``threshold``, and Ashman's D between them (descriptive only: a hard split
    of one Gaussian already gives D of about 2.7; see :func:`gaussian_mixture`)."""
    v = _clean(values)
    a, b = v[v < threshold], v[v >= threshold]
    if a.size < 2 or b.size < 2:
        return {"ashman_d": 0.0, "fraction_low": a.size / v.size}
    m1, m2, s1, s2 = a.mean(), b.mean(), a.std(), b.std()
    d = float(np.sqrt(2.0) * abs(m2 - m1) / np.sqrt(s1**2 + s2**2 + 1e-30))
    return {
        "ashman_d": d,
        "mean_low": float(m1),
        "mean_high": float(m2),
        "std_low": float(s1),
        "std_high": float(s2),
        "fraction_low": float(a.size / v.size),
    }


def _apply(method, v, bins):
    if method == "otsu":
        return otsu(v, bins)
    if method == "ki":
        return kittler_illingworth(v, bins)
    raise ValueError(f"method must be one of {METHODS}, got {method!r}")


def otsu_kstd(values, k: float = 1.0, *, spread: str = "low", bins: int = 256) -> float:
    """
    Otsu's threshold moved down by ``k`` standard deviations:
    ``T = T_otsu - k * sigma``.

    In rural scenes with little water Otsu's split lands too high and
    over-calls water; lowering it by a multiple of the spread is a common
    correction (e.g. Falaras et al. 2025, Remote Sensing 17:1750). Which
    spread is meant varies between papers, so it is a choice here:

    * ``spread="low"`` (default): std of the values below ``T_otsu`` (the
      water class);
    * ``spread="image"``: std of all values.

    Record the choice with the result.
    """
    v = _clean(values)
    t = otsu(v, bins=bins)
    if spread == "low":
        low = v[v < t]
        sigma = float(low.std()) if low.size > 1 else 0.0
    elif spread == "image":
        sigma = float(v.std())
    else:
        raise ValueError("spread must be 'low' or 'image'")
    return float(t - k * sigma)


def bimodality(values, bins: int = 256) -> dict:
    """
    Is a global threshold admissible? Diagnostics of a two-class histogram:

    * ``ashman_d`` of a fitted two-Gaussian mixture (> 2: clearly separated);
    * ``minor_weight``: weight of the smaller component (a class of a few
      per cent is swamped and a global threshold is unreliable);
    * ``bimodality_coefficient`` (Sarle): > 5/9 ≈ 0.555 suggests bimodality;
    * ``admissible``: Ashman's D > 2 and minor weight ≥ 0.1.
    """
    from math import isfinite

    v = _clean(values)
    n = v.size
    if n < 4:
        raise ValueError("need at least 4 values")
    mix = gaussian_mixture(v, bins=bins)
    m, sd = v.mean(), v.std()
    skew = float(((v - m) ** 3).mean() / sd**3) if sd > 0 else 0.0
    kurt = float(((v - m) ** 4).mean() / sd**4 - 3) if sd > 0 else 0.0
    bc = (skew**2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
    minor = float(min(mix["weight_low"], 1 - mix["weight_low"]))
    d = float(mix["ashman_d"])
    return {
        "ashman_d": d,
        "minor_weight": minor,
        "bimodality_coefficient": float(bc),
        "admissible": bool(isfinite(d) and d > 2 and minor >= 0.1),
        "mixture": mix,
    }


def threshold(
    values,
    method: str = "ki",
    bins: int = 256,
    *,
    k: float = 1.0,
    spread: str = "low",
    **split_kw,
) -> ThresholdResult:
    """Threshold of an array (NaN ignored) by ``"otsu"``, ``"ki"``,
    ``"otsu_kstd"`` (``k``, ``spread``) or ``"split"``."""
    if method == "split":
        return split_based(values, bins=bins, **split_kw)
    v = _clean(values)
    if method == "otsu_kstd":
        t = otsu_kstd(v, k, spread=spread, bins=bins)
        stats = dict(class_statistics(v, t), k=k, spread=spread)
        return ThresholdResult(t, method, int(v.size), stats)
    t = _apply(method, v, bins)
    return ThresholdResult(t, method, int(v.size), class_statistics(v, t))


def bayes_threshold(mixture: dict, prior_low: float) -> float:
    """Value between the two Gaussian components' means where they are
    equally likely, the low component having prior ``prior_low``."""
    m1, s1 = mixture["mean_low"], mixture["std_low"]
    m2, s2 = mixture["mean_high"], mixture["std_high"]
    x = np.linspace(m1, m2, 4001)
    d = (
        np.log(prior_low / s1)
        - 0.5 * ((x - m1) / s1) ** 2
        - np.log((1 - prior_low) / s2)
        + 0.5 * ((x - m2) / s2) ** 2
    )
    cross = np.nonzero(np.diff(np.sign(d)) != 0)[0]
    return float(x[cross[0]] if cross.size else x[np.argmin(np.abs(d))])


def split_based(
    image,
    valid=None,
    *,
    tile: int = 100,
    method: str = "ki",
    prior: str = "scene",
    min_valid: float = 0.9,
    min_ashman_d: float = 2.0,
    min_fraction: float = 0.1,
    max_tiles: int = 20,
    bins: int = 256,
) -> ThresholdResult:
    """
    Threshold from the clearly bimodal tiles of a 2-D image.

    Args:
        image:      2-D array (NaN = no data).
        valid:      Optional mask of usable pixels.
        tile:       Tile size in pixels (tiles overlap by half).
        method:     Threshold for the pooled pixels: ``"ki"`` or ``"otsu"``.
        prior:      ``"scene"`` (default): move the threshold to the scene's
                    own class proportions (see module); ``"balanced"``: the
                    pooled tiles' threshold as is.
        min_valid:  Fraction of a tile that must be usable.
        min_ashman_d, min_fraction: Bimodality test of a tile (see module).
        max_tiles:  Keep the best tiles (largest Ashman's D), at most this many.

    Raises:
        NotBimodalError: no tile passes the test.
    """
    if prior not in ("scene", "balanced"):
        raise ValueError(f"prior must be 'scene' or 'balanced', got {prior!r}")
    img = np.asarray(image, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("split_based needs a 2-D image")
    ok = (
        np.isfinite(img)
        if valid is None
        else (np.asarray(valid, bool) & np.isfinite(img))
    )
    candidates = []
    h, w = img.shape
    step = max(tile // 2, 1)  # half-overlapping, so some tile straddles every edge
    rows = range(0, h - tile + 1, step)
    cols = range(0, w - tile + 1, step)
    for r in rows:
        for c in cols:
            m = ok[r : r + tile, c : c + tile]
            if m.mean() < min_valid:
                continue
            v = img[r : r + tile, c : c + tile][m]
            try:
                st = gaussian_mixture(v, bins=64)
            except NotBimodalError:
                continue
            f = st["weight_low"]
            if st["ashman_d"] >= min_ashman_d and min_fraction <= f <= 1 - min_fraction:
                candidates.append((st["ashman_d"], r, c))
    n_tiles = len(rows) * len(cols)
    if not candidates:
        raise NotBimodalError(
            f"none of {n_tiles} tiles of {tile} px is bimodal (Ashman's D >= {min_ashman_d}, "
            f"both classes >= {min_fraction:.0%}); the scene may hold no water, or the tile "
            "size may not suit it"
        )
    candidates.sort(reverse=True)
    chosen = candidates[:max_tiles]
    pooled = np.concatenate(
        [
            img[r : r + tile, c : c + tile][ok[r : r + tile, c : c + tile]]
            for _, r, c in chosen
        ]
    )
    t = t_pooled = _apply(method, pooled, bins)
    mix = gaussian_mixture(pooled)
    scene_vals = img[ok]
    fraction = None
    if prior == "scene":
        for _ in range(20):
            fraction = float(np.clip((scene_vals < t).mean(), 1e-4, 1 - 1e-4))
            t_new = bayes_threshold(mix, fraction)
            if abs(t_new - t) < 1e-3:
                t = t_new
                break
            t = t_new
    diag = class_statistics(pooled, t)
    diag.update(
        ashman_d_mixture=mix["ashman_d"],
        pooled_threshold=t_pooled,
        prior=prior,
        scene_fraction_low=fraction,
    )
    diag.update(
        tiles_bimodal=len(candidates),
        tiles_used=len(chosen),
        tiles_total=n_tiles,
        tile_px=tile,
        pooled_method=method,
        tiles=[[int(r), int(c), round(float(d), 3)] for d, r, c in chosen],
    )
    return ThresholdResult(t, "split", int(pooled.size), diag)
