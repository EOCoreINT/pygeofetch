"""
Wrapped triplet phase closure: a check of how consistent a stack of interferograms is with itself.

For three dates a < b < c with the pairs (a, b), (b, c) and (a, c), every signal that belongs to a date (motion,
topography, orbit, atmosphere) cancels in

    closure = W(psi_ab + psi_bc - psi_ac)

where ``W`` wraps to (-pi, pi]. What is left is what is *not* consistent from date to date: decorrelation noise,
the small bias of multilooking and filtering (soil moisture, vegetation), and processing errors that differ from
pair to pair. In Sentinel-1 TOPS stacks those include misregistration that enhanced spectral diversity (ESD)
folds differently in each pair, which leaves phase ramps inside bursts and steps at burst seams. Such errors can
leave every interferogram plausible to the eye and its coherence almost unchanged; closure exposes them.

This is the *wrapped* closure, formed before unwrapping, and a diagnostic: it measures and reports, it changes
nothing. The *unwrapped* closure correction in :mod:`pygeofetch.insar.timeseries` is a different tool: it finds
and removes 2*pi unwrapping jumps and cannot see misregistration.

What closure cannot see: an error that is the same for one date in every pair (a wrong orbit for one date, a
date-wide shift that every pair carries as a simple difference) cancels like real signal. Compare with an
independent reference for those.

The default rule is the one of the pygeofetch paper's comparison with ASF HyP3 (experiment E5): interferograms
averaged onto one :class:`~pygeofetch.insar.MapGrid`, a cell counted where the phase consistency exceeds 0.3 in
all three pairs, triplets with 100 or fewer such cells skipped, the median of ``|closure|`` per triplet and the
median of those over the stack.

Example::

    from pygeofetch.insar import MapGrid, interferogram_pixels, stack_closure

    grid = MapGrid(bbox, 120.0)
    stack = {(d1, d2): grid.bin(interferogram_pixels(folder, "dem.tif"), sign=-1)
             for (d1, d2), folder in pairs.items()}
    result = stack_closure(stack, keep_maps="worst")
    print(result.median_abs_rad, result.n_triplets)
    print(result.to_dataframe().sort_values("median_abs_rad").tail())

Pairs are keyed ``(reference_date, secondary_date)`` as they were formed (earlier date first); the phase of a pair
is not reversed to fit a triplet.

Per pixel: sequential closure and the closure mask
--------------------------------------------------
:func:`stack_closure` gives one number for the stack, to catch processing errors. Soil moisture, crops and
vegetation leave a different mark: a small, steady closure in some pixels, because the multilooked phase of a short
pair carries a bias that the long pair does not share ("non-conservative" phase). Left in, it becomes false motion
in the time series. Three tools deal with it:

* :func:`sequential_closure` forms the closure of order ``n``, ``n`` consecutive short pairs against the one long
  pair spanning them, for every start date, and keeps per pixel running sums of it (order 2 is the sequential
  triplet; the bias grows with the order).
* :func:`closure_mask` turns one per pixel statistic of those closures into a keep/drop mask. The default statistic,
  ``mean_angle`` (the angle of the mean unit phasor), keeps the steady part and lets random noise cancel, so noisy
  but unbiased pixels are not flagged; the coherence threshold handles noise.
* :func:`check_reference` tells whether a reference pixel is itself biased: whatever happens there is copied,
  with the sign reversed, to every pixel. :meth:`SBASTimeSeries.invert` and ``invert_weighted`` take the mask
  (``mask=``) and run this check.

Example::

    seq = sequential_closure(stack, order=3)
    cm = closure_mask(seq)                      # automatic threshold, reported in cm.summary()
    ts = SBASTimeSeries().invert(pairs, mask=cm, reference_pixel=(r, c))

The mask removes biased pixels; it does not correct them. Estimating and removing the bias itself (Zheng et al.,
2022) needs long pairs that are close to bias free and is not done here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    Hashable,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np

logger = logging.getLogger("pygeofetch.insar.closure")

__all__ = [
    "find_triplets",
    "triplet_closure",
    "stack_closure",
    "ClosureResult",
    "TripletClosure",
    "sequential_closure",
    "SequentialClosure",
    "SequentialClosureResult",
    "closure_mask",
    "ClosureMask",
    "check_reference",
    "ReferenceCheck",
    "CLOSURE_STATISTICS",
]

Pair = Tuple[Hashable, Hashable]
Triplet = Tuple[Hashable, Hashable, Hashable]

DEFAULT_MIN_CONSISTENCY = 0.3
DEFAULT_MIN_CELLS = 100
_FEW_TRIPLETS = 3


def find_triplets(pairs: Iterable[Pair]) -> List[Triplet]:
    """Every date triplet ``(a, b, c)`` whose three pairs ``(a, b)``, ``(b, c)`` and ``(a, c)`` are all present.

    Pairs are used as given (``(reference, secondary)``); a pair is never reversed. The result is sorted and has no
    duplicates, whatever the order of ``pairs``.
    """
    present = {tuple(p) for p in pairs}
    by_first: Dict[Hashable, List[Hashable]] = {}
    for a, b in present:
        by_first.setdefault(a, []).append(b)
    found = set()
    for a, b in present:
        for c in by_first.get(b, ()):
            if (a, c) in present:
                found.add((a, b, c))
    return sorted(found)


def _phase_and_consistency(entry: Any) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Wrapped phase (radians) and a 0-1 consistency of one pair.

    Accepts the dict of :meth:`MapGrid.bin` (``phase`` and ``phase_coherence``), any mapping or object with
    ``phase`` (and ``phase_coherence`` or ``coherence``), an object with a complex ``interferogram`` and a
    ``coherence`` such as :class:`~pygeofetch.insar.InterferogramResult`, or one with an ``unwrapped_phase`` such
    as :class:`~pygeofetch.insar.timeseries.InterferogramPair` (wrapped back to (-pi, pi]).
    """

    def get(name: str) -> Any:
        if isinstance(entry, Mapping):
            return entry.get(name)
        return getattr(entry, name, None)

    phase = get("phase")
    if phase is None:
        ifg = get("interferogram")
        unw = get("unwrapped_phase")
        if ifg is not None:
            phase = np.angle(np.asarray(ifg))
        elif unw is not None:
            # unwrapping adds whole turns of 2*pi only, so wrapping back gives the wrapped phase again
            with np.errstate(invalid="ignore"):
                phase = np.angle(np.exp(1j * np.asarray(unw, dtype=np.float64)))
        else:
            raise TypeError(
                "a pair needs 'phase' (radians), a complex 'interferogram' or an 'unwrapped_phase'; got "
                f"{type(entry).__name__}"
            )
    consistency = get("phase_coherence")
    if consistency is None:
        consistency = get("coherence")
    return (
        np.asarray(phase, dtype=np.float64),
        None if consistency is None else np.asarray(consistency, dtype=np.float64),
    )


def triplet_closure(
    ab: Any,
    bc: Any,
    ac: Any,
    *,
    min_consistency: Optional[float] = DEFAULT_MIN_CONSISTENCY,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Closure map ``W(psi_ab + psi_bc - psi_ac)`` of one triplet, in radians, NaN where not counted.

    Args:
        ab, bc, ac: the three pairs, each as accepted by :func:`stack_closure` (a :meth:`MapGrid.bin` dict, an
            object with ``phase``, or an :class:`~pygeofetch.insar.InterferogramResult`). All three must be on one
            grid: pairs in their own radar geometry are not, so put them on one :class:`MapGrid` first.
        min_consistency: a cell is counted where the consistency (``phase_coherence``, else ``coherence``)
            exceeds this in all three pairs. ``None`` counts every finite cell.
        mask: optional boolean array; cells where it is False are not counted.

    Returns:
        float array of the pairs' shape.
    """
    parts = [_phase_and_consistency(p) for p in (ab, bc, ac)]
    shapes = {p[0].shape for p in parts}
    if len(shapes) != 1:
        raise ValueError(
            f"the three pairs are on different grids {sorted(shapes)}; closure compares cell by cell, so put them "
            "on one grid first (MapGrid.bin)"
        )
    ok = np.ones(parts[0][0].shape, dtype=bool)
    if mask is not None:
        if np.shape(mask) != ok.shape:
            raise ValueError(
                f"mask shape {np.shape(mask)} does not match the pairs {ok.shape}"
            )
        ok &= np.asarray(mask, dtype=bool)
    if min_consistency is not None:
        for _, cons in parts:
            if cons is None:
                raise ValueError(
                    "min_consistency is set but a pair has no phase_coherence or coherence"
                )
            ok &= cons > min_consistency
    with np.errstate(invalid="ignore"):
        z = np.exp(1j * (parts[0][0] + parts[1][0] - parts[2][0]))
    ok &= np.isfinite(z)
    return np.where(ok, np.angle(z), np.nan)


@dataclass
class TripletClosure:
    """Closure of one triplet: ``median_abs_rad`` is the median of ``|closure|`` over ``n_cells`` counted cells,
    NaN with a ``skipped`` reason when the triplet was not scored."""

    dates: Triplet
    median_abs_rad: float
    n_cells: int
    skipped: Optional[str] = None

    @property
    def used(self) -> bool:
        return self.skipped is None


@dataclass
class ClosureResult:
    """Closure of a stack: per triplet scores, the stack median and the settings that produced them."""

    triplets: List[TripletClosure]
    settings: Dict[str, Any]
    maps: Dict[Triplet, np.ndarray] = field(default_factory=dict, repr=False)
    warnings: List[str] = field(default_factory=list)

    @property
    def used(self) -> List[TripletClosure]:
        return [t for t in self.triplets if t.used]

    @property
    def skipped(self) -> List[TripletClosure]:
        return [t for t in self.triplets if not t.used]

    @property
    def n_triplets(self) -> int:
        """Number of triplets scored (skipped ones are not counted)."""
        return len(self.used)

    @property
    def median_abs_rad(self) -> float:
        """Median over the scored triplets of their median ``|closure|``; NaN if none was scored."""
        vals = [t.median_abs_rad for t in self.used]
        return float(np.median(vals)) if vals else float("nan")

    def worst(self, n: int = 1) -> List[TripletClosure]:
        """The ``n`` scored triplets with the largest median ``|closure|``, worst first."""
        return sorted(self.used, key=lambda t: t.median_abs_rad, reverse=True)[:n]

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready summary (no maps), e.g. for a provenance or results file."""
        return {
            "median_abs_rad": self.median_abs_rad,
            "n_triplets": self.n_triplets,
            "n_skipped": len(self.skipped),
            "settings": dict(self.settings),
            "warnings": list(self.warnings),
            "triplets": [
                {
                    "dates": [str(d) for d in t.dates],
                    "median_abs_rad": t.median_abs_rad,
                    "n_cells": t.n_cells,
                    "skipped": t.skipped,
                }
                for t in self.triplets
            ],
        }

    def to_dataframe(self):
        """One row per triplet (needs pandas)."""
        import pandas as pd

        return pd.DataFrame(
            [
                {
                    "date_a": t.dates[0],
                    "date_b": t.dates[1],
                    "date_c": t.dates[2],
                    "median_abs_rad": t.median_abs_rad,
                    "n_cells": t.n_cells,
                    "skipped": t.skipped,
                }
                for t in self.triplets
            ],
            columns=[
                "date_a",
                "date_b",
                "date_c",
                "median_abs_rad",
                "n_cells",
                "skipped",
            ],
        )


def stack_closure(
    stack: Mapping[Pair, Any],
    *,
    mask_stacks: Optional[Sequence[Mapping[Pair, Any]]] = None,
    min_consistency: Optional[float] = DEFAULT_MIN_CONSISTENCY,
    min_cells: int = DEFAULT_MIN_CELLS,
    keep_maps: Union[bool, str] = False,
) -> ClosureResult:
    """Wrapped triplet closure of a stack of interferograms on one grid.

    Args:
        stack: ``{(reference_date, secondary_date): pair}``, each pair a :meth:`MapGrid.bin` dict (``phase``,
            ``phase_coherence``), an object with ``phase``, or an :class:`~pygeofetch.insar.InterferogramResult`;
            all on one grid.
        mask_stacks: stacks whose consistency must exceed ``min_consistency`` in all three pairs for a cell to
            count, and whose pair sets limit the triplets. Default ``[stack]``. To compare two processors on one
            mask, pass both, e.g. ``stack_closure(hyp3, mask_stacks=[pgf, hyp3])``; ``stack`` is not added
            automatically.
        min_consistency: per-pair consistency a cell must exceed (default 0.3). ``None`` counts every finite cell.
        min_cells: a triplet is scored only with more than this many counted cells (default 100).
        keep_maps: ``False`` (default, least memory), ``"worst"`` (the map of the worst triplet) or ``True``
            (every scored triplet), as float32 in :attr:`ClosureResult.maps`.

    Returns:
        :class:`ClosureResult`.
    """
    if keep_maps not in (False, True, "worst"):
        raise ValueError("keep_maps must be False, True or 'worst'")
    masks = list(mask_stacks) if mask_stacks is not None else [stack]
    shared = set(stack)
    for m in masks:
        shared &= set(m)
    triplets = find_triplets(shared)

    settings = {
        "rule": "wrapped triplet closure, median |W(psi_ab + psi_bc - psi_ac)|",
        "min_consistency": min_consistency,
        "min_cells": int(min_cells),
        "mask_stacks": len(masks),
        "pairs": len(stack),
        "pairs_shared": len(shared),
    }
    out = ClosureResult(triplets=[], settings=settings)
    worst_val, worst_key, worst_map = -np.inf, None, None

    for t in triplets:
        a, b, c = t
        mask = None
        if min_consistency is not None:
            mask = np.ones(_phase_and_consistency(stack[(a, b)])[0].shape, dtype=bool)
            for m in masks:
                for p in ((a, b), (b, c), (a, c)):
                    cons = _phase_and_consistency(m[p])[1]
                    if cons is None:
                        raise ValueError(
                            f"pair {p} has no phase_coherence or coherence to mask with"
                        )
                    if cons.shape != mask.shape:
                        raise ValueError(
                            f"pair {p} of a mask stack is on another grid {cons.shape} than the stack "
                            f"{mask.shape}; put all stacks on one MapGrid"
                        )
                    mask &= cons > min_consistency
            if int(mask.sum()) <= min_cells:
                out.triplets.append(
                    TripletClosure(
                        t,
                        float("nan"),
                        int(mask.sum()),
                        f"{int(mask.sum())} consistent cells",
                    )
                )
                continue
        cmap = triplet_closure(
            stack[(a, b)], stack[(b, c)], stack[(a, c)], min_consistency=None, mask=mask
        )
        n = int(np.isfinite(cmap).sum())
        if n <= min_cells:
            out.triplets.append(TripletClosure(t, float("nan"), n, f"{n} finite cells"))
            continue
        med = float(np.median(np.abs(cmap[np.isfinite(cmap)])))
        out.triplets.append(TripletClosure(t, med, n))
        if keep_maps is True:
            out.maps[t] = cmap.astype(np.float32)
        elif keep_maps == "worst" and med > worst_val:
            worst_val, worst_key, worst_map = med, t, cmap.astype(np.float32)

    if worst_key is not None and worst_map is not None:
        out.maps[worst_key] = worst_map
    if not triplets:
        out.warnings.append(
            "no triplet: the pairs do not close (each date needs pairs to two others)"
        )
    elif out.n_triplets < _FEW_TRIPLETS:
        out.warnings.append(
            f"only {out.n_triplets} triplet(s) scored: the median says little"
        )
    for w in out.warnings:
        logger.warning("closure: %s", w)
    logger.info(
        "closure: median |closure| %.3f rad over %d triplet(s), %d skipped",
        out.median_abs_rad,
        out.n_triplets,
        len(out.skipped),
    )
    return out


# ---------------------------------------------------------------------------------------------------------------
# Per pixel: sequential closure, closure mask, reference check
# ---------------------------------------------------------------------------------------------------------------

CLOSURE_STATISTICS = ("mean_angle", "mean_abs", "rms")
DEFAULT_MIN_CLOSURES = 3
DEFAULT_N_SIGMA = 3.0
_MAD_TO_SIGMA = 1.4826


@dataclass
class SequentialClosure:
    """One sequential closure: its dates (start, ..., end), the cells counted, and why it was skipped if it was."""

    dates: Tuple[Hashable, ...]
    n_cells: int
    skipped: Optional[str] = None

    @property
    def used(self) -> bool:
        return self.skipped is None


@dataclass
class SequentialClosureResult:
    """Sequential closures of one order, summed per pixel.

    The running sums give three statistics per pixel (:meth:`statistic`), each NaN where no closure was counted:

    * ``mean_angle``: ``|angle(mean(exp(j C)))|``, the steady part; random noise cancels in the mean.
    * ``mean_abs``: ``mean(|C|)``, bias and noise together.
    * ``rms``: ``sqrt(mean(C**2))``, bias and noise, large values weighted more.

    ``count_map`` is the number of closures counted at each pixel.
    """

    order: int
    dates: List[Hashable]
    closures: List[SequentialClosure]
    count_map: np.ndarray
    settings: Dict[str, Any]
    sum_cos: np.ndarray = field(repr=False)
    sum_sin: np.ndarray = field(repr=False)
    sum_abs: np.ndarray = field(repr=False)
    sum_sq: np.ndarray = field(repr=False)
    maps: Dict[Tuple[Hashable, ...], np.ndarray] = field(
        default_factory=dict, repr=False
    )
    warnings: List[str] = field(default_factory=list)

    @property
    def used(self) -> List[SequentialClosure]:
        return [c for c in self.closures if c.used]

    @property
    def skipped(self) -> List[SequentialClosure]:
        return [c for c in self.closures if not c.used]

    @property
    def n_closures(self) -> int:
        """Number of closures counted (skipped ones are not)."""
        return len(self.used)

    @property
    def shape(self) -> Tuple[int, ...]:
        return tuple(self.count_map.shape)

    def statistic(self, name: str = "mean_angle") -> np.ndarray:
        """Per pixel statistic of the closures, in radians, NaN where none was counted; see the class docstring.

        Args:
            name: Name of the statistic, one of ``CLOSURE_STATISTICS``.
        """
        if name not in CLOSURE_STATISTICS:
            raise ValueError(
                f"statistic must be one of {CLOSURE_STATISTICS}, got {name!r}"
            )
        n = self.count_map
        out = np.full(n.shape, np.nan, dtype=np.float64)
        has = n > 0
        if name == "mean_angle":
            out[has] = np.abs(np.arctan2(self.sum_sin[has], self.sum_cos[has]))
        elif name == "mean_abs":
            out[has] = self.sum_abs[has] / n[has]
        else:
            out[has] = np.sqrt(self.sum_sq[has] / n[has])
        return out

    @property
    def mean_angle(self) -> np.ndarray:
        return self.statistic("mean_angle")

    @property
    def mean_abs(self) -> np.ndarray:
        return self.statistic("mean_abs")

    @property
    def rms(self) -> np.ndarray:
        return self.statistic("rms")

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready summary (no maps)."""
        counted = self.count_map > 0
        summary = {}
        for name in CLOSURE_STATISTICS:
            vals = self.statistic(name)[counted]
            summary[f"median_{name}_rad"] = (
                float(np.median(vals)) if vals.size else float("nan")
            )
        return {
            "order": self.order,
            "n_closures": self.n_closures,
            "n_skipped": len(self.skipped),
            "n_pixels_counted": int(counted.sum()),
            **summary,
            "settings": dict(self.settings),
            "warnings": list(self.warnings),
            "closures": [
                {
                    "dates": [str(d) for d in c.dates],
                    "n_cells": c.n_cells,
                    "skipped": c.skipped,
                }
                for c in self.closures
            ],
        }


def sequential_closure(
    stack: Mapping[Pair, Any],
    *,
    order: int = 2,
    min_consistency: Optional[float] = DEFAULT_MIN_CONSISTENCY,
    mask: Optional[np.ndarray] = None,
    keep_maps: bool = False,
) -> SequentialClosureResult:
    """Sequential wrapped closures of one order, summed per pixel.

    From a start date ``t0`` the chain takes ``n`` hops, each along the *shortest pair the stack has* from the
    current date (``t0 -> t1``, ``t1 -> t2``, ...), and the closure of order ``n`` is::

        C = W(psi(t0, t1) + psi(t1, t2) + ... + psi(tn-1, tn) - psi(t0, tn))

    ``n`` consecutive short pairs against the one long pair spanning them. Consecutive is by the network, not the
    calendar: in a regular stack (each date paired with the next) the hops go date to next date; in an interleaved
    one (dates 6 days apart, pairs of 12 and 24 days) they follow the 12 day pairs. Where a short pair is missing,
    the hop takes the next shortest, so in a gappy network a chain can mix pair lengths; the dates of every
    closure are listed in :attr:`SequentialClosureResult.closures`. A start whose long pair is missing is skipped
    with the reason. Order 2 is the sequential triplet and
    equals :func:`triplet_closure` exactly. A bias carried by short pairs grows with ``n``, so higher orders show a
    weak bias more clearly. Everything that belongs to a date (motion, topography, atmosphere) cancels.

    Args:
        stack: ``{(reference_date, secondary_date): pair}`` on one grid, each pair as accepted by
            :func:`stack_closure`, or an :class:`~pygeofetch.insar.timeseries.InterferogramPair` (its unwrapped
            phase is wrapped back).
        order: ``n``, 2 or more.
        min_consistency: a cell is counted in a closure where the consistency (``phase_coherence``, else
            ``coherence``) exceeds this in all ``n + 1`` pairs (default 0.3). ``None`` counts every finite cell.
        mask: optional boolean array; cells where it is False are never counted.
        keep_maps: keep every closure map (float32, NaN where not counted) in
            :attr:`SequentialClosureResult.maps`. Off by default: only running sums are kept, a few maps whatever
            the length of the stack.

    Returns:
        :class:`SequentialClosureResult`. A closure whose pairs are not all in the stack, or that counts no cell,
        is listed as skipped with the reason.
    """
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 2:
        raise ValueError(f"order must be an integer of 2 or more, got {order!r}")
    order = int(order)
    if not stack:
        raise ValueError("the stack is empty")
    present: set[tuple[Any, ...]] = {tuple(k) for k in stack}
    lookup = {tuple(k): v for k, v in stack.items()}
    dates: List[Any] = sorted({d for k in present for d in k})  # type: ignore[type-var]
    shape = _phase_and_consistency(next(iter(lookup.values())))[0].shape
    if mask is not None:
        if np.shape(mask) != shape:
            raise ValueError(
                f"mask shape {np.shape(mask)} does not match the pairs {shape}"
            )
        base = np.asarray(mask, dtype=bool)
    else:
        base = np.ones(shape, dtype=bool)

    count = np.zeros(shape, dtype=np.int32)
    sum_cos = np.zeros(shape, dtype=np.float64)
    sum_sin = np.zeros(shape, dtype=np.float64)
    sum_abs = np.zeros(shape, dtype=np.float64)
    sum_sq = np.zeros(shape, dtype=np.float64)
    closures: List[SequentialClosure] = []
    maps: Dict[Tuple[Hashable, ...], np.ndarray] = {}

    # each date's shortest pair forward in the stack: the hop of a chain
    next_of: Dict[Any, Any] = {}
    for a, b in present:
        if b > a and (a not in next_of or b < next_of[a]):
            next_of[a] = b
    for start in dates:
        if start not in next_of:
            continue  # no later pair from here: no chain starts at this date
        hops = [start]
        while len(hops) <= order and hops[-1] in next_of:
            hops.append(next_of[hops[-1]])
        span = tuple(hops)
        if len(hops) <= order:
            closures.append(
                SequentialClosure(
                    span,
                    0,
                    f"chain ends at {hops[-1]} after {len(hops) - 1} of {order} hop(s)",
                )
            )
            continue
        chain = [(span[k], span[k + 1]) for k in range(order)]
        long_pair = (span[0], span[-1])
        needed = chain + [long_pair]
        if long_pair not in present:
            closures.append(
                SequentialClosure(
                    span, 0, f"missing long pair {long_pair[0]}->{long_pair[1]}"
                )
            )
            continue
        parts = [_phase_and_consistency(lookup[p]) for p in needed]
        for p, (ph, _) in zip(needed, parts):
            if ph.shape != shape:
                raise ValueError(
                    f"pair {p} is on another grid {ph.shape} than the stack {shape}; closure compares cell by "
                    "cell, so put all pairs on one grid first (MapGrid.bin)"
                )
        ok = base.copy()
        if min_consistency is not None:
            for p, (_, cons) in zip(needed, parts):
                if cons is None:
                    raise ValueError(
                        f"min_consistency is set but pair {p} has no phase_coherence or coherence"
                    )
                ok &= cons > min_consistency
        phi = parts[0][0]
        for ph, _ in parts[1:order]:
            phi = phi + ph
        with np.errstate(invalid="ignore"):
            z = np.exp(1j * (phi - parts[order][0]))
        ok &= np.isfinite(z)
        n = int(ok.sum())
        if n == 0:
            closures.append(SequentialClosure(span, 0, "no counted cells"))
            continue
        c = np.angle(z[ok])
        count[ok] += 1
        sum_cos[ok] += np.cos(c)
        sum_sin[ok] += np.sin(c)
        sum_abs[ok] += np.abs(c)
        sum_sq[ok] += c * c
        closures.append(SequentialClosure(span, n))
        if keep_maps:
            m = np.full(shape, np.nan, dtype=np.float32)
            m[ok] = c
            maps[span] = m

    settings = {
        "rule": f"sequential wrapped closure of order {order} (hops along each date's shortest pair)",
        "order": order,
        "min_consistency": min_consistency,
        "pairs": len(present),
        "dates": len(dates),
        "mask": mask is not None,
    }
    out = SequentialClosureResult(
        order=order,
        dates=dates,
        closures=closures,
        count_map=count,
        settings=settings,
        sum_cos=sum_cos,
        sum_sin=sum_sin,
        sum_abs=sum_abs,
        sum_sq=sum_sq,
        maps=maps,
    )
    if len(dates) <= order:
        out.warnings.append(
            f"only {len(dates)} dates: a closure of order {order} needs {order + 1}"
        )
    elif out.n_closures == 0:
        out.warnings.append(
            f"no closure of order {order} counted: each needs the {order} consecutive pairs and the pair spanning "
            "them, with consistent cells"
        )
    elif out.n_closures < _FEW_TRIPLETS:
        out.warnings.append(
            f"only {out.n_closures} closure(s) of order {order}: the per pixel statistics say little"
        )
    for w in out.warnings:
        logger.warning("sequential closure: %s", w)
    logger.info(
        "sequential closure: order %d, %d closure(s) counted, %d skipped",
        order,
        out.n_closures,
        len(out.skipped),
    )
    return out


@dataclass
class ClosureMask:
    """Which pixels to keep (``mask`` True) after a per pixel closure statistic was compared with a threshold.

    ``judged`` is True where the pixel had at least ``min_closures`` closures; only those can be flagged.
    ``fraction_flagged`` is the share of judged pixels flagged.
    """

    mask: np.ndarray
    statistic_map: np.ndarray
    judged: np.ndarray
    threshold_rad: float
    statistic: str
    order: int
    n_judged: int
    n_flagged: int
    n_unjudged: int
    settings: Dict[str, Any]
    warnings: List[str] = field(default_factory=list)

    @property
    def fraction_flagged(self) -> float:
        return self.n_flagged / self.n_judged if self.n_judged else float("nan")

    def summary(self) -> str:
        total = self.n_judged + self.n_unjudged
        unj = 100.0 * self.n_unjudged / total if total else float("nan")
        return (
            f"flagged {100.0 * self.fraction_flagged:.1f} % of judged pixels ({self.n_flagged} of {self.n_judged}), "
            f"{self.statistic} threshold {self.threshold_rad:.3f} rad ({self.settings['threshold_source']}), "
            f"order {self.order}; {unj:.1f} % had too few closures to judge and were "
            f"{'kept' if self.settings['unjudged'] == 'keep' else 'dropped'}"
        )

    def to_dict(self) -> Dict[str, Any]:
        """JSON-ready summary (no maps), e.g. for the time series metadata."""
        return {
            "statistic": self.statistic,
            "order": self.order,
            "threshold_rad": self.threshold_rad,
            "n_judged": self.n_judged,
            "n_flagged": self.n_flagged,
            "n_unjudged": self.n_unjudged,
            "fraction_flagged": self.fraction_flagged,
            "n_kept": int(self.mask.sum()),
            "settings": dict(self.settings),
            "warnings": list(self.warnings),
        }


def closure_mask(
    result: SequentialClosureResult,
    *,
    statistic: str = "mean_angle",
    threshold: Optional[float] = None,
    n_sigma: float = DEFAULT_N_SIGMA,
    min_threshold: Optional[float] = None,
    min_closures: int = DEFAULT_MIN_CLOSURES,
    unjudged: str = "keep",
) -> ClosureMask:
    """Keep/drop mask from a per pixel closure statistic.

    A pixel is *judged* when it has at least ``min_closures`` closures, and *flagged* (dropped) when it is judged
    and its statistic exceeds the threshold.

    Args:
        result: a :class:`SequentialClosureResult`.
        statistic: ``"mean_angle"`` (default: the steady part, noise cancels), ``"mean_abs"`` or ``"rms"``.
        threshold: in radians. ``None`` (default) sets it from the data: the median of the judged pixels plus
            ``n_sigma`` robust standard deviations (1.4826 times the median absolute deviation), i.e. pixels that
            stand out from the scene. Where nearly the whole scene is biased (farmland) that flags too little, and
            in a very clean scene it can flag harmless values; look at the reported threshold and set your own for
            a study.
        n_sigma: for the automatic threshold (default 3).
        min_threshold: optional floor in radians for the threshold, e.g. 0.2, against a tiny automatic threshold.
        min_closures: closures a pixel needs to be judged (default 3).
        unjudged: ``"keep"`` (default: not known to be bad; the coherence threshold still applies) or ``"drop"``.

    Returns:
        :class:`ClosureMask`; its :meth:`~ClosureMask.summary` is also logged.
    """
    if unjudged not in ("keep", "drop"):
        raise ValueError("unjudged must be 'keep' or 'drop'")
    if int(min_closures) < 1:
        raise ValueError("min_closures must be 1 or more")
    if threshold is not None and not (np.isfinite(threshold) and threshold >= 0):
        raise ValueError(
            f"threshold must be a number of radians >= 0, got {threshold!r}"
        )
    stat = result.statistic(statistic)
    judged = (result.count_map >= int(min_closures)) & np.isfinite(stat)
    warns: List[str] = []
    vals = stat[judged]
    if threshold is None:
        source = f"automatic, median + {n_sigma:g} robust sd"
        if vals.size == 0:
            thr = float("nan")
            warns.append("no pixel had enough closures to judge: nothing is flagged")
        else:
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            thr = med + float(n_sigma) * _MAD_TO_SIGMA * mad
    else:
        source = "given"
        thr = float(threshold)
    if min_threshold is not None and np.isfinite(thr) and thr < float(min_threshold):
        thr = float(min_threshold)
        source += f", raised to the floor {float(min_threshold):g}"
    with np.errstate(invalid="ignore"):
        flagged = judged & (stat > thr)
    keep = ~flagged
    if unjudged == "drop":
        keep &= judged
    out = ClosureMask(
        mask=keep,
        statistic_map=stat,
        judged=judged,
        threshold_rad=thr,
        statistic=statistic,
        order=result.order,
        n_judged=int(judged.sum()),
        n_flagged=int(flagged.sum()),
        n_unjudged=int((~judged).sum()),
        settings={
            "threshold_source": source,
            "n_sigma": float(n_sigma),
            "min_threshold": min_threshold,
            "min_closures": int(min_closures),
            "unjudged": unjudged,
            "closure": dict(result.settings),
        },
        warnings=warns + list(result.warnings),
    )
    for w in warns:
        logger.warning("closure mask: %s", w)
    logger.info("closure mask: %s", out.summary())
    return out


@dataclass
class ReferenceCheck:
    """Closure at a reference pixel.

    ``status``: ``"ok"``; ``"high"`` (kept, but the statistic exceeds half the threshold); ``"unjudged"`` (too few
    closures there to tell); ``"masked"`` (the mask drops it: the reference is itself biased).
    """

    pixel: Tuple[int, int]
    status: str
    statistic_rad: Optional[float]
    threshold_rad: Optional[float]
    message: str

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pixel": list(self.pixel),
            "status": self.status,
            "statistic_rad": self.statistic_rad,
            "threshold_rad": self.threshold_rad,
            "message": self.message,
        }


def check_reference(
    mask: Union[ClosureMask, np.ndarray], reference_pixel: Tuple[int, int]
) -> ReferenceCheck:
    """Is a reference pixel trustworthy by its closure?

    Every displacement is relative to the reference pixel, so a bias there is copied, with the sign reversed, to
    every pixel. ``mask`` is a :class:`ClosureMask` (full check) or a boolean array (kept or not only).

    Args:
        reference_pixel: ``(row, col)`` of the pixel to check.

    Raises:
        ValueError: if the pixel is outside the grid.
    """
    arr = mask.mask if isinstance(mask, ClosureMask) else np.asarray(mask, dtype=bool)
    r, c = int(reference_pixel[0]), int(reference_pixel[1])
    if arr.ndim != 2 or not (0 <= r < arr.shape[0] and 0 <= c < arr.shape[1]):
        raise ValueError(
            f"reference_pixel {reference_pixel} is outside the {arr.shape} grid"
        )
    pix = (r, c)
    if not isinstance(mask, ClosureMask):
        if arr[r, c]:
            return ReferenceCheck(
                pix, "ok", None, None, f"reference pixel {pix} is kept by the mask"
            )
        return ReferenceCheck(
            pix,
            "masked",
            None,
            None,
            f"reference pixel {pix} is dropped by the mask; choose a stable pixel the mask keeps",
        )
    stat = float(mask.statistic_map[r, c])
    thr = float(mask.threshold_rad)
    if not arr[r, c]:
        return ReferenceCheck(
            pix,
            "masked",
            stat,
            thr,
            f"reference pixel {pix} is dropped by the closure mask ({mask.statistic} {stat:.3f} rad, threshold "
            f"{thr:.3f} rad): it is itself biased, and its bias would be copied to every pixel; choose a stable "
            "pixel the mask keeps",
        )
    if not mask.judged[r, c]:
        return ReferenceCheck(
            pix,
            "unjudged",
            None if not np.isfinite(stat) else stat,
            thr,
            f"reference pixel {pix} has too few closures to judge its bias; prefer a pixel coherent in every pair",
        )
    if np.isfinite(thr) and stat > thr / 2.0:
        return ReferenceCheck(
            pix,
            "high",
            stat,
            thr,
            f"reference pixel {pix} has a fairly high closure ({mask.statistic} {stat:.3f} rad, more than half the "
            f"threshold {thr:.3f} rad); its bias would be copied to every pixel, so a steadier pixel is safer",
        )
    return ReferenceCheck(
        pix,
        "ok",
        stat,
        thr,
        f"reference pixel {pix}: {mask.statistic} {stat:.3f} rad, threshold {thr:.3f} rad",
    )
