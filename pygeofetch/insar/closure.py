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
    ``phase`` (and ``phase_coherence`` or ``coherence``), or an object with a complex ``interferogram`` and a
    ``coherence`` such as :class:`~pygeofetch.insar.InterferogramResult`.
    """

    def get(name: str) -> Any:
        if isinstance(entry, Mapping):
            return entry.get(name)
        return getattr(entry, name, None)

    phase = get("phase")
    if phase is None:
        ifg = get("interferogram")
        if ifg is None:
            raise TypeError(
                "a pair needs 'phase' (radians) or a complex 'interferogram'; got "
                f"{type(entry).__name__}"
            )
        phase = np.angle(np.asarray(ifg))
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
