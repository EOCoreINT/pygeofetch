"""
From an SBAS time series to maps you can report: a stable reference area, quality masks, a map datum, vertical
velocity, the fastest-moving sites and motion classes.

The usual order, after :class:`~pygeofetch.insar.SBASTimeSeries` and
:func:`~pygeofetch.insar.remove_spatial_trends`::

    from pygeofetch.insar import results as res
    area = res.select_reference_area(ts, consistency, size_km=1.0, cell_m=60)
    ts = res.rereference(ts, area)                       # every date measured against the area's mean
    sigma = 1e3 * velocity_std_error(ts)
    q = res.quality_mask(1e3 * ts.velocity, sigma, max_sigma_mm_yr=2.7, min_neighbours=8)
    datum = res.map_datum(q.velocity)                    # the median of the measured area becomes 0
    vertical = res.los_to_vertical(q.velocity - datum, incidence_deg)
    sites = res.fastest_sites(vertical, lon, lat)        # candidates, each with a coverage flag
    shares = res.classify_motion(vertical)

Velocities here are in mm/yr unless a name says otherwise; time series stay in metres, as SBAS returns them.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass
from datetime import date
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from pygeofetch.insar.timeseries import (
    TimeSeriesResult,
    _velocity_from_displacement,
    velocity_std_error,
)

logger = logging.getLogger(__name__)

__all__ = [
    "MOTION_CLASSES",
    "ReferenceArea",
    "QualityMask",
    "select_reference_area",
    "rereference",
    "quality_mask",
    "map_datum",
    "los_to_vertical",
    "fastest_sites",
    "vertical_history",
    "classify_motion",
    "robust_scatter",
]

#: Vertical-motion classes a reader can act on: (lower, upper, colour, label), upper bound included.
#: "Stable" is within ±2 mm/yr, about the precision of one year of 12-day Sentinel-1 data.
MOTION_CLASSES: List[Tuple[float, float, str, str]] = [
    (-np.inf, -10, "#67001f", "Subsiding fast: more than 10 mm/yr"),
    (-10, -5, "#d6604d", "Subsiding: 5 to 10 mm/yr"),
    (-5, -2, "#f4a582", "Subsiding slowly: 2 to 5 mm/yr"),
    (-2, 2, "#bdbdbd", "Stable: within ±2 mm/yr"),
    (2, 5, "#92c5de", "Rising: 2 to 5 mm/yr"),
    (5, np.inf, "#2166ac", "Rising: more than 5 mm/yr"),
]


def _years_since(dates: Sequence[str], start: str) -> np.ndarray:
    return np.array(
        [
            (date.fromisoformat(d) - date.fromisoformat(start)).days / 365.25
            for d in dates
        ]
    )


# ---------------------------------------------------------------------------------------------------
@dataclass
class ReferenceArea:
    """A square of stable, well-measured ground that every date is measured against."""

    mask: np.ndarray  # (H, W) bool: the area's cells that have a complete time series
    centre_row_col: Tuple[int, int]
    half_size: int  # cells from the centre to the edge; the square is 2 * half_size + 1 cells wide
    velocity_spread_mm_yr: (
        float  # std of the area's cell velocities, before re-referencing
    )

    @property
    def n_cells(self) -> int:
        return int(self.mask.sum())

    def centre_lonlat(self, lon: np.ndarray, lat: np.ndarray) -> Tuple[float, float]:
        """Centre of the area, from the grid's cell-centre longitudes (columns) and latitudes (rows).

        Args:
            lon: Longitude of each column.
            lat: Latitude of each row.
        """
        r, c = self.centre_row_col
        return float(lon[c]), float(lat[r])

    def box_lonlat(
        self, lon: np.ndarray, lat: np.ndarray
    ) -> Tuple[float, float, float, float]:
        """(west, south, east, north) of the square, through its corner cell centres (rows run north to south).

        Args:
            lon: Longitude of each column.
            lat: Latitude of each row.
        """
        r, c = self.centre_row_col
        h = self.half_size
        return (
            float(lon[c - h]),
            float(lat[r + h]),
            float(lon[c + h]),
            float(lat[r - h]),
        )


def select_reference_area(
    ts: TimeSeriesResult,
    consistency: np.ndarray,
    size_km: float = 1.0,
    cell_m: float = 60.0,
    min_valid_share: float = 0.6,
    max_abs_velocity_mm_yr: float = 0.5,
) -> ReferenceArea:
    """
    Find the best square of stable ground in the scene, from the study's own data.

    Every square of ``size_km`` is a candidate if at least ``min_valid_share`` of its cells have a complete time
    series, its mean velocity (relative to the scene median) is within ``max_abs_velocity_mm_yr``, and its mean
    phase consistency is at least the scene median. Of those, the one with the smallest mean |velocity| plus mean
    velocity uncertainty is chosen. No outside data (EGMS, GNSS) is used: check the choice against them afterwards.

    Args:
        ts: the SBAS time series (metres), after any trend removal.
        consistency: (H, W) mean phase consistency (or coherence) of each cell.
        size_km: side of the square; with ``cell_m`` it gives the window in cells (rounded to an odd number).
        cell_m: grid cell size in metres.

    Raises:
        RuntimeError: if no square passes the tests.
    """
    from scipy.ndimage import uniform_filter

    k = int(round(1000 * size_km / cell_m)) | 1
    h = k // 2
    v_all = 1e3 * ts.velocity - np.nanmedian(1e3 * ts.velocity)
    sig_all = 1e3 * velocity_std_error(ts)
    full = np.isfinite(v_all) & np.all(np.isfinite(ts.displacement), axis=0)

    def window_mean(a, w):
        return uniform_filter(np.where(w, a, 0.0), k) / np.maximum(
            uniform_filter(w.astype(float), k), 1e-9
        )

    candidates = (
        (uniform_filter(full.astype(float), k) >= min_valid_share)
        & (np.abs(window_mean(v_all, full)) <= max_abs_velocity_mm_yr)
        & (window_mean(np.nan_to_num(consistency), full) >= np.nanmedian(consistency))
    )
    candidates[:h] = candidates[-h:] = False
    candidates[:, :h] = candidates[:, -h:] = False
    if not candidates.any():
        raise RuntimeError(
            f"no stable reference area of {size_km:g} km found: use a smaller size or the reference pixel"
        )
    badness = np.where(
        candidates,
        window_mean(np.abs(v_all), full)
        + window_mean(np.nan_to_num(sig_all, nan=99.0), full),
        np.inf,
    )
    rc, cc = (int(i) for i in np.unravel_index(np.argmin(badness), badness.shape))
    mask = np.zeros(full.shape, bool)
    mask[rc - h : rc + h + 1, cc - h : cc + h + 1] = True
    mask &= full
    area = ReferenceArea(
        mask=mask,
        centre_row_col=(rc, cc),
        half_size=h,
        velocity_spread_mm_yr=float(np.nanstd(v_all[mask])),
    )
    logger.info("reference area: %d cells around row %d, col %d", area.n_cells, rc, cc)
    return area


def rereference(
    ts: TimeSeriesResult, area: Union[ReferenceArea, np.ndarray]
) -> TimeSeriesResult:
    """
    Measure every date against the mean of a reference area instead of one pixel, and refit the velocity.

    Subtracting the area's mean history is the same for every cell on a given date, so the velocity map moves only
    by a constant; what improves is each cell's history and its velocity uncertainty, because the noise of a single
    reference pixel is no longer copied into every cell.

    Args:
        ts: Time series to change.
    """
    mask = area.mask if isinstance(area, ReferenceArea) else np.asarray(area, bool)
    if not mask.any():
        raise ValueError("the reference area has no cells")
    disp = ts.displacement - np.mean(ts.displacement[:, mask], axis=1)[:, None, None]
    vel = _velocity_from_displacement(disp, _years_since(ts.dates, ts.reference_date))
    meta: Dict[str, Any] = {"cells": int(mask.sum())}
    if isinstance(area, ReferenceArea):
        meta["centre_row_col"] = [int(i) for i in area.centre_row_col]
    return dataclasses.replace(
        ts,
        displacement=disp.astype(np.float32),
        velocity=vel.astype(np.float32),
        metadata={**ts.metadata, "reference_area": meta},
    )


# ---------------------------------------------------------------------------------------------------
@dataclass
class QualityMask:
    """Velocity with the unreliable and isolated cells removed, and what each test removed."""

    velocity: np.ndarray  # the masked velocity (NaN where removed)
    unreliable: np.ndarray  # removed for velocity uncertainty
    isolated: np.ndarray  # removed for too few neighbours with a value
    masked_by_sigma_pct: Optional[float]  # % of the cells that had a velocity
    isolated_pct: Optional[float]  # % of the cells that had a velocity


def quality_mask(
    velocity: np.ndarray,
    sigma: np.ndarray,
    max_sigma_mm_yr: Optional[float] = None,
    min_neighbours: int = 0,
    window: int = 5,
) -> QualityMask:
    """
    Remove cells whose velocity is too uncertain, then cells left nearly alone.

    Args:
        velocity: (H, W) velocity, NaN where there is none.
        sigma: (H, W) velocity uncertainty, same units (e.g. 1e3 * velocity_std_error(ts)).
        max_sigma_mm_yr: cells with a larger ``sigma`` are removed; None keeps all.
        min_neighbours: after that, cells with fewer than this many cells with a value in their
            ``window`` x ``window`` neighbourhood (themselves included) are removed; 0 keeps all.
    """
    from scipy.ndimage import uniform_filter

    v = np.array(
        velocity, dtype=np.result_type(velocity, np.float32)
    )  # keeps float32 input as float32
    had_value = np.isfinite(v)
    n_had = max(int(had_value.sum()), 1)
    unreliable = np.zeros(v.shape, bool)
    isolated = np.zeros(v.shape, bool)
    pct_sigma = pct_isolated = None
    if max_sigma_mm_yr is not None:
        unreliable = np.isfinite(v) & ~(sigma <= max_sigma_mm_yr)
        pct_sigma = 100 * float(unreliable.sum() / max(np.isfinite(v).sum(), 1))
        v = np.where(unreliable, np.nan, v)
    if min_neighbours:
        support = np.rint(
            uniform_filter(np.isfinite(v).astype(float), window) * window * window
        )
        isolated = np.isfinite(v) & (support < min_neighbours)
        pct_isolated = 100 * float(isolated.sum() / n_had)
        v = np.where(isolated, np.nan, v)
    return QualityMask(
        velocity=v,
        unreliable=unreliable,
        isolated=isolated,
        masked_by_sigma_pct=pct_sigma,
        isolated_pct=pct_isolated,
    )


def map_datum(velocity: np.ndarray, how: str = "median") -> float:
    """
    The value subtracted so the map reads 0 on stable ground.

    ``"median"``: the median of the measured area (most of a city is stable); ``"reference"``: 0, keeping the
    reference point or area as zero.

    Args:
        velocity: Velocity map.
        how: "median" or "reference".
    """
    if how == "median":
        return float(np.nanmedian(velocity))
    if how == "reference":
        return 0.0
    raise ValueError(f"how must be 'median' or 'reference', not {how!r}")


def los_to_vertical(
    los: np.ndarray, incidence_deg: Union[float, np.ndarray]
) -> np.ndarray:
    """
    Line-of-sight motion to vertical, per cell: LOS / cos(incidence).

    It assumes the ground moved only up or down; east-west motion would appear as false vertical motion.
    A second viewing geometry (a descending track) is needed to separate the two.

    Args:
        los: Line-of-sight motion.
        incidence_deg: Incidence angle in degrees, one value or one per cell.
    """
    return np.asarray(los) / np.cos(np.radians(incidence_deg))


# ---------------------------------------------------------------------------------------------------
def fastest_sites(
    vertical: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    n: int = 5,
    window: int = 5,
    min_separation_cells: float = 15,
    max_rate_mm_yr: float = -2.0,
    min_cells: Optional[int] = None,
):
    """
    The fastest-subsiding separate sites: candidates to check, not findings.

    Sites are ranked by the mean of a ``window`` x ``window`` window (one cell is too noisy to quote), must be more
    than ``min_separation_cells`` apart and subside faster than ``max_rate_mm_yr``. Picking the most extreme of many
    noisy cells picks the cells where errors piled up most, so each site also gets the number of cells with a value
    in its window and a ``sparse_patch`` flag when that is below ``min_cells`` (default: more than half the window).
    Check every site against independent data (EGMS, levelling, GNSS) before reporting it.

    Args:
        vertical: Vertical velocity map, mm/yr.
        n: Number of sites.

    Returns:
        DataFrame with ``lon``, ``lat``, ``vertical_mm_yr`` (the window mean), ``valid_cells_of_<window²>``,
        ``sparse_patch``, ``row``, ``col``.
    """
    import pandas as pd
    from scipy.ndimage import uniform_filter

    nwin = window * window
    if min_cells is None:
        min_cells = nwin // 2 + 1
    count_col = f"valid_cells_of_{nwin}"
    smooth = uniform_filter(np.nan_to_num(vertical), window) / np.maximum(
        uniform_filter(np.isfinite(vertical).astype(float), window), 1e-6
    )
    smooth[~np.isfinite(vertical)] = np.nan
    order = np.argsort(np.nan_to_num(smooth, nan=np.inf), axis=None)
    spots: List[Tuple[int, int]] = []
    for flat in order:
        fr, fc = np.unravel_index(flat, smooth.shape)
        if (
            not np.isfinite(smooth[fr, fc])
            or smooth[fr, fc] > max_rate_mm_yr
            or len(spots) == n
        ):
            break
        if all(np.hypot(fr - r0, fc - c0) > min_separation_cells for r0, c0 in spots):
            spots.append((int(fr), int(fc)))
    h = window // 2
    rows = []
    for r, c in spots:
        cells = int(
            np.isfinite(
                vertical[max(r - h, 0) : r + h + 1, max(c - h, 0) : c + h + 1]
            ).sum()
        )
        rows.append(
            {
                "lon": round(float(lon[c]), 5),
                "lat": round(float(lat[r]), 5),
                "vertical_mm_yr": round(float(smooth[r, c]), 1),
                count_col: cells,
                "sparse_patch": cells < min_cells,
                "row": r,
                "col": c,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "lon",
            "lat",
            "vertical_mm_yr",
            count_col,
            "sparse_patch",
            "row",
            "col",
        ],
    )


def vertical_history(
    ts: TimeSeriesResult,
    row: int,
    col: int,
    incidence_deg: Union[float, np.ndarray],
    datum_mm_yr: float = 0.0,
):
    """
    One cell's vertical displacement history in mm (a pandas Series indexed by date), with the map datum applied.

    ``datum_mm_yr`` is the LOS velocity subtracted from the map (:func:`map_datum`); it is removed from the history
    as a line through the first date, so the history matches the map.

    Args:
        ts: The time series.
        row: Row of the cell.
        col: Column of the cell.
        incidence_deg: Incidence angle in degrees, one value or one per cell.
    """
    import pandas as pd

    t = pd.to_datetime(ts.dates)
    years = ((t - t[0]).days / 365.25).to_numpy()
    inc = (
        np.asarray(incidence_deg)[row, col] if np.ndim(incidence_deg) else incidence_deg
    )
    values = (1e3 * ts.displacement[:, row, col] - datum_mm_yr * years) / np.cos(
        np.radians(inc)
    )
    return pd.Series(values, index=t)


def classify_motion(
    vertical: np.ndarray,
    classes: Sequence[Tuple[float, float, str, str]] = MOTION_CLASSES,
) -> Dict[str, float]:
    """Share (%) of the cells with a value in each class of ``classes`` (lower bound excluded, upper included).

    Args:
        vertical: Vertical velocity map.
    """
    valid = np.isfinite(vertical)
    with np.errstate(invalid="ignore"):
        return {
            label: 100 * float(((vertical > lo) & (vertical <= hi))[valid].mean())
            for lo, hi, _, label in classes
        }


def robust_scatter(values: np.ndarray) -> float:
    """1.4826 x the median absolute deviation: the standard deviation for normal data, not pulled by outliers.

    Args:
        values: Numbers; NaN is ignored.
    """
    return 1.4826 * float(np.nanmedian(np.abs(values - np.nanmedian(values))))
