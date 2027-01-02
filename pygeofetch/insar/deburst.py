"""
TOPS deburst — remove burst-boundary overlap/redundancy, matching
SNAP's own S-1 TOPS Deburst operator.

Algorithm taken from ESA's STEP documentation for
TOPSARDeburstOp:
"In the azimuth direction, bursts are merged according to their
zero Doppler time... The merge time is determined by the average
of the last line of the first burst and the first line of the next
burst. For each range cell, the merging time is quantised to the
nearest output azimuth cell."

Why this matters: without deburst, adjacent bursts' overlap
regions both remain in the data, and the SAME ground area gets imaged
twice by two different (radiometrically and phase-wise inconsistent)
parts of the antenna beam pattern — this is a source
of visible striping and degraded coherence at burst boundaries.
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import List, Optional, Tuple

import numpy as np

from pygeofetch.insar.annotation import SwathTiming

logger = logging.getLogger("pygeofetch.insar.deburst")


def compute_burst_row_ranges(
    swath_timing: SwathTiming, azimuth_time_interval_s: float
) -> List[Tuple[int, int]]:
    """
    Compute each burst's kept (non-overlapping) row range, in
    that burst's own local 0-indexed row coordinates.

    Args:
        swath_timing: Burst metadata from annotation.parse_burst_info().
        azimuth_time_interval_s: Per-line time spacing.

    Returns:
        List of (keep_start_row, keep_end_row) inclusive, local to
        each burst, same length and order as swath_timing.bursts.
    """
    bursts = swath_timing.bursts
    n = len(bursts)
    lines_per_burst = swath_timing.lines_per_burst

    if n == 0:
        return []
    if n == 1:
        return [(0, lines_per_burst - 1)]

    # Real cut row, in each side's own local coordinates
    cut_in_prev: List[Optional[int]] = [None] * n
    cut_in_next: List[Optional[int]] = [None] * n

    for i in range(n - 1):
        burst_i_last_line_time = bursts[i].azimuth_time + timedelta(
            seconds=(lines_per_burst - 1) * azimuth_time_interval_s
        )
        burst_next_first_line_time = bursts[i + 1].azimuth_time
        cut_time = (
            burst_i_last_line_time
            + (burst_next_first_line_time - burst_i_last_line_time) / 2
        )

        cut_row_in_i = round(
            (cut_time - bursts[i].azimuth_time).total_seconds()
            / azimuth_time_interval_s
        )
        # The same instant in burst i+1: burst i's cut row less the whole-line step
        # between the burst starts. Rounding both sides separately rounds them in
        # opposite directions when the cut falls half-way between lines (odd
        # lines_per_burst - 1 + step) and the burst times carry sub-line jitter, as
        # ESA's do: the seam then repeats a line, and a later one skips one.
        step_lines = round(
            (bursts[i + 1].azimuth_time - bursts[i].azimuth_time).total_seconds()
            / azimuth_time_interval_s
        )
        cut_row_in_next = cut_row_in_i - step_lines

        cut_in_prev[i] = cut_row_in_i
        cut_in_next[i + 1] = cut_row_in_next

    ranges: List[Tuple[int, int]] = []
    for i in range(n):
        if i == 0:
            keep_start = 0
        else:
            next_cut = cut_in_next[i]
            assert next_cut is not None, (
                f"cut_in_next[{i}] must be set for all i > 0 "
                f"(set unconditionally in the loop above)."
            )
            keep_start = next_cut + 1
        if i == n - 1:
            keep_end = lines_per_burst - 1
        else:
            prev_cut = cut_in_prev[i]
            assert prev_cut is not None, (
                f"cut_in_prev[{i}] must be set for all i < n - 1 "
                f"(set unconditionally in the loop above)."
            )
            keep_end = prev_cut
        keep_start = max(0, min(keep_start, lines_per_burst - 1))
        keep_end = max(0, min(keep_end, lines_per_burst - 1))

        if keep_start > keep_end:
            logger.warning(
                "Burst %d: computed keep range is empty (start=%d > end=%d)",
                i,
                keep_start,
                keep_end,
            )
        ranges.append((keep_start, keep_end))

    return ranges


def plan_deburst(
    n_rows: int,
    swath_timing: SwathTiming,
    azimuth_time_interval_s: float,
    row_offset: int = 0,
) -> Tuple[List[Tuple[int, int]], int]:
    """Which array rows deburst keeps, without touching any data.

    Returns ([(start, stop), ...] in array rows, first_kept_full_scene_row). Raises the same errors as
    deburst_array, so a caller can validate both images before changing either one.

    Args:
        n_rows: Number of rows in the array.
        swath_timing: Burst metadata from parse_burst_info().
        azimuth_time_interval_s: Time between two lines, seconds.
        row_offset: Full-scene row of the array's first row; 0 for an uncropped scene.
    """
    if not isinstance(swath_timing, SwathTiming):
        raise TypeError(
            f"deburst_array expects a SwathTiming object, got "
            f"{type(swath_timing).__name__}. Pass the result of "
            f"parse_burst_info(), not a raw bursts list."
        )

    ranges = compute_burst_row_ranges(swath_timing, azimuth_time_interval_s)
    lines_per_burst = swath_timing.lines_per_burst

    spans: List[Tuple[int, int]] = []
    first_kept_full_scene_row = None

    for i, (keep_start, keep_end) in enumerate(ranges):
        if keep_start > keep_end:
            continue

        burst_full_scene_start = i * lines_per_burst - row_offset
        chunk_start = burst_full_scene_start + keep_start
        chunk_end = burst_full_scene_start + keep_end + 1

        clipped_start = max(0, chunk_start)
        clipped_end = min(n_rows, chunk_end)

        if clipped_start >= clipped_end:
            continue

        if first_kept_full_scene_row is None:
            first_kept_full_scene_row = clipped_start + row_offset

        spans.append((clipped_start, clipped_end))

    if not spans:
        raise ValueError(
            "deburst_array: no real data remained after debursting — "
            "check that row_offset correctly reflects data's real "
            "position within the full-scene burst stack."
        )
    assert first_kept_full_scene_row is not None
    return spans, first_kept_full_scene_row


def deburst_array(
    data: np.ndarray,
    swath_timing: SwathTiming,
    azimuth_time_interval_s: float,
    row_offset: int = 0,
    inplace: bool = False,
    spans: Optional[List[Tuple[int, int]]] = None,
    first_kept_row: Optional[int] = None,
) -> Tuple[np.ndarray, int]:
    """
    Apply deburst to an array: remove each burst's redundant
    overlap rows and concatenate the kept, non-overlapping portions
    into one continuous array.

    Args:
        data: 2D array (complex SLC, real-valued raster, etc.)
        swath_timing: Burst metadata from annotation.parse_burst_info().
        azimuth_time_interval_s: Per-line time spacing.
        row_offset: If `data` is an already-cropped extract, the
            row offset of `data`'s row 0 within the full-scene burst stack.
        inplace: Compact the kept rows toward the top of `data` and return a view of the first rows, instead
            of allocating a second full-size array. The input array is overwritten, so only use it when
            nothing else needs the original. Same values as the copying version. Ignored (falls back to a
            copy) when `data` is read-only.
        spans, first_kept_row: A plan from plan_deburst(), to skip recomputing it.

    Returns:
        (debursted_data, first_kept_full_scene_row)
    """
    if spans is None or first_kept_row is None:
        spans, first_kept_row = plan_deburst(
            data.shape[0], swath_timing, azimuth_time_interval_s, row_offset
        )

    if inplace and data.flags.writeable:
        # Kept spans are in increasing order and each destination is at or above its source row, so
        # moving them in order never overwrites a row that is still to be read. numpy copes with the
        # overlap inside one span.
        dst = 0
        for a, b in spans:
            n = b - a
            if dst != a:
                data[dst : dst + n] = data[a:b]
            dst += n
        debursted = data[:dst]
    else:
        debursted = np.concatenate([data[a:b] for a, b in spans], axis=0)

    logger.info(
        "Deburst: %d bursts -> %d output rows (input was %d rows)",
        len(swath_timing.bursts),
        debursted.shape[0],
        data.shape[0],
    )

    return debursted, first_kept_row
