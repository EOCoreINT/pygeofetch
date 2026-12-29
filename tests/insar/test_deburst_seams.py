"""Deburst seams step by one line, also when the cut falls half-way between lines.

That happens whenever lines_per_burst - 1 plus the whole-line burst step is odd.
With the sub-line jitter of real burst times (ESA's IW3 of 2025-06-02, relative
orbit 71, at one seam), rounding the cut row separately in the two bursts gave
seams that repeat a line or skip one.
"""

from datetime import datetime, timedelta

import pytest

from pygeofetch.insar.annotation import BurstInfo, SwathTiming
from pygeofetch.insar.deburst import compute_burst_row_ranges

DT = 2.055556e-3
LPB = 1460


def _timing(steps, jitter):
    t0 = datetime(2025, 6, 2, 13, 52, 18)
    starts = [0.0]
    for s in steps:
        starts.append(starts[-1] + s)
    bursts = [
        BurstInfo(i, t0 + timedelta(seconds=(x + j) * DT), None, 0, None, None)
        for i, (x, j) in enumerate(zip(starts, jitter))
    ]
    return SwathTiming(LPB, 100, bursts)


def _seam_steps(timing):
    ranges = compute_burst_row_ranges(timing, DT)
    b = timing.bursts
    out = []
    for i in range(len(b) - 1):
        end = b[i].azimuth_time + timedelta(seconds=ranges[i][1] * DT)
        start = b[i + 1].azimuth_time + timedelta(seconds=ranges[i + 1][0] * DT)
        out.append((start - end).total_seconds() / DT)
    return out


@pytest.mark.parametrize(
    "jitter",
    [(0.0, 0.0, 0.0, 0.0), (0.0, 3e-4, -3e-4, 5e-4), (0.0, -2e-4, 4e-4, -1e-4)],
)
def test_every_seam_steps_one_line(jitter):
    # even and odd steps: half-way cuts at the even ones (LPB - 1 is odd)
    timing = _timing([1334, 1335, 1336], jitter)
    for s in _seam_steps(timing):
        # the jitter itself moves a seam by up to 1e-3 line
        assert s == pytest.approx(1.0, abs=0.01)


def test_kept_rows_cover_the_swath_once():
    timing = _timing([1334, 1335, 1336], (0.0, 3e-4, -3e-4, 5e-4))
    ranges = compute_burst_row_ranges(timing, DT)
    kept = sum(e - s + 1 for s, e in ranges)
    assert kept == 1334 + 1335 + 1336 + LPB
