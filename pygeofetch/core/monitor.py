"""
Incremental monitoring for the InSAR pipeline: finds new dates and the pairs
they need, using the saved ProjectState (state.py).

It does not update the SBAS design matrix incrementally (e.g. a rank-1 Cholesky
update). When new scenes arrive, only the pairs needed to connect them to the
existing network are formed, then invert_weighted() runs on the combined pair
list. For the usual problem size (fewer than about 200 dates, as in Berardino et
al. 2002) solving the full linear system is fast. The time saved is in search,
download, coregistration and interferogram formation for scenes that were
already processed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

logger = logging.getLogger("pygeofetch.core.monitor")


def generate_incremental_pairs(
    new_dates: Sequence[str],
    existing_dates: Sequence[str],
    n_neighbors: int = 3,
) -> List[Tuple[str, str]]:
    """
    Connects each new scene to its nearest dates in the existing network.
    This is narrower than generate_candidate_pairs(), which takes every pair
    within a temporal-baseline window, because a monitoring run only has to add
    new dates to the network.

    Each new date is paired with its n_neighbors chronologically
    nearest dates from the UNION of existing_dates and any other
    new_dates that sort before it — so a batch of several new dates
    arriving together correctly connects to each other too, not just
    to the old, already-processed archive.

    Args:
        new_dates: New acquisition dates not yet in the network.
        existing_dates: Dates already processed and in the
            existing network (ProjectState.processed_dates()).
        n_neighbors: How many nearest existing/earlier dates to pair
            each new date with (spec default: 3).

    Returns:
        List of (earlier_date, later_date) pairs, each pair
        new (never duplicating an existing_dates-only pair,
        since both existing dates were already connected in a prior run).
    """
    all_dates_sorted = sorted(set(existing_dates) | set(new_dates))
    date_to_idx = {d: i for i, d in enumerate(all_dates_sorted)}

    pairs: List[Tuple[str, str]] = []
    seen = set()

    for new_date in sorted(new_dates):
        idx = date_to_idx[new_date]
        # Real candidates: every OTHER real date in the combined,
        # chronologically sorted list, ranked by real temporal distance
        candidates = [d for d in all_dates_sorted if d != new_date]
        candidates_by_distance = sorted(
            candidates,
            key=lambda d: abs(date_to_idx[d] - idx),
        )
        neighbors = candidates_by_distance[:n_neighbors]
        for neighbor in neighbors:
            a, b = sorted([new_date, neighbor])
            pair: Tuple[str, str] = (a, b)
            if pair not in seen:
                seen.add(pair)
                pairs.append(pair)

    return pairs


@dataclass
class MonitoringRunResult:
    """Outcome of one monitor() call."""

    new_dates: List[str]
    new_pairs: List[Tuple[str, str]]
    network_changed: bool
    ran_inversion: bool
    message: str


def plan_monitoring_run(
    state: Any,  # ProjectState
    available_dates: Sequence[str],
    n_neighbors: int = 3,
) -> MonitoringRunResult:
    """
    Idempotent planning step for one monitoring run: given the dates a fresh
    search returned and the state from all prior runs, decides what is new and
    which new pairs are needed, without downloading, processing or inverting
    anything. Planning is separate from execution, so it can be tested without a
    Copernicus connection or SLC data.

    Args:
        state: A ProjectState for this monitoring project.
        available_dates: Dates a fresh search returned right now
            (e.g. from client.search() against the Copernicus API).
        n_neighbors: Passed through to generate_incremental_pairs().

    Returns:
        MonitoringRunResult describing exactly what this run would do.
        network_changed=False and ran_inversion=False with a
        message when there's nothing new: running twice on the same day
        with no new scenes does nothing the second time.
    """
    already_processed = set(state.processed_dates())
    new_dates = sorted(set(available_dates) - already_processed)

    if not new_dates:
        return MonitoringRunResult(
            new_dates=[],
            new_pairs=[],
            network_changed=False,
            ran_inversion=False,
            message="No new dates since last run -- nothing to do.",
        )

    new_pairs = generate_incremental_pairs(
        new_dates, sorted(already_processed), n_neighbors
    )

    logger.info(
        "Monitoring run: %d new date(s), %d new pair(s) needed (%d neighbors each).",
        len(new_dates),
        len(new_pairs),
        n_neighbors,
    )

    return MonitoringRunResult(
        new_dates=new_dates,
        new_pairs=new_pairs,
        network_changed=True,
        ran_inversion=False,
        message=f"{len(new_dates)} new date(s), {len(new_pairs)} new pair(s) planned.",
    )
