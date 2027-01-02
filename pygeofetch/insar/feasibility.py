"""
InSAR feasibility assessment -- checks whether a connected SBAS
network is achievable for an AOI and date range, across every
track available, before committing to any download.

It replaces the manual work of checking tracks, temporal gaps, burst
synchronization and connected components one by one.

Two tiers, deliberately kept separate:

  Tier 1 (cheap): groups all candidate scenes by track, and for
  each one, computes the largest-connected-component size from
  dates alone -- no additional network calls beyond the initial
  search. Fast enough to run across every track at once.

  Tier 2 (expensive, opt-in): runs the full PreflightGate
  checks (which do live burst-sync screening via annotation XML
  fetches) against the single best candidate track from Tier 1.
  Not run automatically, since it costs network calls per
  candidate pair.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class TrackFeasibility:
    """
    Per-track connectivity assessment from dates alone.

    This is a Tier-1 estimate from the temporal baselines only. It runs
    before burst-sync screening and coherence-based pair selection, so the
    number is an UPPER BOUND, not a final answer: once orbit baselines and
    measured coherence are applied, fewer dates may stay connected (12 of 15
    became 8 in one case). A "strong" verdict means "not ruled out by the
    calendar", not that InSAR will work.
    """

    track: Any
    orbit_direction: str
    n_dates: int
    date_range: tuple[str, str]
    max_gap_days: int
    largest_component_size: int
    largest_component_fraction: float
    largest_component_dates: list[str] = field(default_factory=list)

    @property
    def verdict(self) -> str:
        """A one-word summary of this track alone."""
        if self.largest_component_fraction >= 0.8:
            return "strong"
        if self.largest_component_fraction >= 0.4:
            return "partial"
        return "weak"


@dataclass
class FeasibilityReport:
    """Feasibility assessment across every candidate track."""

    aoi_bbox: Any
    start_date: str
    end_date: str
    tracks: list[TrackFeasibility]
    recommended_track: Any | None
    insar_verdict: str
    summary: str
    deep_check: Any | None = None

    def print_summary(self) -> None:
        """Print a readable report: is InSAR worth trying here, before any download?"""
        print(
            f"InSAR feasibility for {self.aoi_bbox}, {self.start_date} to {self.end_date}"
        )
        print(f"Verdict: {self.insar_verdict}")
        print(f"{self.summary}\n")
        print(
            f"{'Track':<8}{'Dir':<12}{'Dates':<8}{'MaxGap':<10}{'LargestComp':<14}{'Verdict':<10}"
        )
        for t in sorted(self.tracks, key=lambda x: -x.largest_component_fraction):
            print(
                f"{str(t.track):<8}{t.orbit_direction:<12}{t.n_dates:<8}"
                f"{t.max_gap_days:<10}{t.largest_component_size}/{t.n_dates:<10}"
                f"{t.verdict:<10}"
            )


def _find_largest_connected_component(
    dates: list[str], max_temporal_baseline_days: int
) -> tuple[int, list[str]]:
    """
    Real union-find over the candidate pair graph -- reuses
    generate_candidate_pairs(), the same tested temporal-baseline
    pair generator used everywhere else in this project, rather than
    a second, independent reimplementation of the same logic.

    Returns (largest_component_size, largest_component_dates).
    """
    from pygeofetch.insar.timeseries import generate_candidate_pairs

    if len(dates) < 2:
        return len(dates), list(dates)

    pairs = generate_candidate_pairs(
        dates, max_temporal_baseline_days=max_temporal_baseline_days
    )

    parent = {d: d for d in dates}

    def _find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[ra] = rb

    for d1, d2 in pairs:
        _union(d1, d2)

    components: dict[str, list[str]] = defaultdict(list)
    for d in dates:
        components[_find(d)].append(d)

    largest = max(components.values(), key=len)
    return len(largest), sorted(largest)


def analyze_track_dates(
    dates: list[str],
    orbit_direction: str = "unknown",
    track: Any = None,
    max_temporal_baseline_days: int = 72,
) -> TrackFeasibility:
    """
    Standalone Tier-1 analysis for one track's date list --
    the core, independently testable logic. Takes plain date strings
    so it can be tested against known, historical cases without
    needing a live search connection.

    Args:
        dates: Acquisition dates, ``YYYY-MM-DD``.
        orbit_direction: Orbit direction, copied to the result.
        max_temporal_baseline_days: Longest time between two dates of a pair, days.
    """
    dates_sorted = sorted(set(dates))
    dts = [datetime.fromisoformat(d) for d in dates_sorted]
    gaps = [(dts[i] - dts[i - 1]).days for i in range(1, len(dts))]
    max_gap = max(gaps) if gaps else 0

    largest_size, largest_dates = _find_largest_connected_component(
        dates_sorted,
        max_temporal_baseline_days,
    )

    return TrackFeasibility(
        track=track,
        orbit_direction=orbit_direction,
        n_dates=len(dates_sorted),
        date_range=(dates_sorted[0], dates_sorted[-1]) if dates_sorted else ("", ""),
        max_gap_days=max_gap,
        largest_component_size=largest_size,
        largest_component_fraction=(
            largest_size / len(dates_sorted) if dates_sorted else 0.0
        ),
        largest_component_dates=largest_dates,
    )


def assess_insar_feasibility(
    client: Any,
    aoi_bbox: Any,
    start_date: str,
    end_date: str,
    satellites: list[str] | None = None,
    max_temporal_baseline_days: int = 72,
    max_results: int = 2700,
    deep_check: bool = False,
) -> FeasibilityReport:
    """
    Complete InSAR feasibility assessment -- searches every
    track available for this AOI and date range, computes Tier-1
    connectivity for each, and returns a recommendation before
    any download happens.

    Args:
        client:      An authenticated PyGeoFetch instance.
        aoi_bbox:    BoundingBox or (min_lon, min_lat, max_lon, max_lat).
        start_date, end_date: ISO date strings.
        satellites:  Satellite filter, default ["Sentinel-1A", "Sentinel-1B"].
        max_temporal_baseline_days: SBAS pair temporal limit.
        max_results: Search result cap -- set well above the
                     expected archive size to avoid needing the
                     search's own truncation retry logic to kick in.
        deep_check:  If True, additionally runs the full
                     PreflightGate checks (live burst-sync
                     screening) against the single best candidate
                     track. Costs network calls; off by default.

    Returns a FeasibilityReport with a verdict:
    "likely_viable", "partial_optical_fallback_expected", or
    "not_viable_no_usable_track".
    """
    from pygeofetch.models import SearchQuery

    satellites = satellites or ["Sentinel-1A", "Sentinel-1B"]

    query = SearchQuery(
        bbox=aoi_bbox, start_date=start_date, end_date=end_date
    ).set_product_type("SLC")
    all_results = client.search(query, providers=["copernicus"])
    all_results = [
        r
        for r in all_results
        if r.properties.get("platformName", r.properties.get("satellite", ""))
        in satellites
        or any(sat in str(r.properties) for sat in satellites)
    ]

    by_track: dict[Any, dict[str, Any]] = defaultdict(
        lambda: {"dates": [], "direction": "unknown"}
    )
    for r in all_results:
        track = r.properties.get("relativeOrbitNumber")
        direction = r.properties.get("orbitDirection", "unknown")
        by_track[track]["dates"].append(str(r.datetime)[:10])
        by_track[track]["direction"] = direction

    if not by_track:
        return FeasibilityReport(
            aoi_bbox=aoi_bbox,
            start_date=start_date,
            end_date=end_date,
            tracks=[],
            recommended_track=None,
            insar_verdict="not_viable_no_usable_track",
            summary="No real Sentinel-1 scenes found for this AOI and date range at all.",
        )

    tracks = [
        analyze_track_dates(
            info["dates"],
            orbit_direction=info["direction"],
            track=track,
            max_temporal_baseline_days=max_temporal_baseline_days,
        )
        for track, info in by_track.items()
    ]
    tracks.sort(key=lambda t: -t.largest_component_fraction)
    best = tracks[0]

    if best.largest_component_fraction >= 0.8:
        verdict = "temporally_plausible"
        summary = (
            f"Track {best.track} ({best.orbit_direction}) has a real, temporal-only "
            f"largest component covering {best.largest_component_size}/{best.n_dates} dates "
            f"({best.largest_component_fraction:.0%}). This is a real, honest upper bound, "
            f"not a confirmed result -- it means the calendar alone doesn't rule InSAR out, "
            f"not that InSAR will actually work. Real burst-sync and coherence checks (run "
            f"with deep_check=True, or the full pipeline) can still fragment this further, "
            f"exactly as happened in this project's own Bu'ertai case (12/15 temporal "
            f"estimate, 8/15 real final result)."
        )
    elif best.largest_component_fraction >= 0.3:
        verdict = "partial_optical_fallback_expected"
        summary = (
            f"Best real track ({best.track}, {best.orbit_direction}) only connects "
            f"{best.largest_component_size}/{best.n_dates} dates "
            f"({best.largest_component_fraction:.0%}) by temporal baseline alone -- and "
            f"real burst-sync/coherence checks will likely fragment this further, not "
            f"improve it. Plan on the optical fallback router carrying real weight here, "
            f"not just InSAR alone."
        )
    else:
        verdict = "not_viable_no_usable_track"
        summary = (
            f"Even the best real track ({best.track}) only connects "
            f"{best.largest_component_size}/{best.n_dates} dates by temporal baseline "
            f"alone -- the most optimistic real estimate possible before any physics "
            f"checks. No real track for this AOI and date range supports a usable SBAS "
            f"network -- widen the date range, check for a different real track, or plan "
            f"on optical-only analysis."
        )

    deep_report = None
    if deep_check and verdict != "not_viable_no_usable_track":
        from pygeofetch.insar.preflight import PreflightGate
        from pygeofetch.insar.stack_selection import search_and_select_consistent_stack

        selected, search_report = search_and_select_consistent_stack(
            client,
            aoi_bbox,
            start_date=start_date,
            end_date=end_date,
            satellites=satellites,
            preferred_track=best.track,
            max_results=max_results,
        )
        gate = PreflightGate(
            client,
            aoi_bbox,
            start_date,
            end_date,
            satellites=satellites,
            max_results=max_results,
            max_temporal_baseline_days=max_temporal_baseline_days,
        )
        deep_report = gate.run(selected, search_report)
        logger.info(
            "Deep check (real, live burst-sync screening) complete for track %s.",
            best.track,
        )
    elif verdict == "temporally_plausible":
        logger.warning(
            "Verdict is 'temporally_plausible' from Tier-1 (temporal-only) analysis. "
            "This is a real, honest upper bound, not confirmation -- rerun with "
            "deep_check=True before committing to a real download, given this project's "
            "own Bu'ertai case saw a 12/15 temporal estimate collapse to 8/15 after real "
            "burst-sync and coherence checks."
        )

    return FeasibilityReport(
        aoi_bbox=aoi_bbox,
        start_date=start_date,
        end_date=end_date,
        tracks=tracks,
        recommended_track=best.track,
        insar_verdict=verdict,
        summary=summary,
        deep_check=deep_report,
    )
