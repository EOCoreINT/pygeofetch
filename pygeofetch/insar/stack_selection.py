"""
InSAR stack consistency selection.

Search results for the same AOI can contain more than one satellite platform
(S1A/S1B) and more than one relative orbit (track). Pairing scenes from
different tracks gives degraded results (mismatched burst timing, failed
per-burst-overlap ESD, lower coherence) that no later step can fix.

The functions here keep a consistent set of scenes before anything is
downloaded.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

if TYPE_CHECKING:
    from pygeofetch.models.satellite_data import SatelliteData

logger = logging.getLogger(__name__)


def _extract_satellite_unit(name: str) -> Optional[str]:
    """
    Real satellite unit code ("S1A", "S1B", ...) parsed from a real,
    human-supplied name like "Sentinel-1A" or "S1A" -- the same real
    parsing logic verified in pygeofetch's Copernicus provider fix for
    this exact problem (query.satellites silently resolving to a whole
    real mission/collection, never a specific unit). Returns None for a
    bare mission-level name (e.g. "Sentinel-1", no unit letter) or an
    unrecognized string.
    """
    match = re.search(r"(?:sentinel-?|s)(\d)([a-d])\b", name.strip().lower())
    return f"S{match.group(1)}{match.group(2).upper()}" if match else None


def _real_product_unit(result: "SatelliteData") -> Optional[str]:
    """
    Real satellite unit read directly from a real search result's own
    product name/id, by Sentinel's own, standard naming convention
    (first 3 characters). Returns None if the real name doesn't start
    with a recognisable unit code.
    """
    name = None
    if hasattr(result, "properties") and isinstance(result.properties, dict):
        name = result.properties.get("name")
    name = name or getattr(result, "id", None)
    if not name:
        return None
    prefix = str(name)[:3].upper()
    return prefix if re.match(r"^S\d[A-D]$", prefix) else None


def _track_of(r: Any) -> Any:
    """The relative orbit of a search result, or an hour-of-day stand-in (as in
    select_consistent_geometry) when the provider gives none."""
    track = None
    if hasattr(r, "properties") and r.properties:
        track = r.properties.get("relativeOrbitNumber")
    if track is None:
        track = getattr(r, "relative_orbit", None)
    if track is None:
        dt = getattr(r, "datetime", None)
        track = f"hour_{dt.hour}" if dt is not None else "hour_unknown"
    return track


def _aoi_coverage(r: Any, aoi_polygon: Any, shape: Any) -> float:
    """Share of the AOI polygon inside a result's footprint (0 if it has none)."""
    geom = getattr(r, "geometry", None)
    if not geom:
        return 0.0
    return aoi_polygon.intersection(shape(geom)).area / aoi_polygon.area


def select_consistent_geometry(
    search_results: List["SatelliteData"],
    max_scenes: Optional[int] = None,
    preferred_track: Optional[Any] = None,
    preferred_satellite: Optional[str] = None,
) -> Tuple[List["SatelliteData"], Dict[str, Any]]:
    """
    Group search results by relative orbit/track alone, keep
    only the largest such group (or an explicitly requested one),
    and report what was dropped and why.

    Satellite platform (S1A vs S1B) is NOT part of the grouping key. An S1A/S1B
    pair on the same track and sub-swath can be used, so excluding it here would
    discard usable scenes; InterferogramGenerator.process_pair() logs a warning
    for such pairs instead. Track is the deciding factor: scenes from different
    tracks cannot be paired.

    Track is read from each result's relativeOrbitNumber
    property when the provider supplies it; when it doesn't, falls back
    to grouping by UTC acquisition hour, since scenes from the same
    track land within minutes of the same UTC time on a shared
    AOI, while different tracks are typically hours apart.

    Args:
        search_results: Search results, already deduplicated to one
                         result per date if that matters to the
                         caller (this function does not deduplicate by
                         date itself).
        max_scenes: Caps the kept group at this many scenes, taking the
                         chronologically earliest `max_scenes`. The rest are
                         reported under report["capped"]. None (default) keeps
                         all.
        preferred_track: Relative orbit to keep, e.g. to match a published study
                         of the same event, which may use a track other than the
                         one with the most scenes. If that track is not in
                         `search_results`, the largest group is used and a
                         warning is logged. None (default) keeps the track with
                         the most scenes.
        preferred_satellite: Satellite unit to keep, e.g. "S1A". Applied AFTER
                         track selection, from each result's product name, so it
                         works the same way for every provider (a Copernicus
                         query can only select the "SENTINEL-1" collection, not
                         one unit in it). If that unit is not present in the
                         selected track, the whole track is kept and a warning
                         is logged. None (default) keeps every unit.

    Returns:
        (kept, report) where kept is the selected same-track
        subset (as SatelliteData objects, in their original
        datetime order, capped to max_scenes if given), and report is a
        dict with:
            "track": the track key actually kept (relativeOrbitNumber,
                     or "hour_N" if that field wasn't available)
            "requested_track": the track that was asked for via
                     preferred_track (None if not given)
            "track_available": True if preferred_track was given AND
                     found among the grouped results; False if
                     given but not found (triggering the fallback);
                     None if preferred_track was not given at all.
            "satellites": the distinct satellite platforms present
                     within the kept group (e.g. {"S1A", "S1B"}) -- for
                     the caller's own awareness, not used to exclude
                     anything here.
            "dropped": {track: [dates dropped for that different
                        track]} for every group NOT kept.
            "capped": [dates same-track scenes dropped only
                        because max_scenes was smaller than the
                        group size] -- empty list if max_scenes did not
                        need to trim anything.

    Raises:
        ValueError: if fewer than 2 scenes share the kept track (after any
                    max_scenes cap), which is not enough for an interferometric
                    pair.
    """
    if not search_results:
        raise ValueError(
            "select_consistent_geometry() received no real search results to group."
        )

    by_track: Dict[Any, List["SatelliteData"]] = defaultdict(list)
    for r in search_results:
        by_track[_track_of(r)].append(r)

    track_available = None
    if preferred_track is not None:
        # Real tracks may be reported as either int or str depending on
        # the provider -- compare as strings so a caller passing
        # preferred_track=95 matches a real, provider-supplied "95" too.
        matching_key = next(
            (k for k in by_track if str(k) == str(preferred_track)), None
        )
        if matching_key is not None:
            best_track = matching_key
            track_available = True
        else:
            available = sorted(str(k) for k in by_track)
            logger.warning(
                "Requested track %s not found among real search results "
                "(real tracks available: %s) -- falling back to the "
                "automatic, largest-group selection.",
                preferred_track,
                available,
            )
            best_track = max(by_track, key=lambda k: len(by_track[k]))
            track_available = False
    else:
        best_track = max(by_track, key=lambda k: len(by_track[k]))

    kept = sorted(by_track[best_track], key=lambda r: r.datetime or datetime.min)

    # Real, provider-agnostic satellite-unit refinement, applied within
    # the already-selected track. Uses the same real extraction logic
    # as report["satellites"] below, not a separate, divergent method.
    satellite_available = None
    if preferred_satellite is not None:
        requested_unit = _extract_satellite_unit(preferred_satellite)
        matching = (
            [r for r in kept if _real_product_unit(r) == requested_unit]
            if requested_unit
            else []
        )
        if matching and len(matching) >= 2:
            kept = matching
            satellite_available = True
        else:
            logger.warning(
                "Requested satellite %s not found (or too few real scenes, "
                "%d) within track %s's %d real scenes -- keeping the whole "
                "track, no satellite-level filter applied.",
                preferred_satellite,
                len(matching),
                best_track,
                len(kept),
            )
            satellite_available = False

    capped: List[str] = []
    if max_scenes is not None and len(kept) > max_scenes:
        capped = [str(r.datetime)[:10] for r in kept[max_scenes:]]
        kept = kept[:max_scenes]

    if len(kept) < 2:
        raise ValueError(
            f"Only {len(kept)} real scene(s) share the {'requested' if track_available else 'largest'} "
            f"real track ({best_track}){' after applying max_scenes' if capped else ''} "
            f"-- not enough for a usable interferometric pair. Widen the "
            f"search date range, raise max_scenes, or reconsider the "
            f"AOI, rather than mixing incompatible real tracks."
        )

    satellites = set()
    for r in kept:
        unit = _real_product_unit(r)
        if unit:
            satellites.add(unit)

    dropped = {
        key: [str(r.datetime)[:10] for r in results]
        for key, results in by_track.items()
        if key != best_track
    }

    report = {
        "track": best_track,
        "requested_track": preferred_track,
        "track_available": track_available,
        "satellites": satellites,
        "dropped": dropped,
        "capped": capped,
        "requested_satellite": preferred_satellite,
        "satellite_available": satellite_available,
    }
    return kept, report


def search_and_select_consistent_stack(
    client: Any,
    aoi_bbox: Any,
    start_date: str,
    end_date: str,
    satellites: Optional[List[str]] = None,
    providers: Optional[List[str]] = None,
    preferred_track: Optional[Any] = None,
    preferred_satellite: Optional[str] = None,
    max_scenes: Optional[int] = None,
    max_results: int = 3000,
    min_coverage_fraction: float = 0.99,
    product_type: str = "SLC",
) -> Tuple[List["SatelliteData"], Dict[str, Any]]:
    """
    One call for these steps:

    1. Search with a high ``max_results``, so that a long archive is not
       silently cut off.
    2. Group the results by track and calendar date. Where a date has several
       candidates (e.g. adjacent orbit slices), keep the one with the HIGHEST
       AOI coverage, computed from the rotated footprint polygon in each
       result's ``geometry``, not from its bounding box or arrival order.
    3. Run select_consistent_geometry() on the result.
    4. Check the coverage of the selected scenes, and drop any that do not
       reach ``min_coverage_fraction``.

    Args:
        client:          A PyGeoFetch client, already constructed.
        aoi_bbox:        BoundingBox for both the search and the
                         coverage check.
        start_date, end_date: ISO date strings for the search
                         window.
        satellites:      Satellite unit list for the search query
                         (e.g. ["Sentinel-1A", "Sentinel-1B"]). None
                         uses whatever the search provider defaults to.
        providers:       Provider list for client.search(). None
                         uses ["copernicus"].
        preferred_track, preferred_satellite, max_scenes: Passed
                         straight through to select_consistent_geometry()
                         -- see that function's own docstring.
        max_results: Cap for client.search() itself. A low cap can silently cut
                         off a long time series, so the default (3000) is
                         generous for one site over several years; lower it if a
                         provider rate-limits large requests.
        min_coverage_fraction: Per-scene AOI-polygon coverage
                         fraction required to keep a scene in the final
                         verification step (default 0.99).
        product_type:    Product type for the search query.

    Returns:
        (selected, report) -- selected is the final list of
        SatelliteData objects (deduplicated, track-filtered, coverage-
        verified); report has:
          "geometry_report": select_consistent_geometry()'s own report.
          "multi_candidate_dates": {date: n_candidates} for every
                     date that had more than one raw search result.
          "picked_non_first": for how many dates the best-covering result was
                     NOT the first one returned.
          "final_low_coverage_dates": {date: fraction} for any
                     date dropped by the final verification step (a
                     gap, not a dedup artifact, since step 2
                     already picked each date's best candidate).
          "hit_max_results": True if the raw search returned exactly
                     max_results scenes -- a concrete signal the
                     search itself may still be truncated; raise
                     max_results further and re-run if so.
          "raw_result_count": total raw scenes returned by search(),
                     before any date-level deduplication.

    Raises:
        ValueError: propagated from select_consistent_geometry() if fewer than 2
                    scenes remain after track selection, or raised here if the
                    search returns no results.
    """
    from shapely.geometry import box, shape

    from pygeofetch.models.search_query import SearchQuery

    if providers is None:
        providers = ["copernicus"]

    search_kwargs: Dict[str, Any] = dict(
        bbox=aoi_bbox,
        start_date=start_date,
        end_date=end_date,
        product_type=product_type,
        max_results=max_results,
    )
    if satellites is not None:
        search_kwargs["satellites"] = satellites

    search_query = SearchQuery(**search_kwargs)
    search_results = client.search(search_query, providers=providers)
    logger.info("Real search: %d scenes found", len(search_results))

    if not search_results:
        raise ValueError(
            f"search_and_select_consistent_stack: real search for "
            f"{start_date} -> {end_date} returned zero results -- check "
            f"the AOI/date range/provider credentials before assuming no "
            f"real data exists."
        )

    hit_max_results = len(search_results) >= max_results
    if hit_max_results:
        logger.warning(
            "Real search hit max_results=%d exactly -- results may still "
            "be truncated (this exact pattern hid Obuasi's entire 2019 "
            "mine-reopening period once). Raise max_results and re-run "
            "before trusting anything downstream.",
            max_results,
        )

    aoi_polygon = box(
        aoi_bbox.min_lon, aoi_bbox.min_lat, aoi_bbox.max_lon, aoi_bbox.max_lat
    )

    # Group by (track, date), not by date alone: two tracks can acquire on the
    # same day, and deduplicating across tracks let the better-covering product
    # of one track remove that date from another (Upper Silesia 2017, found by
    # replaying the real catalogue against ASF's burst catalogue).
    raw_by_date: Dict[Any, List[Any]] = defaultdict(list)
    for r in search_results:
        raw_by_date[(_track_of(r), str(r.datetime)[:10])].append(r)

    multi_candidate_dates = {
        f"{d} (track {k})": len(rs) for (k, d), rs in raw_by_date.items() if len(rs) > 1
    }

    by_date: Dict[Any, Any] = {}
    coverage_of: Dict[int, float] = {}
    picked_non_first = 0
    for label, candidates in raw_by_date.items():
        scored = [(r, _aoi_coverage(r, aoi_polygon, shape)) for r in candidates]
        best, best_cov = max(scored, key=lambda rc: rc[1])
        by_date[label] = best
        coverage_of[id(best)] = best_cov
        if len(candidates) > 1 and candidates[0] is not best:
            picked_non_first += 1

    # Without a requested track, choose the track with the most dates that cover
    # the AOI (>= min_coverage_fraction), not the track with the most products:
    # a track that never covers the AOI would otherwise be chosen and every one of
    # its dates dropped below, leaving nothing (Upper Silesia 2017: track 102).
    auto_track = None
    if preferred_track is None:
        full_dates: Dict[Any, int] = defaultdict(int)
        for (k, _d), best in by_date.items():
            if coverage_of[id(best)] >= min_coverage_fraction:
                full_dates[k] += 1
        if full_dates:
            auto_track = max(full_dates, key=lambda k: full_dates[k])
            logger.info(
                "Track chosen by AOI coverage: %s (%d covering dates; per track: %s)",
                auto_track,
                full_dates[auto_track],
                dict(full_dates),
            )

    if picked_non_first:
        logger.info(
            "%d of %d multi-candidate date(s) needed the coverage-aware "
            "dedup fix -- the first-arriving result was NOT the best-"
            "covering one.",
            picked_non_first,
            len(multi_candidate_dates),
        )

    selected, geometry_report = select_consistent_geometry(
        list(by_date.values()),
        max_scenes=max_scenes,
        preferred_track=preferred_track if preferred_track is not None else auto_track,
        preferred_satellite=preferred_satellite,
    )
    if auto_track is not None:
        geometry_report["chosen_by"] = "AOI coverage"

    final_coverage = {
        str(s.datetime)[:10]: aoi_polygon.intersection(shape(s.geometry)).area
        / aoi_polygon.area
        for s in selected
    }
    final_low_coverage_dates = {
        d: f for d, f in final_coverage.items() if f < min_coverage_fraction
    }
    if final_low_coverage_dates:
        logger.warning(
            "%d real date(s) still below %.0f%% AOI coverage after the "
            "coverage-aware dedup -- genuine gaps (no real acquisition "
            "covering the AOI that date on this track), not a dedup "
            "artifact: %s",
            len(final_low_coverage_dates),
            min_coverage_fraction * 100,
            sorted(final_low_coverage_dates),
        )
        selected = [
            s for s in selected if str(s.datetime)[:10] not in final_low_coverage_dates
        ]

    report = {
        "geometry_report": geometry_report,
        "multi_candidate_dates": multi_candidate_dates,
        "picked_non_first": picked_non_first,
        "final_low_coverage_dates": final_low_coverage_dates,
        "hit_max_results": hit_max_results,
        "raw_result_count": len(search_results),
    }
    return selected, report


def select_burst_synchronized_dates(
    dates: List[str],
    safe_zips: Dict[str, Any],
    orbit_files: Dict[str, Any],
    ground_point: Tuple[float, float, float],
    swath_hints: Optional[Dict[str, str]] = None,
    min_majority_dates: int = 8,
    min_workable_dates: int = 3,
    redundancy: int = 3,
) -> Tuple[List[str], Dict[str, Any]]:
    """
    Data-driven burst-timing family classification -- decide
    which dates to actually use BEFORE full processing, rather
    than discovering a "cross-family" split only after building
    interferograms for all of them.

    Acquisitions of one track can fall into two burst-timing families: pairs
    inside a family are synchronized to within 5 ms (see
    esd.compute_burst_synchronization), pairs across families are not, and
    decorrelate. Searching a longer period usually gives enough dates to build
    the network from one family.

    The minority family is excluded when the majority dates connect into one
    component among THEMSELVES and there are more than ``min_workable_dates``
    of them. Otherwise the minority dates are kept as bridges.
    ``min_majority_dates`` is only a recommendation and does not affect the
    decision.

    Excluding the minority does not guarantee a network without bridges: two
    dates of the same satellite can also be more than 5 ms apart because of
    orbit drift. The report fields "majority_self_connected" and
    "majority_internal_bridges" show this.

    Args:
        dates:           Every candidate date to classify.
        safe_zips:       {date: SAFE zip path}.
        orbit_files:     {date: orbit file path}.
        ground_point:    ECEF ground point (e.g. the AOI center).
        swath_hints:     Optional {date: matched sub-swath}, e.g. from
                         extract_consistent_stack()'s own report.
        min_majority_dates: Reported as an informational "a more
                         robust network would have at least this many
                         majority-family dates" note. Does not affect the
                         decision.
        min_workable_dates: The minority family is excluded only if
                         the majority has more dates than this. With
                         fewer there is not enough left for a
                         meaningful SBAS time series, so minority dates
                         are kept.
        redundancy:      Passed through to select_pairs_for_processing()
                         for both the full-stack and majority-only
                         connectivity checks.

    Returns:
        (chosen_dates, report) -- chosen_dates is the final date
        list to actually use; report has:
          "good_dates": the majority-family dates.
          "bridge_only_dates": minority-family dates (only ever
                     needed as bridges).
          "used_majority_only": bool -- whether the minority family was
                     excluded entirely (True) or kept as bridges
                     (False, only when excluding it would have left the
                     majority-only network disconnected, or with fewer
                     than min_workable_dates dates).
          "majority_self_connected": bool -- whether the majority-only
                     dates connect into one component using sync
                     data among just themselves, independent of the
                     minority dates.
          "majority_internal_bridges": pairs, both endpoints
                     inside the majority family, that were still needed
                     as bridges to keep the majority-only network
                     connected -- empty if the majority family is
                     bridge-free on its own.
          "sync_results": the raw, per-pair BurstSyncResult list,
                     for callers who want the full picture.
    """
    from pygeofetch.insar.timeseries import (
        screen_stack_burst_synchronization,
        select_pairs_for_processing,
    )

    dates_for_screening = sorted(set(safe_zips) & set(orbit_files) & set(dates))
    sync_results = screen_stack_burst_synchronization(
        dates_for_screening,
        safe_zips,
        orbit_files,
        ground_point,
        swath_hints=swath_hints,
    )

    _, family_report = select_pairs_for_processing(
        sync_results,
        dates_for_screening,
        redundancy=redundancy,
    )

    good_dates = sorted(set(d for pair in family_report["good_pairs"] for d in pair))
    bridge_only_dates = sorted(
        set(d for pair in family_report["bridge_pairs"] for d in pair) - set(good_dates)
    )

    # Does the majority family connect on its own, using only the
    # pairs already discovered by the full-stack screen above, i.e.
    # would excluding the minority actually leave a workable network?
    # This is answered directly from family_report's own good_pairs/
    # bridge_pairs -- restricted to pairs with BOTH endpoints inside
    # the majority family -- rather than by re-deriving it from
    # sync_results. REAL BUG FIXED: the previous version re-filtered
    # sync_results by attribute access (r.date1/r.date2) and re-called
    # select_pairs_for_processing a second time purely to recompute
    # something already fully determined by the first call's own
    # output, which broke the moment sync_results wasn't a real,
    # attribute-bearing BurstSyncResult list (e.g. under test doubles,
    # or any future caller of screen_stack_burst_synchronization that
    # returns a different real representation).
    majority_date_set = set(good_dates)

    def _internal_pairs(pairs):
        return [
            (d1, d2)
            for d1, d2 in pairs
            if d1 in majority_date_set and d2 in majority_date_set
        ]

    def _connected(nodes, edges):
        if not nodes:
            return True
        parent = {d: d for d in nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for d1, d2 in edges:
            if d1 in parent and d2 in parent:
                ra, rb = find(d1), find(d2)
                if ra != rb:
                    parent[ra] = rb
        return len({find(d) for d in nodes}) == 1

    internal_good = _internal_pairs(family_report["good_pairs"])
    internal_bridge = _internal_pairs(family_report["bridge_pairs"])

    majority_self_connected = _connected(
        majority_date_set, internal_good + internal_bridge
    )
    needed_internal_bridges = (
        not _connected(majority_date_set, internal_good) and majority_self_connected
    )

    majority_internal_bridges = []
    if needed_internal_bridges and internal_bridge:
        # REAL BUG CAUGHT BY A TEST BEFORE SHIPPING: select_pairs_for_
        # processing's own report["bridge_pairs"] is a list of plain
        # (date1, date2) tuples -- no offset included (see its own
        # report construction) -- not BurstSyncResult objects with a
        # .date1 attribute. Look the real offset up from sync_results
        # instead of assuming a richer object was returned, and only
        # do so when an internal bridge was genuinely needed, so a
        # non-standard sync_results representation never breaks the
        # majority-only-and-clean path.
        offset_by_pair = {(r.date1, r.date2): r.sync_offset_ms for r in sync_results}
        offset_by_pair.update(
            {(r.date2, r.date1): r.sync_offset_ms for r in sync_results}
        )
        majority_internal_bridges = [
            (d1, d2, round(offset_by_pair[(d1, d2)], 1)) for d1, d2 in internal_bridge
        ]

    if majority_self_connected and len(good_dates) > min_workable_dates:
        chosen_dates = good_dates
        used_majority_only = True
        below_recommended = len(good_dates) < min_majority_dates
        logger.info(
            "Burst-sync majority family (%d real dates) connects on its "
            "own -- excluding %d minority-family date(s) entirely rather "
            "than keeping known-poor chaff.%s%s",
            len(good_dates),
            len(bridge_only_dates),
            (
                f" (below the recommended min_majority_dates={min_majority_dates}; "
                f"widen the search window for a more robust network if possible.)"
                if below_recommended
                else ""
            ),
            (
                f" Note: the majority family itself still needed {len(majority_internal_bridges)} "
                f"internal bridge(s) to stay connected: {majority_internal_bridges} -- real "
                f"same-family drift, not related to the excluded minority date(s)."
                if majority_internal_bridges
                else ""
            ),
        )
    else:
        reason = (
            f"only {len(good_dates)} real dates (< min_workable_dates={min_workable_dates})"
            if len(good_dates) < min_workable_dates
            else "disconnected even among themselves"
        )
        logger.info(
            "Burst-sync majority family has %s -- keeping %d minority-family "
            "date(s) as necessary bridges rather than leaving the network "
            "unusable. Widen the real search window if more majority-family "
            "dates should be available.",
            reason,
            len(bridge_only_dates),
        )
        chosen_dates = sorted(good_dates + bridge_only_dates)
        used_majority_only = False

    report = {
        "good_dates": good_dates,
        "bridge_only_dates": bridge_only_dates,
        "used_majority_only": used_majority_only,
        "majority_self_connected": majority_self_connected,
        "majority_internal_bridges": majority_internal_bridges,
        "sync_results": sync_results,
    }
    return chosen_dates, report


def bbox_to_geojson_path(bbox: Any, name: str = "AOI") -> Path:
    """
    AOI bounding box as a GeoJSON Polygon FeatureCollection written to a temp
    file, ready for MapViewer.add_vector(), which takes a file path rather than
    a geometry object.

    Args:
        bbox: BoundingBox with min_lon/min_lat/max_lon/max_lat.
        name: "name" property on the single Feature written.

    Returns:
        Path to the written GeoJSON file (in a fresh temp
        directory, so repeated calls never collide with each other).
    """
    import json
    import tempfile

    geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"name": name},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [bbox.min_lon, bbox.min_lat],
                            [bbox.max_lon, bbox.min_lat],
                            [bbox.max_lon, bbox.max_lat],
                            [bbox.min_lon, bbox.max_lat],
                            [bbox.min_lon, bbox.min_lat],
                        ]
                    ],
                },
            }
        ],
    }
    path = Path(tempfile.mkdtemp()) / "aoi.geojson"
    path.write_text(json.dumps(geojson))
    return path


def preview_search_results(
    bbox: Any,
    results: List[Any],
    zoom: int = 10,
    basemap: str = "SATELLITE",
    aoi_layer_name: str = "AOI",
    aoi_style: Optional[Dict[str, Any]] = None,
    show: bool = True,
    map_viewer_cls: Optional[Any] = None,
) -> Any:
    """
    Map preview of an AOI plus search-result footprints, in one call: builds the
    AOI GeoJSON, centres a MapViewer on it, adds a satellite basemap, the
    footprints and the AOI outline, and shows it.

    Args:
        bbox:            AOI BoundingBox -- also used to center
                         the map.
        results:         Search results (or any object
                         MapViewer.add_search_results() accepts).
        zoom:            Initial zoom level.
        basemap:         Basemap name, passed straight to
                         add_basemap().
        aoi_layer_name:  Layer name for the AOI outline.
        aoi_style:       Style dict for the AOI outline. None uses
                         {"color": "yellow", "fillOpacity": 0, "weight": 3}
                         -- the same style used in every project
                         this was consolidated from.
        show:            Whether to call .show() before returning. True
                         by default; set False to add more layers
                         (e.g. extra point markers) before showing.
        map_viewer_cls:  MapViewer class to construct. None (the
                         default) uses pygeofetch.viz.map.MapViewer
                         -- overridable for testing with a fake, or for
                         a caller that wants a differently-configured
                         subclass.

    Returns:
        The constructed (and, unless show=False, already-shown)
        map viewer instance, so a caller can add further layers
        (e.g. point markers for specific locations) before calling
        .show() themselves.
    """
    if map_viewer_cls is None:
        from pygeofetch.viz.map import MapViewer

        map_viewer_cls = MapViewer

    if aoi_style is None:
        aoi_style = {"color": "yellow", "fillOpacity": 0, "weight": 3}

    aoi_path = bbox_to_geojson_path(bbox, name=aoi_layer_name)

    center = ((bbox.min_lat + bbox.max_lat) / 2, (bbox.min_lon + bbox.max_lon) / 2)
    mv = map_viewer_cls(center=center, zoom=zoom)
    mv.add_basemap(basemap)
    mv.add_search_results(results)
    mv.add_vector(str(aoi_path), layer_name=aoi_layer_name, style=aoi_style)

    if show:
        mv.show()

    return mv


# ---------------------------------------------------------------------------------------------------
class PairPlan:
    """The pairs to form: every pair within a time span whose bursts are synchronised, joined into one network."""

    def __init__(self, pairs, bridges, candidates, table):
        self.pairs: List[Tuple[str, str]] = pairs  # sorted (reference, secondary) dates
        self.bridges: List[Tuple[str, str]] = (
            bridges  # pairs over the sync limit, added to join the network
        )
        self.candidates: List[Tuple[str, str]] = (
            candidates  # every pair within the span
        )
        self.table = table  # DataFrame: pair, days, sync_ms, used, bridge

    def __repr__(self) -> str:
        return f"PairPlan({len(self.pairs)} of {len(self.candidates)} pairs, {len(self.bridges)} bridge(s))"


def plan_synchronized_pairs(
    dates: List[str],
    sync_offsets_ms: Dict[Tuple[str, str], float],
    max_span_days: int = 36,
    max_sync_ms: float = 5.0,
) -> PairPlan:
    """
    Pairs for an SBAS network: each date with every later date up to ``max_span_days``, kept where the two dates'
    bursts start within ``max_sync_ms`` of each other (ESA's requirement for TOPS interferometry).

    Dropping pairs can split the network into groups of dates that no pair joins, which SBAS cannot invert as one.
    Each split is closed with the best-synchronised candidate pair between the groups (a "bridge"), even if it is
    over the limit.

    Args:
        dates: ISO dates, sorted.
        sync_offsets_ms: ``{(date1, date2): burst start offset in ms}`` with date1 < date2, e.g. from
            ``select_burst_synchronized_dates`` (``r.sync_offset_ms`` of its ``sync_results``). A pair without an
            offset is never used.

    Raises:
        RuntimeError: if no candidate pair can join two groups.
    """
    import numpy as np
    import pandas as pd

    def days(a, b):
        return (datetime.fromisoformat(b) - datetime.fromisoformat(a)).days

    candidates = [
        (a, b)
        for i, a in enumerate(dates)
        for b in dates[i + 1 :]
        if days(a, b) <= max_span_days
    ]
    pairs = [
        p for p in candidates if abs(sync_offsets_ms.get(p, np.inf)) <= max_sync_ms
    ]

    def groups(pair_list):
        parent = {d: d for d in dates}

        def root(d):
            while parent[d] != d:
                d = parent[d]
            return d

        for a, b in pair_list:
            parent[root(a)] = root(b)
        return {d: root(d) for d in dates}

    bridges: List[Tuple[str, str]] = []
    while len(set(groups(pairs).values())) > 1:
        g = groups(pairs)
        between = [p for p in candidates if g[p[0]] != g[p[1]] and p in sync_offsets_ms]
        if not between:
            raise RuntimeError(
                f"the dates cannot be joined into one network with pairs up to {max_span_days} days"
            )
        best = min(between, key=lambda p: abs(sync_offsets_ms[p]))
        pairs.append(best)
        bridges.append(best)
    pairs.sort()
    table = pd.DataFrame(
        [
            dict(
                pair=f"{a}_{b}",
                days=days(a, b),
                sync_ms=round(sync_offsets_ms.get((a, b), np.nan), 2),
                used=(a, b) in pairs,
                bridge=(a, b) in bridges,
            )
            for a, b in candidates
        ]
    )
    return PairPlan(pairs, bridges, candidates, table)
