"""
ALOS-2 PALSAR-2 L-band: granules, tracks, seasonal pairs, ScanSAR sub-swaths and partial downloads.

ASF distributes JAXA's ALOS-2 ScanSAR Level 1.1 archive free of charge (CMR collection ``ALOS2_L1_PSR2``, searched
through pygeofetch's ``nasa_earthdata`` provider; searching needs no login). This module turns those search results
into a processing plan and fetches only the files a pair needs::

    from pygeofetch.insar import alos2

    granules = alos2.granules_from_items(items)                    # name -> orbit, frame, mode, pass, date
    alos2.track_summary(granules, months=(6, 10))                  # dates per track (orbit mod 207) and frame
    plan = alos2.plan_track_pairs(granules, direction="DESCENDING", months=(6, 10), max_days=60)
    plan.pairs = alos2.keep_shortest_per_year(plan.pairs, {"default": 1, 2023: 3})
    swaths = alos2.scansar_swaths_for_box(plan.granules.values(), bbox)       # e.g. [2] of F1..F5
    alos2.fetch_granule_files(plan.granules["2023-07-12"], "scenes/2023-07-12", swaths=swaths)

pygeofetch does not form ALOS-2 interferograms. Pairs formed by another processor (for example ISCE2's
``alos2App``) are read with :func:`pygeofetch.insar.read_geocoded_pair` and put on the same map grid as
Sentinel-1 and NISAR.

ALOS-2 repeats its orbit every 14 days (207 orbits), so granules with the same orbit number modulo 207 and the same
frame share their geometry. One pair resolves at most a quarter wavelength (6 cm) of line-of-sight motion between
neighbouring pixels: 1.6 m/yr for a 14-day pair, 0.5 m/yr for 42 days (``mapgrid.aliasing_limit_m_per_yr``).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger("pygeofetch.insar.alos2")

PathLike = Union[str, Path]
Pair = Tuple[str, str]

ALOS2_COLLECTION = (
    "ALOS2_L1_PSR2"  # CMR short name of ASF's free ALOS-2 ScanSAR L1.1 archive
)
ALOS2_REPEAT_ORBITS = 207  # orbits per 14-day repeat cycle
ALOS2_CENTER_FREQUENCY_HZ = 1236.5e6
ALOS2_WAVELENGTH_M = 299_792_458.0 / ALOS2_CENTER_FREQUENCY_HZ  # 0.2425 m
SCANSAR_SWATHS = 5  # WBD/WBS: sub-swaths F1 (near range) to F5 (far range)

# JAXA scene names: ALOS2 + orbit (5 digits) + frame (4) - yymmdd - mode (WBD, WBS, VBD, ...) + look (R/L) + 1.1__ + A/D
_TITLE = re.compile(
    r"ALOS2(?P<orbit>\d{5})(?P<frame>\d{4})-(?P<yymmdd>\d{6})-(?P<mode>[A-Z]{3})(?P<look>[LR])"
    r"1\.1_*(?P<dir>[AD])?"
)
_IMG = re.compile(r"^IMG-(?P<pol>HH|HV|VH|VV)-ALOS2.*-F(?P<swath>\d)$")

__all__ = [
    "ALOS2_COLLECTION",
    "ALOS2_REPEAT_ORBITS",
    "ALOS2_WAVELENGTH_M",
    "SCANSAR_SWATHS",
    "ALOS2Granule",
    "ALOS2TrackPlan",
    "granules_from_items",
    "track_summary",
    "plan_track_pairs",
    "keep_shortest_per_year",
    "across_track_fraction",
    "scansar_swaths_for_box",
    "is_needed_member",
    "granule_zip_url",
    "fetch_granule_files",
]


def _days(p: Pair) -> int:
    return (date.fromisoformat(p[1]) - date.fromisoformat(p[0])).days


# ---------------------------------------------------------------------------------------------------------------------
# granules
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class ALOS2Granule:
    """One ALOS-2 L1.1 granule, from its JAXA scene name (and the search result it came from, if any)."""

    name: str
    orbit: int
    frame: int
    date: str
    mode: str
    look: str  # "R" (right-looking, the usual) or "L"
    direction: Optional[
        str
    ]  # "ASCENDING", "DESCENDING" or None when the name does not say
    size_mb: float = float("nan")
    item: Any = field(default=None, repr=False)

    @property
    def track(self) -> int:
        """Orbit number modulo 207: granules with the same track and frame share their geometry."""
        return self.orbit % ALOS2_REPEAT_ORBITS

    @classmethod
    def parse(
        cls, name: str, date_str: Optional[str] = None
    ) -> Optional["ALOS2Granule"]:
        """Parse a JAXA scene name; None if it does not match. ``date_str`` (YYYY-MM-DD) overrides the name's date."""
        m = _TITLE.search(str(name))
        if m is None:
            return None
        yymmdd = m["yymmdd"]
        d = date_str or str(
            date(2000 + int(yymmdd[:2]), int(yymmdd[2:4]), int(yymmdd[4:]))
        )
        return cls(
            name=str(name),
            orbit=int(m["orbit"]),
            frame=int(m["frame"]),
            date=d[:10],
            mode=m["mode"],
            look=m["look"],
            direction={"A": "ASCENDING", "D": "DESCENDING"}.get(m["dir"] or ""),
        )

    @classmethod
    def from_item(cls, item: Any) -> Optional["ALOS2Granule"]:
        """From a pygeofetch search result (``title``/``producer_granule_id``/``id``, ``time_start``, ``granule_size``).

        Args:
            item: One search result.
        """
        p = getattr(item, "properties", None) or {}
        title = str(
            p.get("title") or p.get("producer_granule_id") or getattr(item, "id", "")
        )
        dt = p.get("time_start") or (
            item.datetime.isoformat() if getattr(item, "datetime", None) else None
        )
        g = cls.parse(title, str(dt)[:10] if dt else None)
        if g is None:
            return None
        if g.direction is None:
            v = str(p.get("flightDirection") or p.get("orbitDirection") or "").upper()
            g.direction = (
                "ASCENDING"
                if v.startswith("A")
                else "DESCENDING" if v.startswith("D") else None
            )
        try:
            g.size_mb = float(p.get("granule_size"))  # type: ignore[arg-type]
        except (TypeError, ValueError):
            pass
        g.item = item
        return g


def granules_from_items(items: Iterable[Any]) -> List[ALOS2Granule]:
    """Granules of the search results whose names follow the JAXA pattern (one per name); the others are logged.

    Args:
        items: Search results.
    """
    out, seen, skipped = [], set(), []
    for it in items:
        g = ALOS2Granule.from_item(it)
        if g is None:
            skipped.append(str(getattr(it, "id", "?")))
        elif g.name not in seen:
            seen.add(g.name)
            out.append(g)
    if skipped:
        logger.warning(
            "%d results are not ALOS-2 L1.1 scene names and were left out, e.g. %s",
            len(skipped),
            skipped[:2],
        )
    return sorted(out, key=lambda g: (g.date, g.name))


def _in_months(d: str, months: Optional[Tuple[int, int]]) -> bool:
    if months is None:
        return True
    m = int(d[5:7])
    a, b = months
    return a <= m <= b if a <= b else (m >= a or m <= b)


def track_summary(
    granules: Sequence[ALOS2Granule], months: Optional[Tuple[int, int]] = None
) -> List[Dict[str, Any]]:
    """One row per (direction, track, frame, mode): dates, dates within ``months``, first and last date, size in GB.

    Sorted by the number of dates within ``months`` (all dates when None), most first.

    Args:
        granules: Granules to group.
    """
    groups: Dict[Tuple, List[ALOS2Granule]] = {}
    for g in granules:
        groups.setdefault((g.direction, g.track, g.frame, g.mode), []).append(g)
    rows = []
    for (d, t, f, mode), gs in groups.items():
        dates = sorted({g.date for g in gs})
        rows.append(
            {
                "direction": d,
                "track": t,
                "frame": f,
                "mode": mode,
                "dates": len(dates),
                "season_dates": sum(_in_months(x, months) for x in dates),
                "first": dates[0],
                "last": dates[-1],
                "GB": float(np.nansum([g.size_mb for g in gs]) / 1e3),
            }
        )
    return sorted(
        rows,
        key=lambda r: (
            -r["season_dates"],
            -r["dates"],
            str(r["direction"]),
            r["track"],
            r["frame"],
        ),
    )


# ---------------------------------------------------------------------------------------------------------------------
# pairs
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class ALOS2TrackPlan:
    """Dates and pairs of one track (see :func:`plan_track_pairs`); ``granules`` maps each date to its granule."""

    direction: Optional[str]
    track: int
    frame: int
    mode: str
    all_dates: List[str]
    pairs: List[Pair]
    granules: Dict[str, ALOS2Granule]

    @property
    def dates(self) -> List[str]:
        """Dates used by the pairs."""
        return sorted({d for p in self.pairs for d in p})


def plan_track_pairs(
    granules: Sequence[ALOS2Granule],
    direction: Optional[str] = None,
    track: Optional[int] = None,
    frame: Optional[int] = None,
    mode: Optional[str] = None,
    months: Optional[Tuple[int, int]] = (6, 10),
    n_next: int = 2,
    max_days: Optional[int] = 60,
    max_pairs: Optional[int] = None,
    same_year: bool = True,
) -> Optional[ALOS2TrackPlan]:
    """Pairs of one track: each date (within ``months``) with its next ``n_next`` dates.

    The track is (``direction``, ``track``, ``frame``, ``mode``); any of them left None is taken from the track with
    the most dates within ``months`` among those matching. ``same_year`` keeps both dates in one season (no pair
    across a winter); ``max_days`` drops longer pairs; ``max_pairs`` keeps the shortest. Returns None when no
    granule matches.

    Args:
        granules: Granules to choose from.
    """

    def match(g):
        return (
            (direction is None or g.direction == direction.upper())
            and (track is None or g.track == track)
            and (frame is None or g.frame == frame)
            and (mode is None or g.mode == mode)
        )

    cands = [g for g in granules if match(g)]
    if not cands:
        return None
    best = track_summary(cands, months)[0]
    sel = [
        g
        for g in cands
        if (g.direction, g.track, g.frame, g.mode)
        == (best["direction"], best["track"], best["frame"], best["mode"])
        and _in_months(g.date, months)
    ]
    by_date: Dict[str, ALOS2Granule] = {}
    for g in sorted(sel, key=lambda g: (g.date, -np.nan_to_num(g.size_mb))):
        by_date.setdefault(g.date, g)
    dates = sorted(by_date)
    pairs = [
        (d1, d2)
        for k, d1 in enumerate(dates)
        for d2 in dates[k + 1 : k + 1 + n_next]
        if (not same_year or d1[:4] == d2[:4])
        and (max_days is None or _days((d1, d2)) <= max_days)
    ]
    if max_pairs is not None:
        pairs = sorted(pairs, key=lambda p: (_days(p), p[0]))[:max_pairs]
    return ALOS2TrackPlan(
        direction=best["direction"],
        track=best["track"],
        frame=best["frame"],
        mode=best["mode"],
        all_dates=dates,
        pairs=sorted(pairs),
        granules=by_date,
    )


def keep_shortest_per_year(
    pairs: Sequence[Pair],
    per_year: Union[int, Mapping[Any, int]] = 1,
    years: Optional[Iterable[int]] = None,
) -> List[Pair]:
    """The shortest pair(s) of each year (by the reference date's year).

    ``per_year`` is a number, or a mapping ``{year: n, "default": n}``. ``years`` keeps only those years.

    Args:
        pairs: Date pairs ``(earlier, later)``.
    """
    table = (
        dict(per_year) if isinstance(per_year, Mapping) else {"default": int(per_year)}
    )
    keep_years = None if years is None else {int(y) for y in years}
    out: List[Pair] = []
    for y in sorted({int(p[0][:4]) for p in pairs}):
        if keep_years is not None and y not in keep_years:
            continue
        n = int(table.get(y, table.get(str(y), table.get("default", 1))))  # type: ignore[call-overload]
        out += sorted(
            [p for p in pairs if int(p[0][:4]) == y], key=lambda p: (_days(p), p[0])
        )[:n]
    return sorted(out)


# ---------------------------------------------------------------------------------------------------------------------
# ScanSAR sub-swaths
# ---------------------------------------------------------------------------------------------------------------------
def _outer_ring(geom: Any) -> Optional[np.ndarray]:
    c = (geom or {}).get("coordinates") if isinstance(geom, Mapping) else None
    seq = (list, tuple)
    # Polygon: [ring, ...]; MultiPolygon: [[ring, ...], ...]; a ring is [(lon, lat), ...] (lists or tuples)
    while (
        isinstance(c, seq)
        and c
        and isinstance(c[0], seq)
        and c[0]
        and isinstance(c[0][0], seq)
    ):
        c = c[0]
    return np.asarray(c, float) if c else None


def across_track_fraction(
    geometry: Any, lon: float, lat: float, near_east: bool
) -> Optional[float]:
    """Where ``lon`` lies across a frame footprint at ``lat``: 0 at the near-range edge, 1 at the far-range edge.

    ``geometry`` is a GeoJSON Polygon or MultiPolygon; ``near_east`` says on which side near range is (descending
    and right-looking, or ascending and left-looking: east). None if the footprint does not span ``lat``.
    """
    ring = _outer_ring(geometry)
    if ring is None or len(ring) < 3:
        return None
    xs = [
        x1 + (lat - y1) * (x2 - x1) / (y2 - y1)
        for (x1, y1), (x2, y2) in zip(ring[:-1], ring[1:])
        if y1 != y2 and (y1 - lat) * (y2 - lat) <= 0
    ]
    if len(xs) < 2:
        return None
    west, east = min(xs), max(xs)
    return (east - lon) / (east - west) if near_east else (lon - west) / (east - west)


def scansar_swaths_for_box(
    granules: Iterable[ALOS2Granule],
    bbox: Sequence[float],
    n_swaths: int = SCANSAR_SWATHS,
    margin: float = 0.05,
) -> Optional[List[int]]:
    """The ScanSAR sub-swaths (1 = near range) that hold the box, estimated from the granules' footprints.

    The box's west and east edges are placed across each footprint at the box's central latitude; the median over
    the granules, widened by ``margin`` of the frame width, is split into ``n_swaths`` equal parts. Sub-swaths are
    not equally wide, so this is an estimate: if the processor finds no overlap, add the neighbouring sub-swath. None when
    no granule carries a usable footprint.

    Args:
        bbox: ``(west, south, east, north)`` in degrees.
    """
    lat0 = 0.5 * (bbox[1] + bbox[3])
    fr = []
    for g in granules:
        right = g.look != "L"
        near_east = (g.direction == "DESCENDING") == right
        geom = getattr(g.item, "geometry", None) if g.item is not None else None
        a, b = (
            across_track_fraction(geom, x, lat0, near_east) for x in (bbox[0], bbox[2])
        )
        if a is not None and b is not None:
            fr.append((min(a, b), max(a, b)))
    if not fr:
        return None
    lo, hi = float(np.median([f[0] for f in fr])), float(np.median([f[1] for f in fr]))
    first = int(np.clip(np.floor((lo - margin) * n_swaths) + 1, 1, n_swaths))
    last = int(np.clip(np.floor((hi + margin) * n_swaths) + 1, 1, n_swaths))
    return list(range(first, last + 1))


# ---------------------------------------------------------------------------------------------------------------------
# partial download
# ---------------------------------------------------------------------------------------------------------------------
def is_needed_member(
    name: str,
    polarisations: Sequence[str] = ("HH",),
    swaths: Optional[Iterable[int]] = None,
) -> bool:
    """True for the small volume, leader and trailer files, and for the image files of the given polarisations and
    sub-swaths (all sub-swaths when ``swaths`` is None).

    Args:
        name: Name of a file inside the ZIP.
    """
    base = name.rsplit("/", 1)[-1]
    if base.startswith(("LED-", "TRL-", "VOL-")):
        return True
    m = _IMG.match(base)
    if m is None:
        return False
    return m["pol"] in {p.upper() for p in polarisations} and (
        swaths is None or int(m["swath"]) in set(swaths)
    )


def granule_zip_url(item: Any) -> Optional[str]:
    """The https address of a granule's ZIP, from wherever the search result keeps it.

    Args:
        item: One search result.
    """
    p = getattr(item, "properties", None) or {}
    cands = [
        getattr(item, "download_url", None),
        getattr(item, "url", None),
        p.get("url"),
        p.get("download_url"),
        p.get("href"),
    ]
    for assets in (
        getattr(item, "data_assets", None),
        getattr(item, "assets", None),
        p.get("assets"),
    ):
        if isinstance(assets, Mapping):
            cands += [
                a.get("href") if isinstance(a, Mapping) else getattr(a, "href", None)
                for a in assets.values()
            ]
        elif isinstance(assets, list):
            cands += [
                a.get("href") if isinstance(a, Mapping) else getattr(a, "href", None)
                for a in assets
            ]
    for links in (
        getattr(item, "links", None),
        p.get("links"),
        p.get("related_urls"),
        p.get("RelatedUrls"),
    ):
        for link in links or []:
            if isinstance(link, Mapping):
                cands.append(link.get("href") or link.get("URL") or link.get("url"))
            else:
                cands.append(getattr(link, "href", None))
    return next(
        (
            c
            for c in cands
            if isinstance(c, str)
            and c.startswith("https://")
            and c.lower().endswith(".zip")
        ),
        None,
    )


def fetch_granule_files(
    granule: Union[ALOS2Granule, Any],
    dest: PathLike,
    polarisations: Sequence[str] = ("HH",),
    swaths: Optional[Iterable[int]] = None,
    session: Any = None,
    max_bytes: Optional[int] = None,
):
    """Copy the files one ALOS-2 granule needs for interferometry out of its ZIP at ASF (HTTP range requests).

    Only the volume, leader and trailer files and the image files of ``polarisations`` in ``swaths`` are read
    (about 8 GB instead of 60 GB for one sub-swath of a dual-polarisation ScanSAR granule). ``session`` defaults to
    :func:`~pygeofetch.providers.alaska_satellite_facility.earthdata_session`. Returns the
    :class:`~pygeofetch.utils.remote_zip.FetchReport`; finished files are skipped on a re-run.

    Args:
        dest: Folder for the files.
        max_bytes: Refuse to start when more than this many bytes would be read. None
            sets no limit.
    """
    from pygeofetch.utils.remote_zip import fetch_remote_zip_members

    item = granule.item if isinstance(granule, ALOS2Granule) else granule
    url = granule_zip_url(item)
    if url is None:
        raise ValueError(
            f"no https .zip address on the search result {getattr(item, 'id', item)!r}"
        )
    if session is None:
        from pygeofetch.providers.alaska_satellite_facility import earthdata_session

        session = earthdata_session()
    sw = None if swaths is None else list(swaths)
    return fetch_remote_zip_members(
        url,
        dest,
        lambda n: is_needed_member(n, polarisations, sw),
        session=session,
        max_bytes=max_bytes,
    )
