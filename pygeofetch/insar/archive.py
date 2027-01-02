"""
Sentinel-1 archive bookkeeping for interferogram campaigns.

The pieces a long InSAR run needs between "search" and "process_pairs", so that a campaign can be resumed, mixed
from scenes already on a drive and scenes still to download, and cleaned up without ever touching protected data:

* **Archives on disk** — :func:`inventory_archives` lists every Sentinel-1 IW SLC zip under one or more folders, with
  satellite, date and track. The track is read from each archive's own ``manifest.safe`` (works for Sentinel-1A, B,
  C and D); truncated zips are listed with ``valid=False`` and never used. :func:`one_per_date` keeps one archive
  per date of a track.
* **Search results** — :func:`select_track` keeps one track of one pass and, per date, the product that covers most
  of the area; :func:`track_date_counts` shows how many dates each (pass, track) has.
* **Pairs and batches** — :func:`plan_pairs` plans small-baseline pairs (same satellite, nearest neighbours, or
  both); :func:`plan_batches` splits them into batches of a few new dates and says which dates a later batch still
  needs, which is exactly what ``InterferogramGenerator.process_pairs(..., keep_inputs=...)`` must be told.
* **Disk** — :func:`safe_delete` deletes one file only inside allowed folders and never a protected one;
  :func:`free_space_gb`.

Nothing here downloads or processes data. Example::

    from pygeofetch.insar import archive

    on_drive = archive.inventory_archives(["/data/s1"])
    sel = archive.select_track(items, "ASCENDING", aoi_bbox)           # items: PyGeoFetch.search(...) results
    local = archive.one_per_date([a for a in on_drive if a.track == sel.track], sel.track)
    dates = sorted(set(sel.items) | set(local))
    sats = {d: (local[d].satellite if d in local else archive.item_name(sel.items[d])[:3]) for d in dates}
    pairs = archive.plan_pairs(dates, sats, mode="same_satellite", n_same=2)
    for batch in archive.plan_batches(pairs, dates_per_batch=6):
        ...  # fetch batch.dates, form batch.pairs, keep batch.needed_later
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

logger = logging.getLogger("pygeofetch.insar.archive")

PathLike = Union[str, Path]
Pair = Tuple[str, str]

__all__ = [
    "S1Product",
    "LocalArchive",
    "TrackSelection",
    "PairBatch",
    "relative_orbit",
    "manifest_relative_orbit",
    "inventory_archives",
    "one_per_date",
    "item_property",
    "item_name",
    "item_track",
    "item_direction",
    "item_date",
    "track_date_counts",
    "select_track",
    "plan_pairs",
    "plan_batches",
    "is_within",
    "safe_delete",
    "free_space_gb",
]

# ---------------------------------------------------------------------------------------------------------------------
# product names and tracks
# ---------------------------------------------------------------------------------------------------------------------
_S1_NAME = re.compile(
    r"(?P<sat>S1[ABCD])_(?P<mode>IW|EW|S[1-6])_(?P<type>SLC_|GRDH|GRDM|RAW_|OCN_)_(?P<level>\d)(?P<cls>[SA])"
    r"(?P<pol>[DS][VH]|HH|VV|HV|VH)_(?P<start>\d{8}T\d{6})_(?P<stop>\d{8}T\d{6})_"
    r"(?P<abs>\d{6})_(?P<take>[0-9A-F]{6})_(?P<uid>[0-9A-F]{4})"
)
_MANIFEST_REL = re.compile(rb"relativeOrbitNumber[^>]*type=\"start\"[^>]*>\s*(\d+)\s*<")
# relative = (absolute - offset) mod 175 + 1. Known for Sentinel-1A and 1B; 1C and 1D: read the manifest.
_REL_OFFSET = {"S1A": 73, "S1B": 27}


def relative_orbit(satellite: str, absolute_orbit: int) -> Optional[int]:
    """Track (relative orbit, 1-175) of a Sentinel-1A or 1B acquisition from its absolute orbit.

    Returns None for Sentinel-1C and 1D, whose offset is not fixed here: use :func:`manifest_relative_orbit` (which
    :func:`inventory_archives` does) or the track in the search result.

    Args:
        satellite: Satellite unit, e.g. "S1A".
        absolute_orbit: Absolute orbit number.
    """
    off = _REL_OFFSET.get(str(satellite)[:3].upper())
    return None if off is None else (int(absolute_orbit) - off) % 175 + 1


def manifest_relative_orbit(zip_path: PathLike) -> Optional[int]:
    """Track read from the archive's own ``manifest.safe`` (nothing else is decompressed). Works for every satellite;
    None if the archive or its manifest cannot be read.

    Args:
        zip_path: SAFE zip.
    """
    try:
        with zipfile.ZipFile(zip_path) as z:
            names = [
                n
                for n in z.namelist()
                if n.endswith("manifest.safe") and n.count("/") <= 1
            ]
            if not names or z.getinfo(names[0]).file_size > 5_000_000:
                return None
            m = _MANIFEST_REL.search(z.read(names[0]))
            return int(m.group(1)) if m else None
    except (OSError, zipfile.BadZipFile, KeyError, ValueError, EOFError):
        return None


@dataclass(frozen=True)
class S1Product:
    """Fields of a Sentinel-1 product name (``S1A_IW_SLC__1SDV_20260617T...``)."""

    name: str
    satellite: str
    mode: str
    product_type: str
    polarisation: str
    start: datetime
    absolute_orbit: int

    @property
    def date(self) -> str:
        """Acquisition date, ``YYYY-MM-DD``."""
        return self.start.strftime("%Y-%m-%d")

    @property
    def track(self) -> Optional[int]:
        """Track from the absolute orbit (Sentinel-1A/B only; None for 1C/1D)."""
        return relative_orbit(self.satellite, self.absolute_orbit)

    @classmethod
    def parse(cls, name: str) -> Optional["S1Product"]:
        """Parse a product name, file name or path; None if it is not a Sentinel-1 product name."""
        m = _S1_NAME.search(Path(str(name)).name)
        if m is None:
            return None
        return cls(
            name=m.group(0),
            satellite=m["sat"],
            mode=m["mode"],
            product_type=m["type"].rstrip("_"),
            polarisation=m["pol"],
            start=datetime.strptime(m["start"], "%Y%m%dT%H%M%S"),
            absolute_orbit=int(m["abs"]),
        )


# ---------------------------------------------------------------------------------------------------------------------
# archives on disk
# ---------------------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalArchive:
    """One Sentinel-1 archive found on disk by :func:`inventory_archives`."""

    path: Path
    product: S1Product
    track: Optional[int]
    size_gb: float
    valid: bool

    @property
    def name(self) -> str:
        return self.product.name

    @property
    def satellite(self) -> str:
        return self.product.satellite

    @property
    def date(self) -> str:
        return self.product.date


def inventory_archives(
    roots: Iterable[PathLike], pattern: str = "S1*_IW_SLC*.zip", check_zip: bool = True
) -> List[LocalArchive]:
    """Every Sentinel-1 archive matching ``pattern`` under ``roots`` (searched recursively), sorted by path.

    With ``check_zip`` (default) each archive's zip directory is opened (no data is decompressed): an archive that
    cannot be opened, e.g. an interrupted download, is listed with ``valid=False``, and the track is read from the
    manifest so it is right for every satellite. The same file reached twice (links, overlapping roots) is listed
    once. Missing roots are skipped.
    """
    seen: Set[str] = set()
    out: List[LocalArchive] = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            logger.info("inventory_archives: %s does not exist; skipped", root)
            continue
        for p in sorted(root.rglob(pattern)):
            key = os.path.realpath(p)
            if key in seen or not p.is_file():
                continue
            seen.add(key)
            prod = S1Product.parse(p.name)
            if prod is None:
                continue
            valid, track = True, prod.track
            if check_zip:
                try:
                    valid = zipfile.is_zipfile(p)
                except OSError:
                    valid = False
                rel = manifest_relative_orbit(p) if valid else None
                track = rel if rel is not None else track
            out.append(
                LocalArchive(
                    path=p,
                    product=prod,
                    track=track,
                    size_gb=p.stat().st_size / 1e9,
                    valid=valid,
                )
            )
    bad = sum(not a.valid for a in out)
    if bad:
        logger.warning(
            "inventory_archives: %d of %d archives cannot be read and will not be used",
            bad,
            len(out),
        )
    return out


def one_per_date(
    archives: Sequence[LocalArchive],
    track: Optional[int] = None,
    covers: Optional[Callable[[Path], bool]] = None,
) -> Dict[str, LocalArchive]:
    """One valid archive per date (of ``track``, or of any track when None).

    When a date has several archives (e.g. two consecutive slices), the first one, largest first, for which
    ``covers(path)`` is true is kept; without ``covers``, or when none covers, the largest. A typical ``covers`` is
    ``lambda p: SLCExtractor().covers(p, lon, lat)``.
    """
    by_date: Dict[str, List[LocalArchive]] = {}
    for a in archives:
        if a.valid and (track is None or a.track == track):
            by_date.setdefault(a.date, []).append(a)
    chosen: Dict[str, LocalArchive] = {}
    for d, group in sorted(by_date.items()):
        group = sorted(group, key=lambda a: -a.size_gb)
        pick = group[0]
        if covers is not None and len(group) > 1:
            pick = next((a for a in group if covers(a.path)), group[0])
        chosen[d] = pick
    return chosen


# ---------------------------------------------------------------------------------------------------------------------
# search results
# ---------------------------------------------------------------------------------------------------------------------
def item_property(item: Any, *keys: str) -> Any:
    """The first of ``keys`` present (and not None) in a search result's ``properties``.

    Args:
        item: One search result.
    """
    props = getattr(item, "properties", None) or {}
    for k in keys:
        if props.get(k) is not None:
            return props[k]
    return None


def item_name(item: Any) -> str:
    """Product name of a search result without ``.SAFE``/``.zip`` suffixes.

    Args:
        item: One search result.
    """
    n = str(item_property(item, "name", "title", "fileID") or getattr(item, "id", ""))
    for suffix in (".SAFE.zip", ".zip", ".SAFE"):
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return n


def item_track(item: Any) -> Optional[int]:
    """Track (relative orbit / path number) of a search result, from whichever field the provider uses.

    Args:
        item: One search result.
    """
    v = item_property(
        item,
        "relativeOrbit",
        "relativeOrbitNumber",
        "pathNumber",
        "sat:relative_orbit",
        "track",
    )
    try:
        return int(v)
    except (TypeError, ValueError):
        prod = S1Product.parse(item_name(item))
        return prod.track if prod else None


def item_direction(item: Any) -> str:
    """``"ASCENDING"`` or ``"DESCENDING"`` (empty string if the result does not say).

    Args:
        item: One search result.
    """
    v = str(
        item_property(item, "flightDirection", "orbitDirection", "sat:orbit_state")
        or ""
    ).upper()
    return (
        "ASCENDING" if v.startswith("A") else "DESCENDING" if v.startswith("D") else v
    )


def item_date(item: Any) -> str:
    """Acquisition date ``YYYY-MM-DD`` of a search result.

    Args:
        item: One search result.
    """
    dt = getattr(item, "datetime", None) or item_property(
        item, "startTime", "datetime", "start_datetime"
    )
    if dt:
        return str(dt)[:10]
    prod = S1Product.parse(item_name(item))
    return prod.date if prod else ""


def track_date_counts(items: Sequence[Any]) -> Counter:
    """Number of distinct acquisition dates per ``(pass, track)``.

    Args:
        items: Search results.
    """
    seen: Dict[Tuple[str, Optional[int]], Set[str]] = {}
    for it in items:
        seen.setdefault((item_direction(it), item_track(it)), set()).add(item_date(it))
    return Counter({k: len(v) for k, v in seen.items()})


@dataclass
class TrackSelection:
    """Result of :func:`select_track`: the track, one search result per date, and dates left out for coverage."""

    direction: str
    track: Optional[int]
    items: Dict[str, Any] = field(default_factory=dict)
    low_coverage: Dict[str, float] = field(default_factory=dict)

    @property
    def dates(self) -> List[str]:
        return sorted(self.items)


def select_track(
    items: Sequence[Any],
    direction: str,
    aoi_bbox: Sequence[float],
    track: Optional[int] = None,
    min_coverage: float = 0.99,
) -> TrackSelection:
    """One product per date on one track of one pass: per date, the product covering most of the area.

    Args:
        items: search results (``PyGeoFetch.search``).
        direction: ``"ASCENDING"`` or ``"DESCENDING"``.
        aoi_bbox: ``(min_lon, min_lat, max_lon, max_lat)``.
        track: the track to keep; None = the pass's track with the most dates.
        min_coverage: dates whose best product covers less than this share of the area are left out and listed
            in ``low_coverage``. A result without a footprint counts as covering the area.
    """
    from shapely.geometry import box, shape

    direction = direction.upper()
    if track is None:
        cands = [
            (n, t)
            for (d, t), n in track_date_counts(items).items()
            if d == direction and t is not None
        ]
        if not cands:
            return TrackSelection(direction=direction, track=None)
        track = max(cands)[1]  # most dates; on a tie the higher track number
    aoi = box(*aoi_bbox)
    best: Dict[str, Tuple[float, Any]] = {}
    for it in items:
        if item_direction(it) != direction or item_track(it) != track:
            continue
        d = item_date(it)
        geom = getattr(it, "geometry", None)
        try:
            cov = aoi.intersection(shape(geom)).area / aoi.area if geom else 1.0
        except Exception:
            cov = 1.0
        if d not in best or cov > best[d][0]:
            best[d] = (cov, it)
    return TrackSelection(
        direction=direction,
        track=track,
        items={d: it for d, (c, it) in sorted(best.items()) if c >= min_coverage},
        low_coverage={d: c for d, (c, _) in sorted(best.items()) if c < min_coverage},
    )


# ---------------------------------------------------------------------------------------------------------------------
# pairs and batches
# ---------------------------------------------------------------------------------------------------------------------
def plan_pairs(
    dates: Sequence[str],
    satellite_by_date: Optional[Mapping[str, str]] = None,
    mode: str = "same_satellite",
    n_same: int = 2,
    n_any: int = 3,
    max_days: Optional[int] = None,
) -> List[Pair]:
    """Small-baseline pairs ``(earlier, later)``, sorted by later date.

    Modes: ``"same_satellite"`` pairs each date with its next ``n_same`` dates of the same satellite (avoids the
    burst-timing offsets of mixed-satellite pairs); ``"neighbours"`` with its next ``n_any`` dates of any satellite;
    ``"both"`` takes the union. ``max_days`` drops longer pairs. Dates are ``YYYY-MM-DD`` strings.

    Args:
        satellite_by_date: Satellite unit of each date, needed to pair dates of the same
            satellite.
        mode: "same_satellite", "neighbours" or "both".
    """
    if mode not in ("same_satellite", "neighbours", "both"):
        raise ValueError(
            f"unknown pairing mode {mode!r}; use 'same_satellite', 'neighbours' or 'both'"
        )
    dates = sorted(set(dates))
    sats = dict(satellite_by_date or {})
    pairs: Set[Pair] = set()
    if mode in ("same_satellite", "both"):
        by_sat: Dict[str, List[str]] = {}
        for d in dates:
            by_sat.setdefault(sats.get(d, "?"), []).append(d)
        for ds in by_sat.values():
            for i in range(len(ds)):
                for j in range(i + 1, min(i + 1 + n_same, len(ds))):
                    pairs.add((ds[i], ds[j]))
    if mode in ("neighbours", "both"):
        for i in range(len(dates)):
            for j in range(i + 1, min(i + 1 + n_any, len(dates))):
                pairs.add((dates[i], dates[j]))
    if max_days is not None:
        pairs = {
            (a, b)
            for a, b in pairs
            if (date.fromisoformat(b) - date.fromisoformat(a)).days <= max_days
        }
    return sorted(pairs, key=lambda p: (p[1], p[0]))


@dataclass
class PairBatch:
    """Pairs formed together; ``dates`` they use; ``needed_later``: dates a later batch still uses (keep them)."""

    pairs: List[Pair]
    dates: List[str]
    needed_later: List[str] = field(default_factory=list)


def plan_batches(pairs: Sequence[Pair], dates_per_batch: int = 8) -> List[PairBatch]:
    """Split pairs into batches by their later date, about ``dates_per_batch`` new dates per batch.

    A batch holds every pair whose later date is in its window, so each date's scene is needed from the first batch
    that uses it until the last; ``needed_later`` lists the dates of this batch a later batch still uses: pass their
    scenes to ``process_pairs(..., keep_inputs=...)`` so streaming clean-up keeps them.
    """
    pairs = sorted(set(pairs), key=lambda p: (p[1], p[0]))
    later = sorted({b for _, b in pairs})
    step = max(1, int(dates_per_batch))
    batches: List[PairBatch] = []
    for k in range(0, len(later), step):
        window = set(later[k : k + step])
        ps = [p for p in pairs if p[1] in window]
        if ps:
            batches.append(
                PairBatch(pairs=ps, dates=sorted({d for p in ps for d in p}))
            )
    for i, b in enumerate(batches):
        future = {d for bb in batches[i + 1 :] for p in bb.pairs for d in p}
        b.needed_later = sorted(set(b.dates) & future)
    return batches


# ---------------------------------------------------------------------------------------------------------------------
# disk
# ---------------------------------------------------------------------------------------------------------------------
def is_within(path: PathLike, root: PathLike) -> bool:
    """True if ``path`` (links resolved) lies inside ``root``."""
    try:
        Path(os.path.realpath(path)).relative_to(os.path.realpath(root))
        return True
    except ValueError:
        return False


def safe_delete(
    path: PathLike,
    allowed_roots: Sequence[PathLike],
    protected: Iterable[PathLike] = (),
) -> bool:
    """Delete one regular file, only if it lies inside one of ``allowed_roots`` and is not ``protected``.

    Directories are never removed. ``protected`` entries are compared after resolving links, so a link to a
    protected archive is not deleted either. Returns True if the file was deleted.

    Args:
        path: Archive to delete.
    """
    p = Path(path)
    real = os.path.realpath(p)
    guard = {os.path.realpath(q) for q in protected}
    if real in guard or not p.is_file() or p.is_symlink():
        return False
    if not any(is_within(p, r) for r in allowed_roots):
        logger.warning("safe_delete: %s is outside the allowed folders; not deleted", p)
        return False
    p.unlink()
    logger.info("safe_delete: deleted %s", p.name)
    return True


def free_space_gb(path: PathLike) -> float:
    """Free space in GB on the disk holding ``path`` (or its nearest existing parent)."""
    p = Path(path).absolute()
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1e9
