"""
Slice-aware Sentinel-1 GRD stacks (AUDIT.md P5.2).

A Sentinel-1 datatake is cut into slices of about 25 s. An area of interest
often falls across two slices, so one date arrives as two (or more)
complementary products, each covering part of the area. Picking "the
product that covers most of the area" (``insar.archive.select_track``) then
keeps half a scene, or drops the date as low coverage.

Here search results are grouped into **acquisitions**: same date, platform,
relative orbit, pass direction, mode and product type. Each acquisition
keeps all its slices, with the union footprint, and its coverage of the area
is measured on that union, in true (equal-area) square kilometres.

Products are compared only within one geometry: a ratio between different
tracks or pass directions measures the change in incidence geometry, not on
the ground (:func:`check_pair`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)


def _attr(item, name, *keys):
    v = getattr(item, name, None)
    if v is not None:
        return v
    props = getattr(item, "properties", None) or {}
    for k in keys:
        if props.get(k) is not None:
            return props[k]
    return None


def _track(item) -> Optional[int]:
    v = _attr(
        item,
        "relative_orbit",
        "relativeOrbitNumber",
        "pathNumber",
        "sat:relative_orbit",
    )
    if v is None:
        from pygeofetch.insar.archive import item_track

        return item_track(item)
    return int(v)


def _direction(item) -> str:
    v = str(
        _attr(
            item,
            "pass_direction",
            "orbitDirection",
            "flightDirection",
            "sat:orbit_state",
        )
        or ""
    ).upper()
    return (
        "ASCENDING" if v.startswith("A") else "DESCENDING" if v.startswith("D") else v
    )


def _start(item) -> str:
    dt = getattr(item, "datetime", None) or _attr(
        item, "start_datetime", "startTime", "beginningDateTime"
    )
    return str(dt) if dt is not None else ""


def _platform(item) -> str:
    sat = str(getattr(item, "satellite", None) or _attr(item, "platform") or "")
    name = str(getattr(item, "id", "") or "")
    for code in ("S1A", "S1B", "S1C", "S1D"):
        if (
            name.startswith(code)
            or sat.upper().replace("-", "").replace("SENTINEL", "S") == code
        ):
            return code
    return sat or name[:3]


def _mode(item) -> str:
    v = _attr(item, "instrument_mode", "operationalMode", "beamModeType")
    if v:
        return str(v).upper()
    name = str(getattr(item, "id", "") or "")
    return name.split("_")[1] if name.count("_") > 2 else ""


def _ptype(item) -> str:
    v = str(_attr(item, "product_type", "productType", "processingLevel") or "").upper()
    if "GRD" in v:
        return "GRD"
    if "SLC" in v:
        return "SLC"
    return v


def _size(item) -> Optional[int]:
    v = _attr(item, "size_bytes", "ContentLength", "bytes", "size")
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _footprint(item):
    from shapely.geometry import box, shape

    g = getattr(item, "geometry", None)
    if g:
        try:
            return shape(g)
        except Exception:  # noqa: BLE001 - fall back to the bbox
            pass
    b = getattr(item, "bbox", None)
    return box(*b) if b else None


def _equal_area(geom, lon0, lat0):
    """Geometry in a Lambert azimuthal equal-area projection centred on the area."""
    from pyproj import CRS, Transformer
    from shapely.ops import transform

    laea = CRS.from_proj4(
        f"+proj=laea +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m"
    )
    t = Transformer.from_crs("EPSG:4326", laea, always_xy=True)
    # densify first: an edge between two vertices is a straight line in
    # lon/lat, not in the projection (shared slice seams must stay shared)
    return transform(t.transform, geom.segmentize(0.01))


@dataclass
class Acquisition:
    """All slices of one Sentinel-1 acquisition (one date, one geometry)."""

    date: str
    platform: str
    track: Optional[int]
    direction: str
    mode: str
    product_type: str
    slices: list = field(default_factory=list)
    coverage: Optional[float] = None  # union footprint ∩ AOI / AOI (true area)
    best_slice_coverage: Optional[float] = None
    duplicates: list = field(default_factory=list)  # same slice, another product id

    @property
    def key(self):
        return (
            self.date,
            self.platform,
            self.track,
            self.direction,
            self.mode,
            self.product_type,
        )

    @property
    def ids(self) -> list[str]:
        return [str(getattr(s, "id", "")) for s in self.slices]

    @property
    def size_bytes(self) -> Optional[int]:
        sizes = [_size(s) for s in self.slices]
        return sum(sizes) if sizes and all(v is not None for v in sizes) else None  # type: ignore[arg-type]

    def union_footprint(self):
        from shapely.ops import unary_union

        fps = [f for f in (_footprint(s) for s in self.slices) if f is not None]
        return unary_union(fps) if fps else None

    def row(self) -> dict:
        """One line of a search table."""
        times = sorted(_start(s)[11:19] for s in self.slices if len(_start(s)) > 11)
        return {
            "date": self.date,
            "time_utc": f"{times[0]}–{times[-1]}" if times else "",
            "platform": self.platform,
            "relative_orbit": self.track,
            "pass": self.direction,
            "mode": self.mode,
            "product_type": self.product_type,
            "n_slices": len(self.slices),
            "slices": ",".join(
                str(
                    _attr(s, "slice_number", "sliceNumber")
                    or _attr(s, "frame_number", "frameNumber")
                    or "?"
                )
                for s in self.slices
            ),
            "size_gb": round(self.size_bytes / 1e9, 3) if self.size_bytes else None,
            "coverage_pct": (
                None if self.coverage is None else round(100 * self.coverage, 2)
            ),
            "best_slice_coverage_pct": (
                None
                if self.best_slice_coverage is None
                else round(100 * self.best_slice_coverage, 2)
            ),
            "ids": ";".join(self.ids),
        }


def group_acquisitions(
    items: Sequence[Any], aoi_bbox: Optional[Sequence[float]] = None
) -> list[Acquisition]:
    """
    Group search results into acquisitions (all slices of one date and
    geometry), sorted by date. With ``aoi_bbox`` (lon/lat), each gets its
    union and best single-slice coverage of the area, in true area.

    The same slice listed twice under different product ids (reprocessed
    products) is kept once (the later id in sort order) and listed in
    ``duplicates``.
    """
    groups: dict = {}
    for it in items:
        key = (
            _start(it)[:10],
            _platform(it),
            _track(it),
            _direction(it),
            _mode(it),
            _ptype(it),
        )
        groups.setdefault(key, []).append(it)
    out = []
    for key, its in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1:]))):
        a = Acquisition(*key)
        by_time: dict = {}
        for it in sorted(its, key=lambda x: str(getattr(x, "id", ""))):
            t = _start(it)[:19]
            if t in by_time:
                a.duplicates.append(str(getattr(by_time[t], "id", "")))
            by_time[t] = it
        a.slices = [by_time[t] for t in sorted(by_time)]
        if aoi_bbox is not None:
            a.coverage, a.best_slice_coverage = _coverage(a, aoi_bbox)
        out.append(a)
    return out


def _coverage(acq: Acquisition, aoi_bbox):
    from shapely.geometry import box

    w, s, e, n = aoi_bbox
    lon0, lat0 = (w + e) / 2, (s + n) / 2
    aoi = _equal_area(box(w, s, e, n), lon0, lat0)
    fps = [f for f in (_footprint(x) for x in acq.slices) if f is not None]
    if not fps:
        return None, None
    fps = [_equal_area(f, lon0, lat0) for f in fps]
    from shapely.ops import unary_union

    union = unary_union(fps).intersection(aoi).area / aoi.area
    best = max(f.intersection(aoi).area for f in fps) / aoi.area
    return union, best


@dataclass
class StackSelection:
    """Result of :func:`select_stack`."""

    track: Optional[int]
    direction: str
    acquisitions: dict = field(default_factory=dict)  # date -> Acquisition
    dropped: list = field(default_factory=list)  # (acquisition row, reason)

    @property
    def dates(self) -> list[str]:
        return sorted(self.acquisitions)

    def table(self) -> list[dict]:
        rows = [
            dict(a.row(), kept=True, reason="")
            for _, a in sorted(self.acquisitions.items())
        ]
        rows += [dict(r, kept=False, reason=why) for r, why in self.dropped]
        return sorted(rows, key=lambda r: (r["date"], not r["kept"]))


def select_stack(
    items: Sequence[Any],
    aoi_bbox: Sequence[float],
    *,
    track: Optional[int] = None,
    direction: Optional[str] = None,
    mode: str = "IW",
    product_type: str = "GRD",
    min_coverage: float = 0.99,
    dates: Optional[Sequence[str]] = None,
) -> StackSelection:
    """
    One acquisition per date on one geometry (track and pass), all slices
    kept.

    Args:
        track, direction: The geometry; None picks the (track, direction) with
                     the most dates whose union coverage reaches
                     ``min_coverage`` (ties: more coverage, then lower track).
        min_coverage: Minimum union coverage of the area (0-1).
        dates:       Keep only these dates (``YYYY-MM-DD``).

    Every acquisition not kept is in ``dropped`` with the reason. Two
    platforms on the same date and track (S1A and S1C overlapping in time)
    are both acquisitions; the one with more coverage is kept.
    """
    acqs = group_acquisitions(items, aoi_bbox)
    direction = direction.upper() if direction else None
    dropped = []

    def why_not(a):
        if mode and a.mode and a.mode != mode.upper():
            return f"mode {a.mode}"
        if product_type and a.product_type != product_type.upper():
            return f"product type {a.product_type}"
        if dates is not None and a.date not in dates:
            return "date not requested"
        if a.coverage is not None and a.coverage < min_coverage:
            return (
                f"union coverage {100 * a.coverage:.1f} % < {100 * min_coverage:.0f} %"
            )
        return None

    ok = []
    for a in acqs:
        r = why_not(a)
        (dropped.append((a.row(), r)) if r else ok.append(a))
    if track is None or direction is None:
        score: dict = {}
        for a in ok:
            if (track is None or a.track == track) and (
                direction is None or a.direction == direction
            ):
                s = score.setdefault((a.track, a.direction), [set(), 0.0])
                s[0].add(a.date)
                s[1] += a.coverage or 0.0
        if not score:
            return StackSelection(
                track,
                direction or "",
                {},
                dropped + [(a.row(), "no geometry") for a in ok],
            )
        (track, direction), _ = max(
            score.items(), key=lambda kv: (len(kv[1][0]), kv[1][1], -(kv[0][0] or 0))
        )
    chosen: dict = {}
    for a in ok:
        if a.track != track or a.direction != direction:
            dropped.append((a.row(), f"other geometry (track {a.track} {a.direction})"))
            continue
        cur = chosen.get(a.date)
        if cur is None or (a.coverage or 0) > (cur.coverage or 0):
            if cur is not None:
                dropped.append((cur.row(), f"same date on {a.platform} covers more"))
            chosen[a.date] = a
        else:
            dropped.append((a.row(), f"same date on {cur.platform} covers more"))
    return StackSelection(track, direction, chosen, dropped)


def check_pair(pre: Acquisition, post: Acquisition) -> None:
    """Refuse a pre/post pair from different geometries (track, pass, mode)."""
    for what in ("track", "direction", "mode"):
        a, b = getattr(pre, what), getattr(post, what)
        if a != b:
            raise ValueError(
                f"pre ({pre.date}) and post ({post.date}) differ in {what}: {a} vs {b}. A ratio "
                "between geometries measures incidence differences, not change; classify each "
                "geometry on its own and combine the extents."
            )
    if pre.date >= post.date:
        raise ValueError(f"pre date {pre.date} is not before post date {post.date}")
