"""
Sentinel-1 SLC scenes with only the bursts an AOI needs: read from the archive's own zip, written as a local zip
that the rest of pygeofetch reads like a full download.

Why this works, and its limits
------------------------------
* ASF serves each scene as one zip (about 5 GB) that answers HTTP range requests, so its table of contents and the
  annotation files can be read on their own (:class:`pygeofetch.utils.remote_zip.RemoteFile`, with the Earthdata
  login stored for pygeofetch).
* Each sub-swath image inside it (``measurement/*.tiff``, 1.2–1.6 GB) is deflate-compressed, so it cannot be entered
  in the middle: it is streamed from its start and the stream is stopped after the last row the AOI crop reads.
  For an AOI in the middle of a scene that is about half of each needed image, VV only, and none of the other
  images (about 0.8 GB per date for Vienna instead of 4.9 GB).
* The image's tag table and its ground control points (GCPs) sit at the end of that stream, which is never
  reached. The TIFF is written anew instead: the streamed rows at their own row numbers, zeros after them, and a
  tag table built here, with the GCPs taken from the annotation's geolocation grid (the same 210 points; checked on
  a real scene: equal to 6e-14 degrees, the rounding of the XML's decimals).
* Every row keeps its row number, so burst ``b`` stays at rows ``b*L … (b+1)*L-1``: the annotation, ESD, deburst
  and :meth:`~pygeofetch.insar.SLCExtractor.extract_scene` work unchanged. Before stopping, the rows the
  extractor's crop will read are computed with the same function it uses
  (:func:`pygeofetch.insar.extraction.aoi_crop_window`), with the caller's margins.
* The zip's CRC covers a whole image, so it cannot be checked when the stream stops early; the written image is
  checked for its size and row count instead. Images of sub-swaths or polarisations not asked for are left out
  (their annotation files are kept).
* A burst subset must not be used as a full scene: rows after the fetched bursts are zero. The zip carries
  ``pygeofetch_bursts.json`` (what was fetched, from which address); :func:`burst_subset_info` reads it.

Usage::

    from pygeofetch.insar.burst_access import plan_scene_bursts, fetch_scene_bursts
    plan = plan_scene_bursts(url, AOI, subswaths=("IW1", "IW2"), azimuth_margin_px=200)
    print(plan)                                    # bursts, rows and the estimated download per sub-swath
    zip_path = fetch_scene_bursts(plan, "data/slc_zip")
"""

from __future__ import annotations

import json
import logging
import re
import struct
import time
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

logger = logging.getLogger("pygeofetch.insar.burst_access")

PathLike = Union[str, Path]
INFO_MEMBER = "pygeofetch_bursts.json"
ASF_SLC_URL = "https://datapool.asf.alaska.edu/SLC/{platform}/{name}.zip"

__all__ = [
    "SwathPlan",
    "ScenePlan",
    "asf_scene_url",
    "plan_scene_bursts",
    "fetch_scene_bursts",
    "burst_subset_info",
    "gcps_from_annotation",
]

# TIFF field types
_SHORT, _LONG, _DOUBLE, _ASCII = 3, 4, 12, 2
_TYPE_SIZE = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 11: 4, 12: 8, 16: 8}


def asf_scene_url(product_name: str) -> str:
    """ASF download address of a Sentinel-1 SLC (``S1A_IW_SLC__…``, with or without ``-SLC`` / ``.zip``).

    Args:
        product_name: Sentinel-1 SLC product name.
    """
    name = re.sub(r"(-SLC)?(\.zip)?$", "", Path(product_name).name)
    platform = {"S1A": "SA", "S1B": "SB", "S1C": "SC", "S1D": "SD"}[name[:3]]
    return ASF_SLC_URL.format(platform=platform, name=name)


# ---------------------------------------------------------------------------------------------------------
# what to fetch
# ---------------------------------------------------------------------------------------------------------
@dataclass
class SwathPlan:
    """One sub-swath image of a scene, and how much of it is needed."""

    subswath: str
    measurement: str  # member name in the zip
    annotation: str
    width: int
    height: int
    lines_per_burst: int
    n_bursts: int
    crop_rows: Tuple[int, int]  # [first, last+1) rows the extractor's crop reads
    rows_needed: (
        int  # rows streamed: up to the end of the burst holding the crop's last row
    )
    bursts: List[int]  # 0-based bursts the crop touches
    compressed_bytes: int  # the whole image, compressed in the zip
    raw_bytes: int  # the whole image, uncompressed

    @property
    def estimated_download(self) -> int:
        """Compressed bytes up to the last needed row (the image's compression ratio taken as even)."""
        return int(
            self.compressed_bytes * min(1.0, (self.rows_needed + 1) / self.height)
        )


@dataclass
class ScenePlan:
    """The bursts of one scene an AOI needs, per sub-swath, before any pixel is downloaded."""

    url: str
    name: str
    polarisation: str
    aoi: Tuple[float, float, float, float]
    swaths: Dict[str, SwathPlan]
    scene_bytes: int
    other_members: List[str] = field(
        default_factory=list
    )  # copied as they are (annotation, manifest, ...)

    @property
    def estimated_download(self) -> int:
        return sum(s.estimated_download for s in self.swaths.values())

    def __repr__(self) -> str:
        parts = [
            f"{s.subswath} bursts {s.bursts[0] + 1}–{s.bursts[-1] + 1} of {s.n_bursts} "
            f"(~{s.estimated_download / 1e9:.2f} GB)"
            for s in self.swaths.values()
        ]
        return (
            f"ScenePlan({self.name[:32]}…, {self.polarisation}: "
            + "; ".join(parts)
            + f"; ~{self.estimated_download / 1e9:.2f} of {self.scene_bytes / 1e9:.2f} GB)"
        )


def gcps_from_annotation(xml: Union[str, bytes]):
    """The image's GCPs as rasterio ``GroundControlPoint``\\ s, from the annotation's geolocation grid.

    ESA writes these same points as the TIFF's tiepoints (pixel, line → longitude, latitude, height).

    Args:
        xml: Content of the annotation XML.
    """
    from rasterio.control import GroundControlPoint

    if isinstance(xml, bytes):
        xml = xml.decode()
    pts = re.findall(
        r"<geolocationGridPoint>.*?<line>(\d+)</line>\s*<pixel>(\d+)</pixel>\s*<latitude>([^<]+)</latitude>"
        r"\s*<longitude>([^<]+)</longitude>\s*<height>([^<]+)</height>",
        xml,
        re.S,
    )
    if len(pts) < 4:
        raise ValueError(
            f"annotation has {len(pts)} geolocation grid points, need at least 4"
        )
    return [
        GroundControlPoint(
            row=float(line), col=float(pixel), x=float(lon), y=float(lat), z=float(h)
        )
        for line, pixel, lat, lon, h in pts
    ]


def _annotation_numbers(xml: str) -> Tuple[int, int, int, int]:
    def first(tag):
        m = re.search(rf"<{tag}>(\d+)</{tag}>", xml)
        if not m:
            raise ValueError(f"annotation has no <{tag}>")
        return int(m.group(1))

    n_bursts = len(re.findall(r"<burst>\s*<azimuthTime>", xml))
    return (
        first("numberOfSamples"),
        first("numberOfLines"),
        first("linesPerBurst"),
        n_bursts,
    )


def _members(
    zf: zipfile.ZipFile, kind: str, swath: str, pol: str
) -> Optional[zipfile.ZipInfo]:
    ext = "tiff" if kind == "measurement" else "xml"
    pat = re.compile(
        rf"/{kind}/s1[a-d]-{swath.lower()}-slc-{pol.lower()}-[^/]*\.{ext}$"
    )
    found = [i for i in zf.infolist() if pat.search(i.filename)]
    return found[0] if found else None


def plan_scene_bursts(
    url: str,
    aoi: Sequence[float],
    subswaths: Sequence[str] = ("IW1", "IW2"),
    polarisation: str = "VV",
    azimuth_margin_px: float = 200.0,
    margin_frac: float = 0.15,
    session: Any = None,
) -> ScenePlan:
    """
    Which bursts of each sub-swath the AOI crop needs, from the scene's annotation only (a few MB read).

    Args:
        url: the scene's zip (:func:`asf_scene_url`).
        aoi: (min_lon, min_lat, max_lon, max_lat).
        azimuth_margin_px, margin_frac: the margins the crop will use, as passed to
            :meth:`~pygeofetch.insar.SLCExtractor.extract_scene` / ``extract_consistent_stack`` (their defaults:
            1000 and 200 lines; 0.15). Rows are fetched up to the end of the burst holding the crop's last row.
        session: a logged-in session (default: :func:`~pygeofetch.providers.alaska_satellite_facility.earthdata_session`).
        subswaths: Sub-swaths to plan for.

    Raises:
        ValueError: a sub-swath or polarisation is not in the scene, or the AOI misses a sub-swath.
    """
    from pygeofetch.insar.extraction import aoi_crop_window
    from pygeofetch.utils.remote_zip import RemoteFile

    session = session or _default_session()
    box: Tuple[float, float, float, float] = (
        float(aoi[0]),
        float(aoi[1]),
        float(aoi[2]),
        float(aoi[3]),
    )
    remote = RemoteFile(url, session)
    with zipfile.ZipFile(remote) as zf:
        swaths: Dict[str, SwathPlan] = {}
        for sw in subswaths:
            meas, ann = _members(zf, "measurement", sw, polarisation), _members(
                zf, "annotation", sw, polarisation
            )
            if meas is None or ann is None:
                raise ValueError(
                    f"{Path(url).name}: no {sw} {polarisation} image/annotation in the scene"
                )
            xml = zf.read(ann).decode()
            width, height, lpb, n_bursts = _annotation_numbers(xml)
            found = aoi_crop_window(
                gcps_from_annotation(xml),
                width,
                height,
                box,
                margin_frac,
                azimuth_margin_px,
            )
            if found is None:
                raise ValueError(f"{Path(url).name}: the AOI misses {sw}")
            window, _ = found
            r0, r1 = int(window.row_off), int(window.row_off + window.height)
            last = (r1 - 1) // lpb
            swaths[sw.upper()] = SwathPlan(
                subswath=sw.upper(),
                measurement=meas.filename,
                annotation=ann.filename,
                width=width,
                height=height,
                lines_per_burst=lpb,
                n_bursts=n_bursts,
                crop_rows=(r0, r1),
                rows_needed=min(height, (last + 1) * lpb),
                bursts=list(range(r0 // lpb, last + 1)),
                compressed_bytes=meas.compress_size,
                raw_bytes=meas.file_size,
            )
        others = [
            i.filename
            for i in zf.infolist()
            if "/measurement/" not in i.filename and not i.is_dir()
        ]
    name = re.sub(r"\.zip$", "", url.rsplit("/", 1)[-1])
    return ScenePlan(url, name, polarisation.upper(), box, swaths, remote.size, others)


# ---------------------------------------------------------------------------------------------------------
# fetching and writing
# ---------------------------------------------------------------------------------------------------------
class _CountingSession:
    """Wraps a session to count the bytes its range requests return."""

    def __init__(self, session):
        self._s, self.bytes, self.requests = session, 0, 0

    def get(self, *args, **kwargs):
        r = self._s.get(*args, **kwargs)
        self.requests += 1
        if r.status_code == 206 and not kwargs.get("stream"):
            self.bytes += len(r.content)
        return r


def _ifd_entries(head: bytes, offset: int) -> Dict[int, Tuple[int, int, int]]:
    (n,) = struct.unpack("<H", head[offset : offset + 2])
    out = {}
    for k in range(n):
        tag, typ, cnt, val = struct.unpack(
            "<HHII", head[offset + 2 + 12 * k : offset + 14 + 12 * k]
        )
        out[tag] = (typ, cnt, val)
    return out


def _tag_bytes(head: bytes, entry: Tuple[int, int, int]) -> bytes:
    typ, cnt, val = entry
    size = _TYPE_SIZE[typ] * cnt
    return struct.pack("<I", val)[:size] if size <= 4 else head[val : val + size]


class _TiffLayout:
    """Where the pixel rows of an ESA/GDAL Sentinel-1 measurement TIFF start, from its first bytes.

    These files start with a placeholder tag table (strip offsets all 0) and keep the real one after the pixels;
    the rows (one strip each, uncompressed complex int16) follow the placeholder's last value. The header's
    pointer to the real table confirms the position: it must be the end of the rows (to a 2-byte word).
    """

    def __init__(self, head: bytes, width: int, height: int):
        if head[:4] != b"II*\x00":
            raise ValueError("not a little-endian classic TIFF")
        (real_ifd,) = struct.unpack("<I", head[4:8])
        tags = _ifd_entries(head, 8)
        if tags[256][2] != width or tags[257][2] != height:
            raise ValueError(
                f"TIFF is {tags[256][2]} x {tags[257][2]}, annotation says {width} x {height}"
            )
        if (
            tags[258][2] != 32
            or tags[259][2] != 1
            or tags[339][2] != 5
            or tags[278][2] != 1
        ):
            raise ValueError(
                "unexpected sample layout (want uncompressed complex int16, one row per strip)"
            )
        ends = [8 + 2 + 12 * len(tags) + 4]
        for t, e in tags.items():
            size = _TYPE_SIZE[e[0]] * e[1]
            if size > 4:
                ends.append(e[2] + size)
        self.row_bytes = 4 * width
        self.data_start = max(ends)
        if len(head) < self.data_start:
            raise IndexError(
                f"need the first {self.data_start} bytes, have {len(head)}"
            )
        gap = real_ifd - (self.data_start + height * self.row_bytes)
        if gap not in (0, 1):
            raise ValueError(
                f"pixel rows do not end where the tag table starts (gap {gap} bytes)"
            )
        self.geokeys = {
            t: (tags[t][0], tags[t][1], _tag_bytes(head, tags[t]))
            for t in (34735, 34736, 34737)
            if t in tags
        }
        self.width, self.height = width, height


def _tiff_tail(layout: _TiffLayout, gcps, data_end: int) -> Tuple[bytes, int]:
    """The tag table (and its arrays) written after the pixels, for a file whose rows start at ``data_start``."""
    n = layout.height
    offsets = [layout.data_start + i * layout.row_bytes for i in range(n)]
    counts = [layout.row_bytes] * n
    tie = []
    for g in gcps:
        tie += [g.col, g.row, 0.0, g.x, g.y, g.z]
    entries = [
        (256, _LONG, 1, struct.pack("<I", layout.width)),
        (257, _LONG, 1, struct.pack("<I", layout.height)),
        (258, _SHORT, 1, struct.pack("<H", 32)),
        (259, _SHORT, 1, struct.pack("<H", 1)),
        (262, _SHORT, 1, struct.pack("<H", 1)),
        (273, _LONG, n, struct.pack(f"<{n}I", *offsets)),
        (277, _SHORT, 1, struct.pack("<H", 1)),
        (278, _SHORT, 1, struct.pack("<H", 1)),
        (279, _LONG, n, struct.pack(f"<{n}I", *counts)),
        (284, _SHORT, 1, struct.pack("<H", 1)),
        (339, _SHORT, 1, struct.pack("<H", 5)),
        (33922, _DOUBLE, len(tie), struct.pack(f"<{len(tie)}d", *tie)),
    ] + [(t, typ, cnt, raw) for t, (typ, cnt, raw) in sorted(layout.geokeys.items())]
    entries.sort()
    ifd_at = data_end + (data_end % 2)
    table = 2 + 12 * len(entries) + 4
    extra_at = ifd_at + table
    head: List[bytes] = [struct.pack("<H", len(entries))]
    extra: List[bytes] = []
    for tag, typ, cnt, raw in entries:
        if len(raw) <= 4:
            head.append(struct.pack("<HHI", tag, typ, cnt) + raw.ljust(4, b"\0"))
        else:
            pos = extra_at + sum(len(x) for x in extra)
            head.append(struct.pack("<HHII", tag, typ, cnt, pos))
            extra.append(raw + (b"\0" if len(raw) % 2 else b""))
    head.append(struct.pack("<I", 0))
    return (b"\0" if data_end % 2 else b"") + b"".join(head) + b"".join(extra), ifd_at


def _write_image(
    remote_zip: zipfile.ZipFile, swath: SwathPlan, out: zipfile.ZipFile, chunk: int
) -> int:
    """Stream ``swath``'s image up to its last needed row and write it, full size, into ``out``. Returns rows."""
    info = remote_zip.getinfo(swath.measurement)
    gcps = gcps_from_annotation(remote_zip.read(swath.annotation))
    member = zipfile.ZipInfo(swath.measurement, date_time=info.date_time)
    member.compress_type = zipfile.ZIP_DEFLATED
    with remote_zip.open(
        info
    ) as src:  # closed before its end on purpose: zipfile checks the CRC only at the end
        head = src.read(1 << 14)
        while (
            True
        ):  # read only as far as the placeholder tag table and its values (about 108 kB in ESA files)
            try:
                layout = _TiffLayout(head, swath.width, swath.height)
                break
            except (struct.error, KeyError, IndexError):
                more = src.read(len(head))
                if not more or len(head) > 1 << 24:
                    raise
                head += more
        data_end = layout.data_start + swath.height * layout.row_bytes
        tail, ifd_at = _tiff_tail(layout, gcps, data_end)
        stop = layout.data_start + swath.rows_needed * layout.row_bytes
        with out.open(member, "w", force_zip64=True) as dst:
            dst.write(
                b"II*\x00" + struct.pack("<I", ifd_at) + b"\0" * (layout.data_start - 8)
            )
            pos, buf = len(head), head[layout.data_start : stop]
            dst.write(buf)
            written = layout.data_start + len(buf)
            while written < stop:
                b = src.read(min(chunk, stop - pos))
                if not b:
                    raise OSError(
                        f"{swath.measurement}: stream ended at byte {pos}, before row {swath.rows_needed}"
                    )
                pos += len(b)
                dst.write(b)
                written += len(b)
            zeros = b"\0" * min(chunk, 16 << 20)
            while (
                written < data_end
            ):  # rows after the needed bursts: zero (deflates to almost nothing)
                k = min(len(zeros), data_end - written)
                dst.write(zeros[:k])
                written += k
            dst.write(tail)
    return swath.rows_needed


def fetch_scene_bursts(
    plan: ScenePlan,
    out_dir: PathLike,
    session: Any = None,
    chunk_size: int = 8 << 20,
    overwrite: bool = False,
) -> Path:
    """
    Write ``<out_dir>/<scene>.zip``: the scene's annotation and other small files as they are, and the planned
    sub-swath images with rows up to their last needed burst and zeros after it.

    An existing zip for the same plan (same sub-swaths, rows and polarisation) is kept unless ``overwrite``.
    The file is written to ``.part`` and renamed when complete. Returns its path.

    Args:
        session: Signed-in HTTP session. None creates one.
        chunk_size: Bytes read per request.
    """
    from pygeofetch.utils.remote_zip import RemoteFile

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{plan.name}.zip"
    wanted = {s.subswath: s.rows_needed for s in plan.swaths.values()}
    if target.exists() and not overwrite:
        info = burst_subset_info(target)
        if (
            info
            and info.get("rows_needed") == wanted
            and info.get("polarisation") == plan.polarisation
        ):
            logger.info("%s: burst subset already on disk", target.name)
            return target
        raise FileExistsError(
            f"{target} exists and is not this burst subset (pass overwrite=True to replace it)"
        )

    counting = _CountingSession(session or _default_session())
    t0 = time.time()
    part = target.with_suffix(".zip.part")
    with (
        zipfile.ZipFile(RemoteFile(plan.url, counting, chunk_size=chunk_size)) as zf,
        zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as out,
    ):
        for name in plan.other_members:
            member = zf.getinfo(name)
            out.writestr(
                zipfile.ZipInfo(name, date_time=member.date_time),
                zf.read(member),
                zipfile.ZIP_DEFLATED,
            )
        for swath in plan.swaths.values():
            ts = time.time()
            _write_image(zf, swath, out, chunk_size)
            logger.info(
                "%s %s: rows 0–%d of %d (bursts to %d of %d) in %.0f s",
                plan.name[:32],
                swath.subswath,
                swath.rows_needed,
                swath.height,
                swath.bursts[-1] + 1,
                swath.n_bursts,
                time.time() - ts,
            )
        record = dict(
            source=plan.url,
            polarisation=plan.polarisation,
            aoi=list(plan.aoi),
            rows_needed=wanted,
            swaths={k: asdict(v) for k, v in plan.swaths.items()},
            downloaded_bytes=counting.bytes,
            scene_bytes=plan.scene_bytes,
            seconds=round(time.time() - t0, 1),
            note="rows after rows_needed are zero: not a full scene",
        )
        out.writestr(INFO_MEMBER, json.dumps(record, indent=1))
    _check_written(part, plan)
    part.replace(target)
    logger.info(
        "%s: %.2f GB downloaded of %.2f GB (%.0f s)",
        target.name,
        counting.bytes / 1e9,
        plan.scene_bytes / 1e9,
        time.time() - t0,
    )
    return target


def _check_written(path: Path, plan: ScenePlan) -> None:
    """Each written image opens with the planned size and GCPs, and its last needed row holds data."""
    import numpy as np
    import rasterio
    from rasterio.windows import Window

    for s in plan.swaths.values():
        with rasterio.open(f"/vsizip/{{{path}}}/{s.measurement}") as src:
            if (src.width, src.height) != (s.width, s.height) or len(src.gcps[0]) < 4:
                raise OSError(
                    f"{path.name}: {s.subswath} image written wrongly ({src.width} x {src.height})"
                )
            row = src.read(1, window=Window(0, s.rows_needed - 1, s.width, 1))
            if not np.any(row):
                raise OSError(
                    f"{path.name}: {s.subswath} row {s.rows_needed - 1} is empty after writing"
                )


def burst_subset_info(zip_path: PathLike) -> Optional[Dict[str, Any]]:
    """What :func:`fetch_scene_bursts` recorded in a zip, or None for a full scene (or an unreadable file).

    Args:
        zip_path: Zip to inspect.
    """
    try:
        with zipfile.ZipFile(zip_path) as zf:
            if INFO_MEMBER not in zf.namelist():
                return None
            return json.loads(zf.read(INFO_MEMBER))
    except (OSError, zipfile.BadZipFile, ValueError):
        return None


def _default_session():
    from pygeofetch.providers.alaska_satellite_facility import earthdata_session

    return earthdata_session()
