"""
NISAR L2 GUNW products: file names, selecting one track and frame, and reading the wrapped interferogram.

GUNW (Geocoded Unwrapped Interferogram) products are made by the NISAR project from pairs of consecutive
acquisitions and distributed by ASF; find and fetch them with::

    from pygeofetch.models.search_query import SearchQuery
    items = client.search(SearchQuery(bbox=aoi, start_date=..., end_date=..., provider_filters={
        "alaska_satellite_facility": {"api_params": {
            "dataset": "NISAR", "processingLevel": "GUNW", "productionConfiguration": "PR"}}}),
        providers=["alaska_satellite_facility"])

This module then works on the downloaded ``.h5`` files::

    from pygeofetch.insar import nisar

    key, files = nisar.select_gunw(paths, "A")          # the ascending track/frame with most products
    w = nisar.read_gunw_wrapped(files[0], bbox)         # phase, coherence, lon/lat of every 20 m pixel in bbox
    nisar.GUNWName.parse(files[0]).reference_date

NISAR is left-looking (Sentinel-1 is right-looking). The wavelength is read from each file's ``centerFrequency``.
Requires ``h5py`` and ``pyproj``.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
C_LIGHT_M_S = 299_792_458.0
NISAR_L_BAND_CENTER_FREQUENCY_HZ = 1.257e9  # used only when a file does not state its own

_GRID = "science/LSAR/GUNW/grids/frequencyA"

__all__ = ["GUNWName", "GUNWWrapped", "select_gunw", "read_gunw_wrapped"]


@dataclass(frozen=True)
class GUNWName:
    """Fields of a NISAR L2 GUNW file name (``NISAR_L2_PR_GUNW_<cycle>_<track>_<A|D>_<frame>_..._<times>_...``)."""

    path: Path
    track: int
    direction: str  # "A" or "D"
    frame: int
    reference_date: str
    secondary_date: str

    @property
    def days(self) -> int:
        """Days between the two acquisitions."""
        return int((np.datetime64(self.secondary_date) - np.datetime64(self.reference_date)).astype(int))

    @classmethod
    def parse(cls, path: PathLike) -> Optional["GUNWName"]:
        """Parse a GUNW file name or path; None if it is not one.

        The track, pass and frame follow ``GUNW_<cycle>_``; the reference date is the first timestamp and the
        secondary date the third (each acquisition has a start and an end time).
        """
        p = Path(path)
        parts = p.name.split("_")
        try:
            i = parts.index("GUNW")
            track, direction, frame = int(parts[i + 2]), parts[i + 3].upper(), int(parts[i + 4])
        except (ValueError, IndexError):
            return None
        stamps = re.findall(r"(\d{8})T\d{6}", p.name)
        if direction not in ("A", "D") or len(stamps) < 3:
            return None
        iso = lambda s: f"{s[:4]}-{s[4:6]}-{s[6:]}"  # noqa: E731
        return cls(path=p, track=track, direction=direction, frame=frame,
                   reference_date=iso(stamps[0]), secondary_date=iso(stamps[2]))


def select_gunw(files: Sequence[PathLike], direction: str, track: Optional[int] = None,
                frame: Optional[int] = None) -> Tuple[Optional[Tuple[int, int]], List[Path]]:
    """GUNW files of one pass (``"A"``/``"ASCENDING"`` or ``"D"``/``"DESCENDING"``) and one track and frame.

    With ``track`` and ``frame`` both None, the (track, frame) with the most files is taken. Returns
    ``((track, frame), files sorted by name)``, or ``(None, [])`` if no file of that pass is present. Files whose name
    cannot be parsed are ignored.
    """
    d = str(direction).upper()[:1]
    parsed = [g for g in (GUNWName.parse(f) for f in files) if g is not None and g.direction == d]
    if track is None or frame is None:
        counts = Counter((g.track, g.frame) for g in parsed)
        if not counts:
            return None, []
        track, frame = counts.most_common(1)[0][0]
    chosen = sorted((g.path for g in parsed if g.track == int(track) and g.frame == int(frame)), key=lambda p: p.name)
    return (int(track), int(frame)), chosen


@dataclass
class GUNWWrapped:
    """Wrapped interferogram of a GUNW product over a lon/lat box (see :func:`read_gunw_wrapped`).

    ``phase`` (radians, NaN where the product has no data), ``coherence``, and ``lon``/``lat`` of every pixel centre
    on the product's own UTM grid, in the product's own phase convention.
    """

    phase: np.ndarray
    coherence: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    wavelength_m: float
    polarisation: str
    epsg: int
    x: np.ndarray
    y: np.ndarray


def read_gunw_wrapped(path: PathLike, bbox: Sequence[float], polarisation: Optional[str] = None,
                      margin_m: float = 0.0) -> GUNWWrapped:
    """Read the wrapped interferogram and its coherence over ``bbox`` (min_lon, min_lat, max_lon, max_lat).

    Reads ``science/LSAR/GUNW/grids/frequencyA/wrappedInterferogram/<pol>``; ``polarisation`` None takes the first
    one present (e.g. ``HH``). Only the rows and columns covering the box (plus ``margin_m``) are read.

    Raises:
        ValueError: the product does not cover the box, or the polarisation is not in the product.
    """
    try:
        import h5py
        from pyproj import Transformer
    except ImportError as exc:
        raise ImportError(f'{exc.name} required to read NISAR GUNW products: pip install h5py pyproj') from exc

    with h5py.File(path, "r") as f:
        g = f[_GRID]
        w = g["wrappedInterferogram"]
        pols = [k for k in w.keys() if len(k) == 2 and k.isalpha()]
        pol = polarisation.upper() if polarisation else (pols[0] if pols else None)
        if pol not in pols:
            raise ValueError(f"{Path(path).name}: polarisation {polarisation!r} not in the product (has {pols})")
        x, y = w["xCoordinates"][()], w["yCoordinates"][()]
        proj = w["projection"]
        epsg = int(proj.attrs.get("epsg_code", proj[()]))
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        xs, ys = to_utm.transform([bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]])
        ci = np.nonzero((x >= min(xs) - margin_m) & (x <= max(xs) + margin_m))[0]
        ri = np.nonzero((y >= min(ys) - margin_m) & (y <= max(ys) + margin_m))[0]
        if ci.size == 0 or ri.size == 0:
            raise ValueError(f"{Path(path).name} does not cover the box {tuple(bbox)}")
        rs, cs = slice(int(ri.min()), int(ri.max()) + 1), slice(int(ci.min()), int(ci.max()) + 1)
        ifg = w[pol]["wrappedInterferogram"][rs, cs]
        coh = w[pol]["coherenceMagnitude"][rs, cs]
        freq = float(g["centerFrequency"][()]) if "centerFrequency" in g else NISAR_L_BAND_CENTER_FREQUENCY_HZ
    xx, yy = np.meshgrid(x[cs], y[rs])
    lon, lat = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True).transform(xx, yy)
    phase = np.angle(ifg).astype(np.float64)
    phase[~np.isfinite(ifg) | (np.abs(ifg) == 0)] = np.nan
    coherence = coh.astype(np.float64)
    coherence[~np.isfinite(phase)] = np.nan
    return GUNWWrapped(phase=phase, coherence=coherence, lon=np.asarray(lon), lat=np.asarray(lat),
                       wavelength_m=C_LIGHT_M_S / freq, polarisation=pol, epsg=epsg, x=x[cs], y=y[rs])
