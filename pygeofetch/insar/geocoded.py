"""
Geocoded interferograms formed by other processors, read onto pygeofetch's grids.

pygeofetch forms Sentinel-1 interferograms itself. Interferograms of other sensors, or from other processors, can
be read and compared on the same :class:`~pygeofetch.insar.mapgrid.MapGrid` when they are geocoded: as GeoTIFFs
(``phase.tif``, ``coherence.tif``, ``los.tif``) or in ISCE2's geocoded layout (``insar/*.unw.geo``, ``*.cor.geo``,
``*.los.geo``, e.g. ALOS-2 pairs from ``alos2App``)::

    from pygeofetch.insar import MapGrid, read_geocoded_pair

    pair = read_geocoded_pair("ifg/LD/2023-07-12_2023-08-09", bbox)
    pair.unwrapped, pair.phase, pair.coherence, pair.los_enu, pair.wavelength_m
    MapGrid(bbox, 60).bin(pair, sign=-1)

Only reading: nothing here runs another processor or needs one installed.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np

logger = logging.getLogger("pygeofetch.insar.geocoded")

PathLike = Union[str, Path]

__all__ = ["GeocodedPair", "read_geocoded_pair"]


@dataclass
class GeocodedPair:
    """A geocoded interferogram inside a box: ``unwrapped`` and wrapped ``phase`` (radians), ``coherence``, pixel ``lon``/``lat``,
    ``incidence_deg``/``azimuth_deg`` and the unit ground-to-satellite vector ``los_enu`` (east, north, up), all over
    the valid pixels only (1-D). ``coherence_source`` says which file and band the coherence came from.
    """

    reference_date: str
    secondary_date: str
    unwrapped: np.ndarray
    coherence: np.ndarray
    lon: np.ndarray
    lat: np.ndarray
    incidence_deg: np.ndarray
    azimuth_deg: np.ndarray
    wavelength_m: Optional[float]
    looks: Optional[int]
    coherence_source: str

    @property
    def phase(self) -> np.ndarray:
        """Wrapped phase (radians), for :meth:`~pygeofetch.insar.mapgrid.MapGrid.bin`."""
        return np.angle(np.exp(1j * self.unwrapped))

    @property
    def los_enu(self) -> np.ndarray:
        i, a = np.radians(self.incidence_deg), np.radians(self.azimuth_deg)
        return np.stack([-np.sin(i) * np.sin(a), np.sin(i) * np.cos(a), np.cos(i)], -1)

    @property
    def days(self) -> int:
        return int(
            (
                np.datetime64(self.secondary_date) - np.datetime64(self.reference_date)
            ).astype(int)
        )


def _first(folder: Path, patterns: Sequence[str]) -> Optional[Path]:
    for pat in patterns:
        hits = sorted(
            p
            for p in folder.glob(pat)
            if not p.name.endswith((".xml", ".vrt", ".hdr", ".aux.xml"))
            and "_msk" not in p.name
        )
        if hits:
            return hits[0]
    return None


def _open_path(path: Path) -> Path:
    vrt = Path(str(path) + ".vrt")
    return vrt if vrt.exists() else path


def _read_box(path: Path, band: int, bbox: Sequence[float]):
    import rasterio
    from rasterio.windows import from_bounds

    with rasterio.open(_open_path(path)) as src:
        win = (
            from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
        )
        b = min(band, src.count) if band > 0 else src.count
        return src.read(b, window=win, boundless=True, fill_value=0).astype(
            float
        ), src.window_transform(win)


def _wavelength(folder: Path, default: Optional[float]) -> Optional[float]:
    for x in folder.glob("*.track.xml"):
        m = re.search(
            r'name="radarwavelength">\s*<value>\s*([0-9.eE+-]+)',
            x.read_text(errors="replace"),
            re.I,
        )
        if m:
            return float(m.group(1))
    return default


def _looks(folder: Path) -> Optional[int]:
    for f in folder.glob("insar/*rlks_*alks*"):
        m = re.search(r"(\d+)rlks_(\d+)alks", f.name)
        if m:
            return int(m.group(1)) * int(m.group(2))
    return None


def _coherence(folder: Path, shape, bbox, fallback: Optional[float]):
    """The first file and band that looks like coherence (5th-95th percentile in 0-1, median below 0.97): ISCE2
    writes several ``*cor*`` files, some two-band (amplitude, coherence), and a filtered-phase estimate that is
    near 1 everywhere."""
    import rasterio

    cands = sorted(
        p
        for p in folder.glob("insar/*cor*.geo")
        if not p.name.endswith((".xml", ".vrt", ".hdr"))
    )
    cands += [p for p in [folder / "coherence.tif"] if p.exists()]
    for f in cands:
        try:
            with rasterio.open(_open_path(f)) as src:
                count = src.count
        except Exception:
            continue
        for b in range(count, 0, -1):
            v, _ = _read_box(f, b, bbox)
            x = v[np.isfinite(v) & (v != 0)]
            if v.shape != tuple(shape) or x.size < 100:
                continue
            p5, med, p95 = np.percentile(x, [5, 50, 95])
            if p5 >= 0 and p95 <= 1.0 + 1e-6 and med < 0.97:
                return v, f"{f.name} band {b}"
    if fallback is None:
        raise ValueError(
            f"{folder}: no file or band looks like coherence; pass coherence_fallback to use a constant"
        )
    logger.warning(
        "%s: no coherence band found; using the constant %s", folder, fallback
    )
    return np.full(tuple(shape), float(fallback)), f"constant {fallback}"


def read_geocoded_pair(
    folder: PathLike,
    bbox: Sequence[float],
    coherence_fallback: Optional[float] = None,
    wavelength_m: Optional[float] = None,
    min_pixels: int = 50,
) -> Optional[GeocodedPair]:
    """Read one geocoded interferogram formed by another processor, over ``bbox``, from its folder ``<date1>_<date2>``.

    Two layouts are read:

    * GeoTIFFs ``phase.tif`` (radians, band 1, unwrapped or wrapped), ``coherence.tif`` and ``los.tif`` (band 1
      incidence, band 2 azimuth of the ground-to-satellite vector from north, anticlockwise);
    * ISCE2's geocoded products (``alos2App``, ``topsApp``): ``insar/filt_*.unw.geo`` (phase in band 2), its
      ``*cor*.geo`` files and ``insar/*.los.geo``, with the wavelength from ``*.track.xml`` and the looks from the
      file names.

    pygeofetch only reads these files; it does not run the processor that made them. The coherence is taken from
    the first file and band whose values look like coherence (5th-95th percentile within 0-1, median below 0.97):
    ISCE2 writes several ``*cor*`` files, one of them from the filtered phase and near 1 everywhere. When none
    does, the read fails unless ``coherence_fallback`` gives a constant. ``wavelength_m`` is used when the folder
    does not state one (e.g. ``alos2.ALOS2_WAVELENGTH_M``). Returns None when the folder name holds no dates, a
    product is missing, or fewer than ``min_pixels`` pixels are valid.
    """
    from rasterio.transform import xy

    folder = Path(folder)
    parts = folder.name.split("_")
    try:
        d1, d2 = (str(np.datetime64(x, "D")) for x in parts[:2])
    except (ValueError, IndexError):
        return None
    unw = _first(folder, ["insar/filt_*.unw.geo", "phase.tif"])
    los = _first(folder, ["insar/*.los.geo", "los.tif"])
    if not (unw and los):
        return None
    ph, tr = _read_box(unw, 2 if unw.suffix == ".geo" else 1, bbox)
    co, src = _coherence(folder, ph.shape, bbox, coherence_fallback)
    inc, _ = _read_box(los, 1, bbox)
    az, _ = _read_box(los, 2, bbox)
    ok = np.isfinite(ph) & np.isfinite(co) & (co > 0) & (ph != 0) & (inc > 0)
    if ok.sum() < min_pixels:
        return None
    rows, cols = np.nonzero(ok)
    lon, lat = xy(tr, rows, cols, offset="center")
    return GeocodedPair(
        reference_date=d1,
        secondary_date=d2,
        unwrapped=ph[ok],
        coherence=co[ok],
        lon=np.asarray(lon),
        lat=np.asarray(lat),
        incidence_deg=inc[ok],
        azimuth_deg=az[ok],
        wavelength_m=_wavelength(folder, wavelength_m),
        looks=_looks(folder),
        coherence_source=src,
    )
