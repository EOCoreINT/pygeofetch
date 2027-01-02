"""
One lon/lat grid for interferograms from different sensors and geometries.

Sentinel-1 interferograms formed by :class:`~pygeofetch.insar.InterferogramGenerator` are in radar geometry;
NISAR GUNW products are on a UTM grid. To compare them side by side, every pixel is given its lon/lat and averaged
onto one regular grid:

* :func:`interferogram_pixels` gives each pixel of a saved pygeofetch interferogram its position on the terrain,
  from the pair's own range-Doppler geometry (saved with the result when it was formed with orbit files) moved to
  the DEM height with :func:`~pygeofetch.insar.topo.terrain_heights`;
* :func:`~pygeofetch.insar.nisar.read_gunw_wrapped` gives NISAR pixels their lon/lat;
* :meth:`MapGrid.bin` averages either onto the grid: per cell the angle of the mean unit phasor (wrapped phase),
  its length (how consistent the phase is in the cell), the mean coherence and the number of pixels.

Example::

    from pygeofetch.insar import MapGrid, interferogram_pixels, aliasing_limit_m_per_yr
    from pygeofetch.insar.nisar import read_gunw_wrapped

    grid = MapGrid(bbox, spacing_m=60)
    s1 = grid.bin(interferogram_pixels("ifg/2026-06-17_2026-06-29", "dem.tif"), sign=-1)
    l = grid.bin(read_gunw_wrapped("NISAR_L2_PR_GUNW_....h5", bbox), sign=-1)
    plt.imshow(s1["phase"], extent=grid.extent, cmap="hsv")

``sign``: pygeofetch forms reference x conj(secondary), so positive phase is motion away from the satellite;
``sign=-1`` shows motion towards the satellite as positive.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

PathLike = Union[str, Path]
_M_PER_DEG = 111_320.0

__all__ = [
    "MapGrid",
    "interferogram_pixels",
    "masked_pixels",
    "merge_pixels",
    "swath_coverage",
    "seam_offset",
    "save_binned",
    "load_binned",
    "aliasing_limit_m_per_yr",
]


def _field(px: Any, name: str):
    if isinstance(px, Mapping):
        return px[name]
    return getattr(px, name)


@dataclass
class MapGrid:
    """A regular lon/lat grid over ``bbox`` (min_lon, min_lat, max_lon, max_lat), north up, with cells of about
    ``spacing_m`` metres (the longitude step is set at the box's central latitude)."""

    bbox: Tuple[float, float, float, float]
    spacing_m: float
    dlon: float = field(init=False)
    dlat: float = field(init=False)
    nx: int = field(init=False)
    ny: int = field(init=False)
    lon: np.ndarray = field(init=False, repr=False)
    lat: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        b = tuple(float(v) for v in self.bbox)
        if not (b[0] < b[2] and b[1] < b[3]):
            raise ValueError(
                f"bbox must be (min_lon, min_lat, max_lon, max_lat), got {self.bbox}"
            )
        if self.spacing_m <= 0:
            raise ValueError("spacing_m must be positive")
        self.bbox = b
        lat0 = 0.5 * (b[1] + b[3])
        self.dlat = self.spacing_m / _M_PER_DEG
        self.dlon = self.spacing_m / (_M_PER_DEG * np.cos(np.radians(lat0)))
        self.nx = int(np.ceil((b[2] - b[0]) / self.dlon))
        self.ny = int(np.ceil((b[3] - b[1]) / self.dlat))
        self.lon = (
            b[0] + (np.arange(self.nx) + 0.5) * self.dlon
        )  # cell centres, west to east
        self.lat = (
            b[3] - (np.arange(self.ny) + 0.5) * self.dlat
        )  # north to south (row 0 = north)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.ny, self.nx

    @property
    def extent(self):
        """``[west, east, south, north]`` for ``matplotlib.pyplot.imshow(..., extent=grid.extent)``."""
        b = self.bbox
        return [b[0], b[0] + self.nx * self.dlon, b[3] - self.ny * self.dlat, b[3]]

    def mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        """Cell-centre lon and lat, each of shape ``(ny, nx)``."""
        return np.meshgrid(self.lon, self.lat)

    def index(self, lon, lat) -> Tuple[np.ndarray, np.ndarray]:
        """Row and column of the cell containing each lon/lat (may be outside ``0..ny-1`` / ``0..nx-1``)."""
        col = np.floor(
            (np.asarray(lon, dtype=np.float64) - self.bbox[0]) / self.dlon
        ).astype(np.int64)
        row = np.floor(
            (self.bbox[3] - np.asarray(lat, dtype=np.float64)) / self.dlat
        ).astype(np.int64)
        return row, col

    def bin(self, pixels: Any, sign: float = 1.0) -> Dict[str, np.ndarray]:
        """Average wrapped-phase pixels onto the grid.

        Args:
            pixels: anything with ``phase`` (radians), ``coherence``, ``lon`` and ``lat`` arrays of one shape, as a
                mapping or as attributes: :func:`interferogram_pixels`, :class:`~pygeofetch.insar.nisar.GUNWWrapped`.
                Pixels with a non-finite value in any of them are ignored.
            sign: +1 or -1, applied to the phase before averaging.

        Returns:
            dict of ``(ny, nx)`` arrays: ``phase`` (angle of the mean unit phasor), ``phase_coherence`` (its length,
            1 = all pixels in the cell agree), ``coherence`` (mean of the input coherence) and ``n`` (pixels per
            cell). Cells without pixels are NaN (``n`` = 0).
        """
        phase = np.asarray(_field(pixels, "phase"), dtype=np.float64)
        coh = np.asarray(_field(pixels, "coherence"), dtype=np.float64)
        lon = np.asarray(_field(pixels, "lon"), dtype=np.float64)
        lat = np.asarray(_field(pixels, "lat"), dtype=np.float64)
        if not (phase.shape == coh.shape == lon.shape == lat.shape):
            raise ValueError(
                f"phase, coherence, lon and lat must have one shape, got "
                f"{phase.shape}, {coh.shape}, {lon.shape}, {lat.shape}"
            )
        ok = np.isfinite(phase) & np.isfinite(coh) & np.isfinite(lon) & np.isfinite(lat)
        row, col = self.index(lon[ok], lat[ok])
        inside = (row >= 0) & (row < self.ny) & (col >= 0) & (col < self.nx)
        flat = (row * self.nx + col)[inside]
        size = self.nx * self.ny
        z = np.exp(1j * float(sign) * phase[ok][inside])
        n = np.bincount(flat, minlength=size).astype(np.float64)
        re_ = np.bincount(flat, weights=z.real, minlength=size)
        im_ = np.bincount(flat, weights=z.imag, minlength=size)
        cs = np.bincount(flat, weights=coh[ok][inside], minlength=size)
        empty = n == 0
        with np.errstate(invalid="ignore", divide="ignore"):
            zm = (re_ + 1j * im_) / n
            mean_coh = cs / n
        shape = self.shape
        return {
            "phase": np.where(empty, np.nan, np.angle(zm)).reshape(shape),
            "phase_coherence": np.where(empty, np.nan, np.abs(zm)).reshape(shape),
            "coherence": np.where(empty, np.nan, mean_coh).reshape(shape),
            "n": n.reshape(shape),
        }

    def bin_values(self, lon, lat, values):
        """Mean of values (e.g. unwrapped phase, displacement, heights) per cell, and pixels per cell.

        Use :meth:`bin` for wrapped phase (averaging wrapped values directly is wrong at the +-pi jump). Non-finite
        values are ignored; cells without values are NaN. Returns ``(mean, n)``, each of shape ``(ny, nx)``.

        Args:
            lon: Longitude of each pixel.
            lat: Latitude of each pixel.
        """
        return _bin_values_impl(self, lon, lat, values)


def _bin_values_impl(grid: "MapGrid", lon, lat, values):
    lon, lat, values = (
        np.asarray(a, dtype=np.float64).ravel() for a in (lon, lat, values)
    )
    ok = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(values)
    row, col = grid.index(lon[ok], lat[ok])
    inside = (row >= 0) & (row < grid.ny) & (col >= 0) & (col < grid.nx)
    flat = (row * grid.nx + col)[inside]
    size = grid.nx * grid.ny
    n = np.bincount(flat, minlength=size).astype(np.float64)
    s = np.bincount(flat, weights=values[ok][inside], minlength=size)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n > 0, s / n, np.nan)
    return mean.reshape(grid.shape), n.reshape(grid.shape)


def interferogram_pixels(
    result: Any, dem: PathLike, trust_pickle: bool = False
) -> Dict[str, Any]:
    """Wrapped phase, coherence and terrain lon/lat of every pixel of a pygeofetch interferogram.

    Args:
        result: an :class:`~pygeofetch.insar.InterferogramResult`, or the folder it was saved to
            (``InterferogramResult.save`` / ``process_pairs``).
        dem: the DEM the positions are moved to (normally the one the interferogram was formed with).
        trust_pickle: passed to ``InterferogramResult.load`` when ``result`` is a folder.

    Returns:
        dict with ``phase`` (radians, angle of the complex interferogram), ``coherence``, ``lon``, ``lat`` (same
        shape) and ``wavelength_m``.

    Raises:
        ValueError: the result holds no geometry (it was formed without orbit files).
    """
    from pygeofetch.insar.interferogram import InterferogramResult

    res = (
        result
        if isinstance(result, InterferogramResult)
        else InterferogramResult.load(result, trust_pickle=trust_pickle)
    )
    lon, lat = res.terrain_lonlat(dem)
    phase = np.angle(np.asarray(res.interferogram)).astype(np.float64)
    phase[~np.isfinite(phase) | (np.abs(np.asarray(res.interferogram)) == 0)] = np.nan
    return {
        "phase": phase,
        "coherence": np.asarray(res.coherence, dtype=np.float64),
        "lon": lon,
        "lat": lat,
        "wavelength_m": float(res.geometry.wavelength_m),
    }


def aliasing_limit_m_per_yr(wavelength_m: float, days: float) -> float:
    """Fastest line-of-sight rate one interferogram can show without ambiguity, in m/yr.

    Neighbouring pixels can differ by at most half a cycle (a quarter wavelength of line-of-sight motion) per pair:
    ``wavelength / 4 / (days / 365.25)``. Sentinel-1, 12 days: 0.42 m/yr; NISAR L-band, 12 days: about 1.8 m/yr.

    Args:
        wavelength_m: Radar wavelength, metres.
    """
    if days <= 0:
        raise ValueError("days must be positive")
    return float(wavelength_m) / 4.0 / (float(days) / 365.25)


# ---------------------------------------------------------------------------------------------------
# several sub-swaths on one grid
def masked_pixels(
    result: Any, dem: PathLike, min_coherence: float = 0.05
) -> Dict[str, np.ndarray]:
    """
    :func:`interferogram_pixels` flattened, with the phase of pixels below ``min_coherence`` set to NaN.

    Pixels at sub-swath edges (IW2 near range, IW1 far range) are not exactly zero but have no valid samples in one
    of the two dates (coherence ~0); :meth:`MapGrid.bin` would average them with full weight.

    Args:
        result: InterferogramResult of the pair.
        dem: DEM file.
    """
    px = interferogram_pixels(result, dem)
    out = {k: np.ravel(px[k]) for k in ("phase", "coherence", "lon", "lat")}
    out["phase"] = np.where(out["coherence"] >= min_coherence, out["phase"], np.nan)
    return out


def merge_pixels(parts) -> Dict[str, np.ndarray]:
    """The pixels of several sub-swaths together: binned, a cell where they overlap averages pixels of both.

    Args:
        parts: Pixel dictionaries, one per sub-swath.
    """
    parts = list(parts)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def swath_coverage(
    binned_a: Dict[str, np.ndarray], binned_b: Dict[str, np.ndarray]
) -> np.ndarray:
    """Per cell: 0 no data, 1 the first sub-swath only, 2 the second only, 3 both (from :meth:`MapGrid.bin`).

    Args:
        binned_a: First sub-swath.
        binned_b: Second sub-swath.
    """
    return np.where(binned_a["n"] > 0, 1, 0) + np.where(binned_b["n"] > 0, 2, 0)


def seam_offset(
    binned_a: Dict[str, np.ndarray], binned_b: Dict[str, np.ndarray]
) -> Dict[str, float]:
    """
    How well two sub-swaths of one pair agree where both fill a cell.

    Returns ``overlap_cells``, ``seam_offset_rad`` (phase of a minus b, weighted by the lower phase consistency
    of the two; near 0 when the sub-swaths are aligned) and ``agreement`` (length of the mean phasor of the
    difference: 1 = identical phase in every overlap cell).

    Args:
        binned_a: First sub-swath, from :meth:`MapGrid.bin`.
        binned_b: Second sub-swath, from :meth:`MapGrid.bin`.
    """
    both = (binned_a["n"] > 0) & (binned_b["n"] > 0)
    weight = np.fmin(binned_a["phase_coherence"], binned_b["phase_coherence"])[both]
    diff = np.exp(1j * (binned_a["phase"][both] - binned_b["phase"][both]))
    return dict(
        overlap_cells=int(both.sum()),
        seam_offset_rad=round(float(np.angle(np.nansum(weight * diff))), 3),
        agreement=round(float(np.abs(np.nanmean(diff))), 3),
    )


_BINNED_FIELDS = ("phase", "phase_coherence", "coherence", "n")


def save_binned(
    path: PathLike, binned: Dict[Tuple[str, str], Dict[str, np.ndarray]]
) -> Optional[Path]:
    """Save ``{(date1, date2): MapGrid.bin(...)}`` to one compressed .npz (nothing is written for an empty dict).

    Args:
        path: File to write (.npz).
        binned: The binned pairs.
    """
    if not binned:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, Any] = {
        f"{a}_{b}__{f}": v[f] for (a, b), v in binned.items() for f in _BINNED_FIELDS
    }
    np.savez_compressed(path, **arrays)
    return path


def load_binned(path: PathLike) -> Dict[Tuple[str, str], Dict[str, np.ndarray]]:
    """Read what :func:`save_binned` wrote; an empty dict if the file is missing.

    Args:
        path: File written by :func:`save_binned`.
    """
    path = Path(path)
    out: Dict[Tuple[str, str], Dict[str, np.ndarray]] = {}
    if not path.exists():
        return out
    with np.load(path) as z:
        for key in {k.rsplit("__", 1)[0] for k in z.files}:
            a, b = key.split("_")
            out[(a, b)] = {f: z[f"{key}__{f}"] for f in _BINNED_FIELDS}
    return out
