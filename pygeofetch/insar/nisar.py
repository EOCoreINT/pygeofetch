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
NISAR_L_BAND_CENTER_FREQUENCY_HZ = (
    1.257e9  # used only when a file does not state its own
)

_GRID = "science/LSAR/GUNW/grids/frequencyA"

__all__ = [
    "GUNWName",
    "GUNWWrapped",
    "GUNWUnwrapped",
    "LineOfSight",
    "select_gunw",
    "latest_per_pair",
    "read_gunw_wrapped",
    "read_gunw_unwrapped",
    "read_gunw_los",
    "sample_radar_grid",
    "troposphere_phase",
]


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
        return int(
            (
                np.datetime64(self.secondary_date) - np.datetime64(self.reference_date)
            ).astype(int)
        )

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
            track, direction, frame = (
                int(parts[i + 2]),
                parts[i + 3].upper(),
                int(parts[i + 4]),
            )
        except (ValueError, IndexError):
            return None
        stamps = re.findall(r"(\d{8})T\d{6}", p.name)
        if direction not in ("A", "D") or len(stamps) < 3:
            return None
        iso = lambda s: f"{s[:4]}-{s[4:6]}-{s[6:]}"  # noqa: E731
        return cls(
            path=p,
            track=track,
            direction=direction,
            frame=frame,
            reference_date=iso(stamps[0]),
            secondary_date=iso(stamps[2]),
        )


def select_gunw(
    files: Sequence[PathLike],
    direction: str,
    track: Optional[int] = None,
    frame: Optional[int] = None,
) -> Tuple[Optional[Tuple[int, int]], List[Path]]:
    """GUNW files of one pass (``"A"``/``"ASCENDING"`` or ``"D"``/``"DESCENDING"``) and one track and frame.

    With ``track`` and ``frame`` both None, the (track, frame) with the most files is taken. Returns
    ``((track, frame), files sorted by name)``, or ``(None, [])`` if no file of that pass is present. Files whose name
    cannot be parsed are ignored.

    Args:
        direction: "A"/"ASCENDING" or "D"/"DESCENDING".
    """
    d = str(direction).upper()[:1]
    parsed = [
        g
        for g in (GUNWName.parse(f) for f in files)
        if g is not None and g.direction == d
    ]
    if track is None or frame is None:
        counts = Counter((g.track, g.frame) for g in parsed)
        if not counts:
            return None, []
        track, frame = counts.most_common(1)[0][0]
    chosen = sorted(
        (g.path for g in parsed if g.track == int(track) and g.frame == int(frame)),
        key=lambda p: p.name,
    )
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


def _find(group, pol: str, name: str):
    """A dataset of ``group/<pol>/name`` or ``group/name`` (product versions differ in where coordinates live)."""
    if pol in group and name in group[pol]:
        return group[pol][name]
    if name in group:
        return group[name]
    raise KeyError(f"{group.name}: no {name!r} in the group or in {pol!r}")


def _read_layers(
    path: PathLike,
    layer: str,
    names: Sequence[str],
    bbox: Sequence[float],
    polarisation: Optional[str],
    margin_m: float,
):
    """Read ``names`` of ``frequencyA/<layer>/<pol>`` over the box; returns (arrays, lon, lat, x, y, pol, epsg, λ)."""
    try:
        import h5py
        from pyproj import Transformer
    except ImportError as exc:
        raise ImportError(
            f"{exc.name} required to read NISAR GUNW products: pip install h5py pyproj"
        ) from exc

    with h5py.File(path, "r") as f:
        g = f[_GRID]
        if layer not in g:
            raise ValueError(f"{Path(path).name}: no {layer!r} layer in the product")
        w = g[layer]
        pols = [k for k in w.keys() if len(k) == 2 and k.isalpha()]
        pol = polarisation.upper() if polarisation else (pols[0] if pols else None)
        if pol not in pols:
            raise ValueError(
                f"{Path(path).name}: polarisation {polarisation!r} not in the product (has {pols})"
            )
        x, y = _find(w, pol, "xCoordinates")[()], _find(w, pol, "yCoordinates")[()]  # type: ignore[arg-type]
        proj = _find(w, pol, "projection")  # type: ignore[arg-type]
        epsg = int(proj.attrs.get("epsg_code", proj[()]))
        to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
        xs, ys = to_utm.transform(
            [bbox[0], bbox[2], bbox[0], bbox[2]], [bbox[1], bbox[1], bbox[3], bbox[3]]
        )
        ci = np.nonzero((x >= min(xs) - margin_m) & (x <= max(xs) + margin_m))[0]
        ri = np.nonzero((y >= min(ys) - margin_m) & (y <= max(ys) + margin_m))[0]
        if ci.size == 0 or ri.size == 0:
            raise ValueError(f"{Path(path).name} does not cover the box {tuple(bbox)}")
        rs, cs = slice(int(ri.min()), int(ri.max()) + 1), slice(
            int(ci.min()), int(ci.max()) + 1
        )
        arrays = {n: (w[pol][n][rs, cs] if n in w[pol] else None) for n in names}
        freq = (
            float(g["centerFrequency"][()])
            if "centerFrequency" in g
            else NISAR_L_BAND_CENTER_FREQUENCY_HZ
        )
    xx, yy = np.meshgrid(x[cs], y[rs])
    lon, lat = Transformer.from_crs(
        f"EPSG:{epsg}", "EPSG:4326", always_xy=True
    ).transform(xx, yy)
    return (
        arrays,
        np.asarray(lon),
        np.asarray(lat),
        x[cs],
        y[rs],
        pol,
        epsg,
        C_LIGHT_M_S / freq,
    )


def read_gunw_wrapped(
    path: PathLike,
    bbox: Sequence[float],
    polarisation: Optional[str] = None,
    margin_m: float = 0.0,
) -> GUNWWrapped:
    """Read the wrapped interferogram and its coherence over ``bbox`` (min_lon, min_lat, max_lon, max_lat).

    Reads ``science/LSAR/GUNW/grids/frequencyA/wrappedInterferogram/<pol>`` (20 m); ``polarisation`` None takes
    the first one present (e.g. ``HH``). Only the rows and columns covering the box (plus ``margin_m``) are read.

    Args:
        path: GUNW file.

    Raises:
        ValueError: the product does not cover the box, or the polarisation is not in the product.
    """
    a, lon, lat, x, y, pol, epsg, lam = _read_layers(
        path,
        "wrappedInterferogram",
        ("wrappedInterferogram", "coherenceMagnitude"),
        bbox,
        polarisation,
        margin_m,
    )
    ifg = a["wrappedInterferogram"]
    phase = np.angle(ifg).astype(np.float64)
    phase[~np.isfinite(ifg) | (np.abs(ifg) == 0)] = np.nan
    coherence = a["coherenceMagnitude"].astype(np.float64)
    coherence[~np.isfinite(phase)] = np.nan
    return GUNWWrapped(
        phase=phase,
        coherence=coherence,
        lon=lon,
        lat=lat,
        wavelength_m=lam,
        polarisation=pol,
        epsg=epsg,
        x=x,
        y=y,
    )


@dataclass
class GUNWUnwrapped:
    """Unwrapped interferogram of a GUNW product over a lon/lat box (see :func:`read_gunw_unwrapped`).

    ``unwrapped`` phase (radians, NaN where invalid), ``coherence``, ``components`` (the unwrapper's connected
    components: phase can be compared only within one component), ``ionosphere`` (the product's ionospheric phase
    screen, radians, or None), and ``lon``/``lat`` of every pixel centre. ``phase`` is the same phase wrapped to
    (-pi, pi], for :meth:`~pygeofetch.insar.mapgrid.MapGrid.bin`. All in the product's own phase convention.
    """

    unwrapped: np.ndarray
    coherence: np.ndarray
    components: np.ndarray
    ionosphere: Optional[np.ndarray]
    lon: np.ndarray
    lat: np.ndarray
    wavelength_m: float
    polarisation: str
    epsg: int
    x: np.ndarray
    y: np.ndarray

    @property
    def phase(self) -> np.ndarray:
        return np.angle(np.exp(1j * self.unwrapped))


def read_gunw_unwrapped(
    path: PathLike,
    bbox: Sequence[float],
    polarisation: Optional[str] = None,
    margin_m: float = 0.0,
    apply_ionosphere: bool = False,
) -> GUNWUnwrapped:
    """Read the unwrapped phase, coherence and connected components of a GUNW product over ``bbox``.

    Reads ``science/LSAR/GUNW/grids/frequencyA/unwrappedInterferogram/<pol>`` (80 m): ``unwrappedPhase``,
    ``coherenceMagnitude``, ``connectedComponents`` and, when present, ``ionospherePhaseScreen``. The phase was
    unwrapped by the NISAR processor; pygeofetch only reads it. Pixels whose connected component is 0 (not assigned)
    or the fill value 255, or whose phase is not finite, are set to NaN. The ionospheric screen is included in the
    product but not applied to it; ``apply_ionosphere=True`` subtracts it. Troposphere and tides are not removed.

    Args:
        path: GUNW file.
        margin_m: Margin added around the box, metres.

    Raises:
        ValueError: the product has no unwrapped layer, does not cover the box, or lacks the polarisation.
    """
    a, lon, lat, x, y, pol, epsg, lam = _read_layers(
        path,
        "unwrappedInterferogram",
        (
            "unwrappedPhase",
            "coherenceMagnitude",
            "connectedComponents",
            "ionospherePhaseScreen",
        ),
        bbox,
        polarisation,
        margin_m,
    )
    unw = a["unwrappedPhase"].astype(np.float64)
    cc = a["connectedComponents"]
    cc = np.zeros(unw.shape, np.int64) + 1 if cc is None else cc.astype(np.int64)
    iono = (
        None
        if a["ionospherePhaseScreen"] is None
        else a["ionospherePhaseScreen"].astype(np.float64)
    )
    bad = ~np.isfinite(unw) | (cc == 0) | (cc == 255)
    if apply_ionosphere:
        if iono is None:
            raise ValueError(f"{Path(path).name}: no ionospherePhaseScreen to apply")
        unw = unw - iono
        bad |= ~np.isfinite(iono)
    unw[bad] = np.nan
    coherence = a["coherenceMagnitude"].astype(np.float64)
    coherence[bad] = np.nan
    return GUNWUnwrapped(
        unwrapped=unw,
        coherence=coherence,
        components=np.where(bad, 0, cc),
        ionosphere=iono,
        lon=lon,
        lat=lat,
        wavelength_m=lam,
        polarisation=pol,
        epsg=epsg,
        x=x,
        y=y,
    )


def latest_per_pair(files: Sequence[PathLike]) -> List[Path]:
    """One file per (track, pass, frame, reference date, secondary date): the last by file name.

    ASF can hold more than one version of the same GUNW pair (reprocessed products); they share track, frame and
    dates and differ later in the name. Without this, a pair is counted, averaged and summed twice.

    Args:
        files: GUNW files.
    """
    best: dict = {}
    for f in files:
        g = GUNWName.parse(f)
        if g is None:
            continue
        key = (g.track, g.direction, g.frame, g.reference_date, g.secondary_date)
        if key not in best or Path(f).name > best[key].name:
            best[key] = Path(f)
    return sorted(
        best.values(), key=lambda p: (GUNWName.parse(p).reference_date, p.name)  # type: ignore[union-attr]
    )


# ---------------------------------------------------------------------------------------------------------------------
# metadata cubes: viewing geometry and phase screens on the radar grid
# ---------------------------------------------------------------------------------------------------------------------
_RADAR_GRID = "science/LSAR/GUNW/metadata/radarGrid"
TROPOSPHERE_LAYERS = (
    "wetTroposphericPhaseScreen",
    "hydrostaticTroposphericPhaseScreen",
)


def sample_radar_grid(path: PathLike, names: Sequence[str], lon, lat, height) -> dict:
    """Values of GUNW metadata cubes at points: ``{name: array}`` of the shape of ``lon``.

    The cubes in ``science/LSAR/GUNW/metadata/radarGrid`` (incidence angle, line-of-sight unit vectors, phase
    screens, ...) are given on a coarse UTM grid at several heights above the ellipsoid; they are interpolated
    linearly in height, y and x, as MintPy's ``prep_nisar`` does. ``height`` is the terrain height of each point in
    metres (a DEM's heights are fine: the cubes change little over the tens of metres between geoid and ellipsoid).
    Points outside the cubes are NaN.

    Args:
        path: GUNW file.
        names: Names of the cubes to sample.
        lat: Latitude of each point.

    Raises:
        KeyError: a name is not a dataset of the product's radar grid.
    """
    try:
        import h5py
        from pyproj import Transformer
        from scipy.interpolate import RegularGridInterpolator
    except ImportError as exc:
        raise ImportError(
            f"{exc.name} required: pip install h5py pyproj scipy"
        ) from exc

    lon, lat, height = (
        np.asarray(a, dtype=np.float64) for a in np.broadcast_arrays(lon, lat, height)
    )
    with h5py.File(path, "r") as f:
        g = f[_RADAR_GRID]
        missing = [n for n in names if n not in g]
        if missing:
            raise KeyError(
                f"{Path(path).name}: no {missing} in {_RADAR_GRID} (has {sorted(g.keys())})"
            )
        x, y, h = (
            g["xCoordinates"][()],
            g["yCoordinates"][()],
            g["heightAboveEllipsoid"][()],
        )
        proj = g["projection"]
        epsg = int(proj.attrs.get("epsg_code", proj[()]))
        cubes = {n: g[n][()].astype(np.float64) for n in names}
    px, py = Transformer.from_crs(
        "EPSG:4326", f"EPSG:{epsg}", always_xy=True
    ).transform(lon, lat)
    axes = [np.asarray(h, float), np.asarray(y, float), np.asarray(x, float)]
    pts = np.column_stack([height.ravel(), np.ravel(py), np.ravel(px)])
    out = {}
    for n, cube in cubes.items():
        ax, vals = list(axes), cube
        for d in range(3):
            if ax[d][0] > ax[d][-1]:
                ax[d] = ax[d][::-1]
                vals = np.flip(vals, axis=d)
        f_ = RegularGridInterpolator(
            tuple(ax), vals, method="linear", bounds_error=False, fill_value=np.nan
        )
        out[n] = f_(pts).reshape(lon.shape)
    return out


@dataclass
class LineOfSight:
    """Viewing geometry at points: ``incidence_deg`` and the unit vector from the ground to the satellite
    (``east``, ``north``, ``up``). A line-of-sight displacement ``d`` (positive = towards the satellite) relates to
    ground motion (E, N, U) as ``d = east*E + north*N + up*U``."""

    incidence_deg: np.ndarray
    east: np.ndarray
    north: np.ndarray
    up: np.ndarray

    @property
    def look_azimuth_deg(self) -> np.ndarray:
        """Direction from the satellite to the ground, degrees clockwise from north."""
        return np.degrees(np.arctan2(-self.east, -self.north)) % 360.0


def read_gunw_los(path: PathLike, lon, lat, height) -> LineOfSight:
    """Line-of-sight geometry of a GUNW product at points, from its metadata cubes.

    ``losUnitVectorX``/``losUnitVectorY`` are the east and north components of the unit vector from the target to
    the sensor (the convention MintPy's ``prep_nisar`` documents); the up component is
    ``sqrt(1 - east^2 - north^2)``. ``height`` as in :func:`sample_radar_grid`.

    Args:
        path: GUNW file.
        lon: Longitude of each point.
        lat: Latitude of each point.
    """
    s = sample_radar_grid(
        path, ("incidenceAngle", "losUnitVectorX", "losUnitVectorY"), lon, lat, height
    )
    e, n = s["losUnitVectorX"], s["losUnitVectorY"]
    up = np.sqrt(np.clip(1.0 - e * e - n * n, 0.0, 1.0))
    return LineOfSight(incidence_deg=s["incidenceAngle"], east=e, north=n, up=up)


def troposphere_phase(path: PathLike, lon, lat, height) -> Optional[np.ndarray]:
    """The product's tropospheric phase screen (wet + hydrostatic, radians) at points, or None when the product does
    not include it. Subtract it from the unwrapped phase to correct the troposphere, as MintPy does.

    Args:
        path: GUNW file.
        lon: Longitude of each point.
        lat: Latitude of each point.
        height: Height of each point, metres.
    """
    try:
        s = sample_radar_grid(path, TROPOSPHERE_LAYERS, lon, lat, height)
    except KeyError:
        return None
    return s[TROPOSPHERE_LAYERS[0]] + s[TROPOSPHERE_LAYERS[1]]
