"""
Range-Doppler terrain correction for Sentinel-1 GRD, without SNAP.

Backward geocoding, the method of SNAP's Range-Doppler Terrain Correction and
ISCE's geo2rdr: for every pixel of the output map grid,

1. take its longitude/latitude and the DEM's ellipsoidal height, and convert
   to an Earth-centred, Earth-fixed position P;
2. find the zero-Doppler time t at which the satellite sees P, the root of
   ``f(t) = V(t) · (P - S(t))``, by Newton iteration (S, V from the orbit);
3. slant range ``R = |P - S(t)|``;
4. GRD line ``= (t - productFirstLineUtcTime) / azimuthTimeInterval``;
   ground range from R with the annotation's slant-to-ground-range polynomial
   (``srgrCoefficients``, interpolated in azimuth time), and GRD sample
   ``= ground range / rangePixelSpacing``;
5. sample the radar image there, bilinear, in linear power.

Sentinel-1 GRD lines are equally spaced in zero-Doppler time, so step 4 is
exact up to the annotation's polynomials. The orbit is the precise (POEORB)
or restituted (RESORB) file from :func:`pygeofetch.core.orbits.get_orbit`, or
the state vectors in the product annotation (``orbit="annotation"``, less
accurate, but needs no download).

Every run also maps the annotation's own geolocation-grid points (whose line,
pixel, latitude, longitude and height ESA's processor computed) and reports
the residuals in pixels, so each product carries its own accuracy check.

Terrain flattening (gamma0 per Small 2011), the local incidence angle and
layover/shadow masks are in :mod:`pygeofetch.sar.rtc`.
"""

from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

SPEED_OF_LIGHT = 299_792_458.0
WGS84_A = 6_378_137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)


def ecef_from_geodetic(lat_deg, lon_deg, h_m) -> np.ndarray:
    """WGS84 geodetic (degrees, metres above the ellipsoid) -> ECEF (..., 3), metres."""
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64))
    lon = np.radians(np.asarray(lon_deg, dtype=np.float64))
    h = np.asarray(h_m, dtype=np.float64)
    sl = np.sin(lat)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl * sl)
    cl = np.cos(lat)
    return np.stack(
        [
            (n + h) * cl * np.cos(lon),
            (n + h) * cl * np.sin(lon),
            (n * (1.0 - WGS84_E2) + h) * sl,
        ],
        axis=-1,
    )


# ── annotation ───────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CoordinateConversion:
    """One ``coordinateConversion`` record (times in s after the first line)."""

    time: float
    sr0: float
    srgr: np.ndarray  # ground range = Σ srgr[i] · (R - sr0)^i
    gr0: float
    grsr: np.ndarray  # slant range  = Σ grsr[i] · (G - gr0)^i


@dataclass
class GRDGeometry:
    """Sentinel-1 GRD image geometry from the product annotation."""

    first_line_time: datetime
    azimuth_time_interval: float  # s per line
    range_pixel_spacing: float  # m per sample (ground range)
    n_lines: int
    n_samples: int
    near_slant_range: float  # m, from imageInformation/slantRangeTime
    conversions: list[CoordinateConversion]
    orbit_times: list[datetime] = field(default_factory=list)
    orbit_positions: Optional[np.ndarray] = None
    orbit_velocities: Optional[np.ndarray] = None
    geolocation_grid: Optional[dict] = (
        None  # arrays: line, pixel, lat, lon, height, incidence
    )
    polarisation: Optional[str] = None
    mission: Optional[str] = None
    pass_direction: Optional[str] = None
    radar_frequency: Optional[float] = None

    def __post_init__(self):
        if not self.conversions:
            raise ValueError(
                "GRD geometry needs at least one coordinateConversion record"
            )
        self.conversions = sorted(self.conversions, key=lambda c: c.time)
        k = max(max(c.srgr.size, c.grsr.size) for c in self.conversions)
        self._ct = np.array([c.time for c in self.conversions])
        self._sr0 = np.array([c.sr0 for c in self.conversions])
        self._gr0 = np.array([c.gr0 for c in self.conversions])
        self._srgr = np.zeros((len(self.conversions), k))
        self._grsr = np.zeros((len(self.conversions), k))
        for i, c in enumerate(self.conversions):
            self._srgr[i, : c.srgr.size] = c.srgr
            self._grsr[i, : c.grsr.size] = c.grsr

    @property
    def wavelength(self) -> Optional[float]:
        return SPEED_OF_LIGHT / self.radar_frequency if self.radar_frequency else None

    def time_of_line(self, line) -> np.ndarray:
        return np.asarray(line, dtype=np.float64) * self.azimuth_time_interval

    def line_of_time(self, t) -> np.ndarray:
        return np.asarray(t, dtype=np.float64) / self.azimuth_time_interval

    def _poly(self, coeffs, origin, x, t):
        """Evaluate the records' polynomials at x, linearly interpolated in t."""
        t = np.asarray(t, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        n = self._ct.size
        if n == 1:
            i0 = np.zeros(t.shape, dtype=int)
            i1, w = i0, np.zeros(t.shape)
        else:
            i0 = np.clip(np.searchsorted(self._ct, t, side="right") - 1, 0, n - 2)
            i1 = i0 + 1
            span = self._ct[i1] - self._ct[i0]
            w = np.clip((t - self._ct[i0]) / span, 0.0, 1.0)

        def horner(i):
            c = coeffs[i]
            u = x - origin[i]
            acc = c[..., -1]
            for j in range(c.shape[-1] - 2, -1, -1):
                acc = acc * u + c[..., j]
            return acc

        return (1.0 - w) * horner(i0) + w * horner(i1)

    def ground_range(self, slant_range, t) -> np.ndarray:
        """Ground range (m) of slant range R (m) at time t (s after the first line)."""
        return self._poly(self._srgr, self._sr0, slant_range, t)

    def slant_range(self, ground_range, t) -> np.ndarray:
        """Slant range (m) of ground range G (m) at time t."""
        return self._poly(self._grsr, self._gr0, ground_range, t)

    def conversion_check(self) -> dict:
        """
        Consistency of the annotation's two polynomials (srgr ∘ grsr = id) over
        the swath, and of grsr(0) with the annotated near slant range, in
        metres; large values mean the polynomials are being misread.
        """
        g = np.linspace(0.0, (self.n_samples - 1) * self.range_pixel_spacing, 64)
        worst = 0.0
        for c in self.conversions:
            t = np.full(g.shape, c.time)
            worst = max(
                worst,
                float(np.max(np.abs(self.ground_range(self.slant_range(g, t), t) - g))),
            )
        near = float(abs(self.slant_range(0.0, self._ct[0]) - self.near_slant_range))
        return {"roundtrip_m": worst, "near_range_m": near}


def _text(root, path, cast=str, required=True):
    el = root.find(path)
    if el is None or el.text is None:
        if required:
            raise ValueError(f"Annotation field missing: {path}")
        return None
    return cast(el.text.strip())


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text.strip().rstrip("Z"))


def _floats(text: str) -> np.ndarray:
    return np.array([float(v) for v in text.split()], dtype=np.float64)


def parse_grd_annotation(xml: bytes | str) -> GRDGeometry:
    """Parse a Sentinel-1 GRD product annotation XML (not calibration/noise)."""
    root = ET.fromstring(xml)
    if root.find(".//coordinateConversion/coordinateConversionList") is None:
        raise ValueError(
            "No coordinateConversionList in the annotation: not a GRD product "
            "(SLC geometry is handled by pygeofetch.insar.annotation)."
        )
    first = _time(
        _text(root, ".//imageAnnotation/imageInformation/productFirstLineUtcTime")
    )
    rel = lambda s: (_time(s) - first).total_seconds()  # noqa: E731

    conversions = []
    for c in root.findall(
        ".//coordinateConversion/coordinateConversionList/coordinateConversion"
    ):
        conversions.append(
            CoordinateConversion(
                time=rel(_text(c, "azimuthTime")),
                sr0=_text(c, "sr0", float),
                srgr=_floats(_text(c, "srgrCoefficients")),
                gr0=_text(c, "gr0", float),
                grsr=_floats(_text(c, "grsrCoefficients")),
            )
        )

    times, pos, vel = [], [], []
    for o in root.findall(".//generalAnnotation/orbitList/orbit"):
        times.append(_time(_text(o, "time")))
        pos.append([_text(o, f"position/{a}", float) for a in "xyz"])
        vel.append([_text(o, f"velocity/{a}", float) for a in "xyz"])

    grid = None
    pts = root.findall(
        ".//geolocationGrid/geolocationGridPointList/geolocationGridPoint"
    )
    if pts:
        grid = {
            k: np.array([_text(p, tag, float) for p in pts])
            for k, tag in [
                ("line", "line"),
                ("pixel", "pixel"),
                ("lat", "latitude"),
                ("lon", "longitude"),
                ("height", "height"),
                ("incidence", "incidenceAngle"),
            ]
        }

    pol = _text(root, ".//adsHeader/polarisation", required=False)
    return GRDGeometry(
        first_line_time=first,
        azimuth_time_interval=_text(
            root, ".//imageAnnotation/imageInformation/azimuthTimeInterval", float
        ),
        range_pixel_spacing=_text(
            root, ".//imageAnnotation/imageInformation/rangePixelSpacing", float
        ),
        n_lines=_text(root, ".//imageAnnotation/imageInformation/numberOfLines", int),
        n_samples=_text(
            root, ".//imageAnnotation/imageInformation/numberOfSamples", int
        ),
        near_slant_range=_text(
            root, ".//imageAnnotation/imageInformation/slantRangeTime", float
        )
        * SPEED_OF_LIGHT
        / 2.0,
        conversions=conversions,
        orbit_times=times,
        orbit_positions=np.array(pos) if pos else None,
        orbit_velocities=np.array(vel) if vel else None,
        geolocation_grid=grid,
        polarisation=pol.upper() if pol else None,
        mission=_text(root, ".//adsHeader/missionId", required=False),
        pass_direction=_text(
            root, ".//generalAnnotation/productInformation/pass", required=False
        ),
        radar_frequency=_text(
            root,
            ".//generalAnnotation/productInformation/radarFrequency",
            float,
            required=False,
        ),
    )


def parse_grd_geometry(product: str | Path, polarisation: str = "VV") -> GRDGeometry:
    """GRD geometry of one polarisation from a ``.SAFE.zip`` or ``.SAFE`` folder."""
    product = Path(product)
    pol = polarisation.lower()

    def pick(names):
        hits = [
            n
            for n in names
            if "/annotation/" in n.replace("\\", "/")
            and n.lower().endswith(".xml")
            and "/calibration/" not in n.replace("\\", "/").lower()
            and "/rfi/" not in n.replace("\\", "/").lower()
            and f"-{pol}-" in Path(n).name.lower()
        ]
        if not hits:
            raise ValueError(
                f"{product.name}: no {polarisation.upper()} product annotation"
            )
        return sorted(hits)[0]

    if product.is_dir():
        names = [str(p.relative_to(product.parent)) for p in product.rglob("*.xml")]
        member = pick(names)
        return parse_grd_annotation((product.parent / member).read_bytes())
    with zipfile.ZipFile(product) as zf:
        return parse_grd_annotation(zf.read(pick(zf.namelist())))


# ── orbit ────────────────────────────────────────────────────────────────


class Orbit:
    """
    ECEF orbit state vectors with interpolation.

    Lagrange interpolation (``order`` nodes, 8 by default, as in ISCE) over
    the state vectors; :meth:`tabulate` samples it densely over the scene for
    fast per-pixel cubic Hermite interpolation.
    """

    def __init__(
        self,
        times: Sequence[datetime],
        positions,
        velocities,
        reference: datetime,
        order: int = 8,
        source: str = "",
    ):
        self.reference = reference
        t = np.array(
            [(ti - reference).total_seconds() for ti in times], dtype=np.float64
        )
        p = np.asarray(positions, dtype=np.float64)
        v = np.asarray(velocities, dtype=np.float64)
        keep = np.concatenate([[True], np.diff(t) > 0])  # drop duplicates
        self.t, self.p, self.v = t[keep], p[keep], v[keep]
        if np.any(np.diff(self.t) <= 0):
            raise ValueError("orbit state vector times are not increasing")
        if self.t.size < order:
            raise ValueError(f"need at least {order} state vectors, got {self.t.size}")
        self.order = order
        self.source = source

    @classmethod
    def from_eof(cls, path, reference: datetime, **kw) -> Orbit:
        from pygeofetch.insar.geolocation import parse_orbit_file

        times, pos, vel = parse_orbit_file(path)
        return cls(times, pos, vel, reference, source=Path(path).name, **kw)

    @classmethod
    def from_geometry(cls, geometry: GRDGeometry, **kw) -> Orbit:
        if geometry.orbit_positions is None:
            raise ValueError("the annotation has no orbit state vectors")
        return cls(
            geometry.orbit_times,
            geometry.orbit_positions,
            geometry.orbit_velocities,
            geometry.first_line_time,
            source="product annotation",
            **kw,
        )

    def lagrange(self, t) -> tuple[np.ndarray, np.ndarray]:
        """Position and velocity at times t (s after reference); for small arrays."""
        t = np.atleast_1d(np.asarray(t, dtype=np.float64))
        if t.min() < self.t[0] or t.max() > self.t[-1]:
            raise ValueError(
                f"time {t.min():.1f}..{t.max():.1f} s outside the orbit "
                f"({self.t[0]:.1f}..{self.t[-1]:.1f} s after {self.reference})"
            )
        k = self.order
        i0 = np.clip(np.searchsorted(self.t, t) - k // 2, 0, self.t.size - k)
        nodes = self.t[i0[:, None] + np.arange(k)]
        pos = np.zeros(t.shape + (3,))
        vel = np.zeros(t.shape + (3,))
        for a in range(k):
            w = np.ones_like(t)
            for b in range(k):
                if a != b:
                    w *= (t - nodes[:, b]) / (nodes[:, a] - nodes[:, b])
            pos += w[:, None] * self.p[i0 + a]
            vel += w[:, None] * self.v[i0 + a]
        return pos, vel

    def tabulate(self, t0: float, t1: float, step: float = 0.1) -> TabulatedOrbit:
        """Dense table of the orbit over [t0, t1] (s), for :class:`TabulatedOrbit`."""
        t0 = max(t0, self.t[0])
        t1 = min(t1, self.t[-1])
        if t1 - t0 < 2 * step:
            raise ValueError("orbit does not cover the scene")
        n = int(math.ceil((t1 - t0) / step)) + 1
        tt = np.linspace(t0, t1, n)
        p, v = self.lagrange(tt)
        h = 1e-2
        lo = np.clip(tt - h, self.t[0], self.t[-1])
        hi = np.clip(tt + h, self.t[0], self.t[-1])
        _, vlo = self.lagrange(lo)
        _, vhi = self.lagrange(hi)
        a = (vhi - vlo) / (hi - lo)[:, None]
        return TabulatedOrbit(tt, p, v, a)


class TabulatedOrbit:
    """Orbit on a dense time grid; cubic Hermite position and velocity."""

    def __init__(self, t, p, v, a):
        self.t, self.p, self.v, self.a = t, p, v, a
        self.step = t[1] - t[0]

    def state(self, t):
        """Position, velocity, acceleration at times t (any shape), ECEF."""
        t = np.asarray(t, dtype=np.float64)
        u = np.clip((t - self.t[0]) / self.step, 0.0, self.t.size - 1 - 1e-9)
        i = u.astype(np.int64)
        s = (u - i)[..., None]
        h = self.step
        s2, s3 = s * s, s * s * s
        h00, h10 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s
        h01, h11 = -2 * s3 + 3 * s2, s3 - s2
        d00, d10 = (6 * s2 - 6 * s) / h, 3 * s2 - 4 * s + 1
        d01, d11 = (-6 * s2 + 6 * s) / h, 3 * s2 - 2 * s
        p0, p1, v0, v1 = self.p[i], self.p[i + 1], self.v[i], self.v[i + 1]
        a0, a1 = self.a[i], self.a[i + 1]
        pos = h00 * p0 + h10 * h * v0 + h01 * p1 + h11 * h * v1
        vel = d00 * p0 + d10 * v0 + d01 * p1 + d11 * v1
        acc = (1 - s) * a0 + s * a1
        return pos, vel, acc

    @property
    def span(self):
        return self.t[0], self.t[-1]


# ── backward geocoding ───────────────────────────────────────────────────


def radar_coordinates(
    lon,
    lat,
    height,
    geometry: GRDGeometry,
    orbit: TabulatedOrbit,
    max_iter: int = 30,
    tol_s: float = 1e-9,
) -> dict:
    """
    Full-scene GRD (line, sample) of ground points (WGS84, ellipsoidal height).

    Returns arrays ``line``, ``sample``, ``time`` (s after the first line),
    ``slant_range`` (m), ``look`` (unit ECEF vectors satellite -> ground) and
    ``valid`` (converged inside the orbit table).
    """
    P = ecef_from_geodetic(lat, lon, height)
    shape = P.shape[:-1]
    t0, t1 = orbit.span
    tc = 0.5 * (t0 + t1)
    Sc, Vc, _ = orbit.state(np.array(tc))
    t = tc + np.einsum("...k,k->...", P - Sc, Vc) / float(Vc @ Vc)
    t = np.where(np.isfinite(t), t, tc)
    for _ in range(max_iter):
        S, V, A = orbit.state(t)
        d = P - S
        f = np.einsum("...k,...k->...", V, d)
        fp = np.einsum("...k,...k->...", A, d) - np.einsum("...k,...k->...", V, V)
        dt = f / fp
        t = np.clip(t - dt, t0, t1)
        if not np.any(np.abs(dt[np.isfinite(dt)]) > tol_s):
            break
    S, V, _ = orbit.state(t)
    d = P - S
    R = np.sqrt(np.einsum("...k,...k->...", d, d))
    resid = (
        np.abs(np.einsum("...k,...k->...", V, d))
        / np.sqrt(np.einsum("...k,...k->...", V, V))
        / np.maximum(R, 1.0)
    )
    valid = np.isfinite(R) & (t > t0) & (t < t1) & (resid < 1e-6)
    gr = geometry.ground_range(R, t)
    return {
        "line": geometry.line_of_time(t),
        "sample": gr / geometry.range_pixel_spacing,
        "time": t,
        "slant_range": R,
        "look": d / np.maximum(R, 1.0)[..., None],
        "valid": valid.reshape(shape),
    }


def geolocation_grid_check(
    geometry: GRDGeometry, orbit: TabulatedOrbit
) -> Optional[dict]:
    """Residuals (pixels) of our mapping at the annotation's geolocation grid."""
    g = geometry.geolocation_grid
    if not g or g["line"].size == 0:
        return None
    rc = radar_coordinates(g["lon"], g["lat"], g["height"], geometry, orbit)
    ok = rc["valid"]
    if not ok.any():
        return None
    dl = np.abs(rc["line"][ok] - g["line"][ok])
    dp = np.abs(rc["sample"][ok] - g["pixel"][ok])
    return {
        "points": int(ok.sum()),
        "line_median_px": float(np.median(dl)),
        "line_max_px": float(dl.max()),
        "pixel_median_px": float(np.median(dp)),
        "pixel_max_px": float(dp.max()),
    }


FOOTPRINT_MARGIN_DEG = 0.02


def footprint_lonlat(
    geometry: GRDGeometry,
    row_offset: int = 0,
    col_offset: int = 0,
    nrows: Optional[int] = None,
    ncols: Optional[int] = None,
    margin_deg: float = FOOTPRINT_MARGIN_DEG,
) -> tuple:
    """
    (west, south, east, north) of a radar window, from the geolocation grid
    points bracketing it, widened by ``margin_deg``: the grid sits at low
    heights, and terrain higher than it is seen farther out in ground range
    (by height / tan(incidence), about 1.7 km per 1000 m at 30°).
    """
    g = geometry.geolocation_grid
    if not g:
        raise ValueError("No geolocation grid in the annotation: pass bounds=")
    nrows = geometry.n_lines - row_offset if nrows is None else nrows
    ncols = geometry.n_samples - col_offset if ncols is None else ncols
    lines, pix = np.unique(g["line"]), np.unique(g["pixel"])
    l0 = lines[max(np.searchsorted(lines, row_offset, "right") - 1, 0)]  # type: ignore[call-overload]
    l1 = lines[min(np.searchsorted(lines, row_offset + nrows), lines.size - 1)]  # type: ignore[call-overload]
    p0 = pix[max(np.searchsorted(pix, col_offset, "right") - 1, 0)]  # type: ignore[call-overload]
    p1 = pix[min(np.searchsorted(pix, col_offset + ncols), pix.size - 1)]  # type: ignore[call-overload]
    sel = (
        (g["line"] >= l0) & (g["line"] <= l1) & (g["pixel"] >= p0) & (g["pixel"] <= p1)
    )
    m = margin_deg
    return (
        float(g["lon"][sel].min()) - m,
        float(g["lat"][sel].min()) - m,
        float(g["lon"][sel].max()) + m,
        float(g["lat"][sel].max()) + m,
    )


def utm_crs_for(lon: float, lat: float) -> str:
    zone = int(math.floor((lon + 180.0) / 6.0)) % 60 + 1
    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


def _bilinear_strict(img, rows, cols):
    """Bilinear sample at fractional (row, col); NaN unless all four
    contributing pixels are finite and inside the image."""
    h, w = img.shape
    out = np.full(np.shape(rows), np.nan)
    if h < 2 or w < 2:
        return out
    inside = (
        np.isfinite(rows)
        & np.isfinite(cols)
        & (rows >= 0)
        & (cols >= 0)
        & (rows <= h - 1)
        & (cols <= w - 1)
    )
    if not inside.any():
        return out
    r, c = rows[inside], cols[inside]
    ri = np.minimum(np.floor(r).astype(np.int64), h - 2)
    ci = np.minimum(np.floor(c).astype(np.int64), w - 2)
    fr, fc = r - ri, c - ci
    out[inside] = (1 - fr) * ((1 - fc) * img[ri, ci] + fc * img[ri, ci + 1]) + fr * (
        (1 - fc) * img[ri + 1, ci] + fc * img[ri + 1, ci + 1]
    )
    return out


def _open_radar(path):
    """Open a radar-geometry raster (no CRS by design) without the warning."""
    import warnings

    import rasterio
    from rasterio.errors import NotGeoreferencedWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        return rasterio.open(path)


def _resolve_dem_height(dem_path: Path, dem_height: str) -> str:
    """'ellipsoid' or 'orthometric' from the argument or the DEM's HEIGHT tag."""
    import rasterio

    with rasterio.open(dem_path) as d:
        dtag = d.tags().get("HEIGHT")
    if dem_height == "auto":
        if dtag not in ("ellipsoidal", "orthometric"):
            raise ValueError(
                f"{dem_path.name} does not say whether its heights are ellipsoidal or "
                "orthometric (no HEIGHT tag). Pass dem_height='ellipsoid' or "
                "'orthometric' (EGM2008, e.g. Copernicus DEM), or make the DEM with "
                "client.dem.get()."
            )
        dem_height = "ellipsoid" if dtag == "ellipsoidal" else "orthometric"
    if dem_height not in ("ellipsoid", "orthometric"):
        raise ValueError(
            f"dem_height must be 'auto', 'ellipsoid' or 'orthometric', got {dem_height!r}"
        )
    return dem_height


def _output_grid(bounds: tuple, resolution: float, crs: Optional[str]):
    """(crs, transform, width, height) of a map grid over lon/lat bounds,
    its origin snapped to multiples of the resolution."""
    from rasterio.transform import Affine
    from rasterio.warp import transform_bounds

    w, s, e, n = bounds
    crs = crs or utm_crs_for(0.5 * (w + e), 0.5 * (s + n))
    left, bottom, right, top = transform_bounds(
        "EPSG:4326", crs, w, s, e, n, densify_pts=21
    )
    left = math.floor(left / resolution) * resolution
    top = math.ceil(top / resolution) * resolution
    width = int(math.ceil((right - left) / resolution))
    height = int(math.ceil((top - bottom) / resolution))
    return crs, Affine(resolution, 0.0, left, 0.0, -resolution, top), width, height


def _surface_block(dem, crs, transform, r0, r1, c0, c1, to_ll, geoid_file=None, halo=0):
    """
    lon, lat and ellipsoidal height at the centres of grid pixels
    [r0-halo, r1+halo) x [c0-halo, c1+halo) of the map grid ``transform``.
    Heights are NaN outside the DEM.
    """
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    res = transform.a
    ra, ca = r0 - halo, c0 - halo
    shape = (r1 - r0 + 2 * halo, c1 - c0 + 2 * halo)
    bt = Affine(
        res,
        0.0,
        transform.c + ca * res,
        0.0,
        transform.e,
        transform.f + ra * transform.e,
    )
    h = np.full(shape, np.nan, dtype=np.float64)
    reproject(
        source=rasterio.band(dem, 1),
        destination=h,
        dst_transform=bt,
        dst_crs=crs,
        dst_nodata=np.nan,
        src_nodata=dem.nodata,
        resampling=Resampling.bilinear,
        tolerance=0,
    )  # exact transformer: GDAL's default approximates to 0.125 px
    cols, rows = np.meshgrid(
        np.arange(shape[1]) + ca + 0.5, np.arange(shape[0]) + ra + 0.5
    )
    x = transform.c + cols * transform.a
    y = transform.f + rows * transform.e
    lon, lat = to_ll.transform(x, y)
    lon, lat = np.asarray(lon), np.asarray(lat)
    if geoid_file is not None:
        from pygeofetch.processing.geoid import geoid_undulation

        h = h + geoid_undulation(lon, lat, geoid_file)
    return lon, lat, h


def geocode_grd(
    radar_path: str | Path,
    geometry: GRDGeometry,
    orbit: Orbit,
    dem_path: str | Path,
    output: str | Path,
    *,
    row_offset: int = 0,
    col_offset: int = 0,
    resolution: float = 10.0,
    crs: Optional[str] = None,
    bounds: Optional[tuple] = None,
    dem_height: str = "auto",
    input_scale: Optional[str] = None,
    out_scale: Optional[str] = None,
    block_rows: int = 256,
    geoid_path=None,
    extra_tags: Optional[dict] = None,
) -> dict:
    """
    Terrain-correct a GRD raster in radar geometry onto a map grid.

    Args:
        radar_path: Raster in GRD radar geometry (lines x samples), e.g. the
                    calibrated output of ``GRDExtractor`` before georeferencing.
                    Its pixel (r, c) is full-scene (row_offset + r, col_offset + c).
        geometry, orbit: From :func:`parse_grd_geometry` and :class:`Orbit`.
        dem_path:   DEM covering the area, any CRS.
        output:     Output GeoTIFF.
        resolution: Output pixel size in metres (default 10).
        crs:        Output CRS; default the UTM zone of the scene centre.
        bounds:     (west, south, east, north) lon/lat of the output; default
                    the radar raster's footprint from the geolocation grid,
                    widened by 0.02° for terrain (see :func:`footprint_lonlat`).
        dem_height: ``"auto"`` reads the DEM's ``HEIGHT`` tag (written by
                    ``client.dem``) and refuses an untagged DEM;
                    ``"ellipsoid"`` or ``"orthometric"`` (EGM2008; converted
                    with the geoid) state it.
        input_scale: ``linear`` / ``amplitude`` / ``db``; default the UNITS tag.
        out_scale:  Scale of the output; default the input's.

    Returns:
        dict of metadata (grid, geolocation-grid check, valid fraction...).
    """
    import rasterio
    from pyproj import Transformer
    from rasterio.windows import Window

    from pygeofetch.processing.sar import _from_power, _resolve_input_scale, _to_power

    radar_path, dem_path, output = Path(radar_path), Path(dem_path), Path(output)
    import warnings

    from rasterio.errors import NotGeoreferencedWarning

    with warnings.catch_warnings():  # radar geometry has no CRS by design
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        scale, scale_source, _ = _resolve_input_scale(
            radar_path, input_scale, "terrain_correct"
        )
    out_scale = out_scale or scale

    dem_height = _resolve_dem_height(dem_path, dem_height)

    with _open_radar(radar_path) as src:
        nrows, ncols = src.height, src.width
        in_tags = src.tags()
        radar_nodata = src.nodata

    def radar_window(r_lo, r_hi, c_lo, c_hi, src):
        """Radar pixels [r_lo, r_hi) x [c_lo, c_hi) in linear power, NaN = no data."""
        raw = src.read(1, window=Window(c_lo, r_lo, c_hi - c_lo, r_hi - r_lo)).astype(
            np.float64
        )
        valid = np.isfinite(raw)
        if radar_nodata is not None and not np.isnan(radar_nodata):
            valid &= raw != radar_nodata
        return _to_power(raw, scale, valid, np)

    # orbit table over the radar raster's time span (+ margin)
    t_lo = geometry.time_of_line(row_offset - 50)
    t_hi = geometry.time_of_line(row_offset + nrows + 50)
    table = orbit.tabulate(float(t_lo) - 5.0, float(t_hi) + 5.0)

    if bounds is None:
        bounds = footprint_lonlat(geometry, row_offset, col_offset, nrows, ncols)
    crs, transform, width, height = _output_grid(bounds, resolution, crs)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

    geoid_file = None
    if dem_height == "orthometric":
        from pygeofetch.processing.geoid import get_geoid_grid

        geoid_file = get_geoid_grid(geoid_path)

    profile = dict(
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=float("nan"),
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        predictor=3,
        BIGTIFF="IF_SAFER",
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    n_valid = n_inside_dem = 0
    with (
        rasterio.open(dem_path) as dem,
        _open_radar(radar_path) as rsrc,
        rasterio.open(output, "w", **profile) as dst,
    ):
        for r0 in range(0, height, block_rows):
            r1 = min(height, r0 + block_rows)
            lon, lat, h = _surface_block(
                dem, crs, transform, r0, r1, 0, width, to_ll, geoid_file
            )
            has_h = np.isfinite(h)
            n_inside_dem += int(has_h.sum())
            out = np.full(h.shape, np.nan)
            if has_h.any():
                rc = radar_coordinates(
                    lon[has_h], lat[has_h], h[has_h], geometry, table
                )
                rr = rc["line"] - row_offset
                cc = rc["sample"] - col_offset
                rr[~rc["valid"]] = np.nan
                ok = (
                    np.isfinite(rr)
                    & np.isfinite(cc)
                    & (rr >= 0)
                    & (cc >= 0)
                    & (rr <= nrows - 1)
                    & (cc <= ncols - 1)
                )
                if ok.any():
                    ra = max(min(int(np.floor(rr[ok].min())), nrows - 2), 0)
                    rb = min(int(np.floor(rr[ok].max())) + 2, nrows)
                    ca = max(min(int(np.floor(cc[ok].min())), ncols - 2), 0)
                    cb = min(int(np.floor(cc[ok].max())) + 2, ncols)
                    img = radar_window(ra, rb, ca, cb, rsrc)
                    vals = np.full(rr.shape, np.nan)
                    vals[ok] = _bilinear_strict(img, rr[ok] - ra, cc[ok] - ca)
                    out[has_h] = vals
            n_valid += int(np.isfinite(out).sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                dst.write(
                    _from_power(out, out_scale, np).astype(np.float32),
                    1,
                    window=Window(0, r0, width, r1 - r0),
                )
        tags = {
            k: v
            for k, v in in_tags.items()
            if k
            not in ("UNITS", "RADAR_ROW_OFFSET", "RADAR_COL_OFFSET", "AOI_BBOX_LONLAT")
        }
        tags.update(extra_tags or {})
        tags.update(
            UNITS={"linear": "linear power", "amplitude": "amplitude", "db": "dB"}[
                out_scale
            ],
            TERRAIN_CORRECTED="range-Doppler (pygeofetch)",
            ORBIT=orbit.source,
            DEM=dem_path.name,
            DEM_HEIGHT=dem_height,
        )
        dst.update_tags(**tags)

    check = geolocation_grid_check(geometry, table)
    if check and max(check["line_max_px"], check["pixel_max_px"]) > 2.0:
        logger.warning(
            "Geolocation-grid residuals up to %.2f lines / %.2f samples: the orbit or "
            "annotation may not match this product.",
            check["line_max_px"],
            check["pixel_max_px"],
        )
    return {
        "crs": str(crs),
        "resolution_m": resolution,
        "width": width,
        "height": height,
        "bounds_lonlat": tuple(float(v) for v in bounds),
        "valid_pixels": n_valid,
        "dem_pixels": n_inside_dem,
        "input_scale": scale,
        "input_scale_source": scale_source,
        "output_scale": out_scale,
        "dem_height": dem_height,
        "geoid_grid": str(geoid_file) if geoid_file else None,
        "orbit_source": orbit.source,
        "geolocation_grid_check": check,
        "conversion_check_m": geometry.conversion_check(),
    }


def time_to_datetime(geometry: GRDGeometry, t: float) -> datetime:
    return geometry.first_line_time + timedelta(seconds=float(t))
