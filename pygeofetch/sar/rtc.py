"""
Radiometric terrain flattening, local incidence angle and layover/shadow
masks for Sentinel-1 GRD (no SNAP).

Terrain flattening follows Small (2011), "Flattening Gamma: Radiometric
Terrain Correction for SAR Imagery", IEEE TGRS 49(8):

    gamma0_T = beta0 * A_beta / A_gamma

* ``A_gamma`` of a radar pixel is the area of the terrain it sees, each
  facet projected onto the plane perpendicular to the line of sight. It is
  simulated: every facet of a DEM grid finer than the output (``oversample``)
  is located in the radar image (backward geocoding, as in
  :mod:`pygeofetch.sar.geocoding`) and its projected area spread over its
  footprint there. Several slopes seen at the same range (layover) add up,
  slopes facing away add nothing. Outside layover the sum is divided by the
  simulated coverage of the pixel (exactly 1 in theory), which removes the
  error of sampling the terrain with discrete facets.
* ``A_beta`` is the radar pixel's area in the slant plane: its slant-range
  extent times its azimuth extent (from the orbit and the annotation's range
  polynomials, on the ellipsoid).

On flat ground ``A_beta / A_gamma = tan(incidence)``, so gamma0_T equals the
ellipsoid gamma0 there.

Layover and shadow (codes as OPERA RTC-S1: 0 clear, 1 shadow, 2 layover,
3 both, 255 no data):

* layover: the radar pixel is reached by more than one stretch of terrain.
  The simulation counts how many times each radar pixel is covered (the
  facets' radar-plane areas, ``|det J|``, add up to 1 where one surface maps
  there, to 2 or more in layover); a map pixel is in layover where that count
  exceeds 1.5. Both the slope that folds over and the ground it overlays are
  flagged.
* shadow: the line of sight from the satellite to the point is blocked. A
  facet facing away from the sensor is in shadow; so is a point farther from
  the sensor than the nearest surface along the same ray (same zero-Doppler
  time and look angle: a z-buffer), where rays are folded.

The local incidence angle is the angle between the terrain normal (from the
DEM at the output resolution) and the direction to the satellite.
"""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

from pygeofetch.sar import geocoding as geo

logger = logging.getLogger(__name__)

MASK_CLEAR, MASK_SHADOW, MASK_LAYOVER, MASK_LAYOVER_SHADOW, MASK_NODATA = (
    0,
    1,
    2,
    3,
    255,
)
LAYOVER_COVERAGE = 1.5  # times a radar pixel is covered, above which it is layover
MIN_AREA_RATIO = 0.02  # A_gamma / A_beta below which gamma0_T is not computed
_MEMMAP_PIXELS = 20_000_000  # accumulators larger than this go to disk


# ── geometry helpers ─────────────────────────────────────────────────────


def _dot(a, b):
    return np.einsum("...k,...k->...", a, b)


def _unit(a):
    return a / np.linalg.norm(a, axis=-1)[..., None]


def geodetic_from_ecef(P) -> tuple:
    """Latitude, longitude (degrees) and ellipsoidal height (m) of ECEF points."""
    P = np.asarray(P, dtype=np.float64)
    x, y, z = P[..., 0], P[..., 1], P[..., 2]
    a, e2 = geo.WGS84_A, geo.WGS84_E2
    p = np.hypot(x, y)
    lat = np.arctan2(z, p * (1.0 - e2))
    for _ in range(6):
        n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - n
        lat = np.arctan2(z, p * (1.0 - e2 * n / (n + h)))
    n = a / np.sqrt(1.0 - e2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(np.arctan2(y, x)), h


def ground_point(t, slant_range, height, orbit: geo.TabulatedOrbit, max_iter: int = 12):
    """
    Forward geolocation: the ECEF point at ellipsoidal ``height`` seen at
    zero-Doppler time ``t`` and ``slant_range``, right of the track (as
    Sentinel-1). Solved in the zero-Doppler plane, by Newton iteration on the
    look angle.
    """
    t = np.asarray(t, dtype=np.float64)
    R = np.broadcast_to(np.asarray(slant_range, dtype=np.float64), t.shape)
    h = np.broadcast_to(np.asarray(height, dtype=np.float64), t.shape)
    S, V, _ = orbit.state(t)
    v = _unit(V)
    up = _unit(S - _dot(S, v)[..., None] * v)
    right = _unit(np.cross(v, up))
    down = -up

    def point(phi):
        return S + R[..., None] * (
            np.cos(phi)[..., None] * down + np.sin(phi)[..., None] * right
        )

    rs = np.linalg.norm(S, axis=-1)
    _, _, hs = geodetic_from_ecef(S)
    r_ground = rs - hs + h  # local radius at the height, a start value
    c = np.clip((rs**2 + R**2 - r_ground**2) / (2 * rs * R), -1.0, 1.0)
    phi = np.arccos(c)
    for _ in range(max_iter):
        f = geodetic_from_ecef(point(phi))[2] - h
        d = 1e-6
        fp = (geodetic_from_ecef(point(phi + d))[2] - h - f) / d
        step = f / fp
        phi = phi - step
        if np.all(np.abs(step) < 1e-12):
            break
    return point(phi)


class BetaArea:
    """
    A_beta (m²) of radar pixels: slant-range extent times azimuth extent,
    the latter the ellipsoid distance between consecutive lines at the same
    sample, perpendicular to the line of sight. Smooth; evaluated on a node
    grid over the radar window and interpolated.

    Also fits the look angle at the satellite as a function of sample, so a
    look angle can be expressed as a fractional "sample" of flat ground
    (:meth:`look_index`), the axis of the shadow z-buffer.
    """

    def __init__(
        self,
        geometry: geo.GRDGeometry,
        orbit: geo.TabulatedOrbit,
        row_offset: int,
        col_offset: int,
        nrows: int,
        ncols: int,
        nodes=(9, 17),
    ):
        self.lines = np.linspace(row_offset, row_offset + max(nrows - 1, 1), nodes[0])
        self.samples = np.linspace(col_offset, col_offset + max(ncols - 1, 1), nodes[1])
        L, Sm = np.meshgrid(self.lines, self.samples, indexing="ij")
        dg = geometry.range_pixel_spacing
        dt = geometry.azimuth_time_interval
        t = geometry.time_of_line(L)
        g = Sm * dg
        R = geometry.slant_range(g, t)
        dR = geometry.slant_range(g + 0.5 * dg, t) - geometry.slant_range(
            g - 0.5 * dg, t
        )
        P0 = ground_point(t, R, 0.0, orbit)
        P1 = ground_point(t + dt, geometry.slant_range(g, t + dt), 0.0, orbit)
        S0, _, _ = orbit.state(t)
        u = _unit(P0 - S0)
        az = P1 - P0
        az = az - _dot(az, u)[..., None] * u
        self.a_beta = np.linalg.norm(az, axis=-1) * dR
        alpha = np.arccos(np.clip(_dot(u, -_unit(S0)), -1.0, 1.0))
        self._look_poly = np.polynomial.Polynomial.fit(alpha.ravel(), Sm.ravel(), 3)

    def __call__(self, line, sample):
        li = np.interp(line, self.lines, np.arange(self.lines.size))
        si = np.interp(sample, self.samples, np.arange(self.samples.size))
        i = np.minimum(np.floor(li).astype(int), self.lines.size - 2)
        j = np.minimum(np.floor(si).astype(int), self.samples.size - 2)
        fi, fj = li - i, si - j
        a = self.a_beta
        return (1 - fi) * ((1 - fj) * a[i, j] + fj * a[i, j + 1]) + fi * (
            (1 - fj) * a[i + 1, j] + fj * a[i + 1, j + 1]
        )

    def look_index(self, alpha):
        """Look angle (rad, from geocentric nadir) as a fractional flat-ground sample."""
        return self._look_poly(alpha)


def look_angle(look, S):
    """Angle (rad) between the line of sight (satellite -> ground) and nadir."""
    return np.arccos(np.clip(_dot(look, -_unit(S)), -1.0, 1.0))


def _surface(lon, lat, h, geometry, orbit):
    """
    Per-node geometry of a haloed block (halo 1): radar coordinates, the area
    vector of each interior node's cell (central differences; up = outward),
    the direction to the satellite. Returns a dict of interior arrays.
    """
    rc = geo.radar_coordinates(
        lon, lat, np.where(np.isfinite(h), h, 0.0), geometry, orbit
    )
    P = geo.ecef_from_geodetic(lat, lon, h)
    east = 0.5 * (P[1:-1, 2:] - P[1:-1, :-2])
    north = 0.5 * (P[:-2, 1:-1] - P[2:, 1:-1])
    area = np.cross(east, north)  # |area| = cell area, direction = outward normal
    look = rc["look"][1:-1, 1:-1]
    to_sat = -look
    R = rc["slant_range"]
    S = P - R[..., None] * rc["look"]
    ok = rc["valid"] & np.isfinite(h)
    ok_c = ok[1:-1, 1:-1] & ok[1:-1, 2:] & ok[1:-1, :-2] & ok[2:, 1:-1] & ok[:-2, 1:-1]
    return {
        "rc": rc,
        "area": area,
        "to_sat": to_sat,
        "S": S[1:-1, 1:-1],
        "lat": lat[1:-1, 1:-1],
        "lon": lon[1:-1, 1:-1],
        "ok": ok_c,
    }


def _jacobian(a, b):
    """|det d(a, b)/d(col, row)| at interior nodes, central differences."""
    da_c = 0.5 * (a[1:-1, 2:] - a[1:-1, :-2])
    da_r = 0.5 * (a[2:, 1:-1] - a[:-2, 1:-1])
    db_c = 0.5 * (b[1:-1, 2:] - b[1:-1, :-2])
    db_r = 0.5 * (b[2:, 1:-1] - b[:-2, 1:-1])
    return np.abs(da_c * db_r - da_r * db_c)


def _box_weights(x, width, k):
    """Overlap of [x - width/2, x + width/2] with pixel k's [k - 1/2, k + 1/2],
    as a fraction of the interval (bilinear weights for width 1)."""
    lo, hi = x - 0.5 * width, x + 0.5 * width
    return np.maximum(np.minimum(hi, k + 0.5) - np.maximum(lo, k - 0.5), 0.0) / width


MAX_FOOTPRINT_PX = 4.0


def _splat(acc, r, c, v, wr=None, wc=None):
    """
    Add v at fractional (r, c) of acc, spread over a footprint ``wr`` x ``wc``
    pixels (box; default 1 x 1, i.e. bilinear weights). With each facet's
    own footprint, neighbouring facets tile the radar plane and the sums are
    free of the aliasing a point splat shows when facets are not an integer
    fraction of a pixel apart. Facets up to a footprint outside the window
    still give their share to the edge pixels.
    """
    h, w = acc.shape
    wr = np.ones_like(r) if wr is None else np.clip(wr, 1e-3, MAX_FOOTPRINT_PX)
    wc = np.ones_like(c) if wc is None else np.clip(wc, 1e-3, MAX_FOOTPRINT_PX)
    m = 0.5 * MAX_FOOTPRINT_PX + 1
    ok = (
        np.isfinite(r)
        & np.isfinite(c)
        & np.isfinite(v)
        & np.isfinite(wr)
        & np.isfinite(wc)
        & (r > -m)
        & (c > -m)
        & (r < h - 1 + m)
        & (c < w - 1 + m)
    )
    if not ok.any():
        return
    r, c, v, wr, wc = r[ok], c[ok], v[ok], wr[ok], wc[ok]
    nr = int(np.ceil(wr.max())) + 1
    nc = int(np.ceil(wc.max())) + 1
    r0 = np.floor(r - 0.5 * wr + 0.5).astype(np.int64)  # first pixel touched
    c0 = np.floor(c - 0.5 * wc + 0.5).astype(np.int64)
    r_lo, r_hi = int(r0.min()), int(r0.max()) + nr
    c_lo, c_hi = int(c0.min()), int(c0.max()) + nc
    bw = c_hi - c_lo
    size = (r_hi - r_lo) * bw
    tot = np.zeros(size)
    wrows = [_box_weights(r, wr, r0 + i) for i in range(nr)]
    wcols = [_box_weights(c, wc, c0 + j) for j in range(nc)]
    base = (r0 - r_lo) * bw + (c0 - c_lo)
    for i in range(nr):
        for j in range(nc):
            wgt = wrows[i] * wcols[j]
            sel = wgt > 0
            if sel.any():
                tot += np.bincount(
                    base[sel] + i * bw + j, weights=wgt[sel] * v[sel], minlength=size
                )
    tot = tot.reshape(r_hi - r_lo, bw)
    a0, a1 = max(r_lo, 0), min(r_hi, h)
    b0, b1 = max(c_lo, 0), min(c_hi, w)
    if a1 > a0 and b1 > b0:
        acc[a0:a1, b0:b1] += tot[a0 - r_lo : a1 - r_lo, b0 - c_lo : b1 - c_lo].astype(
            acc.dtype
        )


def _zmin(acc, r, c, v, wr, wc):
    """acc = min(acc, v) over every pixel a footprint wr x wc at (r, c) touches."""
    h, w = acc.shape
    wr = np.clip(wr, 1e-3, MAX_FOOTPRINT_PX)
    wc = np.clip(wc, 1e-3, MAX_FOOTPRINT_PX)
    ok = (
        np.isfinite(r)
        & np.isfinite(c)
        & np.isfinite(v)
        & np.isfinite(wr)
        & np.isfinite(wc)
    )
    r, c, v, wr, wc = r[ok], c[ok], v[ok], wr[ok], wc[ok]
    if not r.size:
        return
    r0 = np.floor(r - 0.5 * wr + 0.5).astype(np.int64)
    c0 = np.floor(c - 0.5 * wc + 0.5).astype(np.int64)
    r1 = np.floor(r + 0.5 * wr + 0.5).astype(np.int64)  # last pixel touched
    c1 = np.floor(c + 0.5 * wc + 0.5).astype(np.int64)
    v = v.astype(acc.dtype)
    for i in range(int((r1 - r0).max()) + 1):
        for j in range(int((c1 - c0).max()) + 1):
            ri, cj = r0 + i, c0 + j
            sel = (ri <= r1) & (cj <= c1) & (ri >= 0) & (ri < h) & (cj >= 0) & (cj < w)
            if sel.any():
                np.minimum.at(acc, (ri[sel], cj[sel]), v[sel])


def _footprint(a):
    """Extent (pixels) of each interior node's cell along coordinate a."""
    return 0.5 * np.abs(a[1:-1, 2:] - a[1:-1, :-2]) + 0.5 * np.abs(
        a[2:, 1:-1] - a[:-2, 1:-1]
    )


def _bilinear(img, rows, cols):
    """Bilinear sample of an accumulator; NaN outside it."""
    return geo._bilinear_strict(img, rows, cols)


def _alloc(shape, dtype, fill, work: Path, name: str):
    if shape[0] * shape[1] > _MEMMAP_PIXELS:
        a = np.lib.format.open_memmap(
            work / f"{name}.npy", mode="w+", dtype=dtype, shape=shape
        )
        a[:] = fill
        return a
    return np.full(shape, fill, dtype=dtype)


# ── simulation (pass 1) ──────────────────────────────────────────────────


class RadarSimulation:
    """Accumulators over the radar window (rows x cols of the radar raster)."""

    def __init__(self, nrows, ncols, work: Path):
        self.a_gamma = _alloc((nrows, ncols), np.float32, 0.0, work, "a_gamma")
        self.cover_range = _alloc((nrows, ncols), np.float32, 0.0, work, "cover_range")
        self.cover_look = _alloc((nrows, ncols), np.float32, 0.0, work, "cover_look")
        self.nearest = _alloc((nrows, ncols), np.float32, np.inf, work, "nearest")


def simulate(
    geometry,
    orbit,
    beta_area: BetaArea,
    dem,
    crs,
    transform,
    width,
    height,
    to_ll,
    geoid_file,
    row_offset,
    col_offset,
    nrows,
    ncols,
    work: Path,
    block_rows: int = 256,
) -> RadarSimulation:
    """Spread every DEM facet of the grid (transform, width, height) into the
    radar window: projected area, range and look-angle coverage, z-buffer."""
    sim = RadarSimulation(nrows, ncols, work)
    for r0 in range(0, height, block_rows):
        r1 = min(height, r0 + block_rows)
        lon, lat, h = geo._surface_block(
            dem, crs, transform, r0, r1, 0, width, to_ll, geoid_file, halo=1
        )
        s = _surface(lon, lat, h, geometry, orbit)
        rc, ok = s["rc"], s["ok"]
        if not ok.any():
            continue
        line = rc["line"] - row_offset
        samp = rc["sample"] - col_offset
        alpha = look_angle(
            rc["look"],
            geo.ecef_from_geodetic(lat, lon, np.nan_to_num(h))
            - rc["slant_range"][..., None] * rc["look"],
        )
        lidx = beta_area.look_index(alpha) - col_offset
        proj = np.maximum(_dot(s["area"], s["to_sat"]), 0.0)
        cov_r = _jacobian(line, samp)
        cov_l = _jacobian(line, lidx)
        lc, sc, ic = line[1:-1, 1:-1], samp[1:-1, 1:-1], lidx[1:-1, 1:-1]
        bad = ~ok
        for arr in (proj, cov_r, cov_l):
            arr[bad] = np.nan
        wl, ws, wi = _footprint(line), _footprint(samp), _footprint(lidx)
        _splat(sim.a_gamma, lc, sc, proj, wl, ws)
        _splat(sim.cover_range, lc, sc, cov_r, wl, ws)
        _splat(sim.cover_look, lc, ic, cov_l, wl, wi)
        Rc = np.where(ok, rc["slant_range"][1:-1, 1:-1], np.nan)
        _zmin(sim.nearest, lc, ic, Rc, wl, wi)
    return sim


# ── output (pass 2) ──────────────────────────────────────────────────────


def geocode_rtc(
    radar_path,
    geometry: geo.GRDGeometry,
    orbit: geo.Orbit,
    dem_path,
    output,
    *,
    flatten: bool = True,
    mask_output=None,
    lia_output=None,
    anf_output=None,
    row_offset: int = 0,
    col_offset: int = 0,
    resolution: float = 10.0,
    crs: Optional[str] = None,
    bounds: Optional[tuple] = None,
    dem_height: str = "auto",
    input_scale: Optional[str] = None,
    out_scale: Optional[str] = None,
    oversample: int = 1,
    block_rows: int = 256,
    geoid_path=None,
    extra_tags: Optional[dict] = None,
) -> dict:
    """
    Terrain-correct a GRD raster in radar geometry, with terrain flattening
    and/or the geometry layers.

    Args:
        radar_path: Radar-geometry raster. With ``flatten=True`` it must hold
                    beta0 (CALIBRATION tag ``beta0``).
        flatten:    Write gamma0_T = beta0 * A_beta / A_gamma (Small 2011);
                    False: write the input values, geocoded (as
                    :func:`~pygeofetch.sar.geocoding.geocode_grd`).
        mask_output: Layover/shadow mask GeoTIFF (uint8, 0/1/2/3, 255 nodata).
        lia_output: Local incidence angle GeoTIFF (degrees).
        anf_output: Area normalisation factor A_beta / A_gamma (gamma0_T / beta0).
        oversample: DEM facets per output pixel along each axis for the area
                    simulation (default 1: the output grid; 2 resolves
                    layover and shadow edges more finely, at 4x the cost).

    The other arguments are those of :func:`~pygeofetch.sar.geocoding.geocode_grd`.

    Returns:
        dict of metadata, as geocode_grd's plus ``mask_counts``.
    """
    import warnings

    import rasterio
    from pyproj import Transformer
    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.transform import Affine
    from rasterio.windows import Window

    from pygeofetch.processing.sar import _from_power, _resolve_input_scale, _to_power

    radar_path, dem_path, output = Path(radar_path), Path(dem_path), Path(output)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        scale, scale_source, _ = _resolve_input_scale(
            radar_path, input_scale, "terrain_correct"
        )
    out_scale = out_scale or scale
    dem_height = geo._resolve_dem_height(dem_path, dem_height)
    oversample = max(int(oversample), 1)

    with geo._open_radar(radar_path) as src:
        nrows, ncols = src.height, src.width
        in_tags = src.tags()
        radar_nodata = src.nodata
    if flatten and in_tags.get("CALIBRATION", "beta0") != "beta0":
        raise ValueError(
            f"terrain flattening needs beta0; {radar_path.name} holds "
            f"{in_tags.get('CALIBRATION')!r}"
        )

    t_lo = geometry.time_of_line(row_offset - 50)
    t_hi = geometry.time_of_line(row_offset + nrows + 50)
    table = orbit.tabulate(float(t_lo) - 5.0, float(t_hi) + 5.0)

    if bounds is None:
        bounds = geo.footprint_lonlat(geometry, row_offset, col_offset, nrows, ncols)
    crs, transform, width, height = geo._output_grid(bounds, resolution, crs)
    to_ll = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    geoid_file = None
    if dem_height == "orthometric":
        from pygeofetch.processing.geoid import get_geoid_grid

        geoid_file = get_geoid_grid(geoid_path)

    beta_area = BetaArea(geometry, table, row_offset, col_offset, nrows, ncols)

    # simulation grid: finer, and wider by 20 output pixels so that radar
    # pixels at the edge of the output receive all their facets
    pad = 20
    sres = resolution / oversample
    s_transform = Affine(
        sres,
        0.0,
        transform.c - pad * resolution,
        0.0,
        -sres,
        transform.f + pad * resolution,
    )
    s_width = (width + 2 * pad) * oversample
    s_height = (height + 2 * pad) * oversample

    output.parent.mkdir(parents=True, exist_ok=True)
    base = dict(
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        crs=crs,
        transform=transform,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
        BIGTIFF="IF_SAFER",
    )
    fprof = dict(base, dtype="float32", nodata=float("nan"), predictor=3)
    counts = np.zeros(4, dtype=np.int64)
    n_valid = n_dem = 0

    with (
        tempfile.TemporaryDirectory(prefix=".rtc_", dir=output.parent) as tmp,
        rasterio.open(dem_path) as dem,
    ):
        work = Path(tmp)
        sim = simulate(
            geometry,
            table,
            beta_area,
            dem,
            crs,
            s_transform,
            s_width,
            s_height,
            to_ll,
            geoid_file,
            row_offset,
            col_offset,
            nrows,
            ncols,
            work,
        )
        outs = {"value": rasterio.open(output, "w", **fprof)}
        if mask_output:
            outs["mask"] = rasterio.open(
                mask_output, "w", **dict(base, dtype="uint8", nodata=MASK_NODATA)
            )
        if lia_output:
            outs["lia"] = rasterio.open(lia_output, "w", **fprof)
        if anf_output:
            outs["anf"] = rasterio.open(anf_output, "w", **fprof)
        try:
            with geo._open_radar(radar_path) as rsrc:
                for r0 in range(0, height, block_rows):
                    r1 = min(height, r0 + block_rows)
                    win = Window(0, r0, width, r1 - r0)
                    lon, lat, h = geo._surface_block(
                        dem, crs, transform, r0, r1, 0, width, to_ll, geoid_file, halo=1
                    )
                    s = _surface(lon, lat, h, geometry, table)
                    rc, ok = s["rc"], s["ok"]
                    n_dem += int(np.isfinite(h[1:-1, 1:-1]).sum())
                    line = rc["line"][1:-1, 1:-1]
                    samp = rc["sample"][1:-1, 1:-1]
                    rr, cc = line - row_offset, samp - col_offset
                    inside = (
                        ok
                        & (rr >= 0)
                        & (cc >= 0)
                        & (rr <= nrows - 1)
                        & (cc <= ncols - 1)
                    )
                    rr = np.where(inside, rr, np.nan)
                    cc = np.where(inside, cc, np.nan)

                    to_sat = s["to_sat"]
                    normal = _unit(s["area"])
                    facing = _dot(normal, to_sat)
                    lia = np.degrees(np.arccos(np.clip(facing, -1.0, 1.0)))

                    value = np.full(rr.shape, np.nan)
                    if inside.any():
                        ra = max(min(int(np.floor(np.nanmin(rr))), nrows - 2), 0)
                        rb = min(int(np.floor(np.nanmax(rr))) + 2, nrows)
                        ca = max(min(int(np.floor(np.nanmin(cc))), ncols - 2), 0)
                        cb = min(int(np.floor(np.nanmax(cc))) + 2, ncols)
                        raw = rsrc.read(
                            1, window=Window(ca, ra, cb - ca, rb - ra)
                        ).astype(np.float64)
                        valid = np.isfinite(raw)
                        if radar_nodata is not None and not np.isnan(radar_nodata):
                            valid &= raw != radar_nodata
                        img = _to_power(raw, scale, valid, np)
                        value = geo._bilinear_strict(img, rr - ra, cc - ca)

                    # Where one surface maps to the radar pixel its coverage is
                    # exactly 1, and the simulated one deviates from 1 only by
                    # the sampling of the facets; dividing by it cancels that
                    # (A_gamma becomes the weighted mean of the facets' exact
                    # projected area per radar pixel). In layover the sum stands.
                    a_gamma = _bilinear(sim.a_gamma, rr, cc)
                    coverage = _bilinear(sim.cover_range, rr, cc)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        a_gamma = np.where(
                            coverage > LAYOVER_COVERAGE,
                            a_gamma,
                            np.where(coverage > 0, a_gamma / coverage, np.nan),
                        )
                    a_beta = beta_area(line, samp)
                    anf = np.where(
                        a_gamma > MIN_AREA_RATIO * a_beta, a_beta / a_gamma, np.nan
                    )
                    if flatten:
                        value = value * anf

                    # layover: radar pixel covered more than once
                    layover = coverage > LAYOVER_COVERAGE
                    # shadow: facing away, or behind a nearer surface on the same ray
                    S = s["S"]
                    alpha = look_angle(-to_sat, S)
                    li = beta_area.look_index(alpha) - col_offset
                    folded = _bilinear(sim.cover_look, rr, li) > LAYOVER_COVERAGE
                    rb_ = np.rint(np.nan_to_num(rr, nan=-1)).astype(np.int64)
                    lb_ = np.rint(np.nan_to_num(li, nan=-1)).astype(np.int64)
                    zin = inside & (lb_ >= 0) & (lb_ < ncols)
                    nearest = np.full(rr.shape, np.inf)
                    nearest[zin] = sim.nearest[rb_[zin], lb_[zin]]
                    R = rc["slant_range"][1:-1, 1:-1]
                    tol = 2.0 * geometry.range_pixel_spacing
                    shadow = (facing <= 0.0) | (folded & (R > nearest + tol))

                    mask = np.where(layover, MASK_LAYOVER, MASK_CLEAR) + np.where(
                        shadow, MASK_SHADOW, MASK_CLEAR
                    )
                    mask = np.where(inside, mask, MASK_NODATA).astype(np.uint8)
                    for k in range(4):
                        counts[k] += int((mask == k).sum())
                    n_valid += int(np.isfinite(value).sum())

                    with np.errstate(divide="ignore", invalid="ignore"):
                        outs["value"].write(
                            _from_power(value, out_scale, np).astype(np.float32),
                            1,
                            window=win,
                        )
                    if "mask" in outs:
                        outs["mask"].write(mask, 1, window=win)
                    if "lia" in outs:
                        outs["lia"].write(
                            np.where(inside, lia, np.nan).astype(np.float32),
                            1,
                            window=win,
                        )
                    if "anf" in outs:
                        outs["anf"].write(
                            np.where(inside, anf, np.nan).astype(np.float32),
                            1,
                            window=win,
                        )

            tags = {
                k: v
                for k, v in in_tags.items()
                if k
                not in (
                    "UNITS",
                    "RADAR_ROW_OFFSET",
                    "RADAR_COL_OFFSET",
                    "AOI_BBOX_LONLAT",
                )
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
            if flatten:
                tags.update(
                    CALIBRATION="gamma0_T",
                    TERRAIN_FLATTENING="Small 2011 area projection (pygeofetch)",
                    FLATTENING_OVERSAMPLE=str(oversample),
                )
            outs["value"].update_tags(**tags)
            if "mask" in outs:
                outs["mask"].update_tags(
                    VALUES="0 clear, 1 shadow, 2 layover, 3 layover and shadow, 255 no data",
                    SOURCE=radar_path.name,
                    DEM=dem_path.name,
                )
            if "lia" in outs:
                outs["lia"].update_tags(
                    UNITS="degrees", QUANTITY="local incidence angle"
                )
            if "anf" in outs:
                outs["anf"].update_tags(QUANTITY="A_beta / A_gamma (gamma0_T / beta0)")
        finally:
            for o in outs.values():
                o.close()

    check = geo.geolocation_grid_check(geometry, table)
    if check and max(check["line_max_px"], check["pixel_max_px"]) > 2.0:
        logger.warning(
            "Geolocation-grid residuals up to %.2f lines / %.2f samples: the orbit or "
            "annotation may not match this product.",
            check["line_max_px"],
            check["pixel_max_px"],
        )
    total = int(counts.sum())
    return {
        "crs": str(crs),
        "resolution_m": resolution,
        "width": width,
        "height": height,
        "bounds_lonlat": tuple(float(v) for v in bounds),
        "valid_pixels": n_valid,
        "dem_pixels": n_dem,
        "input_scale": scale,
        "input_scale_source": scale_source,
        "output_scale": out_scale,
        "dem_height": dem_height,
        "geoid_grid": str(geoid_file) if geoid_file else None,
        "orbit_source": orbit.source,
        "geolocation_grid_check": check,
        "conversion_check_m": geometry.conversion_check(),
        "terrain_flattened": bool(flatten),
        "flattening_oversample": oversample,
        "mask_counts": {
            "clear": int(counts[0]),
            "shadow": int(counts[1]),
            "layover": int(counts[2]),
            "layover_and_shadow": int(counts[3]),
            "mapped": total,
        },
    }


__all__ = [
    "geocode_rtc",
    "ground_point",
    "geodetic_from_ecef",
    "BetaArea",
    "MASK_CLEAR",
    "MASK_SHADOW",
    "MASK_LAYOVER",
    "MASK_LAYOVER_SHADOW",
    "MASK_NODATA",
]
