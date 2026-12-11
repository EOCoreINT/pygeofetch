"""
A synthetic Sentinel-1 GRD acquisition with an exactly known geometry.

* Orbit: circular, 693 km altitude, 98.18° inclination (Sentinel-1's), in an
  inertial frame and rotated into ECEF with the Earth's rotation, so state
  vectors are analytic and consistent (velocity includes -ω x r).
* Right-looking radar, zero-Doppler geometry; GRD ground range is distance
  along the WGS84 ellipsoid from the near-range point, as in real products,
  with slant<->ground polynomials fitted to it (degree 5, sub-millimetre).
* Forward geolocation (radar time, slant range, height -> ground point) is a
  1-D root search in the zero-Doppler plane, independent of the backward
  geocoder under test.
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta

import numpy as np

MU = 3.986004418e14
OMEGA_E = 7.2921159e-5
A_ORBIT = 6_378_137.0 + 693_000.0
INC = math.radians(98.18)
N_MEAN = math.sqrt(MU / A_ORBIT**3)
U0 = math.asin(math.sin(math.radians(45.0)) / math.sin(INC))  # over 45°N at t=0
T0 = datetime(2021, 6, 1, 12, 0, 0)

H, W = 400, 300  # lines, samples
DT = 1.48e-3  # s per line (~10 m)
DR = 10.0  # m per sample
R_NEAR = 800_000.0


def state(t):
    """ECEF position and velocity at t seconds after T0 (arrays (..., 3))."""
    t = np.asarray(t, dtype=np.float64)
    u = N_MEAN * t + U0
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, math.cos(INC), math.sin(INC)])
    cu, su = np.cos(u)[..., None], np.sin(u)[..., None]
    r = A_ORBIT * (cu * e1 + su * e2)
    v = A_ORBIT * N_MEAN * (-su * e1 + cu * e2)
    th = OMEGA_E * t
    c, s = np.cos(th)[..., None], np.sin(th)[..., None]
    re = np.concatenate(
        [
            c * r[..., :1] + s * r[..., 1:2],
            -s * r[..., :1] + c * r[..., 1:2],
            r[..., 2:],
        ],
        axis=-1,
    )
    ve_rot = np.concatenate(
        [
            c * v[..., :1] + s * v[..., 1:2],
            -s * v[..., :1] + c * v[..., 1:2],
            v[..., 2:],
        ],
        axis=-1,
    )
    ve = ve_rot + np.concatenate(
        [OMEGA_E * re[..., 1:2], -OMEGA_E * re[..., :1], np.zeros_like(re[..., 2:])],
        axis=-1,
    )
    return re, ve


def orbit_vectors(t0=-60.0, t1=60.0, step=10.0):
    ts = np.arange(t0, t1 + step / 2, step)
    p, v = state(ts)
    return [T0 + timedelta(seconds=float(x)) for x in ts], p, v


def geodetic(P):
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:4978", "EPSG:4979", always_xy=True)
    lon, lat, h = tr.transform(P[..., 0], P[..., 1], P[..., 2])
    return np.asarray(lon), np.asarray(lat), np.asarray(h)


def forward(t, R, h=0.0):
    """Ground point (lon, lat) seen at time t, slant range R, at ellipsoidal height h."""
    S, V = state(np.array(t))
    vh = V / np.linalg.norm(V)
    up = S / np.linalg.norm(S)
    up = up - (up @ vh) * vh
    up /= np.linalg.norm(up)
    right = np.cross(vh, up)

    def height(phi):
        P = S + R * (-math.cos(phi) * up + math.sin(phi) * right)
        return geodetic(P)[2] - h, P

    lo, hi = 0.0, 1.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        f, _ = height(mid)
        if f > 0:  # above the target height: the look angle is too large
            hi = mid
        else:
            lo = mid
    _, P = height(0.5 * (lo + hi))
    lon, lat, _ = geodetic(P)
    return float(lon), float(lat), P


def ground_range_polys(t_mid=0.3):
    """Ellipsoid ground range <-> slant range at t_mid; returns (srgr, grsr)."""
    R = R_NEAR + np.linspace(0.0, 1.2 * W * DR * 0.9, 60)
    pts = np.array([forward(t_mid, r)[2] for r in R])
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    g = np.concatenate([[0.0], np.cumsum(seg)])
    srgr = np.polynomial.polynomial.polyfit(R - R_NEAR, g, 5)
    grsr = np.polynomial.polynomial.polyfit(g, R, 5)
    return srgr, grsr


def make_geometry(with_grid=True):
    from pygeofetch.sar.geocoding import CoordinateConversion, GRDGeometry

    srgr, grsr = ground_range_polys()
    convs = [
        CoordinateConversion(time=tc, sr0=R_NEAR, srgr=srgr, gr0=0.0, grsr=grsr)
        for tc in (-1.0, 2.0)
    ]
    times, p, v = orbit_vectors()
    geom = GRDGeometry(
        first_line_time=T0,
        azimuth_time_interval=DT,
        range_pixel_spacing=DR,
        n_lines=H,
        n_samples=W,
        near_slant_range=R_NEAR,
        conversions=convs,
        orbit_times=times,
        orbit_positions=p,
        orbit_velocities=v,
        polarisation="VV",
        mission="S1A",
        pass_direction="ASCENDING",
        radar_frequency=5.405e9,
    )
    if with_grid:
        geom.geolocation_grid = geolocation_grid(geom)
    return geom


def geolocation_grid(geom, n=5, height=0.0):
    lines, pix, lats, lons, hs = [], [], [], [], []
    for ln in np.round(np.linspace(0, H - 1, n)):  # integer nodes, as in products
        for px in np.round(np.linspace(0, W - 1, n)):
            t = ln * DT
            R = float(geom.slant_range(px * DR, t))
            lon, lat, _ = forward(t, R, height)
            lines.append(ln), pix.append(px), lats.append(lat), lons.append(lon)
            hs.append(height)
    return {
        "line": np.array(lines),
        "pixel": np.array(pix),
        "lat": np.array(lats),
        "lon": np.array(lons),
        "height": np.array(hs),
        "incidence": np.full(len(lines), 35.0),
    }


def footprint(geom, margin=0.0):
    g = geom.geolocation_grid
    return (
        g["lon"].min() - margin,
        g["lat"].min() - margin,
        g["lon"].max() + margin,
        g["lat"].max() + margin,
    )


def annotation_xml(geom) -> str:
    """Product annotation XML with the fields parse_grd_annotation reads."""
    iso = lambda dt: dt.strftime("%Y-%m-%dT%H:%M:%S.%f")  # noqa: E731
    at = lambda s: iso(T0 + timedelta(seconds=float(s)))  # noqa: E731
    conv = "".join(
        f"<coordinateConversion><azimuthTime>{at(c.time)}</azimuthTime>"
        f"<slantRangeTime>{2 * c.sr0 / 299792458.0:.12e}</slantRangeTime>"
        f'<sr0>{c.sr0:.6f}</sr0><srgrCoefficients count="{c.srgr.size}">'
        + " ".join(f"{x:.15e}" for x in c.srgr)
        + "</srgrCoefficients>"
        f'<gr0>{c.gr0:.6f}</gr0><grsrCoefficients count="{c.grsr.size}">'
        + " ".join(f"{x:.15e}" for x in c.grsr)
        + "</grsrCoefficients>"
        "</coordinateConversion>"
        for c in geom.conversions
    )
    orb = "".join(
        f"<orbit><time>{iso(t)}</time><frame>Earth Fixed</frame><position>"
        f"<x>{p[0]:.6f}</x><y>{p[1]:.6f}</y><z>{p[2]:.6f}</z></position><velocity>"
        f"<x>{v[0]:.9f}</x><y>{v[1]:.9f}</y><z>{v[2]:.9f}</z></velocity></orbit>"
        for t, p, v in zip(
            geom.orbit_times, geom.orbit_positions, geom.orbit_velocities
        )
    )
    g = geom.geolocation_grid
    pts = "".join(
        f"<geolocationGridPoint><azimuthTime>{at(g['line'][i] * DT)}</azimuthTime>"
        f"<slantRangeTime>0</slantRangeTime><line>{int(round(g['line'][i]))}</line>"
        f"<pixel>{int(round(g['pixel'][i]))}</pixel><latitude>{g['lat'][i]:.12f}</latitude>"
        f"<longitude>{g['lon'][i]:.12f}</longitude><height>{g['height'][i]:.6f}</height>"
        f"<incidenceAngle>{g['incidence'][i]:.6f}</incidenceAngle>"
        f"<elevationAngle>30.0</elevationAngle></geolocationGridPoint>"
        for i in range(g["line"].size)
    )
    return (
        "<product><adsHeader><missionId>S1A</missionId><productType>GRD</productType>"
        "<polarisation>VV</polarisation></adsHeader>"
        "<generalAnnotation><productInformation><pass>Ascending</pass>"
        "<radarFrequency>5.405000454334350e+09</radarFrequency></productInformation>"
        f'<orbitList count="{len(geom.orbit_times)}">{orb}</orbitList></generalAnnotation>'
        "<imageAnnotation><imageInformation>"
        f"<productFirstLineUtcTime>{iso(T0)}</productFirstLineUtcTime>"
        f"<azimuthTimeInterval>{DT:.12e}</azimuthTimeInterval>"
        f"<rangePixelSpacing>{DR:.6f}</rangePixelSpacing>"
        f"<numberOfSamples>{W}</numberOfSamples><numberOfLines>{H}</numberOfLines>"
        f"<slantRangeTime>{2 * R_NEAR / 299792458.0:.15e}</slantRangeTime>"
        "</imageInformation></imageAnnotation>"
        f'<coordinateConversion><coordinateConversionList count="{len(geom.conversions)}">'
        f"{conv}</coordinateConversionList></coordinateConversion>"
        f"<geolocationGrid><geolocationGridPointList count=\"{g['line'].size}\">{pts}"
        "</geolocationGridPointList></geolocationGrid></product>"
    )
