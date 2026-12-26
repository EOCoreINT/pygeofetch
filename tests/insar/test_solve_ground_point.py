"""solve_ground_point recovers a known ground point at its exact geodetic height.

Each geometry is built backwards from the answer: a ground point P at (lat, lon, h), a horizontal flight direction at
P, and a satellite on the left of the track at slant range R and incidence angle theta, so that P is seen right-
looking at zero Doppler (the velocity is perpendicular to the line of sight). The solver gets only the satellite
state, the range time and h, and must return P.

Before the height condition used the exact geodetic height, the solver used the scaled ellipsoid (a + h, b + h),
which is not the surface of constant height: about 6 mm off at 4.5 km and 1 cm at 8 km. The 8 km cases catch that.

The range sphere meets the zero-Doppler plane and the height surface on both sides of the track. Before the side
check, the plain-nadir fallback returned the left-side point for about half of all geometries; the fallback and
left-side warm-start cases catch that.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from pygeofetch.insar.geolocation import (
    SPEED_OF_LIGHT,
    _cross_track_offset,
    _geodetic_height_and_up,
    geodetic_to_ecef,
    solve_ground_point,
)


def _enu(lat_deg: float, lon_deg: float):
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    north = np.array(
        [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)]
    )
    up = np.array(
        [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]
    )
    return east, north, up


def _geometry(lat, lon, h, heading_deg, incidence_deg, slant_range):
    p = np.asarray(geodetic_to_ecef(lat, lon, h))
    east, north, up = _enu(lat, lon)
    heading = math.radians(heading_deg)
    along = math.sin(heading) * east + math.cos(heading) * north
    right = np.cross(along, up)
    theta = math.radians(incidence_deg)
    sat = p + slant_range * (math.cos(theta) * up - math.sin(theta) * right)
    return p, sat, 7500.0 * along


@pytest.mark.parametrize("h", [-100.0, 0.0, 1500.0, 4500.0, 8000.0])
@pytest.mark.parametrize(
    "lat,lon,heading,incidence",
    [
        (48.2, 16.37, -12.0, 35.0),
        (19.4, -99.1, 192.0, 41.0),
        (-33.9, 151.2, -10.0, 30.0),
        (0.5, 100.0, 190.0, 44.0),
        (78.0, 15.0, -30.0, 38.0),
        (-75.0, -60.0, 170.0, 25.0),
    ],
)
def test_recovers_the_ground_point(lat, lon, h, heading, incidence):
    slant_range = 850e3
    p_true, sat, vel = _geometry(lat, lon, h, heading, incidence, slant_range)
    p = np.asarray(
        solve_ground_point(
            tuple(sat), tuple(vel), 2 * slant_range / SPEED_OF_LIGHT, dem_height_m=h
        )
    )
    assert np.linalg.norm(p - p_true) < 1e-5
    height, _ = _geodetic_height_and_up(tuple(p))
    assert height == pytest.approx(h, abs=1e-6)


@pytest.mark.parametrize("lat", [-90.0, -60.0, 0.0, 45.0, 89.999, 90.0])
@pytest.mark.parametrize("h", [-400.0, 0.0, 8848.0, 700e3])
def test_geodetic_height_and_normal(lat, h):
    p = geodetic_to_ecef(lat, 25.0, h)
    height, up = _geodetic_height_and_up(p)
    assert height == pytest.approx(h, abs=1e-8)
    np.testing.assert_allclose(up, _enu(lat, 25.0)[2], atol=1e-12)


GEOMETRIES = [
    (48.2, 16.37, 0.0, -12.0, 35.0),
    (19.4, -99.1, 2240.0, 192.0, 41.0),
    (-33.9, 151.2, 50.0, -10.0, 30.0),
    (0.5, 100.0, 4500.0, 190.0, 44.0),
    (78.0, 15.0, 300.0, -30.0, 38.0),
    (-75.0, -60.0, 8000.0, 170.0, 25.0),
    (35.0, 139.0, 1000.0, 80.0, 22.0),
    (-5.0, -40.0, 0.0, 260.0, 46.0),
]


@pytest.mark.parametrize("lat,lon,h,heading,incidence", GEOMETRIES)
def test_nadir_fallback_lands_on_the_right_side(lat, lon, h, heading, incidence):
    slant_range = 850e3
    p_true, sat, vel = _geometry(lat, lon, h, heading, incidence, slant_range)
    p = solve_ground_point(
        tuple(sat),
        tuple(vel),
        2 * slant_range / SPEED_OF_LIGHT,
        dem_height_m=h,
        _retry=True,
    )
    assert _cross_track_offset(p, tuple(sat), tuple(vel)) > 0
    assert np.linalg.norm(np.asarray(p) - p_true) < 1e-5


def _left_root(p_true, sat, vel):
    """The mirror image of the true point across the vertical plane of the track."""
    offset = _cross_track_offset(tuple(p_true), tuple(sat), tuple(vel))
    right = np.cross(vel, sat)
    right /= np.linalg.norm(right)
    return p_true - 2 * offset * right


@pytest.mark.parametrize("lat,lon,h,heading,incidence", GEOMETRIES)
def test_left_side_warm_start_is_corrected(lat, lon, h, heading, incidence):
    slant_range = 850e3
    p_true, sat, vel = _geometry(lat, lon, h, heading, incidence, slant_range)
    p = solve_ground_point(
        tuple(sat),
        tuple(vel),
        2 * slant_range / SPEED_OF_LIGHT,
        dem_height_m=h,
        initial_guess=tuple(_left_root(p_true, sat, vel)),
    )
    assert np.linalg.norm(np.asarray(p) - p_true) < 1e-5


def test_left_side_after_reflection_raises():
    """With the reflected restart used up, a left-side solution is an error, not a silent answer."""
    slant_range = 850e3
    p_true, sat, vel = _geometry(48.2, 16.37, 0.0, -12.0, 35.0, slant_range)
    with pytest.raises(RuntimeError, match="left of the ground"):
        solve_ground_point(
            tuple(sat),
            tuple(vel),
            2 * slant_range / SPEED_OF_LIGHT,
            initial_guess=tuple(_left_root(p_true, sat, vel)),
            _reflected=True,
        )
