"""Signed perpendicular baseline: sign convention, additivity, and unchanged unsigned callers.

Synthetic geometry: a ground point near Vienna, a right-looking ascending satellite ~700 km up and ~520 km west
of it (Sentinel-1 near mid-swath), flying north. Secondaries are offset in the cross-track plane only, which is
what zero-Doppler positions are.
"""

from __future__ import annotations

import math
from unittest.mock import patch

import numpy as np
import pytest

from pygeofetch.insar.geolocation import (
    geodetic_to_ecef,
    perpendicular_baseline,
    select_reference_minimizing_baselines,
    signed_perpendicular_baseline,
)
from pygeofetch.insar.timeseries import PairCandidate, build_sbas_network

LAT, LON = 48.2, 16.37


def _local_frame():
    gp = np.array(geodetic_to_ecef(LAT, LON, 0.0))
    la, lo = math.radians(LAT), math.radians(LON)
    up = np.array(
        [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]
    )
    east = np.array([-math.sin(lo), math.cos(lo), 0.0])
    north = np.cross(up, east)
    return gp, up, east, north


GP, UP, EAST, NORTH = _local_frame()
VEL = tuple(7500.0 * NORTH)  # ascending; right-looking -> looks east
REF = GP + 700e3 * UP - 520e3 * EAST


def _sat(cross_m: float = 0.0, up_m: float = 0.0, along_m: float = 0.0):
    """A satellite position offset from REF: ``cross_m`` west (away from the scene), ``up_m`` up."""
    return tuple(REF - cross_m * EAST + up_m * UP + along_m * NORTH)


_L_HAT = (REF - GP) / np.linalg.norm(REF - GP)
N_HAT = np.cross(_L_HAT, NORTH)  # perpendicular to LOS and flight, away from the scene


def _perp(b_m: float):
    """A satellite position ``b_m`` metres from REF along the perpendicular-baseline direction."""
    return tuple(REF + b_m * N_HAT)


def _look_angle_deg(sat) -> float:
    los = np.asarray(sat) - GP
    return math.degrees(math.acos(np.dot(los, UP) / np.linalg.norm(los)))


def _sb(a, b):
    return signed_perpendicular_baseline(a, b, tuple(GP), VEL)


class TestSignConvention:
    def test_away_from_scene_is_positive(self):
        sec = _sat(cross_m=100.0)
        assert _look_angle_deg(sec) > _look_angle_deg(REF)
        assert _sb(tuple(REF), sec) > 0

    def test_straight_up_is_negative(self):
        sec = _sat(up_m=100.0)
        assert _look_angle_deg(sec) < _look_angle_deg(REF)
        assert _sb(tuple(REF), sec) < 0

    @pytest.mark.parametrize("cross,up", [(80, 30), (-60, 40), (20, -90), (-150, -10)])
    def test_sign_follows_look_angle(self, cross, up):
        sec = _sat(cross_m=cross, up_m=up)
        d_theta = _look_angle_deg(sec) - _look_angle_deg(REF)
        assert math.copysign(1, _sb(tuple(REF), sec)) == math.copysign(1, d_theta)

    def test_swap_flips_sign(self):
        a, b = tuple(REF), _sat(cross_m=75.0, up_m=-20.0)
        assert _sb(a, b) == pytest.approx(-_sb(b, a), abs=0.05)
        assert abs(_sb(a, b)) > 50

    def test_left_looking_flips_sign(self):
        a, b = tuple(REF), _sat(cross_m=75.0)
        left = signed_perpendicular_baseline(a, b, tuple(GP), VEL, look_side="left")
        assert left == pytest.approx(-_sb(a, b))

    def test_magnitude_equals_unsigned_at_zero_doppler(self):
        a, b = tuple(REF), _sat(cross_m=-40.0, up_m=65.0)
        assert abs(_sb(a, b)) == pytest.approx(
            perpendicular_baseline(a, b, tuple(GP)), rel=1e-9
        )

    def test_along_track_offset_is_left_out(self):
        a = tuple(REF)
        b0, b1 = _sat(cross_m=50.0), _sat(cross_m=50.0, along_m=500.0)
        assert _sb(a, b1) == pytest.approx(_sb(a, b0), abs=1e-6)

    def test_matches_topographic_phase_sign(self):
        """Same sign as GeometryNodes.bperp_m: d(R_sec - R_ref)/dh * R * sin(theta)."""
        a, b = np.asarray(REF), np.asarray(_sat(cross_m=90.0, up_m=25.0))
        l_hat = (a - GP) / np.linalg.norm(a - GP)
        # Move the point up along the reference range sphere (fixed R_ref, in the cross-track plane).
        t = UP - np.dot(UP, l_hat) * l_hat
        t /= np.linalg.norm(t)
        eps = 1.0
        p1 = GP + eps * t
        dh = eps * np.dot(t, UP)
        d_dr = (np.linalg.norm(b - p1) - np.linalg.norm(a - p1)) - (
            np.linalg.norm(b - GP) - np.linalg.norm(a - GP)
        )
        r = np.linalg.norm(a - GP)
        theta = math.radians(_look_angle_deg(a))
        bperp_topo = d_dr / dh * r * math.sin(theta)
        assert bperp_topo == pytest.approx(_sb(tuple(a), tuple(b)), rel=0.02)

    def test_bad_inputs(self):
        with pytest.raises(ValueError):
            signed_perpendicular_baseline(tuple(REF), tuple(REF), tuple(REF), VEL)
        with pytest.raises(ValueError):
            signed_perpendicular_baseline(
                tuple(REF), tuple(REF), tuple(GP), (0.0, 0.0, 0.0)
            )
        with pytest.raises(ValueError):
            signed_perpendicular_baseline(
                tuple(REF), tuple(REF), tuple(GP), VEL, look_side="up"
            )


class TestAdditivity:
    # The Vienna case: b and c on opposite sides of a. Unsigned: 58.9, 29.1 and +88.1 m.
    A = _perp(0.0)
    B = _perp(58.9)
    C = _perp(-29.1)

    def test_signed_adds_up(self):
        a, b, c = self.A, self.B, self.C
        assert _sb(a, c) == pytest.approx(_sb(a, b) + _sb(b, c), abs=0.05)
        assert _sb(a, b) == pytest.approx(58.9, abs=0.01)
        assert _sb(a, c) == pytest.approx(-29.1, abs=0.01)
        assert _sb(b, c) == pytest.approx(-88.0, abs=0.1)

    @pytest.mark.parametrize("seed", range(5))
    def test_signed_adds_up_random(self, seed):
        rng = np.random.default_rng(seed)
        a, b, c = (_sat(*rng.uniform(-200, 200, 2)) for _ in range(3))
        assert _sb(a, c) == pytest.approx(_sb(a, b) + _sb(b, c), abs=0.1)

    def test_swap_flips_sign_in_triplet(self):
        a, b, c = self.A, self.B, self.C
        for x, y in ((a, b), (b, c), (a, c)):
            assert _sb(x, y) == pytest.approx(-_sb(y, x), abs=0.05)

    def test_unsigned_does_not_add_up(self):
        """Why the signed variant exists."""
        a, b, c = self.A, self.B, self.C
        g = tuple(GP)
        bc = perpendicular_baseline(b, c, g)
        assert bc == pytest.approx(88.0, abs=0.1)
        assert perpendicular_baseline(a, c, g) != pytest.approx(
            perpendicular_baseline(a, b, g) + bc, abs=1.0
        )


class TestUnsignedCallersUnchanged:
    def test_unsigned_is_nonnegative_and_symmetric(self):
        g = tuple(GP)
        a, b = tuple(REF), _sat(up_m=100.0)
        assert perpendicular_baseline(a, b, g) > 0
        assert perpendicular_baseline(a, b, g) == pytest.approx(
            perpendicular_baseline(b, a, g), abs=0.05
        )

    def test_unsigned_known_value(self):
        # Pure cross-track offset perpendicular to the LOS: the whole baseline is perpendicular.
        g = tuple(GP)
        a = np.asarray(REF)
        l_hat = (a - GP) / np.linalg.norm(a - GP)
        n = np.cross(l_hat, NORTH)
        assert perpendicular_baseline(
            tuple(a), tuple(a + 123.0 * n), g
        ) == pytest.approx(123.0, abs=1e-6)
        # Pure LOS offset: no perpendicular part.
        assert perpendicular_baseline(
            tuple(a), tuple(a + 50.0 * l_hat), g
        ) == pytest.approx(0.0, abs=1e-3)

    def test_reference_selection_uses_magnitudes(self):
        positions = {
            "west": _sat(cross_m=-100.0),
            "mid": _sat(),
            "east": _sat(cross_m=100.0),
        }
        best, table = select_reference_minimizing_baselines(positions, tuple(GP))
        assert best == "mid"
        assert all(v >= 0 for row in table.values() for v in row.values())

    def test_sbas_network_cost_uses_magnitude(self):
        # A -400 m pair must cost more than a +50 m pair of the same coherence.
        cands = [
            PairCandidate(
                "2020-01-01",
                "2020-01-13",
                perpendicular_baseline_m=-400.0,
                coherence=0.8,
            ),
            PairCandidate(
                "2020-01-01", "2020-01-25", perpendicular_baseline_m=50.0, coherence=0.8
            ),
            PairCandidate(
                "2020-01-13", "2020-01-25", perpendicular_baseline_m=40.0, coherence=0.8
            ),
        ]
        sel, report = build_sbas_network(
            cands, ["2020-01-01", "2020-01-13", "2020-01-25"], redundancy=1
        )
        assert report["connected"]
        assert ("2020-01-01", "2020-01-13") not in sel


class TestInterferogramStoresSigned:
    def _run(self, ref_pos, sec_pos):
        from types import SimpleNamespace

        from pygeofetch.insar.interferogram import InterferogramGenerator

        state = {"ref.zip": ref_pos, "sec.zip": sec_pos}
        geom = SimpleNamespace(n_lines=100, azimuth_time=lambda i: 0.0)
        aoi = SimpleNamespace(
            min_lat=LAT - 0.01,
            max_lat=LAT + 0.01,
            min_lon=LON - 0.01,
            max_lon=LON + 0.01,
        )
        with (
            patch(
                "pygeofetch.insar.annotation.parse_slc_geometry",
                lambda safe, member_hint=None: geom,
            ),
            patch(
                "pygeofetch.insar.geolocation.parse_orbit_file",
                lambda orbit: (orbit, None, None),
            ),
            patch(
                "pygeofetch.insar.geolocation.find_zero_doppler_time",
                lambda *a, **k: 0.0,
            ),
            patch(
                "pygeofetch.insar.geolocation.interpolate_orbit_state",
                lambda times, positions, velocities, target_time: (state[times], VEL),
            ),
        ):
            return InterferogramGenerator._pair_perpendicular_baseline(
                None,
                None,
                "ref.zip",
                "sec.zip",
                "ref.zip",
                "sec.zip",
                None,
                {},
                aoi,
                None,
            )

    def test_sign_and_swap(self):
        ref, sec = tuple(REF), _perp(-88.0)
        out = self._run(ref, sec)
        assert out["perpendicular_baseline_m"] == pytest.approx(-88.0, abs=0.01)
        assert out["perpendicular_baseline_source"] == "aoi_centre"
        assert self._run(sec, ref)["perpendicular_baseline_m"] == pytest.approx(
            88.0, abs=0.05
        )
