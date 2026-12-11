"""Tests for read_gunw_unwrapped, latest_per_pair, MapGrid.bin_values and SBASTimeSeries' reference pixel
(synthetic data only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pygeofetch.insar.mapgrid import MapGrid
from pygeofetch.insar.nisar import (
    GUNWName,
    latest_per_pair,
    read_gunw_unwrapped,
    read_gunw_wrapped,
)

BBOX = (-118.405, 33.715, -118.315, 33.785)


def _gunw(
    folder: Path,
    d1: str,
    d2: str,
    version: str = "001",
    slide_rad: float = 3.0,
    iono: float = 0.5,
) -> Path:
    """A GUNW with a 20 m wrapped layer (coordinates at group level) and an 80 m unwrapped layer (coordinates in
    the polarisation group): a ramp plus a slide that moves by ``slide_rad`` radians."""
    h5py = pytest.importorskip("h5py")
    from pyproj import Transformer

    to = Transformer.from_crs("EPSG:4326", "EPSG:32611", always_xy=True)
    x0, y0 = to.transform(BBOX[0] - 0.02, BBOX[3] + 0.02)
    x1, y1 = to.transform(BBOX[2] + 0.02, BBOX[1] - 0.02)
    cx, cy = to.transform(-118.36, 33.745)
    name = (
        f"NISAR_L2_PR_GUNW_003_034_A_019_004_4000_SH_{d1}T013000_{d1}T013010_{d2}T013000_{d2}T013010_"
        f"X05007_N_P_J_{version}.h5"
    )

    def field(x, y):
        X, Y = np.meshgrid(x, y)
        return (X - x0) / 4000.0 * 2 * np.pi + slide_rad * np.exp(
            -((X - cx) ** 2 + (Y - cy) ** 2) / (600.0**2)
        )

    with h5py.File(folder / name, "w") as f:
        g = f.create_group("science/LSAR/GUNW/grids/frequencyA")
        g["centerFrequency"] = 1.2425e9
        w = g.create_group("wrappedInterferogram")
        xw, yw = np.arange(x0, x1, 20.0), np.arange(y0, y1, -20.0)
        w["xCoordinates"], w["yCoordinates"] = xw, yw
        w.create_dataset("projection", data=32611).attrs["epsg_code"] = 32611
        w.create_group("HH")["wrappedInterferogram"] = np.exp(
            1j * field(xw, yw)
        ).astype(np.complex64)
        w["HH"]["coherenceMagnitude"] = np.full((yw.size, xw.size), 0.7, np.float32)
        u = g.create_group("unwrappedInterferogram")
        hh = u.create_group("HH")
        xu, yu = np.arange(x0, x1, 80.0), np.arange(y0, y1, -80.0)
        hh["xCoordinates"], hh["yCoordinates"] = xu, yu
        hh.create_dataset("projection", data=32611).attrs["epsg_code"] = 32611
        phase = field(xu, yu).astype(np.float32) + iono
        cc = np.ones(phase.shape, np.int32)
        cc[:3, :] = 0  # unassigned rows
        cc[3:6, :] = 2  # a second component
        hh["unwrappedPhase"] = phase
        hh["coherenceMagnitude"] = np.full(phase.shape, 0.6, np.float32)
        hh["connectedComponents"] = cc
        hh["ionospherePhaseScreen"] = np.full(phase.shape, iono, np.float32)
    return folder / name


def test_read_gunw_unwrapped_masks_components_and_applies_ionosphere(tmp_path):
    f = _gunw(tmp_path, "20260617", "20260629")
    u = read_gunw_unwrapped(f, BBOX)
    assert (
        u.polarisation == "HH"
        and u.epsg == 32611
        and abs(u.wavelength_m - 0.2413) < 1e-3
    )
    assert u.unwrapped.shape == u.lon.shape == u.components.shape
    assert set(np.unique(u.components)) <= {0, 1, 2}
    assert np.all(np.isnan(u.unwrapped[u.components == 0]))
    c = read_gunw_unwrapped(f, BBOX, apply_ionosphere=True)
    ok = np.isfinite(u.unwrapped)
    assert np.allclose(u.unwrapped[ok] - c.unwrapped[ok], 0.5, atol=1e-5)
    # the unwrapped layer, wrapped, agrees with the wrapped layer on the same grid (same convention)
    grid = MapGrid(BBOX, 160.0)
    a, b = grid.bin(read_gunw_wrapped(f, BBOX)), grid.bin(c)
    both = np.isfinite(a["phase"]) & np.isfinite(b["phase"])
    assert (
        np.nanmax(np.abs(np.angle(np.exp(1j * (a["phase"][both] - b["phase"][both])))))
        < 0.2
    )


def test_latest_per_pair_keeps_one_version(tmp_path):
    files = [
        _gunw(tmp_path, "20260617", "20260629", "001"),
        _gunw(tmp_path, "20260617", "20260629", "002"),
        _gunw(tmp_path, "20260629", "20260711", "001"),
    ]
    kept = latest_per_pair(files + [tmp_path / "not_a_gunw.h5"])
    assert [p.name[-6:] for p in kept] == ["002.h5", "001.h5"]
    assert [GUNWName.parse(p).reference_date for p in kept] == [
        "2026-06-17",
        "2026-06-29",
    ]


def test_bin_values_means_and_counts():
    grid = MapGrid((10.0, 50.0, 10.1, 50.05), 100.0)
    mean, n = grid.bin_values(
        [10.0001, 10.0002, 10.05, np.nan, 12.0],
        [50.0499, 50.0498, 50.02, 50.02, 50.02],
        [3.1, -3.1, 2.0, 5.0, 7.0],
    )
    assert (
        n.sum() == 3 and n[0, 0] == 2 and mean[0, 0] == pytest.approx(0.0)
    )  # not pi: plain values
    assert np.isnan(mean[-1, -1])


def test_sbas_reference_pixel_is_applied():
    from pygeofetch.insar.timeseries import InterferogramPair, SBASTimeSeries

    dates = ["2026-06-17", "2026-06-29", "2026-07-11", "2026-07-23"]
    rng = np.random.default_rng(1)
    true = np.zeros((4, 5, 6))
    true[:, 2, 3] = [0, 0.01, 0.02, 0.03]  # one moving pixel (metres)
    offsets = rng.normal(0, 5, size=3)  # each pair's arbitrary unwrapping constant
    lam = 0.24
    pairs = [
        InterferogramPair(
            dates[k],
            dates[k + 1],
            (true[k + 1] - true[k]) * 4 * np.pi / lam + offsets[k],
            np.full((5, 6), 0.8),
            0.0,
        )
        for k in range(3)
    ]
    ts = SBASTimeSeries(wavelength_m=lam).invert(
        pairs,
        coherence_threshold=0.3,
        correct_unwrap=False,
        correct_dem=False,
        reference_pixel=(0, 0),
    )
    assert np.allclose(ts.displacement[:, 0, 0], 0.0, atol=1e-6)
    assert np.allclose(ts.displacement[:, 2, 3], true[:, 2, 3], atol=1e-5)
    assert np.allclose(
        ts.displacement[:, 4, 5], 0.0, atol=1e-5
    )  # stable pixels: the constants cancel
    with pytest.raises(ValueError, match="outside"):
        SBASTimeSeries(wavelength_m=lam).invert(
            pairs, correct_unwrap=False, correct_dem=False, reference_pixel=(9, 9)
        )
