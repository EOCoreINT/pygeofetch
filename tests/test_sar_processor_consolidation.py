"""
Regression tests for AUDIT.md item 0.1: one SARProcessor implementation.

Before the fix, ``pygeofetch.processing.sar`` (the module behind
``client.sar`` and the native backend) and ``pygeofetch.sar.processor``
were two copies of the same class that had drifted apart. Only the
second copy had the complex-coherence fix, so ``client.sar.coherence()``
on complex SLCs read the rasters through a helper that casts to real
float32 and threw the phase away.
"""

from __future__ import annotations

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.utils.sar_math import estimate_interferometric_coherence  # noqa: E402


def _write_complex(path, data):
    profile = {
        "driver": "GTiff",
        "height": data.shape[0],
        "width": data.shape[1],
        "count": 1,
        "dtype": "complex64",
        "crs": "EPSG:32630",
        "transform": from_origin(500000.0, 600000.0, 10.0, 10.0),
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(data.astype(np.complex64), 1)
    return path


def _pair(tmp_path, seed=0):
    """Two complex SLCs with identical magnitude and a pixel-varying phase
    difference. Their amplitudes are equal, so amplitude-only (real) input
    would show coherence ~1 everywhere. The true complex coherence is low,
    which is what separates a phase-preserving read from a lossy one."""
    rng = np.random.default_rng(seed)
    shape = (24, 24)
    s1 = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    phase = rng.uniform(-np.pi, np.pi, size=shape)
    s2 = (s1 * np.exp(1j * phase)).astype(np.complex64)
    return (
        s1,
        s2,
        _write_complex(tmp_path / "a.tif", s1),
        _write_complex(tmp_path / "b.tif", s2),
    )


def test_single_class_behind_every_public_name():
    from pygeofetch.processing import SARProcessor as via_processing_pkg
    from pygeofetch.processing.sar import SARProcessor as canonical
    from pygeofetch.sar import SARProcessor as via_sar_pkg
    from pygeofetch.sar.processor import SARProcessor as via_shim

    assert via_processing_pkg is canonical
    assert via_sar_pkg is canonical
    assert via_shim is canonical


def test_native_backend_and_client_use_the_canonical_class():
    from pygeofetch.processing.sar import SARProcessor
    from pygeofetch.sar._native import NativeSARBackend

    assert type(NativeSARBackend()._proc) is SARProcessor

    from pygeofetch import PyGeoFetch

    assert type(PyGeoFetch().sar) is SARProcessor


@pytest.mark.parametrize(
    "import_path", ["pygeofetch.processing.sar", "pygeofetch.sar.processor"]
)
def test_coherence_preserves_complex_phase(tmp_path, import_path):
    import importlib

    SARProcessor = importlib.import_module(import_path).SARProcessor
    s1, s2, p1, p2 = _pair(tmp_path)

    res = SARProcessor().coherence(p1, p2, window=5, output=str(tmp_path / "coh.tif"))
    assert res.success
    with rasterio.open(res.output_path) as src:
        got = src.read(1)

    expected = estimate_interferometric_coherence(s1, s2, window=5)
    np.testing.assert_allclose(got, expected, atol=1e-5)
    # Random phase difference -> low coherence. A lossy real-valued read
    # gives ~1.0 here, because the two amplitudes are identical.
    assert float(np.mean(got)) < 0.6


def test_coherence_rejects_complex_shape_mismatch(tmp_path):
    from pygeofetch.processing.sar import SARProcessor

    rng = np.random.default_rng(1)
    a = (rng.normal(size=(10, 10)) + 1j * rng.normal(size=(10, 10))).astype(
        np.complex64
    )
    b = (rng.normal(size=(12, 10)) + 1j * rng.normal(size=(12, 10))).astype(
        np.complex64
    )
    p1 = _write_complex(tmp_path / "a.tif", a)
    p2 = _write_complex(tmp_path / "b.tif", b)

    # Processing ops report failures through ProcessingResult (the @_timed
    # wrapper catches the ValueError), they do not raise.
    res = SARProcessor().coherence(p1, p2, window=3, output=str(tmp_path / "c.tif"))
    assert not res.success
    assert "shape mismatch" in res.error
