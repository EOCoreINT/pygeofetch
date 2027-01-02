"""Bands given as ``(file, band number)`` must give the same result as separate files."""

from __future__ import annotations

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")

from rasterio.transform import from_origin  # noqa: E402

from pygeofetch import PyGeoFetch  # noqa: E402

ROLES = ["blue", "green", "red", "rededge", "nir", "swir1", "swir2"]
METHODS = {
    "ndvi": ["red", "nir"],
    "ndre": ["rededge", "nir"],
    "evi": ["blue", "red", "nir"],
    "savi": ["red", "nir"],
    "ndwi": ["green", "nir"],
    "mndwi": ["green", "swir1"],
    "ndbi": ["nir", "swir1"],
    "ndsi": ["green", "swir1"],
    "ndmi": ["nir", "swir1"],
    "nbr": ["nir", "swir2"],
}


@pytest.fixture
def files(tmp_path):
    data = np.random.default_rng(0).uniform(0.05, 0.6, (7, 40, 40)).astype("float32")
    profile = {
        "driver": "GTiff",
        "width": 40,
        "height": 40,
        "dtype": "float32",
        "crs": "EPSG:32630",
        "transform": from_origin(0, 0, 10, 10),
    }
    with rasterio.open(tmp_path / "all.tif", "w", count=7, **profile) as dst:
        dst.write(data)
    for role, band in zip(ROLES, data):
        with rasterio.open(tmp_path / f"{role}.tif", "w", count=1, **profile) as dst:
            dst.write(band, 1)
    return tmp_path


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("method", METHODS)
def test_band_numbers(files, method, chunked):
    run = getattr(PyGeoFetch(log_level="ERROR").indices, method)
    roles = METHODS[method]
    one = {r: str(files / f"{r}.tif") for r in roles}
    numbered = {r: (str(files / "all.tif"), ROLES.index(r) + 1) for r in roles}
    a = run(**one, output=str(files / "a.tif"), chunked=chunked)
    b = run(**numbered, output=str(files / "b.tif"), chunked=chunked)
    assert a.success, a.error
    assert b.success, b.error
    with rasterio.open(files / "a.tif") as x, rasterio.open(files / "b.tif") as y:
        np.testing.assert_array_equal(x.read(1), y.read(1))
