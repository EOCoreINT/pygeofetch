"""Regression test for multilooked interferogram result georeferencing (#9)."""

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import Affine, from_origin

from pygeofetch.insar.interferogram import InterferogramGenerator, InterferogramResult


def _write_complex_geotiff(path, array, transform):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="complex64",
        crs="EPSG:4326",
        transform=transform,
    ) as dst:
        dst.write(array.astype(np.complex64), 1)


def test_multilook_scales_profile_transform_and_size(tmp_path):
    rng = np.random.default_rng(0)
    h, w = 120, 120
    looks_azimuth, looks_range = 2, 3
    world = (rng.normal(size=(h, w)) + 1j * rng.normal(size=(h, w))).astype(
        np.complex64
    )
    native_transform = from_origin(10.0, 45.0, 0.0002, 0.0002)
    ref = tmp_path / "ref.tif"
    sec = tmp_path / "sec.tif"
    _write_complex_geotiff(ref, world, native_transform)
    _write_complex_geotiff(sec, world, native_transform)

    result = InterferogramGenerator().process_pair(
        reference=ref,
        secondary=sec,
        coregistration_method="raster_collocation",
        coregistration_refine_by_coherence=False,
        looks_azimuth=looks_azimuth,
        looks_range=looks_range,
    )

    out_h, out_w = h // looks_azimuth, w // looks_range
    assert result.interferogram.shape == (out_h, out_w)
    assert (result.profile["height"], result.profile["width"]) == (out_h, out_w)

    expected_transform = native_transform * Affine.scale(looks_range, looks_azimuth)
    assert tuple(result.profile["transform"]) == pytest.approx(
        tuple(expected_transform)
    )
    assert result.metadata["native_profile_transform"] == native_transform

    for row, col in [(0, 0), (out_h // 2, out_w // 2), (out_h - 1, out_w - 1)]:
        x, y = result.profile["transform"] @ (col + 0.5, row + 0.5)
        native_col, native_row = ~native_transform @ (x, y)
        assert native_col == pytest.approx((col + 0.5) * looks_range)
        assert native_row == pytest.approx((row + 0.5) * looks_azimuth)
        out_col, out_row = ~result.profile["transform"] @ (x, y)
        assert (out_col, out_row) == pytest.approx((col + 0.5, row + 0.5))

    out_dir = tmp_path / "saved"
    paths = result.save(out_dir, auto_visualize=False)
    with rasterio.open(paths["wrapped_phase"]) as src:
        assert (src.height, src.width) == (out_h, out_w)
        assert tuple(src.transform) == pytest.approx(tuple(expected_transform))
    loaded = InterferogramResult.load(out_dir)
    assert loaded.metadata["native_profile_transform"] == native_transform
    assert tuple(loaded.profile["transform"]) == pytest.approx(
        tuple(expected_transform)
    )
