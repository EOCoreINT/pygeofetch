"""
Mask cleanup (AUDIT.md P3.6): minimum mapping unit and morphology on
1 / 0 / 255 masks, with no data kept and never eroding or feeding the class.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

pytest.importorskip("scipy")
from pygeofetch.processing import cleanup as C  # noqa: E402

N = C.NODATA


def _blank(h=30, w=30):
    return np.zeros((h, w), np.uint8)


def test_mmu_removes_small_patches_only():
    m = _blank()
    m[5:7, 5:7] = 1  # 4 px
    m[15:20, 15:20] = 1  # 25 px
    out, st = C.minimum_mapping_unit(m, min_pixels=10)
    assert out[5:7, 5:7].sum() == 0 and out[15:20, 15:20].all()
    assert st["patches_removed"] == 1 and st["patches_kept"] == 1


def test_mmu_connectivity():
    m = _blank()
    m[10, 10] = m[11, 11] = m[12, 12] = (
        1  # diagonal chain: 1 patch of 3 (8-conn), 3 of 1
    )
    assert C.minimum_mapping_unit(m, min_pixels=3)[0].sum() == 3
    assert C.minimum_mapping_unit(m, min_pixels=3, connectivity=4)[0].sum() == 0


def test_mmu_keeps_patches_touching_nodata_or_the_edge_by_default():
    m = _blank()
    m[0:2, 10:12] = 1  # at the edge
    m[20:22, 20:22] = 1
    m[20:22, 22] = N  # next to no data
    m[10:12, 5:7] = 1  # isolated
    out, _ = C.minimum_mapping_unit(m, min_pixels=10)
    assert (
        out[0:2, 10:12].all() and out[20:22, 20:22].all() and not out[10:12, 5:7].any()
    )
    out2, _ = C.minimum_mapping_unit(m, min_pixels=10, keep_touching_nodata=False)
    assert not (out2 == 1).any()
    assert (out2 == N).sum() == (m == N).sum()  # no data untouched


def test_fill_holes_only_enclosed():
    m = _blank()
    m[5:15, 5:15] = 1
    m[9:11, 9:11] = 0  # enclosed hole of 4
    m[20:30, 0:10] = 1
    m[25:30, 0:2] = 0  # background reaching the edge: not a hole
    out, st = C.minimum_mapping_unit(m, min_pixels=10, fill_holes=True)
    assert out[9:11, 9:11].all()
    assert not out[25:30, 0:2].any()
    assert st["holes_removed"] == 1


def test_area_unit_on_projected_and_geographic_grids():
    from affine import Affine
    from rasterio.crs import CRS

    m = _blank()
    m[10:13, 10:13] = 1  # 9 px
    utm = CRS.from_epsg(32630)
    t10 = Affine(10, 0, 500000, 0, -10, 4500000)  # 100 m² pixels: 900 m²
    assert C.minimum_mapping_unit(m, 1000, transform=t10, crs=utm)[0].sum() == 0
    assert C.minimum_mapping_unit(m, 800, transform=t10, crs=utm)[0].sum() == 9
    # 0.0001° pixels at 60°N: ~ 11.1 m x 5.6 m (half of the equator's width)
    geo = CRS.from_epsg(4326)
    t = Affine(1e-4, 0, 10.0, 0, -1e-4, 60.0 + 15e-4)
    areas = C.pixel_areas(t, geo, m.shape)
    expected = (6378137 * math.radians(1e-4)) ** 2 * math.cos(math.radians(60))
    assert areas[15, 0] == pytest.approx(expected, rel=0.01)
    patch = 9 * areas[11, 0]
    assert C.minimum_mapping_unit(m, patch * 1.01, transform=t, crs=geo)[0].sum() == 0
    assert C.minimum_mapping_unit(m, patch * 0.99, transform=t, crs=geo)[0].sum() == 9


def test_mmu_arguments():
    m = _blank()
    with pytest.raises(ValueError):
        C.minimum_mapping_unit(m)
    with pytest.raises(ValueError):
        C.minimum_mapping_unit(m, 100.0)  # area without transform
    with pytest.raises(ValueError):
        C.minimum_mapping_unit(m + 2, min_pixels=3)


def test_opening_drops_specks_and_keeps_blocks():
    m = _blank()
    m[3, 3] = 1
    m[10:20, 10:20] = 1
    m[14, 20:25] = 1  # one-pixel-wide spur
    out, st = C.morphology(m, "open", 1)
    assert out[3, 3] == 0 and not out[14, 21:25].any()
    assert out[11:19, 11:19].all()
    assert st["pixels_changed"] > 0


def test_closing_fills_narrow_gaps():
    m = _blank()
    m[5:15, 5:15] = 1
    m[5:15, 10] = 0  # one-pixel slit
    out, _ = C.morphology(m, "close", 1)
    assert out[6:14, 10].all()


def test_nodata_neither_erodes_nor_feeds():
    m = _blank()
    m[10:20, 10:20] = 1
    m[10:20, 20:25] = N  # no data along one side of the block
    m[2, 2:5] = N
    opened, _ = C.morphology(m, "open", 1)
    assert opened[10:20, 19].all()  # the side facing no data is not eaten
    assert (opened == N).sum() == (m == N).sum()
    closed, _ = C.morphology(m, "close", 2)
    assert (closed[m == N] == N).all() and (closed[m != N] != N).all()


def test_morphology_arguments():
    with pytest.raises(ValueError):
        C.morphology(_blank(), "dilate")
    with pytest.raises(ValueError):
        C.morphology(_blank(), "open", 0)


# ── client.post.clean_mask and CLI ───────────────────────────────────────


@pytest.fixture
def mask_tif(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    m = _blank(40, 40)
    m[5, 5] = 1
    m[10:30, 10:30] = 1
    m[18:20, 18:20] = 0
    m[35:40, 35:40] = N
    p = tmp_path / "flood.tif"
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=1,
        dtype="uint8",
        crs="EPSG:32630",
        transform=from_origin(500000, 4500000, 10, 10),
        nodata=255,
    ) as d:
        d.write(m, 1)
        d.update_tags(SOURCE="test")
    return p


def test_clean_mask(mask_tif, tmp_path):
    rasterio = pytest.importorskip("rasterio")
    from pygeofetch.processing.postprocessor import PostProcessor

    r = PostProcessor().clean_mask(
        mask_tif,
        str(tmp_path / "c.tif"),
        min_area_m2=1000,
        fill_holes=True,
        morphology="open",
    )
    assert r.success, r.error
    with rasterio.open(tmp_path / "c.tif") as s:
        out, tags = s.read(1), s.tags()
    assert out[5, 5] == 0 and out[18:20, 18:20].all() and (out[35:, 35:] == N).all()
    assert tags["SOURCE"] == "test" and "mmu" in tags["CLEANUP"]
    assert (
        r.metadata["mmu"]["patches_removed"]
        + r.metadata["morphology"]["pixels_changed"]
        >= 1
    )
    side = json.loads((tmp_path / "c.tif.json").read_text())
    assert side["operation"] == "post.clean_mask"


def test_clean_mask_cli(mask_tif, tmp_path):
    from click.testing import CliRunner

    from pygeofetch.cli.postprocess_commands import post

    res = CliRunner().invoke(
        post,
        [
            "clean-mask",
            str(mask_tif),
            "-o",
            str(tmp_path / "c.tif"),
            "--min-pixels",
            "5",
            "--fill-holes",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (tmp_path / "c.tif").exists()
