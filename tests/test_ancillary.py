"""
Ancillary layers and flood masks (AUDIT.md P3.3/P3.4), offline: tiles are
written locally under their upstream names and read through ``tile_url``.
The live endpoints are read only with ``PYGEOFETCH_LIVE_TESTS=1``.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.processing import ancillary as A  # noqa: E402
from pygeofetch.sar import flood as F  # noqa: E402


def _tif(path, data, transform, crs="EPSG:4326", nodata=None, tags=None):
    data = np.asarray(data)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[1],
        height=data.shape[0],
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as d:
        d.write(data, 1)
        if tags:
            d.update_tags(**tags)
    return path


def test_tile_names():
    assert A._gsw_tiles(6.2, 45.2, 6.3, 45.3) == ["0E_50N"]
    assert A._gsw_tiles(-5, -15, -4, -14) == ["10W_10S"]
    assert sorted(A._gsw_tiles(9.5, 39.5, 10.5, 40.5)) == sorted(
        ["0E_40N", "0E_50N", "10E_40N", "10E_50N"]
    )
    assert A._worldcover_tiles(6.2, 45.2, 6.3, 45.3) == ["N45E006"]
    assert A._worldcover_tiles(-1, -1, -0.5, -0.5) == ["S03W003"]
    assert A._hand_tiles(6.2, 45.2, 6.3, 45.3) == [
        "Copernicus_DSM_COG_10_N45_00_E006_00_HAND"
    ]
    for (
        layer
    ) in A.LAYERS.values():  # the template formats each name into the real file name
        assert "{name}" in layer.url


@pytest.fixture()
def tiles(tmp_path):
    """Synthetic GSW, WorldCover and HAND tiles around (6.25 E, 45.25 N)."""
    d = tmp_path / "tiles"
    d.mkdir()
    # GSW 0E_50N, coarse copy: 0.01° pixels over 6-7 E, 45-46 N is enough
    occ = np.zeros((100, 100), np.uint8)
    occ[:50, :] = 95  # northern half: permanent water
    occ[50:, :50] = 255  # upstream no data
    t = from_origin(6.0, 46.0, 0.01, 0.01)
    _tif(d / "occurrence_0E_50Nv1_4_2021.tif", occ, t)
    wc = np.full((100, 100), 40, np.uint8)
    wc[:, 50:] = 50  # eastern half built-up
    _tif(d / "ESA_WorldCover_10m_2021_v200_N45E006_Map.tif", wc, t, nodata=0)
    hand = np.tile(
        np.linspace(0, 99, 100, dtype=np.float32), (100, 1)
    )  # rises eastward
    _tif(d / "Copernicus_DSM_COG_10_N45_00_E006_00_HAND.tif", hand, t)
    return d


@pytest.fixture()
def target(tmp_path):
    """A UTM 32N grid inside the tiles (1 km, 10 m pixels)."""
    from pyproj import Transformer

    x, y = Transformer.from_crs(4326, 32632, always_xy=True).transform(6.45, 45.55)
    return _tif(
        tmp_path / "like.tif",
        np.zeros((100, 100), np.float32),
        from_origin(x, y, 10, 10),
        crs="EPSG:32632",
        tags={"UNITS": "dB"},
    )


def _read(p):
    with rasterio.open(p) as s:
        return s.read(1), s.profile, s.tags()


def test_get_reads_each_layer_onto_the_grid(tiles, target, tmp_path):
    svc = A.AncillaryService()
    r = svc.get("gsw_occurrence", target, tmp_path / "gsw.tif", tile_url=str(tiles))
    gsw, prof, tags = _read(tmp_path / "gsw.tif")
    assert prof["crs"].to_epsg() == 32632 and gsw.shape == (100, 100)
    assert set(np.unique(gsw[np.isfinite(gsw)])) <= {
        0.0,
        95.0,
    }  # nearest: whole percent
    assert tags["LAYER"] == "gsw_occurrence" and r.metadata["tiles"] == ["0E_50N"]
    svc.get("worldcover", target, tmp_path / "wc.tif", tile_url=str(tiles))
    wc, prof, _ = _read(tmp_path / "wc.tif")
    assert (
        prof["dtype"] == "uint8"
        and prof["nodata"] == 0
        and set(np.unique(wc)) <= {40, 50}
    )
    svc.get("hand", target, tmp_path / "hand.tif", tile_url=str(tiles))
    hand, prof, tags = _read(tmp_path / "hand.tif")
    assert prof["dtype"] == "float32" and tags["UNITS"] == "m"
    assert 40 < np.nanmean(hand) < 50  # 6.45-6.46 E on a ramp of 1 m per 0.01°
    side = json.loads((tmp_path / "hand.tif.json").read_text())
    assert side["operation"] == "ancillary.hand"


def test_upstream_nodata_and_out_of_range_values_become_nodata(tiles, tmp_path):
    like = _tif(
        tmp_path / "like.tif",
        np.zeros((50, 50), np.float32),
        from_origin(6.0, 45.5, 0.01, 0.01),
    )  # south-west quarter: GSW value 255
    A.AncillaryService().get(
        "gsw_occurrence", like, tmp_path / "g.tif", tile_url=str(tiles)
    )
    g, _, _ = _read(tmp_path / "g.tif")
    assert np.isnan(g).all()


def test_missing_tiles_are_listed_and_all_missing_raises(tiles, tmp_path):
    # grid straddling 7 E: the HAND tile E007 does not exist locally
    like = _tif(
        tmp_path / "like.tif",
        np.zeros((10, 40), np.float32),
        from_origin(6.8, 45.5, 0.01, 0.01),
    )
    r = A.AncillaryService().get("hand", like, tmp_path / "h.tif", tile_url=str(tiles))
    assert r.metadata["missing_tiles"] == ["Copernicus_DSM_COG_10_N45_00_E007_00_HAND"]
    h, _, _ = _read(tmp_path / "h.tif")
    assert np.isfinite(h[:, :18]).all() and np.isnan(h[:, 22:]).all()
    far = _tif(
        tmp_path / "far.tif",
        np.zeros((10, 10), np.float32),
        from_origin(20.0, 10.0, 0.01, 0.01),
    )
    with pytest.raises(FileNotFoundError, match="no tile"):
        A.AncillaryService().get("hand", far, tmp_path / "x.tif", tile_url=str(tiles))
    with pytest.raises(ValueError, match="layer"):
        A.AncillaryService().get("nope", far, tmp_path / "x.tif")


def test_template_and_environment_override(tiles, target, tmp_path, monkeypatch):
    tpl = str(tiles / "Copernicus_DSM_COG_10_N45_00_E006_00_HAND.tif").replace(
        "Copernicus_DSM_COG_10_N45_00_E006_00_HAND", "{name}"
    )
    A.AncillaryService().get("hand", target, tmp_path / "a.tif", tile_url=tpl)
    monkeypatch.setenv("PYGEOFETCH_HAND_URL", str(tiles))
    A.AncillaryService().get("hand", target, tmp_path / "b.tif")
    np.testing.assert_array_equal(
        _read(tmp_path / "a.tif")[0], _read(tmp_path / "b.tif")[0]
    )


def test_client_and_cli(tiles, target, tmp_path):
    from click.testing import CliRunner

    from pygeofetch.cli.dem_commands import dem
    from pygeofetch.core.engine import PyGeoFetch

    assert isinstance(PyGeoFetch().ancillary, A.AncillaryService)
    res = CliRunner().invoke(
        dem,
        [
            "ancillary",
            "worldcover",
            str(target),
            "-o",
            str(tmp_path / "w.tif"),
            "--tile-url",
            str(tiles),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "N45E006" in res.output


# ── flood masks ──────────────────────────────────────────────────────────


def test_flood_masks(tmp_path):
    """HAND drops high flood, reference water makes it permanent, exclusion -> no data."""
    h = w = 200
    t = from_origin(500000, 4500000, 10, 10)
    rng = np.random.default_rng(1)
    pre = np.full((h, w), -9.0)
    post = pre.copy()
    post[50:150, :] = -20.0  # flood band across the whole width
    noise = lambda: 10 * np.log10(rng.gamma(16, 1 / 16, (h, w)))  # noqa: E731
    pre_p = _tif(
        tmp_path / "pre.tif",
        (pre + noise()).astype(np.float32),
        t,
        "EPSG:32630",
        tags={"UNITS": "dB"},
    )
    post_p = _tif(
        tmp_path / "post.tif",
        (post + noise()).astype(np.float32),
        t,
        "EPSG:32630",
        tags={"UNITS": "dB"},
    )
    hand = np.zeros((h, w), np.float32)
    hand[:, 150:] = 40.0  # east: far above drainage
    occ = np.zeros((h, w), np.uint8)
    occ[:, :50] = 90  # west: river seen in 90 % of months
    excl = np.zeros((h, w), np.uint8)
    excl[:, 100:110] = 1  # a stripe excluded (e.g. WorldCover built-up)
    kw = dict(
        hand=_tif(tmp_path / "hand.tif", hand, t, "EPSG:32630", tags={"UNITS": "m"}),
        reference_water=_tif(tmp_path / "occ.tif", occ, t, "EPSG:32630"),
        exclusion_mask=_tif(tmp_path / "ex.tif", excl, t, "EPSG:32630"),
    )
    r = F.flood_classify(
        post_p, tmp_path / "c.tif", pre=pre_p, threshold_db=-15, change_db=-5, **kw
    )
    c, _, _ = _read(tmp_path / "c.tif")
    band = slice(50, 150)
    assert (c[band, :50] == F.PERMANENT).mean() > 0.99
    assert (c[band, 50:100] == F.FLOOD).mean() > 0.99
    assert (c[:, 100:110] == F.NODATA).all()
    assert (c[band, 150:] == F.NOT_FLOODED).mean() > 0.99
    m = r.metadata["masks"]
    assert m["exclusion_mask_pixels"] == 2000
    assert m["hand_removed_pixels"] == pytest.approx(5000, rel=0.02)
    assert m["reference_water_pixels"] == pytest.approx(5000, rel=0.02)
    roles = {
        i["role"] for i in json.loads((tmp_path / "c.tif.json").read_text())["inputs"]
    }
    assert {"hand", "reference_water", "exclusion_mask"} <= roles


@pytest.mark.skipif(
    os.environ.get("PYGEOFETCH_LIVE_TESTS") != "1",
    reason="live endpoints: set PYGEOFETCH_LIVE_TESTS=1",
)
def test_live_tile_headers():
    for layer, name in (
        ("gsw_occurrence", "0E_50N"),
        ("worldcover", "N45E006"),
        ("hand", "Copernicus_DSM_COG_10_N45_00_E006_00_HAND"),
    ):
        loc = A._location(A.LAYERS[layer], name, None)
        with rasterio.open(loc) as s:
            assert s.crs.to_epsg() == 4326
