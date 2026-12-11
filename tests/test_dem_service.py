"""
DEM service and EGM2008 geoid (AUDIT.md P2.2).

Offline tests use synthetic Copernicus-style tiles (a planar height field,
so bilinear resampling must reproduce it exactly, also across tile edges)
and a synthetic global geoid grid with the same layout as PROJ-data's
us_nga_egm08_25.tif (point-registered nodes, 180° wrap).

Live tests against the real tiles and grid run with PYGEOFETCH_LIVE_TESTS=1.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import Affine, from_origin  # noqa: E402

from pygeofetch.processing import geoid  # noqa: E402
from pygeofetch.processing.dem import (  # noqa: E402
    DEMService,
    copernicus_tile_name,
    copernicus_tiles,
)
from pygeofetch.processing.provenance import read_sidecar  # noqa: E402

LIVE = pytest.mark.skipif(
    os.environ.get("PYGEOFETCH_LIVE_TESTS") != "1",
    reason="set PYGEOFETCH_LIVE_TESTS=1 to run network tests",
)

GRES = 1.0  # synthetic geoid node spacing, degrees


def n_true(lon, lat):
    """Smooth, 360°-periodic synthetic undulation."""
    return 20.0 * np.cos(np.radians(lon)) + 0.3 * lat


@pytest.fixture
def geoid_grid(tmp_path):
    """Global point-registered grid like us_nga_egm08_25.tif (nodes at k·GRES)."""
    lons = -180.0 + GRES * np.arange(int(360 / GRES))
    lats = 90.0 - GRES * np.arange(int(180 / GRES) + 1)
    lo, la = np.meshgrid(lons, lats)
    path = tmp_path / geoid.EGM2008_GRID
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=lons.size,
        height=lats.size,
        count=1,
        dtype="float32",
        crs="EPSG:4979",
        transform=from_origin(-180 - GRES / 2, 90 + GRES / 2, GRES, GRES),
    ) as d:
        d.write(n_true(lo, la).astype("float32"), 1)
        d.update_tags(
            TYPE="VERTICAL_OFFSET_GEOGRAPHIC_TO_VERTICAL",
            target_crs_epsg_code="3855",
            AREA_OR_POINT="Point",
        )
    return path


@pytest.fixture(autouse=True)
def _no_real_grid(monkeypatch, tmp_path):
    """Never pick up (or download) a real grid in offline tests."""
    monkeypatch.setattr(geoid, "_proj_dirs", lambda: [])
    monkeypatch.setenv("PYGEOFETCH_GEOID_DIR", str(tmp_path / "geoid_cache"))
    monkeypatch.delenv("PYGEOFETCH_GEOID", raising=False)


def plane(lon, lat):
    return 100.0 + 1000.0 * (lon - 20.0) + 500.0 * (lat - 50.0)


TRES = 1.0 / 120  # synthetic tile spacing


def _tiles(tmp_path, cells, lon_res=None):
    """
    Write point-registered tiles (nodes at whole degrees) for (lat, lon) cells,
    like GLO-30. ``lon_res`` maps a tile latitude to its longitude spacing
    (GLO-30 widens it at 50/60/70/80°); latitude spacing is always TRES.
    """
    d = tmp_path / "tiles"
    d.mkdir(exist_ok=True)
    n = int(round(1 / TRES))
    for lat0, lon0 in cells:
        rx = (lon_res or {}).get(lat0, TRES)
        m = int(round(1 / rx))
        name = copernicus_tile_name(lat0, lon0)
        lons = lon0 + rx * np.arange(m)
        lats = lat0 + 1 - TRES * np.arange(n)
        lo, la = np.meshgrid(lons, lats)
        tr = Affine(rx, 0, lon0 - rx / 2, 0, -TRES, lat0 + 1 + TRES / 2)
        with rasterio.open(
            d / f"{name}.tif",
            "w",
            driver="GTiff",
            width=m,
            height=n,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=tr,
        ) as t:
            t.write(plane(lo, la).astype("float32"), 1)
    return str(d / "{name}.tif")


# ── geoid ────────────────────────────────────────────────────────────────


class TestGeoid:
    def test_bilinear_matches_field(self, geoid_grid):
        rng = np.random.default_rng(0)
        lon = rng.uniform(-180, 180, 500)
        lat = rng.uniform(-85, 85, 500)
        got = geoid.geoid_undulation(lon, lat, geoid_grid)
        assert np.max(np.abs(got - n_true(lon, lat))) < 0.01

    def test_nodes_are_exact_and_longitude_wraps(self, geoid_grid):
        assert geoid.geoid_undulation(10.0, 40.0, geoid_grid) == pytest.approx(
            n_true(10.0, 40.0), abs=1e-4
        )
        east = geoid.geoid_undulation(179.5, 10.0, geoid_grid)
        west = geoid.geoid_undulation(-180.5, 10.0, geoid_grid)
        assert east == pytest.approx(west, abs=1e-6)
        assert east == pytest.approx(n_true(179.5, 10.0), abs=0.01)

    def test_nan_in_nan_out(self, geoid_grid):
        got = geoid.geoid_undulation([np.nan, 0.0], [0.0, 0.0], geoid_grid)
        assert np.isnan(got[0]) and np.isfinite(got[1])

    def test_search_order(self, geoid_grid, tmp_path, monkeypatch):
        cache = tmp_path / "geoid_cache"
        cache.mkdir()
        (cache / geoid.EGM2008_GRID).write_bytes(geoid_grid.read_bytes())
        assert geoid.find_geoid_grid() == cache / geoid.EGM2008_GRID
        proj = tmp_path / "proj"
        proj.mkdir()
        (proj / geoid.EGM2008_GRID).write_bytes(geoid_grid.read_bytes())
        monkeypatch.setattr(geoid, "_proj_dirs", lambda: [proj])
        assert geoid.find_geoid_grid() == proj / geoid.EGM2008_GRID
        monkeypatch.setenv("PYGEOFETCH_GEOID", str(geoid_grid))
        assert geoid.find_geoid_grid() == geoid_grid
        assert (
            geoid.find_geoid_grid(proj / geoid.EGM2008_GRID)
            == proj / geoid.EGM2008_GRID
        )

    def test_offline_raises_clearly(self):
        with pytest.raises(geoid.GeoidUnavailableError, match="geoid_path"):
            geoid.get_geoid_grid(download=False)

    def test_bad_download_is_not_kept(self, monkeypatch, tmp_path):
        class Resp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def raise_for_status(self):
                pass

            def iter_content(self, chunk_size):
                yield b"<html>not a grid</html>"

        import requests

        monkeypatch.setattr(requests, "get", lambda *a, **k: Resp())
        with pytest.raises(geoid.GeoidUnavailableError, match="not the expected grid"):
            geoid.get_geoid_grid()
        assert list((tmp_path / "geoid_cache").iterdir()) == []

    def test_grid_validation(self, geoid_grid, tmp_path):
        assert geoid.is_geoid_grid(geoid_grid)
        bad = tmp_path / "x.tif"
        bad.write_text("nope")
        assert not geoid.is_geoid_grid(bad)


# ── DEM ──────────────────────────────────────────────────────────────────


def test_tile_names():
    assert copernicus_tile_name(50, 19) == "Copernicus_DSM_COG_10_N50_00_E019_00_DEM"
    assert copernicus_tile_name(-1, -1) == "Copernicus_DSM_COG_10_S01_00_W001_00_DEM"
    assert copernicus_tiles((19.5, 49.5, 20.5, 50.5)) == [
        copernicus_tile_name(49, 19),
        copernicus_tile_name(49, 20),
        copernicus_tile_name(50, 19),
        copernicus_tile_name(50, 20),
    ]
    with pytest.raises(ValueError, match="antimeridian"):
        copernicus_tiles((179.5, 0, -179.5, 1))


def _read(path):
    with rasterio.open(path) as s:
        t = s.transform
        rows, cols = np.mgrid[0 : s.height, 0 : s.width]
        lon = t.c + (cols + 0.5) * t.a
        lat = t.f + (rows + 0.5) * t.e
        return s.read(1).astype(float), lon, lat, s.tags()


class TestDem:
    BBOX = (19.8, 49.8, 20.2, 50.2)  # four tiles

    def test_orthometric_mosaic_is_exact_across_tiles(self, tmp_path):
        url = _tiles(tmp_path, [(49, 19), (49, 20), (50, 19), (50, 20)])
        r = DEMService().get(
            self.BBOX,
            tmp_path / "o.tif",
            height="orthometric",
            resolution_deg=1 / 240,
            buffer_deg=0,
            tile_url=url,
        )
        assert r.success, r.error
        h, lon, lat, tags = _read(r.output_path)
        assert np.max(np.abs(h - plane(lon, lat))) < 1e-2
        assert tags["HEIGHT"] == "orthometric" and "EGM2008" in tags["VERTICAL_DATUM"]
        assert len(r.metadata["tiles"]) == 4 and r.metadata["sea_filled_tiles"] == []

    def test_latitude_band_boundary_is_continuous(self, tmp_path):
        # longitude spacing changes at 50°N, as in GLO-30; rows still align
        url = _tiles(
            tmp_path, [(49, 19), (49, 20), (50, 19), (50, 20)], lon_res={50: 1.0 / 80}
        )
        r = DEMService().get(
            self.BBOX,
            tmp_path / "b.tif",
            height="orthometric",
            resolution_deg=1 / 240,
            buffer_deg=0,
            tile_url=url,
        )
        assert r.success, r.error
        h, lon, lat, _ = _read(r.output_path)
        err = np.abs(h - plane(lon, lat))
        seam = np.abs(lat - 50.0) < 2 * TRES
        assert seam.any()
        assert err[seam].max() < 1e-2  # the strip between the two bands
        assert err.max() < 1e-2

    def test_ellipsoidal_adds_geoid(self, tmp_path, geoid_grid):
        url = _tiles(tmp_path, [(49, 19), (49, 20), (50, 19), (50, 20)])
        r = DEMService().get(
            self.BBOX,
            tmp_path / "e.tif",
            resolution_deg=1 / 240,
            buffer_deg=0,
            tile_url=url,
            geoid_path=geoid_grid,
        )
        assert r.success, r.error
        h, lon, lat, tags = _read(r.output_path)
        expected = plane(lon, lat) + geoid.geoid_undulation(lon, lat, geoid_grid)
        assert np.max(np.abs(h - expected)) < 1e-2
        assert tags["HEIGHT"] == "ellipsoidal"
        doc = read_sidecar(r.output_path)
        assert doc["operation"] == "dem.get"
        assert doc["inputs"][0]["role"] == "geoid"
        assert len(doc["ancillary"]["tiles"]) == 4

    def test_missing_tile_is_sea_level_and_listed(self, tmp_path):
        url = _tiles(tmp_path, [(49, 19), (50, 19), (50, 20)])  # no N49 E020
        r = DEMService().get(
            self.BBOX,
            tmp_path / "m.tif",
            height="orthometric",
            resolution_deg=1 / 240,
            buffer_deg=0,
            tile_url=url,
        )
        assert r.success, r.error
        h, lon, lat, _ = _read(r.output_path)
        sea = (lon > 20) & (lat < 50)
        assert np.all(h[sea] == 0.0)
        assert (
            np.max(
                np.abs(
                    h[(lon < 19.99) | (lat > 50.01)]
                    - plane(lon, lat)[(lon < 19.99) | (lat > 50.01)]
                )
            )
            < 1e-2
        )
        assert r.metadata["sea_filled_tiles"] == [copernicus_tile_name(49, 20)]
        r = DEMService().get(
            self.BBOX,
            tmp_path / "m2.tif",
            height="orthometric",
            missing="error",
            buffer_deg=0,
            tile_url=url,
        )
        assert not r.success and "N49_00_E020" in r.error

    def test_bad_arguments(self, tmp_path):
        assert not DEMService().get(self.BBOX, height="geoid").success
        assert not DEMService().get((20, 50, 19, 51)).success

    def test_to_ellipsoidal_on_a_projected_dem(self, tmp_path, geoid_grid):
        src = tmp_path / "utm.tif"
        h0 = np.full((20, 30), 250.0)
        h0[0, 0] = -9999
        tr = from_origin(500000, 5540000, 30, 30)  # UTM 34N, ~50°N 21°E
        with rasterio.open(
            src,
            "w",
            driver="GTiff",
            width=30,
            height=20,
            count=1,
            dtype="float32",
            crs="EPSG:32634",
            transform=tr,
            nodata=-9999,
        ) as d:
            d.write(h0.astype("float32"), 1)
        r = DEMService().to_ellipsoidal(
            src, tmp_path / "utm_e.tif", geoid_path=geoid_grid
        )
        assert r.success, r.error
        from pyproj import Transformer

        with rasterio.open(r.output_path) as s:
            out = s.read(1)
            assert s.tags()["HEIGHT"] == "ellipsoidal"
        x, y = tr * (10.5, 5.5)
        lon, lat = Transformer.from_crs(32634, 4326, always_xy=True).transform(x, y)
        assert out[5, 10] == pytest.approx(250 + n_true(lon, lat), abs=0.02)
        assert np.isnan(out[0, 0])
        again = DEMService().to_ellipsoidal(r.output_path, geoid_path=geoid_grid)
        assert not again.success and "already" in again.error


# ── live ─────────────────────────────────────────────────────────────────


@LIVE
def test_live_egm2008_known_values():
    # EGM2008 at (0°, 0°) is +17.16 m; central Europe about +40 m
    assert geoid.geoid_undulation(0.0, 0.0) == pytest.approx(17.2, abs=0.1)
    assert geoid.geoid_undulation(20.0, 50.0) == pytest.approx(39.7, abs=0.2)


@LIVE
def test_live_mosaic_matches_tiles_across_seams(tmp_path):
    """Real GLO-30 tiles: exact bilinear inside a band, continuous at 50°N."""
    from rasterio.windows import Window
    from scipy.ndimage import map_coordinates

    url = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"
    r = DEMService().get(
        (20.2, 49.99, 20.3, 50.01),
        tmp_path / "b.tif",
        height="orthometric",
        buffer_deg=0,
    )
    assert r.success, r.error
    h, lon, lat, _ = _read(r.output_path)
    north = rasterio.open(url.format(n=copernicus_tile_name(50, 20)))
    south = rasterio.open(url.format(n=copernicus_tile_name(49, 20)))
    lons = lon[0]

    def bil(src, la):
        t = src.transform
        row = (t.f - la) / src.res[1] - 0.5
        cols = (lons - t.c) / src.res[0] - 0.5
        r0, c0 = int(np.floor(row)), int(np.floor(cols.min()))
        win = src.read(
            1,
            window=Window(
                c0, r0, int(np.ceil(cols.max())) - c0 + 2, min(2, src.height - r0)
            ),
        )
        return map_coordinates(
            win.astype(float),
            [np.full_like(cols, row - r0), cols - c0],
            order=1,
            mode="nearest",
        )

    for i, la in enumerate(lat[:, 0]):
        if la > 50 + TRES_GLO:
            assert np.abs(h[i] - bil(north, la)).max() < 1e-3
        elif la < 50:
            assert np.abs(h[i] - bil(south, la)).max() < 1e-3
        else:  # the strip between the bands: within a metre of linear interpolation
            hn = bil(north, 50 + TRES_GLO)
            hs = bil(south, 50.0)
            f = (la - 50.0) / TRES_GLO
            assert np.abs(h[i] - (hs + f * (hn - hs))).max() < 1.0


TRES_GLO = 1.0 / 3600


@LIVE
def test_live_copernicus_tile_window(tmp_path):
    r = DEMService().get(
        (19.98, 49.98, 20.02, 50.02),
        tmp_path / "d.tif",
        height="orthometric",
        buffer_deg=0,
    )
    assert r.success, r.error
    assert len(r.metadata["tiles"]) == 4
    h, *_ = _read(r.output_path)
    assert 150 < np.nanmean(h) < 400


def test_client_and_cli(tmp_path, geoid_grid):
    from click.testing import CliRunner

    from pygeofetch import PyGeoFetch
    from pygeofetch.cli.main import cli

    assert isinstance(PyGeoFetch(log_level="WARNING").dem, DEMService)
    url = _tiles(tmp_path, [(50, 20)])
    os.environ["PYGEOFETCH_COPDEM_URL"] = url
    try:
        res = CliRunner().invoke(
            cli,
            [
                "dem",
                "get",
                "--bbox",
                "20.2,50.2,20.4,50.4",
                "-o",
                str(tmp_path / "c.tif"),
                "--geoid-path",
                str(geoid_grid),
            ],
        )
    finally:
        del os.environ["PYGEOFETCH_COPDEM_URL"]
    assert res.exit_code == 0, res.output
    assert (tmp_path / "c.tif").exists()
    res = CliRunner().invoke(cli, ["dem", "geoid", "--no-download"])
    assert res.exit_code != 0 and "not found" in res.output
    res = CliRunner().invoke(cli, ["dem", "get", "--bbox", "1,2,3"])
    assert res.exit_code != 0
