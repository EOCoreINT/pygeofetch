"""
P5.1 Sentinel-1 search filters (relative orbit, mode, direction,
polarisation) for Copernicus and ASF, and P5.3 the domain-aware mosaic.

The provider parameter names and value formats were checked once against
the live public catalogues (2026-12): CDSE ``relativeOrbitNumber``
(IntegerAttribute), ``operationalMode``, ``sliceNumber``; ASF
``processingLevel=GRD`` matches nothing (GRD_HD...), ``polarization=VV``
misses ``VV+VH`` scenes.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pygeofetch.models.search_query import SearchQuery
from pygeofetch.providers.alaska_satellite_facility import (
    AlaskaSatelliteFacilityProvider,
)
from pygeofetch.providers.copernicus import CopernicusProvider

BBOX = {"min_lon": -107, "min_lat": 35, "max_lon": -106, "max_lat": 36}


# ── 5.1 query fields ─────────────────────────────────────────────────────


def test_query_fields():
    q = SearchQuery(
        bbox=BBOX,
        relative_orbit="139, 37",
        instrument_mode="iw",
        pass_direction="ASCENDING",
    )
    assert q.relative_orbit == [37, 139] and q.relative_orbits == [37, 139]
    assert q.instrument_mode == "IW" and q.pass_direction == "ascending"
    assert SearchQuery(bbox=BBOX, relative_orbit=37).relative_orbits == [37]
    assert SearchQuery(bbox=BBOX).relative_orbits == []
    assert SearchQuery(bbox=BBOX, pass_direction="desc").pass_direction == "descending"
    with pytest.raises(ValueError):
        SearchQuery(bbox=BBOX, relative_orbit=0)
    with pytest.raises(ValueError):
        SearchQuery(bbox=BBOX, pass_direction="both")


def test_copernicus_filter():
    q = SearchQuery(
        bbox=BBOX,
        product_type="GRD",
        relative_orbit=[37, 139],
        instrument_mode="IW",
        pass_direction="descending",
    )
    f = CopernicusProvider()._build_odata_filter("SENTINEL-1", q)
    for o in (37, 139):
        assert (
            f"IntegerAttribute/any(att:att/Name eq 'relativeOrbitNumber' and "
            f"att/OData.CSC.IntegerAttribute/Value eq {o})"
        ) in f
    assert (
        "Value eq 37) or Attributes" in f
    )  # OR'd at the top level, not inside one any()
    assert (
        "Name eq 'operationalMode' and att/OData.CSC.StringAttribute/Value eq 'IW'" in f
    )
    assert "Value eq 'DESCENDING'" in f


def test_copernicus_parses_mode_and_slice():
    product = {
        "Id": "x",
        "Name": "S1A_IW_GRDH_1SDV_20150412T050215_20150412T050240_005446_006F0E_37E7.SAFE",
        "ContentDate": {"Start": "2015-04-12T05:02:15.274Z"},
        "Attributes": [
            {"Name": n, "Value": v}
            for n, v in (
                ("operationalMode", "IW"),
                ("sliceNumber", 7),
                ("relativeOrbitNumber", 124),
                ("orbitNumber", 5446),
                ("orbitDirection", "DESCENDING"),
                ("polarisationChannels", "VV&VH"),
                ("productType", "IW_GRDH_1S"),
            )
        ],
    }
    sd = CopernicusProvider()._product_to_satellite_data(product)
    assert (
        sd.instrument_mode,
        sd.slice_number,
        sd.relative_orbit,
        sd.orbit_number,
    ) == ("IW", 7, 124, 5446)
    assert sd.pass_direction == "descending"


def _asf(query, features=()):
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"type": "FeatureCollection", "features": list(features)}
    with patch("httpx.get", return_value=resp) as get:
        out = AlaskaSatelliteFacilityProvider().search(query)
    return get.call_args[1]["params"], out


def test_asf_params():
    params, _ = _asf(
        SearchQuery(
            bbox=BBOX,
            product_type="GRD",
            polarisation="VV",
            pass_direction="ascending",
            relative_orbit=[37, 139],
            instrument_mode="IW",
        )
    )
    assert params["processingLevel"] == "GRD_HD,GRD_HS,GRD_MD,GRD_MS,GRD_FD"
    assert params["polarization"] == "VV,VV+VH"
    assert params["flightDirection"] == "ASCENDING"
    assert params["relativeOrbit"] == "37,139"
    assert params["beamMode"] == "IW"
    p2, _ = _asf(SearchQuery(bbox=BBOX, product_type="SLC", polarisation="VV+VH"))
    assert p2["processingLevel"] == "SLC" and p2["polarization"] == "VV+VH"
    p3, _ = _asf(SearchQuery(bbox=BBOX))
    assert not {"polarization", "flightDirection", "relativeOrbit", "beamMode"} & set(
        p3
    )


def test_asf_fills_sar_fields():
    feat = {
        "type": "Feature",
        "geometry": None,
        "properties": {
            "sceneName": "S1C_IW_GRDH_1SDV_20261205T052821_20261205T052840_010635_015446_A6B8",
            "platform": "Sentinel-1C",
            "startTime": "2026-12-05T05:28:21Z",
            "processingLevel": "GRD_HD",
            "polarization": "VV+VH",
            "flightDirection": "ASCENDING",
            "pathNumber": 37,
            "frameNumber": 167,
            "beamModeType": "IW",
            "orbit": 10635,
        },
    }
    _, out = _asf(SearchQuery(bbox=BBOX), [feat])
    sd = out[0]
    assert (
        sd.product_type,
        sd.polarisation,
        sd.pass_direction,
        sd.relative_orbit,
        sd.frame_number,
        sd.instrument_mode,
        sd.orbit_number,
    ) == ("GRD_HD", "VV+VH", "ascending", 37, 167, "IW", 10635)


def test_search_cli_options():
    from click.testing import CliRunner

    from pygeofetch.cli.search_commands import search

    out = CliRunner().invoke(search, ["run", "--help"]).output
    assert "--relative-orbit" in out and "--mode" in out and "--pass-direction" in out


# ── 5.3 mosaic ───────────────────────────────────────────────────────────

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.processing.mosaic import mosaic_rasters  # noqa: E402

X0, Y0 = 500000.0, 4500000.0


def _tif(path, data, x0=X0, y0=Y0, res=10.0, crs="EPSG:32630", nodata=None, units=None):
    data = np.asarray(data)
    if data.ndim == 2:
        data = data[None]
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=data.shape[2],
        height=data.shape[1],
        count=data.shape[0],
        dtype=data.dtype,
        crs=crs,
        transform=from_origin(x0, y0, res, res),
        nodata=nodata,
    ) as d:
        d.write(data)
        if units:
            d.update_tags(UNITS=units)
    return path


def _read(p):
    with rasterio.open(p) as s:
        return s.read(1), s.profile, s.transform


@pytest.fixture()
def tiles(tmp_path):
    a = _tif(tmp_path / "a.tif", np.full((10, 20), 2.0, np.float32), nodata=-9999.0)
    b = _tif(
        tmp_path / "b.tif",
        np.full((10, 20), 6.0, np.float32),
        x0=X0 + 100,
        nodata=-9999.0,
    )  # overlaps a by 10 columns
    return a, b


@pytest.mark.parametrize(
    "method,overlap",
    [("first", 2), ("last", 6), ("min", 2), ("max", 6), ("mean", 4), ("sum", 8)],
)
def test_methods(tiles, tmp_path, method, overlap):
    r = mosaic_rasters(tiles, tmp_path / "m.tif", method)
    m, prof, tr = _read(tmp_path / "m.tif")
    assert m.shape == (10, 30) and tr.c == X0
    assert m[0, 15] == overlap and m[0, 5] == 2 and m[0, 25] == 6
    if method != "mean":
        assert prof["nodata"] == -9999.0  # declared nodata kept
    assert r.metadata["reprojected_inputs"] == []


def test_another_crs_is_reprojected_not_misplaced(tmp_path):
    from pyproj import Transformer

    a = _tif(tmp_path / "a.tif", np.full((50, 50), 1, np.uint8), nodata=0)
    lon, lat = Transformer.from_crs(32630, 4326, always_xy=True).transform(
        X0 + 750, Y0 - 250
    )
    b = _tif(
        tmp_path / "b.tif",
        np.full((10, 10), 7, np.uint8),
        x0=lon,
        y0=lat,
        res=0.001,
        crs="EPSG:4326",
        nodata=0,
    )  # ~85 x 111 m per pixel, east of a
    r = mosaic_rasters([a, b], tmp_path / "m.tif")
    m, prof, tr = _read(tmp_path / "m.tif")
    assert prof["crs"].to_epsg() == 32630 and r.metadata["reprojected_inputs"] == [
        str(b)
    ]
    col, row = ~tr * (X0 + 1000, Y0 - 700)  # inside b's footprint
    assert m[int(row), int(col)] == 7
    assert (m[:50, :50] == 1).all()
    with pytest.raises(ValueError, match="strict"):
        mosaic_rasters([a, b], tmp_path / "x.tif", align="strict")


def test_db_inputs_combine_in_power(tmp_path):
    a = _tif(tmp_path / "a.tif", np.full((5, 5), -10.0, np.float32), units="dB")
    b = _tif(tmp_path / "b.tif", np.full((5, 5), -20.0, np.float32), units="dB")
    r = mosaic_rasters([a, b], tmp_path / "m.tif", "mean")
    m, _, _ = _read(tmp_path / "m.tif")
    np.testing.assert_allclose(
        m, 10 * np.log10((0.1 + 0.01) / 2), atol=1e-5
    )  # -12.59, not -15
    assert r.metadata["domain"] == "linear power"
    with rasterio.open(tmp_path / "m.tif") as s:
        assert s.tags()["UNITS"] == "dB"
    lin = _tif(
        tmp_path / "l.tif", np.full((5, 5), 0.1, np.float32), units="linear power"
    )
    with pytest.raises(ValueError, match="different scales"):
        mosaic_rasters([a, lin], tmp_path / "x.tif")


def test_zero_borders_do_not_overwrite_data(tmp_path):
    a = np.full((10, 20), 5, np.uint16)
    a[:, 15:] = 0  # GRD-like zero border, no nodata declared
    b = np.full((10, 20), 9, np.uint16)
    pa = _tif(tmp_path / "a.tif", a)
    pb = _tif(tmp_path / "b.tif", b, x0=X0 + 100)
    mosaic_rasters([pa, pb], tmp_path / "old.tif", "first")
    old, _, _ = _read(tmp_path / "old.tif")
    assert (old[:, 15:20] == 0).all()  # without src_nodata the zeros are data
    mosaic_rasters([pa, pb], tmp_path / "m.tif", "first", src_nodata=0)
    m, prof, _ = _read(tmp_path / "m.tif")
    assert (m[:, 15:20] == 9).all() and prof["nodata"] == 0


def test_arguments(tiles, tmp_path):
    cat = _tif(tmp_path / "c.tif", np.ones((5, 5), np.uint8))
    with pytest.raises(ValueError, match="categorical"):
        mosaic_rasters(
            [cat, cat], tmp_path / "x.tif", "mean", input_scale="categorical"
        )
    two = _tif(tmp_path / "two.tif", np.ones((2, 5, 5), np.float32))
    with pytest.raises(ValueError, match="band counts"):
        mosaic_rasters([tiles[0], two], tmp_path / "x.tif")
    with pytest.raises(ValueError, match="method"):
        mosaic_rasters(tiles, tmp_path / "x.tif", "median")


def test_client_and_cli(tiles, tmp_path):
    from click.testing import CliRunner

    from pygeofetch.cli.preprocess_commands import preprocess
    from pygeofetch.processing.preprocessor import Preprocessor

    r = Preprocessor().mosaic(list(tiles), str(tmp_path / "p.tif"), method="mean")
    assert r.success and _read(tmp_path / "p.tif")[0][0, 15] == 4
    res = CliRunner().invoke(
        preprocess,
        ["mosaic", *map(str, tiles), "-m", "mean", "-o", str(tmp_path / "c.tif")],
    )
    assert res.exit_code == 0, res.output
