"""
Orbit service for the GRD chain (AUDIT.md P2.1): get_orbit() with
precise -> restituted fallback, whole-scene coverage, newest-file choice,
validated downloads, and a cache reused without network access.
The network is replaced by fakes of the listing and download functions.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from pygeofetch.core import orbits

SCENE = "S1A_IW_GRDH_1SDV_20250721T004837_20250721T004904_060175_077A35_EF47"

EOF_XML = (
    b'<?xml version="1.0"?>\n<Earth_Explorer_File><Data_Block><List_of_OSVs>'
    b"<OSV><UTC>UTC=2025-07-21T00:48:00</UTC></OSV></List_of_OSVs>"
    b"</Data_Block></Earth_Explorer_File>\n"
)

POE = "S1A_OPER_AUX_POEORB_OPOD_20250809T070644_V20250719T225942_20250721T005942.EOF"
RES_OLD = (
    "S1A_OPER_AUX_RESORB_OPOD_20250721T020000_V20250720T234000_20250721T030000.EOF"
)
RES_NEW = (
    "S1A_OPER_AUX_RESORB_OPOD_20250721T040000_V20250720T234500_20250721T031500.EOF"
)
# covers the scene start (00:48:37) but ends before its stop (00:49:04)
RES_SHORT = (
    "S1A_OPER_AUX_RESORB_OPOD_20250721T050000_V20250720T220000_20250721T004900.EOF"
)


def _listing(*names):
    return "\n".join(f'<a href="{n}.zip">{n}.zip</a>' for n in names)


@pytest.fixture
def net(monkeypatch):
    """Fake ESA: listings per orbit type, downloads write EOF_XML (or `body`)."""
    state = SimpleNamespace(poe=[], res=[], body=EOF_XML, listings=[], downloads=[])
    orbits.clear_orbit_listing_cache()

    def fake_listing(url, timeout):
        state.listings.append(url)
        return _listing(*(state.poe if "/POEORB/" in url else state.res))

    def fake_download(url, output_path, timeout=60):
        state.downloads.append(url)
        Path(output_path).write_bytes(state.body)

    monkeypatch.setattr(orbits, "_get_listing", fake_listing)
    monkeypatch.setattr(orbits, "_download_file", fake_download)
    return state


def test_auto_prefers_precise(tmp_path, net):
    net.poe, net.res = [POE], [RES_NEW]
    orb = orbits.get_orbit(SCENE, cache_dir=tmp_path)
    assert orb.kind == "precise" and orb.path.name == POE
    assert orb.id == POE[:-4] and orb.satellite == "S1A"
    assert all("/POEORB/" in u for u in net.listings)


def test_auto_falls_back_to_restituted(tmp_path, net):
    net.poe, net.res = [], [RES_OLD]
    orb = orbits.get_orbit(SCENE, cache_dir=tmp_path)
    assert orb.kind == "restituted" and orb.path.name == RES_OLD


def test_precise_only_raises_when_missing(tmp_path, net):
    net.res = [RES_OLD]
    with pytest.raises(orbits.OrbitNotFoundError, match="precise"):
        orbits.get_orbit(SCENE, kind="precise", cache_dir=tmp_path)


def test_file_must_cover_the_scene_stop_time(tmp_path, net):
    net.res = [RES_SHORT]
    with pytest.raises(orbits.OrbitNotFoundError):
        orbits.get_orbit(SCENE, kind="restituted", cache_dir=tmp_path)
    net.res = [RES_SHORT, RES_OLD]
    orbits.clear_orbit_listing_cache()
    assert (
        orbits.get_orbit(SCENE, kind="restituted", cache_dir=tmp_path).path.name
        == RES_OLD
    )


def test_newest_covering_file_is_chosen(tmp_path, net):
    net.res = [RES_OLD, RES_NEW]
    orb = orbits.get_orbit(SCENE, kind="restituted", cache_dir=tmp_path)
    assert orb.path.name == RES_NEW


def test_cache_is_reused_without_network(tmp_path, net):
    net.poe = [POE]
    first = orbits.get_orbit(SCENE, cache_dir=tmp_path)
    net.listings.clear()
    net.downloads.clear()
    second = orbits.get_orbit(SCENE, cache_dir=tmp_path)
    assert second == first
    assert net.listings == [] and net.downloads == []


def test_default_cache_dir_from_environment(tmp_path, net, monkeypatch):
    monkeypatch.setenv("PYGEOFETCH_ORBIT_DIR", str(tmp_path / "orb"))
    net.poe = [POE]
    orb = orbits.get_orbit(SCENE)
    assert orb.path.parent == tmp_path / "orb"
    assert orbits.default_orbit_dir() == tmp_path / "orb"


def test_error_page_is_not_cached(tmp_path, net):
    net.poe, net.body = [POE], b"<html>503 Service Unavailable</html>"
    with pytest.raises(orbits.OrbitNotFoundError):
        orbits.get_orbit(SCENE, kind="precise", cache_dir=tmp_path)
    assert not (tmp_path / POE).exists()
    # fetch_orbit_file (old interface) likewise returns None, not the page
    assert orbits.fetch_orbit_file(SCENE, str(tmp_path), "precise") is None


def test_corrupt_cached_file_is_reported(tmp_path, net):
    (tmp_path / POE).write_text("<EOF>truncated")
    with pytest.raises(orbits.OrbitNotFoundError, match="not an EOF orbit file"):
        orbits.get_orbit(SCENE, kind="precise", cache_dir=tmp_path)


@pytest.mark.parametrize(
    "product",
    [
        SCENE,
        Path("/data") / f"{SCENE}.zip",
        SimpleNamespace(properties={"name": SCENE + ".SAFE"}),
    ],
)
def test_product_forms(tmp_path, net, product):
    net.poe = [POE]
    assert orbits.get_orbit(product, cache_dir=tmp_path).path.name == POE


def test_bad_arguments(tmp_path):
    with pytest.raises(ValueError, match="kind"):
        orbits.get_orbit(SCENE, kind="best", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="acquisition time"):
        orbits.get_orbit("3f2c9a1e-uuid", cache_dir=tmp_path)
    with pytest.raises(ValueError, match="orbit_type"):
        orbits.fetch_orbit_file(SCENE, str(tmp_path), "best")


def test_fetch_orbit_file_auto(tmp_path, net):
    net.poe, net.res = [], [RES_OLD]
    path = orbits.fetch_orbit_file(SCENE, str(tmp_path), "auto")
    assert Path(path).name == RES_OLD


def test_as_provenance(tmp_path, net):
    net.poe = [POE]
    prov = orbits.get_orbit(SCENE, cache_dir=tmp_path).as_provenance()
    assert prov == {
        "orbit_id": POE[:-4],
        "orbit_kind": "precise",
        "orbit_validity": ["2025-07-19T22:59:42", "2025-07-21T00:59:42"],
    }


def test_stop_time_parsing():
    assert orbits._parse_acquisition_stop(SCENE) == datetime(2025, 7, 21, 0, 49, 4)
    assert orbits._parse_acquisition_stop("S1A_20250721T004837") is None
    # second token far away (not a stop time) is ignored
    assert (
        orbits._parse_acquisition_stop("S1A_IW_GRDH_20250721T004837_20250722T004904")
        is None
    )


def test_client_sar_and_insar_shim(tmp_path, net):
    from pygeofetch.insar import orbits as insar_orbits
    from pygeofetch.processing.sar import SARProcessor

    assert insar_orbits.fetch_orbit_file is orbits.fetch_orbit_file
    net.poe = [POE]
    assert SARProcessor().get_orbit(SCENE, cache_dir=tmp_path).kind == "precise"


def test_cli_orbit(tmp_path, net):
    from click.testing import CliRunner

    from pygeofetch.cli.sar_commands import sar

    net.res = [RES_OLD]
    res = CliRunner().invoke(sar, ["orbit", SCENE, "--cache-dir", str(tmp_path)])
    assert res.exit_code == 0, res.output
    assert res.output.startswith("restituted: ") and RES_OLD in res.output
    net.res = []
    orbits.clear_orbit_listing_cache()
    res = CliRunner().invoke(
        sar,
        ["orbit", SCENE.replace("0721", "0921"), "--cache-dir", str(tmp_path / "x")],
    )
    assert res.exit_code != 0 and "No precise or restituted orbit" in res.output


# ── month-boundary lookup: ESA files an orbit under the month its window starts

SCENE_FEB1 = "S1A_IW_SLC__1SDV_20230201T051322_20230201T051349_047040_05A4C3_1A2B"
POE_FEB1 = (
    "S1A_OPER_AUX_POEORB_OPOD_20230221T080810_V20230131T225942_20230202T005942.EOF"
)
POE_FEB2 = (
    "S1A_OPER_AUX_POEORB_OPOD_20230222T080750_V20230201T225942_20230203T005942.EOF"
)


@pytest.fixture
def net_by_month(monkeypatch):
    """Fake ESA whose listings depend on the month folder in the URL."""
    state = SimpleNamespace(folders={}, listings=[], downloads=[])
    orbits.clear_orbit_listing_cache()

    def fake_listing(url, timeout):
        state.listings.append(url)
        for folder, names in state.folders.items():
            if url.endswith(folder):
                return _listing(*names)
        return _listing()

    def fake_download(url, output_path, timeout=60):
        state.downloads.append(url)
        Path(output_path).write_bytes(EOF_XML)

    monkeypatch.setattr(orbits, "_get_listing", fake_listing)
    monkeypatch.setattr(orbits, "_download_file", fake_download)
    return state


def test_first_of_month_scene_found_in_previous_month_folder(tmp_path, net_by_month):
    # the covering POEORB starts 2023-01-31T22:59:42, so ESA files it in 2023/01
    net_by_month.folders = {"/S1A/2023/01/": [POE_FEB1], "/S1A/2023/02/": [POE_FEB2]}
    orb = orbits.get_orbit(SCENE_FEB1, kind="precise", cache_dir=tmp_path)
    assert orb.path.name == POE_FEB1
    assert net_by_month.listings == [
        f"{orbits.POEORB_BASE_URL}/S1A/2023/02/",
        f"{orbits.POEORB_BASE_URL}/S1A/2023/01/",
    ]
    assert net_by_month.downloads == [
        f"{orbits.POEORB_BASE_URL}/S1A/2023/01/{POE_FEB1}.zip"
    ]


def test_previous_month_searched_even_if_own_month_folder_missing(
    tmp_path, net_by_month, monkeypatch
):
    import requests

    def listing(url, timeout):
        net_by_month.listings.append(url)
        if url.endswith("/2023/02/"):
            raise requests.exceptions.HTTPError("404")
        return _listing(POE_FEB1)

    monkeypatch.setattr(orbits, "_get_listing", listing)
    orb = orbits.get_orbit(SCENE_FEB1, kind="precise", cache_dir=tmp_path)
    assert orb.path.name == POE_FEB1


def test_mid_month_scene_searches_only_its_own_month(tmp_path, net):
    net.poe = [POE]
    orbits.get_orbit(SCENE, kind="precise", cache_dir=tmp_path)
    assert net.listings == [f"{orbits.POEORB_BASE_URL}/S1A/2025/07/"]


@pytest.mark.parametrize(
    "acq, expected",
    [
        ("20230201T051322", ["2023/02", "2023/01"]),
        ("20230601T000500", ["2023/06", "2023/05"]),
        ("20230102T235959", ["2023/01", "2022/12"]),  # January -> December
        ("20230103T000000", ["2023/01"]),
        ("20230131T235959", ["2023/01"]),
    ],
)
def test_listing_urls(acq, expected):
    dt = datetime.strptime(acq, "%Y%m%dT%H%M%S")
    urls = orbits._listing_urls("B", "S1A", dt)
    assert urls == [f"B/S1A/{ym}/" for ym in expected]
