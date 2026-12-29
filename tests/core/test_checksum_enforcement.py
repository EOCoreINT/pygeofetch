"""verify_checksum=True: a mismatch is retried and then fails; a missing checksum is not reported as verified (#61)."""

from __future__ import annotations

import hashlib
import os

import pytest

from pygeofetch.core.downloader import AdaptiveDownloader
from pygeofetch.models import DownloadOptions
from pygeofetch.models.download_task import DownloadResult, DownloadStatus
from pygeofetch.models.satellite_data import SatelliteData
from pygeofetch.providers.alaska_satellite_facility import (
    AlaskaSatelliteFacilityProvider,
)
from pygeofetch.providers.copernicus import CopernicusProvider

GOOD = b"good bytes " * 400
BAD = b"evil bytes " * 400
MD5 = hashlib.md5(GOOD).hexdigest()


class FakeProvider:
    """Writes the given payloads in turn and, like the real providers, reuses a file that already exists."""

    def __init__(self, *payloads):
        self.payloads, self.writes = list(payloads), 0

    def download(self, data, destination, options):
        out = destination / "scene.dat"
        if not out.exists():
            out.write_bytes(self.payloads[min(self.writes, len(self.payloads) - 1)])
            self.writes += 1
        return DownloadResult(
            status=DownloadStatus.COMPLETED,
            data_id=data.id,
            provider="fake",
            output_path=out,
            output_paths=[out],
            bytes_downloaded=out.stat().st_size,
        )


def _scene(**checksum):
    asset = {"key": "data", "href": "https://x.test/a/scene.dat", "roles": ["data"]}
    return SatelliteData(
        id="S1", provider="fake", satellite="X", assets={"data": {**asset, **checksum}}
    )


@pytest.fixture
def run(tmp_path, monkeypatch):
    def _run(provider, data, **options):
        d = object.__new__(AdaptiveDownloader)
        monkeypatch.setattr(d, "_get_provider", lambda _: provider, raising=False)
        monkeypatch.setattr(
            d, "_validate_downloaded_file", lambda p: (True, ""), raising=False
        )
        monkeypatch.setattr(d, "_backoff", lambda *a: 0.0, raising=False)
        kw = {"verify_checksum": True, "retry_attempts": 2, "resume": False}
        return d.download(data, tmp_path, DownloadOptions(**{**kw, **options}))

    return _run


@pytest.mark.parametrize(
    "checksum",
    [
        {"checksum_md5": MD5.upper()},
        {"checksum_sha256": hashlib.sha256(GOOD).hexdigest()},
    ],
)
def test_match_is_verified(run, checksum):
    p = FakeProvider(GOOD)
    r = run(p, _scene(**checksum))
    assert r.success and r.checksum_verified is True and p.writes == 1


def test_mismatch_is_downloaded_again(run):
    p = FakeProvider(BAD, GOOD)
    r = run(p, _scene(checksum_md5=MD5))
    assert r.success and r.checksum_verified is True and p.writes == 2
    assert r.output_path.read_bytes() == GOOD


def test_repeated_mismatch_fails_and_leaves_no_bad_file(run, tmp_path):
    p = FakeProvider(BAD)
    r = run(p, _scene(checksum_md5=MD5))
    assert r.failed and r.error_type == "checksum" and "MD5 mismatch" in r.error
    assert p.writes == 3 and r.checksum_verified is False
    assert r.output_path is None and r.output_paths == []
    assert not (tmp_path / "scene.dat").exists()


def test_no_checksum_is_not_reported_as_verified(run):
    r = run(FakeProvider(GOOD), _scene())
    assert r.success and r.checksum_verified is None


def test_not_requested_is_not_checked(run):
    r = run(FakeProvider(BAD), _scene(checksum_md5=MD5), verify_checksum=False)
    assert r.success and r.checksum_verified is None


@pytest.mark.parametrize("content, verified", [(GOOD, True), (BAD, False)])
def test_resume_checks_the_file_already_there(
    run, tmp_path, monkeypatch, content, verified
):
    old = tmp_path / "scene.dat"
    old.write_bytes(content)
    os.utime(old, (1_000_000_000, 1_000_000_000))
    monkeypatch.setattr(
        AdaptiveDownloader, "_find_existing_download", lambda self, d, dest: old
    )
    p = FakeProvider(GOOD)
    r = run(p, _scene(checksum_md5=MD5), resume=True)
    assert r.success and r.checksum_verified is True
    assert r.from_cache is verified and p.writes == (0 if verified else 1)
    # a file that was there before the call is set aside, never deleted
    aside = tmp_path / "scene.dat.corrupt"
    assert aside.exists() is not verified
    if not verified:
        assert aside.read_bytes() == BAD


def test_copernicus_zip_is_matched_by_product_name(tmp_path):
    name = "S1A_X.SAFE"
    data = SatelliteData(
        id="uuid",
        provider="copernicus",
        satellite="S1A",
        properties={"name": name},
        assets={
            "download": {
                "key": "download",
                "href": "https://x.test/Products(uuid)/$value",
                "checksum_md5": MD5,
            }
        },
    )
    expected = AdaptiveDownloader._expected_checksum
    assert expected(tmp_path / f"{name}.zip", data) == ("md5", MD5)
    assert expected(tmp_path / "B04.jp2", data) is None


@pytest.mark.parametrize("md5sum, kept", [(MD5, MD5), (None, None), (["x"], None)])
def test_asf_passes_its_md5_on(md5sum, kept):
    item = {
        "properties": {
            "sceneName": "S1A_X",
            "url": "https://x.test/S1A_X.zip",
            "startTime": "2023-09-19T16:24:12Z",
            "md5sum": md5sum,
        }
    }
    data = AlaskaSatelliteFacilityProvider()._parse_item(item)
    assert data.assets["data"].checksum_md5 == kept


def test_copernicus_passes_its_md5_on():
    product = {
        "Id": "uuid",
        "Name": "S1A_IW_GRDH_1SDV_20230919T162412_20230919T162437_050399_061199_0F25.SAFE",
        "ContentDate": {"Start": "2023-09-19T16:24:12.000Z"},
        "Checksum": [
            {"Algorithm": "BLAKE3", "Value": "b"},
            {"Algorithm": "MD5", "Value": MD5},
        ],
    }
    data = CopernicusProvider()._product_to_satellite_data(product)
    assert data.assets["download"].checksum_md5 == MD5
