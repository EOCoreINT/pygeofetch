"""A corrupt file is fetched again, with real provider classes and a local server."""

from __future__ import annotations

import http.server
import io
import os
import threading
import zipfile

import pytest
import requests

from pygeofetch.core.downloader import AdaptiveDownloader
from pygeofetch.models import DownloadOptions
from pygeofetch.models.satellite_data import SatelliteData
from pygeofetch.providers.alaska_satellite_facility import (
    AlaskaSatelliteFacilityProvider,
)
from pygeofetch.providers.aws_earth import AWSEarthProvider


def _zip() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("a", bytes(range(256)) * 400)
    return buffer.getvalue()


GOOD = _zip()
BAD = GOOD[:60] + b"\0" * 140 + GOOD[200:]


@pytest.fixture
def server():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            srv = self.server
            body = srv.bodies[min(srv.hits, len(srv.bodies) - 1)]
            srv.hits += 1
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    srv.hits, srv.bodies = 0, [GOOD]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _download(provider, server, folder, **options):
    # the server is local: never look for a saved login
    provider.require_auth = provider._authenticate_from_stored_credentials = (
        lambda: None
    )
    provider.http_session = requests.Session
    d = object.__new__(AdaptiveDownloader)
    d._get_provider = lambda _: provider
    d._backoff = lambda *a: 0.0
    data = SatelliteData(
        id="S1",
        provider=provider.PROVIDER_ID,
        satellite="S1A",
        assets={
            "data": {
                "key": "data",
                "href": f"http://127.0.0.1:{server.server_port}/S1.zip",
                "roles": ["data"],
            }
        },
    )
    return d.download(data, folder, DownloadOptions(retry_attempts=2, **options))


providers = pytest.mark.parametrize(
    "provider", [AlaskaSatelliteFacilityProvider, AWSEarthProvider]
)


@providers
def test_corrupt_zip_is_fetched_again(provider, server, tmp_path):
    server.bodies = [BAD, GOOD]
    r = _download(provider(), server, tmp_path)
    assert r.success and server.hits == 2
    assert r.output_path.read_bytes() == GOOD
    assert not list(tmp_path.rglob("*.corrupt"))


@providers
def test_always_corrupt_fails_after_real_attempts(provider, server, tmp_path):
    server.bodies = [BAD]
    r = _download(provider(), server, tmp_path)
    assert r.failed and server.hits == 3
    assert r.output_paths == [] and not list(tmp_path.rglob("*.zip"))


def test_corrupt_file_from_an_earlier_run_is_kept_aside(server, tmp_path):
    old = tmp_path / "S1.zip"
    old.write_bytes(BAD)
    os.utime(old, (1_000_000_000, 1_000_000_000))
    r = _download(AlaskaSatelliteFacilityProvider(), server, tmp_path)
    assert r.success and server.hits == 1 and old.read_bytes() == GOOD
    assert (tmp_path / "S1.zip.corrupt").read_bytes() == BAD


@pytest.mark.parametrize(
    "name, provider, size, discard",
    [
        ("a.zip", "aws_earth", None, True),
        ("a.tif", "aws_earth", 1000, True),
        ("a.h5", "aws_earth", None, False),
        ("a.HDF", "nasa_earthdata", None, False),
        ("a.zip", "copernicus", 1000, False),  # partial: resumed
        ("a.zip", "copernicus", 10, True),  # complete but corrupt
        ("a.zip", "copernicus", None, True),
    ],
)
def test_which_files_are_discarded(tmp_path, name, provider, size, discard):
    path = tmp_path / name
    path.write_bytes(b"0123456789")
    asset = {"key": "d", "href": "https://x.test/d", "size_bytes": size}
    data = SatelliteData(id="1", provider=provider, satellite="X", assets={"d": asset})
    assert AdaptiveDownloader._should_discard(path, data) is discard
