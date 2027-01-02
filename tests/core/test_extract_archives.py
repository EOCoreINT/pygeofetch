"""Tests for DownloadOptions.extract_archives and safe archive extraction."""

from __future__ import annotations

import http.server
import io
import tarfile
import threading
import zipfile

import pytest
import requests

from pygeofetch.core.downloader import AdaptiveDownloader
from pygeofetch.models import DownloadOptions
from pygeofetch.models.satellite_data import SatelliteData
from pygeofetch.providers.aws_earth import AWSEarthProvider
from pygeofetch.utils.file_utils import safe_extract


def _make_zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _make_tar(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


@pytest.fixture
def archive_server():
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = self.server.body
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    srv.body = b""
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _download_archive(server, folder, filename: str, payload: bytes, **options):
    server.body = payload
    provider = AWSEarthProvider()
    provider.require_auth = provider._authenticate_from_stored_credentials = (
        lambda: None
    )
    provider.http_session = requests.Session
    downloader = object.__new__(AdaptiveDownloader)
    downloader._get_provider = lambda _: provider
    downloader._backoff = lambda *a: 0.0
    data = SatelliteData(
        id="S1",
        provider=provider.PROVIDER_ID,
        satellite="S1A",
        assets={
            "data": {
                "key": "data",
                "href": f"http://127.0.0.1:{server.server_port}/{filename}",
                "roles": ["data"],
            }
        },
    )
    return downloader.download(
        data, folder, DownloadOptions(retry_attempts=0, **options)
    )


def test_extract_archives_defaults_to_false():
    assert DownloadOptions().extract_archives is False


@pytest.mark.parametrize(
    ("filename", "builder"),
    [
        ("scene.zip", _make_zip),
        ("scene.tar", _make_tar),
    ],
)
def test_extract_archives_false_keeps_archive_unextracted(
    archive_server, tmp_path, filename, builder
):
    payload = builder({"sub/band.txt": b"band-data"})
    result = _download_archive(
        archive_server,
        tmp_path,
        filename,
        payload,
        extract_archives=False,
    )
    assert result.success
    assert result.output_path is not None
    assert result.output_path.name == f"S1_{filename}"
    assert result.output_path.exists()
    assert not (result.output_path.parent / "sub" / "band.txt").exists()


@pytest.mark.parametrize(
    ("filename", "builder"),
    [
        ("scene.zip", _make_zip),
        ("scene.tar", _make_tar),
    ],
)
def test_extract_archives_true_extracts_and_keeps_archive(
    archive_server, tmp_path, filename, builder
):
    payload = builder({"sub/band.txt": b"band-data", "meta.json": b"{}"})
    result = _download_archive(
        archive_server,
        tmp_path,
        filename,
        payload,
        extract_archives=True,
    )
    assert result.success
    archive_file = tmp_path / f"S1_{filename}"
    assert archive_file.exists()

    extracted_band = tmp_path / "sub" / "band.txt"
    extracted_meta = tmp_path / "meta.json"
    assert extracted_band.read_bytes() == b"band-data"
    assert extracted_meta.read_bytes() == b"{}"
    assert set(result.output_paths) == {extracted_band, extracted_meta}
    assert result.output_path in {extracted_band, extracted_meta}


@pytest.mark.parametrize(
    ("filename", "builder"),
    [
        ("evil.zip", _make_zip),
        ("evil.tar", _make_tar),
    ],
)
def test_extract_archives_refuses_path_traversal(
    archive_server, tmp_path, filename, builder
):
    dest = tmp_path / "dest"
    payload = builder({"../../outside.txt": b"nope"})
    result = _download_archive(
        archive_server,
        dest,
        filename,
        payload,
        extract_archives=True,
    )
    assert result.failed
    assert result.error is not None
    assert "traversal" in result.error.lower()
    assert not (tmp_path / "outside.txt").exists()
    assert not (dest / "outside.txt").exists()


def test_safe_extract_tar_refuses_escaping_symlink(tmp_path):
    tar_path = tmp_path / "link.tar"
    with tarfile.open(tar_path, "w") as tf:
        info = tarfile.TarInfo(name="escape")
        info.type = tarfile.SYMTYPE
        info.linkname = "../../outside.txt"
        tf.addfile(info)

    with pytest.raises(ValueError, match="traversal"):
        safe_extract(tar_path, tmp_path / "out")


def test_safe_extract_tar_refuses_a_chain_of_links(tmp_path):
    """Each link looks safe by its name, but together they lead outside."""
    tar_path = tmp_path / "chain.tar"
    with tarfile.open(tar_path, "w") as tf:
        for name in ("d", "d/e"):
            info = tarfile.TarInfo(name)
            info.type, info.mode = tarfile.DIRTYPE, 0o755
            tf.addfile(info)
        for name, target in (("d/e/s", "../.."), ("d/e/s/l", "..")):
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tf.addfile(info)
        info = tarfile.TarInfo("d/e/s/l/evil.txt")
        info.size = 4
        tf.addfile(info, io.BytesIO(b"evil"))

    with pytest.raises(ValueError):
        safe_extract(tar_path, tmp_path / "a" / "out")
    assert not (tmp_path / "a" / "evil.txt").exists()


@pytest.mark.parametrize("name", ["bad.zip", "bad.tar", "bad.tar.gz"])
def test_safe_extract_reports_a_damaged_archive(tmp_path, name):
    path = tmp_path / name
    path.write_bytes(b"this is not an archive")
    with pytest.raises(ValueError, match="Cannot extract"):
        safe_extract(path, tmp_path / "out")
