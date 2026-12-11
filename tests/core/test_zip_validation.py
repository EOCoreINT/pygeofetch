"""ZIP validation of downloaded files: corrupted deflate streams must be rejected (SoftwareX experiment E3b)."""

from __future__ import annotations

import random
import zipfile

import pytest

from pygeofetch.core.downloader import AdaptiveDownloader


def _zip(path, payload: bytes) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("data.bin", payload)


def _validate(path):
    return AdaptiveDownloader._validate_downloaded_file(
        object.__new__(AdaptiveDownloader), path
    )


@pytest.fixture
def payload() -> bytes:
    rng = random.Random(
        1
    )  # text-like, so the whole member is Huffman-coded (no stored blocks)
    words = [
        b"alpha",
        b"beta",
        b"gamma",
        b"delta",
        b"sar",
        b"insar",
        b"burst",
        b"orbit",
    ]
    return b" ".join(rng.choice(words) for _ in range(60_000))


def _corrupt(path, offset: int) -> None:
    raw = bytearray(path.read_bytes())
    start = 30 + len(
        "data.bin"
    )  # local file header + name: the compressed data begins here
    raw[start + offset : start + offset + 4096] = random.Random(offset).randbytes(
        4096
    )  # 4 kB, as in E3b
    path.write_bytes(bytes(raw))


def test_intact_zip_passes(tmp_path, payload):
    p = tmp_path / "ok.zip"
    _zip(p, payload)
    assert _validate(p) == (True, "")


def test_invalid_deflate_stream_is_rejected(tmp_path, payload):
    """The E3b defect: testzip() raises zlib.error on an invalid deflate stream, which used to mean 'trust the size'."""
    import zlib

    p = tmp_path / "bad.zip"
    _zip(p, payload)
    _corrupt(p, 100)
    with zipfile.ZipFile(p) as zf, pytest.raises(zlib.error):
        zf.testzip()  # the path this test is about
    ok, reason = _validate(p)
    assert not ok, "a corrupted archive was accepted"
    assert "zlib" in reason or "error" in reason


@pytest.mark.parametrize("offset", [1_000, 5_000, 20_000])
def test_crc_mismatch_is_rejected(tmp_path, payload, offset):
    p = tmp_path / "bad.zip"
    _zip(p, payload)
    _corrupt(p, offset)
    ok, reason = _validate(p)
    assert not ok, "a corrupted archive was accepted"
    assert "corrupt" in reason.lower() or "invalid" in reason.lower()


def test_truncated_zip_is_rejected(tmp_path, payload):
    p = tmp_path / "trunc.zip"
    _zip(p, payload)
    p.write_bytes(p.read_bytes()[:-5000])
    assert _validate(p)[0] is False
