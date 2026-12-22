"""
Read and copy single members out of a ZIP archive on a web server, with HTTP range requests.

Large SAR products are shipped as one ZIP (an ALOS-2 ScanSAR L1.1 granule at ASF is about 60 GB, while one
polarisation of one or two sub-swaths is a few GB). When the server answers range requests, the ZIP's table of
contents and then only the chosen members can be read, without downloading the rest::

    from pygeofetch.providers.alaska_satellite_facility import earthdata_session
    from pygeofetch.utils.remote_zip import list_remote_zip, fetch_remote_zip_members

    session = earthdata_session()                     # the Earthdata login stored for pygeofetch
    members = list_remote_zip(url, session)           # names and sizes, a few kB read
    fetch_remote_zip_members(url, "scenes/2023-07-12", lambda n: n.endswith((".xml", "-F2")), session)

Members are written to ``<name>.part`` and renamed when complete; their CRC is checked as they are read. A
member whose file already exists with the right size is skipped, so an interrupted copy resumes member by member.
Members with absolute paths, ``..`` or symbolic links are refused. The signed address a server redirects to (ASF
sends clients through Earthdata login to S3) is resolved once and reused; when it expires it is resolved again.

``session`` is any ``requests.Session``-like object (default: a plain ``requests.Session``).
"""

from __future__ import annotations

import logging
import os
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional, Union

logger = logging.getLogger("pygeofetch.utils.remote_zip")

PathLike = Union[str, Path]

__all__ = [
    "RemoteFile",
    "RemoteMember",
    "FetchReport",
    "list_remote_zip",
    "fetch_remote_zip_members",
]


class RemoteFile:
    """A read-only, seekable file over HTTP range requests (enough of the file protocol for ``zipfile``).

    Each cache miss fetches at least ``chunk_size`` bytes. The final address after redirects is used for every
    later request; on 401/403/404 from it (an expired signed URL) the original address is resolved again once.
    """

    def __init__(
        self,
        url: str,
        session: Any = None,
        chunk_size: int = 1 << 20,
        timeout: float = 120.0,
    ):
        if session is None:
            import requests

            session = requests.Session()
        self.url, self._session, self._chunk, self._timeout = (
            url,
            session,
            int(chunk_size),
            timeout,
        )
        self._resolved: Optional[str] = None
        self._pos, self._buf_start, self._buf = 0, 0, b""
        self.size = self._probe()

    def _probe(self) -> int:
        r = self._session.get(
            self.url,
            headers={"Range": "bytes=0-0"},
            timeout=self._timeout,
            allow_redirects=True,
            stream=True,
        )
        try:
            if r.status_code != 206:
                raise OSError(
                    f"{_short(self.url)}: the server does not answer range requests "
                    f"(HTTP {r.status_code} to 'Range: bytes=0-0'); download the whole file instead"
                )
            total = (r.headers.get("Content-Range") or "").rpartition("/")[2]
            if not total.isdigit():
                raise OSError(
                    f"{_short(self.url)}: no total size in the Content-Range header"
                )
            self._resolved = r.url
            return int(total)
        finally:
            r.close()

    def _get(self, start: int, end: int) -> bytes:
        for attempt in (0, 1):
            r = self._session.get(
                self._resolved or self.url,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=self._timeout,
                allow_redirects=True,
            )
            if r.status_code == 206:
                if len(r.content) != end - start + 1:
                    raise OSError(
                        f"{_short(self.url)}: asked for {end - start + 1} bytes at {start}, got {len(r.content)}"
                    )
                return r.content
            if attempt == 0 and r.status_code in (401, 403, 404):
                self._probe()  # the signed address expired: resolve it again
                continue
            raise OSError(
                f"{_short(self.url)}: HTTP {r.status_code} for bytes {start}-{end}"
            )
        raise OSError("unreachable")  # pragma: no cover

    # file protocol -------------------------------------------------------------------------------------------------
    def read(self, n: int = -1) -> bytes:
        if n is None or n < 0:
            n = self.size - self._pos
        n = min(n, max(0, self.size - self._pos))
        if n == 0:
            return b""
        end_buf = self._buf_start + len(self._buf)
        if not (self._buf_start <= self._pos and self._pos + n <= end_buf):
            if self._buf_start <= self._pos < end_buf:
                # the read starts inside the buffer: keep that part and fetch only what follows it, so a
                # sequential reader never downloads a byte twice
                kept = self._buf[self._pos - self._buf_start :]
                more = self._get(
                    end_buf,
                    min(self.size, end_buf + max(n - len(kept), self._chunk)) - 1,
                )
                self._buf, self._buf_start = kept + more, self._pos
            else:
                length = max(n, self._chunk)
                self._buf = self._get(self._pos, min(self.size, self._pos + length) - 1)
                self._buf_start = self._pos
        k = self._pos - self._buf_start
        data = self._buf[k : k + n]
        self._pos += len(data)
        return data

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self._pos, 2: self.size}.get(whence)
        if base is None:
            raise ValueError(f"invalid whence {whence!r}")
        self._pos = max(0, base + offset)
        return self._pos

    def tell(self) -> int:
        return self._pos

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def writable(self) -> bool:
        return False

    def close(self) -> None:
        self._buf = b""

    def __enter__(self) -> "RemoteFile":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _short(url: str) -> str:
    return url.split("?", 1)[0]


@dataclass(frozen=True)
class RemoteMember:
    name: str
    size: int
    compressed_size: int


@dataclass
class FetchReport:
    """What :func:`fetch_remote_zip_members` did: paths written, paths already complete, bytes downloaded."""

    fetched: List[Path] = field(default_factory=list)
    skipped: List[Path] = field(default_factory=list)
    bytes_fetched: int = 0

    @property
    def paths(self) -> List[Path]:
        return sorted(self.fetched + self.skipped)


def _is_link(info: zipfile.ZipInfo) -> bool:
    return (info.external_attr >> 16) & 0o170000 == 0o120000


def _safe_target(dest: Path, info: zipfile.ZipInfo) -> Path:
    name = info.filename
    target = (dest / name).resolve()
    if (
        _is_link(info)
        or os.path.isabs(name)
        or ".." in Path(name).parts
        or not str(target).startswith(str(dest) + os.sep)
    ):
        raise ValueError(
            f"refusing ZIP member {name!r} (absolute path, '..' or a link)"
        )
    return target


def list_remote_zip(url: str, session: Any = None) -> List[RemoteMember]:
    """Names and sizes of the files in a remote ZIP (reads only its table of contents)."""
    with RemoteFile(url, session, chunk_size=256 << 10) as f, zipfile.ZipFile(f) as z:
        return [
            RemoteMember(i.filename, i.file_size, i.compress_size)
            for i in z.infolist()
            if not i.is_dir()
        ]


def fetch_remote_zip_members(
    url: str,
    dest: PathLike,
    select: Callable[[str], bool],
    session: Any = None,
    max_bytes: Optional[int] = None,
    chunk_size: int = 16 << 20,
) -> FetchReport:
    """Copy the members of a remote ZIP for which ``select(name)`` is true into ``dest`` (keeping their paths).

    Args:
        url: the ZIP's address (redirects are followed).
        dest: folder the members are written under.
        select: ``name -> bool`` on the member's path inside the ZIP.
        session: ``requests``-like session carrying the login (e.g. ``earthdata_session()``).
        max_bytes: refuse to start when the selected members not yet on disk exceed this size.
        chunk_size: bytes per range request while copying.

    Raises:
        ValueError: a selected member has an unsafe path, or the size limit would be exceeded.
        OSError: the server does not answer range requests, or a transfer was cut.
    """
    dest = Path(dest).resolve()
    report = FetchReport()
    with RemoteFile(url, session, chunk_size=chunk_size) as f, zipfile.ZipFile(f) as z:
        chosen = [i for i in z.infolist() if not i.is_dir() and select(i.filename)]
        targets = [(i, _safe_target(dest, i)) for i in chosen]
        todo = [
            (i, t)
            for i, t in targets
            if not (t.is_file() and t.stat().st_size == i.file_size)
        ]
        report.skipped = [t for i, t in targets if (i, t) not in todo]
        need = sum(i.compress_size for i, _ in todo)
        if max_bytes is not None and need > max_bytes:
            raise ValueError(
                f"{need / 1e9:.1f} GB to fetch from {_short(url)} exceeds the limit of {max_bytes / 1e9:.1f} GB"
            )
        for info, target in todo:
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            with (
                z.open(info) as src,
                open(part, "wb") as out,
            ):  # ZipExtFile checks the CRC at the end
                shutil.copyfileobj(src, out, chunk_size)
            if part.stat().st_size != info.file_size:
                raise OSError(
                    f"{info.filename}: wrote {part.stat().st_size} of {info.file_size} bytes"
                )
            part.replace(target)
            report.fetched.append(target)
            report.bytes_fetched += info.compress_size
            logger.info("fetched %s (%.1f MB)", info.filename, info.file_size / 1e6)
    return report
