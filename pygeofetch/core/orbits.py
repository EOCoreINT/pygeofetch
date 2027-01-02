"""
Sentinel-1 precise orbit file management.

Orbit files are provided by ESA at:
  https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB/  (precise, 21-day delay)
  https://step.esa.int/auxdata/orbits/Sentinel-1/RESORB/  (restituted, ~3-hour delay)

File naming convention:
  S1A_OPER_AUX_POEORB_OPOD_<processing_time>_V<validity_start>_<validity_stop>.EOF

Typical usage::

    from pygeofetch.core.orbits import get_orbit

    orbit = get_orbit("S1A_IW_GRDH_1SDV_20250721T004837_20250721T004904_...")
    orbit.path, orbit.kind, orbit.id   # precise if published, else restituted

The older interface returns a path or None::

    from pygeofetch.core.orbits import fetch_orbit_file

    path = fetch_orbit_file(
        product_name="S1C_IW_SLC__1SDV_20260601T053000_20260601T053027_...",
        output_dir="./orbits/",
        orbit_type="precise",
    )
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

logger = logging.getLogger("pygeofetch.orbits")

# ── directory-listing cache ────────────────────────────────────────────────
# ESA serves one HTML directory listing per satellite and month.  A stack of
# 60 dates spread over a few years only needs a few dozen distinct listings,
# but the code used to download the same listing again for every single date.
# Listings are cached in memory for a short time and fetched once even when
# several threads ask for the same one at the same moment.
_LISTING_TTL_S = 900.0
_LISTING_CACHE: dict[str, tuple[float, str]] = {}
_LISTING_LOCKS: dict[str, threading.Lock] = {}
_LISTING_GUARD = threading.Lock()


def clear_orbit_listing_cache() -> None:
    """Forget all cached directory listings (mainly for tests)."""
    with _LISTING_GUARD:
        _LISTING_CACHE.clear()
        _LISTING_LOCKS.clear()


def _get_listing(url: str, timeout: int) -> str:
    """Return the HTML listing at *url*, using a short-lived in-memory cache."""
    with _LISTING_GUARD:
        hit = _LISTING_CACHE.get(url)
        if hit and time.monotonic() - hit[0] < _LISTING_TTL_S:
            return hit[1]
        lock = _LISTING_LOCKS.setdefault(url, threading.Lock())
    with lock:
        with _LISTING_GUARD:
            hit = _LISTING_CACHE.get(url)
            if hit and time.monotonic() - hit[0] < _LISTING_TTL_S:
                return hit[1]
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        text = resp.text
        with _LISTING_GUARD:
            _LISTING_CACHE[url] = (time.monotonic(), text)
        return text


POEORB_BASE_URL = "https://step.esa.int/auxdata/orbits/Sentinel-1/POEORB"
RESORB_BASE_URL = "https://step.esa.int/auxdata/orbits/Sentinel-1/RESORB"

# Mapping from short satellite name to ESA orbit directory prefix
_SAT_DIR = {
    "S1A": "S1A",
    "S1B": "S1B",
    "S1C": "S1C",
    "S1D": "S1D",
}


# A covering orbit file starts before the acquisition (POEORB: at 22:59:42 the
# day before, valid 26 h; RESORB: a few hours long) and ESA files it under the
# month in which its validity window STARTS.  A scene acquired within this
# margin of a month's start may therefore be in the previous month's folder.
_PREV_MONTH_MARGIN = timedelta(days=2)


def _listing_urls(base_url: str, sat_dir: str, acq_dt: datetime) -> list[str]:
    """ESA folders that may hold an orbit file covering *acq_dt*, in search order.

    The acquisition's own month first; also the previous month when the
    acquisition is close enough to the month start that a covering file
    could have been filed there (every scene on the 1st, for POEORB).
    """
    urls = [f"{base_url}/{sat_dir}/{acq_dt:%Y/%m}/"]
    month_start = acq_dt.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if acq_dt - month_start < _PREV_MONTH_MARGIN:
        prev = month_start - timedelta(days=1)
        urls.append(f"{base_url}/{sat_dir}/{prev:%Y/%m}/")
    return urls


def fetch_orbit_file(
    product_name: str,
    output_dir: str = "./orbits/",
    orbit_type: str = "precise",
    timeout: int = 60,
) -> str | None:
    """
    Download the orbit file for a Sentinel-1 SLC product.

    Args:
        product_name: Full Sentinel-1 product name or scene ID.
                      Must contain the acquisition datetime string
                      e.g. "S1C_IW_SLC__1SDV_20260601T053000_..."
        output_dir:   Directory to save the orbit file.
        orbit_type:   "auto" (precise if published, else restituted)
                      "precise" (POEORB, 21-day delay, recommended for InSAR)
                      "restituted" (RESORB, ~3-hour delay, for near-real-time)
        timeout:      HTTP request timeout in seconds.

    Returns:
        Absolute path to downloaded orbit file, or None if not found/unavailable.

    Example::

        path = fetch_orbit_file(
            product_name="S1C_IW_SLC__1SDV_20260601T053000...",
            output_dir="./orbits/",
            orbit_type="precise",
        )
        if path:
            print(f"Orbit file ready: {path}")
        else:
            print("Precise orbit not yet published — try orbit_type='restituted'")
    """
    if orbit_type == "auto":
        path = _fetch(product_name, output_dir, "precise", timeout, warn_recent=False)
        if path:
            return path
        return _fetch(product_name, output_dir, "restituted", timeout)
    if orbit_type not in ("precise", "restituted"):
        raise ValueError(
            f"orbit_type must be 'auto', 'precise' or 'restituted', got {orbit_type!r}"
        )
    return _fetch(product_name, output_dir, orbit_type, timeout)


def _fetch(
    product_name: str,
    output_dir: str | Path,
    orbit_type: str,
    timeout: int,
    warn_recent: bool = True,
) -> str | None:
    """fetch_orbit_file for one orbit type."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    acq_dt = _parse_acquisition_datetime(product_name)
    if acq_dt is None:
        logger.error(
            "Cannot parse acquisition datetime from: %s. Pass the SAFE product name "
            "(e.g. item.properties['name'], which starts with S1C_IW_SLC__...), not the "
            "provider's internal id (a UUID for Copernicus).",
            product_name,
        )
        return None
    acq_stop = _parse_acquisition_stop(product_name)

    sat = _parse_satellite(product_name)
    logger.debug(
        "Orbit lookup: satellite=%s, acq_dt=%s, type=%s", sat, acq_dt, orbit_type
    )

    # Check precise orbit availability window (published 21 days after acquisition)
    if orbit_type == "precise" and warn_recent:
        days_since = (_utcnow() - acq_dt).days
        if days_since < 21:
            logger.warning(
                "Precise orbit (POEORB) for %s typically published 21 days after "
                "acquisition. Only %d day(s) have passed — orbit may not be available yet. "
                "Consider orbit_type='restituted' for near-real-time processing.",
                sat,
                days_since,
            )

    # Check cache first
    cached = _find_cached_orbit(out_dir, sat, acq_dt, orbit_type, acq_stop)
    if cached:
        logger.debug("Using cached orbit file: %s", cached.name)
        return str(cached)

    base_url = POEORB_BASE_URL if orbit_type == "precise" else RESORB_BASE_URL
    listing_urls = _listing_urls(base_url, _SAT_DIR.get(sat, sat), acq_dt)
    listing_url = listing_urls[0]

    try:
        orbit_filename = None
        http_error: requests.exceptions.HTTPError | None = None
        for listing_url in listing_urls:
            logger.debug("Searching orbit files at: %s", listing_url)
            try:
                listing_html = _get_listing(listing_url, timeout)
            except requests.exceptions.HTTPError as exc:
                # e.g. this month's folder does not exist yet: the previous
                # month's folder may still hold the covering file
                http_error = exc
                continue
            orbit_filename = _find_matching_orbit_file(listing_html, acq_dt, acq_stop)
            if orbit_filename:
                break
        if not orbit_filename and http_error is not None:
            raise http_error
        if not orbit_filename:
            # in "auto" mode a missing precise orbit is expected for new scenes
            logger.log(
                logging.WARNING if warn_recent else logging.DEBUG,
                "No %s orbit file found for %s on %s. "
                "If acquisition is < 21 days ago, precise orbit may not be published yet. "
                "Try orbit_type='restituted' instead.",
                orbit_type,
                sat,
                acq_dt.date(),
            )
            return None

        # orbit_filename is the .EOF name (used for validity-window
        # matching); the server actually serves it zipped as .EOF.zip
        download_url = f"{listing_url}{orbit_filename}.zip"
        output_path = out_dir / orbit_filename

        logger.debug("Downloading orbit file: %s", orbit_filename)
        _download_file(download_url, output_path, timeout=timeout)
        if not is_orbit_file(output_path):
            # e.g. an HTML error page served with status 200: never cache it
            output_path.unlink(missing_ok=True)
            logger.error(
                "Download of %s is not an EOF orbit file; discarded.", download_url
            )
            return None
        logger.debug(
            "Orbit file saved: %s (%.1f KB)",
            output_path,
            output_path.stat().st_size / 1024,
        )
        return str(output_path)

    except requests.exceptions.ConnectionError as exc:
        logger.error("Cannot reach orbit server %s: %s", listing_url, exc)
        return None
    except requests.exceptions.HTTPError as exc:
        logger.log(
            logging.ERROR if warn_recent else logging.DEBUG,
            "HTTP error fetching orbit listing %s: %s",
            listing_url,
            exc,
        )
        return None
    except requests.exceptions.Timeout:
        logger.error(
            "Timeout fetching orbit listing after %ds: %s", timeout, listing_url
        )
        return None
    except requests.RequestException as exc:
        logger.error("Orbit file download failed: %s", exc)
        return None
    except OSError as exc:
        logger.error("Cannot write orbit file to %s: %s", out_dir, exc)
        return None


def _parse_acquisition_datetime(product_name: str) -> datetime | None:
    """Extract acquisition start time from Sentinel-1 product name.

    Handles both:
      - "S1C_IW_GRDH_1SDV_20260601T053000_..." (full product name)
      - Any string containing a datetime token like "20260601T053027"
    """
    pattern = r"(\d{8}T\d{6})"
    matches = re.findall(pattern, product_name)
    if matches:
        try:
            return datetime.strptime(matches[0], "%Y%m%dT%H%M%S")
        except ValueError:
            pass
    return None


def _parse_acquisition_stop(product_name: str) -> datetime | None:
    """Acquisition stop time: the second datetime token of a product name."""
    matches = re.findall(r"(\d{8}T\d{6})", product_name)
    if len(matches) >= 2:
        try:
            stop = datetime.strptime(matches[1], "%Y%m%dT%H%M%S")
        except ValueError:
            return None
        start = _parse_acquisition_datetime(product_name)
        # a scene lasts seconds to minutes; anything else is not its stop time
        if start is not None and 0 <= (stop - start).total_seconds() <= 3600:
            return stop
    return None


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _parse_satellite(product_name: str) -> str:
    """Extract satellite short name from product name or ID.

    Returns one of: S1A, S1B, S1C, S1D.
    Defaults to S1C (current active constellation) if not identifiable.
    """
    name = product_name.upper()
    # Check explicit patterns first (most specific to least)
    for sat in ("S1D", "S1C", "S1B", "S1A"):
        if name.startswith(sat + "_"):
            return sat
    for sat in ("S1D", "S1C", "S1B", "S1A"):
        if sat in name:
            return sat
    for full, short in [
        ("SENTINEL-1D", "S1D"),
        ("SENTINEL-1C", "S1C"),
        ("SENTINEL-1B", "S1B"),
        ("SENTINEL-1A", "S1A"),
    ]:
        if full in name:
            return short
    logger.debug("Cannot determine satellite from %r — defaulting to S1C", product_name)
    return "S1C"


def _find_cached_orbit(
    directory: Path,
    satellite: str,
    acq_dt: datetime,
    orbit_type: str,
    acq_stop: datetime | None = None,
) -> Path | None:
    """Return the newest cached orbit file covering [acq_dt, acq_stop]."""
    ext = "POEORB" if orbit_type == "precise" else "RESORB"
    prefix = f"{satellite}_OPER_AUX_{ext}"
    names = [
        f.name
        for f in directory.glob(f"{prefix}*.EOF")
        if _orbit_covers_datetime(f.name, acq_dt)
        and (acq_stop is None or _orbit_covers_datetime(f.name, acq_stop))
    ]
    best = _newest(names)
    return directory / best if best else None


def _newest(filenames: list[str]) -> str | None:
    """The file with the latest production time (the token after OPOD_)."""

    def produced(name: str) -> str:
        m = re.search(r"_OPOD_(\d{8}T\d{6})_", name)
        return m.group(1) if m else ""

    return max(filenames, key=produced) if filenames else None


def _orbit_covers_datetime(filename: str, acq_dt: datetime) -> bool:
    """Check if an orbit filename's validity window covers acq_dt."""
    # S1C_OPER_AUX_POEORB_OPOD_..._V20260601T000000_20260603T000000.EOF
    m = re.search(r"_V(\d{8}T\d{6})_(\d{8}T\d{6})\.EOF$", filename)
    if not m:
        return False
    fmt = "%Y%m%dT%H%M%S"
    try:
        start = datetime.strptime(m.group(1), fmt)
        stop = datetime.strptime(m.group(2), fmt)
        return start <= acq_dt <= stop
    except ValueError:
        return False


def _find_matching_orbit_file(
    listing_html: str, acq_dt: datetime, acq_stop: datetime | None = None
) -> str | None:
    """
    Parse an HTML directory listing and find the orbit file covering acq_dt.

    ESA's step.esa.int listing serves orbit files as ZIPPED .EOF.zip
    archives, not raw .EOF files — confirmed against the live directory
    listing (e.g. S1A_OPER_AUX_POEORB_OPOD_..._V<start>_<end>.EOF.zip).
    An earlier version of this regex required the match to end exactly at
    ".EOF" before the closing quote, which never matched any real file
    (all of them have ".zip" appended after ".EOF") — this caused every
    orbit file lookup to silently report "not found" regardless of
    whether a matching file actually existed on the server.
    """
    pattern = r'href="(S1[ABCD]_OPER_AUX_(?:POEORB|RESORB)_[^"]+\.EOF)\.zip"'
    filenames = re.findall(pattern, listing_html)
    # fname is the .EOF name (without .zip), as _orbit_covers_datetime expects.
    # The whole scene must be covered; among several (RESORB files overlap),
    # take the most recently produced one.
    covering = [
        f
        for f in filenames
        if _orbit_covers_datetime(f, acq_dt)
        and (acq_stop is None or _orbit_covers_datetime(f, acq_stop))
    ]
    return _newest(covering)


def _download_file(url: str, output_path: Path, timeout: int = 60) -> None:
    """
    Stream-download a file to disk with progress logging.

    If the downloaded content is a zip archive (as ESA's orbit files are —
    served as .EOF.zip), it is extracted automatically and output_path is
    overwritten with the extracted .EOF file's content, so callers always
    get a usable, directly-readable orbit file on disk rather than a zip
    they'd need to extract themselves.
    """
    import zipfile

    # Unique per call, so two threads fetching the same orbit never write to
    # the same partial file.
    zip_path = output_path.with_suffix(
        output_path.suffix + f".{os.getpid()}.{threading.get_ident()}.part.zip"
    )

    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        total_bytes = 0
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):  # 1 MB chunks
                f.write(chunk)
                total_bytes += len(chunk)
        logger.debug("Downloaded %d bytes to %s", total_bytes, zip_path)

    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = [m for m in zf.namelist() if m.endswith(".EOF")]
            if not members:
                # Not actually a zip, or doesn't contain an .EOF — treat
                # the downloaded content as the orbit file directly
                os.replace(zip_path, output_path)
                return
            tmp_out = output_path.with_name(
                f"{output_path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            )
            with zf.open(members[0]) as src, open(tmp_out, "wb") as dst:
                dst.write(src.read())
            os.replace(tmp_out, output_path)
        zip_path.unlink(missing_ok=True)
    except zipfile.BadZipFile:
        # Server returned a non-zip response (e.g. plain .EOF, or an
        # error page) — use it as-is rather than failing outright
        os.replace(zip_path, output_path)


# ── get_orbit: the orbit service used by the SAR processing chain ─────────


class OrbitNotFoundError(LookupError):
    """No orbit file covering the product could be found or downloaded."""


@dataclass(frozen=True)
class OrbitFile:
    """A Sentinel-1 orbit file on disk, as returned by :func:`get_orbit`."""

    path: Path
    kind: str  # "precise" (POEORB) or "restituted" (RESORB)
    id: str  # file name without .EOF, e.g. S1A_OPER_AUX_POEORB_OPOD_..._V..._...
    satellite: str
    validity_start: datetime
    validity_stop: datetime

    @classmethod
    def from_path(cls, path: str | Path) -> OrbitFile:
        """Build from an orbit file on disk.

        Args:
            path: Orbit file (.EOF).
        """
        path = Path(path)
        m = re.match(
            r"(S1[ABCD])_OPER_AUX_(POEORB|RESORB)_.*_V(\d{8}T\d{6})_(\d{8}T\d{6})\.EOF$",
            path.name,
        )
        if not m:
            raise ValueError(f"Not a Sentinel-1 orbit file name: {path.name}")
        fmt = "%Y%m%dT%H%M%S"
        return cls(
            path=path,
            kind="precise" if m.group(2) == "POEORB" else "restituted",
            id=path.name[: -len(".EOF")],
            satellite=m.group(1),
            validity_start=datetime.strptime(m.group(3), fmt),
            validity_stop=datetime.strptime(m.group(4), fmt),
        )

    def as_provenance(self) -> dict:
        """Entry for a provenance sidecar's ``ancillary`` block."""
        return {
            "orbit_id": self.id,
            "orbit_kind": self.kind,
            "orbit_validity": [
                self.validity_start.isoformat(),
                self.validity_stop.isoformat(),
            ],
        }


def default_orbit_dir() -> Path:
    """``$PYGEOFETCH_ORBIT_DIR`` or ``~/.pygeofetch/orbits``."""
    env = os.environ.get("PYGEOFETCH_ORBIT_DIR")
    return Path(env) if env else Path.home() / ".pygeofetch" / "orbits"


def is_orbit_file(path: str | Path) -> bool:
    """True if ``path`` looks like an EOF orbit file (XML with state vectors)."""
    try:
        with open(path, "rb") as f:
            head = f.read(64 * 1024)
    except OSError:
        return False
    return b"Earth_Explorer_File" in head and b"<OSV" in head


def _product_name(product) -> str:
    """Accept a product name, a path to a SAFE / zip, or a search result."""
    props = getattr(product, "properties", None)
    if isinstance(props, dict) and props.get("name"):
        return str(props["name"])
    if isinstance(product, Path):
        return product.name
    return str(product)


def get_orbit(
    product,
    kind: str = "auto",
    cache_dir: str | Path | None = None,
    timeout: int = 60,
) -> OrbitFile:
    """
    Orbit file for a Sentinel-1 product (GRD or SLC), from cache or ESA.

    Args:
        product:   SAFE product name (``S1A_IW_GRDH_1SDV_<start>_<stop>_...``),
                   a path to the SAFE directory or zip, or a search result
                   whose ``properties["name"]`` is the product name.
        kind:      ``"auto"`` (precise POEORB if published, otherwise
                   restituted RESORB), ``"precise"`` or ``"restituted"``.
        cache_dir: Where orbit files are kept; default
                   :func:`default_orbit_dir` (``$PYGEOFETCH_ORBIT_DIR`` or
                   ``~/.pygeofetch/orbits``). A cached file is reused without
                   network access.
        timeout:   HTTP timeout in seconds.

    The returned file covers the whole acquisition (start and stop time);
    when several do, the most recently produced one is used.

    Returns:
        :class:`OrbitFile`; use ``.as_provenance()`` to record it.

    Raises:
        ValueError: ``kind`` unknown or no acquisition time in the name.
        OrbitNotFoundError: no covering orbit file, network failure, or a
            cached file that is not an EOF orbit file.
    """
    if kind not in ("auto", "precise", "restituted"):
        raise ValueError(
            f"kind must be 'auto', 'precise' or 'restituted', got {kind!r}"
        )
    name = _product_name(product)
    if _parse_acquisition_datetime(name) is None:
        raise ValueError(
            f"No acquisition time in {name!r}. Pass the SAFE product name "
            "(S1X_IW_GRDH_1SDV_<start>_<stop>_...), not a provider id."
        )
    out_dir = Path(cache_dir) if cache_dir is not None else default_orbit_dir()
    tried = ["precise", "restituted"] if kind == "auto" else [kind]
    for k in tried:
        path = _fetch(name, out_dir, k, timeout, warn_recent=(kind != "auto"))
        if path is None:
            continue
        if not is_orbit_file(path):
            raise OrbitNotFoundError(
                f"{path} is not an EOF orbit file (truncated or an error page). "
                "Delete it and retry."
            )
        return OrbitFile.from_path(path)
    raise OrbitNotFoundError(
        f"No {' or '.join(tried)} orbit file covering {name} "
        f"(satellite {_parse_satellite(name)}). Precise orbits are published about "
        "20 days after acquisition; check the network or try kind='restituted'."
    )
