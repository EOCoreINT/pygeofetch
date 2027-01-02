"""
Benchmark an InSAR velocity map against the European Ground Motion Service (EGMS).

EGMS (Copernicus) publishes Sentinel-1 ground motion for all of Europe, processed independently (persistent
scatterers, several years of data). Two products suit a benchmark: **L2b calibrated** (line-of-sight velocity per
track, to compare with a LOS map of the same track) and **L3 ortho Up** (vertical, all tracks combined).

Typical use::

    from pygeofetch.insar import egms
    dl = egms.fetch_egms(AOI, track=73, out_dir="data/egms")          # saved Explorer links, or a CLMS key
    asc, up = egms.split_products(dl.files, track=73)
    points = egms.load_egms_points(asc, AOI, period=("2023-01-01", "2024-01-01"))
    comp = egms.compare_to_egms("outputs/los_velocity_mm_yr.tif", points)
    comp.metrics            # offset, NMAD, share within ±5 / ±10 mm/yr, RMSE, MAE

**Access.** Either (1) in the EGMS Explorer (https://egms.land.copernicus.eu) log in, open *Archive*, search around
the area, click *Download links* and save the list as ``egms-archive-links.txt``; the links expire after a while.
Or (2) a CLMS service key (land.copernicus.eu -> My profile -> API Tokens), stored once in the system keyring::

    python -c "import keyring, pathlib; keyring.set_password('clms', 'service_key', pathlib.Path('KEY.json').read_text())"

**Scores.** All are built from the per-cell difference *map - EGMS* after removing one constant offset (the two maps
are measured from different reference ground). No correlation coefficient is reported: where the ground barely moves,
differences between cells are smaller than either dataset's noise, so a correlation measures that noise rather
than whether the map is right.
"""

from __future__ import annotations

import base64
import json
import logging
import re
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]
AOI = Tuple[float, float, float, float]  # west, south, east, north (degrees)

EGMS_API = "https://egms.land.copernicus.eu/insar-api/archive"

__all__ = [
    "EGMS_API",
    "EGMSDownload",
    "EGMSComparison",
    "egms_wanted",
    "egms_release_of",
    "clms_service_key",
    "clms_access_token",
    "list_egms_products",
    "fetch_egms",
    "split_products",
    "load_egms_points",
    "sample_at_egms",
    "agreement_metrics",
    "compare_to_egms",
    "audit_sites",
    "site_verdicts",
]


# ---------------------------------------------------------------------------------------------------
# which products
def _aoi_outline_3035(aoi: AOI):
    from pyproj import Transformer

    w, s, e, n = aoi
    edge = np.linspace(0, 1, 50)
    lon = np.r_[w + edge * (e - w), np.full(50, e), e - edge * (e - w), np.full(50, w)]
    lat = np.r_[np.full(50, s), s + edge * (n - s), np.full(50, n), n - edge * (n - s)]
    return Transformer.from_crs(4326, 3035, always_xy=True).transform(lon, lat)


def egms_wanted(filename: str, aoi: AOI, track: int) -> bool:
    """True for an L2b product of ``track``, or an L3 Up product whose 100 km tile (ETRS89-LAEA ``EnnNmm``) touches ``aoi``.

    Args:
        filename: EGMS product file name.
    """
    name = filename.upper()
    if name.startswith(f"EGMS_L2B_{int(track):03d}_"):
        return True
    m = re.match(r"EGMS_L3_E(\d+)N(\d+)_100KM_U_", name)
    if m:
        e0, n0 = int(m[1]) * 100_000, int(m[2]) * 100_000
        east, north = _aoi_outline_3035(aoi)
        return (
            east.max() > e0
            and east.min() < e0 + 100_000
            and north.max() > n0
            and north.min() < n0 + 100_000
        )
    return False


def egms_release_of(filename: str) -> Optional[str]:
    """The release of a product from its file name, e.g. ``"2020-2025"``; None if the name has none.

    Args:
        filename: EGMS product file name.
    """
    m = re.search(r"_(\d{4})_(\d{4})_\d+\.zip$", filename)
    return f"{m[1]}-{m[2]}" if m else None


def split_products(
    files: Iterable[PathLike], track: int, release: Optional[str] = None
) -> Tuple[List[Path], List[Path]]:
    """Split EGMS files into (L2b of ``track``, L3 Up); with ``release``, only files of that release."""
    files = [
        Path(p)
        for p in files
        if Path(p).suffix.lower() in {".zip", ".csv", ".tif", ".tiff"}
    ]
    if release:
        files = [p for p in files if release.replace("-", "_") in p.name]
    asc = sorted(
        p for p in files if p.name.upper().startswith(f"EGMS_L2B_{int(track):03d}_")
    )
    up = sorted(
        p
        for p in files
        if p.name.upper().startswith("EGMS_L3_") and "_U_" in p.name.upper()
    )
    return asc, up


# ---------------------------------------------------------------------------------------------------
# access
def _b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def clms_service_key(
    service: str = "clms",
    username: str = "service_key",
    path: Optional[PathLike] = None,
) -> Optional[dict]:
    """The CLMS service key from the system keyring, else from ``~/.config/clms/service_key.json``; None if neither.

    Args:
        username: Name under which the key is stored in the keyring.
        path: JSON file to read when the keyring has no key. None uses the default file.
    """
    text = None
    try:
        import keyring

        text = keyring.get_password(service, username)
    except (
        Exception
    ) as exc:  # noqa: BLE001  (no keyring backend, or keyring not installed)
        logger.debug("keyring unavailable: %r", exc)
    path = Path(path) if path else Path.home() / ".config" / "clms" / "service_key.json"
    if text is None and path.exists():
        text = path.read_text()
    return json.loads(text) if text else None


def clms_access_token(service_key: Mapping, client, retries: int = 5) -> str:
    """CLMS service key -> signed RS256 assertion -> one-hour access token (OAuth2 JWT-bearer grant).

    Args:
        service_key: CLMS service key.
        client: HTTP client used for the request.
        retries: Number of attempts while the login service is busy.
    """
    try:
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import padding, rsa
    except ImportError as exc:
        raise ImportError(
            'a CLMS service key needs cryptography: pip install "pygeofetch[egms]"'
        ) from exc
    now = int(time.time())
    claims = {
        "iss": service_key["client_id"],
        "sub": service_key["user_id"],
        "aud": service_key["token_uri"],
        "iat": now,
        "exp": now + 3600,
    }
    signing_input = f"{_b64url(json.dumps({'alg': 'RS256', 'typ': 'JWT'}).encode())}.{_b64url(json.dumps(claims).encode())}"
    key = serialization.load_pem_private_key(
        service_key["private_key"].encode(), password=None
    )
    if not isinstance(key, rsa.RSAPrivateKey):
        raise ValueError(
            "the CLMS service key's private_key is not an RSA key (RS256 needs one)"
        )
    assertion = f"{signing_input}.{_b64url(key.sign(signing_input.encode(), padding.PKCS1v15(), hashes.SHA256()))}"
    for attempt in range(retries):  # the CLMS login service is often busy: retry on 5xx
        r = client.post(
            service_key["token_uri"],
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": assertion,
            },
            headers={"Accept": "application/json"},
        )
        if r.status_code < 500 or attempt == retries - 1:
            break
        logger.warning(
            "CLMS login: HTTP %s, retrying in %s s", r.status_code, 10 * 2**attempt
        )
        time.sleep(10 * 2**attempt)
    token = (
        r.json().get("access_token")
        if r.headers.get("content-type", "").startswith("application/json")
        else None
    )
    if r.status_code >= 500:
        raise RuntimeError(
            f"CLMS login service unavailable (HTTP {r.status_code}); try again later"
        )
    if r.status_code != 200 or not token:
        raise RuntimeError(
            f"CLMS refused the service key (HTTP {r.status_code}): {r.text[:200]}"
        )
    return token


def _egms_api(client, method: str, path: str, **kw):
    r = client.request(method, f"{EGMS_API}/{path}", **kw)
    out = r.json()
    if isinstance(out, dict) and out.get("status") is False:
        raise RuntimeError(f"EGMS API {path}: {out.get('message')}")
    return out


def _find_link_file(search_dirs: Sequence[PathLike]) -> Optional[Path]:
    found = {
        p
        for d in search_dirs
        if Path(d).is_dir()
        for p in Path(d).glob("egms-archive-links*.txt")
    }
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


def list_egms_products(
    aoi: AOI,
    client,
    links_file: Optional[PathLike] = None,
    release: Optional[str] = None,
    service_key: Optional[Mapping] = None,
) -> Tuple[str, Dict[str, str]]:
    """
    Every EGMS product available for ``aoi``: ``(source, {filename: url})``.

    From ``links_file`` (an EGMS Explorer "Download links" list) if given, else from the EGMS archive API with
    ``service_key`` (default: :func:`clms_service_key`), searching L2b and L3 in ``release`` (default: the newest).

    Args:
        client: HTTP client used for the requests.
    """
    if links_file:
        links_file = Path(links_file)
        urls = [
            u.strip()
            for u in links_file.read_text().split()
            if u.strip().startswith("https://")
        ]
        return f"saved links ({links_file.name})", {
            u.split("?")[0].rsplit("/", 1)[-1]: u for u in urls
        }
    key = service_key or clms_service_key()
    if key is None:
        raise RuntimeError(
            "No EGMS source: save the EGMS Explorer 'Download links' as egms-archive-links.txt, "
            "or store a CLMS service key in the keyring (see pygeofetch.insar.egms)."
        )
    client.headers.update(
        {
            "Authorization": f"Bearer {clms_access_token(key, client)}",
            "Accept": "application/json",
        }
    )
    todo: Dict[str, str] = {}
    rel = release or sorted(_egms_api(client, "GET", "releases"))[-1]
    for level in ("L2B", "L3"):
        result = _egms_api(
            client,
            "POST",
            "search",
            json={
                "id": None,
                "levels": [level],
                "bbox": [[aoi[0], aoi[1]], [aoi[2], aoi[3]]],
                "releases": [rel],
            },
        )
        todo.update(
            {
                h["filename"]: f"{EGMS_API}/download/{h['filename']}?id={result['id']}"
                for h in result["hits"]
            }
        )
    return "EGMS archive API", todo


def _complete_zip(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            return bool(z.namelist())
    except (zipfile.BadZipFile, OSError):
        return False


def _fetch_one(client, url: str, target: Path) -> bool:
    """Download one product unless a complete copy is there (.part first, size checked); True if downloaded now."""
    if target.exists() and _complete_zip(target):
        return False
    part = target.with_name(target.name + ".part")
    with client.stream("GET", url) as r:
        if r.status_code in (401, 403):
            raise RuntimeError(
                f"{target.name}: the download token was refused (HTTP {r.status_code}). The links have "
                "expired: search again in the EGMS Explorer and save a new 'Download links' list."
            )
        r.raise_for_status()
        expected = int(r.headers.get("content-length", 0))
        with open(part, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    if expected and part.stat().st_size != expected:
        raise RuntimeError(
            f"{target.name}: got {part.stat().st_size} bytes, expected {expected}; try again"
        )
    if not _complete_zip(part):
        raise RuntimeError(f"{target.name}: the download is not a valid zip; try again")
    part.replace(target)
    return True


@dataclass
class EGMSDownload:
    """What :func:`fetch_egms` downloaded (or found already on disk)."""

    files: List[Path]
    release: str
    source: str
    table: "object"  # pandas DataFrame: file, size_mb, downloaded_now


def fetch_egms(
    aoi: AOI,
    track: int,
    out_dir: PathLike,
    links_file: Optional[PathLike] = None,
    search_dirs: Optional[Sequence[PathLike]] = None,
    release: Optional[str] = None,
    service_key: Optional[Mapping] = None,
    verbose: bool = True,
) -> EGMSDownload:
    """
    Download what a benchmark of ``track`` over ``aoi`` needs: L2b of that track and the L3 Up tiles touching ``aoi``.

    Files already complete in ``out_dir`` are not downloaded again. Only one release is used (``release``, default
    the newest offered), so releases are never mixed.

    Args:
        links_file: an EGMS Explorer "Download links" list; default the newest ``egms-archive-links*.txt`` in
            ``search_dirs`` (default: the current folder and ``out_dir``). Without one, the CLMS key is used.
        service_key: CLMS service key. None looks it up with :func:`clms_service_key`.
        verbose: Print progress.
    """
    import httpx
    import pandas as pd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if links_file is None:
        links_file = _find_link_file(
            search_dirs if search_dirs is not None else (".", out_dir)
        )
    with httpx.Client(
        timeout=httpx.Timeout(600, connect=30), follow_redirects=True
    ) as http:
        source, todo = list_egms_products(
            aoi, http, links_file=links_file, release=release, service_key=service_key
        )
        releases = sorted(
            {r for r in (egms_release_of(f) for f in todo) if r is not None}
        )
        if not releases:
            raise RuntimeError(f"{source}: no EGMS product with a release in its name")
        rel = release or releases[-1]
        wanted = {
            f: u
            for f, u in todo.items()
            if egms_wanted(f, aoi, track) and egms_release_of(f) == rel
        }
        if verbose:
            print(
                f"{source}: {len(todo)} products, release {rel}: {len(wanted)} wanted "
                f"({sum(f.upper().startswith('EGMS_L2B') for f in wanted)} L2b of track {track}, "
                f"{sum('_L3_' in f for f in wanted)} L3 Up tiles)"
            )
        rows = []
        for i, (filename, url) in enumerate(sorted(wanted.items()), 1):
            t0 = time.time()
            new = _fetch_one(http, url, out_dir / filename)
            rows.append(
                dict(
                    file=filename,
                    size_mb=round((out_dir / filename).stat().st_size / 1e6, 1),
                    downloaded_now=new,
                )
            )
            if verbose:
                print(
                    f"  {i}/{len(wanted)} {filename}: "
                    + (
                        f"downloaded in {time.time() - t0:.0f} s"
                        if new
                        else "already here"
                    )
                )
    table = pd.DataFrame(rows, columns=["file", "size_mb", "downloaded_now"])
    if not table.file.str.upper().str.startswith(f"EGMS_L2B_{int(track):03d}_").any():
        raise RuntimeError(
            f"No L2b product of track {track} in release {rel}: search a wider area in the Explorer"
        )
    return EGMSDownload(
        files=[out_dir / f for f in table.file], release=rel, source=source, table=table
    )


# ---------------------------------------------------------------------------------------------------
# reading
def _same_period_velocity(disp_mm, dates, min_dates: int):
    """Least-squares slope (mm/yr) of each point's displacement over the given dates; NaN where too few dates."""
    t = ((dates - dates[0]).days / 365.25).to_numpy()
    d = np.asarray(disp_mm, dtype=float)
    ok = np.isfinite(d)
    n = ok.sum(1)
    tm = np.where(ok, t, 0).sum(1) / np.maximum(n, 1)
    dm = np.where(ok, d, 0).sum(1) / np.maximum(n, 1)
    tc = np.where(ok, t - tm[:, None], 0)
    slope = (tc * np.where(ok, d - dm[:, None], 0)).sum(1) / np.maximum(
        (tc**2).sum(1), 1e-12
    )
    return np.where(n >= min_dates, slope, np.nan)


def _inside(lon, lat, aoi):
    return (lon >= aoi[0]) & (lon <= aoi[2]) & (lat >= aoi[1]) & (lat <= aoi[3])


def _read_csv(handle, name, aoi, t0, t1, min_dates):
    """One EGMS CSV -> lon, lat, velocity over the whole release and over [t0, t1), inside ``aoi``."""
    import pandas as pd
    from pyproj import Transformer

    header = pd.read_csv(handle(), nrows=0).columns
    cols = {c.lower(): c for c in header}
    dated = (
        [c for c in header if re.fullmatch(r"\d{8}", c) and t0 <= pd.Timestamp(c) < t1]
        if t0 is not None
        else []
    )
    if "easting" in cols and "northing" in cols:
        xy = [cols["easting"], cols["northing"]]
    elif "longitude" in cols and "latitude" in cols:
        xy = [cols["longitude"], cols["latitude"]]
    else:
        raise ValueError(f"no coordinate columns in {name}: {list(header)[:12]}")
    vel = next(cols[c] for c in ("mean_velocity", "velocity", "vel") if c in cols)
    std = next(
        (cols[c] for c in ("mean_velocity_std", "velocity_std") if c in cols), None
    )
    to_lonlat = Transformer.from_crs(3035, 4326, always_xy=True)
    parts = []
    for chunk in pd.read_csv(
        handle(), usecols=xy + [vel] + ([std] if std else []) + dated, chunksize=200_000
    ):
        if xy[0] == cols.get("easting"):
            lon, lat = to_lonlat.transform(
                chunk[xy[0]].to_numpy(), chunk[xy[1]].to_numpy()
            )
        else:
            lon, lat = chunk[xy[0]].to_numpy(), chunk[xy[1]].to_numpy()
        inside = _inside(lon, lat, aoi)
        if not inside.any():
            continue
        c = chunk[inside]
        parts.append(
            pd.DataFrame(
                {
                    "lon": lon[inside],
                    "lat": lat[inside],
                    "egms_vel_release": pd.to_numeric(
                        c[vel], errors="coerce"
                    ).to_numpy(),
                    "egms_std": (
                        pd.to_numeric(c[std], errors="coerce").to_numpy()
                        if std
                        else np.nan
                    ),
                    "egms_vel_period": (
                        _same_period_velocity(
                            c[dated].to_numpy(),
                            pd.DatetimeIndex(pd.to_datetime(dated)),
                            min_dates,
                        )
                        if len(dated) >= min_dates
                        else np.nan
                    ),
                }
            )
        )
    return parts, len(dated)


def _read_tif(path_str, aoi):
    import pandas as pd
    import rasterio
    from pyproj import Transformer

    with rasterio.open(path_str) as src:
        arr = src.read(1).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        r, c = np.where(np.isfinite(arr))
        xs, ys = rasterio.transform.xy(src.transform, r, c)
        lon, lat = Transformer.from_crs(src.crs, 4326, always_xy=True).transform(
            np.asarray(xs), np.asarray(ys)
        )
    inside = _inside(lon, lat, aoi)
    return [
        pd.DataFrame(
            {
                "lon": lon[inside],
                "lat": lat[inside],
                "egms_vel_release": arr[r, c][inside],
                "egms_std": np.nan,
                "egms_vel_period": np.nan,
            }
        )
    ]


def load_egms_points(
    paths: Iterable[PathLike],
    aoi: AOI,
    period: Optional[Tuple[str, str]] = None,
    min_dates: int = 20,
):
    """
    EGMS zip / CSV / GeoTIFF file(s) -> one DataFrame of the points inside ``aoi``, read straight from the zips.

    Columns: ``lon``, ``lat``, ``egms_vel_release`` (EGMS's mean velocity over its whole release), ``egms_std``,
    ``egms_vel_period`` and ``egms_vel``, the velocity to compare with. With ``period`` = (start, end), EGMS's
    displacement on each date inside [start, end) is fitted with a line per point: the like-for-like benchmark for
    a study of that period (``egms_vel`` is then that velocity, where a point has at least ``min_dates`` dates).
    ``attrs["period"]`` says which velocity ``egms_vel`` is.

    Args:
        paths: EGMS files.
    """
    import pandas as pd

    t0, t1 = (
        (pd.Timestamp(period[0]), pd.Timestamp(period[1])) if period else (None, None)
    )
    parts, n_dates = [], []
    for path in map(Path, paths):
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as z:
                for member in z.namelist():
                    if member.lower().endswith(".csv"):
                        p, n = _read_csv(
                            lambda: z.open(member), member, aoi, t0, t1, min_dates
                        )
                        parts += p
                        n_dates.append(n)
                    elif member.lower().endswith((".tif", ".tiff")):
                        parts += _read_tif(f"zip://{path.resolve()}!{member}", aoi)
        elif path.suffix.lower() == ".csv":
            p, n = _read_csv(
                lambda: open(path, "rb"), path.name, aoi, t0, t1, min_dates
            )
            parts += p
            n_dates.append(n)
        else:
            parts += _read_tif(str(path), aoi)
    out = (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(
            columns=["lon", "lat", "egms_vel_release", "egms_std", "egms_vel_period"]
        )
    )
    use_period = period is not None and out["egms_vel_period"].notna().any()
    out["egms_vel"] = out["egms_vel_period"] if use_period else out["egms_vel_release"]
    out = out.dropna(subset=["egms_vel"]).reset_index(drop=True)
    out.attrs["period"] = (
        f"{period[0]} to {period[1]} ({min(n_dates)}–{max(n_dates)} EGMS dates)"
        if use_period and period is not None
        else "its whole release"
    )
    return out


# ---------------------------------------------------------------------------------------------------
# comparing
def sample_at_egms(egms_points, raster_path: PathLike):
    """
    The map's value in the cell under each EGMS point, and one row per cell (median of its EGMS points).

    Returns ``(points, cells)``: ``points`` adds ``row``, ``col``, ``sbas_vel`` to the EGMS points that fall on a
    cell with a value; ``cells`` has ``row``, ``col``, ``lon``, ``lat``, ``sbas_vel``, ``egms_vel``, ``egms_std``,
    ``n_egms_pts``.

    Args:
        egms_points: Points from :func:`load_egms_points`.
        raster_path: Velocity GeoTIFF.
    """
    import rasterio
    from pyproj import Transformer

    with rasterio.open(raster_path) as src:
        arr = src.read(1).astype(float)
        if src.nodata is not None:
            arr[arr == src.nodata] = np.nan
        xs, ys = Transformer.from_crs(4326, src.crs, always_xy=True).transform(
            egms_points.lon.values, egms_points.lat.values
        )
        rows, cols = (
            np.asarray(a) for a in rasterio.transform.rowcol(src.transform, xs, ys)
        )
        inside = (rows >= 0) & (rows < src.height) & (cols >= 0) & (cols < src.width)
        df = egms_points.loc[inside].copy()
        df["row"], df["col"] = rows[inside], cols[inside]
        df["sbas_vel"] = arr[df.row.values, df.col.values]
    df = df.dropna(subset=["sbas_vel"])
    cells = df.groupby(["row", "col"], as_index=False).agg(
        lon=("lon", "mean"),
        lat=("lat", "mean"),
        sbas_vel=("sbas_vel", "first"),
        egms_vel=("egms_vel", "median"),
        egms_std=("egms_std", "median"),
        n_egms_pts=("egms_vel", "count"),
    )
    return df, cells


def agreement_metrics(
    cells, stable_mm_yr: float = 2.0, min_stable: int = 50
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Scores of map against EGMS per cell, after removing one constant offset; returns ``(metrics, aligned, diff)``.

    The offset is the median difference over cells EGMS calls stable (|EGMS| <= ``stable_mm_yr``), if there are at
    least ``min_stable`` of them, else over all cells.
    """
    diff_raw = cells.sbas_vel - cells.egms_vel
    stable = cells.egms_vel.abs() <= stable_mm_yr
    offset = float(
        np.median(diff_raw[stable] if stable.sum() >= min_stable else diff_raw)
    )
    aligned = cells.sbas_vel - offset
    diff = aligned - cells.egms_vel
    metrics = {
        "matched_cells": int(len(cells)),
        "datum_offset_mm_yr": round(offset, 2),
        "rmse_raw_mm_yr": round(float(np.sqrt(np.mean(diff_raw**2))), 2),
        "rmse_aligned_mm_yr": round(float(np.sqrt(np.mean(diff**2))), 2),
        "mae_aligned_mm_yr": round(float(np.mean(np.abs(diff))), 2),
        "nmad_mm_yr": round(
            float(1.4826 * np.median(np.abs(diff - np.median(diff)))), 2
        ),
        "within_5mm_yr_pct": round(float((diff.abs() <= 5).mean() * 100), 1),
        "within_10mm_yr_pct": round(float((diff.abs() <= 10).mean() * 100), 1),
    }
    return metrics, aligned, diff


@dataclass
class EGMSComparison:
    """A map against EGMS: per-cell values and the scores (``metrics`` is None with too few matched cells)."""

    cells: "object"  # DataFrame: row, col, lon, lat, sbas_vel, egms_vel, ..., sbas_aligned, diff_aligned
    metrics: Optional[Dict[str, float]]
    period: str = "its whole release"
    points: "object" = field(default=None, repr=False)


def compare_to_egms(
    raster_path: PathLike,
    egms_points,
    stable_mm_yr: float = 2.0,
    min_stable: int = 50,
    min_cells: int = 30,
) -> EGMSComparison:
    """
    Compare a velocity GeoTIFF (mm/yr) with EGMS points, cell by cell.

    Both are relative to their own reference ground, so one constant offset is removed first (see
    :func:`agreement_metrics`). With fewer than ``min_cells`` cells carrying both values, no scores are given.

    Args:
        raster_path: Velocity GeoTIFF, mm/yr.
        egms_points: Points from :func:`load_egms_points`.
        stable_mm_yr: Ground slower than this counts as stable, mm/yr.
        min_stable: Fewest stable cells needed to use them.
    """
    points, cells = sample_at_egms(egms_points, raster_path)
    period = egms_points.attrs.get("period", "its whole release")
    if len(cells) < min_cells:
        logger.warning(
            "only %d cells with both values (need %d): no scores", len(cells), min_cells
        )
        return EGMSComparison(cells=cells, metrics=None, period=period, points=points)
    metrics, aligned, diff = agreement_metrics(cells, stable_mm_yr, min_stable)
    return EGMSComparison(
        cells=cells.assign(sbas_aligned=aligned, diff_aligned=diff),
        metrics=metrics,
        period=period,
        points=points,
    )


def audit_sites(
    egms_points,
    sites: Sequence[Mapping],
    radius_m: float = 300,
    lat0_deg: Optional[float] = None,
):
    """
    Median and spread of the EGMS points near each site.

    Args:
        sites: dicts with ``name``, ``lon``, ``lat`` and ``value`` (the map's value there).
        lat0_deg: latitude for the metres-per-degree scale; default the mean latitude of the EGMS points.
        egms_points: Points from :func:`load_egms_points`.
        radius_m: Search radius around each site, metres.

    Returns:
        DataFrame: ``site``, ``lon``, ``lat``, ``this_study_mm_yr``, ``egms_median_mm_yr``, ``egms_iqr_mm_yr``,
        ``egms_points_within_<radius>m``.
    """
    import pandas as pd
    from scipy.spatial import cKDTree

    k = np.cos(
        np.radians(
            lat0_deg if lat0_deg is not None else float(np.mean(egms_points.lat))
        )
    )
    tree = cKDTree(
        np.c_[egms_points.lon.values * 111_320 * k, egms_points.lat.values * 111_132]
    )
    rows = []
    for s in sites:
        idx = tree.query_ball_point(
            [s["lon"] * 111_320 * k, s["lat"] * 111_132], r=radius_m
        )
        sub = egms_points.iloc[idx].egms_vel
        rows.append(
            {
                "site": s["name"],
                "lon": s["lon"],
                "lat": s["lat"],
                "this_study_mm_yr": s["value"],
                "egms_median_mm_yr": (
                    round(float(sub.median()), 2) if len(sub) else np.nan
                ),
                "egms_iqr_mm_yr": (
                    round(float(sub.quantile(0.75) - sub.quantile(0.25)), 2)
                    if len(sub)
                    else np.nan
                ),
                f"egms_points_within_{radius_m:g}m": int(len(sub)),
            }
        )
    return pd.DataFrame(rows)


def site_verdicts(
    audit,
    sparse: Optional[Sequence[Optional[bool]]] = None,
    min_points: int = 5,
    confirm_share: float = 0.5,
) -> List[str]:
    """
    A verdict per audited site: is the map's motion there seen by EGMS?

    "confirmed by EGMS" if EGMS shows at least ``confirm_share`` of the map's value (same sign), "not seen by EGMS:
    likely processing error" otherwise, "unverified (too few EGMS points)" with fewer than ``min_points`` EGMS points.
    ``sparse`` (one flag per site, None for a site that is not a candidate, e.g. the reference) adds "; sparse patch".
    A site with ``sparse`` None gets an empty verdict.

    Args:
        audit: Table from :func:`audit_sites`.
    """
    count_col = next(c for c in audit.columns if c.startswith("egms_points_within_"))
    sparse = list(sparse) if sparse is not None else [False] * len(audit)
    out = []
    for (_, row), flag in zip(audit.iterrows(), sparse):
        if flag is None:
            out.append("")
            continue
        if row[count_col] < min_points:
            verdict = "unverified (too few EGMS points)"
        elif row["egms_median_mm_yr"] <= confirm_share * row["this_study_mm_yr"]:
            verdict = "confirmed by EGMS"
        else:
            verdict = "not seen by EGMS: likely processing error"
        out.append(verdict + ("; sparse patch" if flag else ""))
    return out
