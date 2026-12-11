"""
EGM2008 geoid undulation, for converting orthometric heights to ellipsoidal.

Range-Doppler geocoding needs heights above the WGS84 ellipsoid; the
Copernicus DEM (and most DEMs) give heights above the EGM2008 geoid.
``h = H + N`` with ``N`` the geoid undulation, which ranges from about -107 m
to +86 m worldwide (+40 m in central Europe, -33 m at New York). Ignoring
it shifts a terrain-corrected pixel by about ``N / tan(incidence)``.

The grid is PROJ-data's ``us_nga_egm08_25.tif`` (EGM2008 on a 2.5 arc-minute
grid, NGA, public domain; 80.6 MB). It is looked for, in this order, at:

1. the ``geoid_path`` argument;
2. ``$PYGEOFETCH_GEOID``;
3. PROJ's data directories (``$PROJ_DATA``, ``$PROJ_LIB``, pyproj's user and
   package data directories), so a grid already fetched with
   ``projsync`` is reused;
4. the pygeofetch cache, ``$PYGEOFETCH_GEOID_DIR`` or ``~/.pygeofetch/geoid``.

If none has it, it is downloaded once from ``https://cdn.proj.org`` into the
cache (``download=False`` raises instead, for offline machines).
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

EGM2008_GRID = "us_nga_egm08_25.tif"
EGM2008_URL = f"https://cdn.proj.org/{EGM2008_GRID}"
EGM2008_BYTES = 80_585_622  # size of the published file

_LOCK = threading.Lock()


class GeoidUnavailableError(RuntimeError):
    """The EGM2008 grid is not on disk and could not (or may not) be fetched."""


def default_geoid_dir() -> Path:
    env = os.environ.get("PYGEOFETCH_GEOID_DIR")
    return Path(env) if env else Path.home() / ".pygeofetch" / "geoid"


def _proj_dirs() -> list[Path]:
    dirs = []
    for var in ("PROJ_DATA", "PROJ_LIB"):
        for d in os.environ.get(var, "").split(os.pathsep):
            if d:
                dirs.append(Path(d))
    try:
        from pyproj import datadir

        dirs.append(Path(datadir.get_user_data_dir()))
        dirs.append(Path(datadir.get_data_dir()))
    except Exception:  # noqa: BLE001 — pyproj is optional
        pass
    return dirs


def is_geoid_grid(path: str | Path) -> bool:
    """True if ``path`` is a readable EGM2008 offset grid."""
    try:
        import rasterio

        with rasterio.open(path) as src:
            tags = src.tags()
            return (
                src.count == 1
                and "VERTICAL_OFFSET" in tags.get("TYPE", "")
                and tags.get("target_crs_epsg_code") == "3855"
                and src.width * abs(src.transform.a) > 359.0
            )
    except Exception:  # noqa: BLE001
        return False


def find_geoid_grid(geoid_path: str | Path | None = None) -> Path | None:
    """The first EGM2008 grid found (see the module docstring), or None."""
    if geoid_path is not None:
        p = Path(geoid_path)
        if not p.is_file():
            raise FileNotFoundError(f"geoid_path does not exist: {p}")
        return p
    env = os.environ.get("PYGEOFETCH_GEOID")
    if env:
        p = Path(env)
        if not p.is_file():
            raise FileNotFoundError(f"$PYGEOFETCH_GEOID does not exist: {p}")
        return p
    for d in _proj_dirs() + [default_geoid_dir()]:
        p = d / EGM2008_GRID
        if p.is_file():
            return p
    return None


def get_geoid_grid(
    geoid_path: str | Path | None = None,
    download: bool = True,
    timeout: int = 120,
) -> Path:
    """
    Path to the EGM2008 grid, downloading it into the cache if needed.

    Raises:
        GeoidUnavailableError: not found and ``download`` is False, or the
            download failed or is not the expected grid.
    """
    found = find_geoid_grid(geoid_path)
    if found is not None:
        return found
    if not download:
        raise GeoidUnavailableError(
            f"EGM2008 grid {EGM2008_GRID} not found (looked in $PYGEOFETCH_GEOID, the PROJ "
            f"data directories and {default_geoid_dir()}). Download it from {EGM2008_URL} "
            "and pass geoid_path=..., or allow download."
        )
    with _LOCK:
        found = find_geoid_grid(None)
        if found is not None:
            return found
        return _download(default_geoid_dir() / EGM2008_GRID, timeout)


def _download(dest: Path, timeout: int) -> Path:
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    logger.info(
        "Downloading the EGM2008 geoid grid (%.1f MB, once) from %s",
        EGM2008_BYTES / 1e6,
        EGM2008_URL,
    )
    try:
        with requests.get(EGM2008_URL, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(part, "wb") as f:
                for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                    f.write(chunk)
        size = part.stat().st_size
        if size != EGM2008_BYTES or not is_geoid_grid(part):
            raise GeoidUnavailableError(
                f"Downloaded {EGM2008_URL} is not the expected grid "
                f"({size} bytes, expected {EGM2008_BYTES})."
            )
        os.replace(part, dest)
        return dest
    except GeoidUnavailableError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise GeoidUnavailableError(f"Could not download {EGM2008_URL}: {exc}") from exc
    finally:
        part.unlink(missing_ok=True)


def geoid_undulation(
    lon,
    lat,
    geoid_path: str | Path | None = None,
    download: bool = True,
) -> np.ndarray:
    """
    EGM2008 geoid undulation N (metres) at WGS84 lon/lat, bilinear.

    ``ellipsoidal height = orthometric height + N``. Longitudes wrap; NaN
    coordinates give NaN.
    """
    import rasterio
    from rasterio.windows import Window
    from scipy.ndimage import map_coordinates

    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    out = np.full(np.broadcast(lon, lat).shape, np.nan)
    lon, lat = np.broadcast_arrays(lon, lat)
    ok = np.isfinite(lon) & np.isfinite(lat) & (np.abs(lat) <= 90.0)
    if not ok.any():
        return out
    path = get_geoid_grid(geoid_path, download=download)
    with rasterio.open(path) as src:
        t = src.transform
        res_x, res_y = t.a, -t.e
        # grid nodes (AREA_OR_POINT=Point) sit at pixel centres
        lon0 = t.c + res_x / 2.0
        lat0 = t.f - res_y / 2.0
        ncol = src.width
        col = np.mod(lon[ok] - lon0, 360.0) / res_x
        row = (lat0 - lat[ok]) / res_y
        r0 = max(int(np.floor(row.min())) - 1, 0)
        r1 = min(int(np.ceil(row.max())) + 2, src.height)
        data = src.read(1, window=Window(0, r0, ncol, r1 - r0)).astype(np.float64)
    if ncol * res_x >= 359.999:
        data = np.concatenate([data, data[:, :1]], axis=1)  # wrap at 180°
    out[ok] = map_coordinates(data, [row - r0, col], order=1, mode="nearest")
    return out
