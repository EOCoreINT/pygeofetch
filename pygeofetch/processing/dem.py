"""
DEM service for terrain correction: Copernicus DEM over an AOI, on
ellipsoidal heights.

``DEMService.get(bbox)`` (``client.dem.get``) reads only the AOI windows of
the Copernicus DEM GLO-30 Cloud-Optimized GeoTIFF tiles (1° x 1°, the same
tiles the ``cop-dem-glo-30`` collections of the Planetary Computer, Element84
and AWS providers point to) from the public AWS Open Data bucket, mosaics
them on a regular lon/lat grid and, by default, converts the EGM2008
heights to WGS84 ellipsoidal heights (``h = H + N``, see
:mod:`pygeofetch.processing.geoid`), which is what range-Doppler geocoding
needs.

Tiles that do not exist are open ocean in the Copernicus DEM; their area is
filled with sea level (orthometric 0 m, i.e. ``N`` after conversion) and
listed in the result (``missing="error"`` refuses instead). Interior tiles
are not published for a few countries in GLO-30; those would also be filled,
so the list is worth a look near such borders.

The output carries ``UNITS=m``, ``VERTICAL_DATUM`` and ``HEIGHT`` tags and a
provenance sidecar listing the tiles and the geoid grid.
"""

from __future__ import annotations

import logging
import math
import os
from pathlib import Path

import numpy as np

from pygeofetch.processing import provenance as _provenance
from pygeofetch.processing.base import ProcessingResult, _timed

logger = logging.getLogger(__name__)

COPDEM30_URL = "https://copernicus-dem-30m.s3.amazonaws.com/{name}/{name}.tif"
ELLIPSOID = "WGS84 ellipsoid (EPSG:4979)"
EGM2008 = "EGM2008 geoid (EPSG:3855)"


def copernicus_tile_name(lat_floor: int, lon_floor: int) -> str:
    """GLO-30 tile name for the 1° cell with south-west corner (lat, lon)."""
    ns = "N" if lat_floor >= 0 else "S"
    ew = "E" if lon_floor >= 0 else "W"
    return (
        f"Copernicus_DSM_COG_10_{ns}{abs(lat_floor):02d}_00_"
        f"{ew}{abs(lon_floor):03d}_00_DEM"
    )


def copernicus_tiles(bbox) -> list[str]:
    """Names of the tiles intersecting (west, south, east, north)."""
    w, s, e, n = _check_bbox(bbox)
    names = []
    for lat in range(math.floor(s), math.ceil(n)):
        for lon in range(math.floor(w), math.ceil(e)):
            names.append(copernicus_tile_name(lat, lon))
    return names


def _check_bbox(bbox):
    w, s, e, n = (float(v) for v in bbox)
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError(
            f"bbox must be (west, south, east, north) in degrees with west < east "
            f"and south < north, got {bbox}. Split AOIs across the antimeridian."
        )
    return w, s, e, n


def _tile_location(name: str, tile_url: str | None) -> str:
    template = tile_url or os.environ.get("PYGEOFETCH_COPDEM_URL") or COPDEM30_URL
    loc = template.format(name=name)
    if loc.startswith(("http://", "https://")):
        return "/vsicurl/" + loc
    return loc


def _is_missing(exc: Exception, loc: str) -> bool:
    if not loc.startswith("/vsicurl/"):
        return not Path(loc).exists()
    msg = str(exc)
    return "404" in msg or "does not exist" in msg.lower()


def _native_mosaic(srcs, bounds, res):
    """Tiles sharing one pixel grid, copied onto that grid over ``bounds`` (+2 px)."""
    from rasterio.transform import Affine
    from rasterio.windows import Window

    rx, ry = res
    t0 = srcs[0].transform
    w, s, e, n = bounds
    # snap to the tiles' common grid
    left = t0.c + math.floor((w - 2 * rx - t0.c) / rx) * rx
    top = t0.f - math.floor((t0.f - (n + 2 * ry)) / ry) * ry
    ncol = int(math.ceil((e + 2 * rx - left) / rx))
    nrow = int(math.ceil((top - (s - 2 * ry)) / ry))
    out = np.full((nrow, ncol), np.nan, dtype=np.float64)
    for src in srcs:
        t = src.transform
        c_off = int(round((t.c - left) / rx))
        r_off = int(round((top - t.f) / ry))
        c0, r0 = max(0, -c_off), max(0, -r_off)
        c1 = min(src.width, ncol - c_off)
        r1 = min(src.height, nrow - r_off)
        if c1 <= c0 or r1 <= r0:
            continue
        block = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float64)
        if src.nodata is not None and not np.isnan(src.nodata):
            block[block == src.nodata] = np.nan
        out[r_off + r0 : r_off + r1, c_off + c0 : c_off + c1] = block
    return out, Affine(rx, 0.0, left, 0.0, -ry, top)


def _fill_rows_from(arr, tr, other, other_tr):
    """
    Fill NaN pixels of ``arr`` from ``other`` (another GLO-30 latitude band:
    same latitude rows, different longitude spacing), interpolating linearly
    along longitude between two valid nodes, so resampling stays continuous
    across band boundaries.
    """
    if abs(other_tr.e - tr.e) > 1e-12:
        return
    r_float = (other_tr.f - tr.f) / tr.e
    if abs(r_float - round(r_float)) > 1e-6:
        return  # rows not aligned
    r_off = int(round(r_float))  # row of arr holding other's row 0
    lons = tr.c + (np.arange(arr.shape[1]) + 0.5) * tr.a
    node = other_tr.c + (np.arange(other.shape[1]) + 0.5) * other_tr.a
    for k in range(other.shape[0]):
        i = r_off + k
        if not 0 <= i < arr.shape[0]:
            continue
        target = arr[i]
        todo = np.isnan(target)
        if not todo.any():
            continue
        row = other[k]
        j = np.searchsorted(node, lons, side="right") - 1
        ok = todo & (j >= 0) & (j < node.size - 1)
        jj = np.clip(j, 0, node.size - 2)
        ok &= np.isfinite(row[jj]) & np.isfinite(row[jj + 1])
        if ok.any():
            f = (lons[ok] - node[jj[ok]]) / (node[jj[ok] + 1] - node[jj[ok]])
            target[ok] = row[jj[ok]] * (1 - f) + row[jj[ok] + 1] * f


class DEMService:
    """``client.dem``: DEMs for terrain correction."""

    @_timed
    def get(
        self,
        bbox,
        output: str | Path | None = None,
        *,
        height: str = "ellipsoid",
        resolution_deg: float = 1.0 / 3600.0,
        buffer_deg: float = 0.02,
        missing: str = "sea",
        geoid_path: str | Path | None = None,
        download_geoid: bool = True,
        tile_url: str | None = None,
    ) -> ProcessingResult:
        """
        Copernicus DEM GLO-30 over ``bbox``, as a GeoTIFF in EPSG:4326.

        Args:
            bbox:           (west, south, east, north), degrees.
            output:         Output path (default ``./dem_<bbox>.tif``).
            height:         ``"ellipsoid"`` (default; WGS84 ellipsoidal, for
                            geocoding) or ``"orthometric"`` (EGM2008, as
                            published).
            resolution_deg: Output pixel size (default 1 arc-second, GLO-30's
                            latitude spacing).
            buffer_deg:     Margin added around ``bbox`` (terrain correction
                            needs some DEM beyond the scene edge).
            missing:        ``"sea"`` fills absent tiles (open ocean) with
                            sea level; ``"error"`` fails instead.
            geoid_path:     EGM2008 grid; see :mod:`pygeofetch.processing.geoid`.
            download_geoid: Allow downloading the grid (80.6 MB, once).
            tile_url:       Tile location template with ``{name}``; default
                            the AWS Open Data bucket
                            (``$PYGEOFETCH_COPDEM_URL`` overrides).
        """
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.errors import RasterioIOError
        from rasterio.transform import from_origin
        from rasterio.warp import reproject

        if height not in ("ellipsoid", "orthometric"):
            raise ValueError(
                f"height must be 'ellipsoid' or 'orthometric', got {height!r}"
            )
        if missing not in ("sea", "error"):
            raise ValueError(f"missing must be 'sea' or 'error', got {missing!r}")
        if resolution_deg <= 0:
            raise ValueError("resolution_deg must be positive")
        w, s, e, n = _check_bbox(bbox)
        w, s = max(w - buffer_deg, -180.0), max(s - buffer_deg, -90.0)
        e, n = min(e + buffer_deg, 180.0), min(n + buffer_deg, 90.0)

        width = int(math.ceil((e - w) / resolution_deg))
        rows = int(math.ceil((n - s) / resolution_deg))
        transform = from_origin(w, n, resolution_deg, resolution_deg)
        dem = np.full((rows, width), np.nan, dtype=np.float32)

        used, absent, srcs = [], [], []
        try:
            for name in copernicus_tiles((w, s, e, n)):
                loc = _tile_location(name, tile_url)
                try:
                    srcs.append(rasterio.open(loc))
                    used.append(name)
                except RasterioIOError as exc:
                    if not _is_missing(exc, loc):
                        raise
                    absent.append(name)
            # Mosaic tiles that share a pixel grid on that grid first (an exact
            # copy), then resample once: resampling tile by tile leaves the strip
            # between neighbouring tiles' edge nodes extrapolated. GLO-30 changes
            # longitude spacing at 50/60/70/80° latitude; tiles of different
            # spacing are mosaicked separately.
            groups: dict = {}
            for src in srcs:
                groups.setdefault(tuple(round(r, 12) for r in src.res), []).append(src)
            out_lat = n - (np.arange(rows) + 0.5) * resolution_deg
            parts = []
            mosaics = {
                res: _native_mosaic(groups[res], (w, s, e, n), groups[res][0].res)
                for res in sorted(groups)
            }  # finest longitude spacing first
            for res, (arr, tr) in mosaics.items():
                group = groups[res]
                for other_res, (other, other_tr) in mosaics.items():
                    if other_res != res:
                        _fill_rows_from(arr, tr, other, other_tr)
                part = np.full_like(dem, np.nan)
                reproject(
                    source=arr.astype(np.float32),
                    destination=part,
                    src_transform=tr,
                    src_crs="EPSG:4326",
                    src_nodata=np.nan,
                    dst_transform=transform,
                    dst_crs="EPSG:4326",
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                # rows between this band's own first and last node rows
                top = max(t.transform.f - t.res[1] / 2 for t in group)
                bottom = min(t.transform.f - t.res[1] * (t.height - 0.5) for t in group)
                own = ((out_lat <= top) & (out_lat >= bottom))[:, None]
                parts.append((part, own))
            for part, own in parts:  # each pixel from its own band ...
                fill = own & np.isfinite(part) & ~np.isfinite(dem)
                dem[fill] = part[fill]
            for part, _ in parts:  # ... the strips between bands from the finest
                fill = np.isfinite(part) & ~np.isfinite(dem)
                dem[fill] = part[fill]
        finally:
            for src in srcs:
                src.close()
        if absent:
            if missing == "error":
                raise FileNotFoundError(
                    f"Copernicus DEM tiles not available: {', '.join(absent)}"
                )
            logger.warning(
                "No Copernicus DEM tile for %s; filled with sea level.",
                ", ".join(absent),
            )
        filled = ~np.isfinite(dem)
        dem[filled] = 0.0  # sea level (orthometric) where no tile covers

        geoid_file = None
        if height == "ellipsoid":
            from pygeofetch.processing.geoid import geoid_undulation, get_geoid_grid

            geoid_file = get_geoid_grid(geoid_path, download=download_geoid)
            lon = w + (np.arange(width) + 0.5) * resolution_deg
            for r0 in range(0, rows, 512):  # bounded memory
                r1 = min(r0 + 512, rows)
                lat = n - (np.arange(r0, r1) + 0.5) * resolution_deg
                lo, la = np.meshgrid(lon, lat)
                dem[r0:r1] += geoid_undulation(lo, la, geoid_file).astype(np.float32)

        out = (
            Path(output)
            if output
            else Path(f"dem_{w:.3f}_{s:.3f}_{e:.3f}_{n:.3f}_{height}.tif")
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        profile = dict(
            driver="GTiff",
            height=rows,
            width=width,
            count=1,
            dtype="float32",
            crs="EPSG:4326",
            transform=transform,
            nodata=float("nan"),
            compress="deflate",
            tiled=True,
            blockxsize=256,
            blockysize=256,
            predictor=3,
        )
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(dem, 1)
            dst.update_tags(
                UNITS="m",
                HEIGHT="ellipsoidal" if height == "ellipsoid" else "orthometric",
                VERTICAL_DATUM=ELLIPSOID if height == "ellipsoid" else EGM2008,
                DEM_SOURCE="Copernicus DEM GLO-30",
                DEM_TILES=",".join(used),
                DEM_SEA_FILLED=",".join(absent),
            )
        meta = {
            "height": height,
            "vertical_datum": ELLIPSOID if height == "ellipsoid" else EGM2008,
            "tiles": used,
            "sea_filled_tiles": absent,
            "sea_filled_pixels": int(filled.sum()),
            "bbox": (w, s, e, n),
            "resolution_deg": resolution_deg,
            "geoid_grid": str(geoid_file) if geoid_file else None,
        }
        return _provenance.record(
            ProcessingResult(
                success=True,
                operation="dem.get",
                input_path=None,
                output_path=out,
                metadata=meta,
            ),
            "dem.get",
            parameters={
                "bbox": bbox,
                "height": height,
                "resolution_deg": resolution_deg,
                "buffer_deg": buffer_deg,
                "missing": missing,
            },
            inputs=[("geoid", geoid_file)] if geoid_file else [],
            ancillary={
                "dem_source": "Copernicus DEM GLO-30",
                "tile_url": tile_url
                or os.environ.get("PYGEOFETCH_COPDEM_URL")
                or COPDEM30_URL,
                "tiles": used,
                "sea_filled_tiles": absent,
            },
        )

    @_timed
    def to_ellipsoidal(
        self,
        input: str | Path,
        output: str | Path | None = None,
        *,
        geoid_path: str | Path | None = None,
        download_geoid: bool = True,
    ) -> ProcessingResult:
        """
        Convert a DEM with EGM2008 heights (Copernicus, most global DEMs) to
        WGS84 ellipsoidal heights, ``h = H + N``, on its own grid and CRS.

        Refuses a DEM tagged ``HEIGHT=ellipsoidal`` (it would add N twice).
        DEMs referenced to another geoid (EGM96: NASADEM, SRTM) differ from
        EGM2008 by up to a few metres; convert those with their own model.
        """
        import rasterio
        from rasterio.warp import transform as warp_transform

        from pygeofetch.processing.geoid import geoid_undulation, get_geoid_grid

        inp = Path(input)
        out = Path(output) if output else inp.with_name(inp.stem + "_ellipsoid.tif")
        geoid_file = get_geoid_grid(geoid_path, download=download_geoid)
        with rasterio.open(inp) as src:
            tags = src.tags()
            if tags.get("HEIGHT") == "ellipsoidal":
                raise ValueError(f"{inp} is already tagged HEIGHT=ellipsoidal")
            if src.crs is None:
                raise ValueError(f"{inp} has no CRS")
            data = src.read(1).astype(np.float64)
            valid = np.isfinite(data)
            if src.nodata is not None and not np.isnan(src.nodata):
                valid &= data != src.nodata
            profile = src.profile.copy()
            t = src.transform
            for r0 in range(0, src.height, 512):
                r1 = min(r0 + 512, src.height)
                cols, rws = np.meshgrid(
                    np.arange(src.width) + 0.5, np.arange(r0, r1) + 0.5
                )
                xs = t.c + cols * t.a + rws * t.b
                ys = t.f + cols * t.d + rws * t.e
                if src.crs.to_epsg() != 4326:
                    lon, lat = warp_transform(
                        src.crs, "EPSG:4326", xs.ravel(), ys.ravel()
                    )
                    lon = np.asarray(lon).reshape(xs.shape)
                    lat = np.asarray(lat).reshape(xs.shape)
                else:
                    lon, lat = xs, ys
                data[r0:r1] += geoid_undulation(lon, lat, geoid_file)
        data[~valid] = np.nan
        profile.update(dtype="float32", nodata=float("nan"), count=1)
        with rasterio.open(out, "w", **profile) as dst:
            dst.write(data.astype(np.float32), 1)
            dst.update_tags(
                **{
                    **tags,
                    "UNITS": "m",
                    "HEIGHT": "ellipsoidal",
                    "VERTICAL_DATUM": ELLIPSOID,
                }
            )
        return _provenance.record(
            ProcessingResult(
                success=True,
                operation="dem.to_ellipsoidal",
                input_path=inp,
                output_path=out,
                metadata={"geoid_grid": str(geoid_file)},
            ),
            "dem.to_ellipsoidal",
            parameters={},
            inputs=[("dem", inp), ("geoid", geoid_file)],
        )

    @staticmethod
    def geoid_undulation(lon, lat, geoid_path=None, download: bool = True):
        """EGM2008 undulation N (m); see :func:`pygeofetch.processing.geoid.geoid_undulation`."""
        from pygeofetch.processing.geoid import geoid_undulation

        return geoid_undulation(lon, lat, geoid_path, download)
