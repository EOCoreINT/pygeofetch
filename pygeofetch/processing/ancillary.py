"""
Ancillary layers for hazard mapping, read from public cloud-optimised tiles
(no login) straight onto a target grid: ``client.ancillary``.

==================  ====================================================================  ================
layer               source                                                                values
==================  ====================================================================  ================
``gsw_occurrence``  JRC Global Surface Water 1984-2021, v1.4 (10° tiles)                  % of months with
                                                                                          water
``worldcover``      ESA WorldCover 10 m 2021, v200 (3° tiles)                             land-cover class
``hand``            Height Above Nearest Drainage from Copernicus GLO-30 (ASF, 1° tiles)  metres
==================  ====================================================================  ================

Only the windows that cover the target grid are read (GDAL ``/vsicurl/``).
For offline use point a layer at a local copy: ``tile_url=`` (a template
with ``{name}``, a local directory, or the environment variable
``PYGEOFETCH_<LAYER>_URL``). Tiles that do not exist (open ocean) are left as
no data and listed.

Categorical layers (WorldCover) are resampled by nearest neighbour; the
others bilinearly (GSW occurrence nearest as well, to keep whole percentages).
"""

from __future__ import annotations

import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)


def _gsw_tiles(w, s, e, n):
    out = []
    for lon in range(int(math.floor(w / 10)) * 10, int(math.ceil(e / 10)) * 10, 10):
        for lat_s in range(
            int(math.floor(s / 10)) * 10, int(math.ceil(n / 10)) * 10, 10
        ):
            lat_n = lat_s + 10
            out.append(
                f"{abs(lon)}{'E' if lon >= 0 else 'W'}_{abs(lat_n)}"
                f"{'N' if lat_n > 0 else 'S'}"
            )
    return out


def _worldcover_tiles(w, s, e, n):
    out = []
    for lat in range(int(math.floor(s / 3)) * 3, int(math.ceil(n / 3)) * 3, 3):
        for lon in range(int(math.floor(w / 3)) * 3, int(math.ceil(e / 3)) * 3, 3):
            out.append(
                f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
                f"{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
            )
    return out


def _hand_tiles(w, s, e, n):
    from pygeofetch.processing.dem import copernicus_tiles

    return [t.replace("_DEM", "_HAND") for t in copernicus_tiles((w, s, e, n))]


@dataclass(frozen=True)
class Layer:
    name: str
    url: str  # template with {name}
    tiles: Callable
    categorical: bool
    resampling: str
    valid_range: tuple  # values outside are no data
    units: str
    description: str


LAYERS = {
    "gsw_occurrence": Layer(
        "gsw_occurrence",
        "https://storage.googleapis.com/global-surface-water/downloads2021/occurrence/"
        "occurrence_{name}v1_4_2021.tif",
        _gsw_tiles,
        False,
        "nearest",
        (0, 100),
        "percent",
        "JRC Global Surface Water occurrence 1984-2021 (v1.4)",
    ),
    "worldcover": Layer(
        "worldcover",
        "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
        "ESA_WorldCover_10m_2021_v200_{name}_Map.tif",
        _worldcover_tiles,
        True,
        "nearest",
        (10, 100),
        "class",
        "ESA WorldCover 10 m 2021 (v200)",
    ),
    "hand": Layer(
        "hand",
        "https://glo-30-hand.s3.amazonaws.com/v1/2021/{name}.tif",
        _hand_tiles,
        False,
        "bilinear",
        (-100, 10000),
        "m",
        "Height Above Nearest Drainage, Copernicus GLO-30 (ASF)",
    ),
}

WORLDCOVER_CLASSES = {
    10: "tree cover",
    20: "shrubland",
    30: "grassland",
    40: "cropland",
    50: "built-up",
    60: "bare / sparse vegetation",
    70: "snow and ice",
    80: "permanent water bodies",
    90: "herbaceous wetland",
    95: "mangroves",
    100: "moss and lichen",
}


def _location(layer: Layer, name: str, tile_url: Optional[str]) -> str:
    template = (
        tile_url or os.environ.get(f"PYGEOFETCH_{layer.name.upper()}_URL") or layer.url
    )
    if "{name}" not in template:  # a directory of tiles named as upstream
        template = str(Path(template) / Path(layer.url.format(name="{name}")).name)
    loc = template.format(name=name)
    return "/vsicurl/" + loc if loc.startswith(("http://", "https://")) else loc


def _missing(exc, loc):
    if not loc.startswith("/vsicurl/"):
        return not Path(loc).exists()
    msg = str(exc).lower()
    return "404" in msg or "does not exist" in msg or "not recognized" in msg


class AncillaryService:
    """``client.ancillary``: public ancillary layers on any grid."""

    layers = LAYERS

    def get(self, layer: str, like, output, *, tile_url: Optional[str] = None):
        """
        Read ``layer`` onto the grid of ``like`` (a raster path, open dataset,
        profile or GridSpec) and write ``output`` (float32, NaN no data; uint8
        with 0 no data for WorldCover).
        """
        import rasterio
        from rasterio.warp import reproject, transform_bounds

        from pygeofetch.processing import provenance as _provenance
        from pygeofetch.processing.base import ProcessingResult
        from pygeofetch.processing.grid import _resampling_enum, grid_of

        if layer not in LAYERS:
            raise ValueError(f"layer must be one of {sorted(LAYERS)}, got {layer!r}")
        L = LAYERS[layer]
        grid = grid_of(like)
        if not grid.georeferenced:
            raise ValueError("the target grid has no georeferencing")
        h, w = grid.shape
        t = grid.transform
        x0, y1 = t.c, t.f
        x1, y0 = t.c + w * t.a, t.f + h * t.e
        bounds = transform_bounds(
            grid.crs,
            "EPSG:4326",
            min(x0, x1),
            min(y0, y1),
            max(x0, x1),
            max(y0, y1),
            densify_pts=21,
        )
        pad = 0.01
        wb, sb, eb, nb = (
            bounds[0] - pad,
            bounds[1] - pad,
            bounds[2] + pad,
            bounds[3] + pad,
        )
        names = L.tiles(max(wb, -180), max(sb, -90), min(eb, 180), min(nb, 90))
        out = np.full(grid.shape, np.nan)
        used, missing = [], []
        for name in names:
            loc = _location(L, name, tile_url)
            try:
                src = rasterio.open(loc)
            except Exception as exc:  # noqa: BLE001
                if _missing(exc, loc):
                    missing.append(name)
                    continue
                raise
            with src:
                buf = np.full(grid.shape, np.nan)
                reproject(
                    source=rasterio.band(src, 1),
                    destination=buf,
                    src_transform=src.transform,
                    src_crs=src.crs,
                    src_nodata=src.nodata,
                    dst_transform=t,
                    dst_crs=grid.crs,
                    dst_nodata=np.nan,
                    resampling=_resampling_enum(L.resampling),
                )
            lo, hi = L.valid_range
            buf[(buf < lo) | (buf > hi)] = np.nan
            fill = np.isnan(out) & np.isfinite(buf)
            out[fill] = buf[fill]
            used.append(name)
        if not used:
            raise FileNotFoundError(f"{layer}: no tile covers the grid (tried {names})")

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        prof = dict(
            driver="GTiff",
            height=h,
            width=w,
            count=1,
            crs=grid.crs,
            transform=t,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="deflate",
        )
        if L.categorical:
            prof.update(dtype="uint8", nodata=0)
            arr = np.where(np.isfinite(out), out, 0).astype(np.uint8)
        else:
            prof.update(dtype="float32", nodata=float("nan"), predictor=3)
            arr = out.astype(np.float32)
        with rasterio.open(output, "w", **prof) as dst:
            dst.write(arr, 1)
            dst.update_tags(
                LAYER=layer, SOURCE=L.description, UNITS=L.units, TILES=",".join(used)
            )
        meta = {
            "layer": layer,
            "source": L.description,
            "tiles": used,
            "missing_tiles": missing,
            "valid_fraction": float(np.isfinite(out).mean()),
        }
        return _provenance.record(
            ProcessingResult(
                success=True,
                operation=f"ancillary:{layer}",
                output_path=output,
                metadata=meta,
            ),
            f"ancillary.{layer}",
            parameters={"tile_url": tile_url},
            ancillary={
                "tiles": used,
                "missing_tiles": missing,
                "source": L.description,
            },
        )
