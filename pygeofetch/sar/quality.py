"""
Speckle statistics: the equivalent number of looks (ENL) of a homogeneous
region, to show what a speckle filter or multilooking did.

``ENL = mean(I)² / var(I)`` of the **intensity** (linear power) over a
region of one surface type. Single-look intensity has ENL 1; Sentinel-1 IW
GRDH about 4.4. Over a region that is not homogeneous (field edges, roads)
texture adds variance and the ENL comes out low, so pick a uniform field.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def enl(
    raster,
    *,
    window: Optional[tuple] = None,
    bbox: Optional[tuple] = None,
    mask=None,
    band: int = 1,
    input_scale: Optional[str] = None,
) -> dict:
    """
    ENL of ``raster`` over a region.

    Args:
        window: ``(row0, row1, col0, col1)`` in pixels.
        bbox:   ``(xmin, ymin, xmax, ymax)`` in the raster's CRS.
        mask:   Raster on the same grid; non-zero pixels are the region.
        input_scale: ``"db"``, ``"linear"`` or ``"amplitude"``; default the
                UNITS tag (untagged rasters are taken as linear power).

    Returns ``enl``, ``mean_power``, ``cv`` (std/mean) and ``n_pixels``.
    """
    import rasterio
    from rasterio.windows import from_bounds

    from pygeofetch.processing.grid import read_on_grid, scale_from_tags

    with rasterio.open(raster) as s:
        if bbox is not None:
            win = (
                from_bounds(*bbox, transform=s.transform)
                .round_offsets()
                .round_lengths()
            )
            r0, c0 = int(win.row_off), int(win.col_off)
            window = (r0, r0 + int(win.height), c0, c0 + int(win.width))
        data = s.read(band).astype(np.float64)
        nd = s.nodata
    if nd is not None and np.isfinite(nd):
        data[data == nd] = np.nan
    region = np.ones(data.shape, bool)
    if window is not None:
        r0, r1, c0, c1 = window
        region[:] = False
        region[max(r0, 0) : r1, max(c0, 0) : c1] = True
    if mask is not None:
        m, _ = read_on_grid(Path(mask), Path(raster), input_scale="categorical")
        region &= np.isfinite(m) & (m != 0)
    scale = (input_scale or scale_from_tags(raster) or "linear").lower()
    v = data[region & np.isfinite(data)]
    if scale == "db":
        v = 10 ** (v / 10)
    elif scale == "amplitude":
        v = v**2
    elif scale not in ("linear", "power"):
        raise ValueError(f"input_scale must be db, linear or amplitude, got {scale!r}")
    if v.size < 10:
        raise ValueError(f"only {v.size} valid pixels in the region")
    mean, var = float(v.mean()), float(v.var(ddof=1))
    return {
        "enl": mean**2 / var if var > 0 else float("inf"),
        "mean_power": mean,
        "cv": float(np.sqrt(var) / mean) if mean > 0 else float("nan"),
        "n_pixels": int(v.size),
        "input_scale": scale,
    }
