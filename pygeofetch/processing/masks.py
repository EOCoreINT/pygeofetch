"""
Exclusion masks for hazard maps, and how much of the area each removes.

Every mask is a uint8 raster on a target grid: 1 excluded, 0 kept, 255 no
data. :func:`mask_report` turns a list of masks into the table a report
needs: the area each mask removes on its own and, in the given order,
cumulatively, ending with the share of the area the map cannot speak about.
"""

from __future__ import annotations

import logging
import operator
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

NODATA = 255
_OPS = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}


def _write(arr, grid, output, tags=None):
    import rasterio

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out,
        "w",
        driver="GTiff",
        height=grid.shape[0],
        width=grid.shape[1],
        count=1,
        dtype=arr.dtype,
        crs=grid.crs,
        transform=grid.transform,
        nodata=NODATA if arr.dtype == np.uint8 else float("nan"),
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
    ) as dst:
        dst.write(arr, 1)
        if tags:
            dst.update_tags(**tags)
    return out


def _record(out, op, params, inputs, meta):
    from pygeofetch.processing import provenance as _provenance
    from pygeofetch.processing.base import ProcessingResult

    return _provenance.record(
        ProcessingResult(success=True, operation=op, output_path=out, metadata=meta),
        f"masks.{op}",
        parameters=params,
        inputs=[(r, Path(p)) for r, p in inputs if p is not None],
    )


def slope(dem, output, *, like=None):
    """
    Slope in degrees (float32) of ``dem``, on its own grid or put on ``like``
    (bilinear). Pixel spacing is the true ground distance, also on a
    geographic DEM (per row, WGS84). Central differences; edges one-sided.
    """
    import rasterio

    from pygeofetch.processing.grid import grid_of, read_on_grid

    grid = grid_of(like if like is not None else Path(dem))
    if like is None:
        with rasterio.open(dem) as s:
            z = s.read(1).astype(np.float64)
            if s.nodata is not None:
                z[z == s.nodata] = np.nan
    else:
        z, _ = read_on_grid(Path(dem), grid, input_scale="linear")
    t = grid.transform
    rows = z.shape[0]
    if grid.crs is not None and grid.crs.is_geographic:
        a, f = 6378137.0, 1 / 298.257223563
        e2 = f * (2 - f)
        lat = np.radians(t.f + (np.arange(rows) + 0.5) * t.e)
        w = np.sqrt(1 - e2 * np.sin(lat) ** 2)
        dx = (a / w * np.cos(lat) * np.radians(abs(t.a)))[:, None]
        dy = a * (1 - e2) / w**3 * np.radians(abs(t.e))
        dy = dy[:, None]
    else:
        dx, dy = abs(t.a), abs(t.e)
    gy, gx = np.gradient(z)
    deg = np.degrees(np.arctan(np.hypot(gx / dx, gy / dy))).astype(np.float32)
    out = _write(deg, grid, output, {"UNITS": "degrees", "QUANTITY": "slope"})
    return _record(
        out,
        "slope",
        {},
        [("dem", dem)],
        {"max_deg": float(np.nanmax(deg)) if np.isfinite(deg).any() else None},
    )


def from_layer(
    layer, output, op: str, value, *, like=None, values: Optional[Sequence] = None
):
    """
    Mask (1 excluded) where ``layer op value`` (e.g. slope ``">"`` 10, GSW
    occurrence ``">="`` 80), or where ``layer`` is one of ``values`` (e.g.
    WorldCover 50 built-up). No data in the layer stays 255.
    """
    from pygeofetch.processing.grid import grid_of, read_on_grid

    grid = grid_of(like if like is not None else Path(layer))
    v, _ = read_on_grid(Path(layer), grid, input_scale="categorical")
    ok = np.isfinite(v)
    if values is not None:
        hit = np.isin(v, list(values))
        rule = f"in {list(values)}"
    else:
        if op not in _OPS:
            raise ValueError(f"op must be one of {sorted(_OPS)}")
        with np.errstate(invalid="ignore"):
            hit = _OPS[op](v, value)
        rule = f"{op} {value}"
    arr = np.where(ok, hit, NODATA).astype(np.uint8)
    out = _write(arr, grid, output, {"RULE": rule})
    return _record(
        out,
        "from_layer",
        {"rule": rule},
        [("layer", layer)],
        {"excluded_pixels": int((arr == 1).sum()), "rule": rule},
    )


def sea(output, *, like, water, dem=None, max_height_m: float = 2.0):
    """
    Sea mask: water pixels (``water`` raster non-zero, e.g. WorldCover 80 or
    GSW occurrence thresholded with :func:`from_layer`) that are connected to
    the edge of the grid and, with ``dem``, lie at most ``max_height_m``
    above the DEM's datum (sea level for GLO-30). An inland lake inside the
    grid is not sea; neither is a river reaching the edge above that height.
    """
    from scipy import ndimage

    from pygeofetch.processing.grid import grid_of, read_on_grid

    grid = grid_of(like)
    w, _ = read_on_grid(Path(water), grid, input_scale="categorical")
    cand = np.isfinite(w) & (w != 0) & (w != NODATA)
    if dem is not None:
        z, _ = read_on_grid(Path(dem), grid, input_scale="linear")
        cand &= np.isfinite(z) & (z <= max_height_m)
    lab, _ = ndimage.label(cand, structure=np.ones((3, 3)))
    edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    arr = np.isin(lab, edge[edge > 0]).astype(np.uint8)
    out = _write(arr, grid, output, {"RULE": "edge-connected low water"})
    return _record(
        out,
        "sea",
        {"max_height_m": max_height_m},
        [("water", water), ("dem", dem)],
        {"sea_pixels": int(arr.sum())},
    )


def mask_report(masks: dict, like, *, valid=None, output_csv=None):
    """
    Area each mask removes, alone and cumulatively in the dict's order.

    Args:
        masks: ``{name: raster}``; non-zero (and not 255) pixels are excluded.
               Include the no-data mask of the data itself (e.g. a raster
               whose non-zero pixels are no data) to have it in the table.
        like:  The grid (and area) the report is about.
        valid: Optional raster; its NaN / no-data pixels count as no data
               (a first row "no data").

    Returns a list of rows: ``mask, removed_km2, removed_pct`` (alone),
    ``cumulative_km2, cumulative_pct``, and a final ``"observable"`` row.
    """
    import csv

    from pygeofetch.processing.cleanup import ground_areas
    from pygeofetch.processing.grid import grid_of, read_on_grid

    grid = grid_of(like)
    area = ground_areas(grid.transform, grid.crs, grid.shape) / 1e6
    total = float(area.sum())
    gone = np.zeros(grid.shape, bool)
    rows = []

    def add(name, m):
        nonlocal gone
        alone = float(area[m].sum())
        gone = gone | m
        cum = float(area[gone].sum())
        rows.append(
            {
                "mask": name,
                "removed_km2": round(alone, 4),
                "removed_pct": round(100 * alone / total, 3),
                "cumulative_km2": round(cum, 4),
                "cumulative_pct": round(100 * cum / total, 3),
            }
        )

    if valid is not None:
        v, _ = read_on_grid(Path(valid), grid, input_scale="categorical")
        add("no data", ~np.isfinite(v))
    for name, path in masks.items():
        m, _ = read_on_grid(Path(path), grid, input_scale="categorical")
        add(name, np.isfinite(m) & (m != 0) & (m != NODATA))
    obs = total - float(area[gone].sum())
    rows.append(
        {
            "mask": "observable",
            "removed_km2": None,
            "removed_pct": None,
            "cumulative_km2": round(obs, 4),
            "cumulative_pct": round(100 * obs / total, 3),
        }
    )
    if output_csv is not None:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return rows
