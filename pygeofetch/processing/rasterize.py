"""
Vector → raster on a target grid (AUDIT.md P4.1): reference flood polygons,
zones, exclusion areas.

A reference map usually covers only part of a scene. ``extent`` (the area
the reference actually mapped) makes everything outside it no data, so that
unmapped ground is not scored as "no flood".
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

NODATA = 255


def _frame(vector, crs):
    import geopandas as gpd

    gdf = vector if isinstance(vector, gpd.GeoDataFrame) else gpd.read_file(vector)
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.crs is None:
        raise ValueError("the vector has no CRS; set one (e.g. gdf.set_crs(4326))")
    return gdf.to_crs(crs) if crs is not None and gdf.crs != crs else gdf


def burn(
    vector,
    grid,
    *,
    attribute: Optional[str] = None,
    value=1,
    all_touched=False,
    fill=0,
    dtype="uint8",
) -> np.ndarray:
    """Array on ``grid`` (a GridSpec) with ``value`` (or ``attribute``) inside the shapes."""
    from rasterio.features import rasterize

    gdf = _frame(vector, grid.crs)
    if attribute is not None:
        if attribute not in gdf.columns:
            raise KeyError(f"no attribute {attribute!r}; have {list(gdf.columns)}")
        shapes = list(zip(gdf.geometry, gdf[attribute]))
    else:
        shapes = [(g, value) for g in gdf.geometry]
    if not shapes:
        return np.full(grid.shape, fill, dtype=dtype)
    return rasterize(
        shapes,
        out_shape=grid.shape,
        transform=grid.transform,
        fill=fill,
        all_touched=all_touched,
        dtype=dtype,
    )


def rasterize_vector(
    vector,
    like,
    output,
    *,
    attribute: Optional[str] = None,
    value=1,
    all_touched: bool = False,
    fill=0,
    extent=None,
    dtype: str = "uint8",
    nodata=None,
):
    """
    Burn ``vector`` onto the grid of ``like`` and write ``output``.

    Args:
        vector:      Path or GeoDataFrame (reprojected to the grid's CRS).
        attribute:   Column to burn; else ``value`` inside every shape.
        all_touched: Burn every pixel a shape touches (default: centre inside).
        fill:        Value outside the shapes.
        extent:      Vector of the mapped area; outside it becomes ``nodata``
                     (default 255 for uint8).
    """
    import rasterio

    from pygeofetch.processing import provenance as _provenance
    from pygeofetch.processing.base import ProcessingResult
    from pygeofetch.processing.grid import grid_of

    grid = grid_of(like)
    if not grid.georeferenced:
        raise ValueError("the target grid has no georeferencing")
    arr = burn(
        vector,
        grid,
        attribute=attribute,
        value=value,
        all_touched=all_touched,
        fill=fill,
        dtype=dtype,
    )
    if nodata is None and (extent is not None or dtype == "uint8"):
        nodata = NODATA if dtype == "uint8" else None
    outside = 0
    if extent is not None:
        if nodata is None:
            raise ValueError("extent needs a nodata value for this dtype")
        inside = burn(extent, grid, value=1, all_touched=all_touched).astype(bool)
        outside = int((~inside).sum())
        arr[~inside] = nodata
    if (
        nodata is not None
        and dtype == "uint8"
        and attribute is None
        and value == nodata
    ):
        raise ValueError(f"value {value} is the nodata value")
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out,
        "w",
        driver="GTiff",
        height=grid.shape[0],
        width=grid.shape[1],
        count=1,
        dtype=dtype,
        crs=grid.crs,
        transform=grid.transform,
        nodata=nodata,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
    ) as dst:
        dst.write(arr, 1)
    meta = {
        "burned_pixels": int(
            (arr != fill).sum() - (outside if extent is not None else 0)
        ),
        "outside_extent_pixels": outside,
        "attribute": attribute,
    }
    src = vector if isinstance(vector, (str, Path)) else None
    return _provenance.record(
        ProcessingResult(
            success=True,
            operation="rasterize",
            output_path=out,
            input_path=Path(src) if src else None,
            metadata=meta,
        ),
        "post.rasterize",
        parameters={
            "attribute": attribute,
            "value": value,
            "all_touched": all_touched,
            "fill": fill,
            "dtype": dtype,
        },
        inputs=[
            (r, Path(p))
            for r, p in (("vector", src), ("extent", extent))
            if isinstance(p, (str, Path))
        ],
    )
