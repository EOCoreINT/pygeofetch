"""
Water reference from Sentinel-2 L2A (AUDIT.md P4.4): a 1/0/255 water mask
from a water index, with clouds, cloud shadow, snow and no data masked by
the Scene Classification Layer (SCL), to score SAR flood maps against.

Reflectance: L2A digital numbers are ``(DN + offset) / 10000``. Since
processing baseline 04.00 (25 January 2022) the offset is -1000
(``BOA_ADD_OFFSET`` in the product metadata). Ratio indices do not depend on
the 1/10000 scale but **do** depend on the offset: pass ``offset=-1000`` for
such products, 0 for older ones. Without it the sign of the index is kept
(a threshold of 0 still works) but its magnitude shrinks toward 0, so any
other threshold, and the automatic one, is wrong.

The optical scene should be close in time to the SAR acquisition; water
recedes within days.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import numpy as np

logger = logging.getLogger(__name__)

NODATA = 255
# SCL: 0 no data, 1 saturated/defective, 3 cloud shadow, 8 cloud medium,
# 9 cloud high, 10 thin cirrus, 11 snow/ice
SCL_MASK = (0, 1, 3, 8, 9, 10, 11)
SCL_WATER = 6


def water_reference(
    green,
    other,
    output,
    *,
    index: str = "mndwi",
    threshold="auto",
    scl=None,
    scl_mask: Sequence[int] = SCL_MASK,
    offset: float = 0.0,
    like=None,
    tile: int = 100,
):
    """
    Water mask (1 water, 0 land, 255 no data) from Sentinel-2 bands.

    Args:
        green:     B03.
        other:     B11 (SWIR, ``index="mndwi"``, default: more robust over
                   built-up land) or B08 (NIR, ``index="ndwi"``). Bands at
                   another resolution are resampled onto the target grid.
        threshold: Index threshold, or ``"auto"`` (split-based Kittler-
                   Illingworth on the index). Fails rather than guessing if
                   the scene has no separable water; 0 is the usual manual
                   value.
        scl:       SCL raster; classes in ``scl_mask`` become no data.
        offset:    Added to the DN before the index (see module notes).
        like:      Target grid (default: the green band's grid).
    """
    import rasterio

    from pygeofetch.processing import provenance as _provenance
    from pygeofetch.processing import thresholds as T
    from pygeofetch.processing.base import ProcessingResult
    from pygeofetch.processing.grid import grid_of, read_on_grid

    if index not in ("mndwi", "ndwi"):
        raise ValueError("index must be 'mndwi' or 'ndwi'")
    grid = grid_of(like if like is not None else Path(green))
    g, _ = read_on_grid(Path(green), grid, input_scale="linear")
    o, _ = read_on_grid(Path(other), grid, input_scale="linear")
    g, o = g + offset, o + offset
    with np.errstate(divide="ignore", invalid="ignore"):
        idx = (g - o) / (g + o)
    valid = np.isfinite(idx) & (g + o > 0)
    scl_masked = 0
    if scl is not None:
        sc, _ = read_on_grid(Path(scl), grid, input_scale="categorical")
        bad = ~np.isfinite(sc) | np.isin(sc, list(scl_mask))
        scl_masked = int((valid & bad).sum())
        valid &= ~bad
    if threshold == "auto":
        try:
            r = T.split_based(np.where(valid, idx, np.nan), tile=tile)
        except T.NotBimodalError as exc:
            raise T.NotBimodalError(
                f"no automatic water threshold ({exc}); pass threshold=0.0 or another "
                "value"
            ) from None
        thr, source = r.threshold, "split-based"
    else:
        thr, source = float(threshold), "given"
    out_arr = np.where(valid, (idx > thr).astype(np.uint8), NODATA).astype(np.uint8)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out,
        "w",
        driver="GTiff",
        height=grid.shape[0],
        width=grid.shape[1],
        count=1,
        dtype="uint8",
        crs=grid.crs,
        transform=grid.transform,
        nodata=NODATA,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
    ) as dst:
        dst.write(out_arr, 1)
        dst.update_tags(
            INDEX=index, THRESHOLD=f"{thr:.4f}", CLASSES="1 water, 0 land, 255 no data"
        )
    meta = {
        "index": index,
        "threshold": thr,
        "threshold_source": source,
        "water_fraction": float((out_arr == 1).sum() / max(valid.sum(), 1)),
        "valid_fraction": float(valid.mean()),
        "scl_masked_pixels": scl_masked,
        "offset": offset,
    }
    return _provenance.record(
        ProcessingResult(
            success=True,
            operation="water_reference",
            input_path=Path(green),
            output_path=out,
            metadata=meta,
        ),
        "validation.water_reference",
        parameters={
            "index": index,
            "threshold": threshold,
            "offset": offset,
            "scl_mask": list(scl_mask),
        },
        inputs=[
            (r, Path(p))
            for r, p in (("green", green), ("other", other), ("scl", scl))
            if p is not None
        ],
    )
