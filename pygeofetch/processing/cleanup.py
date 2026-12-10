"""
Cleanup of binary class masks (1 class, 0 background, 255 no data): minimum
mapping unit and morphology, nodata-aware.

* :func:`minimum_mapping_unit` removes connected patches of the class
  smaller than a minimum area, and optionally fills holes (background
  patches enclosed by the class) smaller than it. Areas are true ground
  areas: on a projected grid the pixel area, on a geographic grid the area
  of each row's pixels on the WGS84 ellipsoid. A patch touching no data may
  continue where nothing was observed, so it is kept by default
  (``keep_touching_nodata``).
* :func:`morphology` opens (removes thin protrusions and specks) or closes
  (fills narrow gaps) the class with a disk. No data never erodes the class
  and the class never grows into no data.

No data stays no data in both.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

NODATA = 255


def _structure(connectivity: int):
    if connectivity == 8:
        return np.ones((3, 3), bool)
    if connectivity == 4:
        return np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
    raise ValueError("connectivity must be 4 or 8")


def disk(radius: int) -> np.ndarray:
    r = int(radius)
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r + 1e-9


def pixel_areas(transform, crs, shape) -> np.ndarray:
    """Area (m²) of the pixels of each row, shape (rows, 1): constant on a
    projected grid in metres, varying with latitude on a geographic grid."""
    rows, _ = shape
    if crs is not None and getattr(crs, "is_geographic", False):
        a, f = 6378137.0, 1 / 298.257223563
        e2 = f * (2 - f)
        lat = np.radians(transform.f + (np.arange(rows) + 0.5) * transform.e)
        dlon, dlat = math.radians(abs(transform.a)), math.radians(abs(transform.e))
        w = np.sqrt(1 - e2 * np.sin(lat) ** 2)
        n = a / w  # prime vertical radius
        m = a * (1 - e2) / w ** 3  # meridional radius
        return (n * np.cos(lat) * dlon * m * dlat)[:, None]
    if crs is not None:
        unit = (crs.linear_units or "").lower()
        if unit not in ("metre", "meter", "m", ""):
            raise ValueError(f"grid units are {crs.linear_units!r}; areas need metres")
    return np.full((rows, 1), abs(transform.a * transform.e))


def _patches(mask, structure):
    from scipy import ndimage

    lab, n = ndimage.label(mask, structure=structure)
    return lab, n


def minimum_mapping_unit(mask, min_area_m2: Optional[float] = None, *,
                         min_pixels: Optional[int] = None, transform=None, crs=None,
                         fill_holes: bool = False, connectivity: int = 8,
                         keep_touching_nodata: bool = True, nodata: int = NODATA) -> tuple:
    """
    Remove class patches (and optionally holes) smaller than the minimum
    mapping unit.

    Args:
        mask:       2-D uint8 array: 1 class, 0 background, ``nodata``.
        min_area_m2 / min_pixels: The unit, as an area (needs ``transform``
                    and ``crs``) or a number of pixels.
        fill_holes: Also turn enclosed background patches smaller than the
                    unit into the class.
        connectivity: 8 (default) or 4.
        keep_touching_nodata: Keep patches that touch no data or the edge.

    Returns ``(cleaned, stats)``.
    """
    from scipy import ndimage

    m = np.asarray(mask)
    bad = ~np.isin(m, (0, 1, nodata))
    if bad.any():
        raise ValueError(f"mask holds values other than 0, 1 and {nodata}")
    if (min_area_m2 is None) == (min_pixels is None):
        raise ValueError("give exactly one of min_area_m2 and min_pixels")
    if min_area_m2 is not None:
        if transform is None:
            raise ValueError("min_area_m2 needs the raster's transform (and crs)")
        area = np.broadcast_to(pixel_areas(transform, crs, m.shape), m.shape)
        limit = float(min_area_m2)
    else:
        area = np.ones(m.shape)
        limit = float(min_pixels)
    st = _structure(connectivity)
    nod = m == nodata
    near = ndimage.binary_dilation(nod, structure=st)  # touches no data...
    near[0, :] = near[-1, :] = True  # ...or the raster edge
    near[:, 0] = near[:, -1] = True

    out = m.copy()
    stats = {}
    for value, key in ((1, "patches"), (0, "holes")):
        if value == 0 and not fill_holes:
            continue
        lab, n = _patches(out == value, st)
        if n == 0:
            stats[f"{key}_removed"] = 0
            continue
        sizes = ndimage.sum(area, lab, index=np.arange(1, n + 1))
        touch = ndimage.maximum(near, lab, index=np.arange(1, n + 1)).astype(bool)
        small = sizes < limit
        if value == 0 or keep_touching_nodata:
            # a hole must be enclosed; a patch may continue beyond what was observed
            small &= ~touch
        drop = np.concatenate([[False], small])
        out[drop[lab]] = 1 - value
        stats[f"{key}_removed"] = int(small.sum())
        stats[f"{key}_kept"] = int(n - small.sum())
        stats[f"{key}_pixels_changed"] = int(drop[lab].sum())
    stats.update(unit=limit, unit_kind="m2" if min_area_m2 is not None else "pixels",
                 connectivity=connectivity)
    return out, stats


def morphology(mask, operation: str = "open", radius: int = 1, *, nodata: int = NODATA):
    """
    Binary opening or closing of the class with a disk of ``radius`` pixels.
    No data counts as class for erosion and as background for dilation, so
    it neither eats nor feeds the class; it stays no data.
    """
    from scipy import ndimage

    if operation not in ("open", "close"):
        raise ValueError("operation must be 'open' or 'close'")
    if radius < 1:
        raise ValueError("radius must be at least 1 pixel")
    m = np.asarray(mask)
    nod = m == nodata
    cls = m == 1
    se = disk(radius)

    def erode(x):
        return ndimage.binary_erosion(x | nod, structure=se, border_value=1) & ~nod

    def dilate(x):
        return ndimage.binary_dilation(x & ~nod, structure=se) & ~nod

    res = dilate(erode(cls)) if operation == "open" else erode(dilate(cls))
    out = np.where(nod, nodata, res.astype(m.dtype)).astype(m.dtype)
    return out, {"operation": operation, "radius": radius,
                 "pixels_changed": int((out != m).sum())}
