"""
Grid comparison and domain-aware collocation (snap-to-grid) for rasters.

Two rasters are on the same grid when their CRS, affine transform and shape
agree. Comparing shapes alone is not enough: two rasters of identical shape
can cover different ground, and resampling one to the other's shape then
misregisters every pixel without any error.

Resampling respects the data domain (see the SAR domain rule in the docs):

* ``"db"``          values are converted to linear power, resampled, and
                    converted back, so interpolation averages power, not dB;
* ``"linear"``      values are resampled as they are;
* ``"categorical"`` class codes / masks, always nearest neighbour.

Invalid pixels (NaN or the declared nodata) are excluded from interpolation
and come out as NaN; pixels outside the source footprint are NaN too.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pygeofetch.processing.base import _require_numpy, _require_rasterio

INPUT_SCALES = ("db", "linear", "categorical")

# Values a raster's UNITS tag may carry (GRDExtractor.extract_sigma0 writes
# "dB" or "linear power").
_UNITS_TO_SCALE = {"db": "db", "linear power": "linear", "linear": "linear"}


class GridMismatchError(ValueError):
    """Two rasters are not on the same grid and cannot be aligned as asked."""


@dataclass(frozen=True)
class GridSpec:
    """CRS, affine transform and (height, width) of a raster."""

    crs: Any
    transform: Any
    shape: tuple

    @property
    def georeferenced(self) -> bool:
        return self.crs is not None and not self.transform.is_identity

    def describe(self) -> str:
        crs = self.crs.to_string() if self.crs is not None else "no CRS"
        t = self.transform
        return (
            f"{crs}, shape {self.shape}, origin ({t.c:.6g}, {t.f:.6g}), "
            f"pixel ({t.a:.6g}, {t.e:.6g})"
        )


def grid_of(source: Any) -> GridSpec:
    """GridSpec of a path, an open rasterio dataset, or a profile dict."""
    if isinstance(source, GridSpec):
        return source
    if isinstance(source, dict):
        return GridSpec(
            source.get("crs"),
            source["transform"],
            (int(source["height"]), int(source["width"])),
        )
    if hasattr(source, "transform") and hasattr(source, "height"):
        return GridSpec(source.crs, source.transform, (source.height, source.width))
    rasterio = _require_rasterio()
    with rasterio.open(Path(source)) as src:
        return GridSpec(src.crs, src.transform, (src.height, src.width))


def same_grid(a: Any, b: Any, tolerance_px: float = 1e-3) -> bool:
    """True if ``a`` and ``b`` share CRS, shape and transform.

    The transform is compared to ``tolerance_px`` of a pixel, which absorbs
    floating-point noise in origins written by different tools.
    """
    ga, gb = grid_of(a), grid_of(b)
    if ga.shape != gb.shape:
        return False
    if (ga.crs is None) != (gb.crs is None):
        return False
    if ga.crs is not None and ga.crs != gb.crs:
        return False
    ta, tb = ga.transform, gb.transform
    px = max(abs(ta.a), abs(ta.e), 1e-12)
    coeffs_a = (ta.a, ta.b, ta.c, ta.d, ta.e, ta.f)
    coeffs_b = (tb.a, tb.b, tb.c, tb.d, tb.e, tb.f)
    return all(abs(x - y) <= tolerance_px * px for x, y in zip(coeffs_a, coeffs_b))


def scale_from_tags(path: str | Path) -> str | None:
    """``"db"`` / ``"linear"`` from a raster's UNITS tag, else None."""
    rasterio = _require_rasterio()
    with rasterio.open(Path(path)) as src:
        units = (src.tags().get("UNITS") or "").strip().lower()
    return _UNITS_TO_SCALE.get(units)


def _resampling_enum(name: str):
    from rasterio.enums import Resampling

    try:
        return Resampling[name]
    except KeyError:
        raise ValueError(f"Unknown resampling method: {name!r}") from None


def read_on_grid(
    path: str | Path,
    like: Any,
    *,
    band: int = 1,
    resampling: str = "bilinear",
    input_scale: str | None = None,
) -> tuple[Any, dict]:
    """
    Read one band of ``path`` resampled onto the grid of ``like``.

    Args:
        path:        Raster to read.
        like:        Target grid: a path, open dataset, profile or GridSpec.
        band:        1-based band index.
        resampling:  rasterio resampling name for continuous data
                     (``"bilinear"`` default, ``"cubic"``, ``"average"``, ...).
                     Ignored for ``input_scale="categorical"`` (nearest).
        input_scale: ``"db"``, ``"linear"`` or ``"categorical"``. If None it is
                     read from the raster's UNITS tag; if there is no tag and
                     the method is not nearest, a ValueError is raised rather
                     than guessing.

    Returns:
        ``(array, info)``: float64 array on the target grid with NaN for
        invalid/outside pixels, and a dict describing what was done.

    Raises:
        GridMismatchError: the grids differ and at least one is not
        georeferenced, so there is no defined way to align them.
    """
    np = _require_numpy()
    rasterio = _require_rasterio()
    from rasterio.warp import reproject

    target = grid_of(like)
    path = Path(path)

    with rasterio.open(path) as src:
        source = grid_of(src)
        data = src.read(band).astype(np.float64)
        nodata = src.nodata

    valid = np.isfinite(data)
    if nodata is not None and np.isfinite(nodata):
        valid &= data != float(nodata)
    data[~valid] = np.nan

    if same_grid(source, target):
        return data, {"resampled": False, "input_scale": input_scale}

    if not (source.georeferenced and target.georeferenced):
        raise GridMismatchError(
            f"{path.name} is not on the target grid and cannot be reprojected "
            f"because at least one raster has no georeferencing.\n"
            f"  source: {source.describe()}\n  target: {target.describe()}"
        )

    scale_source = "argument"
    if input_scale is None:
        input_scale = scale_from_tags(path)
        scale_source = "UNITS tag"
    if input_scale is None and resampling != "nearest":
        raise ValueError(
            f"{path.name}: cannot tell whether values are dB or linear (no UNITS "
            f"tag). Pass input_scale='db', 'linear' or 'categorical' so "
            f"'{resampling}' resampling interpolates in the right domain."
        )
    if input_scale is not None and input_scale not in INPUT_SCALES:
        raise ValueError(
            f"input_scale must be one of {INPUT_SCALES}, got {input_scale!r}"
        )

    method = "nearest" if input_scale == "categorical" else resampling
    work = data
    if input_scale == "db" and method != "nearest":
        with np.errstate(invalid="ignore", over="ignore"):
            work = np.power(10.0, data / 10.0)

    out = np.full(target.shape, np.nan, dtype=np.float64)
    reproject(
        source=work,
        destination=out,
        src_transform=source.transform,
        src_crs=source.crs,
        src_nodata=np.nan,
        dst_transform=target.transform,
        dst_crs=target.crs,
        dst_nodata=np.nan,
        resampling=_resampling_enum(method),
    )

    if input_scale == "db" and method != "nearest":
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(out > 0, 10.0 * np.log10(out), np.nan)

    return out, {
        "resampled": True,
        "resampling": method,
        "input_scale": input_scale,
        "input_scale_source": scale_source,
        "source_grid": source.describe(),
        "target_grid": target.describe(),
    }
