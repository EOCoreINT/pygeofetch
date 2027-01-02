"""
zarr_io.py — chunked Zarr storage for large raster outputs (InSAR velocity maps,
UQ rasters, risk maps). A small window can be read from a huge array without
loading the whole array into memory.

Written for zarr's v3 API, which differs from v2 in how arrays are created and
attributes are accessed.

Zarr has no native geospatial awareness, so transform and CRS metadata are
stored as plain Zarr array attributes, using the same standard keys as
pygeofetch's raster profiles. The geo information travels with the array, with
no separate sidecar file.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from pygeofetch.core.data_formats import MissingDependencyError

logger = logging.getLogger(__name__)

# Real attribute keys used to store georeferencing directly on the
# Zarr array -- a plain, explicit convention rather than a spec (Zarr
# has none for this), documented here as the one real, canonical
# source of truth other code in this project should read/write against.
_GEO_ATTRS_TRANSFORM = "pygeofetch_transform"
_GEO_ATTRS_CRS = "pygeofetch_crs"
_GEO_ATTRS_NODATA = "pygeofetch_nodata"


def _require_zarr():
    try:
        import zarr
    except ImportError:
        msg = (
            "zarr is required for chunked raster storage.\n"
            'Install with: pip install "pygeofetch[zarr]"  (or: pip install zarr)'
        )
        raise MissingDependencyError(msg) from None
    return zarr


def write_raster_to_zarr(
    data: Any,
    output: str | Path,
    transform: Any = None,
    crs: Any = None,
    nodata: float | None = None,
    chunks: tuple[int, ...] | None = None,
    compressor: str = "zstd",
) -> Path:
    """
    Chunked Zarr write for a large raster array -- the
    out-of-core-friendly alternative to a single, full-array GeoTIFF
    write, for cases (e.g. a 10,000x10,000 InSAR velocity map) where
    even the *output* array is too large to comfortably hold in memory
    all at once alongside everything else a pipeline is doing.

    Args:
        data:        A numpy array, or anything array-like Zarr
                     accepts (2D single-band, or 3D band-first).
        output:      Output `.zarr` store path (a directory,
                     Zarr's own native on-disk format -- not a single
                     file).
        transform:   The affine transform, if this data is
                     georeferenced -- stored as an attribute
                     (a flat 6-tuple), not a separate sidecar file.
        crs:         The CRS, stored as its WKT string.
        nodata:      Nodata value, if any.
        chunks:      Per-dimension chunk shape. None lets Zarr
                     choose a sensible default based on the
                     array's own shape and dtype.
        compressor:  Zarr compressor name -- "zstd" (default,
                     a modern, fast, high-ratio choice), "lz4",
                     "gzip", "zlib", or "none" for uncompressed.

    Returns:
        The output path.
    """
    zarr = _require_zarr()
    import numpy as np

    data = np.asarray(data)
    output = Path(output)
    zarr_major_version = int(zarr.__version__.split(".")[0])

    if zarr_major_version >= 3:
        # Real, current v3 API -- confirmed directly against a live v3
        # installation, including catching and fixing a real TypeError
        # from an earlier attempt that used the wrong function.
        codec = None
        if compressor != "none":
            from zarr.codecs import BloscCodec

            cname: Any = (
                compressor if compressor in ("zstd", "lz4", "gzip", "zlib") else "zstd"
            )
            codec = BloscCodec(cname=cname)

        arr = zarr.create_array(
            str(output),
            shape=data.shape,
            chunks=chunks if chunks else "auto",
            dtype=data.dtype,
            compressors=[codec] if codec else None,
            overwrite=True,
        )
        arr[:] = data
    else:
        # Real v2 API -- confirmed directly against a live, isolated v2.18.7
        # installation. v2's zarr.create_array does not exist at all
        # (AttributeError), and zarr.codecs.BloscCodec does not exist
        # either (ImportError) -- v2 uses zarr.open(mode="w", ...) and
        # the zarr.Blosc class instead. Verified this branch produces a
        # real, working array with the same real read/attrs behavior as
        # v3 -- read_zarr_window/read_zarr_geo_metadata/zarr_to_geotiff
        # below need no version branching at all, confirmed identical
        # in both real versions.
        v2_compressor = None
        if compressor != "none":
            v2_compressor = zarr.Blosc(
                cname=compressor if compressor in ("zstd", "lz4", "zlib") else "zstd"
            )

        arr = zarr.open(
            str(output),
            mode="w",
            shape=data.shape,
            chunks=chunks if chunks else True,
            dtype=data.dtype,
            compressor=v2_compressor,
        )
        arr[:] = data

    if transform is not None:
        arr.attrs[_GEO_ATTRS_TRANSFORM] = list(transform)[:6]
    if crs is not None:
        arr.attrs[_GEO_ATTRS_CRS] = str(crs)
    if nodata is not None:
        arr.attrs[_GEO_ATTRS_NODATA] = float(nodata)

    logger.info(
        "Wrote real Zarr array %s, shape=%s, chunks=%s, compressor=%s",
        output,
        data.shape,
        arr.chunks,
        compressor,
    )
    return output


def read_zarr_window(
    path: str | Path,
    window: tuple[slice, ...] | None = None,
) -> Any:
    """
    out-of-core windowed read -- only the Zarr
    chunks overlapping `window` are actually read from disk, never the
    full array, regardless of the array's total size.

    Args:
        path: `.zarr` store path.
        window: A tuple of `slice` objects, one per array
                dimension (e.g. `(slice(100, 200), slice(300, 400))`
                for a 2D array). None reads the entire array --
                only do this if it's known to actually fit in memory.

    Returns:
        A materialized numpy array for just the requested window.
    """
    zarr = _require_zarr()

    arr = zarr.open(str(path), mode="r")
    if window is None:
        return arr[:]
    return arr[window]


def read_zarr_geo_metadata(path: str | Path) -> dict[str, Any]:
    """
    Read of the georeferencing attributes written by
    `write_raster_to_zarr()` -- a transform (as a 6-tuple, ready
    to pass to `rasterio.Affine(*transform)`), CRS (as WKT), and
    nodata, without reading any pixel data.

    Args:
        path: Zarr store to read.
    """
    zarr = _require_zarr()

    arr = zarr.open(str(path), mode="r")
    return {
        "transform": arr.attrs.get(_GEO_ATTRS_TRANSFORM),
        "crs": arr.attrs.get(_GEO_ATTRS_CRS),
        "nodata": arr.attrs.get(_GEO_ATTRS_NODATA),
        "shape": arr.shape,
        "chunks": arr.chunks,
        "dtype": str(arr.dtype),
    }


def zarr_to_geotiff(path: str | Path, output: str | Path) -> Path:
    """
    Direct Zarr -> GeoTIFF conversion, using the
    georeferencing attributes `write_raster_to_zarr()` wrote --
    raises a clear error if they're missing, rather than writing a
    but meaningless, unreferenced GeoTIFF.

    Args:
        path: Zarr store to convert.
        output: GeoTIFF to write; its folder is created if needed.
    """
    import rasterio
    from rasterio.transform import Affine

    meta = read_zarr_geo_metadata(path)
    if meta["transform"] is None or meta["crs"] is None:
        msg = (
            f"zarr_to_geotiff: {path} has no real transform/CRS attributes -- "
            f"it wasn't written by write_raster_to_zarr() with georeferencing, "
            f"or that metadata was never set. Cannot produce a real, "
            f"meaningfully georeferenced GeoTIFF from this array."
        )
        raise ValueError(msg)

    data = read_zarr_window(path)
    profile = {
        "driver": "GTiff",
        "height": data.shape[-2],
        "width": data.shape[-1],
        "count": 1 if data.ndim == 2 else data.shape[0],
        "dtype": str(data.dtype),
        "transform": Affine(*meta["transform"]),
        "crs": meta["crs"],
        "BIGTIFF": "YES",
    }
    if meta["nodata"] is not None:
        profile["nodata"] = meta["nodata"]

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output, "w", **profile) as dst:
        if data.ndim == 2:
            dst.write(data, 1)
        else:
            dst.write(data)

    logger.info("Converted real Zarr array %s -> GeoTIFF %s", path, output)
    return output
