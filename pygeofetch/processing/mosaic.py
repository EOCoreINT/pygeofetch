"""
Mosaic of rasters covering different areas (AUDIT.md P5.3).

``client.preprocess.mosaic`` used to be a bare ``rasterio.merge``. Inputs in
another CRS were placed as if their coordinates were in the first input's
CRS; dB inputs were summed as dB; and sources without a nodata value
(Sentinel-1 GRD borders are zeros) overwrote real data in the overlaps.

Here every input is warped onto one output grid: the first input's CRS and
pixel size by default, its grid origin, the union of all footprints. Then
they are combined per pixel:

=========  =================================================================
``first``  first valid value wins (input order)
``last``   last valid value wins
``min``    minimum of the valid values
``max``    maximum of the valid values
``mean``   mean of the valid values (overlaps averaged)
``sum``    sum of the valid values
=========  =================================================================

Backscatter tagged (or given) as dB or amplitude is warped and combined in
linear power and written back in its scale; ``"categorical"`` inputs are
warped by nearest neighbour only. The output declares its nodata (NaN for
float outputs).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

METHODS = ("first", "last", "min", "max", "mean", "sum")


def _target_grid(srcs, crs, resolution):
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds

    first = srcs[0]
    dst_crs = first.crs if crs is None else crs
    if resolution is None:
        if dst_crs == first.crs:
            res = (abs(first.transform.a), abs(first.transform.e))
        else:
            raise ValueError(
                "give resolution= when the output CRS differs from the first input's"
            )
    else:
        res = (resolution, resolution) if np.isscalar(resolution) else tuple(resolution)
    bounds = [
        (
            transform_bounds(s.crs, dst_crs, *s.bounds, densify_pts=21)
            if s.crs != dst_crs
            else tuple(s.bounds)
        )
        for s in srcs
    ]
    w = min(b[0] for b in bounds)
    s_ = min(b[1] for b in bounds)
    e = max(b[2] for b in bounds)
    n = max(b[3] for b in bounds)
    # snap to the first input's grid origin when it is the reference grid
    if dst_crs == first.crs and resolution is None:
        ox, oy = first.transform.c, first.transform.f
        w = ox + np.floor((w - ox) / res[0] + 1e-9) * res[0]
        n = oy - np.floor((oy - n) / res[1] + 1e-9) * res[1]
    width = int(np.ceil((e - w) / res[0] - 1e-9))
    height = int(np.ceil((n - s_) / res[1] - 1e-9))
    return dst_crs, from_origin(w, n, res[0], res[1]), width, height


def mosaic_rasters(
    inputs: Sequence,
    output,
    method: str = "first",
    *,
    input_scale: Optional[str] = None,
    resampling: str = "nearest",
    crs=None,
    resolution=None,
    src_nodata=None,
    align: str = "reproject",
):
    """
    Mosaic ``inputs`` into ``output``.

    Args:
        method:      See the module table.
        input_scale: ``"db"``, ``"amplitude"``, ``"linear"``, ``"categorical"``;
                     default each input's UNITS tag (untagged: as they are).
        resampling:  For inputs off the output grid: ``"nearest"`` (default,
                     keeps values) or ``"bilinear"``/``"cubic"`` (done in
                     power for backscatter). Categorical inputs: nearest.
        crs, resolution: Output CRS and pixel size (default the first input's).
        src_nodata:  Value treated as no data in inputs that declare none
                     (e.g. 0 for Sentinel-1 GRD borders).
        align:       ``"reproject"`` (default) or ``"strict"``: refuse inputs
                     in another CRS or off the first input's pixel grid.
    """
    import rasterio
    from rasterio.vrt import WarpedVRT

    from pygeofetch.processing import provenance as _provenance
    from pygeofetch.processing.base import ProcessingResult
    from pygeofetch.processing.grid import _resampling_enum, scale_from_tags

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if align not in ("reproject", "strict"):
        raise ValueError("align must be 'reproject' or 'strict'")
    paths = [Path(p) for p in inputs]
    if not paths:
        raise ValueError("no inputs")
    srcs = [rasterio.open(p) for p in paths]
    try:
        counts = {s.count for s in srcs}
        if len(counts) != 1:
            raise ValueError(f"inputs have different band counts: {sorted(counts)}")
        if any(s.crs is None for s in srcs):
            raise ValueError("every input needs a CRS")
        scales = [(input_scale or scale_from_tags(p) or "as is") for p in paths]
        scales = [s.lower() if isinstance(s, str) else s for s in scales]
        if len(set(scales)) != 1:
            raise ValueError(
                f"inputs are on different scales: {dict(zip(map(str, paths), scales))}"
            )
        scale = scales[0]
        categorical = scale == "categorical"
        if categorical and method in ("mean", "sum"):
            raise ValueError(f"method {method!r} is meaningless for categorical inputs")
        dst_crs, dst_tr, width, height = _target_grid(srcs, crs, resolution)
        off = []
        for s in srcs:
            same = (
                s.crs == dst_crs
                and np.allclose([s.transform.a, s.transform.e], [dst_tr.a, dst_tr.e])
                and abs(((s.transform.c - dst_tr.c) / dst_tr.a) % 1) < 1e-6
                and abs(((s.transform.f - dst_tr.f) / dst_tr.e) % 1) < 1e-6
            )
            off.append(not same)
        if align == "strict" and any(off):
            bad = [str(p) for p, o in zip(paths, off) if o]
            raise ValueError(
                f"inputs not on the first input's grid (align='strict'): {bad}"
            )
        rs = _resampling_enum("nearest" if categorical else resampling)
        nb = srcs[0].count
        acc = np.full((nb, height, width), np.nan)
        n_obs = np.zeros((nb, height, width), np.int32)
        for s in srcs:
            nd = s.nodata if s.nodata is not None else src_nodata
            # warp in power when resampling backscatter that is not linear
            with WarpedVRT(
                s,
                crs=dst_crs,
                transform=dst_tr,
                width=width,
                height=height,
                resampling=_resampling_enum("nearest"),
                src_nodata=nd,
                nodata=np.nan,
                dtype="float64",
            ) as v:
                if rs.name != "nearest" and scale in ("db", "amplitude"):
                    raw = s.read().astype(np.float64)
                    if nd is not None:
                        raw[raw == nd] = np.nan
                    pw = _power(raw, scale)
                    data = np.full((nb, height, width), np.nan)
                    from rasterio.warp import reproject

                    for b in range(nb):
                        reproject(
                            pw[b],
                            data[b],
                            src_transform=s.transform,
                            src_crs=s.crs,
                            src_nodata=np.nan,
                            dst_transform=dst_tr,
                            dst_crs=dst_crs,
                            dst_nodata=np.nan,
                            resampling=rs,
                        )
                else:
                    if rs.name == "nearest":
                        data = v.read()
                    else:
                        with WarpedVRT(
                            s,
                            crs=dst_crs,
                            transform=dst_tr,
                            width=width,
                            height=height,
                            resampling=rs,
                            src_nodata=nd,
                            nodata=np.nan,
                            dtype="float64",
                        ) as v2:
                            data = v2.read()
                    if nd is not None:
                        data[data == nd] = np.nan
                    if scale in ("db", "amplitude"):
                        data = _power(data, scale)
            ok = np.isfinite(data)
            if method == "first":
                put = ok & ~np.isfinite(acc)
                acc[put] = data[put]
            elif method == "last":
                acc[ok] = data[ok]
            elif method in ("min", "max"):
                f = np.fmin if method == "min" else np.fmax
                acc = f(acc, data)
            else:  # mean, sum
                acc = np.where(ok, np.nan_to_num(acc) + data, acc)
            n_obs += ok
        if method == "mean":
            with np.errstate(invalid="ignore"):
                acc = np.where(n_obs > 0, acc / np.maximum(n_obs, 1), np.nan)
        if scale in ("db", "amplitude"):
            acc = _unpower(acc, scale)
        dtype0 = srcs[0].dtypes[0]
        float_out = (
            method == "mean"
            or scale in ("db", "amplitude")
            or np.issubdtype(np.dtype(dtype0), np.floating)
        )
        prof = dict(
            driver="GTiff",
            height=height,
            width=width,
            count=nb,
            crs=dst_crs,
            transform=dst_tr,
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="deflate",
        )
        if float_out:
            out_dtype = "float32" if np.dtype(dtype0).itemsize <= 4 else "float64"
            nd0 = srcs[0].nodata
            keep_nd = (
                nd0 is not None
                and np.isfinite(nd0)
                and method != "mean"
                and scale not in ("db", "amplitude")
                and np.issubdtype(np.dtype(dtype0), np.floating)
            )
            prof.update(dtype=out_dtype, nodata=nd0 if keep_nd else float("nan"))
            arr = (np.where(np.isfinite(acc), acc, nd0) if keep_nd else acc).astype(
                out_dtype
            )
        else:
            fill = (
                srcs[0].nodata
                if srcs[0].nodata is not None
                else (src_nodata if src_nodata is not None else 0)
            )
            if method == "sum":
                info = np.iinfo(np.dtype(dtype0))
                if np.nanmax(np.where(np.isfinite(acc), acc, 0), initial=0) > info.max:
                    dtype0 = "float64"
            prof.update(dtype=dtype0, nodata=fill)
            arr = np.where(np.isfinite(acc), acc, fill).astype(dtype0)
        tags = srcs[0].tags()
        descriptions = srcs[0].descriptions
    finally:
        for s in srcs:
            s.close()
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(arr)
        keep = {
            k: v for k, v in tags.items() if k in ("UNITS", "CALIBRATION", "QUANTITY")
        }
        if keep:
            dst.update_tags(**keep)
        for i, d in enumerate(descriptions, 1):
            if d:
                dst.set_band_description(i, d)
    meta = {
        "n_inputs": len(paths),
        "method": method,
        "input_scale": scale,
        "domain": "linear power" if scale in ("db", "amplitude") else "as is",
        "reprojected_inputs": [str(p) for p, o in zip(paths, off) if o],
        "crs": str(dst_crs),
        "shape": (height, width),
        "valid_fraction": float(np.isfinite(acc).mean()),
    }
    logger.info("Mosaicked %d rasters (%s) → %s", len(paths), method, out)
    return _provenance.record(
        ProcessingResult(
            success=True,
            operation=f"mosaic:{method}",
            output_path=out,
            input_path=paths[0],
            metadata=meta,
        ),
        "preprocess.mosaic",
        parameters={
            "method": method,
            "input_scale": input_scale,
            "resampling": resampling,
            "crs": str(crs) if crs else None,
            "resolution": resolution,
            "src_nodata": src_nodata,
            "align": align,
        },
        inputs=[("input", p) for p in paths],
    )


def _power(x, scale):
    if scale == "db":
        return 10 ** (x / 10)
    if scale == "amplitude":
        return x**2
    return x


def _unpower(p, scale):
    with np.errstate(divide="ignore", invalid="ignore"):
        if scale == "db":
            return np.where(p > 0, 10 * np.log10(p), np.nan)
        if scale == "amplitude":
            return np.sqrt(p)
    return p
