"""
Multitemporal SAR stacks: composites, the Quegan-Yu filter, flood extent
over time.

Every function puts its inputs on one grid first: the grid of the first
input (or ``like=``). Rasters on another grid are reprojected
(``align="reproject"``, default; backscatter bilinear in linear power,
masks nearest), or refused (``align="strict"``).

* :func:`temporal_composite`: mean, median, min, max or standard deviation
  over time, per pixel, computed in **linear power** whatever the scale of
  the inputs (a mean of dB values is the dB of a geometric mean, biased low
  by up to several dB for speckle). Written in the inputs' scale.
* :func:`quegan_yu`: multitemporal speckle filter (Quegan & Yu 2001,
  IEEE TGRS 39(11)):

      J_k = E[I_k] / N * sum_i I_i / E[I_i]

  where E[.] is the local mean over a ``window`` x ``window`` box. Each date
  keeps its own local mean; speckle is averaged across dates, so N dates of
  independent speckle give about N times the looks, without the spatial
  blur of a larger window.
* :func:`max_extent`, :func:`persistence`: flood masks (1 water, 0 dry,
  255 no data) over time: water on any date, and how often a pixel was
  water among the dates that observed it.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

COMPOSITE_METHODS = ("mean", "median", "min", "max", "std")
MASK_NODATA = 255


def _scale_of(path: Path, input_scale: Optional[str], op: str) -> tuple:
    from pygeofetch.processing.sar import _resolve_input_scale

    scale, source, _ = _resolve_input_scale(path, input_scale, op)
    return scale, source


def _target(paths, like):
    from pygeofetch.processing.grid import grid_of

    return grid_of(like if like is not None else paths[0])


def _profile(path: Path, grid, dtype, nodata, count=1) -> dict:
    import rasterio

    with rasterio.open(path) as src:
        crs = src.crs
    return dict(
        driver="GTiff",
        height=grid.shape[0],
        width=grid.shape[1],
        count=count,
        dtype=dtype,
        crs=grid.crs if grid.crs is not None else crs,
        transform=grid.transform,
        nodata=nodata,
        tiled=True,
        blockxsize=256,
        blockysize=256,
        compress="deflate",
    )


def read_power_stack(
    paths: Sequence,
    *,
    input_scale: Optional[str] = None,
    like=None,
    align: str = "reproject",
    op: str = "stack",
) -> tuple:
    """
    (stack, grid, scales, alignment): float64 (n, h, w) in linear power with
    NaN for no data, on the grid of ``like`` or of the first input.
    """
    from pygeofetch.processing.grid import GridMismatchError, read_on_grid, same_grid

    if align not in ("reproject", "strict"):
        raise ValueError(f"align must be 'reproject' or 'strict', got {align!r}")
    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError(f"{op}: no inputs")
    grid = _target(paths, like)
    stack, scales, alignment = [], [], []
    for p in paths:
        scale, _ = _scale_of(p, input_scale, op)
        scales.append(scale)
        on_grid = same_grid(p, grid)
        if not on_grid and align == "strict":
            raise GridMismatchError(f"{op}: {p.name} is not on the grid of the stack")
        data, _info = read_on_grid(
            p,
            grid,
            resampling="bilinear",
            input_scale="db" if scale == "db" else "linear",
        )
        if scale == "db":
            with np.errstate(over="ignore", invalid="ignore"):
                data = np.power(10.0, data / 10.0)
        elif scale == "amplitude":
            data = data**2
        stack.append(data)
        alignment.append("same grid" if on_grid else "reprojected")
    return np.stack(stack), grid, scales, alignment


def _from_power(p, scale):
    from pygeofetch.processing.sar import _from_power as fp

    return fp(p, scale, np)


def _units(scale):
    return {"linear": "linear power", "amplitude": "amplitude", "db": "dB"}[scale]


def _record(output, operation, parameters, inputs, metadata, extra_outputs=None):
    from pygeofetch.processing import provenance as _provenance
    from pygeofetch.processing.base import ProcessingResult

    return _provenance.record(
        ProcessingResult(
            success=True,
            operation=operation.split(".")[-1],
            input_path=Path(inputs[0][1]) if inputs else None,
            output_path=Path(output),
            metadata=metadata,
        ),
        operation,
        parameters=parameters,
        inputs=inputs,
        extra_outputs=extra_outputs,
    )


def temporal_composite(
    paths: Sequence,
    output,
    method: str = "mean",
    *,
    input_scale: Optional[str] = None,
    out_scale: Optional[str] = None,
    like=None,
    align: str = "reproject",
    min_observations: int = 1,
):
    """
    Per-pixel composite over time of backscatter rasters, in linear power.

    Args:
        method:     ``"mean"``, ``"median"``, ``"min"``, ``"max"`` or ``"std"``.
        input_scale: Scale of all inputs; default each one's UNITS tag.
        out_scale:  Scale of the output; default the first input's.
        min_observations: Pixels seen on fewer dates are no data.

    Returns a ProcessingResult; ``metadata["observations"]`` gives the
    per-date alignment and the range of valid dates per pixel.
    """
    import rasterio

    if method not in COMPOSITE_METHODS:
        raise ValueError(f"method must be one of {COMPOSITE_METHODS}, got {method!r}")
    stack, grid, scales, alignment = read_power_stack(
        paths, input_scale=input_scale, like=like, align=align, op="temporal_composite"
    )
    out_scale = out_scale or scales[0]
    n_obs = np.isfinite(stack).sum(axis=0)
    with np.errstate(invalid="ignore"), _quiet_nan():
        comp = {  # type: ignore[operator]
            "mean": np.nanmean,
            "median": np.nanmedian,
            "min": np.nanmin,
            "max": np.nanmax,
            "std": np.nanstd,
        }[method](stack, axis=0)
    comp[n_obs < max(min_observations, 1)] = np.nan
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out, "w", **_profile(Path(paths[0]), grid, "float32", float("nan"))
    ) as dst:
        dst.write(_from_power(comp, out_scale).astype(np.float32), 1)
        dst.update_tags(
            UNITS=_units(out_scale),
            COMPOSITE=method,
            COMPOSITE_DOMAIN="linear power",
            N_INPUTS=str(len(paths)),
        )
    meta = {
        "method": method,
        "domain": "linear power",
        "output_scale": out_scale,
        "input_scales": scales,
        "alignment": alignment,
        "n_inputs": len(paths),
        "observations_min": int(n_obs.min()),
        "observations_max": int(n_obs.max()),
    }
    return _record(
        out,
        "sar.temporal_composite",
        {
            "method": method,
            "out_scale": out_scale,
            "align": align,
            "min_observations": min_observations,
        },
        [(f"date{i}", p) for i, p in enumerate(paths)],
        meta,
    )


class _quiet_nan:
    """Silence 'All-NaN slice' / 'Mean of empty slice' warnings."""

    def __enter__(self):
        import warnings

        self._w = warnings.catch_warnings()
        self._w.__enter__()
        warnings.simplefilter("ignore", RuntimeWarning)

    def __exit__(self, *exc):
        return self._w.__exit__(*exc)


def _local_mean(img, window):
    """Mean over a window x window box ignoring NaN (normalised convolution)."""
    from scipy import ndimage

    valid = np.isfinite(img)
    s = ndimage.uniform_filter(np.where(valid, img, 0.0), size=window, mode="nearest")
    w = ndimage.uniform_filter(valid.astype(np.float64), size=window, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(w > 1e-9, s / w, np.nan)


def quegan_yu(
    paths: Sequence,
    output_dir,
    *,
    window: int = 7,
    input_scale: Optional[str] = None,
    out_scale: Optional[str] = None,
    like=None,
    align: str = "reproject",
    suffix: str = "_qy",
):
    """
    Quegan-Yu multitemporal filter of a backscatter stack; one output per date.

    Args:
        window:     Local-mean window (odd, pixels).
        out_scale:  Scale of the outputs; default each input's.

    A date's output is no data where its own input is; dates without data at
    a pixel are left out of the sum there (N counts the dates that are valid).
    Returns a ProcessingResult whose ``output_path`` is the first output;
    ``metadata["outputs"]`` lists all of them.
    """
    import rasterio

    if window < 1 or window % 2 == 0:
        raise ValueError("window must be a positive odd number of pixels")
    paths = [Path(p) for p in paths]
    if len(paths) < 2:
        raise ValueError("quegan_yu needs at least two dates")
    stack, grid, scales, alignment = read_power_stack(
        paths, input_scale=input_scale, like=like, align=align, op="quegan_yu"
    )
    means = np.stack([_local_mean(s, window) for s in stack])
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(means > 0, stack / means, np.nan)
    n_valid = np.isfinite(ratio).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        avg = np.where(n_valid > 0, np.nansum(ratio, axis=0) / n_valid, np.nan)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for k, p in enumerate(paths):
        jk = np.where(np.isfinite(stack[k]), means[k] * avg, np.nan)
        sc = out_scale or scales[k]
        o = out_dir / f"{p.stem}{suffix}.tif"
        with rasterio.open(o, "w", **_profile(p, grid, "float32", float("nan"))) as dst:
            dst.write(_from_power(jk, sc).astype(np.float32), 1)
            dst.update_tags(
                UNITS=_units(sc),
                SPECKLE_FILTER="Quegan-Yu 2001",
                QY_WINDOW=str(window),
                QY_DATES=str(len(paths)),
            )
        outputs.append(o)
    meta = {
        "outputs": [str(o) for o in outputs],
        "window": window,
        "n_dates": len(paths),
        "alignment": alignment,
        "input_scales": scales,
    }
    return _record(
        outputs[0],
        "sar.quegan_yu",
        {"window": window, "align": align},
        [(f"date{i}", p) for i, p in enumerate(paths)],
        meta,
        extra_outputs=outputs[1:],
    )


def _mask_stack(paths, like, align, op):
    from pygeofetch.processing.grid import GridMismatchError, read_on_grid, same_grid

    paths = [Path(p) for p in paths]
    if not paths:
        raise ValueError(f"{op}: no inputs")
    grid = _target(paths, like)
    out = []
    for p in paths:
        if not same_grid(p, grid) and align == "strict":
            raise GridMismatchError(f"{op}: {p.name} is not on the grid of the stack")
        m, _ = read_on_grid(p, grid, input_scale="categorical")
        # read_on_grid gives NaN for the nodata value and outside the raster
        m = np.where(np.isfinite(m) & (m != MASK_NODATA), m, np.nan)
        bad = np.isfinite(m) & ~np.isin(m, (0, 1))
        if bad.any():
            raise ValueError(
                f"{op}: {p.name} holds values other than 0, 1 and "
                f"{MASK_NODATA} (no data)"
            )
        out.append(m)
    return np.stack(out), grid, paths


def max_extent(masks: Sequence, output, *, like=None, align: str = "reproject"):
    """Water on any date (1), dry on every date observed (0), never observed (255)."""
    import rasterio

    stack, grid, paths = _mask_stack(masks, like, align, "max_extent")
    seen = np.isfinite(stack).any(axis=0)
    with _quiet_nan():
        wet = np.nanmax(stack, axis=0) == 1
    res = np.where(seen, wet.astype(np.uint8), MASK_NODATA).astype(np.uint8)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out, "w", **_profile(paths[0], grid, "uint8", MASK_NODATA)
    ) as dst:
        dst.write(res, 1)
        dst.update_tags(
            VALUES="1 water on any date, 0 dry on all observed dates, 255 no data",
            N_INPUTS=str(len(paths)),
        )
    meta = {
        "water_pixels": int((res == 1).sum()),
        "dry_pixels": int((res == 0).sum()),
        "nodata_pixels": int((res == MASK_NODATA).sum()),
        "n_inputs": len(paths),
    }
    return _record(
        out,
        "sar.max_extent",
        {"align": align},
        [(f"mask{i}", p) for i, p in enumerate(paths)],
        meta,
    )


def persistence(masks: Sequence, output, *, like=None, align: str = "reproject"):
    """
    How often each pixel was water: band 1 the fraction of the observing
    dates that saw water (float32, NaN if never observed), band 2 the number
    of observing dates, band 3 the number of observed wet dates, band 4
    re-flooded (1 where an observed wet date follows a dry one that
    followed a wet one, in input order; else 0).

    Band 3 counts *observed flooded acquisitions*. It is not a duration of
    inundation: water can come and go between overpasses. Give the masks in
    date order for band 4.
    """
    import rasterio

    stack, grid, paths = _mask_stack(masks, like, align, "persistence")
    n_obs = np.isfinite(stack).sum(axis=0)
    n_wet = np.nansum(stack, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        freq = np.where(n_obs > 0, n_wet / n_obs, np.nan)
    # wet -> dry -> wet along the observed dates (unobserved dates skipped)
    state = np.zeros(stack.shape[1:], np.uint8)  # 0 none yet, 1 wet seen, 2 then dry
    reflood = np.zeros(stack.shape[1:], bool)
    for layer in stack:
        obs = np.isfinite(layer)
        wet = obs & (layer > 0)
        dry = obs & (layer == 0)
        reflood |= wet & (state == 2)
        state = np.where(wet, np.maximum(state, 1), state)
        state = np.where(dry & (state >= 1), 2, state)
        state = np.where(wet & (state == 2), 1, state)
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = n_obs > 0
    with rasterio.open(
        out, "w", **_profile(paths[0], grid, "float32", float("nan"), count=4)
    ) as dst:
        dst.write(freq.astype(np.float32), 1)
        dst.write(np.where(seen, n_obs, np.nan).astype(np.float32), 2)
        dst.write(np.where(seen, n_wet, np.nan).astype(np.float32), 3)
        dst.write(np.where(seen, reflood, np.nan).astype(np.float32), 4)
        dst.set_band_description(1, "water frequency")
        dst.set_band_description(2, "observations")
        dst.set_band_description(3, "observed wet acquisitions")
        dst.set_band_description(4, "re-flooded (wet, dry, wet)")
        dst.update_tags(N_INPUTS=str(len(paths)))
    meta = {
        "n_inputs": len(paths),
        "permanent_pixels": int((freq == 1).sum()),
        "ever_wet_pixels": int((freq > 0).sum()),
        "observed_pixels": int(seen.sum()),
        "reflooded_pixels": int(reflood.sum()),
    }
    return _record(
        out,
        "sar.persistence",
        {"align": align},
        [(f"mask{i}", p) for i, p in enumerate(paths)],
        meta,
    )


def area_series(
    masks: Sequence,
    *,
    labels: Optional[Sequence] = None,
    like=None,
    align: str = "reproject",
):
    """
    Water (or flood) area per date of 1/0/255 masks, in true ground km², with
    the unobserved area of each date. Returns a list of dicts in input order:
    ``label, water_km2, observed_km2, unobserved_km2, unobserved_pct``.

    The series is what each overpass saw; between overpasses water can rise
    again (a second storm) as well as recede, so do not read it as one
    recession curve without checking the dates against the weather.
    """
    from pygeofetch.processing.cleanup import ground_areas

    stack, grid, paths = _mask_stack(masks, like, align, "area_series")
    area = ground_areas(grid.transform, grid.crs, grid.shape) / 1e6
    total = float(area.sum())
    labels = list(labels) if labels is not None else [Path(p).stem for p in paths]
    if len(labels) != len(paths):
        raise ValueError("labels must match the masks")
    rows = []
    for lab, layer in zip(labels, stack):
        obs = np.isfinite(layer)
        wet = obs & (layer == 1)
        o = float(area[obs].sum())
        rows.append(
            {
                "label": lab,
                "water_km2": float(area[wet].sum()),
                "observed_km2": o,
                "unobserved_km2": total - o,
                "unobserved_pct": 100 * (1 - o / total),
            }
        )
    return rows
