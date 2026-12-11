"""
Flood classification from Sentinel-1 backscatter (flood v2).

Inputs are terrain-corrected backscatter rasters (any scale; UNITS tag or
``input_scale``), put on the grid of the post-event image. Thresholds are
found in dB, per image, automatically (split-based,
:mod:`pygeofetch.processing.thresholds`) unless given.

Classes (uint8):

==== ==========================================================================
0    not flooded
1    open flood water: dark after the event, not before, and backscatter
     dropped (``10 log10(post / pre)`` below the change threshold)
2    permanent (pre-existing) water: dark on both dates
3    backscatter increase above ``increase_db`` and not dark (double bounce:
     flooded vegetation or buildings); only with ``detect_increase=True``
4    VV and VH disagree: one polarisation calls the pixel flooded, the other
     not; only with ``disagreement=True`` and both polarisations
255  no data: missing on either date, or flagged in the layover/shadow mask
==== ==========================================================================

Without a pre-event image only "dark" (1) and "not dark" (0) can be told
apart; permanent water cannot.

Dual polarisation: give ``post_vh`` (and ``pre_vh``). Each polarisation is
thresholded on its own; ``combine="both"`` (default) calls a pixel dark (or
its drop significant) only when both agree, which resists wind-roughened
water and dark dry surfaces; ``"either"`` when one is enough; ``"vv"`` or
``"vh"`` to use one.

Speckle: change detection compares two noisy images. On raw 4-look GRD
the dB ratio of an unchanged pixel scatters by about +-3 dB, which costs
about a tenth of the flood (synthetic test) and makes a fixed increase
threshold noisy. Despeckle first (Quegan-Yu across dates, or multilooking);
at 16 looks the same test recovers 99.7 % of the flood at 100 % precision.

Shadow is dark on every date and would read as permanent water; pass the
layover/shadow mask of :func:`client.sar.terrain_correct` (``mask=True``)
as ``layover_shadow_mask`` to set those pixels to no data.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

NOT_FLOODED, FLOOD, PERMANENT, INCREASE, DISAGREE, NODATA = 0, 1, 2, 3, 4, 255
CLASSES = {
    NOT_FLOODED: "not flooded",
    FLOOD: "open flood water",
    PERMANENT: "permanent water",
    INCREASE: "backscatter increase",
    DISAGREE: "VV/VH disagree",
    NODATA: "no data",
}


def _db_on_grid(path, grid, input_scale, op):
    from pygeofetch.sar.multitemporal import read_power_stack

    stack, _, scales, align = read_power_stack(
        [path], input_scale=input_scale, like=grid, op=op
    )
    p = stack[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(p > 0, 10 * np.log10(p), np.nan), scales[0], align[0]


def _auto(values_db, given, tile, what):
    """(threshold, info) from a number or 'auto' (split-based)."""
    from pygeofetch.processing import thresholds as T

    if given != "auto":
        return float(given), {"source": "given", "threshold_db": float(given)}
    try:
        r = T.split_based(values_db, tile=tile)
    except T.NotBimodalError as exc:
        raise T.NotBimodalError(
            f"{what}: no automatic threshold ({exc}). Pass a threshold in dB."
        ) from None
    return r.threshold, {
        "source": "split-based",
        "threshold_db": r.threshold,
        "tiles_used": r.diagnostics["tiles_used"],
        "ashman_d": r.diagnostics.get("ashman_d_mixture"),
    }


def _combine(a, b, how):
    if b is None:
        return a
    return {"both": a & b, "either": a | b, "vv": a, "vh": b}[how]


def flood_classify(
    post,
    output,
    *,
    pre=None,
    post_vh=None,
    pre_vh=None,
    threshold_db="auto",
    threshold_vh_db="auto",
    change_db="auto",
    change_vh_db="auto",
    combine: str = "both",
    detect_increase: bool = False,
    disagreement: bool = False,
    increase_db: float = 3.0,
    layover_shadow_mask=None,
    min_area_m2: Optional[float] = None,
    hand=None,
    hand_max_m: float = 15.0,
    reference_water=None,
    reference_water_min: float = 80.0,
    exclusion_mask=None,
    ratio_output=None,
    ratio_vh_output=None,
    input_scale: Optional[str] = None,
    tile: int = 100,
):
    """
    Classify flooding from post-event (and pre-event) backscatter.

    Args:
        post, pre:      VV (or single-polarisation) backscatter rasters.
        post_vh, pre_vh: VH rasters for dual-polarisation classification.
        threshold_db, threshold_vh_db: Water threshold (dB) of VV / VH, or
                        ``"auto"``. The pre-event image is thresholded on its
                        own; if it holds no water to find a threshold from,
                        the post-event threshold is used for it.
        change_db, change_vh_db: Drop (dB, negative) of
                        ``10 log10(post/pre)`` that counts as a decrease, or
                        ``"auto"`` (split-based on the ratio image).
        combine:        ``"both"``, ``"either"``, ``"vv"`` or ``"vh"``.
        detect_increase, increase_db: Class 3 for rises above ``increase_db``.
        disagreement:   With both polarisations, class 4 where exactly one of
                        them calls the pixel flooded (with ``combine="both"``
                        those pixels are otherwise "not flooded", with
                        ``"either"`` flooded). Marks genuine uncertainty.
        layover_shadow_mask: Mask from terrain correction; non-zero (1, 2, 3)
                        pixels become no data.
        min_area_m2:    Remove patches of classes 1 and 3 smaller than this.
        hand, hand_max_m: Height Above Nearest Drainage raster (m, e.g.
                        ``client.ancillary.get("hand", ...)``); flood (1) higher
                        than ``hand_max_m`` above drainage becomes not flooded.
        reference_water, reference_water_min: Water occurrence raster (%,
                        e.g. JRC GSW ``gsw_occurrence``); flood (1) where water
                        occurs at least ``reference_water_min`` % of the time
                        becomes permanent water (2). Without a pre-event image
                        this is the only way to tell them apart.
        exclusion_mask: Raster whose non-zero pixels are not classified
                        (no data), e.g. made from WorldCover classes.
        ratio_output:   Also write the VV ratio ``10 log10(post/pre)`` (dB).
        ratio_vh_output: Also write the VH ratio (dB).
        tile:           Tile size of the automatic thresholds (pixels).

    Returns a ProcessingResult with class counts, areas and every threshold.
    """
    import rasterio

    from pygeofetch.processing.grid import grid_of, read_on_grid

    if combine not in ("both", "either", "vv", "vh"):
        raise ValueError("combine must be 'both', 'either', 'vv' or 'vh'")
    if combine == "vh" and post_vh is None:
        raise ValueError("combine='vh' needs post_vh")
    if pre_vh is not None and pre is None:
        raise ValueError("pre_vh needs pre")
    if increase_db <= 0:
        raise ValueError("increase_db must be positive")
    post = Path(post)
    grid = grid_of(post)
    use_vh = post_vh is not None and combine != "vv"
    use_vv = combine != "vh"

    post_db, post_scale, _ = _db_on_grid(post, grid, input_scale, "flood_classify")
    valid = np.isfinite(post_db)
    thr = {}
    alignment = {"post": "same grid"}

    def dark_of(img_db, given, name):
        t, info = _auto(img_db, given, tile, name)
        thr[name] = info
        return img_db < t, t

    dark_vv = dark_vh = None
    if use_vv:
        dark_vv, t_vv = dark_of(post_db, threshold_db, "post_vv")
    post_vh_db = None
    if use_vh:
        post_vh_db, _, alignment["post_vh"] = _db_on_grid(
            Path(post_vh), grid, input_scale, "flood_classify"
        )
        valid &= np.isfinite(post_vh_db)
        dark_vh, t_vh = dark_of(post_vh_db, threshold_vh_db, "post_vh")
    dark_post = _combine(dark_vv, dark_vh, combine) if use_vv else dark_vh

    classes = np.full(post_db.shape, NOT_FLOODED, np.uint8)
    ratio_vv = None
    if pre is not None:
        pre_db, _, alignment["pre"] = _db_on_grid(
            Path(pre), grid, input_scale, "flood_classify"
        )
        valid &= np.isfinite(pre_db)
        ratio_vv = post_db - pre_db

        def pre_dark(img_db, given, t_post, name):
            from pygeofetch.processing import thresholds as T

            if given != "auto":
                thr[name] = {"source": "given", "threshold_db": float(given)}
                return img_db < float(given)
            try:
                r = T.split_based(img_db, tile=tile)
                thr[name] = {"source": "split-based", "threshold_db": r.threshold}
                return img_db < r.threshold
            except T.NotBimodalError:
                thr[name] = {
                    "source": "post-event threshold (pre-event image has no "
                    "separable water)",
                    "threshold_db": t_post,
                }
                return img_db < t_post

        def decrease_of(ratio, given, name):
            t, info = _auto(ratio, given, tile, name)
            if t >= 0:
                raise ValueError(
                    f"{name}: change threshold {t:.2f} dB is not a decrease; "
                    "pass a negative change threshold"
                )
            thr[name] = info
            return ratio < t, ratio

        dec_vv = dark_pre_vv = dec_vh = dark_pre_vh = None
        if use_vv:
            dark_pre_vv = pre_dark(pre_db, threshold_db, t_vv, "pre_vv")
            dec_vv, _ = decrease_of(ratio_vv, change_db, "change_vv")
        if use_vh:
            if pre_vh is None:
                raise ValueError("dual-polarisation change detection needs pre_vh")
            pre_vh_db, _, alignment["pre_vh"] = _db_on_grid(
                Path(pre_vh), grid, input_scale, "flood_classify"
            )
            valid &= np.isfinite(pre_vh_db)
            dark_pre_vh = pre_dark(pre_vh_db, threshold_vh_db, t_vh, "pre_vh")
            dec_vh, _ = decrease_of(post_vh_db - pre_vh_db, change_vh_db, "change_vh")
        if use_vv:
            dark_pre = _combine(dark_pre_vv, dark_pre_vh, combine)
            decrease = _combine(dec_vv, dec_vh, combine)
        else:
            dark_pre, decrease = dark_pre_vh, dec_vh
        classes[dark_post & dark_pre] = PERMANENT
        classes[dark_post & ~dark_pre & decrease] = FLOOD
        if disagreement and use_vv and use_vh:
            f_vv = dark_vv & ~dark_pre_vv & dec_vv  # type: ignore[operator]
            f_vh = dark_vh & ~dark_pre_vh & dec_vh  # type: ignore[operator]
            classes[(f_vv ^ f_vh) & (classes != PERMANENT)] = DISAGREE
        ratio_vh = post_vh_db - pre_vh_db if use_vh else None
        if detect_increase:
            rise = ratio_vv if use_vv else post_vh_db - pre_vh_db
            classes[(rise > increase_db) & ~dark_post] = INCREASE  # type: ignore[operator]
            thr["increase"] = {"source": "given", "threshold_db": float(increase_db)}
    else:
        if detect_increase:
            raise ValueError("detect_increase needs a pre-event image")
        classes[dark_post] = FLOOD
        ratio_vh = None
        if disagreement and use_vv and use_vh:
            classes[dark_vv ^ dark_vh] = DISAGREE  # type: ignore[operator]

    if disagreement and not (use_vv and use_vh):
        raise ValueError(
            "disagreement needs both polarisations (post_vh, combine not 'vv'/'vh')"
        )

    masked = 0
    if layover_shadow_mask is not None:
        m, _ = read_on_grid(Path(layover_shadow_mask), grid, input_scale="categorical")
        geom_bad = np.isfinite(m) & (m > 0) & (m != 255)
        masked = int((geom_bad & valid).sum())
        valid &= ~geom_bad
    applied = {}
    if exclusion_mask is not None:
        ex, _ = read_on_grid(Path(exclusion_mask), grid, input_scale="categorical")
        ex_bad = np.isfinite(ex) & (ex != 0)
        applied["exclusion_mask_pixels"] = int((ex_bad & valid).sum())
        valid &= ~ex_bad
    classes[~valid] = NODATA
    if hand is not None:
        hv, _ = read_on_grid(
            Path(hand), grid, resampling="bilinear", input_scale="linear"
        )
        high = (classes == FLOOD) & np.isfinite(hv) & (hv > hand_max_m)
        classes[high] = NOT_FLOODED
        applied["hand_removed_pixels"] = int(high.sum())
    if reference_water is not None:
        rw, _ = read_on_grid(Path(reference_water), grid, input_scale="categorical")
        perm = (
            (classes == FLOOD)
            & np.isfinite(rw)
            & (rw >= reference_water_min)
            & (rw <= 100)
        )
        classes[perm] = PERMANENT
        applied["reference_water_pixels"] = int(perm.sum())

    cleanup = None
    if min_area_m2:
        from pygeofetch.processing.cleanup import minimum_mapping_unit

        cleanup = {}
        for cls in (FLOOD, INCREASE):
            if not (classes == cls).any():
                continue
            m = np.where(classes == NODATA, 255, (classes == cls).astype(np.uint8))
            cleaned, cleanup[CLASSES[cls]] = minimum_mapping_unit(
                m, min_area_m2, transform=grid.transform, crs=grid.crs
            )
            classes[(classes == cls) & (cleaned == 0)] = NOT_FLOODED

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(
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
    )
    legend = ", ".join(f"{k} {v}" for k, v in CLASSES.items())
    with rasterio.open(out, "w", **prof) as dst:
        dst.write(classes, 1)
        dst.update_tags(CLASSES=legend, THRESHOLDS=str(thr), COMBINE=combine)
    extra = []
    if ratio_output is not None and ratio_vv is not None:
        rp = Path(ratio_output)
        with rasterio.open(
            rp, "w", **dict(prof, dtype="float32", nodata=float("nan"), predictor=3)
        ) as dst:
            dst.write(np.where(valid, ratio_vv, np.nan).astype(np.float32), 1)
            dst.update_tags(UNITS="dB", QUANTITY="10 log10(post / pre)")
        extra.append(rp)
    if ratio_vh_output is not None and ratio_vh is not None:
        rp = Path(ratio_vh_output)
        with rasterio.open(
            rp, "w", **dict(prof, dtype="float32", nodata=float("nan"), predictor=3)
        ) as dst:
            dst.write(np.where(valid, ratio_vh, np.nan).astype(np.float32), 1)
            dst.update_tags(UNITS="dB", QUANTITY="10 log10(post / pre), VH")
        extra.append(rp)

    from pygeofetch.processing.cleanup import ground_areas

    area = ground_areas(grid.transform, grid.crs, grid.shape)
    counts = {CLASSES[k]: int((classes == k).sum()) for k in CLASSES}
    areas_km2 = {CLASSES[k]: float(area[classes == k].sum() / 1e6) for k in CLASSES}
    meta = {
        "classes": counts,
        "area_km2": areas_km2,
        "thresholds": thr,
        "combine": combine,
        "alignment": alignment,
        "input_scale": post_scale,
        "layover_shadow_masked_pixels": masked,
        "mmu": cleanup,
        "masks": applied,
        "ratio_output": (
            str(ratio_output)
            if ratio_output is not None and ratio_vv is not None
            else None
        ),
        "ratio_vh_output": (
            str(ratio_vh_output)
            if ratio_vh_output is not None and ratio_vh is not None
            else None
        ),
        "no_data_km2": areas_km2["no data"],
        "disagreement": disagreement,
    }
    logger.info(
        "Flood classification: %.3f km² flood, %.3f km² permanent water → %s",
        areas_km2["open flood water"],
        areas_km2["permanent water"],
        out.name,
    )

    from pygeofetch.processing import provenance as _provenance
    from pygeofetch.processing.base import ProcessingResult

    inputs = [("post", post)] + [
        (r, Path(p))
        for r, p in (
            ("pre", pre),
            ("post_vh", post_vh),
            ("pre_vh", pre_vh),
            ("layover_shadow_mask", layover_shadow_mask),
            ("hand", hand),
            ("reference_water", reference_water),
            ("exclusion_mask", exclusion_mask),
        )
        if p is not None
    ]
    return _provenance.record(
        ProcessingResult(
            success=True,
            operation="flood_classify",
            input_path=post,
            output_path=out,
            metadata=meta,
        ),
        "sar.flood_classify",
        parameters={
            "threshold_db": threshold_db,
            "threshold_vh_db": threshold_vh_db,
            "change_db": change_db,
            "change_vh_db": change_vh_db,
            "combine": combine,
            "detect_increase": detect_increase,
            "increase_db": increase_db,
            "min_area_m2": min_area_m2,
            "tile": tile,
            "hand_max_m": hand_max_m,
            "disagreement": disagreement,
            "reference_water_min": reference_water_min,
        },
        inputs=inputs,
        ancillary={"thresholds": thr},
        extra_outputs=extra,
    )


def flood_sensitivity(
    post,
    pre=None,
    *,
    change_db: Sequence = (-2.0, -3.0, -4.0),
    absolute_db: Sequence = (-15.0, -17.0, -20.0),
    auto: Sequence = ("otsu", "otsu_kstd", "ki", "split"),
    k: float = 1.0,
    spread: str = "low",
    exclude: Sequence = (),
    output_csv=None,
    input_scale: Optional[str] = None,
    tile: int = 100,
):
    """
    Flooded area under many thresholds, to show how much the result depends
    on the choice (one rule per row, nothing else changes):

    * ``change`` rows: flooded where ``10 log10(post/pre) < c`` (needs ``pre``);
    * ``absolute`` rows: new water where ``post < t`` and ``pre >= t``
      (without ``pre``: ``post < t``);
    * ``auto`` rows: as ``absolute``, with ``t`` found from the post image by
      ``otsu``, ``otsu_kstd`` (``k``, ``spread``), ``ki`` or ``split``.
      Methods that find no threshold are reported with the reason.

    ``exclude``: rasters whose non-zero pixels are left out (layover/shadow,
    permanent water, slope...). Areas are true ground areas; each row gives
    flooded km², its share of the whole grid and of the observable part, and
    the unobservable share (no data on either date plus exclusions).

    Returns a ProcessingResult (no raster) with ``metadata["rows"]``, the
    spread of the flooded area and the bimodality of the post image.
    """
    import csv

    from pygeofetch.processing import thresholds as T
    from pygeofetch.processing.base import ProcessingResult
    from pygeofetch.processing.cleanup import ground_areas
    from pygeofetch.processing.grid import grid_of, read_on_grid

    post = Path(post)
    grid = grid_of(post)
    post_db, _, _ = _db_on_grid(post, grid, input_scale, "flood_sensitivity")
    valid = np.isfinite(post_db)
    pre_db = None
    if pre is not None:
        pre_db, _, _ = _db_on_grid(Path(pre), grid, input_scale, "flood_sensitivity")
        valid &= np.isfinite(pre_db)
    for m in exclude:
        ex, _ = read_on_grid(Path(m), grid, input_scale="categorical")
        valid &= ~(np.isfinite(ex) & (ex != 0))
    area = ground_areas(grid.transform, grid.crs, grid.shape) / 1e6
    total, observable = float(area.sum()), float(area[valid].sum())
    unobs = 100 * (1 - observable / total)
    rows = []

    def row(family, method, thr, flooded, note=""):
        km2 = float(area[flooded & valid].sum()) if flooded is not None else None
        rows.append(
            {
                "family": family,
                "method": method,
                "threshold_db": None if thr is None else round(float(thr), 3),
                "flooded_km2": None if km2 is None else round(km2, 4),
                "pct_of_grid": None if km2 is None else round(100 * km2 / total, 3),
                "pct_of_observable": (
                    None
                    if km2 is None or observable == 0
                    else round(100 * km2 / observable, 3)
                ),
                "unobservable_pct": round(unobs, 3),
                "note": note,
            }
        )

    def new_water(t):
        return (post_db < t) & ((pre_db >= t) if pre_db is not None else True)

    if pre_db is not None:
        ratio = post_db - pre_db
        for c in change_db:
            if c >= 0:
                raise ValueError(f"change threshold {c} is not a decrease")
            row("change", f"fixed {c:g} dB", c, ratio < c)
    for t in absolute_db:
        row("absolute", f"fixed {t:g} dB", t, new_water(t))
    vals = np.where(valid, post_db, np.nan)
    bim = T.bimodality(vals)
    for m in auto:
        try:
            if m == "split":
                t = T.split_based(vals, tile=tile).threshold
            else:
                t = T.threshold(vals, m, k=k, spread=spread).threshold
        except T.NotBimodalError as exc:
            row("auto", m, None, None, f"no threshold: {exc}")
            continue
        note = f"k={k:g}, spread={spread}" if m == "otsu_kstd" else ""
        if m == "otsu" and not bim["admissible"]:
            note = "global histogram not bimodal enough (see bimodality)"
        row("auto", m, t, new_water(t), note)
    got = [r["flooded_km2"] for r in rows if r["flooded_km2"] is not None]
    spread_km2 = (
        {
            "min": min(got),
            "max": max(got),
            "range": max(got) - min(got),
            "relative_range": (max(got) - min(got)) / max(np.median(got), 1e-12),
        }
        if got
        else None
    )
    if output_csv is not None:
        out = Path(output_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    meta = {
        "rows": rows,
        "spread_km2": spread_km2,
        "grid_km2": total,
        "observable_km2": observable,
        "unobservable_pct": unobs,
        "bimodality": {k_: v for k_, v in bim.items() if k_ != "mixture"},
        "n_methods": len(rows),
    }
    return ProcessingResult(
        success=True,
        operation="flood_sensitivity",
        input_path=post,
        output_path=Path(output_csv) if output_csv else None,
        metadata=meta,
    )
