"""
Pipeline 5: Vegetation Health + Sub-Canopy Disturbance Monitoring.

Combines optical NDVI trend (vegetation health/canopy greenness)
with SAR interferometric coherence (ground-level phase stability)
to catch something neither sensor reliably does alone: disturbance
happening *under* a forest canopy that's still visually intact from
above.

The physical reasoning: optical sensors see the top of the
canopy. Selective logging, understory clearing, or early-stage
construction under a still-standing canopy can leave the visible
crown largely unchanged (a small or nonexistent NDVI drop), while the
ground-level disturbance is severe enough to decorrelate SAR
phase almost immediately (SAR coherence loss doesn't require visible
change from above -- it only requires the physical scatterers within
each resolution cell to have moved or changed between the two
acquisitions). Distinguishing "both dropped" (visible disturbance,
canopy loss) from "only coherence dropped" (sub-canopy disturbance,
but currently invisible from above) is the actual, value
this pipeline adds over either sensor's disturbance detection alone.

Reuses `pygeofetch.utils.sar_math.estimate_interferometric_coherence`
(the same canonical coherence formula
`pygeofetch.sar.pipelines.coherence_disturbance_pipeline` and
`client.sar.coherence()` both already use) rather than a third,
independent implementation.
"""

from __future__ import annotations

import logging
from pathlib import Path

from pygeofetch.sar.pipelines import PipelineResult

logger = logging.getLogger("pygeofetch.multisensor.vegetation_disturbance")

# Real classification codes, documented explicitly rather than left as
# unexplained integers in the output raster.
CLASS_NO_DISTURBANCE = 0
CLASS_VISIBLE_DISTURBANCE = 1  # NDVI dropped -- canopy loss visible from above
CLASS_SUBCANOPY_DISTURBANCE = (
    2  # coherence dropped, NDVI did not -- disturbance under an intact-looking canopy
)


def vegetation_disturbance_pipeline(
    optical_red_pre_path: "str | Path",
    optical_nir_pre_path: "str | Path",
    optical_red_post_path: "str | Path",
    optical_nir_post_path: "str | Path",
    sar_slc_pre_path: "str | Path",
    sar_slc_post_path: "str | Path",
    output_dir: "str | Path",
    ndvi_drop_threshold: float = 0.15,
    coherence_threshold: float = 0.3,
    coherence_window: int = 7,
    optical_offset: float = 0.0,
    optical_scale: float = 1.0,
) -> PipelineResult:
    """
    Combined optical NDVI + SAR coherence disturbance
    classification.

    Parameters
    ----------
    optical_red_pre_path, optical_nir_pre_path : str or Path
        Red/NIR bands, pre-period optical date, for NDVI.
    optical_red_post_path, optical_nir_post_path : str or Path
        Red/NIR bands, post-period optical date, same grid.
    sar_slc_pre_path, sar_slc_post_path : str or Path
        Co-registered complex SLC rasters spanning roughly the
        same period as the optical pair -- must already share a
        grid with each other (see [InSAR Processing] for
        coregistration) and, for the classification to be spatially
        meaningful, roughly the same area as the optical pair
        (this pipeline does not itself reproject SAR onto optical or
        vice versa, since SLC data can't be resampled without
        corrupting its phase -- see the documented
        constraint in `pygeofetch.sar.pipelines.coherence_disturbance_pipeline`).
    output_dir : str or Path
    ndvi_drop_threshold : float
        Minimum NDVI decrease (pre minus post) to call a pixel
        "visibly disturbed." `0.15` is a moderate, commonly-used
        threshold in deforestation-detection literature -- tune
        to your own vegetation baseline (a threshold appropriate
        for dense tropical canopy may be too strict for sparse
        savanna).
    coherence_threshold : float
        Coherence value below which a pixel is considered
        ground-disturbed, matching the same default used in
        `coherence_disturbance_pipeline`.
    coherence_window : int
        Passed to the shared coherence estimator.
    optical_offset, optical_scale : float
        Applied as ``(DN + optical_offset) * optical_scale`` to every optical
        band before NDVI. Sentinel-2 L2A at processing baseline >= 04.00
        stores ``DN = reflectance * 10000 + 1000``; NDVI on those raw DNs is
        compressed toward zero and so is the pre-minus-post difference, which
        makes ``ndvi_drop_threshold`` fire less often than intended. Pass
        ``optical_offset=-1000, optical_scale=1e-4`` for such data.

    Returns
    -------
    PipelineResult
        `final_output` is a classification raster with three
        classes plus 255 = unclassified (no usable data) (see `CLASS_NO_DISTURBANCE`,
        `CLASS_VISIBLE_DISTURBANCE`, `CLASS_SUBCANOPY_DISTURBANCE`
        module constants). `metadata` includes per-class pixel
        counts and the NDVI-difference and coherence rasters'
        paths for independent inspection.

    Notes
    -----
    Pixels without usable optical data (declared nodata, both bands 0, or a
    non-finite NDVI) are never labelled "no disturbance" or "sub-canopy":
    sub-canopy disturbance is *defined* as coherence loss with no NDVI drop,
    and without optical data there is no evidence that NDVI did not drop.
    They are written as 255 (unclassified); SAR-only nodata (zero SLC pixels)
    is handled the same way for the classes that need coherence.
    """
    import numpy as np
    import rasterio

    from pygeofetch.processor.indices import SpectralIndex
    from pygeofetch.utils.sar_math import estimate_interferometric_coherence

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _read(path, label, shape=None):
        with rasterio.open(path) as src:
            if shape is not None and (src.height, src.width) != shape:
                return (
                    None,
                    None,
                    None,
                    (
                        f"vegetation_disturbance_pipeline: {label} shape "
                        f"{(src.height, src.width)} doesn't match {shape} -- "
                        f"co-register first."
                    ),
                )
            return src.read(1), src.nodata, src.profile.copy(), None

    red_pre, nd_rp, profile, err = _read(optical_red_pre_path, "optical red (pre)")
    if err:
        return PipelineResult(success=False, error=err)
    optical_shape = red_pre.shape
    bands = {"red_pre": (red_pre, nd_rp)}
    for key, path in (
        ("nir_pre", optical_nir_pre_path),
        ("red_post", optical_red_post_path),
        ("nir_post", optical_nir_post_path),
    ):
        arr, nd, _, err = _read(path, f"optical {key.replace('_', ' ')}", optical_shape)
        if err:
            return PipelineResult(success=False, error=err)
        bands[key] = (arr, nd)

    optical_ok = np.ones(optical_shape, dtype=bool)
    for arr, nd in bands.values():
        if nd is not None:
            optical_ok &= arr != nd
    optical_ok &= ~((bands["red_pre"][0] == 0) & (bands["nir_pre"][0] == 0))
    optical_ok &= ~((bands["red_post"][0] == 0) & (bands["nir_post"][0] == 0))

    def _refl(key):
        return (bands[key][0].astype("float64") + optical_offset) * optical_scale

    si = SpectralIndex()
    with np.errstate(invalid="ignore", divide="ignore"):
        ndvi_pre = si.compute("NDVI", RED=_refl("red_pre"), NIR=_refl("nir_pre"))
        ndvi_post = si.compute("NDVI", RED=_refl("red_post"), NIR=_refl("nir_post"))
    ndvi_diff = ndvi_pre - ndvi_post  # positive = real vegetation loss
    optical_ok &= np.isfinite(ndvi_diff)

    with rasterio.open(sar_slc_pre_path) as src:
        slc_pre = src.read(1)
        sar_shape = (src.height, src.width)
    with rasterio.open(sar_slc_post_path) as src:
        slc_post = src.read(1)
        if (src.height, src.width) != sar_shape:
            return PipelineResult(
                success=False,
                error=(
                    f"vegetation_disturbance_pipeline: SAR SLC shape "
                    f"mismatch {sar_shape} vs {(src.height, src.width)} -- "
                    f"must be co-registered onto the same real grid."
                ),
            )

    coherence = estimate_interferometric_coherence(
        slc_pre, slc_post, window=coherence_window
    )

    if coherence.shape != ndvi_diff.shape:
        return PipelineResult(
            success=False,
            error=(
                f"vegetation_disturbance_pipeline: real SAR grid {coherence.shape} "
                f"and real optical grid {ndvi_diff.shape} don't match -- this "
                f"pipeline needs both on the same real grid already (SLC data "
                f"can't be resampled without corrupting phase, so reproject "
                f"the optical side onto the SAR grid beforehand, not the "
                f"reverse)."
            ),
        )

    # SAR validity: zero-valued SLC pixels (outside the footprint) carry no
    # phase; coherence there is meaningless and must not read as "disturbed".
    sar_ok = (slc_pre != 0) & (slc_post != 0) & np.isfinite(coherence)

    visible_disturbance = optical_ok & (np.nan_to_num(ndvi_diff) > ndvi_drop_threshold)
    ground_disturbance = sar_ok & (
        np.nan_to_num(coherence, nan=1.0) < coherence_threshold
    )
    subcanopy_disturbance = optical_ok & ground_disturbance & ~visible_disturbance

    CLASS_UNCLASSIFIED = 255
    classification = np.full(ndvi_diff.shape, CLASS_UNCLASSIFIED, dtype="uint8")
    classification[optical_ok & sar_ok] = CLASS_NO_DISTURBANCE
    classification[subcanopy_disturbance] = CLASS_SUBCANOPY_DISTURBANCE
    classification[visible_disturbance] = CLASS_VISIBLE_DISTURBANCE

    class_path = output_dir / "disturbance_classification.tif"
    ndvi_diff_path = output_dir / "ndvi_difference.tif"
    coherence_path = output_dir / "sar_coherence.tif"

    class_profile = dict(profile)
    class_profile.update(dtype="uint8", count=1, nodata=255)
    with rasterio.open(class_path, "w", **class_profile) as dst:
        dst.write(classification, 1)

    float_profile = dict(profile)
    float_profile.update(dtype="float32", count=1, nodata=None)
    with rasterio.open(ndvi_diff_path, "w", **float_profile) as dst:
        dst.write(ndvi_diff.astype("float32"), 1)
    with rasterio.open(coherence_path, "w", **float_profile) as dst:
        dst.write(coherence.astype("float32"), 1)

    n_visible = int(visible_disturbance.sum())
    n_subcanopy = int(subcanopy_disturbance.sum())
    n_total = classification.size
    n_unclassified = int((classification == CLASS_UNCLASSIFIED).sum())
    logger.info(
        "vegetation_disturbance_pipeline: visible=%d (%.1f%%), sub-canopy=%d (%.1f%%)",
        n_visible,
        100 * n_visible / n_total,
        n_subcanopy,
        100 * n_subcanopy / n_total,
    )

    return PipelineResult(
        success=True,
        final_output=class_path,
        metadata={
            "ndvi_difference_path": ndvi_diff_path,
            "coherence_path": coherence_path,
            "n_visible_disturbance_pixels": n_visible,
            "n_subcanopy_disturbance_pixels": n_subcanopy,
            "n_no_disturbance_pixels": int(
                (classification == CLASS_NO_DISTURBANCE).sum()
            ),
            "n_unclassified_pixels": n_unclassified,
            "pct_visible_disturbance": round(100 * n_visible / n_total, 2),
            "pct_subcanopy_disturbance": round(100 * n_subcanopy / n_total, 2),
        },
    )
