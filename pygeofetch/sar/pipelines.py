"""
Common, real, standard SAR processing pipelines for pygeofetch.

These orchestrate the existing, already-implemented atomic operations
on pygeofetch.sar.SARProcessor (despeckle, calibrate, flood_map,
coherence) into five real, widely-used end-to-end workflows, rather
than leaving callers to remember and correctly order the real
prerequisite steps each analysis actually needs (e.g. flood mapping on
raw, uncalibrated, non-despeckled DN values gives poor, unreliable
results -- a real, common mistake this module's pipelines prevent by
construction).

Each pipeline takes a SARProcessor instance (`pygeofetch.sar.SARProcessor`,
which is the same class as `pygeofetch.processing.sar.SARProcessor`) or
any object with the same methods.

Calibration: for absolute radiometry, start from a Sentinel-1 product
(calibrate('<product>.zip') or GRDExtractor.extract_sigma0, which use the
product's annotation LUTs and thermal-noise removal) and pass the
calibrated raster in; the pipelines detect it from its CALIBRATION tag and
do not calibrate it again. A generic DN raster without a
calibration_constant is still accepted, but calibrate() then computes DN²
(A = 1) and warns: adequate only for relative, same-sensor comparisons.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger("pygeofetch.sar.pipelines")


@dataclass
class PipelineResult:
    """Real, aggregated outcome of a multi-stage pipeline -- every real
    stage's own result is kept (not just the final one), so a caller
    can see exactly which step produced what, or which step failed."""

    success: bool
    final_output: Path | None = None
    stages: list = field(default_factory=list)  # list of ProcessingResult
    metadata: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def _read_valid(src: Any, np: Any) -> tuple:
    """Read band 1 as float64 plus a validity mask (finite and != nodata)."""
    data = src.read(1).astype(np.float64)
    valid = np.isfinite(data)
    if src.nodata is not None and np.isfinite(src.nodata):
        valid &= data != float(src.nodata)
    return data, valid


def _sidecar(output: Path, operation: str, parameters: dict, inputs: list) -> None:
    """Provenance sidecar for a file a pipeline writes itself (never raises)."""
    from pygeofetch.processing import provenance

    try:
        provenance.write_sidecar(output, operation, parameters, inputs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not write provenance for %s: %s", output, exc)


def _raster_tags(path: Path) -> dict:
    """Dataset tags, or {} if the file cannot be opened (the stage that
    actually reads it then reports the failure)."""
    import rasterio

    try:
        with rasterio.open(path) as src:
            return dict(src.tags())
    except (rasterio.errors.RasterioIOError, OSError):
        return {}


def _linear_to_db(src_path: Path, out_path: Path) -> Path:
    """Write 10*log10 of a linear-power raster (non-positive/nodata -> NaN)."""
    import numpy as np
    import rasterio

    with rasterio.open(src_path) as src:
        data, valid = _read_valid(src, np)
        profile = src.profile.copy()
        tags = src.tags()
    valid &= data > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(valid, 10.0 * np.log10(data), np.nan).astype(np.float32)
    profile.update(dtype="float32", nodata=float("nan"))
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(out, 1)
        dst.update_tags(**{**tags, "UNITS": "dB"})
    _sidecar(Path(out_path), "sar.linear_to_db", {}, [("input", Path(src_path))])
    return Path(out_path)


def _stage_failed(
    result: Any, pipeline_name: str, stage_name: str
) -> PipelineResult | None:
    """Real, shared early-exit check -- returns a real, honest
    PipelineResult (naming exactly which stage failed) if a stage
    didn't succeed, or None if it's safe to continue."""
    if not getattr(result, "success", False):
        error = getattr(result, "error", None) or "unknown error"
        logger.error("%s: stage %r failed: %s", pipeline_name, stage_name, error)
        return PipelineResult(
            success=False,
            stages=[result],
            error=f"Stage {stage_name!r} failed: {error}",
        )
    return None


def standard_grd_preprocessing_pipeline(
    processor: Any,
    input_path: str | Path,
    output_type: str = "sigma0",
    despeckle_filter: str = "lee",
    despeckle_window: int = 5,
    output_dir: str | Path | None = None,
    input_is_calibrated: bool | None = None,
    calibration_constant: float | None = None,
    despeckle_num_looks: float = 1,
) -> PipelineResult:
    """
    The real, standard Sentinel-1 GRD preprocessing chain nearly every
    real SAR analysis starts with: radiometric calibration (DN ->
    sigma0/gamma0/beta0), then speckle filtering.

    This is the textbook order (calibrate before despeckle, not the
    reverse): despeckling raw, uncalibrated DN conflates the backscatter
    signal with the sensor's digital-number scaling. calibrate() writes
    dB; despeckle() reads the UNITS tag, filters in linear power (speckle
    is multiplicative in power, which is what the Lee-family filters
    model) and writes dB again, so the final output is dB.

    Parameters
    ----------
    processor : pygeofetch.sar.SARProcessor
        A real, already-configured processor instance (any backend).
    input_path : str or Path
        Real SAR raster in DN.
    output_type : str
        Passed through to calibrate() -- "sigma0" (default), "gamma0",
        or "beta0".
    despeckle_filter, despeckle_window
        Passed through to despeckle().
    output_dir : str or Path, optional
        Real directory for intermediate + final outputs. Defaults to
        the input file's own directory.
    input_is_calibrated : bool, optional
        Skip calibration because the input is already a backscatter
        coefficient (e.g. from ``GRDExtractor.extract_sigma0``). None
        (default) detects it from the raster's ``CALIBRATION`` tag. The
        input's quantity must match ``output_type`` and its ``UNITS`` tag
        must say dB or linear power; a linear input is converted to dB
        after despeckling, so the final output is always dB.
    calibration_constant : float, optional
        Passed to calibrate() for generic DN rasters (``DN² / A²``).
    despeckle_num_looks : float
        Equivalent number of looks of the calibrated input, passed to
        despeckle() as ``num_looks``. Default 1 (single-look). Sentinel-1
        IW GRDH is about 4.4 per the product specification; too low a
        value makes Lee-type filters smooth across real edges.

    Returns
    -------
    PipelineResult
        `final_output` is the real, calibrated-and-despeckled raster,
        ready for further analysis (thresholding, classification,
        visual interpretation).
    """
    input_path = Path(input_path)
    out_dir = Path(output_dir) if output_dir else input_path.parent
    name = "standard_grd_preprocessing_pipeline"

    tags = _raster_tags(input_path)
    if input_is_calibrated is None:
        input_is_calibrated = "CALIBRATION" in tags
    stages: list = []
    if input_is_calibrated:
        quantity = tags.get("CALIBRATION")
        units = (tags.get("UNITS") or "").strip().lower()
        problem = None
        if quantity is not None and quantity != output_type:
            problem = (
                f"input is already calibrated as {quantity!r} but "
                f"output_type={output_type!r}"
            )
        elif units not in ("db", "linear power"):
            problem = (
                "input is marked calibrated but has no UNITS tag ('dB' or "
                "'linear power'), so its scale is unknown"
            )
        if problem:
            return PipelineResult(success=False, error=f"{name}: {problem}")
        cal_output = input_path
        calibration_note = f"skipped (input already calibrated: {quantity}, {units})"
    else:
        cal_kwargs = {}
        if calibration_constant is not None:
            cal_kwargs["calibration_constant"] = calibration_constant
        cal_result = processor.calibrate(
            input_path,
            output_type=output_type,
            output=str(out_dir / f"{input_path.stem}_cal.tif"),
            **cal_kwargs,
        )
        failure = _stage_failed(cal_result, name, "calibrate")
        if failure:
            return failure
        stages.append(cal_result)
        cal_output = cal_result.output_path
        units = "db"
        calibration_note = cal_result.metadata.get("calibration", "calibrate()")

    despeck_result = processor.despeckle(
        cal_output,
        filter=despeckle_filter,
        window=despeckle_window,
        num_looks=despeckle_num_looks,
        output=str(out_dir / f"{input_path.stem}_cal_despeckled.tif"),
    )
    failure = _stage_failed(despeck_result, name, "despeckle")
    if failure:
        failure.stages = stages + failure.stages
        return failure
    stages.append(despeck_result)

    final = despeck_result.output_path
    if units == "linear power":
        final = _linear_to_db(
            final, out_dir / f"{input_path.stem}_cal_despeckled_db.tif"
        )

    return PipelineResult(
        success=True,
        final_output=final,
        stages=stages,
        metadata={
            "output_type": output_type,
            "despeckle_filter": despeckle_filter,
            "despeckle_num_looks": despeckle_num_looks,
            "calibration": calibration_note,
            "input_is_calibrated": bool(input_is_calibrated),
        },
    )


def flood_mapping_pipeline(
    processor: Any,
    input_path: str | Path,
    reference_path: str | Path | None = None,
    threshold: float = -15.0,
    output_dir: str | Path | None = None,
    change_threshold_db: float | None = None,
    input_is_calibrated: bool | None = None,
    despeckle_num_looks: float = 1,
) -> PipelineResult:
    """
    Real, standard flood mapping: calibrate + despeckle the flood-event
    image (and the reference pre-event image, if doing change-based
    detection), then run flood_map() on the properly prepared rasters
    -- not on raw DN, which flood_map()'s own dB-scale threshold
    assumes.

    Parameters
    ----------
    processor : pygeofetch.sar.SARProcessor
    input_path : str or Path
        Real, raw (DN) SAR raster during/after the flood event.
    reference_path : str or Path, optional
        Real, raw pre-event SAR raster, for change-based detection
        (more reliable than a fixed threshold alone -- distinguishes
        real flooding from permanently-low-backscatter surfaces like
        bare sand or smooth pavement).
    threshold : float
        Passed through to flood_map() (absolute water threshold, dB).
    output_dir : str or Path, optional
    change_threshold_db : float, optional
        Passed through to flood_map(). Minimum change in dB that flags a
        pixel when ``reference_path`` is given. Omitting it in change mode
        falls back to flood_map()'s deprecated ``abs(threshold * 0.5)``.
    input_is_calibrated : bool, optional
        Passed to standard_grd_preprocessing_pipeline() for both dates
        (None detects already-calibrated inputs from their tags).
    despeckle_num_looks : float
        Equivalent number of looks of the calibrated input, passed to
        despeckle() as ``num_looks``. Default 1 (single-look). Sentinel-1
        IW GRDH is about 4.4 per the product specification; too low a
        value makes Lee-type filters smooth across real edges.

    Returns
    -------
    PipelineResult
        `final_output` is the flood mask (1=water, 0=land, 255=nodata).
    """
    input_path = Path(input_path)
    out_dir = Path(output_dir) if output_dir else input_path.parent

    prep = standard_grd_preprocessing_pipeline(
        processor,
        input_path,
        output_type="sigma0",
        output_dir=out_dir,
        input_is_calibrated=input_is_calibrated,
        despeckle_num_looks=despeckle_num_looks,
    )
    if not prep.success:
        return prep
    stages = list(prep.stages)

    reference_prepared = None
    if reference_path is not None:
        ref_prep = standard_grd_preprocessing_pipeline(
            processor,
            Path(reference_path),
            output_type="sigma0",
            output_dir=out_dir,
            input_is_calibrated=input_is_calibrated,
            despeckle_num_looks=despeckle_num_looks,
        )
        if not ref_prep.success:
            ref_prep.stages = stages + ref_prep.stages
            return ref_prep
        stages.extend(ref_prep.stages)
        reference_prepared = ref_prep.final_output

    flood_result = processor.flood_map(
        prep.final_output,
        threshold=threshold,
        reference=reference_prepared,
        output=str(out_dir / f"{input_path.stem}_flood_mask.tif"),
        change_threshold_db=change_threshold_db,
    )
    failure = _stage_failed(flood_result, "flood_mapping_pipeline", "flood_map")
    if failure:
        failure.stages = stages + failure.stages
        return failure
    stages.append(flood_result)

    return PipelineResult(
        success=True,
        final_output=flood_result.output_path,
        stages=stages,
        metadata={
            "threshold": threshold,
            "change_threshold_db": flood_result.metadata.get("change_threshold_db"),
            "change_based": reference_prepared is not None,
        },
    )


def change_detection_pipeline(
    processor: Any,
    pre_path: str | Path,
    post_path: str | Path,
    change_threshold_db: float = 3.0,
    output_dir: str | Path | None = None,
    input_is_calibrated: bool | None = None,
    despeckle_num_looks: float = 1,
) -> PipelineResult:
    """
    Real, standard bi-temporal SAR amplitude change detection: calibrate
    and despeckle both dates, then flag pixels whose backscatter
    changed by more than `change_threshold_db` between them.

    General-purpose, broader than flood mapping specifically -- real,
    common uses include burn-scar mapping after a wildfire,
    deforestation/clear-cut detection, construction/urban change, and
    disaster damage assessment (collapsed structures show a real,
    sharp change in backscatter and surface roughness).

    Real, standard math: since both calibrated rasters are already in
    dB (calibrate()'s in_db=True default), the log-ratio change metric
    reduces to a simple subtraction (log(a/b) = log(a) - log(b)) --
    the change map itself is `post_dB - pre_dB`, and the real detection
    threshold is applied to its absolute value.

    Parameters
    ----------
    processor : pygeofetch.sar.SARProcessor
    pre_path, post_path : str or Path
        Real, raw (DN) SAR rasters, same area, before/after the event.
    change_threshold_db : float
        Real minimum |change| (dB) to flag as genuine change, not
        speckle/calibration noise. 3 dB is a common, real, moderate
        default -- lower values are more sensitive but more prone to
        false positives from residual speckle even after filtering.
    output_dir : str or Path, optional
    input_is_calibrated : bool, optional
        Passed to standard_grd_preprocessing_pipeline() for both dates.
    despeckle_num_looks : float
        Equivalent number of looks of the calibrated input, passed to
        despeckle() as ``num_looks``. Default 1 (single-look). Sentinel-1
        IW GRDH is about 4.4 per the product specification; too low a
        value makes Lee-type filters smooth across real edges.

    Returns
    -------
    PipelineResult
        `final_output` is a real GeoTIFF with the raw dB change map;
        `metadata["change_mask_path"]` points to the real thresholded
        binary change mask.
    """
    import numpy as np
    import rasterio

    pre_path = Path(pre_path)
    post_path = Path(post_path)
    out_dir = Path(output_dir) if output_dir else pre_path.parent

    pre_prep = standard_grd_preprocessing_pipeline(
        processor,
        pre_path,
        output_dir=out_dir,
        input_is_calibrated=input_is_calibrated,
        despeckle_num_looks=despeckle_num_looks,
    )
    if not pre_prep.success:
        return pre_prep
    post_prep = standard_grd_preprocessing_pipeline(
        processor,
        post_path,
        output_dir=out_dir,
        input_is_calibrated=input_is_calibrated,
        despeckle_num_looks=despeckle_num_looks,
    )
    if not post_prep.success:
        post_prep.stages = pre_prep.stages + post_prep.stages
        return post_prep
    stages = pre_prep.stages + post_prep.stages

    with rasterio.open(pre_prep.final_output) as src:
        pre_data, pre_valid = _read_valid(src, np)
        profile = src.profile.copy()
    with rasterio.open(post_prep.final_output) as src:
        post_data, post_valid = _read_valid(src, np)

    if pre_data.shape != post_data.shape:
        return PipelineResult(
            success=False,
            stages=stages,
            error=(
                f"change_detection_pipeline: pre/post raster shapes differ "
                f"({pre_data.shape} vs {post_data.shape}) -- co-register them "
                f"onto the same real grid first."
            ),
        )

    valid = pre_valid & post_valid
    change_db = np.where(valid, post_data - pre_data, np.nan)
    change_mask = ((np.abs(change_db) > change_threshold_db) & valid).astype(np.uint8)
    change_mask[~valid] = 255  # nodata, never "unchanged"

    change_path = out_dir / f"{post_path.stem}_change_db.tif"
    mask_path = out_dir / f"{post_path.stem}_change_mask.tif"
    profile.update(dtype="float32", count=1, nodata=float("nan"))
    with rasterio.open(change_path, "w", **profile) as dst:
        dst.write(change_db.astype(np.float32), 1)
    mask_profile = dict(profile)
    mask_profile.update(dtype="uint8", nodata=255)
    with rasterio.open(mask_path, "w", **mask_profile) as dst:
        dst.write(change_mask, 1)
    _inputs = [
        ("pre", Path(pre_prep.final_output)),  # type: ignore[arg-type]
        ("post", Path(post_prep.final_output)),  # type: ignore[arg-type]
    ]
    _sidecar(change_path, "sar.change_detection.change_db", {}, _inputs)
    _sidecar(
        mask_path,
        "sar.change_detection.mask",
        {"change_threshold_db": change_threshold_db},
        _inputs,
    )

    n_changed = int((change_mask == 1).sum())
    logger.info(
        "change_detection_pipeline: %d/%d pixels changed by >%.1f dB",
        n_changed,
        change_mask.size,
        change_threshold_db,
    )

    return PipelineResult(
        success=True,
        final_output=change_path,
        stages=stages,
        metadata={
            "change_threshold_db": change_threshold_db,
            "change_mask_path": mask_path,
            "n_changed_pixels": n_changed,
            "pct_changed": round(100.0 * n_changed / max(int(valid.sum()), 1), 2),
            "n_nodata_pixels": int((~valid).sum()),
        },
    )


def coherence_disturbance_pipeline(
    processor: Any,
    slc_path_1: str | Path,
    slc_path_2: str | Path,
    coherence_threshold: float = 0.3,
    window: int = 7,
    output_dir: str | Path | None = None,
) -> PipelineResult:
    """
    Real, standard coherence-based disturbance monitoring: compute
    interferometric coherence between two co-registered SLC
    acquisitions, then flag LOW-coherence pixels as a real disturbance
    mask.

    Real, common uses: deforestation and selective logging (vegetation
    disturbance decorrelates radar phase almost immediately), new
    construction, and general surface disturbance monitoring --
    genuinely complementary to `change_detection_pipeline` above, which
    needs GRD (amplitude) data and detects backscatter magnitude
    change, versus this one, which needs SLC (phase-preserving) data
    and detects phase-stability loss -- some real disturbances show up
    strongly in one and only weakly in the other.

    Parameters
    ----------
    processor : pygeofetch.sar.SARProcessor
    slc_path_1, slc_path_2 : str or Path
        Real, co-registered complex SLC rasters (not GRD).
    coherence_threshold : float
        Real coherence value below which a pixel is flagged as
        disturbed. 0.3 is a common, real, moderate default for
        Sentinel-1 (well below typical stable-surface coherence of
        0.5-0.8+, but above the near-zero noise floor of fully
        decorrelated vegetation).
    window : int
        Passed through to coherence().
    output_dir : str or Path, optional

    Returns
    -------
    PipelineResult
        `final_output` is the real coherence raster;
        `metadata["disturbance_mask_path"]` points to the real
        thresholded binary disturbance mask.
    """
    import numpy as np
    import rasterio

    slc_path_1 = Path(slc_path_1)
    out_dir = Path(output_dir) if output_dir else slc_path_1.parent

    coh_result = processor.coherence(
        slc_path_1,
        slc_path_2,
        window=window,
        output=str(out_dir / f"{slc_path_1.stem}_coherence.tif"),
    )
    failure = _stage_failed(coh_result, "coherence_disturbance_pipeline", "coherence")
    if failure:
        return failure

    with rasterio.open(coh_result.output_path) as src:
        coh, coh_valid = _read_valid(src, np)
        profile = src.profile.copy()

    disturbance_mask = ((coh < coherence_threshold) & coh_valid).astype(np.uint8)
    disturbance_mask[~coh_valid] = 255
    mask_path = out_dir / f"{slc_path_1.stem}_disturbance_mask.tif"
    mask_profile = dict(profile)
    mask_profile.update(dtype="uint8", nodata=255)
    with rasterio.open(mask_path, "w", **mask_profile) as dst:
        dst.write(disturbance_mask, 1)
    _sidecar(
        mask_path,
        "sar.coherence_disturbance.mask",
        {"coherence_threshold": coherence_threshold},
        [("coherence", Path(coh_result.output_path))],
    )

    n_disturbed = int((disturbance_mask == 1).sum())
    logger.info(
        "coherence_disturbance_pipeline: %d/%d pixels below coherence %.2f",
        n_disturbed,
        disturbance_mask.size,
        coherence_threshold,
    )

    return PipelineResult(
        success=True,
        final_output=coh_result.output_path,
        stages=[coh_result],
        metadata={
            "coherence_threshold": coherence_threshold,
            "disturbance_mask_path": mask_path,
            "n_disturbed_pixels": n_disturbed,
            "pct_disturbed": round(
                100.0 * n_disturbed / max(int(coh_valid.sum()), 1), 2
            ),
            "n_nodata_pixels": int((~coh_valid).sum()),
        },
    )


def bright_target_detection_pipeline(
    processor: Any,
    input_path: str | Path,
    guard_window: int = 5,
    background_window: int = 21,
    k_factor: float = 3.0,
    output_dir: str | Path | None = None,
) -> PipelineResult:
    """
    Real, standard CFAR-style (Constant False Alarm Rate) bright-target
    detection: calibrate (but deliberately do NOT despeckle -- speckle
    filtering would smooth away exactly the small, bright targets this
    pipeline looks for), then flag pixels significantly brighter than
    their real local background.

    Real, common uses: ship/vessel detection (maritime surveillance,
    illegal fishing monitoring), and more generally any small, strongly
    radar-reflective object against a comparatively uniform background
    (metal structures, vehicles, equipment) -- a real, complementary
    technique to optical detection (this project's own YOLOv8-based
    equipment detection elsewhere) for conditions optical can't cover:
    cloud cover, and night-time passes.

    Real, standard CA-CFAR (cell-averaging CFAR) structure: for each
    pixel (the "cell under test"), estimate the real local background
    level from an annulus of pixels between `guard_window` and
    `background_window` (excluding the guard region immediately around
    the cell, so a real target's own bright halo doesn't inflate its
    own background estimate), then flag the cell if it exceeds
    background_mean + k_factor * background_std.

    Parameters
    ----------
    processor : pygeofetch.sar.SARProcessor
    input_path : str or Path
        Real, raw (DN) SAR raster.
    guard_window : int
        Real guard-band size (pixels) immediately around each cell,
        excluded from the background estimate.
    background_window : int
        Real total window size (pixels) used to estimate local
        background statistics -- must be larger than `guard_window`.
    k_factor : float
        Real detection sensitivity -- how many standard deviations
        above the local background mean a pixel must exceed to be
        flagged. 3.0 is a common, real, moderate default.
    output_dir : str or Path, optional

    Returns
    -------
    PipelineResult
        `final_output` is the real calibrated raster used for
        detection; `metadata["detection_mask_path"]` points to the
        real binary target mask.

    Raises
    ------
    ValueError
        If `background_window` isn't larger than `guard_window`.
    """
    import numpy as np
    import rasterio
    from scipy import ndimage

    if background_window <= guard_window:
        raise ValueError(
            f"bright_target_detection_pipeline: background_window "
            f"({background_window}) must be larger than guard_window "
            f"({guard_window}) -- there must be a real annulus of "
            f"background pixels to estimate statistics from."
        )

    input_path = Path(input_path)
    out_dir = Path(output_dir) if output_dir else input_path.parent

    # Real, deliberate choice: calibrate only, no despeckle -- see
    # this function's own docstring for why.
    cal_result = processor.calibrate(
        input_path,
        output_type="sigma0",
        in_db=False,
        output=str(out_dir / f"{input_path.stem}_cal_linear.tif"),
    )
    failure = _stage_failed(cal_result, "bright_target_detection_pipeline", "calibrate")
    if failure:
        return failure

    with rasterio.open(cal_result.output_path) as src:
        data, data_valid = _read_valid(src, np)
        profile = src.profile.copy()

    # Real CA-CFAR: background stats from the annulus between the guard
    # and background windows, via the real "sum of larger window minus
    # sum of smaller window, divided by the real annulus pixel count"
    # trick -- avoids looping pixel-by-pixel over the whole scene.
    bg_sum = ndimage.uniform_filter(data, size=background_window) * (
        background_window**2
    )
    bg_sq_sum = ndimage.uniform_filter(data**2, size=background_window) * (
        background_window**2
    )
    guard_sum = ndimage.uniform_filter(data, size=guard_window) * (guard_window**2)
    guard_sq_sum = ndimage.uniform_filter(data**2, size=guard_window) * (
        guard_window**2
    )

    annulus_n = background_window**2 - guard_window**2
    annulus_sum = bg_sum - guard_sum
    annulus_sq_sum = bg_sq_sum - guard_sq_sum
    annulus_mean = annulus_sum / annulus_n
    annulus_var = np.maximum(annulus_sq_sum / annulus_n - annulus_mean**2, 0)
    annulus_std = np.sqrt(annulus_var)

    cfar_threshold = annulus_mean + k_factor * annulus_std
    detection_mask = ((data > cfar_threshold) & data_valid).astype(np.uint8)
    detection_mask[~data_valid] = 255

    mask_path = out_dir / f"{input_path.stem}_target_mask.tif"
    mask_profile = dict(profile)
    mask_profile.update(dtype="uint8", nodata=255)
    with rasterio.open(mask_path, "w", **mask_profile) as dst:
        dst.write(detection_mask, 1)
    _sidecar(
        mask_path,
        "sar.bright_target.mask",
        {
            "guard_window": guard_window,
            "background_window": background_window,
            "k_factor": k_factor,
        },
        [("calibrated", Path(cal_result.output_path))],
    )

    n_targets = int((detection_mask == 1).sum())
    logger.info(
        "bright_target_detection_pipeline: %d candidate target pixels (k=%.1f)",
        n_targets,
        k_factor,
    )

    return PipelineResult(
        success=True,
        final_output=cal_result.output_path,
        stages=[cal_result],
        metadata={
            "guard_window": guard_window,
            "background_window": background_window,
            "k_factor": k_factor,
            "detection_mask_path": mask_path,
            "n_candidate_target_pixels": n_targets,
            "n_nodata_pixels": int((~data_valid).sum()),
        },
    )
