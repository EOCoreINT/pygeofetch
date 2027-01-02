"""
PyGeoFetch InSAR — a state-of-the-art Interferometric SAR processing chain.

Install with: pip install "pygeofetch[insar]"
Adds time-series inversion:  pip install "pygeofetch[insar-full]"

This module implements the full InSAR processing chain as practiced by
ASF HyP3, ISCE2/3, GAMMA, and SNAP, using pure-Python, pip-installable
components wherever a proven one exists:

  1. Coregistration    — geometric (orbit + DEM) + Enhanced Spectral
                          Diversity (ESD) refinement to <0.001 px accuracy,
                          required for TOPS burst-overlap phase continuity
                          (Prats-Iraola et al. 2012; Yagüe-Martínez et al. 2016)
  2. Interferogram      — complex conjugate multiplication + topographic
                          phase removal using a reference DEM
  3. Coherence          — already implemented in pygeofetch.processing.sar
  4. Phase unwrapping   — SNAPHU (Chen & Zebker 2001) via the official
                          snaphu-py bindings — the same algorithm used by
                          ASF, ISCE2/3, and GAMMA
  5. Atmospheric        — ERA5-based tropospheric delay correction
     correction           (Jolivet et al. 2011, 2014 — the PyAPS method)
  6. Time series         — Small BAseline Subset (SBAS) inversion
                          (Berardino et al. 2002), with optional weighted,
                          bridge-pair-aware inversion (invert_weighted) and
                          a native unwrapped phase-closure correction of
                          unwrapping errors (Yunjun et al. 2019 style) and
                          DEM-error correction — no external MintPy
                          installation required for either. The wrapped
                          triplet-closure diagnostic (stack_closure) checks
                          a stack's consistency before unwrapping; the
                          sequential closure, closure mask and reference
                          check (sequential_closure, closure_mask,
                          check_reference) leave out pixels whose phase is
                          biased by soil moisture or vegetation
                          (invert(..., mask=...)).
  7. PS-InSAR            — Persistent Scatterer densification (Ferretti,
                          Prati & Rocca 2001): amplitude dispersion index
                          selection, post-inversion temporal coherence
                          refinement, and atmospheric phase screen (APS)
                          estimation. Tested against synthetic data with
                          a known answer at every stage; not yet validated
                          against a real site's PS distribution.
  8. Offset tracking     — amplitude cross-correlation for deformation
                          beyond phase's ambiguity limit, with sub-pixel
                          refinement, SNR-based quality control, and
                          range/azimuth-to-ENU geometric decomposition. The
                          range-to-vertical sign convention is covered by a
                          test (see geolocation.py). The ENU solver's
                          heading_angle_deg has NOT been checked against
                          product orbit metadata; read offset_geometry.py's
                          docstring before using it in production.

References:
  Chen, C.W. & Zebker, H.A. (2001). Two-dimensional phase unwrapping with
    use of statistical models for cost functions in a network programming
    framework. J. Opt. Soc. Am. A, 18(2), 338-351.
  Berardino, P., Fornaro, G., Lanari, R., & Sansosti, E. (2002). A new
    algorithm for surface deformation monitoring based on small baseline
    differential SAR interferograms. IEEE TGRS, 40(11), 2375-2383.
  Ferretti, A., Prati, C., & Rocca, F. (2001). Permanent scatterers in
    SAR interferometry. IEEE TGRS, 39(1), 8-20.
  Yunjun, Z., Fattahi, H., Amelung, F. (2019). Small baseline InSAR time
    series analysis: unwrapping error correction and noise reduction.
    Computers & Geosciences, 133, 104331.
  Prats-Iraola, P. et al. (2012). TOPS interferometry with TerraSAR-X.
    IEEE TGRS, 50(8), 3179-3188.
  Jolivet, R. et al. (2014). Improving InSAR geodesy using Global
    Atmospheric Models. JGR Solid Earth, 119(3), 2019-2034.

Usage::

    from pygeofetch.insar import InterferogramGenerator, PhaseUnwrapper

    gen = InterferogramGenerator()
    result = gen.process_pair(
        reference="slc_20260601.tif",
        secondary="slc_20260613.tif",
        dem="dem.tif",
    )

    unwrapper = PhaseUnwrapper()
    unwrapped = unwrapper.unwrap(result.interferogram, result.coherence)

Weighted, bridge-aware inversion with native corrections::

    from pygeofetch.insar import DataValidator, SBASTimeSeries

    classification = DataValidator.classify_pairs(sbas_pairs, all_dates)
    sbas = SBASTimeSeries(wavelength_m=0.05546576, reference_date=all_dates[0])
    ts = sbas.invert_weighted(
        sbas_pairs, classification=classification,
        correct_unwrap=True, correct_dem=True, reference_pixel=(row, col),
    )

PS-InSAR densification and offset tracking::

    from pygeofetch.insar import select_persistent_scatterers, OffsetTracker

    ps_result = select_persistent_scatterers(amplitude_stack)
    tracker = OffsetTracker(search_window_size=64, step_size=16)
    offsets = tracker.track(reference_amplitude, secondary_amplitude)
"""

# Real, orbit-based coregistration components. All exported here are
# individually verified against known ground truth (see each module's
# docstring for specifics): annotation.py against ESA's own field-path
# spec; orbit parsing/interpolation against exact reference values;
# find_zero_doppler_time against known times from starting guesses up
# to 30 seconds off; geodetic_to_ecef via round-trip verification.
# solve_ground_point (in geolocation.py) is deliberately NOT exported
# here — it has a known, unresolved reliability gap and is not
# recommended as a primary coregistration path; use
# compute_offset_field_from_dem() instead, which avoids it entirely.
from pygeofetch.insar import (
    alos2,
    archive,
    nisar,
)  # noqa: F401  (modules: archive.plan_pairs, ...)
from pygeofetch.insar.annotation import (
    BurstInfo,
    SLCGeometry,
    SwathTiming,
    parse_burst_info,
    parse_slc_geometry,
)
from pygeofetch.insar.archive import (
    LocalArchive,
    PairBatch,
    S1Product,
    TrackSelection,
    inventory_archives,
    one_per_date,
    plan_batches,
    plan_pairs,
    select_track,
)
from pygeofetch.insar.atmosphere import (
    AtmosphericCorrector,
)
from pygeofetch.insar.atmosphere_core import (
    estimate_height_slopes_per_date,
    fit_height_dependence,
    structure_function,
    variance_reduction,
)
from pygeofetch.insar.closure import (
    ClosureMask,
    ClosureResult,
    ReferenceCheck,
    SequentialClosure,
    SequentialClosureResult,
    TripletClosure,
    check_reference,
    closure_mask,
    find_triplets,
    sequential_closure,
    stack_closure,
    triplet_closure,
)
from pygeofetch.insar.coregister import (
    CoregistrationQuality,
    collocate_by_geocoding,
    compute_offset_field_from_dem,
    fit_offset_polynomial,
    fit_offset_polynomial_robust,
    refine_offsets_by_coherence,
    resample_with_offset_field,
)
from pygeofetch.insar.deburst import (
    compute_burst_row_ranges,
    deburst_array,
)
from pygeofetch.insar.errors import (
    AtmosphereError,
    BurstProcessingError,
    CoregistrationError,
    CropError,
    FlatEarthError,
    GeometryProcessingError,
    InputError,
    ModelLoadError,
    ProcessingError,
    QualityRecord,
    TopographicPhaseError,
    UnwrapDependencyError,
    UnwrapError,
)
from pygeofetch.insar.esd import (
    SENTINEL1_IW_DELTA_F_OVL_HZ,
    compute_overlap_row_ranges,
    estimate_esd_shift_per_burst_overlap,
)
from pygeofetch.insar.extraction import (
    SLCExtractor,
    SwathLocation,
    locate_in_swath,
)
from pygeofetch.insar.flatearth import (
    compute_flat_earth_phase,
)
from pygeofetch.insar.geocoded import (
    GeocodedPair,
    read_geocoded_pair,
)
from pygeofetch.insar.geolocation import (
    find_zero_doppler_time,
    geodetic_to_ecef,
    interpolate_orbit_state,
    los_to_vertical_displacement,
    parse_orbit_file,
    range_offset_to_vertical_displacement,
)
from pygeofetch.insar.gpu import (
    gpu_available,
    gpu_info,
)
from pygeofetch.insar.hybrid_unwrap import (
    HybridConfig,
    HybridUnwrapper,
    HybridUnwrapResult,
    tie_components,
)
from pygeofetch.insar.interferogram import (
    InterferogramGenerator,
    InterferogramResult,
)
from pygeofetch.insar.ionosphere import (
    IonosphericCorrector,
    parse_ionex,
)
from pygeofetch.insar.learned_unwrap import (
    LearnedUnwrapConfig,
    LearnedUnwrapper,
    LearnedUnwrapResult,
    UnwrapModel,
    load_unwrap_model,
    unwrap_diagnostics,
    unwrap_interferograms,
)
from pygeofetch.insar.logs import (
    current_verbosity,
    set_verbosity,
)
from pygeofetch.insar.mapgrid import (
    MapGrid,
    aliasing_limit_m_per_yr,
    interferogram_pixels,
)
from pygeofetch.insar.nisar import (
    GUNWName,
    GUNWWrapped,
    read_gunw_wrapped,
    select_gunw,
)

# Range/azimuth pixel offsets to ground East/North/Up displacement. The
# math is verified (solve_enu_displacement agrees with
# range_offset_to_vertical_displacement to 9 decimal places on the same
# known scenario, in both operating modes). heading_angle_deg is NOT
# verified against any real product's orbit metadata — every test this
# session used a typical Sentinel-1 descending value (190 deg). Pull the
# real value from real product metadata before using this in production;
# see this module's own docstring for the full caveat.
from pygeofetch.insar.offset_geometry import (
    pixel_to_physical_offsets,
    solve_enu_displacement,
)

# Amplitude-based offset tracking. NCC verified to machine precision
# against the direct textbook definition; sub-pixel refinement verified
# to <0.06px on a blind synthetic shift; the full OffsetTracker windowing
# class verified on a spatially-VARYING synthetic field, not just a
# uniform shift.
from pygeofetch.insar.offset_tracking import (
    OffsetTracker,
    OffsetTrackingResult,
    compute_snr,
    normalized_cross_correlation,
    subpixel_peak_offset,
)
from pygeofetch.insar.preflight import (
    PreflightGate,
    PreflightIssue,
    PreflightReport,
)
from pygeofetch.insar.pretrained_unwrap import (
    PretrainedConfig,
    PretrainedUnwrapper,
    PretrainedUnwrapResult,
    load_pretrained_model,
)
from pygeofetch.insar.provenance import (
    write_provenance_manifest,
)
from pygeofetch.insar.ps_eval import (
    boost_coherence_with_ps,
    compare_velocity_maps,
)

# Persistent Scatterer InSAR (Ferretti, Prati & Rocca 2001). Real, tested
# against synthetic data with known ground truth at every stage (ADI
# correctly separates stable-vs-noisy and bright-vs-dim pixels; temporal
# coherence correctly demotes an amplitude-only false positive; APS
# recovery under 1% relative error from 0.5% real sparse coverage) — not
# yet validated against a real site's actual PS distribution.
from pygeofetch.insar.ps_selection import (
    PSSelectionResult,
    compute_amplitude_dispersion_index,
    estimate_atmospheric_phase_screen,
    refine_ps_mask_with_temporal_coherence,
    select_persistent_scatterers,
    temporal_coherence,
)
from pygeofetch.insar.ps_stack import (
    ADISelector,
    PSSelection,
    PSSelector,
    PSStack,
    build_ps_stack,
    build_stack,
    choose_master,
    compare_selections,
    holdout_stability,
    residual_phase_coherence,
    select_ps,
    stability_weights,
)
from pygeofetch.insar.radar_geometry import (
    GeometryNodes,
    PixelFrame,
    compute_geometry_nodes,
)
from pygeofetch.insar.stack_selection import (
    bbox_to_geojson_path,
    preview_search_results,
    search_and_select_consistent_stack,
    select_burst_synchronized_dates,
    select_consistent_geometry,
)
from pygeofetch.insar.synthetic import (
    SyntheticInterferogramResult,
    displacement_to_los,
    generate_synthetic_interferogram,
    okada_surface_deformation,
    spatially_correlated_field,
)
from pygeofetch.insar.timeseries import (
    BurstSyncResult,
    InterferogramPair,
    PairCandidate,
    SBASTimeSeries,
    TimeSeriesResult,
    build_sbas_network,
    despike_velocity,
    generate_candidate_pairs,
    remove_spatial_trends,
    screen_stack_burst_synchronization,
    select_pairs_for_processing,
    select_reliable_reference_pixel,
    velocity_std_error,
)
from pygeofetch.insar.topo import (
    apply_geometric_phase,
    heights_on_output_grid,
)
from pygeofetch.insar.unwrap import (
    PhaseUnwrapper,
    bridge_unwrap_regions,
    goldstein_filter,
    multilook,
)
from pygeofetch.insar.validate import (
    DataValidator,
    PairClassification,
    ValidationResult,
)
from pygeofetch.insar.visualize import (
    visualize_interferogram,
    visualize_timeseries,
    visualize_unwrapped,
)
from pygeofetch.insar.workflow import (
    InSARProject,
)

__all__ = [
    "ProcessingError",
    "InputError",
    "CoregistrationError",
    "BurstProcessingError",
    "FlatEarthError",
    "TopographicPhaseError",
    "CropError",
    "QualityRecord",
    "PSStack",
    "PSSelection",
    "PSSelector",
    "ADISelector",
    "build_ps_stack",
    "build_stack",
    "select_ps",
    "compare_selections",
    "holdout_stability",
    "residual_phase_coherence",
    "stability_weights",
    "choose_master",
    "boost_coherence_with_ps",
    "compare_velocity_maps",
    "InterferogramGenerator",
    "InterferogramResult",
    "PhaseUnwrapper",
    "multilook",
    "goldstein_filter",
    "bridge_unwrap_regions",
    "okada_surface_deformation",
    "displacement_to_los",
    "spatially_correlated_field",
    "generate_synthetic_interferogram",
    "SyntheticInterferogramResult",
    "SBASTimeSeries",
    "PairCandidate",
    "build_sbas_network",
    "BurstSyncResult",
    "generate_candidate_pairs",
    "screen_stack_burst_synchronization",
    "select_pairs_for_processing",
    "select_reliable_reference_pixel",
    "despike_velocity",
    "remove_spatial_trends",
    "velocity_std_error",
    "InterferogramPair",
    "TimeSeriesResult",
    "AtmosphericCorrector",
    "estimate_height_slopes_per_date",
    "fit_height_dependence",
    "structure_function",
    "variance_reduction",
    "GeometryNodes",
    "PixelFrame",
    "compute_geometry_nodes",
    "apply_geometric_phase",
    "heights_on_output_grid",
    "AtmosphereError",
    "GeometryProcessingError",
    "UnwrapError",
    "ModelLoadError",
    "UnwrapDependencyError",
    "LearnedUnwrapConfig",
    "LearnedUnwrapper",
    "LearnedUnwrapResult",
    "UnwrapModel",
    "load_unwrap_model",
    "unwrap_diagnostics",
    "unwrap_interferograms",
    "PretrainedConfig",
    "PretrainedUnwrapper",
    "PretrainedUnwrapResult",
    "load_pretrained_model",
    "HybridConfig",
    "HybridUnwrapper",
    "HybridUnwrapResult",
    "tie_components",
    "SLCExtractor",
    "SwathLocation",
    "locate_in_swath",
    "alos2",
    "archive",
    "nisar",
    "GeocodedPair",
    "read_geocoded_pair",
    "LocalArchive",
    "PairBatch",
    "S1Product",
    "TrackSelection",
    "inventory_archives",
    "one_per_date",
    "plan_batches",
    "plan_pairs",
    "select_track",
    "MapGrid",
    "ClosureResult",
    "TripletClosure",
    "find_triplets",
    "stack_closure",
    "triplet_closure",
    "sequential_closure",
    "SequentialClosure",
    "SequentialClosureResult",
    "closure_mask",
    "ClosureMask",
    "check_reference",
    "ReferenceCheck",
    "aliasing_limit_m_per_yr",
    "interferogram_pixels",
    "GUNWName",
    "GUNWWrapped",
    "read_gunw_wrapped",
    "select_gunw",
    "DataValidator",
    "ValidationResult",
    "PairClassification",
    "gpu_available",
    "gpu_info",
    "set_verbosity",
    "current_verbosity",
    "visualize_interferogram",
    "visualize_unwrapped",
    "visualize_timeseries",
    "SLCGeometry",
    "parse_slc_geometry",
    "BurstInfo",
    "SwathTiming",
    "parse_burst_info",
    "compute_burst_row_ranges",
    "deburst_array",
    "compute_overlap_row_ranges",
    "estimate_esd_shift_per_burst_overlap",
    "SENTINEL1_IW_DELTA_F_OVL_HZ",
    "compute_flat_earth_phase",
    "IonosphericCorrector",
    "parse_ionex",
    "InSARProject",
    "geodetic_to_ecef",
    "find_zero_doppler_time",
    "parse_orbit_file",
    "interpolate_orbit_state",
    "los_to_vertical_displacement",
    "range_offset_to_vertical_displacement",
    "compute_offset_field_from_dem",
    "fit_offset_polynomial",
    "fit_offset_polynomial_robust",
    "refine_offsets_by_coherence",
    "resample_with_offset_field",
    "collocate_by_geocoding",
    "CoregistrationQuality",
    "select_consistent_geometry",
    "search_and_select_consistent_stack",
    "select_burst_synchronized_dates",
    "bbox_to_geojson_path",
    "preview_search_results",
    "PreflightGate",
    "PreflightReport",
    "PreflightIssue",
    "write_provenance_manifest",
    "PSSelectionResult",
    "compute_amplitude_dispersion_index",
    "select_persistent_scatterers",
    "temporal_coherence",
    "refine_ps_mask_with_temporal_coherence",
    "estimate_atmospheric_phase_screen",
    "OffsetTrackingResult",
    "OffsetTracker",
    "normalized_cross_correlation",
    "subpixel_peak_offset",
    "compute_snr",
    "pixel_to_physical_offsets",
    "solve_enu_displacement",
]
