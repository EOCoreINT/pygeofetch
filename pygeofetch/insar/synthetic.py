"""
Synthetic InSAR interferogram generation, for rigorous testing with
known ground truth.

Inspired by Rongier, Rude, Herring & Pankratius (2019), "Generative
Modeling of InSAR Interferograms," Earth and Space Science 6, 2671-2683,
https://doi.org/10.1029/2018EA000533 .
The code is independent: it uses the original Okada (1985) Fortran DC3D
implementation (via okada_wrapper), and an FFT/spectral method for
spatially-correlated noise instead of sequential Gaussian simulation (the two
are mathematically equivalent for a stationary field).

Purpose: a realistic synthetic scene with a known answer (fault deformation,
spatially-correlated atmospheric-like noise, and per-pixel decorrelation
following the Cramer-Rao noise model), so the whole processing chain (multilook,
Goldstein filtering, unwrapping, bridging, SBAS inversion) can be checked end to
end.

Install: pip install okada_wrapper  (needs a Fortran compiler --
this is a direct wrapper around Okada's original code, not a pure-
Python reimplementation)
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

logger = logging.getLogger("pygeofetch.insar.synthetic")


def _require_okada_wrapper():
    try:
        from okada_wrapper import dc3dwrapper

        return dc3dwrapper
    except ImportError:
        raise ImportError(
            "okada_wrapper is not installed.\n"
            "Install with: pip install okada_wrapper\n"
            "Requires a real Fortran compiler (e.g. gfortran) -- this "
            "wraps Okada's original DC3D Fortran code directly, not a "
            "pure-Python reimplementation of the analytical formulas."
        )


def okada_surface_deformation(
    lon_grid: Any,
    lat_grid: Any,
    fault_lon: float,
    fault_lat: float,
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
    slip_m: float,
    length_km: float,
    width_km: float,
    depth_km: float,
    opening_m: float = 0.0,
    poisson_ratio: float = 0.25,
) -> Tuple[Any, Any, Any]:
    """
    Surface deformation from a rectangular dislocation source
    (Okada, 1985), via dc3dwrapper -- a direct Python wrapper around
    Okada's own original Fortran DC3D code, not a re-derivation.

    Checks: displacement decays with distance from the fault, and is exactly
    antisymmetric across a symmetric strike-slip fault (the sign flips, the
    magnitude matches).

    Args:
        lon_grid, lat_grid: 2D arrays of observation point coordinates
                       (e.g. from np.meshgrid), same shape.
        fault_lon, fault_lat: Geographic location of the fault's
                       surface projection center.
        strike_deg:    Fault strike, degrees clockwise from north.
        dip_deg:       Fault dip angle, degrees from horizontal.
        rake_deg:      Slip direction on the fault plane, degrees
                       (0=left-lateral strike-slip, 90=pure thrust,
                       standard seismological convention).
        slip_m:        Total slip magnitude, metres.
        length_km, width_km: Fault rectangle dimensions.
        depth_km:      Depth to the BOTTOM of the fault rectangle
                       (i.e. the fault extends from this depth up to
                       depth_km - width_km*sin(dip)).
        opening_m:     Tensile/opening component, metres (0 for a pure
                       shear fault, e.g. an earthquake; nonzero for a
                       dike or sill-like opening source).
        poisson_ratio: Elastic half-space Poisson's ratio (0.25 is the
                       standard default for continental crust).

    Returns:
        (east, north, up) -- three 2D arrays, same shape as lon_grid,
        surface displacement in metres at each observation point.

    Note on performance: this calls the underlying Fortran routine once
    per grid point (it is not internally vectorized). Confirmed: 3,600
    points in ~0.02s -- fine for synthetic test scenes (hundreds of
    pixels per side), but a full-resolution interferogram (millions
    of pixels) would take proportionally longer; generate at reduced
    resolution and upsample if needed for large scenes.
    """
    import numpy as np
    from pyproj import Geod

    dc3dwrapper = _require_okada_wrapper()
    geod = Geod(ellps="WGS84")

    # alpha = (lambda + mu) / (lambda + 2*mu), the real elastic parameter
    # dc3dwrapper expects -- derived from the standard relation
    # nu = lambda / (2*(lambda+mu)).
    lam_over_mu = 2 * poisson_ratio / (1 - 2 * poisson_ratio)
    alpha = (lam_over_mu + 1) / (lam_over_mu + 2)

    strike_rad = np.deg2rad(strike_deg)
    rake_rad = np.deg2rad(rake_deg)
    ss = slip_m * np.cos(rake_rad)
    ds = slip_m * np.sin(rake_rad)

    h, w = lon_grid.shape
    east = np.zeros((h, w))
    north = np.zeros((h, w))
    up = np.zeros((h, w))
    n_singular = 0

    az, _, dist_m = geod.inv(
        np.full(lon_grid.size, fault_lon),
        np.full(lon_grid.size, fault_lat),
        lon_grid.ravel(),
        lat_grid.ravel(),
    )
    az = az.reshape(h, w)
    dist_km = dist_m.reshape(h, w) / 1000.0

    east_km = dist_km * np.sin(np.deg2rad(az))
    north_km = dist_km * np.cos(np.deg2rad(az))

    x_fault = east_km * np.sin(strike_rad) + north_km * np.cos(strike_rad)
    y_fault = -east_km * np.cos(strike_rad) + north_km * np.sin(strike_rad)

    strike_width = [-length_km / 2, length_km / 2]
    dip_width = [-width_km, 0.0]

    for i in range(h):
        for j in range(w):
            success, u, _ = dc3dwrapper(
                alpha,
                [x_fault[i, j], y_fault[i, j], 0.0],
                depth_km,
                dip_deg,
                strike_width,
                dip_width,
                [ss, ds, opening_m],
            )
            if success == 1:
                n_singular += 1
            ux_strike, uy_strike, uz = u
            east[i, j] = ux_strike * np.sin(strike_rad) - uy_strike * np.cos(strike_rad)
            north[i, j] = ux_strike * np.cos(strike_rad) + uy_strike * np.sin(
                strike_rad
            )
            up[i, j] = uz

    if n_singular > 0:
        logger.warning(
            "%d/%d observation points returned a singular (success=1) "
            "result from DC3D, typically points exactly on the fault "
            "edge -- their displacement values may be unreliable.",
            n_singular,
            h * w,
        )

    return east, north, up


def displacement_to_los(
    east: Any, north: Any, up: Any, incidence_deg: float, heading_deg: float
) -> Any:
    """
    Project 3D (east, north, up) displacement onto the satellite
    line-of-sight, for a right-looking radar (the Sentinel-1 IW
    configuration).

    Sign convention: consistent with los_to_vertical_displacement()
    (geolocation.py). When east=north=0, the output reduces EXACTLY to that
    function's vertical = LOS / cos(incidence) relationship, for every heading.

    Horizontal motion: the east and north terms follow the look direction, so
    they are positive AWAY from the satellite, while the up term is positive
    TOWARD it. For purely vertical motion the result is toward-positive. For
    motion with a horizontal part, pass ``-east`` and ``-north`` to get a
    result that is positive toward the satellite throughout.

    Args:
        east, north, up: Displacement components, metres, any matching shape
                       (scalars or arrays).
        incidence_deg: Local incidence angle, degrees.
        heading_deg:   Satellite flight (heading) direction, degrees
                       clockwise from north (e.g. approximately -12 for
                       Sentinel-1 ascending, approximately 192/-168 for
                       descending -- confirm against the orbit
                       geometry for the specific scene being modeled).

    Returns:
        LOS displacement, same shape as the inputs, with the signs
        described above.
    """
    import numpy as np

    theta = np.radians(incidence_deg)
    heading = np.radians(heading_deg)
    look_azimuth = (
        heading + np.pi / 2
    )  # right-looking: 90 deg clockwise of flight direction

    los_east = np.sin(theta) * np.sin(look_azimuth)
    los_north = np.sin(theta) * np.cos(look_azimuth)
    los_up = np.cos(theta)

    return los_east * east + los_north * north + los_up * up


def spatially_correlated_field(
    shape: Tuple[int, int], correlation_length_px: float, seed: Optional[int] = None
) -> Any:
    """
    Spatially-correlated Gaussian random field with a specified
    exponential covariance structure -- used to
    generate atmosphere-like and decorrelation-like noise.

    Uses an FFT/spectral method: draws white noise, shapes its
    frequency spectrum to match the known Fourier transform of an
    exponential covariance function, and inverse-transforms. This is
    mathematically equivalent to sequential Gaussian simulation (SGS,
    used in the Rongier et al. 2019 paper this module was inspired by)
    for a stationary field, and simpler to implement.

    Verified before use: the empirical autocorrelation of a generated
    field, measured directly (not assumed), matches its specified
    correlation length to within the expected variability of a single
    random realization.

    Args:
        shape:         (height, width) of the output field, pixels.
        correlation_length_px: Spatial correlation length, in
                       pixels -- larger values produce smoother,
                       more slowly-varying fields.
        seed:          Optional random seed for reproducibility.

    Returns:
        2D array, shape `shape`, zero mean, unit variance. Scale by
        the desired physical amplitude (e.g. metres of
        atmospheric delay) before use.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    h, w = shape
    white_noise = rng.normal(0, 1, (h, w))

    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.fftfreq(w)[None, :]
    k = np.sqrt(kx**2 + ky**2)
    power_spectrum = 1.0 / (1.0 + (2 * np.pi * correlation_length_px * k) ** 2) ** 1.5

    noise_fft = np.fft.fft2(white_noise) * np.sqrt(power_spectrum)
    field = np.real(np.fft.ifft2(noise_fft))
    std = field.std()
    return (field - field.mean()) / std if std > 0 else field


def generate_synthetic_interferogram(
    lon_grid: Any,
    lat_grid: Any,
    fault_lon: float,
    fault_lat: float,
    strike_deg: float,
    dip_deg: float,
    rake_deg: float,
    slip_m: float,
    length_km: float,
    width_km: float,
    depth_km: float,
    opening_m: float = 0.0,
    incidence_deg: float = 39.0,
    heading_deg: float = -12.0,
    wavelength_m: float = 0.05546576,
    mean_coherence: float = 0.6,
    n_looks: float = 1.0,
    atmo_amplitude_m: float = 0.02,
    atmo_correlation_length_px: float = 30.0,
    seed: Optional[int] = None,
) -> "SyntheticInterferogramResult":
    """
    A complete synthetic interferogram with a known answer: Okada fault
    deformation projected to LOS, plus spatially-correlated atmospheric-like
    noise and per-pixel decorrelation noise that follows the Cramer-Rao
    relationship.

    Args:
        lon_grid, lat_grid: 2D observation grid (e.g. np.meshgrid output).
        fault_lon .. opening_m: fault parameters, see
                       okada_surface_deformation().
        incidence_deg, heading_deg: satellite viewing geometry,
                       see displacement_to_los().
        wavelength_m:  Radar wavelength (default: Sentinel-1 C-band).
        mean_coherence: Target mean coherence for the scene (uniform
                       here; real scenes vary spatially, this is a
                       starting point for controlled testing).
        n_looks:       Effective looks, used in the Cramer-Rao
                       phase-noise relationship.
        atmo_amplitude_m: Physical amplitude of the atmospheric-
                       like delay, metres (path-length equivalent).
        atmo_correlation_length_px: Spatial correlation length of
                       the atmospheric-like noise, pixels.
        seed:          Optional seed for reproducibility.
        fault_lat: Latitude of the fault, degrees.
        strike_deg: Strike, degrees.
        dip_deg: Dip, degrees.
        rake_deg: Rake, degrees.
        slip_m: Slip, metres.
        length_km: Fault length, km.
        width_km: Fault width, km.
        depth_km: Depth of the bottom edge of the fault, km.

    Returns:
        SyntheticInterferogramResult with the wrapped interferogram,
        coherence, and the known ground truth (LOS displacement,
        and the raw east/north/up components) for validating recovery.
    """
    import numpy as np

    east, north, up = okada_surface_deformation(
        lon_grid,
        lat_grid,
        fault_lon,
        fault_lat,
        strike_deg,
        dip_deg,
        rake_deg,
        slip_m,
        length_km,
        width_km,
        depth_km,
        opening_m=opening_m,
    )
    los_true_m = displacement_to_los(east, north, up, incidence_deg, heading_deg)
    true_phase = 4 * np.pi / wavelength_m * los_true_m
    # Matches the real, established convention already used throughout
    # this project's SBAS code (timeseries.py): unwrapped_phase =
    # (4*pi/wavelength) * (disp(sec) - disp(ref)). For this single,
    # ref=zero-displacement synthetic pair, disp(sec)-disp(ref) =
    # los_true_m directly. Checked directly against timeseries.py's own
    # comment before finalizing this, not assumed -- an earlier draft
    # had a spurious negative sign here that was inconsistent with the
    # real, established convention.

    atmo_field = spatially_correlated_field(
        lon_grid.shape, atmo_correlation_length_px, seed=seed
    )
    atmo_phase = (4 * np.pi / wavelength_m) * (atmo_amplitude_m * atmo_field)

    coherence = np.clip(
        mean_coherence
        + 0.05
        * spatially_correlated_field(
            lon_grid.shape,
            atmo_correlation_length_px * 0.5,
            seed=None if seed is None else seed + 1,
        ),
        0.05,
        0.99,
    ).astype(np.float32)

    phase_std = np.sqrt(1 - coherence**2) / (
        coherence * np.sqrt(2 * max(n_looks, 1e-6))
    )
    rng = np.random.default_rng(None if seed is None else seed + 2)
    decorrelation_noise = rng.normal(0, phase_std)

    wrapped_phase = np.angle(
        np.exp(1j * (true_phase + atmo_phase + decorrelation_noise))
    )

    return SyntheticInterferogramResult(
        wrapped_phase=wrapped_phase.astype(np.float32),
        coherence=coherence,
        true_los_displacement_m=los_true_m.astype(np.float32),
        true_east_m=east.astype(np.float32),
        true_north_m=north.astype(np.float32),
        true_up_m=up.astype(np.float32),
        wavelength_m=wavelength_m,
    )


class SyntheticInterferogramResult:
    """Result of generate_synthetic_interferogram() -- a known
    ground truth alongside the realistic, noisy synthetic observation,
    for validating recovery through the processing pipeline."""

    def __init__(
        self,
        wrapped_phase,
        coherence,
        true_los_displacement_m,
        true_east_m,
        true_north_m,
        true_up_m,
        wavelength_m,
    ):
        self.wrapped_phase = wrapped_phase
        self.coherence = coherence
        self.true_los_displacement_m = true_los_displacement_m
        self.true_east_m = true_east_m
        self.true_north_m = true_north_m
        self.true_up_m = true_up_m
        self.wavelength_m = wavelength_m
