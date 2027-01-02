"""
Advanced, general-purpose InSAR safeguards for pygeofetch.

These functions belong to two different stages of the
InSAR chain, stated explicitly here to avoid the exact confusion this
module's own design brief warned against:

- `prepare_custom_dem`: a pre-processing step, used before interferogram
  generation, when a user wants a custom high-resolution DEM (UAV
  photogrammetry, airborne LiDAR) instead of a coarse global DEM for
  topographic-phase removal during interferogram formation.
- `generate_insar_mask`: also a pre-processing step (computed once from
  the DEM + acquisition geometry), used to flag which pixels are
  geometrically unusable for InSAR at all -- independent of any
  particular interferogram's phase content.
- `build_sbas_design_matrix_with_topo`: happens AFTER phase unwrapping,
  inside the SBAS time-series INVERSION itself -- this is
  standard residual DEM-error co-estimation (Berardino et al. 2002;
  Fattahi & Amelung 2013), not topographic phase removal. It corrects
  for *residual* DEM error left over after the interferogram-stage DEM
  was already applied -- a different, later correction.

General-purpose framing, not mining-specific: layover/shadow masking
matters for any steep terrain InSAR is asked to cover -- volcanic
edifices, mountainous landslide terrain, urban high-relief areas, and
open-pit mines alike. The physics here doesn't know or care which of
those a given DEM represents.
"""

from __future__ import annotations

import numpy as np


def _require_numpy():
    try:
        import numpy as np

        return np
    except ImportError as exc:
        raise ImportError(
            "pygeofetch.insar.advanced_safeguards requires numpy"
        ) from exc


def prepare_custom_dem(
    custom_dem_path: str,
    reference_raster_path: str,
    output_path: str,
    resampling: str = "bilinear",
) -> str:
    """
    Align a custom, high-resolution DEM to match a reference SAR
    raster's exact grid (CRS, resolution, extent, pixel alignment) --
    a necessary pre-processing step before using that DEM for
    topographic-phase removal during interferogram generation.

    General-purpose use cases, not mining-specific: a UAV
    photogrammetry DEM over an active volcanic edifice (where global
    30m DEMs badly under-resolve crater/flank geometry), airborne
    LiDAR over a landslide body, a high-resolution urban DSM for
    dense-city subsidence monitoring, or a UAV DEM over an open-pit
    mine.

    Parameters
    ----------
    custom_dem_path : str
        Path to the user-supplied high-resolution DEM (any
        CRS/resolution rasterio can read).
    reference_raster_path : str
        Path to the SAR raster (or any raster sharing the exact
        target grid) this DEM must be aligned to match.
    output_path : str
        Where to write the aligned DEM.
    resampling : str
        One of rasterio's resampling method names -- "bilinear"
        (the sensible default for a continuous elevation surface;
        "nearest" would introduce visible terracing artifacts
        in the topographic-phase-removal step downstream).

    Returns
    -------
    str
        `output_path`, for convenient chaining.

    Raises
    ------
    ValueError
        If `resampling` isn't a valid rasterio.warp.Resampling
        name -- fails loudly rather than silently falling back to a
        default the caller didn't ask for.
    """
    import rasterio
    from rasterio.warp import Resampling, reproject

    try:
        resampling_enum = getattr(Resampling, resampling)
    except AttributeError as exc:
        real_names = [r.name for r in Resampling]
        raise ValueError(
            f"prepare_custom_dem: {resampling!r} is not a real rasterio "
            f"Resampling method. Real options: {real_names}"
        ) from exc

    with rasterio.open(reference_raster_path) as ref_ds:
        ref_profile = ref_ds.profile.copy()
        ref_transform = ref_ds.transform
        ref_crs = ref_ds.crs
        ref_shape = (ref_ds.height, ref_ds.width)

    with rasterio.open(custom_dem_path) as src_ds:
        src_data = src_ds.read(1)
        src_transform = src_ds.transform
        src_crs = src_ds.crs
        src_nodata = src_ds.nodata

    aligned = np.full(ref_shape, np.nan, dtype="float32")
    reproject(
        source=src_data.astype("float32"),
        destination=aligned,
        src_transform=src_transform,
        src_crs=src_crs,
        dst_transform=ref_transform,
        dst_crs=ref_crs,
        resampling=resampling_enum,
        src_nodata=src_nodata if src_nodata is not None else np.nan,
        dst_nodata=np.nan,
    )

    out_profile = dict(ref_profile)
    out_profile.update(count=1, dtype="float32", nodata=np.nan)
    with rasterio.open(output_path, "w", **out_profile) as dst:
        dst.write(aligned, 1)

    return output_path


def slope_aspect_degrees(
    dem: "np.ndarray", pixel_size_m: float, pixel_size_y_m: "float | None" = None
):
    """
    Slope (degrees from horizontal) and aspect (degrees, clockwise from
    north, the direction the slope FACES -- i.e. the downhill direction)
    from a north-up DEM, via central-difference gradients.

    Convention: aspect 0 = faces north (downhill points north), 90 = east,
    180 = south, 270 = west. Verified against ground-truth planes in this
    package's tests (a surface falling toward the east returns 90).

    Parameters
    ----------
    dem : np.ndarray
        Elevations in metres.
    pixel_size_m : float
        Ground size of a pixel along x (columns), metres.
    pixel_size_y_m : float, optional
        Ground size along y (rows), metres. Defaults to ``pixel_size_m``.
        Pass it for rasters whose pixels are not square on the ground, e.g.
        a geographic (degrees) grid converted to metres at its latitude.

    """
    np = _require_numpy()
    py = pixel_size_m if pixel_size_y_m is None else pixel_size_y_m
    dzdy, dzdx = np.gradient(dem.astype("float64"), py, pixel_size_m)
    slope_rad = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
    slope_deg = np.degrees(slope_rad)
    # Downhill vector in (east, north): east = -dz/dx; north = +dz/drow
    # (rows increase southward in a north-up raster, so d/dnorth = -d/drow
    # and the downhill north component is -(-dzdy) = +dzdy). The compass
    # bearing of that vector is atan2(east, north).
    aspect_rad = np.arctan2(-dzdx, dzdy)
    aspect_deg = (np.degrees(aspect_rad) + 360) % 360
    return slope_deg, aspect_deg


def generate_insar_mask(
    dem: "np.ndarray",
    pixel_size_m: float,
    incidence_angle_deg: float,
    heading_deg: float,
    look_side: str = "right",
) -> "np.ndarray":
    """
    Geometry-based layover/shadow mask from a DEM and
    acquisition geometry -- flags which pixels are structurally
    unusable for InSAR regardless of coherence, before any
    interferogram is even formed.

    General-purpose, not mining-specific: this applies identically to
    steep volcanic edifices, mountainous terrain around a landslide,
    high-relief urban areas, and open-pit mine walls -- the physics
    only cares about slope/aspect versus radar viewing
    geometry, not what the terrain "is."

    Physics (standard InSAR geometry, e.g. as used for
    diagnostic layover/shadow prediction in ISCE/GAMMA-style
    workflows): the local incidence angle at a pixel is the
    nominal incidence angle adjusted by how much the local slope
    tilts toward or away from the radar:

        local_incidence = incidence_angle - slope * cos(aspect - look_azimuth)

    - LAYOVER: local_incidence <= 0 deg -- the terrain tilts toward
      the radar steeply enough that the near-range part of the slope
      arrives at the sensor before the far-range part, folding the
      image over itself.
    - SHADOW: local_incidence >= 90 deg -- the terrain tilts away from
      the radar steeply enough that the radar beam can't reach it at
      all.
    - Safe: 0 < local_incidence < 90 deg.

    Parameters
    ----------
    dem : np.ndarray
        Elevation values, meters, on a regular grid.
    pixel_size_m : float
        Ground pixel size, meters. Assumes square pixels in a projected CRS.
    incidence_angle_deg : float
        Nominal radar incidence angle at scene center, degrees
        (e.g. ~30-46 deg for Sentinel-1 IW).
    heading_deg : float
        Satellite flight heading, degrees clockwise from north
        (e.g. ~193 deg for a typical Sentinel-1 descending pass, ~13
        deg for ascending).
    look_side : str
        "right" (the standard side for Sentinel-1 and most
        civilian SAR missions) or "left". Determines whether the
        radar look azimuth is heading+90 or heading-90.

    Returns
    -------
    np.ndarray
        Boolean mask, same shape as `dem`. True = geometrically safe
        for InSAR. False = layover or shadow -- mask out, or rely on
        optical offset tracking there instead (this mask's
        intended downstream use).

    Raises
    ------
    ValueError
        If `look_side` isn't "left" or "right".
    """
    np = _require_numpy()
    if look_side not in ("left", "right"):
        raise ValueError(
            f"generate_insar_mask: look_side must be 'left' or 'right', got {look_side!r}"
        )

    slope_deg, aspect_deg = slope_aspect_degrees(dem, pixel_size_m)

    look_azimuth = (
        (heading_deg + 90.0) if look_side == "right" else (heading_deg - 90.0)
    )
    look_azimuth = look_azimuth % 360

    # Signed ground-range slope component along the look direction.
    # `aspect_deg` is the DOWNHILL bearing. A slope facing the radar has its
    # downhill direction pointing back toward the sensor, i.e. at
    # look_azimuth + 180, so cos(aspect - look) = -1 there: local incidence
    # = incidence - slope (reduced -> layover risk). A back-slope (facing
    # away, aspect == look) gives incidence + slope (increased -> shadow risk).
    aspect_diff_rad = np.radians(aspect_deg - look_azimuth)
    ground_range_component = slope_deg * np.cos(aspect_diff_rad)

    local_incidence = incidence_angle_deg + ground_range_component
    safe_mask = (local_incidence > 0) & (local_incidence < 90)
    return safe_mask


def build_sbas_design_matrix_with_topo(
    dates: list,
    reference_date,
    pair_dates: list[tuple],
    perpendicular_baselines: dict,
    wavelength_m: float,
    slant_range_m: float,
    incidence_angle_deg: float,
) -> "tuple[np.ndarray, list]":
    """
    SBAS design matrix with a second column for DEM-error (topographic residual)
    co-estimation, applied to the ALREADY UNWRAPPED phase stack during
    time-series inversion, not during interferogram generation. The module
    docstring explains why that matters.

    Standard physics (Berardino et al. 2002; Fattahi & Amelung
    2013's DEM-error term): the phase contribution from a
    residual DEM error `epsilon` (the remaining error in
    whatever DEM was used for topographic-phase removal earlier) is

        delta_phi_topo = (4*pi / lambda) * (B_perp / (R * sin(theta))) * epsilon

    while the deformation-velocity contribution is the familiar

        delta_phi_vel = (4*pi / lambda) * delta_t * v

    Both terms are linear in their respective unknowns (v and
    epsilon), which is exactly why they can be solved for jointly in
    one linear least-squares system per pixel.

    Parameters
    ----------
    dates : list
        Sorted list of acquisition dates (str or datetime) in
        the network.
    reference_date
        Reference date -- velocities are relative to this date's
        cumulative displacement being defined as zero.
    pair_dates : list of (date1, date2) tuples
        Interferogram pairs actually used in the network.
    perpendicular_baselines : dict
        `{(date1, date2): B_perp_meters}` mapping: the perpendicular
        baseline of each pair, needed for the topographic-residual column.
    wavelength_m : float
        SAR wavelength, meters (e.g. 0.05546576 for Sentinel-1
        C-band).
    slant_range_m : float
        Sensor-to-target slant range, meters.
    incidence_angle_deg : float
        Local incidence angle, degrees.

    Returns
    -------
    design_matrix : np.ndarray || (n_pairs, n_dates - 1 + 1) matrix: the
        standard SBAS velocity columns (n_dates - 1, one per date after the
        reference) plus one topographic-residual column at the end.
    pair_order : list
        The `(date1, date2)` order the matrix's rows correspond
        to, for the caller to align phase observations to.

    Notes
    -----
    This builds the design matrix only -- the actual per-pixel
    WLS solve (using each pixel's coherence-derived weights)
    happens in the caller, using this matrix with
    `numpy.linalg.lstsq` or a weighted variant, exactly matching
    how `pygeofetch.insar.timeseries.SBASTimeSeries` already solves
    its own (velocity-only) design matrix -- this just adds the one
    extra column.
    """
    np = _require_numpy()
    sorted_dates = sorted(dates)
    if reference_date not in sorted_dates:
        raise ValueError(f"reference_date {reference_date!r} is not in dates")

    other_dates = [d for d in sorted_dates if d != reference_date]
    date_to_col = {d: i for i, d in enumerate(other_dates)}
    n_pairs = len(pair_dates)
    n_cols = len(other_dates) + 1  # +1 for the real topographic-residual column

    design_matrix = np.zeros((n_pairs, n_cols), dtype="float64")
    factor = (4.0 * np.pi) / wavelength_m
    topo_scale = factor / (slant_range_m * np.sin(np.radians(incidence_angle_deg)))

    for row, (d1, d2) in enumerate(pair_dates):
        # Real, standard SBAS velocity encoding: for pair (d1, d2)
        # with d1 earlier than d2, the observed phase difference
        # equals the real cumulative velocity-phase integrated between
        # d1 and d2 -- encoded here as +1 at d2's column, -1 at d1's
        # column (dates equal to reference_date contribute 0, since
        # its column doesn't exist in other_dates).
        if d1 != reference_date:
            design_matrix[row, date_to_col[d1]] -= factor
        if d2 != reference_date:
            design_matrix[row, date_to_col[d2]] += factor

        b_perp = perpendicular_baselines.get((d1, d2))
        if b_perp is None:
            b_perp = perpendicular_baselines.get((d2, d1))
            if b_perp is not None:
                b_perp = -b_perp
        if b_perp is None:
            raise ValueError(
                f"build_sbas_design_matrix_with_topo: no real perpendicular "
                f"baseline supplied for pair {(d1, d2)!r}"
            )
        design_matrix[row, -1] = topo_scale * b_perp

    return design_matrix, list(pair_dates)
