"""
Sentinel-1 orbit files: kept for import compatibility.

The implementation lives in :mod:`pygeofetch.core.orbits`; this module used to
be a near-identical copy of it and now re-exports it.
"""

from pygeofetch.core.orbits import (  # noqa: F401
    POEORB_BASE_URL,
    RESORB_BASE_URL,
    OrbitFile,
    OrbitNotFoundError,
    _download_file,
    _find_cached_orbit,
    _find_matching_orbit_file,
    _orbit_covers_datetime,
    _parse_acquisition_datetime,
    _parse_satellite,
    clear_orbit_listing_cache,
    default_orbit_dir,
    fetch_orbit_file,
    get_orbit,
    is_orbit_file,
)
