# Changelog

A thematic record of notable changes, compiled from the project's audit history. It is not a
release-by-release log: entries are grouped by area, and the package's version strings are
inconsistent (see [Known issues](../reference/known-issues.md)), so no version numbers are
attached. For commit-level history use the GitHub repository.

## Data access

**Added**

- `PyGeoFetch.stream()` and `pygeofetch.streaming`: read only the pixels under an AOI from Cloud-Optimized GeoTIFFs using HTTP range requests. Archives (Copernicus `.zip`, USGS `.tar`) are refused. See [Streaming](../data-access/streaming.md).
- Optical data validation and preflight (`pygeofetch.validation`): a pre-download quality gate covering AOI coverage, cloud cover, required bands, processing level and temporal bounds, wired into `search()` and `download()` through `validate_optical`. See [Optical validation](../data-access/optical-validation.md).
- `DataOrganizer`: date, orbit, satellite and processing-level hierarchies, a manifest, and `prepare_insar_stack()`. See [Data organizer](../data-access/data-organizer.md).

**Providers rewritten against their real APIs**

- `airbus_oneatlas` (previously non-functional: fake authentication, fictional endpoint, no downloadable assets).
- `noaa_big_data` (now lists public S3 objects instead of calling a fictional REST endpoint).
- `digitalglobe`, `maxar_gbdx` (GBDX was shut down in 2022), `alaska_satellite_facility`, `inpe_cbers`, `jaxa_earth`, `isro_bhuvan`, `earth_explorer_additional`, `geoserver_generic`.
- Targeted fixes in `nasa_earthdata`, `nasa_earthdata_cloud`, `planet` and `sentinel_hub`.
- `esa_scihub` and `google_earth_engine` now fail with an explanatory message instead of crashing on a missing method.

## Reliability and security

- Search and download now use [configured defaults](../reference/configuration.md) when no explicit argument is given (#57).
- Search honours `--on-provider-failure`. See [Search failures](../reference/error-handling.md#search-failures).
- The circuit breaker is now invoked, and provider instances persist so failure counts accumulate. See [Error handling](../reference/error-handling.md#circuit-breaker).
- Default credential storage uses Fernet encryption instead of base64, with automatic migration. See [Security](../reference/security.md).
- Downloaded ZIP archives with a corrupt deflate stream or a truncated member are now rejected and downloaded again; they used to be accepted on their size. See [Error handling](../reference/error-handling.md#download-resilience).
- `InterferogramResult.load` reads `geometry.pkl` with a restricted unpickler (`trust_pickle=True` restores plain `pickle` for your own files). See [Security](../reference/security.md#data-integrity).
- `import pygeofetch.insar` no longer checks for SNAPHU and prints at import time: the message contained an emoji, so the import failed on Windows consoles using cp1252 (found by the conda build on Windows). `verify_snaphu_ready()` logs instead and runs only when called.
- Packaging: `import pygeofetch` no longer needs `shapely` (an import meant to run only when optical validation is enabled ran at import time, so `pip install pygeofetch` 2.7.3.8 could not be imported); `pyproject.toml` reads the version from `pygeofetch.__version__`; the conda recipe moved from inside the package (where it was shipped in the wheel) to `recipe/recipe.yaml`, with the core dependencies of `pyproject.toml`, and CI builds and tests it on Linux, macOS and Windows. See [Installation](../getting-started/installation.md#other-install-routes).
- Providers log the signed-in account in shortened form, and the log formatter shortens e-mail addresses. See [Security](../reference/security.md#account-names-in-logs).
- Pipeline `process` and `export` steps, previously stubs, now run post-processing actions and transfer files to local disk, S3 or GCS with optional webhook notification. See [Pipelines](../workflows/pipelines.md).

## Processing

**Optical**

- Six geology and mineral-exploration spectral indices, and a fix for `RVI`, which was clipped to a constant by a normalized-difference range. See [Spectral indices](../processing/optical/spectral-indices.md).
- Optical pixel offset tracking, horizontal strain with outlier protection, and coherence-weighted InSAR fusion. See [Optical offset tracking](../processing/sar-insar/optical-offset-tracking.md).

**SAR and InSAR**

- Five standard SAR pipelines in `pygeofetch.sar.pipelines`, and a fix to `pygeofetch.sar.SARProcessor.coherence()` for complex SLC input. `client.sar` used a second copy of the class that still had the defect; the copies are now one class and both are fixed.
- InSAR advanced safeguards: geometric layover and shadow masking, custom DEM alignment, and topographic-residual co-estimation in SBAS. See [InSAR](../processing/sar-insar/insar.md).
- InSAR campaign tools (`pygeofetch.insar.archive`): inventory of Sentinel-1 archives on a drive with the track read from each archive's manifest (correct for Sentinel-1C and 1D), one archive per date, one track per pass from search results, small-baseline pair planning, download batches that say which scenes a later batch still needs, and deletion that never leaves the allowed folders or touches protected scenes. See [Campaign tools](../processing/sar-insar/insar.md#campaign-tools-archives-on-a-drive-pairs-batches-and-quick-looks).
- NISAR L2 GUNW products (`pygeofetch.insar.nisar`): file-name parsing, selection of one track and frame per pass, one version per pair (`latest_per_pair`), and reading the wrapped interferogram (`read_gunw_wrapped`) and the unwrapped phase with its connected components and ionospheric screen (`read_gunw_unwrapped`) over a box.
- `MapGrid.bin_values`: means of real values (unwrapped phase, displacement) on the map grid.
- NISAR GUNW geometry and troposphere: `nisar.read_gunw_los` (incidence and line-of-sight unit vector), `nisar.troposphere_phase` (wet + hydrostatic screen) and `nisar.sample_radar_grid` (any radar-grid cube), interpolated at given lon/lat and heights.
- Fixed: `SBASTimeSeries.invert` accepted `reference_pixel` but did not use it, so each date kept its arbitrary unwrapping constant; the result is now relative to the reference pixel, which must have a complete time series.
- One map grid for interferograms from different sensors (`MapGrid`), terrain positions of every pixel of a saved interferogram (`InterferogramResult.terrain_lonlat`, `interferogram_pixels`) and the aliasing limit of a pair (`aliasing_limit_m_per_yr`).
- ALOS-2 L-band data (`pygeofetch.insar.alos2`): ALOS-2 ScanSAR L1.1 granules from ASF's free archive, tracks (orbit modulo 207), seasonal pair planning, the ScanSAR sub-swaths that hold a box, and fetching only the files a pair needs from each granule's ZIP. pygeofetch does not form ALOS-2 interferograms; `read_geocoded_pair` (`pygeofetch.insar.geocoded`) reads pairs formed by another processor, as GeoTIFFs or in ISCE2's geocoded layout, onto the same map grid. See [L-band](../processing/sar-insar/insar.md#l-band-alos-2-scansar-data-and-pairs-from-other-processors).
- `pygeofetch.utils.remote_zip`: single files out of a ZIP on a web server with HTTP range requests, with CRC checks, resume and safe paths; `earthdata_session()` and `AlaskaSatelliteFacilityProvider.http_session()` give a `requests` session with the stored Earthdata login.
- `SLCExtractor.locate`, `swath_containing` and `covers`: which sub-swath of an SLC archive holds a point, from local ground control points, without extracting data.
- Fixed: `pygeofetch.viz.insar.relative_orbit` applied the Sentinel-1B offset to Sentinel-1C and 1D names and returned a wrong track; it now returns `None` for them.

**Multi-sensor**

- Five pipelines combining two sensors: InSAR with optical displacement, SAR with optical flood mapping, terrain-corrected optical change detection, DEM-of-Difference volume, and NDVI with coherence classification. Also available as `pygeofetch multisensor` commands. See [Multi-sensor pipelines](../processing/multisensor.md).
- Audit fixes: optical and DEM nodata handling, geodesic area for volume on geographic grids, the Sentinel-2 baseline 04.00 offset parameters, class 255 as nodata, and solar position checked against an independent reference (0.19 degrees zenith, 0.49 degrees azimuth).

## Packaging and quality

- Corrected five dependency pins in `pyproject.toml` that referenced versions never published (`whitebox`, `whiteboxgui`, `sidecar`, `contextily`, `opensartoolkit`).
- Resolved seven `mypy` errors in `scheduler.py`, `authenticator.py` and `viz/plot.py`, including a removed `matplotlib.cm.get_cmap` call.

## Documentation

- Restructured into Getting started, Data access, Processing, Workflows, Visualization, Reference and Project, with redirects from the old URLs.
- Switched the theme to Furo and added grid-card navigation.
- The CLI command reference is now generated from the code (`tools/gen_cli_reference.py`).
- Corrected claims that did not match the code: credentials are not read from environment variables; `--resume` does not continue partial files; `extract_archives` is unused; downloads are nested under `<destination>/<provider>/`.
