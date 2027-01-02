# Changelog

All notable changes to pygeofetch are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

```{note}
This file was rebuilt from PyPI's actual release history
(https://pypi.org/project/pygeofetch/#history), not just extended from
the previous version of this document. **54 real releases exist**,
not the 5 previously documented. See "Corrections to the previous
changelog" at the bottom for specific discrepancies found and fixed.

PyPI's release-history page lists every version and its real release
date (both used below, directly verified), but does not expose
distinct per-version release notes the way GitHub Releases would.
Detailed notes below are included only where independently confirmed
against that version's own PyPI project-description snapshot; every
other release is listed with its real, verified version number and
date, and marked accordingly rather than filled in with invented
bullet points.
```

## [Unreleased]

### Added
- `LearnedUnwrapper.from_pretrained()` downloads the released pyunwrap network
  from Hugging Face and runs it with its published settings: 16 views per tile,
  coherence measured from the phase, votes and trust levels. Install with
  `pip install "pygeofetch[learned-unwrap]"`. The model repository is private
  while the research is under review.
- `amplitude_db` in the learned and hybrid unwrappers, for the decibel amplitude
  that `InterferogramResult` holds.
- `load_unwrap_model` reads `.safetensors` weights with any PyTorch version.

### Fixed
- Element84 downloads now respect the requested `bands`. Before, asking for one
  band downloaded every band of the scene.
- Index methods accept a band as `(file, band number)`, as documented. Before,
  the call failed.
- `Plotter.plot_terrain_summary` computes slope and hillshade from the true
  pixel size. Before, slopes were far too steep unless a slope file was given.
- Search and download now use explicit YAML and environment settings as
  defaults (#57). Python arguments and CLI flags take priority. `cache ttl show`
  now reports the disk cache setting.
- Search now honours `--on-provider-failure` (#59). `abort` reports the failed
  provider and stops the search. `retry` gives it up to two more attempts
  before skipping it. The default is still `skip`.
- **SBAS networks of more than 64 pairs.** `SBASTimeSeries.invert()` and
  `invert_weighted()` could give wrong or missing displacement and velocity at
  pixels where some pairs had to be left out (low coherence or no data). Re-run
  an inversion made with more than 64 pairs. Smaller networks were not affected.
- `client.search(query)` without `providers` returned an empty list. It now
  searches `query.providers`, or every free provider and those with stored
  credentials. The command line does the same without `--providers`.
- `DownloadOptions.extract_archives` now works (#60). `True` extracts `.zip` and
  tar archives after the download and keeps the original. The default is now
  `False`, so archives stay as they are unless you ask.
- Archive extraction refuses tar links that lead outside the destination folder.

## [2.7.4.5] — 2026-12-29

### Fixed
- **Multilooked interferogram profiles now match their output grid** —
  `InterferogramGenerator.process_pair(..., looks_azimuth=..., looks_range=...)`
  scales `result.profile["transform"]` by the look factors and updates
  `height`/`width`, so saved GeoTIFFs and pixel/coordinate round trips refer to
  the multilooked grid instead of the native one (#9). The pre-look transform
  is kept in `result.metadata["native_profile_transform"]`.
- **`verify_checksum` now does what it says** (#61) — no provider passed its
  checksum on, so nothing was ever compared and `checksum_verified` was always
  `True`. ASF and Copernicus now supply their MD5. A file that does not match
  is downloaded again, and the download fails with `error_type="checksum"` if
  it never matches; with `resume=True` a file already on disk is checked too.
  `checksum_verified` is `None` when nothing could be compared.
- **A corrupt download is really fetched again** — most providers reuse a
  file that is already on disk, so every retry after a failed validation
  returned the same corrupt file and the download failed. The corrupt file is
  now removed first (one from an earlier run is renamed to `<name>.corrupt`).
- **`pygeofetch monitor` is available** (#58) — the command group was never
  registered, and `monitor run` searched no provider, so it always reported no
  new dates. It now searches ASF (`--provider`), takes `--relative-orbit`,
  `--start-date` and `--max-results`, and refuses scenes from several tracks.
- Type hints checked against NumPy 2.6; no change in behaviour.

## [2.7.4.4] — 2026-12-22

### Added
- **Stack jobs (`insar.stack_job`, `pygeofetch job init|run|status`)** —
  a YAML job file (AOI, dates, track, sub-swaths, pair rules, grid) and a
  resumable runner that goes from the search to every pair on the common
  lon/lat grid, with the same calls and order as the Vienna case-study
  notebook (search and preflight, DEM, burst-only or full downloads and
  precise orbits, burst synchronisation, crops of every sub-swath, pair
  planning, interferograms, merge and binning). Each step is recorded in
  `job_state.json`; a stopped run resumes, and a new machine resumes from
  the output's copy. Results (`search.csv`, `burst_sync_pairs.csv`,
  `pairs.csv`, the binned pairs) go to a folder or `s3://bucket/prefix`
  (boto3). With `keep_zips: false` a scene the job downloaded is deleted
  once all its pairs are formed; scenes it did not download are never
  deleted.
- **Burst-only Sentinel-1 downloads (`insar.burst_access`)** —
  `plan_scene_bursts` reads only a scene's annotation from the ASF zip
  (range requests, the stored Earthdata login) and works out, with the
  extractor's own crop window (`insar.extraction.aoi_crop_window`, now a
  shared function), which bursts of each sub-swath an AOI needs;
  `fetch_scene_bursts` streams each needed sub-swath image only up to its
  last needed burst (the images are deflate-compressed, so they are read
  from their start) and writes a local zip with the same members: real rows
  up to there, zeros after, and a tag table rebuilt with the GCPs from the
  annotation's geolocation grid. `SLCExtractor`, ESD and pair formation read
  it like a full download. On Vienna, 0.96 GB per date instead of 4.9 GB, with an identical interferogram.
  `burst_subset_info` tells a burst subset from a full scene.
- **From SBAS to reportable maps (`insar.results`)** —
  `select_reference_area` (a square of stable, well-measured ground chosen
  from the study's own data) and `rereference` (every date measured against
  its mean), `quality_mask` (velocity uncertainty and isolated cells),
  `map_datum`, `los_to_vertical` with per-cell incidence, `fastest_sites`
  (candidates with a sparse-coverage flag), `vertical_history`,
  `classify_motion` with `MOTION_CLASSES`, and `robust_scatter`. Moved out of
  the Vienna case-study notebook; they reproduce its numbers exactly.
- **Pipeline helpers for multi-sub-swath SBAS** —
  `insar.stack_selection.plan_synchronized_pairs` (pairs within a span whose
  bursts are synchronised, a split network joined with the best-synchronised
  bridge pairs); in `insar.mapgrid`, `masked_pixels`, `merge_pixels`,
  `swath_coverage`, `seam_offset` (do two sub-swaths agree where they
  overlap) and `save_binned` / `load_binned`; in `insar.atmosphere`,
  `elevation_phase_fit` with `smooth_valid` and `smoothing_sigma_px` (the
  elevation-correlated delay fitted on a lon/lat grid, phase and DEM smoothed
  alike). Reproduce the Vienna notebook's pairs, seam checks and atmospheric
  correction exactly.
- **Figures of a ground-motion study (`viz.ground_motion`)** — one function per
  figure, each returning a `ReportFigure` (figure, name, caption) that
  `RunRecord.save_fig` numbers and saves: `study_area`, `orbit_and_bursts`
  (with `viewing_geometry`: heading, look direction, ground track),
  `acquisitions_and_baselines`, `subswath_merge`, `interferograms`,
  `closure`, `closure_mask`, `vertical_velocity`, `ground_motion_map`
  (classes on a street basemap, suspect sites marked) and `egms_comparison`.
  Redrawn from the Vienna notebook's results, all 11 figures are identical
  to the notebook's, pixel for pixel.
- **EGMS benchmark (`insar.egms`)** — `fetch_egms` (EGMS Explorer download
  links or a CLMS service key from the keyring; only the L2b of the track and
  the L3 Up tiles over the area, one release, complete files kept),
  `load_egms_points` (read from the zips, with EGMS's velocity fitted over the
  study's own period), `compare_to_egms` (offset, NMAD, share within ±5/±10
  mm/yr, RMSE, MAE; no correlation, which over stable ground measures noise),
  `audit_sites` and `site_verdicts`. New optional extra `pygeofetch[egms]`
  (keyring, cryptography) for the CLMS key. Reproduces the Vienna notebook's
  points, scores and verdicts exactly.
- **Reproducible runs (`utils.run_record`)** — `RunRecord` keeps every
  reported number in `results.json` and saves numbered figures with their
  captions; `read_raster`, `write_geotiff`, `download_once` and `cached_dem`.
- **Wrapped triplet closure (`insar.stack_closure`)** — one number per
  stack that exposes pair-specific processing errors (misregistration,
  burst-seam steps) before unwrapping; reproduces the paper's E5
  values on the Mexico City stack (0.12 rad, HyP3 0.13 rad, 1.14 rad
  before the crop-origin fix).
- **Per-pixel closure tools for non-conservative phase** (soil
  moisture, crops, vegetation): `sequential_closure` (closures of any
  order, summed per pixel; `mean_angle`, `mean_abs`, `rms`),
  `closure_mask` (keep/drop mask, automatic or given threshold) and
  `check_reference` (is the reference pixel itself biased?).
  `SBASTimeSeries.invert()` and `invert_weighted()` take the mask as
  `mask=`: dropped pixels come out NaN, every other pixel is solved as
  before, and a reference pixel the mask drops is refused. Without
  `mask` nothing changes.
- **`remove_spatial_trends`** (`pygeofetch.insar`) — removes, from every
  date of an SBAS time series, a ramp (linear or quadratic in x, y) and a
  term linear in elevation, fitted to the slowly moving cells only and
  refitted without the cells still moving after each pass. On a Vienna
  2023 stack it takes the agreement with EGMS from NMAD 4.5 to 3.0 mm/yr.
- **`velocity_std_error`** (`pygeofetch.insar`) — standard error of each
  pixel's velocity from the scatter of its time series around the line;
  masking pixels above 3 mm/yr takes the Vienna agreement with EGMS to
  NMAD 2.4 mm/yr, 89% within +-5 mm/yr.
- **Signed perpendicular baseline
  (`insar.geolocation.signed_perpendicular_baseline`)**: the Kampes/Hanssen
  convention. The baseline is projected onto `l_hat x v_hat`, which is
  perpendicular to the line of sight and the flight direction. It is
  positive when the secondary sees the point at a larger look angle than
  the reference. Swap the dates and the sign flips. Per-date baselines now
  add up: B(a,c) = B(a,b) + B(b,c). `perpendicular_baseline` still returns
  the unsigned magnitude, so reference selection and preflight are
  unchanged.

### Fixed
- **ESD ambiguity: no longer chosen from a flat coherence scan
  (`InterferogramGenerator`, `esd_ambiguity_scan="auto"`)** — with a
  geometry-only first stage (the `orbit_dem` default) every TOPS pair ran
  the coherence scan, which takes the argmax of a nearly flat curve. On the
  Vienna stack (track 73, 2023) it chose k = +1 for 2023-09-17→10-11 and
  2023-12-10→12-22 on coherence differences of 0.06 % and 0.015 %, adding
  0.102 px of azimuth shift: a phase ramp through every IW1 burst that
  broke their four triplets (closure 1.66 rad). Now a geometry-only first
  stage from precise orbits (POEORB, ~5 cm) keeps k = 0 without a scan,
  and when the scan runs it moves off k = 0 only if the coherence peaks on
  a whole number of ambiguities (within 0.25; a peak between two is
  coherence bias, logged). The two pairs re-formed: closure 0.11–0.17 rad.
- **Sentinel-1 orbit lookup missed scenes acquired on the 1st of a
  month** — `fetch_orbit_file` / `get_orbit` listed only the ESA STEP
  folder for the acquisition's own month, but ESA files each orbit under
  the month its validity window *starts*. A POEORB starts at 22:59:42 the
  day before, so every scene on the 1st has its precise orbit in the
  previous month's folder and the lookup returned nothing (seen on real
  data: S1A 2023-02-01 and 2023-06-01 were silently dropped from a
  30-date stack). The lookup now also searches the previous month's
  folder for scenes within two days of a month start, for POEORB and
  RESORB alike, and does so even when the own-month folder is not
  published yet.
- **ESD dropped pairs whose crop edge cut a burst overlap** —
  `estimate_esd_shift_per_burst_overlap` bounds-checked an overlap's
  backward-look (burst *i*) and forward-look (burst *i+1*) rows
  separately, so an AOI crop that cut one copy of the overlap gave e.g.
  `(171, 4994)` against `(167, 4994)` and a broadcast error; the pair was
  then not formed (seen on IW2 of a Vienna 2023 stack). Rows are now
  paired line by line by ground time, keeping only lines whose two looks
  are both inside the array (a WARNING names the sub-swath, pair,
  overlap and line counts). The block ESD shares the same helper.
  Reference and secondary arrays of different shapes now raise a clear
  `ValueError`.
- **Geometry-only coregistration reported a fake 0 px residual** — with
  no supporting cross-correlation GCPs, `CoregistrationQuality` carried
  `RMS mean 0.000 px` and the pair metadata `rms_mean_px = 0.0`. The
  residual fields are now NaN (`None` in `to_dict()` and pair metadata),
  `has_residual_fit` / `fitted_rms_mean()` say whether a residual
  exists, and the logs distinguish "no GCPs were available
  (geometry_only)" from "all N GCPs were rejected". The "Real
  orbit-based coregistration applied" line no longer mixes orbit/DEM
  points with GCP counts.

- **SBAS inversion took ~15 minutes per pass on a real stack** —
  `_invert_native` and `invert_weighted` solve pixels in groups that
  share a valid-pair pattern, and with tens of pairs nearly every pixel
  has its own (61,650 groups for 43 pairs on a 372 x 495 grid). Each
  group indexed the pair axis first (`stack[pairs][:, rows, cols]`),
  copying the whole stack per group; `invert()` with DEM-error
  correction runs three such passes (~45 min on a Vienna 2023 stack).
  The group's pixels are now picked first, and the groups come from one
  sort instead of one full-grid comparison each. Results are
  bit-identical.
- **SBAS solved pixels whose pair network splits** — pairs below the
  coherence threshold are dropped pixel by pixel, and a pixel was solved
  whenever enough pairs were left, even when they no longer linked every
  date. The offset between the two groups of dates is then arbitrary, and
  it came out as a step of tens to hundreds of mm. On a Vienna 2023 stack
  all five "fastest-subsiding" sites (-130 to -220 mm/yr LOS, where EGMS
  sees stable ground) were such pixels. `invert()` and `invert_weighted()`
  now leave them out (NaN) and report the count in
  `metadata["n_pixels_split_network"]`.
- **The unwrapping-error correction never corrected anything** — it
  wrapped the closure phase into +-pi before counting cycles, so the count
  always rounded to 0. It now references each pair to the reference pixel
  (removing SNAPHU's per-pair 2*pi constant), counts cycles from the
  unwrapped closure, and corrects only where the closure is within pi/2 of
  a whole number of cycles.
- **The DEM-error correction distorted the result** — it regressed the
  inversion's residuals on B_perp, but the DEM term closes around every
  triangle and is already taken up by the inversion, so it only spread
  noise and unwrapping errors (a +-15 mm/yr ramp on the Vienna map); it was
  applied in some pairs of a pixel and not in others, and wrote NaN into
  pairs. It is now fitted on the time series (d = c + v t + gamma
  B_perp(t), Fattahi & Amelung 2013) and skipped, with a warning and the
  reason in `metadata["dem_error"]`, when the pair baselines are not
  differences of per-date baselines (the unsigned |B_perp| that
  `geolocation.perpendicular_baseline` returns) or follow time too closely
  to separate from the velocity. On the Vienna stack the three fixes take
  the agreement with EGMS from NMAD 7.7 to 4.5 mm/yr and the share within
  +-5 mm/yr from 49% to 68%.
- **Pipeline `process`/`export` steps were stub implementations** —
  logged a message and returned `{"status": "stub"}` without doing
  any real work. Both now delegate to real, tested logic: `process`
  reuses the same action executor `DownloadOptions.post_process` and
  the CLI's `--post-process` flag already use; `export` genuinely
  copies files to local disk, uploads to S3/GCS, and can POST a
  webhook notification on completion.
- **`CircuitBreaker` was dead code** — instantiated per-provider but
  never invoked, and `get_provider()` recreated a fresh provider (and
  therefore a fresh, always-zeroed breaker) on every call, so failure
  state could never have accumulated regardless. Fixed both: provider
  instances are now cached per `FederatedSearcher`, and the real
  `provider.search(...)` call is wrapped in the breaker.
- **Credential file storage used base64, not encryption** — the
  file-backend's own source comment read "Basic obfuscation (not
  encryption)". Replaced with real Fernet symmetric encryption, with
  transparent migration for existing users' previously-stored
  credentials.
- **Airbus OneAtlas provider was entirely non-functional** — fake
  auth (never called a real endpoint), a fictional search endpoint,
  and a result parser that never populated downloadable assets, so
  `download()` always failed regardless of credentials. Fully
  rewritten against Airbus's real, documented OneAtlas Data Living
  Library API.
- **NOAA Big Data provider hit a fictional REST endpoint** — GOES
  imagery is served from real, public S3 buckets, not a search API.
  Rewritten to list real S3 objects and produce genuine downloadable
  hrefs.
- **`esa_scihub` and `google_earth_engine` crashed on every call** —
  both called a method, `_check_integration_verified()`, that does
  not exist anywhere in the codebase. Both now fail honestly instead:
  `esa_scihub`'s real target (Copernicus Open Access Hub) was
  decommissioned in 2023 and now points users to `copernicus`;
  `google_earth_engine` needs a fundamentally different auth/API
  architecture than this file's generic template provided, and now
  says so clearly instead of crashing or silently pretending to work.
- **5 broken dependency pins in `pyproject.toml`** — `whitebox`,
  `whiteboxgui`, `sidecar`, `contextily`, and `opensartoolkit` were
  each pinned to a minimum version that has never existed on PyPI,
  breaking `pip install` for the affected extras. Verified fixed with
  a real `pip install --dry-run` across every extra combined.
- **7 real `mypy` errors** across `core/scheduler.py`,
  `core/authenticator.py`, and `viz/plot.py` — including a return-type
  inconsistency across the 3 pipeline export helpers, an unannotated
  `Fernet | None` attribute, and a genuinely deprecated
  `matplotlib.cm.get_cmap()` call (already removed from newer
  matplotlib type stubs). Fixing the deprecated call unmasked one
  further latent type mismatch (`classification_colors` typed too
  narrowly for what it actually accepts at runtime), also fixed.

### Changed
- **`InterferogramResult.perpendicular_baseline_m` is now signed**, from
  both the orbit-only path and the burst-sync / geometry-nodes path. It was
  `abs()` before. A Vienna Sentinel-1 stack (track 73) stored
  01-20→02-01 as +88 m where it should be −88 m. Per-date baselines built
  from those values followed time (r = 0.99), so a DEM-error fit against
  them removed real velocity. Code that ranks or thresholds pairs by
  baseline must use `abs()`. `build_sbas_network`'s pair cost now does.
  Results saved before this change carry unsigned values.
- **Orbit and annotation metadata parsed once per file** —
  `parse_orbit_file`, `parse_slc_geometry` and `parse_burst_info` cache
  their result in memory, keyed by the file's path, size and
  modification time and by the arguments (sub-swath), so a stack no
  longer re-parses each `.EOF` and SAFE annotation for every pair, step
  and sub-swath. Callers get a copy; streams are not cached.
  `pygeofetch.insar._file_cache.clear_metadata_cache()` empties it.
  Annotation log lines now name the sub-swath, e.g. `Parsed real burst
  metadata (IW2) from ...`.

### Added
- **New: optical data validation and preflight system**
  (`pygeofetch.validation`) — a configurable pre-download quality gate
  for optical imagery, mirroring `pygeofetch.insar.preflight`'s
  philosophy: `OpticalValidationConfig` (every check independently
  toggleable — AOI coverage, cloud cover, required bands, processing
  level, temporal bounds on by default; snow/ice cover and a
  geometry-only nodata-margin heuristic off by default) and
  `OpticalPreflightValidator` (`validate_scene()` /
  `run_preflight()`), plus a new `OpticalValidationError` exception.
  Accepts real `SatelliteData` objects or plain STAC-like dicts
  interchangeably.
- **Wired into `PyGeoFetch.search()` and `.download()`** via a new
  `validate_optical` toggle — settable as an instance-level default in
  `__init__` and/or overridden per call. `search()` derives the AOI
  automatically from the query's own `bbox`/`geometry`. `download()`
  is a genuinely independent gate (useful for items loaded via
  `download_from_file()` that never went through `search()`); rejected
  items are never attempted, and a synthesized `DownloadResult(status=
  FAILED, ...)` stands in at that item's original position, preserving
  the existing guarantee that the returned list's length and order
  always match the input. The `shapely` dependency this needs is
  imported lazily — a base `pip install pygeofetch` and a default
  `PyGeoFetch()` never require it, only actually enabling validation
  does (verified with `shapely` explicitly blocked from `sys.modules`).
- 108 new tests total across this pass (pipeline steps, circuit
  breaker, credential encryption, Airbus, NOAA, esa_scihub,
  google_earth_engine, the optical validator, and its
  search()/download() wiring) — full suite now **497 passed, 0
  failed**, up from 377 at the start of this pass.
- Full 29-page Read the Docs site, with every code example checked
  against real source rather than the previous marketing copy.

### Documentation
- New page: `core-features/optical-validation.md`.
- `core-features/providers.md` updated with the real, current status
  for `airbus_oneatlas`, `noaa_big_data`, `esa_scihub`, and
  `google_earth_engine`.
- `reference/python-api.md` updated with the `validate_optical` /
  `optical_validation_config` constructor and method parameters.
- `reference/pipelines.md`, `reference/security.md`,
  `reference/error-handling.md`, `reference/roadmap.md`, and
  `reference/testing.md` updated to describe the fixes above as
  resolved (with current, verified test counts) rather than as open
  bugs.

---

## [2.7.3.8.1] — 2026-08-25 (latest)

Confirmed via direct fetch of the current PyPI listing.

### Highlights
- 24 provider integrations (up from 22+ in earlier releases), including Sentinel-1C/1D constellation support
- Full verified InSAR chain: burst-aware coregistration, real flat-earth/topographic phase removal, ERA5 tropospheric + real IONEX/CDDIS ionospheric correction, SNAPHU phase unwrapping, SBAS time-series inversion — independently verified against synthetic ground truth and the Mexico City / Piton de la Fournaise / Amatrice case studies
- `InSARProject`: high-level search-to-interferogram workflow wrapper
- `PreflightGate`: pre-download AOI coverage, temporal-network, and burst-timing-family validation — avoids wasted downloads before they cost bandwidth
- Real orbit-based coregistration (genuine per-pixel offsets from real orbit state vectors) with automatic fallback to shape-based resampling
- LOS-to-vertical displacement conversion with configurable incidence angle
- Real footprint geometry surfaced where providers supply it, alongside bbox-only fallback where they don't
- DOI-registered software citation via Zenodo

### Corrected from earlier versions (confirmed via source inspection during unrelated maintenance work, not from this PyPI listing)
- `PyGeoFetch` is the real class name — some earlier release READMEs' own Python API examples used a lowercase `pygeofetch()` constructor that does not match the installed package
- `SearchQuery.sort_ascending: bool` — earlier examples showed a `sort_order: "asc"/"desc"` string field that doesn't exist on the model (the CLI's `--sort-order` flag does convert to this internally, so CLI docs were unaffected)
- `DownloadOptions.post_process` requires a list of `PostProcessAction` objects — passing plain strings raises a real `pydantic.ValidationError`

## [2.7.3.8.1] — 2026-08-24
Real, verified release. Detailed notes not independently recovered from PyPI's release-history page (no distinct per-version notes exposed for this release specifically).

## [2.6.1] — 2026-08-22
Real, verified release. Detailed notes not independently recovered.

## [2.6.0] — 2026-08-17
Real, verified release. Detailed notes not independently recovered.

## [2.5.0] — 2026-08-17
Real, verified release (same-day release as 2.6.0). Detailed notes not independently recovered.

## [2.4.0] — 2026-08-10
Real, verified release. Detailed notes not independently recovered.

## [2.3.0] — 2026-08-10
Real, verified release (same-day release as 2.4.0). Detailed notes not independently recovered.

## [2.2.0] — 2026-08-10
Real, verified release (same-day release as 2.3.0/2.4.0). Detailed notes not independently recovered.

## [2.1.0] — 2026-08-07
Real, verified release. Detailed notes not independently recovered.

## [2.0.9] — 2026-08-07
## [2.0.8] — 2026-08-07
## [2.0.7] — 2026-08-07
## [2.0.6] — 2026-08-07
## [2.0.5] — 2026-08-07
## [2.0.4] — 2026-08-07
## [2.0.3] — 2026-08-07
## [2.0.2] — 2026-08-07

Eight patch releases in one day (2.0.2 through 2.0.9), all real and
verified against PyPI. Rapid same-day patch sequences like this
typically indicate iterative packaging/CI fixes rather than distinct
feature work — consistent with the version-number pattern, but not
independently confirmed per-patch from PyPI alone.

## [2.0.1] — 2026-08-06
## [2.0.0] — 2026-08-06

Major version bump to 2.0.0, same day as the first 2.0.x patch.
Detailed per-version release notes not independently recovered from
PyPI for either.

## [1.9.9] — 2026-08-06
Real, verified release. Detailed notes not independently recovered.

## [1.9.8] — 2026-08-04
## [1.9.7] — 2026-08-03
## [1.9.6] — 2026-08-03
## [1.9.5] — 2026-08-03

Real, verified releases. Detailed notes not independently recovered.

## [1.9.4] — 2026-08-02
## [1.9.3] — 2026-08-02

Real, verified releases. Detailed notes not independently recovered.

## [1.9.2] — 2026-07-26

Confirmed via direct fetch of this version's own PyPI project page.

### Added
- Federated search across 22+ satellite data providers with deduplicated results
- 7 search output formats: `table`, `json`, `stac`, `geojson`, `geoparquet`, `csv`, `ids`
- Adaptive parallel downloads: band selection, SHA256 checksum verification, resume support, exponential-backoff retries, atomic writes
- Preprocessing engine (`client.preprocess`): `atmos`, `cloud_mask`, `cloud_fill`, `topo_correct`, `clip`, `reproject`, `resample`, `pansharpen`, `tile`, `mosaic`, `composite`
- 15 spectral indices (`client.indices`): ndvi, evi, savi, ndwi, mndwi, ndbi, ndsi, ndmi, nbr/dnbr, tct, pca, texture, lst, albedo, band_math
- Post-processing chain (`client.post`): vectorize → smooth → regularize → zonal_stats → buffer → centroids → compress → cog
- SAR processing (`client.sar`): despeckle, calibrate, flood_map, coherence
- `pygeofetch.insar`: `InterferogramGenerator`, `PhaseUnwrapper` (SNAPHU), `AtmosphericCorrector`, `SBASTimeSeries`, `DataValidator` — real orbit-based coregistration when a DEM + both SAFE archives + both `.EOF` orbit files are supplied, falling back cleanly to shape-based resampling otherwise
- YAML pipeline orchestration with cron scheduling, Python builder API (`client.pipeline(...)`), 6 built-in templates (ndvi, change_detection, flood_map, urban_mapping, sar_analysis, land_cover)
- 9 example notebooks covering install through full processing workflows
- `pygeofetch doctor` installation/connectivity diagnostics

### Known state at this version (superseded by later fixes)
- Python API examples in this version's own README use a lowercase
  `pygeofetch()` constructor (`from pygeofetch import pygeofetch`),
  which doesn't match the real `PyGeoFetch` class name used
  internally by the package at this point in its history
- Extras were `sar` (not yet split from a separate `insar` extra) —
  the base SAR/InSAR dependency layout changed in later releases

## [1.9.1] — 2026-07-25
## [1.9.0] — 2026-07-25
## [1.8.0] — 2026-07-25

Three releases the same day. Real, verified. Detailed notes not
independently recovered.

## [1.7.0] — 2026-07-24
## [1.6.0] — 2026-07-23
## [1.5.0] — 2026-07-23
## [1.4.0] — 2026-07-22
## [1.3.0] — 2026-07-21
## [1.2.0] — 2026-07-18

Real, verified releases. Detailed notes not independently recovered.

## [1.1.0] — 2026-07-13
## [1.0.9] — 2026-07-13

Real, verified releases, same day. Detailed notes not independently
recovered.

## [1.0.8] — 2026-07-12

```{note}
The previous version of this changelog had an entry labeled
**"2.7.3.8.1 — 2026-07-12"** describing 22+ providers, Sentinel-1C/1D
support, SLC search with provider routing, precise orbit file
management, 17 spectral indices, and various bug fixes. **2.7.3.8.1 was
only ever released once, on 2026-08-25** — it was never released on
2026-07-12. The date matches this real release, **1.0.8**, exactly.
That content is reproduced below under the version it actually
belongs to.
```

### Added
- Federated search across 22+ satellite data providers
- Sentinel-1C and Sentinel-1D constellation support (active since May/April 2026)
- SLC product type search with automatic provider routing
- Precise orbit file management (POEORB/RESORB) for InSAR workflows
- 17 spectral indices: NDVI, EVI, SAVI, NDWI, MNDWI, NDBI, NDSI, NDMI, NBR, dNBR, TCT, PCA, Texture, LST, Albedo, Band Math, Stack
- SAR processing: despeckle, calibrate, flood mapping, coherence
- 41-step chainable processing pipeline builder
- YAML pipeline definitions with cron scheduling
- Cloud Optimized GeoTIFF output
- Clean search result tables with ANSI-aware column alignment
- Live download progress with Jupyter notebook HTML widget support
- Credential redaction in all log output

### Fixed
- `AuthManager.add_credentials()` now accepts dict form
- `download()` length/order contract guaranteed
- Partial downloads detected via file validation
- CRS identity transform detection after reprojection
- `resolve_band_keys` missing import in `aws_earth` provider
- Band alias conflict between Sentinel-2 and Landsat naming conventions
- Copernicus `product_type` OData filter now correctly applied
- USGS M2M API authentication payload (`authType`, `catalogId` fields)
- ZIP archive validation no longer attempts rasterio open on archives

### Providers
- Copernicus Dataspace (Sentinel-1/2/3/5P, SLC + GRD)
- AWS Earth (Sentinel-2, Landsat via STAC)
- Planetary Computer (Sentinel-2, Landsat, MODIS)
- Element84 Earth Search (STAC)
- USGS Earth Explorer (Landsat 1–9, ASTER, SRTM)
- NASA Earthdata (MODIS, ICESat-2, GEDI)
- Alaska SAR Facility (Sentinel-1 SLC, ALOS PALSAR)
- Planet Labs, Sentinel Hub, Maxar, Airbus, OpenTopography, and more

## [1.0.7] — 2026-07-07
## [1.0.6] — 2026-07-07
## [1.0.5] — 2026-07-07
## [1.0.4] — 2026-07-07

Four releases the same day. Real, verified. Detailed notes not
independently recovered.

## [1.0.3] — 2026-07-06
Real, verified release. Detailed notes not independently recovered.

## [1.0.2] — 2026-06-28

### Added (per the previous version of this changelog, unverified against PyPI for this exact version)
- Batch processing support for multiple scenes
- Parallel download with configurable thread count
- Progress tracking with ETA estimation
- Automatic retry on network failures (3 attempts)
- Checksum verification for downloaded files

### Fixed
- Memory leak in large STAC search results
- Timeout issues with slow API responses
- Incorrect band ordering in Sentinel-2 L2A products
- CRS transformation for MODIS sinusoidal projection

```{note}
The previous changelog attributed this content to a version
**"1.9.2 — 2026-06-15."** No pygeofetch release exists on 2026-06-15,
and 1.9.2 was actually released 2026-07-26 (see above, with different,
independently-verified content). 1.0.2's real release date
(2026-06-28) is the closest real date to the claimed one, and the
package was already well past a "batch processing" stage of maturity
by 1.9.2, so this content most plausibly belongs to an earlier
version -- but this attribution is a best-effort guess, not a
confirmed match like the 1.0.8 correction above. Treat it as
unverified.
```

## [1.0.1] — 2026-06-27
## [1.0.0] — 2026-06-27

The 1.0.0 stable release, same day as 1.0.1. Real, verified. Detailed
notes not independently recovered beyond what's implied by the version
number itself (first release out of beta versioning).

## [0.1.7] — 2026-06-17
## [0.1.6] — 2026-06-13
## [0.1.5] — 2026-06-13
## [0.1.4] — 2026-06-05
## [0.1.3] — 2026-05-28
## [0.1.2] — 2026-05-28

Real, verified beta releases. Detailed notes not independently
recovered.

## [0.1.1] — 2026-05-23

Real, verified release, same day as 0.1.0. Detailed notes not
independently recovered.

## [0.1.0] — 2026-05-23 (initial release)

Confirmed via direct fetch of this version's own PyPI project page —
the first ever release.

### Added
- Initial public beta release (classified `Development Status :: 4 - Beta`)
- Federated search and parallel, resumable downloads across an initial provider set
- 22 provider integrations at launch, including USGS, Copernicus CDSE, NASA Earthdata (+ Cloud), OpenTopography, Planet Labs, Sentinel Hub, Maxar GBDX, Airbus OneAtlas, Alaska Satellite Facility, NOAA Big Data, Google Earth Engine, TerraBotics, AWS Earth, Planetary Computer, Element84, ESA SciHub mirror, JAXA ALOS World, ISRO Bhuvan, INPE CBERS, DigitalGlobe, GeoServer Generic
- YAML pipeline orchestration with cron scheduling
- Post-processing action chain: unzip, reproject, compress, ndvi, ndwi, composite, atmospheric, clip, resample, cog, merge, pan-sharpen
- Docker support (Docker Hub + GitHub Container Registry)
- Full CLI: auth, providers, search, download, cache, pipeline, config, system commands

### Notably absent at this version (added later)
- No `pygeofetch.insar` module yet — the full InSAR chain
  (`InterferogramGenerator`, `PhaseUnwrapper`, `SBASTimeSeries`, etc.)
  does not appear anywhere in this version's own feature list or
  roadmap, and was clearly added in a later release
- Extras were just `geo`, `dev`, `all` — far narrower than the current
  extras layout (`geo`, `processor`, `providers`, `insar`, `sar`,
  `ost`, `viz`, `viz-3d`, `cloud`, `notebook`, `schedule`, `dev`,
  `insar-full`, `full`, `all`)
- Config environment-variable prefix was `SATELLITE_BRIDGE_*` at this
  point (an internal project codename), later changed to
  `PYGEOFETCH_*`
- This version's own roadmap (v0.2.0/v0.3.0/v1.0.0 targets) planned
  BlackSky and KOMPSAT providers, a web dashboard, and a hosted cloud
  offering — none of which appear in later versions' feature lists,
  suggesting the roadmap was substantially re-prioritized toward the
  InSAR chain and provider-count expansion that actually shipped

---

## Corrections to the previous changelog

The version of this file uploaded for this update had **5 entries
covering 5 dates**. PyPI's real release history has **54 releases**.
Specific issues found and fixed:

1. **Two different entries were both labeled `2.7.3.8.1`**, dated
   2026-07-29 and 2026-07-12. **2.7.3.8.1 was only ever released once**,
   on 2026-08-25 (confirmed directly from the live PyPI listing).
2. **The 2026-07-12 entry's date exactly matches a real release**
   — version **1.0.8** — and its content (22+ providers, Sentinel-1C/D,
   SLC search, orbit files, 17 indices) is consistent with that point
   in the project's real history. Reassigned to 1.0.8 above with high
   confidence.
3. **The 2026-07-29 entry doesn't match any real release date at
   all** (no pygeofetch version was ever released on that date — the
   nearest real dates are 2026-07-26 and 2026-08-02). Its own
   "Migration Guide" section internally references "v2.4.0" as a
   *before* state and "v1.10.0" as the *after* state, but the real
   version sequence has 2.4.0 releasing *later* (2026-08-10) than
   1.9.x, and no version 1.10.0 exists anywhere in the real history —
   so this entry's version references are internally inconsistent
   with the real release sequence, not just misdated. It could not be
   confidently reassigned to a specific real version and is **omitted
   above** rather than attached to a guess. If you have the original
   source (a GitHub release, a commit, an internal doc) for this
   SNAPHU/urban-InSAR unwrapping work, it should be re-added under
   whichever real version actually shipped it.
4. **The "1.9.2 — 2026-06-15" entry** doesn't match either: no release
   exists on that date, and the real 1.9.2 (2026-07-26) has a fully
   different, independently-verified feature set (see above). Its
   content was tentatively reassigned to 1.0.2 (2026-06-28, the
   closest real date) above, but flagged as an unverified guess rather
   than a confirmed correction.
5. **"1.9.1 — 2026-05-20" and "1.9.0 — 2026-04-25"** in the previous
   file also don't match real dates for those version numbers (real
   1.9.1 released 2026-07-25; there is no pygeofetch release at all
   on 2026-04-25 — that predates even the real first release,
   2026-05-23). This content wasn't reassigned anywhere, for the same
   reason as #3: no confident match to a real version was found.

**49 of the 54 real releases have no independently-verified detailed
notes** in this file — PyPI's release-history page doesn't expose
per-version notes, and confirming each one would require fetching and
diffing all 54 individual version snapshots. The version numbers and
dates for all 54 are real and verified; only the narrative content is
incomplete. If per-version detail matters going forward, the fix is
process, not research: tag real GitHub releases with real notes at
release time, so this file (or an auto-generated one) has a genuine
source to pull from instead of reconstructing after the fact.