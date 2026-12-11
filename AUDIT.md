# AUDIT — SNAP/GEE-free Sentinel-1 GRD hazard-mapping workflow

Audited: working tree on `main` (HEAD `cc910e5`, package version `2.7.3.6`, uncommitted
version-bump edits present and untouched). Every finding below was read in the current
source, not taken from the wheel. Line numbers refer to the current working tree.

Status key: **CONFIRMED** (defect/gap exists as described), **REFUTED** (not a defect —
documented, not "fixed"), **PARTIAL** (partly true / more nuanced than stated),
**NEW** (defect found during the audit that the mission brief did not list).

---

## 0. Baseline

| Check | Result |
|---|---|
| `pytest tests/` | Env `pygeofetch-dev` (conda, Python 3.12, `pip install -e ".[test]"`, as in CI). 911 tests collected; **5 pre-existing failures**, unrelated to this work: 4 GUNW tests need `h5py`, which the `[test]` extra does not install (`tests/insar/test_campaign_tools.py`, `tests/insar/test_timeseries_tools.py`), and `test_alaska_satellite_facility.py::TestAuthentication::test_rejected_credentials_raise_not_silently_succeed` (does not raise). "Green" in later phases means *no new failures* beyond these 5 until they are fixed separately. |
| `check_docs.py` | Pre-existing: reports `cli-commands.md` stale, but the only diff is whitespace in two multisensor help strings (Click formatting). Not caused by these changes. |
| Docs tooling | Lives at `docs/tools/check_docs.py` and `docs/tools/gen_cli_reference.py` (the brief says `tools/`; there is no top-level `tools/`). |

---

## P0 — Audit & consolidation

### 0.1 Two `SARProcessor` implementations — **CONFIRMED, and worse than described**

- `pygeofetch/processing/sar.py` (415 lines) and `pygeofetch/sar/processor.py` (419 lines)
  are byte-identical **except `coherence()`**.
- **`client.sar` is backed by the *stale* copy:** `core/engine.py:45,161` →
  `processing.sar.SARProcessor`. `processing/__init__.py:11` re-exports the same copy, and so does
  `sar/_native.py:13` (the "native backend").
- The fixed copy is `sar/processor.py`. Its `coherence()` reads complex bands with
  `src.read(1)` and calls `utils.sar_math.estimate_interferometric_coherence`. The copy behind
  `client.sar` (`processing/sar.py:367-392`) still does
  `_safe_read_band(...)[0].view(np.complex64)`. `_safe_read_band` casts to real float32, so
  the imaginary part is lost before the `.view()` runs. **`client.sar.coherence()` on complex
  SLCs is still broken** (NEW consequence of the duplication).
- `pygeofetch.sar.SARProcessor` (exported at `sar/__init__.py:37`; `AdvancedSARProcessor` at
  `__init__.py:65`) is the plain class with no backend argument. The docstring at
  `sar/__init__.py:15` advertises `SARProcessor(backend="sarxarray")`, which would raise
  `TypeError`. `sar/_native.py`, `_sarxarray.py` and `_ost.py` define backend classes that
  nothing imports (orphaned).
- **DONE (P0.1):** `processing/sar.py` is canonical and now holds the coherence fix (shared `utils.sar_math` estimator, phase-preserving complex read, shape-mismatch guard). `sar/processor.py` is a re-export shim. This reverses the direction first proposed: keeping the canonical class where `client.sar` already imports it leaves the import graph unchanged (`import pygeofetch.processing` does not pull in `pygeofetch.sar`). The `backend=` docstrings are corrected (`sar/__init__.py`, `sar/pipelines.py`); the orphaned backend modules are left untouched. Test: `tests/test_sar_processor_consolidation.py`.
- **Related duplicate (NEW):** `core/orbits.py` and `insar/orbits.py` have the same function
  set (a 23-line diff; `insar/orbits.py:13` already imports `fetch_orbit_file` from core).
  Consolidate them the same way during P2.1.

### 0.2 Inventory — what exists, and the precise gaps

| Capability | Exists at | Status / gap |
|---|---|---|
| Real LUT calibration + thermal noise | `sar/extraction.py:449` `GRDExtractor.extract_sigma0` (DN²−N → /A² → dB; LUT `_VectorLut` :143, azimuth noise `_AzimuthNoise` :217) | Sound. Supports `sigmaNought`/`betaNought`/`gamma` LUTs. Writes GeoTIFF tags `CALIBRATION`, `UNITS`, `NOISE_REMOVED`, `TERRAIN_CORRECTED` (:741-748), which give a provenance hook for 1.1d. No JSON sidecar. |
| Despeckle (lee/enhanced_lee/frost/gamma/boxcar) | `processing/sar.py:48` | Domain and nodata defects (1.5); filter math deviates from the literature (1.6). |
| `flood_map` | `processing/sar.py:221` | Defects 1.2, 1.3, 1.4. |
| SAR pipelines (5) | `sar/pipelines.py` | Built on the pseudo-calibration (admitted at :17-26). `change_detection_pipeline` checks shape only, not CRS/transform (:295). |
| Multi-sensor flood | `multisensor/flood_mapping.py:32` | Calls `flood_map` with a fixed threshold, so it inherits 1.2–1.4. |
| `viz.quicklook` / `plot_raster` | `viz/plot.py:1152` / `:553` | Exists; extend in P6.1. |
| preprocess.mosaic / composite / clip / reproject / resample | `processing/preprocessor.py:1693 / 1748 / 675 / 570 / 1444` | **Mosaic and composite are domain-blind** (see 3.5, 5.3). |
| post.zonal_stats / vectorize / cog | `processing/postprocessor.py:248 / 39 / 553` | No `rasterize`, no `exposure`, no equal-area km². |
| Orbit fetcher (POEORB/RESORB, cache) | `core/orbits.py:87` (+ duplicate `insar/orbits.py`) | Reusable for 2.1. |
| Orbit parsing + range-Doppler solver | `insar/geolocation.py:53` `parse_orbit_file`, `:135` `interpolate_orbit_state`, `:370` `find_zero_doppler_time`, `:461` `solve_ground_point` | **Reusable core for 2.3.** Today it is SLC-oriented; GRD needs ground-range→slant-range (SRGR) polynomials from the annotation. |
| Radar geometry on sparse grids | `insar/radar_geometry.py:241` `compute_geometry_nodes` | Pattern reusable for the 2.3 LUT. |
| DEM sampler | `insar/topo.py:50` `DemSampler(path, geoid_offset_m=0.0)` | **A scalar geoid offset only.** No EGM2008 grid exists anywhere (2.2 gap). |
| DEM fetcher | **none in insar.** DEMs are user-supplied. Collections exist: PC `cop-dem-glo-30` (`providers/planetary_computer.py:92`), Element84 :80, AWS :89, OpenTopography `COP30` :63 | 2.2 builds a `client.dem` service over these providers; no new provider integration is needed. |
| JRC GSW | PC `jrc-gsw` (`planetary_computer.py:94`) | ID present; verify at runtime. |
| ESA WorldCover | **missing** from the PC map | Add `esa-worldcover` (verify the ID). |
| PC Sentinel-1 RTC | PC `sentinel-1-rtc` (`planetary_computer.py:84`) | **A candidate γ⁰ golden-file source for 2.3**, alongside HyP3. |
| Terrain correction | `sar/_native.py:28` raises `NotImplementedError("requires SNAP")` | Gap: P2.3. |
| Validation | `validation/optical_validator.py` only | No `accuracy`, no confusion matrix (4.2 gap). |
| Area utilities | `utils/geo_utils.py:109` `bbox_area_km2` (haversine width at `min_lat` × height) | Approximate bbox area only; no raster pixel area. `utils/area.py` is absent (Ground Rule 7 gap). |

### 0.3 Python requirement — **CONFIRMED (inconsistent in 5 places)**

`pyproject.toml:30` `requires-python=">=3.9"`, classifier :22 (3.9), CI matrix
`.github/workflows/tests.yml:42` includes 3.9, and `docs/getting-started/installation.md:3-8` says 3.9 is supported.
**But** `README.md:47` says 3.10+ and commit `cc910e5` says "require Python 3.10". The brief
states CI is >=3.10; it is not (CI still tests 3.9). **Proposed:** move everything to
>=3.10, remove the 3.9 classifier, CI entry and `eval_type_backport` marker (:54), and update
installation.md. Needs your OK because it drops a declared interpreter.

---

## P1 — Correctness fixes

### 1.1 Pseudo-calibration — **CONFIRMED + NEW sign error**

- `processing/sar.py:186` `A = 1.0` hard-coded; `:187` `calibrated = data**2 / A**2`.
- `:189-194` fixed 38° incidence for gamma0 and beta0.
- **NEW: gamma0 has the wrong direction.** `:191` computes `σ⁰·cos θ`. The definition is
  γ⁰ = σ⁰ / cos θ. The result is off by a factor of cos²θ (≈ −2.1 dB at 38°), not just
  "approximate". beta0 (`σ⁰/sin θ`, :194) is the right direction but uses a fixed θ.
- The pipelines inherit this (`sar/pipelines.py:117`, `:510`) and admit it at :17-26.
- `in_db` is applied, but nodata handling uses `data == nodata` after squaring (:202), on the
  original `data`, which is still correct. OK.
- Fix route: reuse `extract_sigma0` (LUT `gamma` gives ellipsoid γ⁰ without needing an
  incidence angle) and detect already-calibrated inputs through the existing GeoTIFF tags.

### 1.2 Threshold coupling — **CONFIRMED**
`processing/sar.py:279` `change_threshold = abs(threshold * 0.5)`; documented only in passing
at :235-236. CLI `sar flood-map` (`cli/sar_commands.py:78-100`) has no change-threshold option.

### 1.3 Nodata written as land — **CONFIRMED**
`:289` `result = water_mask.astype(np.uint8)` sets invalid pixels to 0, while `:301` declares
nodata=255. The reference's own nodata is ignored (`:277` discards it: `ref_d, _, _ = ...`).
A NaN reference pixel gives `change = NaN`, which compares False, so the pixel becomes "land".

### 1.4 Spatial alignment — **CONFIRMED**
`:277` `self._read(..., ref_shape=data.shape)` resamples by shape only, with no CRS or
transform check. The same pattern appears in `composite` (`preprocessor.py:1790`, `out_shape=ref_shape`) and
in `coherence` (`processing/sar.py:389`). `test_raster_collocation_integration.py` exists:
check it for a reusable collocation helper before writing `preprocess.collocate`.

### 1.5 Despeckle domain + nodata — **CONFIRMED**
No `input_scale` argument. Filters run on raw values (`:84-129`), while `extract_sigma0`
defaults to dB. `:82` `work = np.where(valid, data, 0.0)` zero-fills nodata into the window
statistics. The docstring (:60) says "linear amplitude or power", but the Lee/Gamma noise model
`mean²/L` is the **intensity** model and is wrong for amplitude. There is no `multilook` op.

### 1.6 Filter math — **CONFIRMED (all four deviate)**
- **Lee (`:87-92`) — a real defect, not just a deviation.** `k = var/(var + mean²/L)`. In a
  homogeneous L-look intensity area, var = mean²/L, so **k = 0.5**, and the filter keeps half
  the speckle where it should smooth fully (k→0). Lee (1980) gives k = (Cᵢ² − Cᵤ²)/(Cᵢ²(1+Cᵤ²)), clipped to [0,1].
- **Enhanced Lee (`:94-109`)**: C_max = 3·Cᵤ instead of Lopes' √(1+2/L), and a linear ramp
  instead of the exponential weight exp(−K(Cᵢ−Cᵤ)/(C_max−Cᵢ)).
- **Frost (`:111-119`)**: not Frost. It is a Gaussian blur with a σ derived from the **global**
  `cv.mean()` (scene-dependent, so it is non-local), blended by `exp(−cv·window)`. Frost (1982) uses
  a per-pixel exponential kernel exp(−K·Cᵢ²·|t|).
- **"gamma" (`:121-129`)**: is not Gamma-MAP (Lopes 1990). It is a Kuan-like weight with the
  wrong denominator (`var + mean²/L` instead of `var(1+1/L)`).
- Proposal: implement the literature forms under the existing names, and keep the old
  behaviour reachable via `legacy=True` with a DeprecationWarning (outputs will change,
  which needs your OK).

---

## P2 — Geometry & radiometry core

| Item | Status | Evidence / note |
|---|---|---|
| 2.1 Orbit service for GRD | **PARTIAL** | Fetcher exists (`core/orbits.py:87`, precise/restituted, cache). Gaps: no `kind="auto"` fallback, no `client.sar.get_orbit`, duplicate module. |
| 2.2 DEM service + geoid | **CONFIRMED gap** | No fetcher. Geoid handling is the scalar `geoid_offset_m` (`insar/topo.py:53`). Need an EGM2008 grid: shipping it (~tens of MB at 1′, or a coarser 15′ grid) versus fetching it on demand from PROJ-data (`us_nga_egm08_25.tif`) is a decision. |
| 2.3 Range-Doppler TC | **CONFIRMED gap** | Native backend raises (`sar/_native.py:28`). Solver primitives exist in `insar/geolocation.py`. GRD needs SRGR polynomials parsed from `coordinateConversionList`; `insar/annotation.py` currently parses SLC geometry only. |
| 2.4 Small (2011) flattening | **CONFIRMED gap** | — |
| 2.5 Standalone LIA / layover-shadow | **CONFIRMED gap** | `insar/topo.py:149` `_slope_mask` is InSAR-specific. |
| 2.6 Extraction hardening | **PARTIAL** | DN=0 → NaN: **REFUTED as a defect** (`extraction.py:710,725`). Crop origin: tests exist. Sub-swath seams: range-noise vectors are `np.interp` across the full width (`:163`), so values are linearly blended across IW1/IW2/IW3 jumps between sample points. Azimuth-noise blocks are rectangle-exact (`:242-256`), but overlapping blocks use last-write-wins. Needs a test on a real merged-GRD annotation before claiming either way. |
| 2.7 Border noise | **REFUTED as a need** for IPF ≥ 2.90. No remover exists, and none will be built. Document this; an optional legacy trim is low priority. |

---

## P3 — Science layer

| Item | Status | Evidence |
|---|---|---|
| 3.1 flood v2 | CONFIRMED gap | Single binary output, no classes/dual-pol/ratio raster. |
| 3.2 Thresholding suite | CONFIRMED gap | Only fixed thresholds exist anywhere. |
| 3.3 Masks | CONFIRMED gap | `jrc-gsw` ID present; `esa-worldcover` absent from the PC map. |
| 3.4 Ancillary fetchers | CONFIRMED gap | — |
| 3.5 Composite domain | **CONFIRMED defect** | `preprocessor.py:1748` `composite` takes `nanmean`/`nanmedian` of whatever it is given, with no domain awareness. A dB stack is averaged in dB. It also resamples by shape only (:1790, bilinear). Quegan-Yu, max-extent and persistence are absent. |
| 3.6 Cleanup (MMU / morphology) | CONFIRMED gap | `post.smooth`/`regularize` exist (`postprocessor.py:131,180`) and may be reused. |

## P4 — Validation & impact

| Item | Status | Evidence |
|---|---|---|
| 4.1 `post.rasterize` | **CONFIRMED absent** | grep finds no `def rasterize`. |
| 4.2 `validation.accuracy` | CONFIRMED absent | `validation/` has only optical_validator. |
| 4.3 Exposure | CONFIRMED absent | zonal_stats has no equal-area output. |
| 4.4 S2 validation path | Unverified | Needs a real L2A scene, which needs your credentials/network approval. |

## P5 — Search & stack

| Item | Status | Evidence |
|---|---|---|
| 5.1 `relative_orbit`, `instrument_mode` | **CONFIRMED absent** from `models/search_query.py` (fields :132-180; `pass_direction` exists :156). Copernicus already *reads* `relativeOrbitNumber` from results (`providers/copernicus.py:645`) and filters `orbitDirection` server-side (:527), but has no relativeOrbit/mode filter. Slice attributes still need checking for preservation. |
| 5.2 GRD slice-aware stack | **CONFIRMED gap** | `insar/stack_selection.py:303` dedups to one product per (track, date). `stack_selection.py` has **your uncommitted edits**: P5.2 must wait until those are committed. |
| 5.3 Mosaic | **CONFIRMED defect** | `preprocessor.py:1693` is a bare `rasterio.merge` (`first/last/min/max/sum`): no domain check, no mean policy, no CRS check, no nodata declaration beyond the source profile. |

## P6 — UX / docs

| Item | Status | Evidence |
|---|---|---|
| YAML `flood_map` template | **CONFIRMED defect (NEW detail)** | `cli/pipeline_process_commands.py:124-130` orders **despeckle → calibrate** (the wrong order; the pipelines module itself says to calibrate first), then a fixed threshold of −15. |
| CLI parity | CONFIRMED gap | `sar` group has despeckle/calibrate/flood-map/coherence only. |

## Study-area constants in library code (Ground Rule: none allowed) — **CONFIRMED, PARTIAL scope**

- `processing/sar.py:249` and `sar/processor.py:249`: "(e.g. Accra)" in the `flood_map` docstring.
- `cli/pipeline_process_commands.py:99`: the `ndvi` template hard-codes bbox `-74.1,40.6,-73.7,40.9`.
- Other mentions (`insar/*`, `geotech/risk_mapper.py`, `viz/plot.py`, `providers/copernicus.py`,
  `utils/sar_math.py`, `sar/math.py`) are in validation-history comments, mostly InSAR. They are
  outside this workflow; I propose leaving them and noting them here rather than churning
  unrelated modules. Your call.

---

## Status — P0 and P1 (branch `feat/s1-grd-hazard-workflow`)

Decisions taken: test env `pygeofetch-dev` (Python 3.12, `.[test]`); Python floor 3.10;
corrected filters are the default with `legacy=True` for old numbers; only my own hunks are
committed (user's uncommitted edits untouched); backend docstrings corrected, SNAP-based OST
backend not wired in; P1.5 test fallout resolved by declaring the synthetic data's ENL.

| Item | Status | Commit | Tests |
|---|---|---|---|
| 0.1 One SARProcessor; client.sar coherence on complex SLCs | DONE | `d9e58cb`, docs `874b2f1` | `tests/test_sar_processor_consolidation.py` |
| 0.2 Inventory | DONE (this document) | `d9e58cb` | — |
| 0.3 Python >= 3.10 everywhere | DONE | `1fa6255` | metadata parsed (`tomllib`) |
| 1.1 Calibration: S1 LUT route, explicit constant, no silent A=1, gamma0 = σ⁰/cos θ, per-pixel θ, `approximate`, `input_is_calibrated` | DONE | `0b8f26b` | `tests/test_sar_calibration.py` (σ⁰ within 4e-6 dB of analytic truth over 4780 px) |
| 1.2 `change_threshold_db` | DONE | `d01447a` | `tests/test_flood_map_fixes.py::TestChangeThresholdDb` |
| 1.3 Nodata never land (flood_map + 3 pipelines) | DONE | `e0f1dd9` | `::TestFloodMapNodata`, `::TestPipelineMasksNodata` |
| 1.4 Grid check, `preprocess.collocate`, `processing/grid.py` | DONE | `ae1e0f5` | `::TestCollocate` (2 px offset → < 0.5 px), `::TestFloodMapAlignment` |
| 1.5 Despeckle in linear power, nodata-aware windows, `multilook`, `despeckle_num_looks` | DONE | `49da297` | `tests/test_despeckle_domain.py` |
| 1.6 Literature filter forms | DONE | `be938de` | `tests/test_despeckle_filters.py` |
| 2.0 Provenance sidecars (Ground Rule 5) | DONE | `7044dcf` | `tests/test_provenance.py`, sidecar checks in `test_sar_calibration.py`, `test_sar_pipelines.py` |
| 2.1 Orbit service `get_orbit` (auto fallback, whole-scene coverage, newest file, validated cache) | DONE | `0b2f8df` | `tests/test_orbit_service.py` |
| 2.2 DEM service `client.dem` + EGM2008 geoid (fetched once from PROJ-data, validated) | DONE | `5b4f71e` | `tests/test_dem_service.py` (live: `PYGEOFETCH_LIVE_TESTS=1`, passing) |
| 2.3 Range-Doppler terrain correction `client.sar.terrain_correct` | DONE | `f60a75f` | `tests/test_terrain_correction.py` (synthetic round trip ≤ 2e-5 px; real product: `PYGEOFETCH_TC_GRD`) |
| 2.4 Terrain flattening gamma0_T (Small 2011, area projection) | DONE | `ac73f7a` | `tests/test_rtc.py` (flat and 15° planes within 0.2%) |
| 2.5 Local incidence angle, layover/shadow mask (OPERA codes) | DONE | `ac73f7a` | `tests/test_rtc.py` (ridge extents match H·cot/H·tan of incidence) |
| 3.2 Thresholds: split-based (mixture Ashman's D, scene prior), KI, Otsu | DONE | `6ef6271` | `tests/test_thresholds.py` (within 0.4–0.6 % of the oracle, 0.5–40 % water) |
| 3.5 Composites in linear power, Quegan–Yu, max extent, persistence; `preprocess.composite` domain + grid fix | DONE | `b94b56f` | `tests/test_multitemporal.py` |
| 3.6 Mask cleanup: MMU (true ground area), morphology, nodata-aware | DONE | `d92cfd9` | `tests/test_cleanup.py` |
| 3.1 Flood classification v2 (classes, auto thresholds, dual-pol, ratio, layover/shadow) | DONE | `9a11170` | `tests/test_flood_classify.py` (16-look event: flood 99.7/100 % R/P) |
| 3.3/3.4 Ancillary layers (GSW, WorldCover, HAND) and flood masks | DONE | `fc32bbc` | `tests/test_ancillary.py` (offline tiles) |
| 4.1 `post.rasterize` (extent → no data) | DONE | `0338260` | `tests/test_validation_exposure.py` |
| 4.2 Accuracy: km² confusion matrix, OA/kappa/F1/IoU; Olofsson 2014 sample-based area estimates | DONE | `0338260` | reproduces Olofsson et al. worked example |
| 4.3 Exposure: ground areas, population (counts not interpolated), land cover, zones | DONE | `0338260` | population conserved at finer and coarser grids; Web Mercator /4 at 60° |
| 4.4 Sentinel-2 water reference (MNDWI/NDWI, SCL, BOA offset) | BUILT | `0338260` | synthetic only; real L2A scene deferred |
| 5.1 `relative_orbit`, `instrument_mode` filters (Copernicus, ASF); ASF GRD/polarisation/direction fixes | DONE | `f9a4e35` | `tests/test_search_mosaic.py`; parameter names checked on the live catalogues |
| 5.3 Mosaic: reprojection, mean, power domain, nodata | DONE | `f9a4e35` | `tests/test_search_mosaic.py` |
| 5.2 GRD slice-aware stack | DONE | `d71ed05` | new `sar/grd_stack.py` (stack_selection.py untouched); `tests/test_workflow_extensions.py` |
| Case-study capabilities: Otsu−k·σ, bimodality, sensitivity ensemble, VV/VH disagreement, re-flooding, area series, slope/sea/layer masks + report, ENL, vector exposure, agreement map | DONE | `d71ed05` | `tests/test_workflow_extensions.py` |
| 6.1 YAML `flood_map` template (order, automatic thresholds, mask), `sar_analysis` fix, order check | DONE | `77cd7a1` | `tests/test_pipeline_p6.py` (template runs end to end) |
| 6.2 CLI parity: every workflow step has a command; walkthrough page checked by a test | DONE | `77cd7a1` | `tests/test_pipeline_p6.py::test_walkthrough_commands_exist` |

Suite after P1: 986 passed, 2 skipped, the same 5 pre-existing failures (§0).
Suite after 2.1: 1016 passed, 2 skipped, the same 5 pre-existing failures.
Suite after 2.3: 1047 passed, 6 skipped (live/real-data opt-ins), the same 5 pre-existing failures.
Suite after 2.5: 1061 passed, 6 skipped, the same 5 pre-existing failures.
Suite after 3.1: 1127 passed, 6 skipped, the same 5 pre-existing failures.
Suite after 3.4: 1134 passed, 7 skipped, the same 5 pre-existing failures.
Suite after P4: 1148 passed, 7 skipped, the same 5 pre-existing failures.
Suite after P5.1/5.3: 1165 passed, 7 skipped, the same 5 pre-existing failures.
Suite after P6: 1178 passed, 7 skipped, the same 5 pre-existing failures.
Suite after 5.2 + extensions: 1190 passed, 7 skipped, the same 5 pre-existing failures.

### Behaviour changes users will see

- `calibrate(output_type="gamma0")` values rise by 1/cos²θ (≈ +2.1 dB at 38°) — the old sign error.
- `calibrate()` on a generic raster without `calibration_constant` warns (DeprecationWarning).
- Flood / change / disturbance / target masks write nodata as 255 instead of 0.
- `flood_map` reprojects a reference on a different grid instead of resampling by shape.
- `despeckle()` filters in linear power and ignores nodata in windows; Lee/enhanced Lee/Frost/
  Gamma follow the published formulas. Default pipelines erode ~1 px of water edges unless a
  realistic `despeckle_num_looks` is given (Sentinel-1 IW GRDH ≈ 4.4).

### Residuals and follow-ups (not done)

- **Provenance coverage**: sidecars exist for the SAR chain (2.0); the optical, InSAR and
  multisensor modules do not write them yet. Every later P2–P6 step uses `provenance.record`.
- **CHANGELOG**: not updated — `CHANGELOG.md` and `docs/project/changelog.md` carry the user's
  uncommitted edits. The user's `CHANGELOG.md` edit appears to be a blind replace of `2.7.3.4`
  with `2.7.3.6` that also rewrote historical release entries; to review before committing.
- **Translations**: `docs/locale/*/known-issues.po` still contain the removed coherence entry.
- **CFAR** (`bright_target_detection_pipeline`): background window statistics still include
  nodata (only the output label was fixed in 1.3).
- **Duplicate test file**: `tests/test_flood_mapping_pipeline.py` is an older copy of
  `tests/multisensor/test_flood_mapping_pipeline.py`.
- **`[test]` extra lacks `h5py`** (4 pre-existing failures) and one ASF auth test fails (§0).
- **`check_docs.py`** still reports two pre-existing whitespace hunks in `cli-commands.md`.
- **Terrain correction not yet checked on a real product.** No GRD product was available offline
  and OPERA RTC-S1 needs an Earthdata login. Two opt-in checks are ready: the geolocation-grid
  residuals (`PYGEOFETCH_TC_GRD=<zip>`), and each run's `metadata["geolocation_grid_check"]`.
  The OPERA comparison (cross-correlation offset) is still to be written once a product pair is
  at hand.
- **Flattening and masks not yet compared with OPERA RTC-S1** (same blocker as 2.3: Earthdata
  login). Synthetic geometry only. Layover/shadow edges are uncertain by about one output pixel at
  slope breaks (fold edges), and within a DEM cell of a break the slope itself is the DEM's
  interpolation.
- **Shadow in gamma0_T**: values are kept where the simulated area is at least 2% of A_beta, so
  shadowed pixels can carry values; use the mask. Full scenes at 10 m need about 7 GB of
  temporary disk and on the order of 20 minutes.
- **Deferred real-data checks (P3):** flood_classify on a real event against a reference map;
  the live ancillary tiles (only headers checked, `PYGEOFETCH_LIVE_TESTS=1`); `hand_max_m` and
  `reference_water_min` defaults (15 m, 80 %) are common starting values, not tuned.
- **ASF search behaviour change (5.1):** `product_type="GRD"` now returns GRD scenes (it returned
  none), and `polarisation`/`pass_direction` now filter ASF results (they were ignored).
- **P6 behaviour changes:** `vectorize(threshold=...)` no longer turns no-data pixels into
  polygons; pipeline steps without raster output are written with their real extension; the
  `flood_map` and `sar_analysis` templates changed (see the pipelines page).
- **Still open:** the CHANGELOG entry for P0-P6 (waits for your CHANGELOG.md edits); the
  real-data checks listed above. `insar/stack_selection.py` still dedups to one product per date
  for InSAR stacks; GRD work should use `sar/grd_stack.select_stack`.
- **Mosaic behaviour change (5.3):** inputs in another CRS are reprojected (were misplaced); the
  output declares nodata; dB inputs combine in power.
- **Deferred real-data checks (P4):** `water_reference` on a real L2A scene (band files, SCL,
  offset from `BOA_ADD_OFFSET`); `exposure` with a real population raster (WorldPop/GHS-POP) and
  admin zones; an end-to-end flood map scored against a reference (e.g. a Copernicus EMS outline).
- **P3 validated on synthetic scenes only** (speckle simulated as gamma intensities). Split-based
  thresholds are 0.4–0.6 % of the scene above the oracle error, because speckle in dB is not
  Gaussian. Flood v2 needs despeckled input: raw 4-look change detection loses ~10 % of the flood.
  The increase class (3) uses a given `increase_db` (default 3 dB), not an automatic threshold.
- **`preprocess.composite` behaviour change**: dB-tagged inputs are now composited in linear
  power (legacy=True restores dB averaging with a DeprecationWarning); offset grids are
  reprojected instead of resampled by shape.
- **DEM band seams**: GLO-30 changes longitude spacing at 50/60/70/80°; the 30 m strip between
  bands is interpolated linearly (live: 0.83 m max, 0.10 m RMS at 50°N).
- **Bistatic / timing corrections** are not applied (GRD zero-Doppler times are used as
  annotated); to revisit if real-product residuals show a systematic along-track offset.
- **Orbit files** are validated by a content check (`Earth_Explorer_File` and `<OSV`), not
  parsed; state-vector parsing for terrain correction is in 2.3 (`insar/geolocation.py`).
- `calibrate()` supports a calibration constant but not a generic scale/offset form.
- Sub-swath noise seam behaviour (2.6) still needs a real merged-GRD annotation to test.
