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

## Decisions needed before P1 starts

1. **Test environment.** May I create a conda env (Python 3.12) and `pip install -e ".[test,geo,sar]"`
   so the baseline suite can run? Nothing can be verified without it.
2. **Python floor (0.3).** Drop 3.9 everywhere (pyproject, classifier, CI, docs)?
3. **Filter outputs change (1.6).** Fixing Lee/Frost/Gamma changes numeric output. OK to change
   the default behaviour, with `legacy=True` preserving the old numbers plus a DeprecationWarning?
4. **Uncommitted work.** 18 files are modified (the version bump to 2.7.3.6 plus stack-selection edits).
   Should I leave them alone and commit only my own files per item? I recommend that you commit or stash
   your edits first, so each of my commits stays clean and reviewable.
5. **Backends (0.1).** Remove the `backend=` claim from the docstring, or wire the orphaned
   sarxarray/OST backends into `SARProcessor`? (Recommend: fix the docstring; OST is SNAP-based
   and violates the no-SNAP rule.)

## Proposed P0/P1 commit sequence (one PR-sized commit each, each with a regression test)

1. P0.1 consolidate SARProcessor (shim + engine/_native repoint) + coherence regression test via `client.sar`.
2. P0.3 Python floor.
3. P1.2 `change_threshold_db` + DeprecationWarning + CLI flag + template.
4. P1.3 nodata = 255, valid = input ∩ reference, pixel counts in metadata.
5. P1.4 `preprocess.collocate` + CRS/transform check in flood_map.
6. P1.1 calibration: LUT route / explicit constant / `approximate=True` gate / gamma0 direction / `input_is_calibrated`.
7. P1.5 `input_scale`, normalized-convolution nodata, `sar.multilook`.
8. P1.6 literature filter forms + analytic ENL tests.
