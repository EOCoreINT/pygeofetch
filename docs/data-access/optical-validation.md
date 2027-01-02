# Optical Data Validation & Preflight

A pre-download data-quality gate for optical imagery (Sentinel-2,
Landsat, and any other provider's `SatelliteData` results) — the same
position in the pipeline, and the same philosophy, as InSAR's own
`pygeofetch.insar.preflight`: catch confirmed acquisition-
planning mistakes *before* bandwidth is spent, distinguish HARD
failures (reject the scene) from WARNINGS (log and proceed), and make
every check independently toggleable.

:::{note}

`pygeofetch.validation` requires `shapely` (the `geo` or `insar`
extra). It's imported lazily — a base `pip install pygeofetch` never
requires it, and neither does `PyGeoFetch()` unless optical validation
is actually turned on.
:::
## Overview

Optical scenes can be unsuitable for a given job in ways that search filters do not catch: the footprint may cover only a corner of your area, a band you need may be missing, the processing level may be the wrong one, or the date may fall outside the window you meant. Downloading such a scene costs bandwidth and time, and you find out only afterwards. Optical validation puts a quality gate in front of the download so that those scenes are rejected, or flagged, before any data moves.

The simplest way to use it is to switch it on when you create the client. From then on every search and download is checked against your area and your settings: scenes that fail a hard check are removed from the results, and softer concerns are logged as warnings. You can also run the validator on its own, on any list of scenes, when you want to inspect the verdicts without changing your pipeline. Each check can be turned off independently, which matters for radar searches, where optical-specific checks such as required bands do not apply.

## Quick start — wired into search() and download()

The simplest way to use this is the built-in toggle on `PyGeoFetch`
itself — no manual wiring needed:

```{code-block} python
:class: gf-in

from pygeofetch import PyGeoFetch
from pygeofetch.models import SearchQuery

# Every search() and download() call now validates automatically
pf = PyGeoFetch(log_level="WARNING", validate_optical=True)

query = SearchQuery(
    bbox=(-74.02, 40.70, -73.93, 40.82),
    start_date="2024-06-01",
    end_date="2024-06-20",
    satellites=["Sentinel-2"],
    cloud_cover_max=40,
)
results = pf.search(query, providers=["element84"])
```

```{code-block} text
:class: gf-print

┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-74.020, 40.700, -73.930, 40.820]                          │
│ Date range : 2024-06-01  →  2024-06-20                                   │
│ Cloud max  : 40.0%                                                       │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                        7 scenes   0.8s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2A_18TWL_20240618_0_L2A                   │ 2024-06-18 │ sentinel-2a    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
│ S2A_18TWL_20240615_0_L2A                   │ 2024-06-15 │ sentinel-2a    │ 16%    │ —       │ —            │ —           │ —     │ 0.73  │ element84            │
│ S2B_18TWL_20240603_0_L2A                   │ 2024-06-03 │ sentinel-2b    │ 35%    │ —       │ —            │ —           │ —     │ 0.66  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  3 scenes found  ·  0.8s
04:36:14 WARN [optical_validator] Scene S2B_18TWL_20240603_0_L2A [CLOUD_COVER_EXCEEDED]: cloud cover 34.6% exceeds threshold 20.0%
```

`results` already excludes anything with too little AOI coverage, missing bands, the wrong processing level, or an
out-of-range date. The area is derived automatically from the query's own bbox or geometry. Scenes over the cloud
threshold are kept, with a warning.

Toggle per call instead of (or in addition to) at construction time:

```{code-block} python
:class: gf-in

pf = PyGeoFetch(log_level="WARNING")  # validation off by default

results = pf.search(query, providers=["element84"], validate_optical=True)  # on for just this call
# pf.download(results, "data", validate_optical=True) checks once more before spending bandwidth
```

```{code-block} text
:class: gf-print

┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-74.020, 40.700, -73.930, 40.820]                          │
│ Date range : 2024-06-01  →  2024-06-20                                   │
│ Cloud max  : 40.0%                                                       │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                        7 scenes   0.3s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2A_18TWL_20240618_0_L2A                   │ 2024-06-18 │ sentinel-2a    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
│ S2A_18TWL_20240615_0_L2A                   │ 2024-06-15 │ sentinel-2a    │ 16%    │ —       │ —            │ —           │ —     │ 0.73  │ element84            │
│ S2B_18TWL_20240603_0_L2A                   │ 2024-06-03 │ sentinel-2b    │ 35%    │ —       │ —            │ —           │ —     │ 0.66  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  3 scenes found  ·  0.3s
04:36:14 WARN [optical_validator] Scene S2B_18TWL_20240603_0_L2A [CLOUD_COVER_EXCEEDED]: cloud cover 34.6% exceeds threshold 20.0%
```

:::{warning}

The default `required_bands` (`B02, B03, B04, B08, SCL`) are optical
band names. Don't enable `validate_optical` for SAR/InSAR searches —
every SAR scene would fail the missing-bands check. Either leave it
off for those, or pass a config with `check_required_bands=False`.
:::
## Direct use — as its own module

For more control (custom configs per AOI, validating scenes from a
saved GeoJSON file that never went through `search()`, or just
wanting the full per-scene report rather than a filtered list):

```{code-block} python
:class: gf-in

from datetime import date

from shapely.geometry import box
from pygeofetch.validation import OpticalPreflightValidator, OpticalValidationConfig

validator = OpticalPreflightValidator(OpticalValidationConfig())
aoi = box(-74.02, 40.70, -73.93, 40.82)

safe_results = validator.run_preflight(
    results, aoi, start_date=date(2024, 6, 1), end_date=date(2024, 6, 20)
)
len(safe_results), "of", len(results)
```

```{code-block} text
:class: gf-print

04:36:14 WARN [optical_validator] Scene S2B_18TWL_20240603_0_L2A [CLOUD_COVER_EXCEEDED]: cloud cover 34.6% exceeds threshold 20.0%
```

```{code-block} text
:class: gf-out

(3, 'of', 3)
```

`run_preflight()` accepts `SatelliteData` objects (what
`PyGeoFetch.search()` returns) *or* plain STAC-like dicts, and returns
them in the same representation and order they arrived in — no
conversion needed either side, so it slots directly between `search()`
and `download()`.

## Configuration — every check independently toggleable

```{code-block} python
:class: gf-in

from pygeofetch.validation import OpticalValidationConfig

cfg = OpticalValidationConfig(
    max_cloud_cover_pct=10.0,
    cloud_cover_is_hard_failure=True,
    min_coverage_ratio=0.95,
)
strict = OpticalPreflightValidator(cfg).run_preflight(results, aoi)
[scene.id for scene in strict]
```

```{code-block} text
:class: gf-print

04:36:14 ERRR [optical_validator] Scene S2A_18TWL_20240615_0_L2A [CLOUD_COVER_EXCEEDED]: cloud cover 16.4% exceeds threshold 10.0%
04:36:14 ERRR [optical_validator] Scene S2A_18TWL_20240615_0_L2A rejected [CLOUD_COVER_EXCEEDED]: cloud cover 16.4% exceeds threshold 10.0%
04:36:14 ERRR [optical_validator] Scene S2B_18TWL_20240603_0_L2A [CLOUD_COVER_EXCEEDED]: cloud cover 34.6% exceeds threshold 10.0%
04:36:14 ERRR [optical_validator] Scene S2B_18TWL_20240603_0_L2A rejected [CLOUD_COVER_EXCEEDED]: cloud cover 34.6% exceeds threshold 10.0%
```

```{code-block} text
:class: gf-out

['S2A_18TWL_20240618_0_L2A']
```

| Field | Default | Description |
|---|---|---|
| `check_aoi_coverage` | `True` | Reject scenes whose footprint doesn't sufficiently overlap the AOI. |
| `min_coverage_ratio` | `0.8` | Minimum fraction of the AOI's area the scene must cover, `[0, 1]`. |
| `check_cloud_cover` | `True` | Flag scenes exceeding `max_cloud_cover_pct`. |
| `max_cloud_cover_pct` | `20.0` | Cloud cover threshold, percent. |
| `cloud_cover_is_hard_failure` | `False` | If `True`, exceeding the threshold rejects the scene instead of just warning. |
| `check_snow_ice_cover` | `False` | Off by default — most providers don't report it consistently, and it's irrelevant to most AOIs. |
| `max_snow_ice_pct` | `10.0` | Snow/ice cover threshold, percent. |
| `check_required_bands` | `True` | Reject scenes missing any `required_bands`. |
| `required_bands` | `["B02","B03","B04","B08","SCL"]` | Matched via pygeofetch's band-alias table — see the note below, not just a case-insensitive string match. |
| `check_processing_level` | `True` | Reject scenes not at `expected_level`. |
| `expected_level` | `"Level-2A"` | Matched loosely — `"L2A"`, `"Level-2A"`, `"S2MSI2A"`, pygeofetch's own `ProcessingLevel.L2A`, and a STAC collection id like `"sentinel-2-l2a"` all compare equal — see the note below. |
| `check_nodata_margins` | `False` | Heuristic: flag scenes where the AOI sits mostly in the scene's edge margin. Off by default to avoid false positives on legitimately edge-adjacent AOIs — see the note below. |
| `nodata_margin_buffer_deg` | `0.01` | How far to shrink the footprint inward (degrees, ~1 km at the equator) before checking AOI overlap. |
| `nodata_margin_min_aoi_fraction` | `0.5` | Minimum fraction of the AOI that must fall within the shrunk footprint to be considered safe. |
| `check_temporal_bounds` | `True` | Reject scenes outside `[start_date, end_date]`. |
| `treat_warnings_as_errors` | `False` | If `True`, any WARNING (not just ERROR) excludes the scene from the returned list. |

The most consequential checks (AOI coverage, cloud cover, required
bands, processing level, temporal bounds) default **on**. Heavier or
more niche checks (snow/ice cover, nodata margins) default **off** — a
disabled check costs nothing; it's simply skipped.

:::{note}

**`validate_nodata_margins` is a but inherently approximate
heuristic**, not a raster-level check — it can't see actual per-pixel
no-data masks, since those don't exist until the file is downloaded.
It shrinks the scene footprint inward by `nodata_margin_buffer_deg`
and checks how much of the AOI still falls within that shrunk shape.
It catches the common "AOI clips the corner of the swath" case, not
cloud-masked interior gaps — that's not a margin issue and isn't this
check's job.
:::
:::{danger}

**STAC providers and `required_bands` / `expected_level`.** For STAC-based providers
(`aws_earth`, `element84`, `planetary_computer`, `sentinel_hub`), validation handles two
specifics:

1. **Band names.** Earth Search v1 and AWS Earth items expose Sentinel-2 bands under semantic
   asset keys (`red`, `green`, `blue`, `nir`, `scl`) rather than `B04`, `B03`, `B02`, `B08`,
   `SCL`. `required_bands` is matched through pygeofetch's band-alias table
   (`pygeofetch.models.satellite_data._ALIAS_TO_CANONICAL`, the same table `resolve_band_keys()`
   uses for downloads), so `"red"` is recognised as `B04`.
2. **Processing level.** STAC items do not reliably carry a processing level.
   `SatelliteData.from_stac_item()` derives one from the collection id (for example
   `sentinel-2-l2a` gives `L2A`) when no explicit property exists. The validator does not use
   `s2:processing_baseline`, which is a version string such as `05.10`, not a level.

With the default configuration, Sentinel-2 L2A scenes from these providers pass validation.
:::
## AOI coverage and multi-tile satellites

If `check_aoi_coverage` rejects every result from a wide-swath,
tiled satellite (Sentinel-2's MGRS tiles, Landsat's WRS-2 scenes), and
your AOI spans a tile boundary, **this is the check working
correctly, not a bug**. A single Sentinel-2 tile covering only the
western half of your AOI cannot reach 80% AOI coverage on
its own — no matter how good the actual scene is — because the other
half of the AOI is served by a *different* tile entirely. Confirmed
directly: a search returning results from tiles `18TXK`,
`18TXL`, `18TWK`, and `18TWL` for one bbox means that bbox spans a
2×2 grid of tiles, and each individual scene's low coverage number is
an accurate description of geometry, not a defect.

For AOIs that legitimately span multiple tiles:
- Lower `min_coverage_ratio` to reflect that no single scene will ever
 fully cover the AOI (e.g. `0.15`–`0.3` depending on how many tiles
 the AOI spans), and rely on `--max-items`/multiple downloads to
 build a full mosaic, **or**
- Disable `check_aoi_coverage` for multi-tile searches and rely on the
 other checks (bands, cloud cover, processing level, date range)
 instead, **or**
- Use a smaller AOI that fits within a single tile when the workflow
 needs one scene, not a mosaic.

## Hard failures vs. warnings

| | Behavior | Examples |
|---|---|---|
| **Hard failure** (`ERROR`) | Scene excluded from `run_preflight()`'s returned list; logged as an error | Missing required band, 0% AOI coverage, wrong processing level, out-of-range date |
| **Warning** (`WARNING`) | Scene kept; logged as a warning | Cloud cover above threshold (unless `cloud_cover_is_hard_failure=True`), snow/ice above threshold, nodata-margin risk |

```{code-block} python
:class: gf-in

report = validator.validate_scene(results[-1], aoi)

print("passed:  ", report.passed)     # bool
print("errors:  ", report.errors)     # list[ValidationIssue], ERROR severity only
print("warnings:", report.warnings)   # list[ValidationIssue], WARNING severity only
print("metrics: ", report.metrics)
```

```{code-block} text
:class: gf-print

passed:   True
errors:   []
warnings: [ValidationIssue(code='CLOUD_COVER_EXCEEDED', severity='WARNING', message='cloud cover 34.6% exceeds threshold 20.0%')]
metrics:  {'aoi_coverage': 1.0, 'cloud_cover_pct': 34.609976}
```

## Custom exception

```{code-block} python
:class: gf-in

from pygeofetch.validation import OpticalValidationError

try:
    validator.validate_bands(["B02", "B03"])  # missing B04, B08, SCL
except OpticalValidationError as exc:
    print(f"Scene {exc.scene_id} rejected [{exc.code}]: {exc.reason}")
```

```{code-block} text
:class: gf-print

Scene <pending> rejected [MISSING_BANDS]: missing required band(s): B04, B08, SCL
```

`OpticalValidationError` is a `ValueError` subclass, so existing
`except ValueError` call sites keep working unchanged. It's raised
directly by the low-level `validate_bands()` method; `run_preflight()`
itself never raises per-scene — hard failures are filtered out and
logged, not raised, so a few bad scenes in a large search never abort
the whole run.

## Full method reference

| Method | Returns | Notes |
|---|---|---|
| `validate_aoi_coverage(footprint, aoi)` | `float` | Fraction of the AOI's area covered by the scene footprint, `[0, 1]`. Coverage of the AOI, not a symmetric IoU. |
| `validate_cloud_cover(scene)` | `float` | Cloud cover percentage, `0.0` if unreported. |
| `validate_snow_ice_cover(scene)` | `float` | Snow/ice cover percentage, `0.0` if unreported. |
| `validate_bands(available_assets)` | `list[str]` | Present required bands; raises `OpticalValidationError` if any are missing. |
| `validate_processing_level(scene)` | `bool` | Loose alias matching against `expected_level`. |
| `validate_nodata_margins(footprint, aoi)` | `bool` | The geometry-only heuristic described above. |
| `validate_temporal_bounds(dt, start, end)` | `bool` | Inclusive range check; missing dates are not treated as failures. |
| `validate_scene(scene, aoi, start_date=None, end_date=None)` | `SceneValidationReport` | Runs every enabled check against one scene. `aoi` may be `None` — AOI-dependent checks are skipped gracefully rather than raising. |
| `run_preflight(catalog_results, aoi, start_date=None, end_date=None)` | `list[SatelliteData \| dict]` | The main orchestrator — validates every scene, logs issues, returns the safe subset. |

## Real footprint geometry, with a bbox fallback

Like the rest of pygeofetch's provider layer, `validate_aoi_coverage`
uses a scene's footprint geometry when the provider supplies it,
falling back to a bbox rectangle when it doesn't — see
[Providers](providers.md) for which providers return precise
footprint geometry today.
