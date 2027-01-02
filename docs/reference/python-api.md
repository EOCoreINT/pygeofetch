# Python API Reference

Use pygeofetch as a library in your own scripts, notebooks, or
applications.

The main entry point is the `PyGeoFetch` class. Data models live in `pygeofetch.models`.

```{contents}
:local:
:depth: 2
:class: this-will-duplicate-information-and-it-is-still-useful-here
```

## Overview

The Python API is organised around one object, the `PyGeoFetch` client, and a small set of models. You describe a request with `SearchQuery`, call `client.search()` to obtain a list of `SatelliteData` scenes, and pass those scenes to `client.download()` or `client.stream()`. Download behaviour is controlled with `DownloadOptions`, and each download returns a `DownloadResult` that records the outcome. Processing capabilities are exposed as namespaces on the same client, for example `client.indices`, `client.preprocess`, `client.sar` and `client.post`, so that one import is enough for most workflows.

Because the models are Pydantic classes, they validate their inputs and can be converted to and from dictionaries and JSON, which makes it easy to store a query, log a result or build requests from configuration. The sections below list the fields of each model, the methods of the client and the namespaces it carries.

## Full workflow example

```{code-block} python
:class: gf-in

from pygeofetch import PyGeoFetch
from pygeofetch.models import SearchQuery, DownloadOptions

client = PyGeoFetch(log_level="WARNING")

# Only for providers that need a login:
# client.add_credentials("usgs", username="user", api_key="your_m2m_application_token")
```

```{code-block} python
:class: gf-in

results = client.search(
    SearchQuery(
        bbox=(-73.985, 40.760, -73.945, 40.805),
        start_date="2024-05-01",
        end_date="2024-06-30",
        cloud_cover_max=10,
        satellites=["Sentinel-2"],
        max_results=50,
    ),
    providers=["element84"],
)
```

```{code-block} text
:class: gf-print

┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-73.985, 40.760, -73.945, 40.805]                          │
│ Date range : 2024-05-01  →  2024-06-30                                   │
│ Cloud max  : 10.0%                                                       │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                       24 scenes   0.7s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2B_18TWL_20240524_0_L2A                   │ 2024-05-24 │ sentinel-2b    │ 0%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2A_18TWL_20240628_0_L2A                   │ 2024-06-28 │ sentinel-2a    │ 3%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2A_18TWL_20240618_0_L2A                   │ 2024-06-18 │ sentinel-2a    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  3 scenes found  ·  0.7s
```

```{code-block} python
:class: gf-in

download_results = client.download(
    results[:2],
    destination="data",
    options=DownloadOptions(
        parallel=4,
        resume=True,
        bands=["scl"],
    ),
)

for dr in download_results:
    if dr.status == "completed":
        print(f"{dr.data_id}: {dr.bytes_downloaded / 1024 / 1024:.1f} MB")
    else:
        print(f"{dr.data_id} failed: {dr.error}")
```

```{code-block} text
:class: gf-print

S2B_18TWL_20240524_0_L2A: 2.2 MB
S2A_18TWL_20240628_0_L2A: 2.3 MB
```

## `SearchQuery`

Describes what to search for. Every field is optional. Without an area (`bbox`, `geometry` or `geometry_geojson`), a search is not spatially restricted, which most providers reject or answer with very large result sets.

| Field | Type | Description |
|---|---|---|
| `bbox` | `tuple[float,4] \| BoundingBox \| str \| dict \| None` | Accepts a `(minlon, minlat, maxlon, maxlat)` tuple, a `BoundingBox`, a `"minlon,minlat,maxlon,maxlat"` string, or a dict — all coerced to `BoundingBox`. |
| `geometry` | `dict \| None` | GeoJSON geometry dict. Alternative to `bbox`. |
| `start_date` / `end_date` | `date \| datetime \| None` | Temporal filter. |
| `cloud_cover_min` / `cloud_cover_max` | `float` | 0–100. Default `0` / `100`. |
| `satellites` | `list[str]` | e.g. `["Sentinel-2", "Landsat-8"]`. |
| `sensors` | `list[str]` | Sensor/instrument names. |
| `collections` | `list[str]` | Data collection identifiers. |
| `processing_levels` | `list[str]` | e.g. `["L2A"]`. |
| `resolution_min_m` / `resolution_max_m` | `float \| None` | Spatial resolution in metres. **Not** `resolution_min`/`resolution_max`. |
| `product_type` | `str \| None` | `"GRD"`, `"SLC"`, `"GRD-COG"`. |
| `polarisation` | `str \| None` | e.g. `"VV"`. |
| `max_results` | `int` | 1–10000. Default 100. |
| `sort_by` | `str` | `"datetime"`, `"cloud_cover"`, `"score"`, `"satellite"`. |
| `sort_ascending` | `bool` | Default `False`. **Not** a `sort_order: "asc"/"desc"` string. |
| `providers` | `list[str]` | Restrict search to specific providers. |
| `cql2_filter` | `str \| None` | CQL2 expression, STAC-capable providers only. |
| `on_provider_failure` | `str` | `"skip"`, `"abort"`, `"retry"`. |
| `timeout_seconds` | `int` | Per-provider timeout in seconds. Default 60. |
| `ids` | `list[str]` | Retrieve specific item IDs. |
| `geometry_geojson` | `dict \| None` | GeoJSON geometry dict (alternative to `bbox`). |
| `pass_direction` | `str \| None` | SAR orbit pass, `"ascending"` or `"descending"` (any case; `asc`/`desc` accepted). Copernicus and ASF. |
| `relative_orbit` | `int \| list[int] \| None` | Sentinel-1 track(s), e.g. `37` or `[37, 139]`. Copernicus and ASF. |
| `instrument_mode` | `str \| None` | SAR acquisition mode: `"IW"`, `"EW"`, `"SM"`, `"WV"`. Copernicus and ASF. |
| `page` / `page_size` | `int` | Pagination, default `1` / `100` (`page_size` 1-1000). |
| `provider_filters` | `dict[str, dict]` | Extra filters per provider, keyed by provider ID. |

## `DownloadOptions`

| Field | Type | Description |
|---|---|---|
| `parallel` | `int` | 1–32. Default 4. |
| `retry_attempts` | `int` | 0–10. Default 3. **Not** `retry`. |
| `retry_delay_seconds` | `float` | Default 1.0, doubles each attempt. |
| `timeout_seconds` | `float` | Per-download timeout. Default 300. |
| `resume` | `bool` | Default `True`. |
| `verify_checksum` | `bool` | Default `False`. |
| `checksum_algorithm` | `ChecksumAlgorithm` | Default `SHA256`. |
| `on_failure` | `str` | `"skip"`, `"abort"`, `"retry"`. |
| `bandwidth_limit_mbps` | `float \| None` | Speed cap in **Mbps** (a float), not a `"10MB"` string. `None` = unlimited. |
| `priority` | `int` | Higher = higher priority. |
| `bands` | `list[str] \| None` | Default: all data assets. |
| `post_process` | `list[PostProcessAction]` | **Must** be `PostProcessAction` objects — a plain string list raises a `ValidationError`. See below. |
| `overwrite` | `bool` | Default `False` (skip existing). |
| `extract_archives` | `bool` | Default `False`. `True` extracts `.zip` and tar archives after the download and keeps the original. See [Archives](../data-access/download.md#archives). |
| `retry_strategy` | `str` | Default `"exponential_jitter"`. |
| `chunk_size_mb` | `float` | Default `16.0`. |
| `max_file_size_gb` | `float \| None` | Optional size cap. |
| `flatten_directory` | `bool` | Default `False`. |
| `output_format` | `str` | Default `"original"`. |
| `notify_webhook` / `notify_email` | `str \| None` | Notification targets. |

### Constructing `post_process` correctly

```{code-block} python
:class: gf-in

from pygeofetch.models.download_task import PostProcessAction

options = DownloadOptions(
    post_process=[
        PostProcessAction(action="reproject", params={"value": "EPSG:4326"}),
        PostProcessAction(action="cog"),
    ]
)
[action.action for action in options.post_process]
```

```{code-block} text
:class: gf-out

['reproject', 'cog']
```

The CLI's `--post-process "reproject:EPSG:4326,cog"` string form is
parsed into exactly this shape internally — it's only when
constructing `DownloadOptions` directly in Python that raw strings
don't work.

## `DownloadResult`

Returned by `download()`, `download_from_file()` and `stream()`, one per input item and in input order.

| Field | Type | Description |
|---|---|---|
| `status` | `DownloadStatus` | `pending`, `downloading`, `completed`, `failed`, `skipped` or `cached`. |
| `data_id` | `str \| None` | The `SatelliteData.id` this result is for. |
| `provider` | `str \| None` | Provider ID. |
| `output_path` | `Path \| None` | First output file. |
| `output_paths` | `list[Path]` | Every output file. After the `unzip` action these are the extracted files. |
| `bytes_downloaded` | `int` | Size of the files written. For streamed results this is the size on disk, not network traffic. |
| `duration_seconds` | `float` | Wall-clock time. |
| `error` / `error_type` | `str \| None` | Failure message and the exception class name or provider-specific code. |
| `retries_used` / `attempt_number` | `int` | Retry bookkeeping. |
| `checksum_verified` | `bool` or `None` | See [Error handling](error-handling.md#download-resilience) for what this does and does not guarantee. |
| `post_process_completed` | `list[str]` | Post-processing steps that ran. |
| `from_cache` | `bool` | The file already existed and was reused. |
| `aoi_coverage` | `float \| None` | Streamed results only: fraction (0-1) of the AOI covered by the streamed raster. |

## `SatelliteData`

One scene returned by a search.

| Field | Type | Description |
|---|---|---|
| `id`, `provider` | `str` | Scene ID and the provider that returned it. |
| `satellite`, `sensor`, `collection` | `str \| None` | Platform, instrument and collection. |
| `datetime`, `start_datetime`, `end_datetime` | `datetime \| None` | Acquisition time or interval. |
| `bbox`, `geometry` | `tuple`, `dict` | Footprint as a bounding box and as GeoJSON. |
| `cloud_cover` | `float \| None` | Percent. |
| `processing_level`, `data_format` | enums | `UNKNOWN` when the provider does not say. |
| `assets` | `dict[str, SatelliteAsset]` | Downloadable files, keyed by asset name. Each asset has `href`, `title`, `media_type`, `roles`, `size_bytes`, `checksum_md5` and `checksum_sha256`. |
| `product_type`, `polarisation`, `pass_direction`, `relative_orbit`, `orbit_number`, `incidence_angle` | various | SAR metadata. |
| `instrument_mode`, `slice_number`, `frame_number` | `str`, `int`, `int` | SAR acquisition mode; slice within the datatake (Copernicus); ASF frame. |
| `resolution_m`, `gsd_m`, `off_nadir_angle` | `float \| None` | Resolution and viewing geometry. |
| `score` | `float` | Relevance score assigned by the searcher. See [Searching](../data-access/search.md). |
| `properties`, `links`, `stac_extensions` | | Raw provider metadata. |

`SatelliteData.from_stac_item()` and `to_stac_item()` convert to and from STAC items.

## `PyGeoFetch` methods

**`__init__(config_path=None, log_level=None, log_json=False, cache_ttl=None, max_search_workers=8, progress_callback=None, auth_backend="file", validate_optical=False, optical_validation_config=None)`**

For log level and search-cache TTL, `None` selects layered configuration (unconfigured defaults are INFO and 3600 seconds).
`validate_optical` sets the instance-level default for optical
preflight validation (see [Optical Data Validation & Preflight](../data-access/optical-validation.md)),
applied automatically by both `search()` and `download()` unless
overridden per call. Defaults to `False` — fully opt-in, existing
behavior unchanged unless explicitly enabled. `optical_validation_config`
is the `OpticalValidationConfig` to use when enabled; defaults to
`OpticalValidationConfig()`'s own defaults if not given. Neither
parameter requires `shapely` to be installed unless validation is
actually turned on — the import is lazy.

**`search(query: SearchQuery, providers: list[str] | None = None, use_cache: bool | None = None, validate_optical: bool | None = None) -> list[SatelliteData]`**
Federated search. Results are deduplicated by default. `use_cache=None` follows `cache.enabled` (default true).
`validate_optical=None` (default) falls back to the instance-level
setting from `__init__`; pass `True`/`False` to override just this
call. When active, results are filtered through
`OpticalPreflightValidator.run_preflight()` before being returned —
the AOI is derived automatically from `query.bbox`/`query.geometry`.

**`search_and_save(query, output: Path, providers=None) -> list[SatelliteData]`**
Search and write results to a GeoJSON file in one call.

**`download(data, destination: Path, options: DownloadOptions | None = None, item_done_callback=None, validate_optical: bool | None = None, aoi: Polygon | None = None) -> list[DownloadResult]`**
Accepts a single `SatelliteData` or a list. `validate_optical` works
the same way as on `search()` — a independent gate, useful
for items that never went through `search()` at all (e.g. loaded via
`download_from_file()`). Rejected items are **never attempted** — a
synthesized `DownloadResult(status=FAILED, error=...)` stands in at
that item's original position instead, so the returned list's length
and order always match `data` regardless of how many items were
rejected. `aoi` is optional here (there's no query to derive one
from); without it, AOI-dependent checks are skipped while every other
check still runs.

**`download_from_file(search_results_path: Path, destination: Path, options=None) -> list[DownloadResult]`**
Load a GeoJSON results file (from `search_and_save`) and download it directly.

**`add_credentials(provider: str, *, username=None, password=None, api_key=None, client_id=None, client_secret=None, token=None, access_key=None, secret_key=None, **kwargs) -> None`**
Stored in the system keyring (or Fernet-encrypted file fallback — see
[Security Model](security.md)). Overrides matching env vars for the process.

**`status() -> dict`**
Registered providers, auth status, cache stats.

**`clear_cache() -> int`**
Clears the in-memory search result cache; returns entries cleared.

**`stream(data, bbox, destination, bands=None, parallel=4, overwrite=False, bbox_crs="EPSG:4326", block_size=1024) -> list[DownloadResult]`**
Reads only the AOI window of each band from Cloud-Optimized GeoTIFFs and writes small local
GeoTIFFs, instead of downloading whole scenes. Supported for providers that serve per-band COGs
(`planetary_computer`, `element84`). See [Streaming](../data-access/streaming.md).

**`fetch_orbit_file(product_name: str, output_dir: str = "./orbits/", orbit_type: str = "precise") -> str | None`**
Downloads a Sentinel-1 precise/restituted orbit file, extracts the `.EOF` automatically.
`orbit_type="auto"` takes the precise orbit if published, else the restituted one. For an
`OrbitFile` (path, kind, id, validity) that raises instead of returning `None`, use
`client.sar.get_orbit()` — see [SAR processing](../processing/sar-insar/sar.md#orbit-files).

**`sar.temporal_composite(inputs, output, method="mean")`, `sar.quegan_yu(inputs, output_dir, window=7)`, `sar.max_extent(masks, output)`, `sar.persistence(masks, output)`**
SAR time series: composites in linear power, the Quegan–Yu multitemporal filter, flood extent
over time. See [SAR processing](../processing/sar-insar/sar.md#time-series-composites-queganyu-flood-extent-over-time).

**`post.rasterize(vector, like, output, attribute=None, value=1, all_touched=False, extent=None)`**,
**`post.accuracy(prediction, reference, prediction_classes=None, reference_classes=None, exclude=None, output=None)`**,
**`post.exposure(hazard, output=None, hazard_classes=(1,), zones=None, zone_field=None, population=None, landcover=None)`**,
**`post.water_reference(green, other, output, index="mndwi", threshold="auto", scl=None, offset=0)`**
Reference maps, accuracy (with `validation.accuracy.stratified_sample` / `area_estimate` for
sample-based area estimates) and exposure. See
[Post-processing](../processing/optical/postprocessing.md#validation-and-exposure).

**Case-study helpers** (module functions): `sar.grd_stack.select_stack` / `group_acquisitions` /
`check_pair` (slice-aware GRD stacks), `processing.thresholds.otsu_kstd` / `bimodality`,
`sar.flood.flood_sensitivity`, `sar.multitemporal.area_series`, `processing.masks.slope` /
`from_layer` / `sea` / `mask_report`, `sar.quality.enl`, `processing.exposure.vector_exposure`.
See [SAR processing](../processing/sar-insar/sar.md) and
[Post-processing](../processing/optical/postprocessing.md#masks-and-what-they-remove).

**`ancillary.get(layer, like, output, tile_url=None)`**
Public layers (`gsw_occurrence`, `worldcover`, `hand`) on the grid of `like`. See
[SAR processing](../processing/sar-insar/sar.md#ancillary-layers-and-flood-masks).

**`sar.flood_classify(post, output, pre=None, post_vh=None, pre_vh=None, threshold_db="auto", change_db="auto", combine="both", layover_shadow_mask=None, min_area_m2=None, ...)`**
Flood classes (not flooded, open flood water, permanent water, backscatter increase, no data)
with automatic thresholds. See [SAR processing](../processing/sar-insar/sar.md#flood-classification-v2).

**`sar.threshold(input, method="split", input_scale=None, tile=100, prior="scene")`**
Automatic water/land threshold in dB (split-based, Kittler–Illingworth or Otsu); fails rather
than guessing when the image is not bimodal. See
[SAR processing](../processing/sar-insar/sar.md#automatic-thresholds).

**`sar.terrain_correct(product, output=None, polarisation="VV", output_type="sigma0", dem=None, orbit="auto", resolution=10.0, aoi_bbox=None, ...)`**
Calibrates and terrain-corrects a Sentinel-1 GRD `.SAFE.zip` (range-Doppler, no SNAP);
`output_type="gamma0_T"` flattens the terrain (Small 2011), `mask=True` and
`incidence_angle=True` add the layover/shadow mask and the local incidence angle; see
[SAR processing](../processing/sar-insar/sar.md#terrain-correction-range-doppler).

**`dem` → `DEMService`**
`client.dem.get(bbox, output=None, height="ellipsoid", ...)` gives the Copernicus DEM GLO-30
over an AOI, on WGS84 ellipsoidal heights for terrain correction; `to_ellipsoidal(dem)` converts
an EGM2008-height DEM; `geoid_undulation(lon, lat)` gives N. See
[SAR processing](../processing/sar-insar/sar.md#dems-and-the-geoid).

**`pipeline(name: str) -> ProcessingPipeline`**
Creates a chainable processing pipeline over one file — see
[Pipelines & Batch Processing](../workflows/pipelines.md)'s "Python Processing Pipeline" section for
the full guide. Not related to the YAML acquisition-pipeline
mechanism (`pygeofetch pipeline run`) despite the shared name.

**`batch_process(inputs, chain, output_dir=".", parallel=2) -> list[ProcessingResult]`**
Runs the same processing chain over many files in parallel —
shorthand for `client.batch.process(...)`. See
[Pipelines & Batch Processing](../workflows/pipelines.md)'s "Batch Processing" section.

## Client namespaces

`PyGeoFetch` instances expose processing engines as attributes:

| Attribute | Class | Documented in |
|---|---|---|
| `client.auth` | `AuthManager` | [Authentication](../data-access/authentication.md) |
| `client.preprocess` | `Preprocessor` | [Preprocessing](../processing/optical/preprocessing.md), [Terrain](../processing/optical/terrain.md) |
| `client.indices` | `SpectralIndices` | [Spectral indices](../processing/optical/spectral-indices.md) |
| `client.post` | `PostProcessor` | [Post-processing](../processing/optical/postprocessing.md) |
| `client.sar` | `SARProcessor` | [SAR](../processing/sar-insar/sar.md) |
| `client.classify` | `Classifier` | [Classification](../processing/optical/classification.md) |
| `client.batch` | `BatchProcessor` | [Pipelines](../workflows/pipelines.md) |

Landsat extraction (`pygeofetch.processor.LandsatExtractor`), time series
(`TimeSeriesAnalyzer`), the standalone `SpectralIndex`, the multi-sensor pipelines and the InSAR
modules are standalone imports, not attributes of the client.

:::{note}

`PyGeoFetch` has **no** `.providers()` method. List providers via
`pygeofetch.providers.list_providers()` / `list_provider_info()` — see
[Providers](../data-access/providers.md).
:::
## Optical validation quick reference

See [Optical Data Validation & Preflight](../data-access/optical-validation.md) for the full guide.

```{code-block} python
:class: gf-in

from pygeofetch.validation import OpticalValidationConfig

pf = PyGeoFetch(
    log_level="ERROR",
    validate_optical=True,
    optical_validation_config=OpticalValidationConfig(
        max_cloud_cover_pct=10.0, cloud_cover_is_hard_failure=True,
    ),
)
query = SearchQuery(
    bbox=(-73.985, 40.760, -73.945, 40.805),
    start_date="2024-06-01",
    end_date="2024-06-20",
    cloud_cover_max=20,
    satellites=["Sentinel-2"],
)
results = pf.search(query, providers=["element84"])   # already filtered
[(r.id, r.cloud_cover) for r in results]
```

```{code-block} text
:class: gf-print

┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-73.985, 40.760, -73.945, 40.805]                          │
│ Date range : 2024-06-01  →  2024-06-20                                   │
│ Cloud max  : 20.0%                                                       │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                        7 scenes   0.6s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2A_18TWL_20240618_0_L2A                   │ 2024-06-18 │ sentinel-2a    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
│ S2A_18TWL_20240615_0_L2A                   │ 2024-06-15 │ sentinel-2a    │ 16%    │ —       │ —            │ —           │ —     │ 0.73  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  2 scenes found  ·  0.6s
04:49:44 ERRR [optical_validator] Scene S2A_18TWL_20240615_0_L2A [CLOUD_COVER_EXCEEDED]: cloud cover 16.4% exceeds threshold 10.0%
04:49:44 ERRR [optical_validator] Scene S2A_18TWL_20240615_0_L2A rejected [CLOUD_COVER_EXCEEDED]: cloud cover 16.4% exceeds threshold 10.0%
```

```{code-block} text
:class: gf-out

[('S2A_18TWL_20240618_0_L2A', 4.699549)]
```

## InSAR campaign tools quick reference

See [Campaign tools](../processing/sar-insar/insar.md#campaign-tools-archives-on-a-drive-pairs-batches-and-quick-looks) for the full guide.

| Name | Module | What it does |
|---|---|---|
| `inventory_archives(roots)` | `pygeofetch.insar.archive` | Every Sentinel-1 archive under the folders, as `LocalArchive` (product, track from the manifest, size, `valid`). |
| `one_per_date(archives, track, covers=None)` | `pygeofetch.insar.archive` | One valid archive per date of a track. |
| `select_track(items, direction, bbox, track=None)` | `pygeofetch.insar.archive` | One track of one pass from search results, best-covering product per date (`TrackSelection`). |
| `plan_pairs(dates, satellite_by_date, mode, n_same, n_any, max_days)` | `pygeofetch.insar.archive` | Small-baseline pairs: `"same_satellite"`, `"neighbours"` or `"both"`. |
| `plan_batches(pairs, dates_per_batch)` | `pygeofetch.insar.archive` | `PairBatch` list with `pairs`, `dates` and `needed_later`. |
| `safe_delete(path, allowed_roots, protected)`, `free_space_gb(path)` | `pygeofetch.insar.archive` | Delete one file only inside allowed folders; free disk space. |
| `S1Product.parse(name)`, `relative_orbit(sat, abs_orbit)`, `manifest_relative_orbit(zip)` | `pygeofetch.insar.archive` | Sentinel-1 product names and tracks. |
| `SLCExtractor.locate / swath_containing / covers` | `pygeofetch.insar.extraction` | Which sub-swath holds a lon/lat point. |
| `select_gunw(files, direction)`, `read_gunw_wrapped(path, bbox)`, `read_gunw_unwrapped(path, bbox)`, `latest_per_pair(files)`, `GUNWName.parse(path)`, `read_gunw_los(path, lon, lat, height)`, `troposphere_phase(...)`, `sample_radar_grid(...)` | `pygeofetch.insar.nisar` | NISAR L2 GUNW products: wrapped (20 m) and unwrapped (80 m) phase, one version per pair; line of sight and troposphere from the radar-grid cubes. |
| `MapGrid(bbox, spacing_m).bin(pixels, sign)`, `.bin_values(lon, lat, values)` | `pygeofetch.insar.mapgrid` | Wrapped phase and coherence of any sensor on one lon/lat grid; means of real values. |
| `interferogram_pixels(result_or_folder, dem)`, `InterferogramResult.terrain_lonlat(dem)` | `pygeofetch.insar.mapgrid`, `pygeofetch.insar` | Terrain lon/lat of every pixel of a saved interferogram. |
| `aliasing_limit_m_per_yr(wavelength_m, days)` | `pygeofetch.insar.mapgrid` | Fastest line-of-sight rate one pair can show. |

| `alos2.granules_from_items(items)`, `track_summary`, `plan_track_pairs`, `keep_shortest_per_year` | `pygeofetch.insar.alos2` | ALOS-2 L1.1 granules, tracks and seasonal pairs. |
| `alos2.scansar_swaths_for_box(granules, bbox)`, `fetch_granule_files(granule, dest, polarisations, swaths)` | `pygeofetch.insar.alos2` | ScanSAR sub-swaths holding the box; only the files a pair needs, from the ZIP at ASF. |
| `read_geocoded_pair(folder, bbox)` | `pygeofetch.insar.geocoded` | A geocoded interferogram formed by another processor (GeoTIFFs or ISCE2's layout), for `MapGrid`. |
| `list_remote_zip(url, session)`, `fetch_remote_zip_members(url, dest, select, session)` | `pygeofetch.utils.remote_zip` | Single files out of a ZIP on a server, with HTTP range requests. |
| `earthdata_session()`, `AlaskaSatelliteFacilityProvider().http_session()` | `pygeofetch.providers.alaska_satellite_facility` | A `requests` session with the stored Earthdata login, for ASF downloads. |

All of these are also importable from `pygeofetch.insar` (the `alos2`, `archive` and `nisar` modules as
`pygeofetch.insar.<module>`), except `remote_zip` and `earthdata_session`.
