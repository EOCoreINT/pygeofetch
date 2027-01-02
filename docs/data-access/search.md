# Searching Satellite Data

Federated search across multiple providers simultaneously. Results are
deduplicated, scored, and returned sorted.

## Overview

A search begins with a description of what you are looking for, not with a particular provider. You give pygeofetch an area (a bounding box or a GeoJSON geometry), a date range and any filters that matter, such as maximum cloud cover, satellite, processing level or resolution, and you name the providers to ask. The same description is translated into each provider's own API, the queries run in parallel, and the answers are merged into one list of `SatelliteData` records that all look the same, whatever their origin.

In practice a search session has three moves. Start broad, with a short list of providers and a generous cloud-cover limit, to see how many scenes exist and which satellites they come from. Narrow the query once you know what is available, tightening dates or cloud cover until the list is a size you can reason about. Then save the result, either as a GeoJSON file from the command line or as the list returned by `client.search()` in Python, and pass it to the download or streaming step. Results are cached for the lifetime set by `cache_ttl`, so repeating a query while you refine downstream steps does not cost another round trip.

Two behaviours are useful to know before you rely on search in a script. A provider that times out or fails is logged and left out rather than stopping the search, so an empty list can mean that every provider failed, and the log tells you which. And results are de-duplicated by provider and scene identifier, so the same physical scene offered by two providers appears twice; choose the provider you prefer for the download. The sections below describe each filter and output format, and [Downloading](download.md) and [Streaming](streaming.md) explain what to do with the results.

## What "federated search" actually does

Searching across multiple providers isn't just "call each one and
concatenate the results" — three steps happen after the raw
per-provider results come back:

1. **Per-provider search runs in parallel** (`max_search_workers`,
 default 8) — a slow or unresponsive provider doesn't block the
 others; see `--on-provider-failure` below for what happens if one
 errors out entirely.
2. **Deduplication** — removes exact duplicates, keyed on
 `f"{provider}:{scene_id}"`.
3. **Scoring** — every result gets a `0.0`-`1.0` relevance score,
 used for the default sort order. The formula, verified
 against source:

 | Factor | Weight | How it's computed |
 |---|---|---|
 | Cloud cover | 40% | `(100 - cloud_cover) / 100 * 0.4` — lower cloud cover scores higher |
 | Recency | up to 30% | Linearly decays to 0 over 1 year old; a scene from today scores the full 0.3, a scene older than a year contributes 0 |
 | Processing level | 10% flat bonus | Applied if the scene is L2/L2A/L2SP/analysis-ready — not scaled, just added or not |
 | *(baseline)* | 50%→60% blended with cloud score | Every result starts at a neutral 0.5 baseline |

:::{admonition} Deduplication is only provider+ID based
:class: warning
**Limitation.** Deduplication is based on provider and ID only. If two *different*
providers index the same scene (for example `aws_earth` and `planetary_computer` both carry
the same Sentinel-2 tile), you get **both copies**. There is no cross-provider matching by
acquisition ID or by footprint and datetime. When searching overlapping STAC catalogues,
de-duplicate on your own key, such as the Sentinel-2 granule ID.
:::
:::{admonition} Scoring uses three factors
:class: note
The scoring function's docstring lists a fourth factor, spatial coverage (0.2 weight), but
the implementation does not apply it. The score uses only cloud cover, recency and
processing level, as shown above. AOI coverage is available separately as a hard filter
through [optical validation](optical-validation.md) (`check_aoi_coverage`), not as a scoring
input.
:::
## CLI examples

```bash
# Free providers — works immediately, no credentials
pygeofetch search run \
  --bbox "-74.1,40.6,-73.7,40.9" \
  --start-date 2024-01-01 --end-date 2024-03-01 \
  --cloud-cover 0-10 \
  --providers aws_earth,planetary_computer,element84 \
  --format table

# Save to GeoJSON for download, QGIS, or sharing
pygeofetch search run \
  --bbox "-74.1,40.6,-73.7,40.9" \
  --cloud-cover 0-5 \
  --providers aws_earth \
  --output results.geojson

# Specific satellite, sorted by cloud cover ascending
pygeofetch search run \
  --bbox "-10,35,10,55" \
  --start-date 2024-06-01 \
  --providers copernicus \
  --satellites Sentinel-2 \
  --cloud-cover 0-15 \
  --sort-by cloud_cover --sort-order asc \
  --max-results 50

# CQL2 advanced filter (Planetary Computer, Element84, AWS Earth)
pygeofetch search run \
  --bbox "-74.1,40.6,-73.7,40.9" \
  --providers planetary_computer \
  --cql2 "eo:cloud_cover < 5 AND platform = 'sentinel-2b'"

# Search using a GeoJSON geometry file
pygeofetch search run \
  --geometry-file my_area.geojson \
  --cloud-cover 0-10 \
  --providers aws_earth
```

## Search flags

| Flag | Type | Description |
|---|---|---|
| `--bbox` | string | `"minlon,minlat,maxlon,maxlat"`. Longitude first. Alternative to `--geometry-file`. |
| `--geometry-file` | path | GeoJSON file with a search AOI polygon; extracts bbox automatically. |
| `--start-date` / `--end-date` | date | `YYYY-MM-DD`. `--end-date` defaults to today if omitted. |
| `--cloud-cover` | range | `min-max` percent, e.g. `0-20`. |
| `--resolution` | range | `min-max` metres, e.g. `10-30`. |
| `--providers` | list | Comma-separated provider IDs. Default: every free provider and those you have a login for. |
| `--satellites` | list | Comma-separated satellite names, e.g. `Sentinel-2,Landsat-8`. |
| `--processing-level` | string | e.g. `L2A`, `L2SP`. |
| `--max-results` | int | Default 100. |
| `--sort-by` | choice | `datetime`, `cloud_cover`, `score`, `satellite`. Default `datetime`. |
| `--sort-order` | choice | `asc` or `desc`. Default `desc`. |
| `--cql2` | string | CQL2 filter expression, sent as CQL2-JSON to STAC APIs. |
| `--output` | path | Save results to this file — needed before `download run --from-search`. |
| `--format` | choice | `table`, `json`, `stac`, `geojson`, `geoparquet`, `csv`, `ids`. |
| `--on-provider-failure` | choice | `skip` (default), `abort`, or `retry`. See below. |
| `--timeout` | int | Per-provider timeout in seconds. Default 60. |
| `--no-cache` | flag | Bypass the in-memory result cache. |
| `--validate-optical` | flag | Run optical preflight validation on results before returning them (AOI coverage, cloud cover, required bands, processing level, temporal bounds). See [Optical Data Validation & Preflight](optical-validation.md). Not appropriate for SAR/InSAR searches. |
| `--optical-max-cloud-cover` | float | Override the max cloud cover threshold used by `--validate-optical` (default 20.0). |
| `--optical-min-coverage` | float | Override the min AOI coverage ratio used by `--validate-optical`, 0-1 (default 0.8). |
| `--optical-required-bands` | string | Comma-separated required bands for `--validate-optical` (default `B02,B03,B04,B08,SCL`). |

### Provider failures

Set `--on-provider-failure` on the CLI or `on_provider_failure` on `SearchQuery`.

- `skip` logs the failure and returns results from the other providers.
- `abort` raises a `SearchError` naming the failed provider. The CLI exits with status 1.
- `retry` retries only the failed provider, up to twice with backoff. If it still fails
  or its circuit breaker is open, the search skips that provider.

## Output formats

| Format | Description |
|---|---|
| `table` | Pretty terminal table (default) — ID, date, cloud%, score, satellite |
| `json` | Full JSON array, all fields — good for scripting |
| `stac` | STAC 1.0 `ItemCollection`, compatible with `pystac-client` |
| `geojson` | `FeatureCollection` — open in QGIS, ArcGIS, Leaflet |
| `geoparquet` | GeoParquet file (requires geopandas) — best for large result sets |
| `csv` | id, provider, satellite, datetime, cloud_cover, bbox |
| `ids` | Scene IDs only, one per line — good for shell scripting |

## CQL2 filter examples

```bash
--cql2 "eo:cloud_cover < 10"
--cql2 "platform = 'sentinel-2b'"
--cql2 "eo:cloud_cover < 5 AND platform = 'sentinel-2b'"
--cql2 "s2:processing_level = 'L2A'"
--cql2 "landsat:collection_category = 'T1'"
```

CQL2 is supported by STAC-native providers: Planetary Computer,
Element84, AWS Earth.

## Python API

```{code-block} python
:class: gf-in

from pygeofetch import PyGeoFetch
from pygeofetch.models import SearchQuery

client = PyGeoFetch(log_level="WARNING")
```

Search one or more providers. The ones used here need no account.

```{code-block} python
:class: gf-in

query = SearchQuery(
    bbox=(-73.985, 40.760, -73.945, 40.805),   # min lon, min lat, max lon, max lat
    start_date="2024-05-01",
    end_date="2024-06-30",
    cloud_cover_max=20,
    satellites=["Sentinel-2"],
    max_results=50,
)
scenes = client.search(query, providers=["element84"])
```

```{code-block} text
:class: gf-print

┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-73.985, 40.760, -73.945, 40.805]                          │
│ Date range : 2024-05-01  →  2024-06-30                                   │
│ Cloud max  : 20.0%                                                       │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                       24 scenes   0.8s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2B_18TWL_20240524_0_L2A                   │ 2024-05-24 │ sentinel-2b    │ 0%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2A_18TWL_20240628_0_L2A                   │ 2024-06-28 │ sentinel-2a    │ 3%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2A_18TWL_20240618_0_L2A                   │ 2024-06-18 │ sentinel-2a    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
│ S2A_18TWL_20240615_0_L2A                   │ 2024-06-15 │ sentinel-2a    │ 16%    │ —       │ —            │ —           │ —     │ 0.73  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  4 scenes found  ·  0.8s
```

The result is a list, ordered by score. Sort it in Python when you want another order:

```{code-block} python
:class: gf-in

for scene in sorted(scenes, key=lambda s: s.datetime):
    print(scene.datetime.date(), scene.id, f"{scene.cloud_cover:.1f} %")
```

```{code-block} text
:class: gf-print

2024-05-24 S2B_18TWL_20240524_0_L2A 0.4 %
2024-06-15 S2A_18TWL_20240615_0_L2A 16.4 %
2024-06-18 S2A_18TWL_20240618_0_L2A 4.7 %
2024-06-28 S2A_18TWL_20240628_0_L2A 3.0 %
```

Each scene lists the files the provider offers for it:

```{code-block} python
:class: gf-in

sorted(scenes[0].assets)[:8]
```

```{code-block} text
:class: gf-out

['aot', 'aot-jp2', 'blue', 'blue-jp2', 'coastal', 'coastal-jp2', 'granule_metadata', 'green']
```

Radar scenes work the same way. This finds Sentinel-1 SLC scenes of one track at the Alaska Satellite Facility:

```{code-block} python
:class: gf-in

slc = client.search(
    SearchQuery(
        bbox=(-73.985, 40.760, -73.945, 40.805),
        start_date="2024-06-01",
        end_date="2024-06-30",
        satellites=["Sentinel-1"],
        product_type="SLC",
        relative_orbit=33,
    ),
    providers=["alaska_satellite_facility"],
)
```

```{code-block} text
:class: gf-print

┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : alaska_satellite_facility                                   │
│ BBox       : [-73.985, 40.760, -73.945, 40.805]                          │
│ Date range : 2024-06-01  →  2024-06-30                                   │
│ Cloud max  : 100%                                                        │
│ Product    : SLC                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  alaska_satellite_facility        3 scenes   0.6s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S1A_IW_SLC__1SDV_20240628T225130_20240628… │ 2024-06-28 │ Sentinel-1A    │ —      │ SLC     │ VV+VH        │ ascending   │ 33    │ 0.50  │ alaska_satellite_fa… │
│ S1A_IW_SLC__1SDV_20240616T225130_20240616… │ 2024-06-16 │ Sentinel-1A    │ —      │ SLC     │ VV+VH        │ ascending   │ 33    │ 0.50  │ alaska_satellite_fa… │
│ S1A_IW_SLC__1SDV_20240604T225131_20240604… │ 2024-06-04 │ Sentinel-1A    │ —      │ SLC     │ VV+VH        │ ascending   │ 33    │ 0.50  │ alaska_satellite_fa… │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  3 scenes found  ·  0.6s
```

Full `SearchQuery` field reference: [Python API Reference](../reference/python-api.md).
