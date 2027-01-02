# Time Series Analysis

```{code-block} python
:class: gf-in

from pygeofetch.processor import TimeSeriesAnalyzer
```

`TimeSeriesAnalyzer` is the link between "N dates of downloaded bands"
and actual time-series analysis: automated per-date index computation,
per-pixel trend fitting, zonal time series extraction, and anomaly
detection. Not wired into `PyGeoFetch` — always a standalone import.

First, one clear scene per year, always in May or June, over Central Park in New York:

```{code-block} python
:class: gf-in

from pygeofetch import PyGeoFetch
from pygeofetch.models import SearchQuery

client = PyGeoFetch(log_level="WARNING")
area = (-73.985, 40.760, -73.945, 40.805)
date_bands = {}

for year in range(2021, 2025):
    found = client.search(
        SearchQuery(bbox=area, start_date=f"{year}-05-01", end_date=f"{year}-06-30",
                    cloud_cover_max=10, satellites=["Sentinel-2"]),
        providers=["element84"],
    )
    red, nir = client.stream(found[0], bbox=area, destination="data", bands=["red", "nir"])[0].output_paths
    date_bands[str(found[0].datetime.date())] = {"RED": red, "NIR": nir}
```

```{code-block} text
:class: gf-print

┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-73.985, 40.760, -73.945, 40.805]                          │
│ Date range : 2021-05-01  →  2021-06-30                                   │
│ Cloud max  : 10.0%                                                       │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                       48 scenes   1.0s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2B_18TWL_20210606_1_L2A                   │ 2021-06-06 │ sentinel-2b    │ 0%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2B_18TWL_20210606_0_L2A                   │ 2021-06-06 │ sentinel-2b    │ 1%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2A_18TWL_20210512_1_L2A                   │ 2021-05-12 │ sentinel-2a    │ 1%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2A_18TWL_20210512_0_L2A                   │ 2021-05-12 │ sentinel-2a    │ 2%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2B_18TWL_20210616_1_L2A                   │ 2021-06-16 │ sentinel-2b    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
│ S2B_18TWL_20210616_0_L2A                   │ 2021-06-16 │ sentinel-2b    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
│ S2B_18TWL_20210517_0_L2A                   │ 2021-05-17 │ sentinel-2b    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
│ S2B_18TWL_20210629_1_L2A                   │ 2021-06-29 │ sentinel-2b    │ 6%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
│ S2B_18TWL_20210629_0_L2A                   │ 2021-06-29 │ sentinel-2b    │ 6%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
│ S2B_18TWL_20210517_1_L2A                   │ 2021-05-17 │ sentinel-2b    │ 7%     │ —       │ —            │ —           │ —     │ 0.77  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  10 scenes found  ·  1.0s
┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-73.985, 40.760, -73.945, 40.805]                          │
│ Date range : 2022-05-01  →  2022-06-30                                   │
│ Cloud max  : 10.0%                                                       │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                       24 scenes   0.5s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2A_18TWL_20220606_0_L2A                   │ 2022-06-06 │ sentinel-2a    │ 1%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2A_18TWL_20220619_0_L2A                   │ 2022-06-19 │ sentinel-2a    │ 2%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2A_18TWL_20220510_0_L2A                   │ 2022-05-10 │ sentinel-2a    │ 2%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2B_18TWL_20220604_0_L2A                   │ 2022-06-04 │ sentinel-2b    │ 3%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  4 scenes found  ·  0.5s
┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-73.985, 40.760, -73.945, 40.805]                          │
│ Date range : 2023-05-01  →  2023-06-30                                   │
│ Cloud max  : 10.0%                                                       │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                       24 scenes   0.9s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2A_18TWL_20230601_0_L2A                   │ 2023-06-01 │ sentinel-2a    │ 0%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2A_18TWL_20230525_0_L2A                   │ 2023-05-25 │ sentinel-2a    │ 1%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2B_18TWL_20230510_0_L2A                   │ 2023-05-10 │ sentinel-2b    │ 2%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2A_18TWL_20230522_0_L2A                   │ 2023-05-22 │ sentinel-2a    │ 2%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2B_18TWL_20230517_0_L2A                   │ 2023-05-17 │ sentinel-2b    │ 3%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2B_18TWL_20230530_0_L2A                   │ 2023-05-30 │ sentinel-2b    │ 10%    │ —       │ —            │ —           │ —     │ 0.76  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  6 scenes found  ·  0.9s
┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-73.985, 40.760, -73.945, 40.805]                          │
│ Date range : 2024-05-01  →  2024-06-30                                   │
│ Cloud max  : 10.0%                                                       │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                       24 scenes   0.8s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2B_18TWL_20240524_0_L2A                   │ 2024-05-24 │ sentinel-2b    │ 0%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2A_18TWL_20240628_0_L2A                   │ 2024-06-28 │ sentinel-2a    │ 3%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2A_18TWL_20240618_0_L2A                   │ 2024-06-18 │ sentinel-2a    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  3 scenes found  ·  0.8s
```

```{code-block} python
:class: gf-in

list(date_bands)
```

```{code-block} text
:class: gf-out

['2021-06-06', '2022-06-06', '2023-06-01', '2024-05-24']
```

Then the zones to follow: two areas drawn by hand.

```{code-block} python
:class: gf-in

import geopandas as gpd
from shapely.geometry import Polygon, box

park = Polygon([(-73.9819, 40.7681), (-73.9581, 40.8006), (-73.9493, 40.7969), (-73.9731, 40.7644)])
houses = box(-73.962, 40.768, -73.955, 40.775)
zones = gpd.GeoDataFrame({"name": ["Central Park", "Upper East Side"]}, geometry=[park, houses], crs="EPSG:4326")
zones.to_file("zones.geojson")
```

```{code-block} python
:class: gf-in

ts = TimeSeriesAnalyzer(index="NDVI")
stack = ts.build_index_stack(date_bands)

trend = ts.trend(stack)
anom = ts.anomaly(stack, baseline=stack.dates[:3])
print(ts.zonal_timeseries(stack, "zones.geojson", zone_id_field="name").to_string())
```

```{code-block} text
:class: gf-print

           zone_id        date     value
0     Central Park  2021-06-06  0.581604
1     Central Park  2022-06-06  0.650172
2     Central Park  2023-06-01  0.618324
3     Central Park  2024-05-24  0.675690
4  Upper East Side  2021-06-06  0.168549
5  Upper East Side  2022-06-06  0.178923
6  Upper East Side  2023-06-01  0.190790
7  Upper East Side  2024-05-24  0.202502
```

## Overview

A single image shows a moment; a series shows change. The time-series analyser turns a set of dated rasters into a stack and answers the common questions about it: how fast is each pixel changing, how does a field or district behave through time, and which dates deviate from what is normal. It computes the chosen index for every date, aligns the grids so that the dates can be compared pixel by pixel, and then offers trend fitting, zonal series and anomaly detection on the stack.

Plan the inputs before you run it. Use the same season each year when you want to compare years, so that the natural annual cycle does not swamp the signal, and keep the same sensor and processing level where you can. The trend map the analyser produces has the same form as the vegetation trend shown in the [Obuasi case study](../../workflows/case-studies.md), with the slope of each pixel in index units per year.

## `build_index_stack()`

```python
ts.build_index_stack(date_bands, precomputed=False, align_grids=True)
```

Computes the configured index for every date (via the standalone
`SpectralIndex` class internally — see [Spectral Indices](spectral-indices.md)
for how that differs from `client.indices`) and stacks the results
into a single `(time, H, W)` array with georeferencing preserved.

- **`date_bands`**: `{date_string: {band_name: path}}` normally, or —
 if `precomputed=True` — `{date_string: single_raster_path}` when you
 already have per-date index rasters and just want them stacked with
 the profile preserved for later zonal use.
- **`align_grids`** (default `True`): if a date's raster doesn't share
 the first date's grid (different shape, transform, or CRS),
 reproject it onto the first date's grid automatically rather than
 raising. This is a common case — different acquisitions of
 the same AOI can come from different scene footprints (tile
 boundaries, orbit tracks), especially for elongated or irregular
 AOIs, and end up with slightly different pixel grids after clipping
 even though they cover nearly the same area. Set `False` to restore
 strict behavior (raise on any mismatch).

Returns an `IndexTimeStack` — sorted by date, with the building
blocks the rest of this page's methods operate on.

### `IndexTimeStack`

```{code-block} python
:class: gf-in

stack.values.shape, stack.dates, stack.index_name, str(stack.profile["crs"])
```

```{code-block} text
:class: gf-out

((4, 504, 344), ['2021-06-06', '2022-06-06', '2023-06-01', '2024-05-24'], 'NDVI', 'EPSG:32618')
```

With `xarray` installed, the stack converts to an array with a time coordinate:

```python
xarr = stack.as_xarray()   # xr.DataArray, CRS and transform as attrs
```

`as_xarray()` preserves CRS and transform as attrs (and a
pandas-datetime time coordinate) — the related
`pygeofetch.processor.stacker.BandStacker.time_stack()` utility
produces a similar-looking xarray stack but only preserves
`attrs.source_files`, not full georeferencing, so it isn't a
substitute when you need the CRS/transform downstream (e.g. for
`zonal_timeseries()`).

## Analysis methods

| Method | What it does |
|---|---|
| `trend(stack)` | Vectorized per-pixel least-squares slope-per-year — not a slow per-pixel Python loop |
| `zonal_timeseries(stack, zones_path)` | Per-zone value at every date as a tidy DataFrame (needs `geopandas` — `pip install "pygeofetch[geo]"`) |
| `zone_series(stack, zones_path, zone_id)` | Single-zone convenience wrapper, shaped exactly for `Plotter.plot_timeseries()` |
| `anomaly(stack, baseline)` | Per-pixel z-score of a target date vs. a baseline period's mean/std |

```{code-block} python
:class: gf-in

# Feed a single zone's series straight into a plot
from pygeofetch.viz import Plotter

series = ts.zone_series(stack, "zones.geojson", zone_id="Central Park", zone_id_field="name")
Plotter(figsize=(8, 4)).plot_timeseries(series, title="Central Park", ylabel="Mean NDVI");
```

```{image} /_static/img/examples/timeseries-7.webp
:class: gf-shot
:alt: Figure drawn by example 7
```

## Verification basis

Verified against synthetic data carrying a known ground-truth trend (a
declining region vs. a stable region):

- `trend()` correctly distinguished −0.158 NDVI/yr (declining) from
 0.000 (stable).
- `zonal_timeseries()` correctly tracked 0.429→0.111 (declining) vs.
 0.429→0.409 (stable).
- `anomaly()` correctly flagged a −10.3 z-score in the declining
 region, and safely returns NaN — not a garbage value — when
 baseline variance is zero.
