# Preprocessing Engine

The foundational optical-data toolkit underneath the InSAR/SAR/
Landsat/TimeSeries modules — the steps you almost always run *before*
computing an index or doing analysis: correcting for atmosphere and
terrain shadow, masking clouds, clipping/reprojecting to your AOI, and
combining multiple scenes into one.

Get a small scene to work with: four bands of Sentinel-2 over New York, stacked into one file. No account is needed.

```{code-block} python
:class: gf-in

from pygeofetch import PyGeoFetch
from pygeofetch.models import SearchQuery
from pygeofetch.viz import Plotter

client = PyGeoFetch(log_level="WARNING")
plot = Plotter(figsize=(6, 6))
area = (-73.985, 40.760, -73.945, 40.805)   # Central Park, New York

scenes = client.search(
    SearchQuery(
        bbox=area,
        start_date="2024-05-01",
        end_date="2024-06-30",
        cloud_cover_max=10,
        satellites=["Sentinel-2"],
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

bands = ["blue", "green", "red", "nir", "swir16"]
files = client.stream(scenes[0], bbox=area, destination="data", bands=bands)[0]

# One path per band name: b["red"], b["nir"], ...
b = {path.stem.rsplit("_", 1)[-1]: path for path in files.output_paths}
list(b)
```

```{code-block} text
:class: gf-out

['blue', 'green', 'red', 'nir', 'swir16']
```

```{code-block} python
:class: gf-in

client.indices.stack(inputs=[b[name] for name in ["blue", "green", "red", "nir"]], output="scene.tif")

clipped = client.preprocess.clip("scene.tif", bbox=(-73.975, 40.770, -73.955, 40.790), output="clipped.tif")
reproj = client.preprocess.reproject("scene.tif", crs="EPSG:4326", output="scene_latlon.tif")
clipped.success, reproj.success
```

```{code-block} text
:class: gf-out

(True, True)
```

All methods live on `client.preprocess` (`pygeofetch.processing.preprocessor.Preprocessor`),
read via a block-by-block fallback (works on tiled/COG/compressed
inputs without a full-scene decode), and return a `ProcessingResult`
whose `.output_path` is the new raster on disk.

## Overview

Raw optical scenes are rarely ready for analysis. The signal that reaches the sensor includes the atmosphere between the ground and the satellite, shadows cast by terrain, clouds, and the arbitrary grid and projection of the scene itself. The preprocessing engine groups the steps that deal with these problems so that an index or a classification is computed from comparable, cleaned data. It is available as `client.preprocess` and as the `pygeofetch preprocess` commands.

A sensible order is to correct first, then mask, then cut and combine. Atmospheric correction brings values closer to surface reflectance, topographic correction reduces the brightness difference between sunlit and shaded slopes, and cloud masking marks pixels that should not be trusted. After that you clip the scene to your area, reproject it to the coordinate system you want, and, if one date is not enough, mosaic neighbouring scenes or build a composite from several dates, filling cloud gaps from other acquisitions. Each method takes a file and returns a new file, so you can inspect the intermediate result after every step and stop at the point where the data is good enough for your question.

## Quick reference

| Method | Options | What it's for |
|---|---|---|
| `atmos()` | dos1, dos2, sen2cor, flaash, 6s, icor | Remove atmospheric haze/scattering before comparing reflectance across dates |
| `topo_correct()` | cosine, minnaert, c-correction | Remove terrain-shadow brightness differences (steep sunlit vs. shaded slopes) |
| `cloud_mask()` | scl, fmask, threshold, ndsi | Set cloud (and optionally shadow/snow) pixels to NoData |
| `cloud_fill()` | — | Fill cloud gaps using a multi-date time series |
| `clip()` | bbox or GeoJSON polygon | Crop to your AOI |
| `reproject()` | any target CRS | Change coordinate reference system |
| `resample()` | nearest, bilinear, cubic, lanczos | Change spatial resolution |
| `tile()` | — | Split a large raster into overlapping tiles |
| `collocate()` | bilinear, cubic, average, nearest; dB / linear / categorical | Snap several rasters onto one master grid (CRS, transform and shape), interpolating dB in linear power |
| `pansharpen()` | brovey, ihs, gram-schmidt | Sharpen multispectral bands using a higher-resolution panchromatic band |
| `mosaic()` | first, last, min, max, mean, sum | Merge scenes covering **different, adjacent areas** into one seamless image |
| `composite()` | median, mean, max, min, best_pixel | Merge scenes covering the **same area on different dates** into one cloud-free image |

:::{tip}

**`mosaic()` vs. `composite()` — the distinction that trips people
up**: `mosaic()` stitches spatially *adjacent, non-overlapping* tiles
into one larger image (e.g. two Sentinel-2 tiles covering the east
and west halves of your AOI). `composite()` stacks the *same* area
across *multiple dates* to build one cloud-free image (e.g. 12 monthly
scenes of one tile, taking the per-pixel median to erase clouds that
happened to be over different parts on different dates). If your
inputs are "same place, different time," you want `composite()`, not
`mosaic()`.
:::
## Atmospheric correction — `atmos()`

```python
result = client.preprocess.atmos("scene.tif", method="dos1")
```

**Why this matters**: sunlight passing through the atmosphere twice
(down to the surface, back up to the sensor) gets scattered and
absorbed — the raw digital numbers a satellite records aren't pure
surface reflectance, they include this atmospheric contribution. If
you're comparing one date's index values to another's (change
detection, time series), atmospheric differences between the two
acquisitions can masquerade as surface change unless corrected
for first.

:::{danger}

**Limitation.** Only `"dos1"` and `"dos2"` are complete implementations.
`"sen2cor"` is a **simplified** L1C to L2A conversion (divide by 10000, the Sentinel-2
quantification value), not the published Sen2Cor algorithm, which models atmospheric radiative
transfer with aerosol and water-vapour retrieval. `"flaash"`, `"6s"` and `"icor"` are
**placeholders**: calling one logs a warning and falls back to DOS1, because they need an
external executable this package does not bundle. If you need one of those algorithms, run the
external tool.
:::
**What DOS1/DOS2 actually do** (the two implementations): find
the darkest 1st-percentile pixel value in each band (the "dark
object" — assumed to be a surface that should reflect near-zero, like
deep clear water or shadow) and subtract it from every pixel in that
band. DOS2 additionally applies a small path-radiance correction on
top. This is a standard, useful technique — just a
simpler one than full radiative-transfer atmospheric correction.

**Use it**: before any multi-date comparison (change detection, time
series indices); skip it for single-date, single-scene analysis where
absolute reflectance accuracy doesn't matter (e.g. just running NDVI
on one date to look at relative vegetation patterns within that one
scene).

## Topographic correction — `topo_correct()`

```python
result = client.preprocess.topo_correct("scene.tif", dem="dem.tif", method="cosine")
```

**Why this matters**: in mountainous terrain, a slope facing the sun
looks artificially bright and a shaded slope looks artificially dark
— purely because of illumination geometry, not because the actual
land cover is different. This can badly distort vegetation indices
and classification in hilly terrain if uncorrected. Needs a DEM
covering the same AOI (see [Terrain Analysis (DEM / DSM / DTM)](terrain.md) for how to get
one via `client.search(..., providers=["opentopography"])`).

:::{warning}
This is a rough approximation. The sun is assumed to be 45° high, and the direction a slope faces is not used. See
[how it works](../../how-it-works/optical.md#terrain-correction) before relying on it.
:::

Three methods: `"cosine"` (the simplest, based purely on the
illumination angle), `"minnaert"` (adds an empirical correction for
how "shiny vs. matte" the surface is), `"c_correction"` (adds an
empirical per-band correction term, generally the most accurate of
the three but needs enough valid pixels to fit that term reliably).

**Use it**: any AOI with meaningful topographic relief where you're
computing vegetation indices or doing classification. Skip it for
flat terrain (the correction would have negligible effect anyway).

## Cloud masking — `cloud_mask()`

Best option when you have it: the Sentinel-2 scene classification (SCL). About a third of the area is
cloudy on 31 May 2024.

```{code-block} python
:class: gf-in

cloudy = client.search(
    SearchQuery(bbox=area, start_date="2024-05-31", end_date="2024-06-01", satellites=["Sentinel-2"]),
    providers=["element84"],
)[0]
got = client.stream(cloudy, bbox=area, destination="cloudy", bands=["red", "scl"])[0]
c = {path.stem.rsplit("_", 1)[-1]: path for path in got.output_paths}

masked = client.preprocess.cloud_mask(c["red"], method="scl", scl_band=c["scl"], output="red_masked.tif")
plot.plot_comparison({"Red band": str(c["red"]), "Clouds removed": "red_masked.tif"}, colormap="gray", vmin=0, vmax=4000);
```

```{code-block} text
:class: gf-print

┌ SEARCH PARAMETERS ───────────────────────────────────────────────────────┐
│ Providers  : element84                                                   │
│ BBox       : [-73.985, 40.760, -73.945, 40.805]                          │
│ Date range : 2024-05-31  →  2024-06-01                                   │
│ Cloud max  : 100%                                                        │
│ Product    : any                                                         │
└──────────────────────────────────────────────────────────────────────────┘
  ✓  element84                        1 scenes   0.7s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2B_18TWL_20240531_0_L2A                   │ 2024-05-31 │ sentinel-2b    │ 47%    │ —       │ —            │ —           │ —     │ 0.61  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  1 scene found  ·  0.7s
```

```{image} /_static/img/examples/preprocessing-4.webp
:class: gf-shot
:alt: Figure drawn by example 4
```

When no SCL band is available:

```python
result = client.preprocess.cloud_mask("scene.tif", method="fmask")
```

| `method=` | How it works | When to use it |
|---|---|---|
| `"scl"` | Reads a Sentinel-2 Scene Classification Layer band and masks the classified cloud/shadow classes (default: `[3,8,9,10,11]`) | **Best choice whenever you have an SCL band** — it's an official, per-pixel ESA classification, not a heuristic |
| `"fmask"` | A simplified brightness+whiteness heuristic (not the full FMask algorithm, which does multi-temporal + physical TOA tests) — needs at least 4 bands in blue/green/red/nir order | Reasonable fallback when no SCL band exists |
| `"threshold"` | Flags band-1 pixels above a brightness cutoff as cloud | Crude, single-band fallback — only reliable for obviously bright, thick cloud |
| `"ndsi"` | Computes NDSI internally and masks high-snow pixels — **requires bands in exactly `[blue, green, red, swir1]` order** (uses index 1 for green, index 3 for SWIR1) | Snow/ice removal, not actually cloud removal despite living on this method |

:::{warning}

`"ndsi"` and `"fmask"` both assume a **specific band order** in your
input raster, not just a minimum band count — passing the same 4
bands in the wrong order silently produces a wrong mask rather than
an error. If your raster was stacked via `client.indices.stack()` or
[Postprocessing](postprocessing.md), double-check the order you passed
matches what these methods expect (blue, green, red, nir, ...).
:::
`cloud_classes` (for `method="scl"`) lets you override which SCL class
values count as "cloud" — the Sentinel-2 SCL legend is: 0=nodata,
1=saturated, 2=dark area, 3=cloud shadow, 4=vegetation, 5=bare soil,
6=water, 7=unclassified, 8=cloud medium probability, 9=cloud high
probability, 10=thin cirrus, 11=snow/ice. The default `[3,8,9,10,11]`
masks shadow + all cloud classes + cirrus + snow; pass your own list
if, e.g., you want to keep thin cirrus pixels rather than discard
them.

## `cloud_fill()` — filling gaps with other dates

```{code-block} python
:class: gf-in

# The same band of two clear dates fills the gaps
others = client.stream(scenes[1:3], bbox=area, destination="data", bands=["red"])
filled = client.preprocess.cloud_fill(
    "red_masked.tif",
    time_series=[r.output_paths[0] for r in others],
    method="interpolate",
    output="red_filled.tif",
)
plot.plot_comparison({"Clouds removed": "red_masked.tif", "Filled": "red_filled.tif"}, colormap="gray", vmin=0, vmax=4000);
```

```{image} /_static/img/examples/preprocessing-5.webp
:class: gf-shot
:alt: Figure drawn by example 5
```

Fills cloud/nodata gaps in `input` (a single target scene) using
valid pixels from `time_series` (other dates covering the same AOI).
`method="interpolate"` (default) linearly interpolates between the
nearest valid dates on either side of a gap; `method="nearest"` just
copies the value from whichever supplied date is temporally closest.
useful when you want one specific date's raster filled in,
anchored to that date's actual values wherever they're valid — unlike
`composite()`, which blends every date together rather than treating
one as primary.

## Geometry operations

```{code-block} python
:class: gf-in

clipped = client.preprocess.clip("scene.tif", bbox=(-73.975, 40.770, -73.955, 40.790), output="clipped.tif")
reproj = client.preprocess.reproject("scene.tif", crs="EPSG:4326", output="scene_latlon.tif")
resampled = client.preprocess.resample("scene.tif", resolution=30.0, method="bilinear", output="scene_30m.tif")
```

```{code-block} python
:class: gf-in

import rasterio

for name in ["scene.tif", "clipped.tif", "scene_latlon.tif", "scene_30m.tif"]:
    with rasterio.open(name) as src:
        print(f"{name:17} {src.crs}  {src.width} x {src.height}")
```

```{code-block} text
:class: gf-print

scene.tif         EPSG:32618  344 x 504
clipped.tif       EPSG:32618  173 x 225
scene_latlon.tif  EPSG:4326  416 x 459
scene_30m.tif     EPSG:32618  114 x 168
```

`resample()` has three mutually-exclusive ways to specify the
target: `resolution=` (an absolute value in the raster's own CRS
units — degrees for geographic CRS, metres for projected), `scale_factor=`
(relative — `0.5` = half the current resolution, `2.0` = double), or
`reference=` (match another raster's grid *exactly* — same shape,
transform, *and* CRS, not just the same resolution number).

:::{tip}

**Use `reference=`, not two separate `resolution=` calls, when you
need two rasters to align pixel-for-pixel** (e.g. before
`client.indices.ndvi()`, which needs its bands on the same grid).
Two rasters independently resampled to "the same resolution" can
still end up with different origins/extents and fail to overlay
correctly — `reference=` guarantees an exact match.
:::
:::{note}

**`clip()` CRS handling.** A WGS84 boundary polygon (the usual AOI GeoJSON) clipped against a
raster in its native UTM projection is reprojected to match before masking, so the intersection
is computed in a common CRS.
:::
### `collocate()` — several rasters onto one grid

```{code-block} python
:class: gf-in

res = client.preprocess.collocate(
    [b["swir16"]], master=b["nir"], output_dir="aligned", input_scale="linear",
)
aligned = res.metadata["outputs"]  # one path per input, same order

for path in [b["swir16"], b["nir"], aligned[0]]:
    with rasterio.open(path) as src:
        print(src.width, "x", src.height, "pixels of", src.res[0], "m")
```

```{code-block} text
:class: gf-print

173 x 253 pixels of 20.0 m
344 x 504 pixels of 10.0 m
344 x 504 pixels of 10.0 m
```

`collocate()` compares CRS, transform and shape (not just shape) and reprojects only the
rasters that differ; the others are written through unchanged. It differs from
`resample(reference=...)` in three ways: it takes several rasters, it marks invalid and
outside-footprint pixels as NaN instead of filling them, and it respects the data domain.
`input_scale="db"` interpolates in linear power and converts back (averaging dB values would
bias the result low), `"linear"` interpolates the values as they are, and `"categorical"`
always uses nearest neighbour. When `input_scale` is omitted it is read from the raster's
`UNITS` tag (written by `GRDExtractor.extract_sigma0`); if there is no tag and the method is
not `nearest`, `collocate()` fails rather than guess.

**Resampling method choice matters**: `"nearest"` preserves exact
original values (use for categorical/classified data — resampling a
land-cover class map with `"bilinear"` would create meaningless
fractional class values); `"bilinear"`/`"cubic"` smooth continuous
data like reflectance or elevation; `"lanczos"` is sharper but can
introduce ringing artifacts near hard edges — generally reserve it for
final visual output, not analysis inputs.

## `tile()` — splitting a large raster for chunked processing

```{code-block} python
:class: gf-in

result = client.preprocess.tile("scene.tif", tile_size=256, overlap=32, output_dir="tiles")
tiles = result.metadata["tile_paths"]
len(tiles)
```

```{code-block} text
:class: gf-out

6
```

Splits a raster into overlapping square tiles (`tile_size` pixels,
`overlap` pixels shared between adjacent tiles) — useful for feeding
memory-constrained processing steps or a model that expects
fixed-size input chunks. `min_coverage` (default `0.1`) skips tiles
where less than that fraction of the tile is valid (non-nodata) data,
so edge tiles that are almost entirely nodata aren't written out.

## `pansharpen()` — multispectral + panchromatic → sharper multispectral

```python
sharp = client.preprocess.pansharpen(pan="panchromatic.tif", ms="multispectral.tif", method="brovey")
```

Many satellites deliver a lower-resolution color image alongside a
higher-resolution grayscale ("panchromatic") band — pansharpening
combines them to approximate a higher-resolution color image. Three
methods: `"brovey"` (fast, simple ratio-based, can shift colors
slightly on very bright targets), `"ihs"` (Intensity-Hue-Saturation
transform, generally better color preservation), `"gram-schmidt"`
(usually the best spectral fidelity of the three, at more compute
cost).

## Mosaic vs. composite — full detail

```{code-block} python
:class: gf-in

# mosaic(): different areas, same time -- put the tiles from above back together
mosaic = client.preprocess.mosaic(tiles, method="first", output="mosaic.tif")

# composite(): same area, different times -- one image from three dates
reds = [b["red"]] + [r.output_paths[0] for r in others]
composite = client.preprocess.composite(inputs=reds, method="median", output="median_red.tif")
mosaic.success, composite.success
```

```{code-block} text
:class: gf-out

(True, True)
```

`mosaic()` puts every input on one output grid: the first input's CRS, pixel size and grid
origin, extended to the union of all footprints. It then resolves overlaps per pixel with
`method`:

- `"first"` (default): the first input with valid data wins.
- `"last"`, `"min"`, `"max"`.
- `"mean"`: overlaps are averaged.
- `"sum"`.

Further behaviour:

- **Other CRSs.** Inputs in another CRS or on another pixel grid are reprojected onto the output
  grid (`resampling="nearest"` by default; `align="strict"` refuses them). Before 2.8 they were
  placed as if their coordinates were in the first input's CRS.
- **SAR backscatter** tagged dB or amplitude (or given `input_scale=`) is combined in linear
  power and written back in its scale. Averaging −10 and −20 dB gives −12.6 dB.
- **No data.** The output declares a nodata value. Inputs that declare none can be given one with
  `src_nodata=`, for example 0 for the zero borders of Sentinel-1 GRD, which would otherwise
  overwrite real data in the overlaps.

`composite()` stacks every input date, then reduces per-pixel across
the time dimension: `"median"` (the standard choice — robust against
transient clouds/outliers without needing an explicit cloud mask),
`"mean"`, `"max"` (commonly used for max-NDVI compositing — pass NDVI
rasters as `inputs` to get the greenest pixel per location across the
whole period), `"min"`, `"best_pixel"` (picks the least-cloudy pixel
per location using `cloud_masks` if you supply them, rather than a
blind statistical reduction).

Inputs not on the first input's grid are reprojected onto it (`align="strict"` refuses them;
`align="shape"`, the old behaviour, resamples to the same shape without checking where the
pixels are, and is deprecated). SAR backscatter tagged dB or amplitude, or given `input_scale=`,
is composited in linear power and written back in its scale. For SAR time series see
[SAR processing](../sar-insar/sar.md#time-series-composites-queganyu-flood-extent-over-time).

:::{tip}

**common workflow**: cloud-mask each date individually first
(`cloud_mask()`), *then* composite with `method="median"` — the
median naturally ignores the NaN/NoData gaps left by masking, giving
you a clean, cloud-free multi-month view without needing every single
input date to itself be cloud-free.
:::
:::{note}

Terrain-specific operations (`terrain_derivatives()`,
`topographic_wetness_index()`, `curvature()`,
`terrain_ruggedness_index()`, `identify_depressions()`,
`extract_drainage_network()`) also live on this same `Preprocessor`
class, reachable the same way (`client.preprocess.terrain_derivatives(...)`)
— documented separately on [Terrain Analysis (DEM / DSM / DTM)](terrain.md) since they form
a coherent topic of their own (DEM/DSM/DTM analysis) rather than
general-purpose optical preprocessing.
:::