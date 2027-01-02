# Postprocessing

Turn a raster analysis result into GIS-ready vectors and statistics.

The examples on this page start from a small Sentinel-2 scene of New York, which needs no account.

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
  ✓  element84                       24 scenes   1.4s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2B_18TWL_20240524_0_L2A                   │ 2024-05-24 │ sentinel-2b    │ 0%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2A_18TWL_20240628_0_L2A                   │ 2024-06-28 │ sentinel-2a    │ 3%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2A_18TWL_20240618_0_L2A                   │ 2024-06-18 │ sentinel-2a    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  3 scenes found  ·  1.4s
```

```{code-block} python
:class: gf-in

files = client.stream(scenes[0], bbox=area, destination="data", bands=["green", "red", "nir"])[0]
green, red, nir = files.output_paths

client.indices.ndvi(red=red, nir=nir, output="ndvi.tif")
client.indices.ndwi(green=green, nir=nir, output="ndwi.tif");
```

And two zones, drawn by hand:

```{code-block} python
:class: gf-in

import geopandas as gpd
from shapely.geometry import Polygon, box

park = Polygon([(-73.9819, 40.7681), (-73.9581, 40.8006), (-73.9493, 40.7969), (-73.9731, 40.7644)])
houses = box(-73.962, 40.768, -73.955, 40.775)
zones = gpd.GeoDataFrame(
    {"name": ["Central Park", "Upper East Side"], "land_use": ["park", "housing"]},
    geometry=[park, houses], crs="EPSG:4326",
)
zones.to_file("zones.geojson")
```

## Overview

Raster results are not always the end product. Planners and managers often need polygons they can open in a GIS, summary statistics per parcel or district, and files that are small enough to share. The postprocessing tools convert an analysis result into those forms: thresholded rasters become polygons, polygons are smoothed and regularised into cleaner shapes, statistics are computed for each zone you supply, and finished rasters are compressed or written as Cloud-Optimized GeoTIFFs.

A typical sequence starts from an index or class map, vectorises the cells that meet a condition, cleans the geometry, and then summarises the raster under each parcel or administrative boundary into a table. The vector-to-vector tools, such as buffer, centroids, dissolve and overlay, then prepare the layers for the final map or report.

## Raster → vector

```{code-block} python
:class: gf-in

result = client.post.vectorize(
    "ndvi.tif", band=1, threshold=0.5, output="green.geojson",
    format="geojson", min_area=5000.0,
)
green_areas = gpd.read_file("green.geojson")
len(green_areas), "areas of dense vegetation"
```

```{code-block} text
:class: gf-out

(33, 'areas of dense vegetation')
```

```{code-block} python
:class: gf-in

green_areas.plot(figsize=(6, 6), color="#27ae60");
```

```{image} /_static/img/examples/postprocessing-5.webp
:class: gf-shot
:alt: Figure drawn by example 5
```

Converts a raster (e.g. a classification or binary mask) to vector
polygons. `threshold` applies a binary cutoff before vectorizing
(pixels ≥ threshold → 1, else 0) — omit it to vectorize the raster's
existing discrete values directly. `format` accepts `"geojson"`,
`"gpkg"`, or `"shp"`. `min_area` discards polygons smaller than that
area in CRS units² — useful for dropping single-pixel noise from a
noisy classification.

## Vector cleanup

| Method | What it does |
|---|---|
| `smooth(input, tolerance=1.0, method="simplify")` | Simplify/smooth boundaries — `"simplify"` (Douglas-Peucker) or `"buffer"` (buffer then un-buffer, rounds sharp corners) |
| `regularize(input, corner_threshold_deg=30.0)` | Orthogonalize building footprints or irregular polygons — snaps edges to right angles where the corner angle is within `corner_threshold_deg` of 90° |
| `buffer(input, distance=10.0, cap_style="round", join_style="round")` | Buffer geometries by `distance` (CRS units). `cap_style`: `"round"`/`"flat"`/`"square"`. `join_style`: `"round"`/`"mitre"`/`"bevel"` |
| `centroids(input)` | Extract centroid points from polygon/line geometries |
| `add_geometry_metrics(input)` | Adds `area_m2`, `perimeter_m`, and `compactness` (Polsby-Popper — 1.0 = a perfect circle) columns |

```{code-block} python
:class: gf-in

smoothed = client.post.smooth("green.geojson", tolerance=10.0, output="green_smooth.geojson")
with_metrics = client.post.add_geometry_metrics("green_smooth.geojson", output="green_metrics.geojson")
table = gpd.read_file("green_metrics.geojson").sort_values("area_m2", ascending=False)
print(table[["area_m2", "perimeter_m", "compactness"]].head(3).round(2).to_string(index=False))
```

```{code-block} text
:class: gf-print

  area_m2  perimeter_m  compactness
2901000.0     44289.52         0.02
 477850.0     13032.68         0.04
  71250.0      1857.97         0.26
```

For buildings, `regularize` also squares the corners:

```python
buildings = client.post.vectorize("building_mask.tif", threshold=0.5, min_area=20.0)
smoothed = client.post.smooth(buildings, tolerance=0.5)
regular = client.post.regularize(smoothed, corner_threshold_deg=25.0)
```

## Raster mask cleanup

`client.post.clean_mask` cleans a binary class mask (1 class, 0 background, 255 no data), such as
a flood map. It applies morphology first, then the minimum mapping unit:

```{code-block} python
:class: gf-in

import numpy as np
import rasterio

# A water mask: 1 water, 0 land
with rasterio.open("ndwi.tif") as src:
    water, profile = (src.read(1) > 0.0).astype("uint8"), src.profile
profile.update(dtype="uint8", nodata=255)
with rasterio.open("water.tif", "w", **profile) as dst:
    dst.write(water, 1)

r = client.post.clean_mask("water.tif", "water_clean.tif",
                           morphology="open", radius=1,        # drop specks and one-pixel spurs
                           min_area_m2=1000, fill_holes=True)  # no patches or holes under 0.1 ha
with rasterio.open("water_clean.tif") as src:
    print("water pixels before:", int((water == 1).sum()), " after:", int((src.read(1) == 1).sum()))
```

```{code-block} text
:class: gf-print

water pixels before: 22501  after: 20835
```

| Option | Effect |
|---|---|
| `min_area_m2` / `min_pixels` | Removes class patches smaller than the unit. Areas are true ground areas: on a geographic grid each row's pixel area comes from the WGS84 ellipsoid. |
| `fill_holes` | Also fills background holes smaller than the unit, if the class encloses them completely (a gap reaching the edge or no data is not a hole). |
| `keep_touching_nodata` (default `True`) | Keeps patches that touch no data or the raster edge: they may continue where nothing was observed. |
| `connectivity` | 8 (default) or 4 neighbours. |
| `morphology`, `radius` | `"open"` removes specks and thin protrusions; `"close"` fills narrow gaps (disk of `radius` pixels). No data neither erodes the class nor lets it grow. |

No data stays no data. The tags of the input are kept, and a `CLEANUP` tag records what was done.
Command line: `pygeofetch post clean-mask flood.tif --min-area 1000 --fill-holes --morphology open`.

## Zonal statistics

```{code-block} python
:class: gf-in

result = client.post.zonal_stats(
    "ndvi.tif", "zones.geojson", output="stats.csv",
    stats=["mean", "median", "std"], band=1, all_touched=False,
)
print(open("stats.csv").read())
```

```{code-block} text
:class: gf-print

zone_id,name,land_use,mean,median,std
0,Central Park,park,0.6756903529167175,0.8308457732200623,0.3133973181247711
1,Upper East Side,housing,0.2025023251771927,0.15983381867408752,0.1562291830778122
```

Computes `mean`, `median`, `min`, `max`, `std`, `count` per zone by
default; pass `stats` to compute a subset. `all_touched=True` includes
any pixel touching a zone's boundary, not just pixels whose center
falls inside it — matters for small zones relative to pixel size.

## Validation and exposure

These steps score a hazard map against a reference and report what it affects. Areas everywhere are
**true ground areas**: exact per row on geographic grids, and corrected for the projection's areal
scale on projected grids. Web Mercator at 60° latitude would otherwise overstate areas fourfold;
UTM changes them by under 0.1%.

### Reference maps

```python
# Polygons → raster on the map's grid. Outside `extent` (the mapped area) is no data (255),
# so ground the reference never mapped is not scored as "no flood".
client.post.rasterize("reference_flood.gpkg", "flood_classes.tif", "reference.tif",
                      extent="reference_extent.gpkg")

# Or a Sentinel-2 L2A water mask: MNDWI (B03, B11) with clouds, shadow and snow masked by SCL
client.post.water_reference("B03.tif", "B11.tif", "s2_water.tif", scl="SCL.tif",
                            offset=-1000)   # processing baseline >= 04.00 (from 25 Jan 2022)
```

Two notes on `water_reference`:

- **The threshold** is found automatically from the scene (split-based), or is given. If the scene
  has no separable water the call fails rather than guess; 0 is the usual manual value.
- **The offset.** Sentinel-2 L2A products from processing baseline 04.00 add 1000 to every value.
  Without `offset=-1000`, the index keeps its sign, so a threshold of 0 still works. But its
  magnitude shrinks toward 0, and any other threshold, including the automatic one, goes wrong.
  In the test, water at an MNDWI of 0.71 read as 0.24.

Pick an optical scene close in time to the SAR acquisition; flood water recedes within days.

### Accuracy

Here the water mask from above is checked against the free ESA WorldCover map:

```{code-block} python
:class: gf-in

client.ancillary.get("worldcover", "water_clean.tif", "worldcover.tif")

r = client.post.accuracy(
    "water_clean.tif", "worldcover.tif",
    prediction_classes={"land": [0], "water": [1]},                  # map values per class
    reference_classes={"land": [10, 20, 30, 40, 50, 60, 90], "water": [80]},
    output="accuracy.json",
)
r.metadata["overall_accuracy"], r.metadata["kappa"]
```

```{code-block} text
:class: gf-out

(0.989070006016977, 0.9498290291553717)
```

Use `exclude="permanent_water.tif"` to score only new flooding.

- **The matrix** has rows for the map and columns for the reference, as in Olofsson et al. 2014.
  It is given in km² and in pixels. The measures come from the km² matrix, so on a geographic grid
  a pixel weighs the ground it covers.
- **Measures per class:** user's and producer's accuracy (precision and recall), F1, IoU (the
  critical success index for a binary map), commission and omission error, and bias (map area over
  reference area). Overall: accuracy, kappa, and Matthews correlation for two classes.
- **No data** on either side is left out and counted separately.

Counting mapped pixels gives a biased area estimate. To estimate area with confidence intervals,
use a stratified sample instead:

```python
from pygeofetch.validation.accuracy import stratified_sample, area_estimate

points, strata = stratified_sample("flood_classes.tif", {0: 100, 1: 100, 2: 50},
                                   output="sample.gpkg")   # interpret each point
est = area_estimate(counts, [strata[c]["area_km2"] for c in (0, 1, 2)], ["dry", "flood", "permanent"])
est["classes"]["flood"]["area"], est["classes"]["flood"]["area_ci"]   # km², ± 95 %
```

`counts` is the matrix of interpreted sample points, with rows for the map class and columns for
the reference class. The estimators are those of Olofsson et al. (2014, *Remote Sensing of
Environment* 148:42–57); the tests reproduce their worked example (21,158 ± 6,158 ha).

### Exposure

```python
r = client.post.exposure(
    "flood_classes.tif", "exposure.csv",
    hazard_classes=[1],                     # open flood water
    zones="districts.gpkg", zone_field="name",
    population="worldpop_100m.tif",         # people per pixel
    landcover="worldcover.tif",             # e.g. client.ancillary.get("worldcover", ...)
)
```

There is one row per zone (or one for the whole map), with:

- the zone, mapped, no-data and exposed areas (km²);
- the exposed fraction of the mapped area;
- the exposed area per land-cover class;
- the people exposed, in the mapped area, and in unmapped (no-data) ground.

**Population** counts are never interpolated:

- **Hazard pixels finer than the population pixels:** each hazard pixel takes the density of the
  population pixel it falls in.
- **Otherwise:** the hazard class is read at each population pixel's centre.
- Either way each person is counted once, which the tests check at both resolutions.
- People in no-data areas are reported as unmapped, not as safe.

Command line:

```bash
pygeofetch post accuracy flood_classes.tif reference.tif --prediction-classes "dry=0,3;water=1,2" --reference-classes "dry=0;water=1"
```

```bash
pygeofetch post exposure flood_classes.tif -o exposure.csv --zones districts.gpkg --zone-field name --population pop.tif
```

### Masks and what they remove

```python
from pygeofetch.processing import masks as M

M.slope("dem.tif", "slope.tif", like="classes.tif")                       # degrees, true ground spacing
M.from_layer("slope.tif", "steep.tif", ">", 10)                            # 1 excluded, 0 kept, 255 no data
M.from_layer("worldcover.tif", "built.tif", None, None, values=[50], like="classes.tif")
M.from_layer("gsw.tif", "permanent.tif", ">=", 80, like="classes.tif")
M.sea("sea.tif", like="classes.tif", water="water.tif", dem="dem.tif")    # edge-connected, <= 2 m
rows = M.mask_report({"layover/shadow": "post_mask.tif", "slope > 10°": "steep.tif",
                      "permanent water": "permanent.tif", "built-up": "built.tif", "sea": "sea.tif"},
                     like="classes.tif", valid="post_vv.tif", output_csv="masks.csv")
```

`mask_report` gives the area each mask removes on its own and cumulatively, in the given order.
The last row is the observable area, the part of the area the map can speak about.

`sea` keeps only water that is connected to the edge of the grid and lies at most `max_height_m`
above sea level. A lake inside the area (Lake Karla sits at about 45 m) is not sea.

### Exposed buildings, roads and fields

```python
from pygeofetch.processing.exposure import vector_exposure

vector_exposure("classes.tif", "buildings.gpkg", hazard_classes=[1])   # n_exposed, n_unobserved
vector_exposure("classes.tif", "roads.gpkg")                           # + length_km, exposed_length_km
```

- **Points** are counted inside the exposed area.
- **Lines** are measured inside it in km, in the local UTM zone.
- **Polygons** are counted where they touch it, with their exposed area in km² (equal-area).
- **Unobserved.** Features over no-data pixels are counted as `n_unobserved`, not as safe.

### Agreement map

`accuracy(..., agreement_output="agreement.tif")` maps where the map and the reference agree for
the positive class:

| Value | Meaning |
|---|---|
| 1 | both |
| 2 | map only (commission) |
| 3 | reference only (omission) |
| 0 | neither |
| 255 | not compared |

## Compression & Cloud Optimized GeoTIFF

```{code-block} python
:class: gf-in

# An uncompressed copy to start from
with rasterio.open("ndvi.tif") as src:
    values, profile = src.read(), src.profile
profile.pop("compress", None)
with rasterio.open("plain.tif", "w", **profile) as dst:
    dst.write(values)

compressed = client.post.compress("plain.tif", method="deflate", zlevel=6, output="small.tif")
print("ratio:", compressed.metadata["ratio"])   # measured compression ratio

cog_result = client.post.cog("plain.tif", compress="deflate", output="cog.tif")
cog_result.success
```

```{code-block} text
:class: gf-print

ratio: 1.66
```

```{code-block} text
:class: gf-out

True
```

`compress()` applies lossless GeoTIFF compression (`"lzw"`,
`"deflate"`, `"zstd"`, `"packbits"`) and reports the measured
compression ratio and file sizes in `result.metadata` — not an
estimate. `cog()` converts to a Cloud Optimized GeoTIFF
(internal tiling + overviews), the format most cloud-native raster
tools (rasterio, GDAL VSI, STAC-based viewers) expect for efficient
partial reads.

## Vector ↔ vector overlay

Combine, merge, and relate two vector layers by their geometry —
different from `zonal_stats` above, which relates a
*raster* to vector zones. These three are thin wrappers around
GeoPandas's own overlay engine, so behavior matches
`geopandas.overlay`/`dissolve`/`sjoin` if you already know them.

```{code-block} python
:class: gf-in

# The green areas inside each zone
client.post.overlay("green_smooth.geojson", "zones.geojson",
                    output="green_in_zones.geojson", how="intersection")

# Merge the pieces by land use
client.post.dissolve("green_in_zones.geojson", output="by_use.geojson", by="land_use")
merged = gpd.read_file("by_use.geojson").to_crs("EPSG:32618")
print((merged.set_index("land_use").area / 1e6).round(2).to_string())   # km²
```

```{code-block} text
:class: gf-print

land_use
park    2.76
```

```{code-block} python
:class: gf-in

# Which zone does each point fall inside?
points = gpd.GeoDataFrame({"id": [1, 2]}, geometry=gpd.points_from_xy([-73.966, -73.958], [40.782, 40.771]), crs="EPSG:4326")
points.to_file("points.geojson")
client.post.spatial_join("points.geojson", "zones.geojson",
                         output="points_with_zone.geojson", predicate="within")
print(gpd.read_file("points_with_zone.geojson")[["id", "name"]].to_string(index=False))
```

```{code-block} text
:class: gf-print

 id            name
  1    Central Park
  2 Upper East Side
```

| Method | What it does |
|---|---|
| `overlay(left, right, output, how="intersection")` | Combine two layers by geometric relationship — `"intersection"`, `"union"`, `"difference"` (left minus right), `"symmetric_difference"`, or `"identity"` |
| `dissolve(input, output, by=None, aggfunc="first")` | Merge polygons sharing the same value in the `by` column into single geometries; omit `by` to merge everything into one |
| `spatial_join(left, right, output, how="inner", predicate="intersects")` | Attach `right`'s attributes to `left` by spatial relationship (`"intersects"`, `"within"`, `"contains"`, `"touches"`, `"crosses"`, `"overlaps"`) instead of a shared key column |

All three reproject `right` to match `left`'s CRS automatically
when the two differ — checked and handled, not left to silently
produce a wrong or empty result. All three require an explicit
`output` path, since the right vector format (GeoJSON, Shapefile,
GeoPackage) depends on what you're doing with the result, unlike
raster outputs which have a sensible default naming convention.

**A common mistake worth flagging directly**: `predicate="intersects"`
(the default for `spatial_join`) also matches features that merely
touch at an edge. If you need points *inside* a polygon,
not on its boundary, use `predicate="within"` instead.

