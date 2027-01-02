# Classification

Turn a multi-band raster into a map of discrete classes — land cover,
water vs. land, crop type, anything a spectral signature can
distinguish. Two different approaches, for two different real
situations: **K-means** when you have no labeled examples and want
pygeofetch to find natural groupings on its own, and **Random
Forest/SVM** when you have labeled training samples and want a
model that generalizes to the rest of the scene.

This fills a gap that existed everywhere else in pygeofetch:
every spectral index and processing tool assumed you'd bring your own
classifier from a separate library. `client.classify` is that
classifier, built directly on the same raster I/O conventions as
`client.indices` and `client.preprocess` — its output is immediately
usable with `client.post.vectorize()` and `client.post.zonal_stats()`,
which already expected "a classification raster" as input.

## Overview

Classification turns a multi-band image into a map of categories, such as water, forest, bare ground and built-up land. pygeofetch offers two routes that suit different starting points. If you have no labelled examples, K-means clustering finds natural groups in the spectral data, and you decide afterwards what each group represents. If you do have labelled training areas, Random Forest or a support vector machine learns the spectral signature of each class and applies it to the whole scene.

For a first pass, run K-means with a small number of clusters and look at the result next to the original image; it shows quickly whether the classes you care about are spectrally separable at all. When you need a map you can report, use the supervised route: collect training samples that cover the variety within each class, hold some back for testing, and read the accuracy figures before trusting the output. Both routes read and write ordinary GeoTIFF files, so the class map can be clipped, vectorised and analysed with the other tools in the package.

## Quick start

Get four bands of a clear Sentinel-2 scene over New York. No account is needed.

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

bands = ["blue", "green", "red", "nir"]
files = client.stream(scenes[0], bbox=area, destination="data", bands=bands)[0]

# One path per band name: b["red"], b["nir"], ...
b = {path.stem.rsplit("_", 1)[-1]: path for path in files.output_paths}
list(b)
```

```{code-block} text
:class: gf-out

['blue', 'green', 'red', 'nir']
```

```{code-block} python
:class: gf-in

inputs = [b["blue"], b["green"], b["red"], b["nir"]]

# No training data needed -- groups pixels by spectral similarity
clusters = client.classify.kmeans(inputs=inputs, n_clusters=5, output="clusters.tif")
clusters.success
```

```{code-block} text
:class: gf-out

True
```

## Unsupervised: K-means

```{code-block} python
:class: gf-in

result = client.classify.kmeans(inputs=inputs, n_clusters=5, output="clusters.tif")
result.metadata
```

```{code-block} text
:class: gf-out

{'n_clusters': 5, 'valid_pixel_fraction': 1.0}
```

```{code-block} python
:class: gf-in

plot.quicklook("clusters.tif", mode="categorical");
```

```{image} /_static/img/examples/classification-5.webp
:class: gf-shot
:alt: Figure drawn by example 5
```

Every input band is read fully and stacked into one array; each pixel
becomes a point in N-dimensional spectral space (N = number of input
bands), and K-means groups them into `n_clusters` clusters by spectral
similarity alone.

**The cluster IDs are arbitrary.** Cluster `0` has no inherent meaning
— it isn't "water" just because it's the first cluster. After running
K-means, inspect each cluster's spectral signature (e.g., its
mean NDVI, or overlay it on a true-color composite) to figure out
which cluster corresponds to which class, before using the
result for anything downstream.

**Choosing `n_clusters`**: start with your best guess at the
number of distinct land-cover types in the scene, then look at the
result — clusters that never form a coherent, spatially sensible
region usually mean you've asked for more clusters than the data
actually supports.

## Supervised: Random Forest / SVM

### Real training data format

`training_data` is any vector file GeoPandas can read (GeoJSON,
Shapefile, GeoPackage) with one attribute column holding the class
label. Both point and polygon geometries work, and mean different
things for how many pixels each label actually contributes:

- **Points**: exactly one pixel sampled per point — the pixel the
 point falls inside.
- **Polygons**: every pixel the polygon's footprint covers gets
 labeled — a single polygon over a large, homogeneous field can
 contribute thousands of training pixels from one drawn shape.

Training samples are points or polygons with a class name. Here the names come from the free ESA WorldCover map, read at
600 random points:

```{code-block} python
:class: gf-in

import geopandas as gpd
import numpy as np
import rasterio

client.ancillary.get("worldcover", b["red"], "worldcover.tif")
names = {10: "trees", 30: "grass", 50: "built-up", 80: "water"}

with rasterio.open("worldcover.tif") as src:
    classes, rng = src.read(1), np.random.default_rng(0)
    rows, cols = rng.integers(0, src.height, 600), rng.integers(0, src.width, 600)
    xs, ys = src.xy(rows, cols)
    points = gpd.GeoDataFrame({"code": classes[rows, cols]}, geometry=gpd.points_from_xy(xs, ys), crs=src.crs)

points["land_cover"] = points["code"].map(names)
points = points.dropna()
points.to_file("training_samples.geojson")
print(points["land_cover"].value_counts().to_string())
```

```{code-block} text
:class: gf-print

land_cover
built-up    349
trees       158
water        85
grass         7
```

```{code-block} python
:class: gf-in

result = client.classify.train(
    inputs=inputs,
    training_data="training_samples.geojson",
    class_field="land_cover",       # the column holding the class labels
    output_model="model.joblib",
    model_type="random_forest",     # or "svm"
    n_estimators=100,               # Random Forest only
    test_size=0.2,                  # share held back for the accuracy check
)
result.metadata
```

```{code-block} text
:class: gf-out

{'model_type': 'random_forest', 'n_train_samples': 479, 'n_test_samples': 120, 'test_accuracy': 0.8833333333333333, 'classification_report': {'built-up': {'precision': 0.8904109589041096, 'recall': 0.9285714285714286, 'f1-score': 0.9090909090909091, 'support': 70.0}, 'grass': {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0, 'support': 1.0}, 'trees': {'precision': 0.8666666666666667, 'recall': 0.8125, 'f1-score': 0.8387096774193549, 'support': 32.0}, 'water': {'precision': 1.0, 'recall': 0.8823529411764706, 'f1-score': 0.9375, 'support': 17.0}, 'accuracy': 0.8833333333333333, 'macro avg': {'precision': 0.6892694063926941, 'recall': 0.6558560924369747, 'f1-score': 0.671325146627566, 'support': 120.0}, 'weighted avg': {'precision': 0.8921841704718417, 'recall': 0.8833333333333333, 'f1-score': 0.8867714442815249, 'support': 120.0}}}
```

**Accuracy is always computed on a held-out test split** that is never used for training.
This is not an optional flag. `result.metadata` also carries the full `classification_report`
(per-class precision, recall and F1), so you can check whether the model struggles on one
class rather than trusting a single overall number.

**A deliberate constraint**: training raises a clear error if
fewer than 10 valid training pixels were actually extracted — usually
a sign the training geometries don't actually overlap the raster's
extent or CRS, not a subtle statistical warning to ignore.

### Applying the trained model

```{code-block} python
:class: gf-in

result = client.classify.predict(inputs=inputs, model="model.joblib", output="land_cover_map.tif")
result.metadata
```

```{code-block} text
:class: gf-out

{'valid_pixel_fraction': 1.0}
```

```{code-block} python
:class: gf-in

with rasterio.open("land_cover_map.tif") as src:
    land = src.read(1)

# Classes are numbered in alphabetical order
plot.plot_classification(
    land,
    class_labels={0: "Built-up", 1: "Grass", 2: "Trees", 3: "Water"},
    class_colors={0: "#b0b7bf", 1: "#a3d977", 2: "#1e8449", 3: "#3498db"},
    title="Land cover",
);
```

```{image} /_static/img/examples/classification-9.webp
:class: gf-shot
:alt: Figure drawn by example 9
```

`inputs` must be the same bands, in the same order, used for
training — `predict()` checks the band count against what the saved
model expects and fails with a clear message naming the mismatch,
rather than letting scikit-learn's own less specific shape error
surface instead.

## Clipping the result to an AOI

Both `kmeans` and `predict` accept `bbox`, `geometry`, and
`geometry_crs` — same handling as every method in
[Spectral Indices](spectral-indices.md#clipping-the-result-to-an-aoi)
and `Preprocessor.clip()`:

```{code-block} python
:class: gf-in

import geopandas as gpd
from shapely.geometry import Polygon

park = Polygon([(-73.9819, 40.7681), (-73.9581, 40.8006), (-73.9493, 40.7969), (-73.9731, 40.7644)])
gpd.GeoDataFrame({"name": ["Central Park"]}, geometry=[park], crs="EPSG:4326").to_file("park.geojson")
```

```{code-block} python
:class: gf-in

land_cover = client.classify.predict(
    inputs=inputs, model="model.joblib", geometry="park.geojson", output="park_cover.tif",
)
land_cover.success
```

```{code-block} text
:class: gf-out

True
```

`train()` doesn't take a clip option — clip your training data's
extent before extracting samples if you need to restrict it, since
clipping *after* training a model doesn't do anything meaningful.

## CLI reference

```bash
# Unsupervised
pygeofetch classify kmeans B02.tif B03.tif B04.tif B08.tif -k 5 -o clusters.tif

# Train
pygeofetch classify train B02.tif B03.tif B04.tif B08.tif \
    --training-data samples.geojson --class-field land_cover \
    -o model.joblib --model-type random_forest --n-estimators 100

# Predict
pygeofetch classify predict B02.tif B03.tif B04.tif B08.tif \
    -m model.joblib -o land_cover_map.tif

# Clip the result
pygeofetch classify predict B02.tif B03.tif B04.tif B08.tif \
    -m model.joblib --geometry farm_boundary.geojson
```

Run `pygeofetch classify COMMAND --help` for the full option list of
any individual command.

## Common pitfalls

- **Mismatched band resolutions or extents.** All `inputs` must
 already share the same grid — same shape, same transform.
 Reproject/resample mismatched bands first (see
 [Preprocessing](preprocessing.md)) rather than pass them directly.
- **Too few, or spatially clustered, training samples.** A model
 trained on 15 points all drawn from one corner of the scene will
 confidently mispredict everywhere else — spread training
 samples across the actual range of conditions you expect the model
 to see.
- **Treating K-means cluster IDs as meaningful class labels without
 checking.** Always inspect what each cluster actually represents
 before reporting results from it.
- **Class imbalance in training data.** If 90% of your training
 pixels are one class, the model can reach high overall accuracy by
 mostly ignoring the rare classes — check the per-class breakdown in
 `classification_report`, not just `test_accuracy`, before trusting
 a model on a imbalanced problem.

## Full method reference

| Method | Real purpose | Needs training data? |
|---|---|---|
| `kmeans(inputs, n_clusters=5, ...)` | Unsupervised clustering | No |
| `train(inputs, training_data, class_field, output_model, ...)` | Fit a supervised model | Yes |
| `predict(inputs, model, ...)` | Apply a trained model | No (uses a saved model) |

**Not yet supported**: chunked/memory-safe processing for rasters
larger than available RAM — unlike the methods in
[Spectral Indices](spectral-indices.md), `kmeans` and `predict` both
currently read every input band fully into memory. `train()`'s own
training-sample extraction is inherently limited to what fits in
memory regardless, since scikit-learn's fit step needs the full
training array at once.
