# Plotter

```bash
pip install "pygeofetch[viz]"
```

Static plotting for almost any raster output: indices, SAR intensity,
classifications, comparisons, and 3D terrain.

## Overview

Plotting is how you check that an analysis did what you expected. The plotter produces static figures from the files pygeofetch writes, so that you can inspect an index, a classification, a radar image or a before-and-after comparison without leaving Python. `quicklook` is the fastest route: give it a raster and it chooses sensible colours and limits, and the purpose-built plots add the extras that particular outputs need, such as a legend with class names or a diverging colour scale centred on zero for change maps.

Figures can be saved at publication resolution and used directly in reports. Choose the colour map to match the meaning of the data: a diverging scale for change, a sequential scale for quantities, and a categorical palette for classes, as in the vegetation trend maps in the [case studies](../workflows/case-studies.md).

## quicklook — one call for almost anything

The examples on this page use a small Sentinel-2 scene of New York, which needs no account.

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
  ✓  element84                       24 scenes   1.2s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2B_18TWL_20240524_0_L2A                   │ 2024-05-24 │ sentinel-2b    │ 0%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2A_18TWL_20240628_0_L2A                   │ 2024-06-28 │ sentinel-2a    │ 3%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2A_18TWL_20240618_0_L2A                   │ 2024-06-18 │ sentinel-2a    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  3 scenes found  ·  1.2s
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

import rasterio

client.indices.ndvi(red=b["red"], nir=b["nir"], output="ndvi.tif")
plot.quicklook("ndvi.tif");   # index -> diverging colormap
```

```{code-block} text
:class: gf-out

<Figure size 600x600 with 2 Axes>
```

```{image} /_static/img/examples/plotter-3.webp
:class: gf-shot
:alt: Figure drawn by example 3
```

```{code-block} python
:class: gf-in

with rasterio.open("ndvi.tif") as src:
    ndvi = src.read(1)

plot.quicklook((ndvi > 0.5).astype("uint8"));   # categorical -> automatic legend
```

```{code-block} text
:class: gf-out

<Figure size 600x600 with 1 Axes>
```

```{image} /_static/img/examples/plotter-4.webp
:class: gf-shot
:alt: Figure drawn by example 4
```

`quicklook()` uses value-range heuristics, not format detection: few
distinct values → categorical; mostly-negative dB range → SAR
grayscale; values within `[-1, 1]` → diverging index colormap;
otherwise → continuous. All overridable via `mode=`.

## Purpose-built plots

```{code-block} python
:class: gf-in

plot.plot_rgb(b["red"], b["green"], b["blue"], title="True colour");
```

```{image} /_static/img/examples/plotter-5.webp
:class: gf-shot
:alt: Figure drawn by example 5
```

```{code-block} python
:class: gf-in

import numpy as np

second = client.stream(scenes[1], bbox=area, destination="data", bands=["red", "nir"])[0]
red_2, nir_2 = second.output_paths
client.indices.ndvi(red=red_2, nir=nir_2, output="ndvi_2.tif")
with rasterio.open("ndvi_2.tif") as src:
    ndvi_2 = src.read(1)

Plotter(figsize=(12, 5)).plot_comparison(
    {"24 May": ndvi, "28 June": ndvi_2, "Change": ndvi_2 - ndvi},
    per_panel_cmap={"Change": "RdBu"},
    per_panel_range={"Change": (-0.5, 0.5)},
);
```

```{image} /_static/img/examples/plotter-6.webp
:class: gf-shot
:alt: Figure drawn by example 6
```

```{code-block} python
:class: gf-in

classes = np.digitize(ndvi, [0.2, 0.5])

plot.plot_classification(
    classes,
    class_labels={0: "Little or none", 1: "Some", 2: "Dense"},
    class_colors={0: "#b0b7bf", 1: "#f1c40f", 2: "#27ae60"},
    title="Vegetation",
);
```

```{image} /_static/img/examples/plotter-7.webp
:class: gf-shot
:alt: Figure drawn by example 7
```

`plot_raster()` and `plot_rgb()` accept in-memory numpy arrays
directly — no round-trip through disk needed.

## Other plot types

| Method | Use |
|---|---|
| `plot_raster()` | Single raster, any colormap |
| `plot_rgb()` | 3-band composite |
| `plot_multi_panel_comparison()` | N-panel grid comparison |
| `plot_timeseries()` | Line plot over dates — pairs directly with `TimeSeriesAnalyzer.zone_series()` |
| `plot_histogram()` | Value distribution |
| `plot_terrain_summary()` | 2x2 terrain analysis figure (hillshade, elevation, slope, difference maps) — see below |
| `plot_3d_terrain()` | Fast, static hillshade-draped 3D surface, no extra dependency |
| `plot_3d_terrain_interactive()` | Real interactive mesh (PyVista), rotate/zoom/pan in-browser |

## Terrain summary — a purpose-built 2x2 figure

```{code-block} python
:class: gf-in

# Free 30 m elevation data of the hills around Mount Afadjato, Ghana
client.dem.get((0.50, 7.05, 0.66, 7.25), "dem.tif", height="orthometric")

plot.plot_terrain_summary(
    dem="dem.tif",                # hillshade and slope are made from it
    primary_source="Copernicus",
    steep_threshold=30.0,
);
```

```{image} /_static/img/examples/plotter-8.webp
:class: gf-shot
:alt: Figure drawn by example 8
```

Lays out a purpose-built figure:

```
[ Hillshade      | Elevation      ]
[ Slope          | Difference     ]
```

Pass `hillshade`/`slope` directly if you've already computed them via
[Terrain Analysis (DEM / DSM / DTM)](../processing/optical/terrain.md)'s `terrain_derivatives()`; omit either and
this method generates it from the DEM itself. `diffs` accepts one or
more `{label: raster}` pairs — e.g. comparing two different DEM
sources over the same AOI — rendered with a diverging colormap
(`vmin_diff`/`vmax_diff`, default ±20). `summit_points` overlays
labeled markers at `(lon, lat)` coordinates. `steep_threshold`
(degrees) controls the "% steep terrain" statistic shown alongside the
slope panel.

## 3D terrain

```{code-block} python
:class: gf-in

# Fast, static, no extra dependency
plot.plot_3d_terrain("dem.tif", title="Afadjato hills");
```

```{image} /_static/img/examples/plotter-9.webp
:class: gf-shot
:alt: Figure drawn by example 9
```

The interactive version (PyVista) is a web page you can turn and zoom:

```python
plot.plot_3d_terrain_interactive(
    "dem.tif", drape="twi.tif", drape_colormap="YlGnBu",
    output="terrain_interactive.html",
)
```

`plot_3d_terrain_interactive()` needs `pip install "pyvista[jupyter]"`
— the `[jupyter]` extra specifically for HTML export.

:::{note}

Both are hardened against a failure mode: a near-uniform
elevation field (e.g. an AOI that barely overlaps terrain)
previously rendered as a flat, confusingly "empty" plot with no
explanation. Now raises a clear warning identifying the actual cause.
:::