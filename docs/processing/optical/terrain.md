# Terrain Analysis (DEM / DSM / DTM)

Hydrological and terrain-shape analysis on any DEM — each method
individually verified against a known analytical or physically
realistic case, not just run once and eyeballed. All six methods live
on `client.preprocess` (the same `Preprocessor` class as
[Preprocessing Engine](preprocessing.md), just documented separately since
terrain analysis is a coherent topic of its own).

```{code-block} python
:class: gf-in

from pygeofetch import PyGeoFetch
from pygeofetch.viz import Plotter

client = PyGeoFetch(log_level="WARNING")
pp = client.preprocess
plot = Plotter(figsize=(7, 6))

# Free 30 m elevation data of the hills around Mount Afadjato, Ghana
client.dem.get((0.50, 7.05, 0.66, 7.25), "dem_latlon.tif", height="orthometric")
pp.reproject("dem_latlon.tif", crs="EPSG:32631", output="dem.tif", resolution=30)
plot.plot_raster("dem.tif", title="Elevation (m)", colormap="terrain");
```

```{image} /_static/img/examples/terrain-1.webp
:class: gf-shot
:alt: Figure drawn by example 1
```

## Overview

A digital elevation model contains more information than height. Terrain analysis extracts the shape of the land from it: how steep each cell is, which way it faces, whether it curves inward or outward, where water would collect and where streams would form. These derived layers are the basis of flood-susceptibility screening, landslide and erosion studies, site selection and the illumination corrections used in optical processing.

The methods share a pattern. Provide a DEM, optionally clip it to your area, and each function returns a raster of the derived quantity that you can view, threshold or combine with other layers. Slope, aspect and hillshade describe the surface, the wetness index and curvature describe how water is likely to behave on it, and depression and drainage extraction identify enclosed basins and channels.

## `terrain_derivatives()` — slope, aspect, hillshade

```{code-block} python
:class: gf-in

terrain = pp.terrain_derivatives("dem.tif", azimuth=315.0, altitude=45.0, output_dir="terrain")
terrain.metadata
```

```{code-block} text
:class: gf-out

{'slope_path': 'terrain/dem_slope.tif', 'aspect_path': 'terrain/dem_aspect.tif', 'hillshade_path': 'terrain/dem_hillshade.tif', 'mean_slope_deg': 8.67054557800293, 'max_slope_deg': 68.4671630859375, 'steep_pct': 3.3447535074266455, 'pixel_size_m': 30.0}
```

```{code-block} python
:class: gf-in

from pathlib import Path

shade, slope = next(Path("terrain").glob("*hillshade*")), next(Path("terrain").glob("*slope*"))
plot.plot_raster(shade, title="Hillshade", colormap="gray");
```

```{image} /_static/img/examples/terrain-3.webp
:class: gf-shot
:alt: Figure drawn by example 3
```

```{code-block} python
:class: gf-in

plot.plot_raster(slope, title="Slope (degrees)", colormap="YlOrRd");
```

```{image} /_static/img/examples/terrain-4.webp
:class: gf-shot
:alt: Figure drawn by example 4
```

Standard Horn-method gradient-based terrain analysis, computing all
three outputs from one DEM read. Correctly handles **geographic
(lat/lon) DEMs** by converting pixel size from degrees to metres at
the raster's actual latitude before computing slope — a common,
easy-to-miss source of wrong slope values when a DEM's pixel size in
degrees is used directly instead. `azimuth`/`altitude` control the
simulated sun position for hillshade (defaults: 315° = NW, 45°
altitude — the standard cartographic convention).

## `topographic_wetness_index()` — flood susceptibility

```{code-block} python
:class: gf-in

twi = pp.topographic_wetness_index("dem.tif", output="twi.tif")
plot.plot_raster("twi.tif", title="Wetness index: blue is wetter", colormap="YlGnBu");
```

```{image} /_static/img/examples/terrain-5.webp
:class: gf-shot
:alt: Figure drawn by example 5
```

`TWI = ln(specific catchment area / tan(slope))` — a standard, real
hydrological index (Beven & Kirkby, 1979) used in flood
susceptibility and soil moisture mapping, not an approximate
substitute. High TWI marks flat, low-lying areas with a large upslope
contributing area — exactly where surface water accumulates and
standing floodwater is most likely to persist. Low TWI marks steep or
ridge terrain where water drains away quickly.

Uses a D8 flow-direction and flow-accumulation algorithm
(O'Callaghan & Mark, 1984) — the same method GRASS GIS's
`r.watershed`, ArcGIS's Flow Accumulation, and TauDEM use — computed
directly rather than depending on an external hydrology library.

## `curvature()` — convergence vs. divergence

```{code-block} python
:class: gf-in

curv = pp.curvature("dem.tif", output="curvature.tif")
plot.plot_raster("curvature.tif", title="Curvature", colormap="RdBu", vmin=-0.01, vmax=0.01);
```

```{image} /_static/img/examples/terrain-6.webp
:class: gf-shot
:alt: Figure drawn by example 6
```

General (Laplacian) surface curvature: `∇²z = d²z/dx² + d²z/dy²`.
Positive values mark concave (bowl-shaped) terrain, where water
converges and tends to collect; negative values mark convex
(dome/ridge-shaped) terrain, where water diverges and drains away.

:::{note}

This is the simplified general/mean curvature, not the full
profile/plan curvature decomposition (Zevenbergen & Thorne, 1987) —
sufficient to identify convergence/divergence zones, but not a
substitute for that finer decomposition if your analysis specifically
needs profile vs. plan curvature separated.
:::
## `terrain_ruggedness_index()` — micro-topographic complexity

```{code-block} python
:class: gf-in

tri = pp.terrain_ruggedness_index("dem.tif", output="tri.tif")
plot.plot_raster("tri.tif", title="Ruggedness (m)", colormap="magma");
```

```{image} /_static/img/examples/terrain-7.webp
:class: gf-shot
:alt: Figure drawn by example 7
```

Riley et al. (1999)'s TRI: the root-sum-of-squares elevation
difference between each cell and its 8 neighbours. High TRI marks
complex, heterogeneous micro-topography; low TRI marks smooth, uniform
terrain.

## `identify_depressions()` — physically enclosed basins

```python
# Needs scikit-image: pip install scikit-image
holes = pp.identify_depressions("dem.tif", min_depth_m=0.1, output="depressions.tif")
```

Identifies enclosed depressions (local basins with no downhill outlet)
via morphological reconstruction (fill-then-diff) — locations
where standing water physically has nowhere to drain to, distinct from
TWI's flow-convergence zones (which still have an outlet, just a
large contributing area). `min_depth_m` filters out sub-metre
noise/artifacts rather than flagging every tiny numerical dip; output
is depression depth in metres, `0` where there's no depression.

## `extract_drainage_network()` — stream channels

```{code-block} python
:class: gf-in

streams = pp.extract_drainage_network("dem.tif", output="streams.tif")
streams.success
```

```{code-block} text
:class: gf-out

True
```

The elevation model is used as it is: small pits in it can break a channel into pieces.

Extracts a drainage/stream network by thresholding D8 flow
accumulation (the same algorithm `topographic_wetness_index()` uses)
— cells where enough upslope area drains through them to represent a
channel, not diffuse overland flow. `accumulation_threshold` is
the minimum number of upslope cells required to be classified as a
channel; when left as `None` (default), it uses the 99th percentile
of flow accumulation across the AOI — an automatic threshold that
adapts to the DEM's actual resolution and catchment size rather than
a fixed, arbitrary cutoff.

## Verification basis

| Method | Basis | Verified against |
|---|---|---|
| `terrain_derivatives()` | Horn-method gradient | Known cone geometry — recovered slope exact |
| `topographic_wetness_index()` | Beven & Kirkby 1979, D8 flow accumulation | Sloped-plane flow accumulation exact; V-valley floor correctly ranked wetter than steep sides |
| `curvature()` | Laplacian (∇²z) | Known paraboloid bowl — constant analytical curvature recovered |
| `terrain_ruggedness_index()` | Riley et al. 1999 | Flat surface → exact 0; checkerboard → large, correct value |
| `identify_depressions()` | Morphological reconstruction (fill-then-diff) | Known synthetic 20m basin — exact depth recovered |
| `extract_drainage_network()` | D8 flow accumulation, thresholded | V-valley test — channel correctly concentrated at the true valley floor |

:::{warning}

Open elevation products (SRTM, Copernicus DEM) are surface models, not
clean bare-earth DTMs — over forested or vegetated terrain, some
canopy height is baked into the "ground" elevation. A Canopy
Height Model needs a bare-earth DTM, typically from LiDAR, which
isn't available through pygeofetch's current open-data providers. This
isn't worked around by fabricating a DTM that doesn't exist — it's an
stated limitation.
:::