# Case studies

These case studies show how pygeofetch is used on real questions, from the first search to a map you can interpret. Each one lists what was done, what the result shows, and what it does not show. Figures are marked **Real** when they come from an analysis run on real satellite data, or **Synthetic** when they were generated from simulated scenes to illustrate a function.

:::{important}
The search and download calls in the code samples were not executed against live providers while this documentation was written. Check provider names, collection identifiers and credentials against your own account before relying on them. The processing steps were verified on the figures' underlying data or on synthetic scenes, as stated in each section.
:::

## Storm Daniel flood, Thessaly (Greece, September 2023)

**The question.** Which parts of the eastern Thessaly plain were under water after Storm Daniel? Clouds hide the ground from optical satellites after a storm, so the map is made from Sentinel-1 radar alone.

**What pygeofetch did.** It found 56 Sentinel-1 images and downloaded two slices for each of five dates from the Alaska Satellite Facility. Each image was calibrated, terrain corrected, joined with the other slice of its date and speckle filtered. Flood is ground that became at least 3 dB darker in VV and fell below an automatic water threshold. Steep slopes, layover and shadow, permanent water, built-up land and sea were masked out.

:::{figure} /_static/img/thessaly_before_after.jpg
:alt: Sentinel-1 backscatter over Thessaly before and after Storm Daniel, and a colour composite of both dates with new water in red

<span class="gf-tag real">Real</span> Top: Sentinel-1 VV backscatter before (26 August) and after (7 September 2023) the storm; calm water looks dark. Bottom: both dates together. Red is new water, black is water on both dates, and the yellow line is the Pineios river.
:::

**What it found.**

- **386.7 km²** of flood water on 7 September 2023, in a study area of 4,771 km². Another 1,315 km², almost all of it steep hills, could not be observed.
- Flood water on later dates: 144 km² (19 September), 173 km² (1 October, after Storm Elias) and 124 km² (13 October).
- Against the Copernicus Emergency Management Service map (EMSR692): precision **0.93**, recall **0.47**, F1 0.62 and overall accuracy 0.79.

**What it shows, and what it does not.** Nearly everything mapped as flood is flood in the Copernicus map too, but about half of the Copernicus flood is missed. That map is from 10 September, three days later, and flooded crops and towns can look brighter rather than darker to the radar, so a darkening rule cannot find them. The area also depends on the threshold: common methods give 322 to 415 km². One image on 7 September may miss the flood peak.

The notebook, with every output, is on GitHub: [storm-daniel-thessaly-flood](https://github.com/EOCoreINT/storm-daniel-thessaly-flood).

*Source: the numbers above are from the project's own run, saved in the repository's `results.json`.*

## Portuguese Bend landslide: Sentinel-1 and NISAR (Palos Verdes, 2026)

**The question.** How fast is the Portuguese Bend landslide complex in Rancho Palos Verdes, California, moving, and which radar can follow it? The complex reactivated after the wet winters of 2022 to 2024; in May 2026 the city reported about 1.2 inches per week (roughly 1.6 m per year) for Portuguese Bend. That is beyond what a 12-day Sentinel-1 pair can show without ambiguity (about 0.42 m per year along the line of sight) but within the 12-day limit of NISAR's L-band (about 1.8 m per year), and the slide moves mostly south, which near-polar orbits see poorly. So the case needs both sensors and both passes.

:::{figure} /_static/img/palos_rate_map.png
:alt: NISAR ascending line-of-sight rate over the Portuguese Bend landslide complex, with the moving area outlined and the city's GPS points

<span class="gf-tag real">Real</span> NISAR ascending line-of-sight rate, 16 June to 19 November 2026, relative to a stable ridge (▲). Red is motion away from the satellite. The black outline is the moving area found in the data; the dots are the city's GPS points.
:::

**What pygeofetch did.** It found 63 NISAR GUNW products at ASF in under a second and 83 Sentinel-1 SLC products at the Copernicus Data Space in 2.4 seconds, used the 31 Sentinel-1 archives already on the drive in place, kept one track per pass and one product per date, and fetched precise orbits and the Copernicus 30 m DEM. It formed the Sentinel-1 interferograms of both passes in batches with streaming clean-up, put all four geometries (Sentinel-1 and NISAR, ascending and descending) on one map grid, and built a line-of-sight time series from NISAR's own unwrapped phase. Re-running finds every finished pair and file and forms or downloads only what is missing.

:::{figure} /_static/img/palos_phase_coherence.jpg
:alt: Top row, one interferogram for each of Sentinel-1 ascending, Sentinel-1 descending, NISAR ascending and NISAR descending; bottom row, the mean coherence of each

<span class="gf-tag real">Real</span> Top: one interferogram per geometry from the same weeks; one colour cycle is 2.8 cm of line-of-sight motion for Sentinel-1 and 12.1 cm for NISAR. Bottom: mean coherence over all pairs of each geometry; brighter means a steadier signal. The outline is the moving area. Inside it NISAR shows a clean patch, while the Sentinel-1 phase is broken up. In the Sentinel-1 ascending pair shown, the phase is also noise across the whole southern part of the scene, not only on the slide.
:::

**What it found.**

- One moving area of **2.44 km²** between Abalone Cove and Portuguese Bend, found from the data: cells whose total displacement exceeds four times the scatter of stable ground.
- Along NISAR's ascending line of sight (looking west), the moving area recedes at about **0.46 m per year**, its fastest 5% at about **1.08 m per year**: up to 48 cm in five months, with about 1 cm of scatter on stable ground.
- Checked against the GPS points of the City of Rancho Palos Verdes, projected into each line of sight. With vertical motion included (72 points), the correlation is **0.92** (ascending) and **0.90** (descending). With horizontal motion only (101 points), it is 0.92 and 0.79.

:::{figure} /_static/img/palos_displacement.png
:alt: NISAR ascending displacement over time for the moving area, its fastest 5 percent, and the stable reference

<span class="gf-tag real">Real</span> NISAR ascending, June to November 2026: the typical moving cell, the fastest 5%, and the stable reference. The grey band is ±2σ of the scatter on stable ground, so anything outside it is motion, not noise.
:::

:::{figure} /_static/img/palos_gps_vertical.png
:alt: NISAR line-of-sight rate against the GPS prediction including vertical motion, for 72 points, ascending and descending

<span class="gf-tag real">Real</span> NISAR against GPS with vertical motion included, for the 72 points that have it: ascending (left) and descending (right). On the dashed line they agree exactly. Colours show each point's horizontal speed.
:::

**What it shows, and what it does not.** The rates are line-of-sight rates relative to one stable point: they are part of the slide's motion, not its full downhill speed. Troposphere is removed only on request (from the products' own screen), tides are not, and NISAR products before 21 October 2026 are provisional. The main notebook reads only horizontal motion from the city's workbook; a second notebook adds the vertical, which is available for 72 of the 101 points. With it, NISAR reads about 17% less than GPS at the fastest points in the ascending pass.

The full chain, stage by stage with code, figures and checks, is in the [Portuguese Bend worked example](../processing/sar-insar/insar-palos-verdes-tutorial.md). The notebook, with every output, is on GitHub: [palos-verdes-landslide-cs](https://github.com/appiahkubis14/palos-verdes-landslide-cs).

*Source: the counts, rates and checks above are from the project's own run; the notebook writes them to `results/case_palos_verdes_pygeofetch.json` and its reading of them to `results/case_palos_verdes_pygeofetch.md`.*

## Vegetation trend in the Obuasi Municipal District, Ghana (2018 to 2024)

**The question.** Is vegetation in the district recovering, holding steady or declining, and where? Obuasi sits in a gold-mining belt in the Ashanti Region, so land cover is changing for several reasons at once: mining, settlement, farming and regrowth.

**The approach.** USGS Landsat data was used to build one dry-season NDVI composite per year from 2018 to 2024. Comparing dry seasons removes most of the seasonal swing in greenness, so what remains is mostly the multi-year signal. For every pixel, a linear trend was estimated across the seven annual values, and its slope, in NDVI units per year, is the trend measure shown on the map. The slopes were then grouped into four classes: strong decline, moderate decline, stable and increasing.

:::{figure} /_static/img/obuasi_ndvi_trend.png
:alt: Map of per-pixel NDVI trend for Obuasi from 2018 to 2024, red for decline and blue for increase

<span class="gf-tag real">Real</span> NDVI trend per pixel, 2018 to 2024, from dry-season composites. Red shows declining greenness and blue shows increasing greenness, in NDVI units per year. White areas inside the district are masked pixels. Click the image to enlarge.
:::

The slope map is the most informative view because it keeps the magnitude of change. The strongest and most extensive decline sits along the western edge of the district, west of about 1.70 degrees west, while the centre is close to zero. The very dark blue blocks are not vegetation gain: they are water bodies, where NDVI is low and unstable from year to year, and they should be ignored when reading the map.

:::{figure} /_static/img/obuasi_trend_classes.png
:alt: Classified map of vegetation trend with four classes: strong decline, moderate decline, stable and increasing

<span class="gf-tag real">Real</span> The same trend classified into four classes. About 32 percent of the district shows decline (9.2 percent strong, 22.8 percent moderate), 57.5 percent is stable, and 10.5 percent is increasing. Percentages exclude masked pixels.
:::

**How to reproduce the workflow.** The search, download and index steps use pygeofetch. The code below is an illustrative sketch of that workflow, not the original script: the scene selection is left to you, and the trend is a simple least-squares fit that you can replace with a robust method.

```python
from datetime import date

import numpy as np
import rasterio
from pygeofetch import PyGeoFetch
from pygeofetch.models import SearchQuery

client = PyGeoFetch()
client.add_credentials("usgs", username="USER", api_key="M2M_APPLICATION_TOKEN")

bbox = (-1.76, 6.15, -1.63, 6.24)       # min_lon, min_lat, max_lon, max_lat
years = list(range(2018, 2025))

# 1. For each year, search the dry season (January and February in this sketch) and
#    download the red and near-infrared bands of the best scene.
for year in years:
    query = SearchQuery(bbox=bbox, start_date=date(year, 1, 1), end_date=date(year, 2, 28),
                        cloud_cover_max=20, max_results=20)
    scenes = client.search(query, providers=["usgs"])
    # ... choose a scene, call client.download(...), then compute NDVI per year:
    # client.indices.ndvi(red=red_path, nir=nir_path, output=f"ndvi_{year}.tif")

# 2. Stack the yearly NDVI rasters and fit a per-pixel least-squares trend.
stack = np.stack([rasterio.open(f"ndvi_{y}.tif").read(1) for y in years]).astype("float32")
stack[stack == -9999.0] = np.nan                       # pygeofetch's nodata value
x = np.array(years, dtype="float32") - np.mean(years)
valid = np.isfinite(stack).all(axis=0)                 # require every year
mean = np.where(valid, np.nanmean(stack, axis=0), np.nan)
slope = ((stack - mean) * x[:, None, None]).sum(axis=0) / (x ** 2).sum()
slope[~valid] = np.nan                                 # NDVI per year
```

**What to take from it, and what not to.** A trend map tells you where vegetation greenness changed, not why. A decline can be clearing for mining or farming, a change in crop type, drought stress or a change in the composite dates, and only field knowledge or higher-resolution imagery can separate them. Treat the classes as a screening layer that shows where to look next.

*Source: the Obuasi trend maps and the percentages above are taken from the project's own analysis, as published in the repository README.*

## Bu'ertai Mine, China: when conventional InSAR fails

**The question.** Can interferometry measure subsidence over an active coal mine? The Bu'ertai Mine in the Shendong Coalfield is a published case where underground extraction causes large displacement that is concentrated in a small area.

**What happened.** The case study ran the full chain on real Sentinel-1 data: same-track scene selection, a preflight check on burst synchronisation and baselines, interferogram generation, and an SBAS network. Several interferometric pairs returned zero reliable coverage, and the final network covered only about 0.1 percent of the area of interest. The reason is physical. One interferometric fringe represents about 28 mm of line-of-sight motion at Sentinel-1's wavelength, and phase can only be unwrapped reliably if it changes by less than half a fringe, about 14 mm, between adjacent pixels. Where the surface moves more than that within one revisit, the phase cannot be unwrapped.

:::{figure} /_static/img/buertai_coherence.png
:alt: Coherence image between two Sentinel-1 acquisitions over Bu'ertai, mostly low values with a few brighter patches

<span class="gf-tag real">Real</span> Interferometric coherence between Sentinel-1 acquisitions on 2023-04-22 and 2023-06-21. Most of the scene has coherence between about 0.2 and 0.4, which is too low for a reliable phase measurement. The few brighter patches are stable surfaces such as built-up areas and bare ground.
:::

This is the value of reporting the failure instead of hiding it. pygeofetch's [optical offset tracking](../processing/sar-insar/optical-offset-tracking.md) measures displacement from pairs of optical images, where large movements remain measurable, and the [InSAR and optical fusion](../processing/multisensor.md) pipeline uses each source where it is reliable. The [Portuguese Bend landslide](#portuguese-bend-landslide-sentinel-1-and-nisar-palos-verdes-2026) above shows a way through for fast slopes: where a 12-day C-band pair cannot keep up, NISAR's L-band can.

## Demonstration: indices and radar flood mapping on synthetic scenes

The two figures below were produced by `tools/gen_figures.py` from simulated scenes, using pygeofetch's own `client.indices` and `client.sar` code. They show what each function takes in and returns. They are not measurements of any real place.

:::{figure} /_static/img/demo_indices.png
:alt: False-colour synthetic scene with NDVI and NDWI maps showing forest, fields, a river and a built-up block

<span class="gf-tag synthetic">Synthetic</span> A simulated landscape with forest, fields, a river and a built-up block. NDVI separates vegetation from water and buildings, and NDWI highlights the river.
:::

:::{figure} /_static/img/demo_sar.png
:alt: Raw SAR backscatter with speckle, the same scene after a Lee filter, and a flood mask at minus 15 decibels

<span class="gf-tag synthetic">Synthetic</span> A simulated four-look radar scene with two flooded areas. The Lee filter suppresses speckle while keeping edges, and a threshold at -15 dB then maps the water.
:::

The speckle in real radar images is the reason a filter comes before any threshold: on the raw image a single threshold would label many scattered pixels, while after filtering the flooded areas stand out as solid regions.

## Monitoring artisanal mining expansion

**Goal.** Detect new bare ground and disturbed vegetation around a concession over time.

1. **Find scenes.** Search Sentinel-2 L2A with low cloud cover over a fixed AOI, for each season. See [Searching](../data-access/search.md).
2. **Get only the AOI.** Use [`stream()`](../data-access/streaming.md) with a Planetary Computer or Element84 source so you do not download full tiles.
3. **Correct the offset.** For Sentinel-2 L2A at baseline 04.00 or later, set `optical_offset=-1000` and `optical_scale=10000` where the pipeline asks for it. See [Multi-sensor pipelines](../processing/multisensor.md).
4. **Compute indices.** NDVI for vegetation loss and a bare-soil index for exposed ground. See [Spectral indices](../processing/optical/spectral-indices.md).
5. **Add radar.** Use the NDVI plus SAR coherence pipeline to separate cloud-affected gaps from real disturbance, since coherence is unaffected by cloud.
6. **Map and report.** Use [Visualization](../visualization/plotter.md) to produce maps and change summaries.

Mining detection from spectral change is an indicator, not evidence of activity. Field validation is needed before drawing conclusions about specific locations.

## Mineral exploration screening

**Goal.** Highlight alteration zones for follow-up fieldwork. Download Sentinel-2 or Landsat scenes for the licence area ([Landsat](../processing/optical/landsat.md)), compute the geology indices (iron oxide, clay, ferrous minerals and similar) from [Spectral indices](../processing/optical/spectral-indices.md), classify with [Classification](../processing/optical/classification.md) using training areas from known occurrences, and add terrain context with [Terrain](../processing/optical/terrain.md). Spectral indices screen; they do not identify mineralogy. Treat the result as a ranking of places to visit.

## Drought and vegetation time series

**Goal.** Track seasonal vegetation condition over several years for a district. Define the AOI and a monthly date loop, search and stream or download one low-cloud scene per month, compute NDVI per scene and stack with [Time series](../processing/optical/timeseries.md), and compare each month with its multi-year mean to find anomalies. A [YAML pipeline](pipelines.md) can run the acquisition on a schedule so new scenes arrive automatically.

## Flood extent after a storm

**Goal.** Map flooding quickly, including under cloud. Search Sentinel-1 GRD before and after the event ([SAR](../processing/sar-insar/sar.md)), run the flood-mapping SAR pipeline for a radar-only extent, and, if cloud-free optical data exists, use the SAR plus optical flood pipeline to refine it ([Multi-sensor pipelines](../processing/multisensor.md)). Export the flood mask and compute the affected area. The [command-line walkthrough](s1-flood-cli.md) runs every step from search to exposure.

## Ground deformation with InSAR

**Goal.** Measure subsidence or slope movement. Follow the [Portuguese Bend worked example](../processing/sar-insar/insar-palos-verdes-tutorial.md), the full chain from search to a GPS-checked time series, then see [InSAR](../processing/sar-insar/insar.md) for SBAS and the preflight checks. Copernicus delivers SLC as zip archives, so [streaming](../data-access/streaming.md) does not apply and you must download full products.
