# Case studies

These case studies show how pygeofetch is used on real questions, from the first search to a map you can interpret. Each one lists what was done, what the result shows, and what it does not show. Figures are marked **Real** when they come from an analysis run on real satellite data, or **Synthetic** when they were generated from simulated scenes to illustrate a function.

:::{important}
The search and download calls in the code samples were not executed against live providers while this documentation was written. Check provider names, collection identifiers and credentials against your own account before relying on them. The processing steps were verified on the figures' underlying data or on synthetic scenes, as stated in each section.
:::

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

## Mexico City subsidence with InSAR (Iztapalapa, 2016 to 2017)

**The question.** Can a pure-Python interferometry chain recover the sign and rough size of land subsidence in a place where it is well documented? Iztapalapa, on the old lake bed of Mexico City, is one of the areas where the ground sinks fastest, and published work reports a peak near -39 cm per year from several years of Sentinel-1 data. The project tested pygeofetch on the same area with far less data: Sentinel-1 track 147, descending, from July 2016 to September 2017.

**What the chain did.** It searched for same-geometry scenes, screened them with a preflight gate before downloading, formed 78 interferograms, unwrapped them, and combined the reliable ones with the small-baseline method. After reliability filtering, 58 dates split into 17 connected groups, and the largest group of 10 dates gave vertical velocities between about -35.5 and -2.9 cm per year (2nd to 98th percentile).

:::{figure} /_static/img/mexico_sbas_results.jpg
:alt: SBAS results for Mexico City: velocity at reliable pixels, uncertainty, reliable-pixel mask and displacement time series

<span class="gf-tag real">Real</span> SBAS output for the Mexico City run. Only the pixels in the reliable-pixel mask (bottom left, white) carry a velocity (top left). The full set of figures, from scene footprints to wrapped and unwrapped phase, is in the [worked example](../processing/sar-insar/insar-mexico-city-tutorial.md#results-of-the-reference-run).
:::

**What it shows, and what it does not.** The sign and rough magnitude are consistent with the published result, which is what the project set out to test. But only about 0.2 percent of pixels were usable, the network was fragile, and the result has not been validated, so it is a demonstration of the workflow and not a measurement to rely on. Compare this with Bu'ertai above: there the same chain reported that it could not recover the signal at all, and that honest failure is as useful as a success.

## Bu'ertai Mine, China: when conventional InSAR fails

**The question.** Can interferometry measure subsidence over an active coal mine? The Bu'ertai Mine in the Shendong Coalfield is a published case where underground extraction causes large displacement that is concentrated in a small area.

**What happened.** The case study ran the full chain on real Sentinel-1 data: same-track scene selection, a preflight check on burst synchronisation and baselines, interferogram generation, and an SBAS network. Several interferometric pairs returned zero reliable coverage, and the final network covered only about 0.1 percent of the area of interest. The reason is physical. One interferometric fringe represents about 28 mm of line-of-sight motion at Sentinel-1's wavelength, and phase can only be unwrapped reliably if it changes by less than half a fringe, about 14 mm, between adjacent pixels. Where the surface moves more than that within one revisit, the phase cannot be unwrapped.

:::{figure} /_static/img/buertai_coherence.png
:alt: Coherence image between two Sentinel-1 acquisitions over Bu'ertai, mostly low values with a few brighter patches

<span class="gf-tag real">Real</span> Interferometric coherence between Sentinel-1 acquisitions on 2023-04-22 and 2023-06-21. Most of the scene has coherence between about 0.2 and 0.4, which is too low for a reliable phase measurement. The few brighter patches are stable surfaces such as built-up areas and bare ground.
:::

This is the value of reporting the failure instead of hiding it. pygeofetch's [optical offset tracking](../processing/sar-insar/optical-offset-tracking.md) measures displacement from pairs of optical images, where large movements remain measurable, and the [InSAR and optical fusion](../processing/multisensor.md) pipeline uses each source where it is reliable. The [Mexico City worked example](../processing/sar-insar/insar-mexico-city-tutorial.md) above shows the opposite case, a smooth subsidence bowl that InSAR handles well.

## Portuguese Bend landslide: Sentinel-1 and NISAR (Palos Verdes, 2026)

**The question.** Can one tool assemble a two-sensor, four-geometry radar data set over a fast landslide, from search to interferograms, and resume it without repeating work? The Portuguese Bend complex in Rancho Palos Verdes, California, reactivated after the wet winters of 2022 to 2024; in May 2026 the city reported about 1.2 inches per week (roughly 1.6 m per year) for Portuguese Bend. That is beyond what a 12-day Sentinel-1 pair can show without ambiguity (about 0.42 m per year along the line of sight) but within the 12-day limit of NISAR's L-band (about 1.8 m per year), and the slide moves mostly south, which near-polar orbits see poorly. So the case needs both sensors and both passes.

**What pygeofetch did.** For 17 June to 10 November 2026 it found 57 NISAR GUNW products at ASF in 3.4 seconds and 83 Sentinel-1 SLC products at the Copernicus Data Space in 2.6 seconds. Scenes already on the drive were used in place, and per pass one track and one product per date covering the area were kept ([campaign tools](../processing/sar-insar/insar.md#campaign-tools-archives-on-a-drive-pairs-batches-and-quick-looks)). Precise orbits were found for 21 of 23 dates per pass; the two newest dates had none yet and were left out rather than processed with a weaker orbit. Same-satellite pairs were formed in batches with streaming clean-up: 34 ascending pairs over 21 dates, and the descending pairs in the same way. One NISAR file failed validation and was downloaded again. Re-running the notebook finds every finished pair and file and forms or downloads only what is missing.

**The four views.** All four geometries, Sentinel-1 ascending and descending (C-band) and NISAR ascending and descending (L-band), are put on one 60 m map grid: Sentinel-1 pixels with their own range-Doppler geometry and the DEM, NISAR pixels with their UTM coordinates. The notebook shows one 12-day interferogram per geometry from the same weeks, the mean coherence, and the coherence on the slide and on stable ground pair by pair, which shows why L-band can follow the slide and C-band cannot.

**The time series.** From NISAR's own unwrapped phase (part of every GUNW product), one version per pair, referenced to a stable ridge and kept within the reference's connected component, the notebook sums the longest unbroken chain of 12-day pairs into a line-of-sight time series with pygeofetch's SBAS solver. It checks that the unwrapped and wrapped layers agree, that both passes show the slide moving in the direction a slope sliding downhill must (the products do not document their sign), and how much stable ground scatters. Sentinel-1 is not used for displacement: the slide moves faster than a 12-day C-band pair can resolve.

**What it shows, and what it does not.** The data assembly and the four views show where the slide is and which sensor can follow it. The rates are line-of-sight rates relative to one stable point: they are not the slide's full downhill speed, troposphere and tides are not removed, and NISAR products before 21 October 2026 are provisional.

*Source: the counts above are from the project's own run; the notebook writes its counts, rates and checks to `results/case_palos_verdes_pygeofetch.json` and its reading of them to `results/case_palos_verdes_pygeofetch.md`.*

% Figure to add after running the notebook (copy figures/fig_palosverdes.png to _static/img/):
% :::{figure} /_static/img/fig_palosverdes.png
% :alt: Four 12-day interferograms over Portuguese Bend (Sentinel-1 ascending and descending, NISAR ascending and descending) and their mean coherence
%
% <span class="gf-tag real">Real</span> Top: the most coherent 12-day interferogram of each geometry; one colour cycle is 2.8 cm of line-of-sight motion for Sentinel-1 and 12 cm for NISAR. Bottom: mean coherence. The sea is left blank.
% :::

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

**Goal.** Map flooding quickly, including under cloud. Search Sentinel-1 GRD before and after the event ([SAR](../processing/sar-insar/sar.md)), run the flood-mapping SAR pipeline for a radar-only extent, and, if cloud-free optical data exists, use the SAR plus optical flood pipeline to refine it ([Multi-sensor pipelines](../processing/multisensor.md)). Export the flood mask and compute the affected area.

## Ground deformation with InSAR

**Goal.** Measure subsidence or slope movement. Follow the worked example in the [InSAR Mexico City tutorial](../processing/sar-insar/insar-mexico-city-tutorial.md), then see [InSAR](../processing/sar-insar/insar.md) for SBAS and the preflight checks. Copernicus delivers SLC as zip archives, so [streaming](../data-access/streaming.md) does not apply and you must download full products.
