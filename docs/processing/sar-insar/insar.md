# InSAR Processing

```bash
pip install "pygeofetch[insar]"
```

:::{tip}

Looking for a complete, cell-by-cell worked example on real data rather than
an API reference? See
[Complete Worked Example: Portuguese Bend Landslide](insar-palos-verdes-tutorial.md) — the full chain from search to a
GPS-validated displacement time series: Sentinel-1 and NISAR, both passes, on a landslide moving more
than a metre a year.
:::

:::{seealso}
Need to combine InSAR with optical data specifically? See
[Optical Pixel Offset Tracking](optical-offset-tracking.md)'s fusion
section, or the formalized, reusable
[InSAR + Optical Displacement Fusion pipeline](../multisensor.md#1-insar--optical-displacement-fusion).
:::
:::{note}

**Re-verified against a fresh source upload after this page and the
tutorial were originally written**: the InSAR module had substantial
internal changes since then (900+ diff lines in `interferogram.py`
alone; large diffs across nearly every file in `pygeofetch/insar/`).
Directly re-checked the signatures of every function/class this
page and the tutorial document —
`search_and_select_consistent_stack`, `PreflightGate`,
`select_burst_synchronized_dates`, `SLCExtractor.extract_consistent_stack`,
`InterferogramGenerator.process_pair`, `PhaseUnwrapper.unwrap_pair`,
`build_sbas_network`, `select_reliable_reference_pixel`,
`bridge_unwrap_regions`, `SBASTimeSeries.invert`,
`RiskMapper.compute_risk` — against the fresh source. All matched
exactly; the large diffs were internal refactoring/implementation
changes, not breaking changes to the public API documented here.
:::
Coregistration, interferogram formation, phase unwrapping, and SBAS
time series inversion, in pure Python. No SNAP or ISCE required for
the core pipeline.

## Overview

Interferometric SAR measures how far the ground has moved along the satellite's line of sight by comparing the phase of two radar images of the same place. A change of half a wavelength, about 2.8 cm for Sentinel-1, produces one full colour cycle (a fringe) in the interferogram, so the method can detect movements of millimetres to centimetres over wide areas, which is why it is used for subsidence, landslides, volcanoes and infrastructure monitoring.

The chain has several stages and pygeofetch implements them in Python. Scenes of the same track and burst geometry are selected and checked in a preflight step, the single-look complex images are extracted and co-registered, interferograms and coherence are formed, the phase is unwrapped, and atmospheric and orbital effects are reduced. For a series of dates, the small-baseline (SBAS) method combines many short-baseline interferograms into a displacement time series and a velocity map. The preflight checks matter in practice, because most failed InSAR runs come from scene combinations that were never suitable, and it is far cheaper to find that out before downloading large SLC files.

Interferometry only works where the surface stays coherent between acquisitions. Vegetated, wet or rapidly changing ground decorrelates and no processing can recover a signal from it, and surfaces that move more than a fraction of a wavelength between neighbouring pixels cannot be unwrapped. Always look at coherence first, as in the example below, and use the [optical offset tracking](optical-offset-tracking.md) tools where InSAR cannot work.

:::{figure} /_static/img/buertai_coherence.png
:alt: Coherence image over Bu'ertai showing mostly low coherence

<span class="gf-tag real">Real</span> Sentinel-1 coherence over the Bu'ertai coal mine area for 2023-04-22 to 2023-06-21. Most of the scene is between about 0.2 and 0.4, too low for reliable phase measurement, so conventional InSAR covers very little of the area. See the [case studies](../../workflows/case-studies.md).
:::

## The four-step chain

| Step | What it does |
|---|---|
| 1. SLC Extraction | Sub-swath extraction from `.SAFE` archives via embedded GCP matching |
| 2. Interferogram | Coregistration with ESD, formation, topographic phase removal |
| 3. Unwrapping | SNAPHU-based phase unwrapping via `snaphu-py` |
| 4. Time Series | SBAS inversion with reference-pixel normalization |

## End-to-end example

```python
from pygeofetch.insar import SLCExtractor, InterferogramGenerator, PhaseUnwrapper

extractor = SLCExtractor(polarisation="VV")
ref_tif, sec_tif = extractor.extract_pair(
    download_results[0], download_results[1],
    aoi=aoi, output_dir="./data",
)

gen = InterferogramGenerator()
result = gen.process_pair(ref_tif, sec_tif, dem="dem.tif")
print(f"Mean coherence: {result.coherence.mean():.3f}")

unwrapper = PhaseUnwrapper(cost_mode="defo")
unwrapped, conncomp = unwrapper.unwrap(result.interferogram, result.coherence)
```

## SLC extraction

Sentinel-1 IW SLC spans 3 sub-swaths per polarisation; your AOI
typically falls in just one, and which one varies per scene.
`SLCExtractor` reads each sub-swath's embedded GCPs via rasterio and
picks the one that overlaps your AOI.

Passing a `DownloadResult` object (rather than a raw path) is
preferred — `extract_pair()` reads `.output_path` directly, avoiding
filename/subfolder mismatch bugs.

To ask which sub-swath holds a point before extracting anything, use
`SLCExtractor.swath_containing(zip, lon, lat)` (or `covers(zip, lon, lat)`,
or `locate(zip, lon, lat)` for row and column in every sub-swath). They read only
the measurement TIFFs' ground control points and fit them locally around the
point. Choosing the sub-swath once, from the area's centre, and passing it to
`extract_scene(..., preferred_swath=...)` for every date keeps a whole stack on
one sub-swath.

## Interferogram generation

`InterferogramGenerator.process_pair()` handles GDAL's `complex_int16`
dtype — the actual format Sentinel-1 SLC TIFFs use, not just
`complex64`/`complex128`. Missing this silently discards phase data.

Topographic phase removal is R²-gated (> 0.5) so deformation
signal isn't mistaken for terrain phase.

`InterferogramResult.save(folder)` (and `process_pairs`) writes the pair
with a `result.json` that is written last, so its presence means the save
finished. `InterferogramResult.load(folder)` rebuilds the result. The pair's
range-Doppler geometry is stored in `geometry.pkl` and read back with a
restricted unpickler that accepts only the classes a pygeofetch geometry is
made of: a tampered file stops the load with `pickle.UnpicklingError` instead
of running code. Pass `trust_pickle=True` only for folders you wrote yourself.

`InterferogramResult.profile` describes the output grid. With
`looks_azimuth > 1` or `looks_range > 1`, its `transform`, `height` and
`width` are scaled to the multilooked arrays; the pre-look transform is
kept in `result.metadata["native_profile_transform"]`.

## Phase unwrapping

SNAPHU (Chen & Zebker 2001) via `snaphu-py` — the same algorithm ASF's
On-Demand InSAR and ISCE2/3 use in production.

## SBAS time series

Berardino et al. (2002) SBAS inversion, with optional MintPy delegation
for the full correction chain.

:::{warning}

**The reference pixel matters more than almost anything else here.**
Phase unwrapping only recovers phase relative to an arbitrary
per-interferogram offset. Combining unwrapped interferograms without a
common, stable reference pixel corrupts the entire result. In one
verification run, referencing inside a synthetic subsidence bowl gave
103 mm/yr RMSE against a 100 mm/yr true signal; a verified-stable
reference gave 8.84 mm/yr RMSE. Always pass an explicit,
independently-verified `reference_pixel`.
:::
## Advanced safeguards: custom DEMs, layover/shadow, and topographic residuals

`pygeofetch.insar.advanced_safeguards` adds three general-purpose
capabilities — general-purpose meaning exactly that: the physics here
applies identically to a volcanic edifice, mountainous landslide
terrain, a high-relief urban area, or an open-pit mine. None of it is
mining-specific, even though this project's own validation work happens
to use a mine as its stress test.

These three functions belong to different stages of the real
InSAR chain, stated explicitly because conflating them is an easy
mistake:

### `prepare_custom_dem` — before interferogram generation

Aligns a custom, high-resolution DEM (UAV photogrammetry, airborne
LiDAR) to a reference SAR raster's exact grid via
`rasterio.warp.reproject`, for topographic-phase removal during
interferogram formation. Useful when a coarse global DEM (SRTM,
Copernicus DEM) under-resolves terrain — a UAV DEM over an active
volcanic crater, LiDAR over a landslide body, or a high-resolution
urban DSM.

```python
from pygeofetch.insar.advanced_safeguards import prepare_custom_dem

prepare_custom_dem(
    custom_dem_path="uav_dem.tif",
    reference_raster_path="reference_slc.tif",
    output_path="aligned_dem.tif",
)
```

### `generate_insar_mask` — before interferogram generation

geometry-based layover/shadow masking from a DEM and the real
acquisition geometry (incidence angle, heading, look side) — flags
which pixels are structurally unusable for InSAR *before* any
interferogram is even formed, independent of coherence.

```python
from pygeofetch.insar.advanced_safeguards import generate_insar_mask

safe_mask = generate_insar_mask(
    dem=dem_array, pixel_size_m=10.0,
    incidence_angle_deg=35.0, heading_deg=193.0, look_side="right",
)
# True = geometrically safe for InSAR; False = layover or shadow —
# mask out, or fall back to optical offset tracking there instead.
```

The physics: a pixel is in **layover** when local terrain slope
toward the radar is steep enough that the local incidence angle drops
to zero or below (the near-range part of the slope arrives at the
sensor before the far-range part, folding the image over itself), and
in **shadow** when slope facing away from the radar pushes the local
incidence angle to 90° or beyond (the radar beam physically can't reach
it). Verified against a synthetic cone DEM: a steep cone (76° slope vs.
35° incidence) correctly shows layover on the radar-facing flank *and*
shadow on the opposite flank simultaneously; a gentler cone (31° slope,
below the incidence angle) correctly shows neither.

### `build_sbas_design_matrix_with_topo` — during SBAS inversion, after unwrapping

This is standard residual DEM-error co-estimation (Berardino et
al. 2002; Fattahi & Amelung 2013), applied to the *already unwrapped*
phase stack — not topographic phase removal, which already happened
earlier using whatever DEM the interferogram stage used. This corrects
for the *residual* error left over in that earlier DEM, a real,
separate, later correction.

```python
from pygeofetch.insar.advanced_safeguards import build_sbas_design_matrix_with_topo

design_matrix, pair_order = build_sbas_design_matrix_with_topo(
    dates=all_dates,
    reference_date=reference_date,
    pair_dates=network_pairs,
    perpendicular_baselines=baseline_dict,   # {(date1, date2): B_perp_metres}
    wavelength_m=0.05546576,                  # Sentinel-1 C-band
    slant_range_m=850000.0,
    incidence_angle_deg=35.0,
)
```

Real physics: a residual DEM error `epsilon` contributes phase
`(4π/λ) × (B_perp / (R·sin θ)) × epsilon`, linear in `epsilon` exactly
like the familiar velocity term is linear in time — which is why both
can be solved for jointly in one linear least-squares system per
pixel. The topographic-residual column added here has been checked
against this exact analytical formula to machine precision, not just
"does it run."

## Atmospheric correction

Elevation-correlated (no extra deps, same R²-gating), or ERA5-based via
PyAPS (`pygeofetch[insar-full]`, needs free CDS API credentials).

## Orbit files

```python
orbit_path = client.fetch_orbit_file(
    product_name=scene.properties.get("name", scene.id),
    orbit_type="precise",   # "precise" (21-day delay) or "restituted" (~3hr)
)
```

Served by ESA as `.EOF.zip`; extraction is automatic and always
returns a directly-usable `.EOF` path.

## Data validation

`DataValidator` runs automatically at pipeline entry points, not
just available-but-unused: input SLC sanity checks (complex dtype,
NaN, dynamic range) at the start of every `process_pair()` call,
coherence range checks after estimation, and SBAS network connectivity
checks before the expensive inversion runs.

```python
from pygeofetch.insar import DataValidator

result = DataValidator.validate_slc(slc_array, name="reference SLC")
result.raise_if_invalid()  # a clear ValueError, not a downstream numerical artifact
```

Catches a failure mode a naive dtype check misses: amplitude-only
data cast to a complex dtype (`+ 0j`) passes both the dtype check
and the amplitude-variation check — it's `complex64`, and
amplitude does vary. The validator specifically checks for near-zero
imaginary part everywhere, which SAR phase never has.

## Real orbit-based coregistration

TOPS mode needs ~0.001-pixel coregistration accuracy (Yagüe-Martínez et
al. 2016) — orbit-based geometric coregistration is the proven method
for reaching it, not a shape-matching guess. Ground points are sampled
directly from a DEM's own geographic coordinates (closed-form,
always converges) and located in both orbits via a zero-Doppler
time solve.

```python
gen = InterferogramGenerator(esd_enabled=True, use_gpu=False)
result = gen.process_pair(
    reference="slc_ref.tif",
    secondary="slc_sec.tif",
    dem="dem.tif",
    reference_safe_zip="ref.SAFE.zip",
    secondary_safe_zip="sec.SAFE.zip",
    reference_orbit_file=fetch_orbit_file("S1A_..._ref"),
    secondary_orbit_file=fetch_orbit_file("S1A_..._sec"),
)
```

Supply all four (plus a DEM) and orbit-based coregistration is used
automatically. Omit any of the four and it falls back cleanly to
shape-based resampling, with a clear log line stating which path ran.

:::{note}

**Limitation.** The lower-level `solve_ground_point()` (an alternative, pixel-driven
geolocation solve) has a known reliability gap and is deliberately not exported as a primary
API. It fails safely, but is not recommended for unattended use.
:::
## LOS-to-vertical conversion

InSAR measures line-of-sight range change — the true 3D displacement
vector projected onto the satellite's single viewing direction. With
one geometry, that's one equation and three unknowns.
`los_to_vertical_displacement()` applies the standard literature
technique (Fialko et al. 2001; Hooper et al. 2012): assume horizontal
motion is negligible.

```python
from pygeofetch.insar import los_to_vertical_displacement

vertical_velocity = los_to_vertical_displacement(
    ts_result.velocity, incidence_angle_deg=39.0,
)
```

This is an assumption, not a measurement — defensible for
vertically-dominated sources like mining/groundwater subsidence,
actively wrong for landslides or fault creep with a lateral
component. Sentinel-1's near-polar orbit is also nearly blind to
north-south motion regardless of this conversion.

## Automatic visualization

```python
result.save("./output", auto_visualize=True)
# wrapped_phase.png, coherence.png, amplitude.png — alongside the GeoTIFFs
```

A visualization failure only logs a warning — it never blocks or loses
the actual GeoTIFF output.

## GPU acceleration

```python
gen = InterferogramGenerator(use_gpu=True)  # auto-detects; falls back to CPU cleanly
```

Optional CuPy backend for coherence estimation and SBAS inversion's
large matrix solve. `use_gpu` defaults to `False` — opt-in, not
opt-out.

## Risk mapping with uncertainty quantification

```python
from pygeofetch.insar.analysis import RiskMapper

mapper = RiskMapper(ts_result)   # a TimeSeriesResult from SBASTimeSeries.invert()
risk_map = mapper.compute_risk(method="bayesian", confidence_level=0.95)

mapper.plot_risk_map(risk_map, output="risk_map.png")
mapper.export_geotiff("risk_map.tif")
mapper.export_uncertainty("risk_uncertainty.tif")

metrics = mapper.validate_risk_map(risk_map, validation_data=ground_truth_array)
# {"rmse": ..., "mae": ..., "r2": ..., "coverage": ..., "sharpness": ...}
```

Four distinct uncertainty-quantification methods, not one
formula presented four ways:

| `method=` | Real basis |
|---|---|
| `"bayesian"` (default) | Conjugate Normal-Normal Bayesian update on the trend/slope |
| `"monte_carlo"` | Monte Carlo simulation, `n_simulations` draws |
| `"bootstrap"` | **Residual** bootstrap resampling — not naive time-index resampling, which would double-count temporal autocorrelation in the residuals |
| `"analytical"` | Closed-form analytical uncertainty propagation |

`risk_function` defaults to a trend-magnitude-over-variability ratio
but accepts any `(data_array, time_years) -> risk_array` callable, so
a domain-specific risk definition (e.g. weighting recent
acceleration more heavily) can be substituted directly.

:::{note}

`RiskMapper.__init__` does not modify the `ts_result` you pass in, so the same object can be
reused safely afterwards.
:::
`RiskMapper` accepts a `TimeSeriesResult` from `SBASTimeSeries.invert()`
directly (matches its `.displacement`/`.dates` attributes), or any
object/dict exposing a 3D `(time, y, x)` array under one of
`data`/`displacement`/`deformation`/`timeseries`/`stack` and a
matching per-time-step label under one of
`times`/`dates`/`time`/`date`/`acquisition_dates`/`date_list`.

`validate_risk_map()` compares a computed risk map against real
ground truth or reference data — `rmse`, `mae`, `r2` for accuracy,
plus `coverage` and `sharpness` for calibration quality (does the
stated confidence interval actually contain the true value the stated
fraction of the time, and how tight is it).

## Campaign tools: archives on a drive, pairs, batches and quick looks

Long runs mix scenes already on a drive with scenes still to download, run
for hours, and must be resumable without forming anything twice or deleting
the wrong file. `pygeofetch.insar.archive`, `pygeofetch.insar.nisar` and
`pygeofetch.insar.mapgrid` hold the bookkeeping for that. None of them
downloads or processes data; they decide *what* to fetch, pair, keep and
delete, and put finished interferograms from different sensors on one map.
The [Palos Verdes case study](../../workflows/case-studies.md#portuguese-bend-landslide-sentinel-1-and-nisar-palos-verdes-2026)
uses all of them.

### Archives on a drive

```python
from pygeofetch.insar import SLCExtractor, inventory_archives, one_per_date

archives = inventory_archives(["/data/s1"])          # every S1*_IW_SLC*.zip, recursively
bad = [a for a in archives if not a.valid]           # truncated or unreadable: never used
lon, lat = -118.36, 33.75
ex = SLCExtractor(polarisation="VV")
local = one_per_date(archives, track=71, covers=lambda p: ex.covers(p, lon, lat))
local["2026-06-17"].path, local["2026-06-17"].satellite
```

Each `LocalArchive` carries the parsed product name (`S1Product`), the size,
whether the zip directory can be read, and the **track read from the
archive's own `manifest.safe`**. The track cannot be computed from the
absolute orbit for Sentinel-1C and 1D, so the manifest is the reliable
source; `relative_orbit(satellite, absolute_orbit)` returns `None` for them.
When a date has two archives (consecutive slices), `one_per_date` keeps the
one that covers the point.

### One track from search results

```python
from pygeofetch.insar import select_track
from pygeofetch.insar.archive import track_date_counts

track_date_counts(items)                         # {("ASCENDING", 71): 21, ("DESCENDING", 166): 23, ...}
sel = select_track(items, "ASCENDING", aoi_bbox) # track with most dates; per date the best-covering product
sel.track, sel.dates, sel.low_coverage           # dates covering < 99 % of the area are left out and listed
```

### Pairs and batches with streaming clean-up

```python
from pygeofetch.insar import plan_pairs, plan_batches

pairs = plan_pairs(dates, satellite_by_date, mode="same_satellite", n_same=2)   # or "neighbours", "both"
for batch in plan_batches(pairs, dates_per_batch=6):
    # fetch the scenes of batch.dates that are not on disk, then
    records = gen.process_pairs(specs_for(batch.pairs), out_dir, resume=True, streaming_cleanup=True,
                                keep_inputs=protected | scenes_of(batch.needed_later), **common)
```

`"same_satellite"` pairs each date with its next dates of the same satellite,
which avoids the burst-timing offsets of mixed-satellite pairs. A batch holds
every pair whose later date falls in its window; `needed_later` lists the
dates a later batch still uses, which is exactly what `process_pairs` must be
told to keep. Archives on the drive belong in `keep_inputs` always.
`archive.safe_delete(path, allowed_roots, protected)` deletes one file only
inside the given folders and never a protected one (links are resolved, and
directories are never removed); `archive.free_space_gb(path)` checks space
before a batch is downloaded.

To reuse pairs that are already saved, compare
`InterferogramResult.saved_fingerprint(folder)` with
`gen.pair_fingerprint(...)` for the same arguments, leaving out the input file
paths (streaming clean-up deletes those inputs).

### NISAR GUNW products

```python
from pygeofetch.insar import read_gunw_wrapped, select_gunw
from pygeofetch.insar.nisar import GUNWName

key, files = select_gunw(paths, "A")          # ascending (track, frame) with most products
w = read_gunw_wrapped(files[0], bbox)         # w.phase, w.coherence, w.lon, w.lat, w.wavelength_m
GUNWName.parse(files[0]).days                 # 12 for consecutive acquisitions
```

GUNW products are geocoded nearest-time interferograms made by the NISAR
project and distributed by ASF (a NASA Earthdata account is needed). Find
them with the `alaska_satellite_facility` provider:

```python
from pygeofetch.models.search_query import SearchQuery

items = client.search(SearchQuery(bbox=aoi, start_date="2026-06-17", end_date="2026-11-10",
    provider_filters={"alaska_satellite_facility": {"api_params": {
        "dataset": "NISAR", "processingLevel": "GUNW", "productionConfiguration": "PR"}}}),
    providers=["alaska_satellite_facility"])
```

`read_gunw_wrapped` reads only the rows and columns over the box, from
`science/LSAR/GUNW/grids/frequencyA/wrappedInterferogram/<pol>`, and takes
the wavelength from the file's `centerFrequency`. It needs `h5py` and
`pyproj`. NISAR is left-looking, Sentinel-1 right-looking.

Every GUNW product also holds the phase **unwrapped by the NISAR processor**
(80 m, with connected components). `read_gunw_unwrapped(path, bbox)` reads it
with its coherence and components; pixels of component 0 (not assigned) or the
fill value are NaN, and `apply_ionosphere=True` subtracts the product's
ionospheric phase screen, which the product includes but does not apply.
Troposphere and tides are not removed. ASF can hold more than one version of the
same pair; `latest_per_pair(files)` keeps one per pair, so no pair is counted,
averaged or summed twice. MintPy reads GUNW phase with positive phase = range
increase (motion away from the satellite); check the sign against a known motion
before reading directions all the same.

The product's radar-grid metadata gives the viewing geometry and the
troposphere at any point, interpolated from its cubes at the height you pass
(for instance DEM heights):

```python
los = nisar.read_gunw_los(f, lon, lat, height)      # .incidence_deg, .east, .north, .up, .look_azimuth_deg
tropo = nisar.troposphere_phase(f, lon, lat, height)  # wet + hydrostatic, radians; None if the product has none
unw = u.unwrapped - nisar.troposphere_phase(f, u.lon, u.lat, dem_heights)
```

`los.east`, `los.north` and `los.up` are the unit vector from the ground to the
satellite, so a motion (dE, dN, dU) in metres changes the line of sight by
`los.east*dE + los.north*dN + los.up*dU` towards the satellite: that is how GPS
vectors are compared with a radar. NISAR ascending looks west (`east > 0`),
descending east. `sample_radar_grid(f, names, lon, lat, height)` reads any other
cube of `metadata/radarGrid` the same way.

A line-of-sight time series from consecutive GUNW pairs:

```python
from pygeofetch.insar import nisar
from pygeofetch.insar.timeseries import InterferogramPair, SBASTimeSeries

grid = MapGrid(bbox, spacing_m=80)
pairs = []
for f in nisar.latest_per_pair(files):
    u = nisar.read_gunw_unwrapped(f, bbox)
    phase, _ = grid.bin_values(u.lon, u.lat, u.unwrapped - np.nanmedian(u.unwrapped[in_reference_area(u)]))
    coh, _ = grid.bin_values(u.lon, u.lat, u.coherence)
    meta = nisar.GUNWName.parse(f)
    pairs.append(InterferogramPair(meta.reference_date, meta.secondary_date, sign * phase, coh, 0.0))
ts = SBASTimeSeries(wavelength_m=u.wavelength_m).invert(pairs, correct_unwrap=False, correct_dem=False,
                                                         reference_pixel=(row, col))
```

The pairs must form an unbroken chain (each starts where the last ended), and
phase can be compared only within one connected component: keep the pixels of
the reference's component. The [Palos Verdes case study](../../workflows/case-studies.md#portuguese-bend-landslide-sentinel-1-and-nisar-palos-verdes-2026)
does this with checks of sign, unwrapping and noise.

### One map grid for every sensor

```python
from pygeofetch.insar import MapGrid, interferogram_pixels, aliasing_limit_m_per_yr

grid = MapGrid(bbox, spacing_m=60)
s1 = grid.bin(interferogram_pixels("ifg/2026-06-17_2026-06-29", "dem.tif"), sign=-1)
l = grid.bin(read_gunw_wrapped(gunw_file, bbox), sign=-1)
plt.imshow(s1["phase"], extent=grid.extent, cmap="hsv", vmin=-np.pi, vmax=np.pi)
aliasing_limit_m_per_yr(0.05546576, 12)       # 0.42 m/yr for a 12-day Sentinel-1 pair
```

`interferogram_pixels` (or `InterferogramResult.terrain_lonlat(dem)`) gives
every pixel of a saved pygeofetch interferogram its position on the terrain:
the pair's own range-Doppler geometry, moved to the DEM height along the
line of constant time and range. The pair must have been formed with orbit
files, which store the geometry. `MapGrid.bin` averages any pixels with
`phase`, `coherence`, `lon` and `lat` onto the grid: per cell the angle of the
mean unit phasor (wrapped phase), its length (`phase_coherence`, 1 when all
pixels in the cell agree), the mean coherence and the pixel count. For real values
(unwrapped phase, displacement, heights) use `MapGrid.bin_values(lon, lat,
values)`, which returns the mean per cell and the pixel count: averaging wrapped
phase that way would be wrong at the jump between -π and π. pygeofetch
forms reference × conj(secondary), so positive phase is motion away from the
satellite; `sign=-1` shows motion towards it as positive.

`aliasing_limit_m_per_yr` is the fastest line-of-sight rate a single pair can
show without ambiguity, a quarter wavelength per pair: 0.42 m/yr for a 12-day
Sentinel-1 pair and about 1.8 m/yr for a 12-day NISAR L-band pair. Motion
faster than that wraps more than half a cycle between neighbouring pixels.

## L-band: ALOS-2 ScanSAR data, and pairs from other processors

ASF distributes JAXA's ALOS-2 PALSAR-2 ScanSAR Level 1.1 archive free of
charge (CMR collection `ALOS2_L1_PSR2`, coverage still growing). L-band keeps
coherence over vegetation and resolves faster motion than C-band: one pair
shows at most a quarter wavelength (6 cm) of line-of-sight motion between
neighbouring pixels, 1.6 m/yr for a 14-day pair. pygeofetch plans ALOS-2 pairs
and fetches only the files they need. It does **not** form ALOS-2
interferograms: that takes a ScanSAR processor such as ISCE2's `alos2App`, run
separately. The finished pairs are then read back with
`read_geocoded_pair` and compared with Sentinel-1 and NISAR on one map grid.

### Search and plan

```python
from pygeofetch.insar import alos2
from pygeofetch.models.search_query import SearchQuery

items = client.search(SearchQuery(bbox=aoi, start_date="2014-08-01", end_date="2025-05-27",
                                  collections=[alos2.ALOS2_COLLECTION], max_results=2000),
                      providers=["nasa_earthdata"])                 # searching needs no login
granules = alos2.granules_from_items(items)                          # orbit, frame, mode, pass, date from the name
alos2.track_summary(granules, months=(6, 10))                        # dates per track and frame, snow-free first
plan = alos2.plan_track_pairs(granules, direction="DESCENDING", months=(6, 10), n_next=2, max_days=60)
plan.pairs = alos2.keep_shortest_per_year(plan.pairs, {"default": 1, 2023: 3})
swaths = alos2.scansar_swaths_for_box(plan.granules.values(), bbox)  # e.g. [3] of F1 (near) to F5 (far)
```

ALOS-2 repeats its orbit every 14 days (207 orbits), so granules with the same
orbit number modulo 207 and the same frame form one track. `plan_track_pairs`
takes the track with the most dates in `months` unless one is given, pairs each
date with its next `n_next` dates in the same season (no pair across a winter),
and drops pairs longer than `max_days`. A ScanSAR frame is about 350 km wide in
five sub-swaths; `scansar_swaths_for_box` estimates from the frame footprints
which of them hold the box (sub-swaths are not equally wide: if the processor
finds no overlap, add the neighbour).

### Fetch only the files a pair needs

```python
for d in plan.dates:
    alos2.fetch_granule_files(plan.granules[d], f"scenes/{d}/granules", polarisations=("HH",), swaths=swaths)
```

`fetch_granule_files` reads the granule's ZIP at ASF with HTTP range requests
and copies out only the volume, leader and trailer files and the image files of
the chosen polarisation and sub-swaths: about 8 GB of a 60 GB granule for one
sub-swath. It uses the Earthdata login stored for pygeofetch
(`pygeofetch.providers.alaska_satellite_facility.earthdata_session()`), sent
only to the Earthdata login host, never to the storage ASF redirects to. Files
are written as `.part` and renamed when complete, their CRC is checked, and a
re-run skips finished files. The same mechanism works for any ZIP on a server
that answers range requests: `pygeofetch.utils.remote_zip.list_remote_zip` and
`fetch_remote_zip_members`.

### Read pairs formed by another processor

```python
from pygeofetch.insar import MapGrid, read_geocoded_pair

pair = read_geocoded_pair(f"ifg/LD/{d1}_{d2}", bbox, wavelength_m=alos2.ALOS2_WAVELENGTH_M)
pair.unwrapped, pair.phase, pair.coherence, pair.lon, pair.lat, pair.los_enu, pair.wavelength_m, pair.looks
MapGrid(bbox, spacing_m=60).bin(pair, sign=-1)
```

`read_geocoded_pair` reads one geocoded interferogram from a folder named
`<date1>_<date2>`: GeoTIFFs `phase.tif` (radians), `coherence.tif` and
`los.tif` (band 1 incidence, band 2 azimuth of the ground-to-satellite vector
from north, anticlockwise), or ISCE2's geocoded layout (`insar/filt_*.unw.geo`,
`*cor*.geo`, `insar/*.los.geo`). It only reads; nothing is run. ISCE2 writes
several `*cor*` files, one of them estimated from the filtered phase and near 1
everywhere, so the first file and band whose values look like coherence (5th to
95th percentile within 0 to 1, median below 0.97) is used and named in
`coherence_source`; when none does, the read fails unless
`coherence_fallback` gives a constant. The wavelength comes from ISCE2's track
metadata, else from `wavelength_m`.

## InSARProject — search to interferogram in a handful of calls

A high-level workflow wrapper for the full search → download → extract
→ interferogram chain, built on the verified lower-level pieces above.

```python
from pygeofetch.insar import InSARProject
from pygeofetch.models import BoundingBox

project = InSARProject(
    name="my_aoi",
    aoi=BoundingBox(min_lon=-99.183, max_lon=-99.003, min_lat=19.278, max_lat=19.438),
    output_dir="data/my_aoi_insar",
)
project.search(start_date="2024-11-01", end_date="2025-01-15")
project.download_and_extract(max_scenes=6)
project.form_all_interferograms()
project.summary()
```

If you want every burst-aware ESD, flat-earth, and unwrapping step
fully explicit instead of wrapped inside this convenience layer, use
`SLCExtractor` / `InterferogramGenerator` directly.
