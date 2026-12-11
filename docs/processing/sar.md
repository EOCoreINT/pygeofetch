# SAR Processing

```bash
pip install "pygeofetch[sar]"
```

:::{seealso}
Looking to combine SAR with a *different* sensor type (optical, DEM)
rather than multiple dates of SAR alone? See
[Multi-Sensor Pipelines](multi-sensor-pipelines.md) — flood mapping,
vegetation disturbance, and InSAR+optical fusion all live there.
:::

Speckle filtering, radiometric calibration, flood mapping,
interferometric coherence, and five real, standard end-to-end
processing pipelines built on top of them — genuine, from-scratch
implementations, not thin wrappers around an external SAR toolkit.

:::{admonition} Two `SARProcessor` classes exist — corrected here after direct verification
:class: note

`client.sar` (via `PyGeoFetch()`) is `pygeofetch.processing.sar.SARProcessor`.
`from pygeofetch.sar import SARProcessor` is a separate, standalone class
(`pygeofetch.sar.processor.SARProcessor`) with a pluggable `backend=`
parameter (`"native"`/`"sarxarray"`/`"ost"`).

An earlier version of this page said the standalone class's `"native"`
backend was "a third, separate implementation... not a delegation."
That was checked directly against the actual code and **isn't
accurate**: `pygeofetch.sar._native.NativeSARBackend` constructs a
real `pygeofetch.processing.sar.SARProcessor` internally and calls
straight through to it for despeckle, calibrate, flood mapping, and
coherence. For the native backend specifically, these are the same
real implementation reached through two different import paths, not
two copies to keep in sync.

The real, narrower duplication that *did* exist — and has been
fixed — was the interferometric coherence *formula* itself, which
was independently implemented a second time inside
`pygeofetch.insar.interferogram` (the full InSAR pipeline's own
coherence step). Both were verified mathematically correct, but as
two copies. The standalone version now delegates to one shared,
canonical implementation in `pygeofetch.utils.sar_math` — see
below. The `insar` package's own internal version deliberately
stays separate: it's tightly coupled to a large, already
real-world-validated class with a real chunked variant for
memory-safe processing of full-scene Sentinel-1 SLC rasters (which
can be multiple gigabytes) and real GPU acceleration support —
refactoring that file to depend on this one was judged too risky
for the marginal benefit versus the chance of regressing already-proven code.

Use `client.sar` for despeckling, calibration, flood mapping, or
coherence if you don't need the `sarxarray`/OST backends — it needs
no extra imports. Reach for the standalone `pygeofetch.sar.SARProcessor`
when you specifically want the `sarxarray` or `ost` backend, or when
calling one of the five pipelines below (which use the pluggable
facade so they work with any backend).
:::
## `client.sar` — the primary, wired-in processor

```python
from pygeofetch import PyGeoFetch

client = PyGeoFetch()

despeckled = client.sar.despeckle("sentinel1_vv.tif", filter="enhanced_lee")
calibrated = client.sar.calibrate("sentinel1_dn.tif", output_type="sigma0", in_db=True)
flood = client.sar.flood_map("post_event.tif", reference="pre_event.tif", detect_direction="both")
coh = client.sar.coherence("slc_20260601.tif", "slc_20260613.tif")
```

All four methods read via a block-by-block fallback, so they work
directly on tiled/COG/compressed GeoTIFFs without a full-scene decode
crashing on large files.

### Searching for a Sentinel-1 stack

A change-detection stack needs images from **one track**: the same relative orbit, direction and
mode, so the geometry repeats. Copernicus and ASF both filter on these server-side:

```python
query = SearchQuery(bbox=aoi, start_date="2024-01-01", end_date="2024-03-31",
                    satellites=["Sentinel-1A"], product_type="GRD", polarisation="VV",
                    pass_direction="ascending", relative_orbit=37, instrument_mode="IW")
```

- **Product type and polarisation are translated** to each catalogue's terms. Asking for `"GRD"`
  matches ASF's `GRD_HD`… levels; before, it matched nothing at ASF. Asking for `"VV"` also
  matches dual-pol `VV+VH` scenes.
- **Results** carry `relative_orbit`, `pass_direction`, `instrument_mode` and `polarisation`, plus
  `slice_number` (Copernicus) or `frame_number` (ASF).
- **STAC providers** (Planetary Computer, Element 84) offer Sentinel-1 RTC through their own
  collections and do not apply these filters.

Each date often arrives as **two complementary slices**, each covering part of the area. Keeping
"the product that covers most" keeps half a scene. `select_stack` groups the results into
acquisitions with all their slices, and measures coverage on the union footprint, in true area:

```python
from pygeofetch.sar.grd_stack import select_stack, check_pair

sel = select_stack(results, aoi_bbox, track=102, direction="ascending", min_coverage=0.99)
sel.table()          # date, time, platform, track, pass, slices, size, union and best-slice coverage, kept/why
pre, post = sel.acquisitions["2023-08-26"], sel.acquisitions["2023-09-07"]
check_pair(pre, post)   # refuses different tracks, passes or modes
```

- **Without `track`/`direction`,** the geometry with the most fully covered dates is chosen.
- **Every acquisition left out** is listed with the reason: another geometry, low union coverage,
  or another platform covering more on the same date. A slice listed twice under a reprocessed
  product id is kept once.
- **Each slice is terrain-corrected on its own** and the slices of one date are then mosaicked in
  linear power (`client.preprocess.mosaic(..., method="mean")`).
- **Never form a ratio between tracks or pass directions.** It measures the incidence geometry, not
  the change.

Command line:

```bash
pygeofetch search run --bbox ... --product-type GRD --pass-direction ascending --relative-orbit 37 --mode IW
```

### Despeckling

```python
client.sar.despeckle(
    input, filter="lee", window=5, output=None, num_looks=1,
    input_scale=None, damping=1.0, legacy=False,
)
```

| Filter | Algorithm (I pixel power, m and v local mean and variance, `Ci² = v/m²`, `Cu² = 1/L`, `Cmax² = 1 + 2/L`) |
|---|---|
| `"lee"` (default) | Lee (1980, 1981): `m + W (I − m)`, `W = 1 − Cu²/Ci²` clipped to [0, 1]. Homogeneous areas get the full local mean. |
| `"enhanced_lee"` | Lopes et al. (1990): `m` where `Ci ≤ Cu`, `I` where `Ci ≥ Cmax`, otherwise `m W + I (1 − W)` with `W = exp(−K (Ci − Cu)/(Cmax − Ci))`. |
| `"frost"` | Frost et al. (1982): weighted mean with a per-pixel kernel `exp(−K Ci² \|t\|)`, \|t\| the distance in pixels from the centre. |
| `"gamma"` | Gamma-MAP (Lopes et al. 1990): `m` where `Ci ≤ Cu`, `I` where `Ci ≥ Cmax`, otherwise the MAP estimate with `α = (1 + Cu²)/(Ci² − Cu²)`. Slightly biased low (about 1–2 % in homogeneous areas), as MAP estimates are. |
| `"boxcar"` | Plain window mean (most smoothing, no edge preservation). |

`damping` is K for enhanced Lee and Frost (default 1). On simulated 4-look speckle with a 7×7
window, the equivalent number of looks rises from 4 to about 105 (Lee), 165 (enhanced Lee),
115 (Gamma-MAP) and 185 (Frost), against a ceiling of 196 for plain averaging, while a
20 dB edge and a point target are kept.

:::{note}
Before 2.8.0 these filters did not follow the published formulas: Lee used a weight of about
0.5 in homogeneous areas and so kept most of the speckle, enhanced Lee used `Cmax = 3·Cu` and a
linear ramp, Frost blurred with one scale derived from the whole scene's mean variation, and
`"gamma"` was not Gamma-MAP. `despeckle(..., legacy=True)` restores those formulas and is
deprecated.
:::

`window` must be odd (default 5).

**Domain.** Speckle is multiplicative in power, and these filters model it that way, so
filtering always happens in linear power. `input_scale` says what the file holds: `"linear"`
(power / intensity), `"amplitude"` or `"db"`. dB is converted to power, filtered and converted
back; amplitude is squared and square-rooted. When `input_scale` is omitted it is read from
the raster's `UNITS` tag (written by `calibrate()` and `GRDExtractor.extract_sigma0`); an
untagged raster is treated as linear power with a `DeprecationWarning`, and a raster tagged
`DN` is refused (calibrate it first). Filtering a dB image directly, as versions before 2.8.0
did, biases the result low and treats speckle as additive.

**Nodata.** Window statistics leave NaN and nodata pixels out (normalized convolution) instead
of counting them as zeros, so valid pixels next to nodata or the image edge are not pulled
down. Nodata pixels stay nodata.

**`num_looks`** is the equivalent number of looks (ENL) L of the input power image; the
filters take the speckle coefficient of variation as `Cu = 1/sqrt(L)`. Set it to the data's
ENL: Sentinel-1 IW GRDH is about 4.4 per the product specification, or estimate
`mean² / variance` over a homogeneous area. The default `1` (single-look) is the *most*
aggressive setting: a filter told the image is single-look treats strong real contrasts, such
as a water edge, as possible speckle and smooths across them. The pipelines take the same
value as `despeckle_num_looks`.

```python
client.sar.multilook(input, looks_range=2, looks_azimuth=2, output=None, input_scale=None)
```

`multilook()` averages non-overlapping blocks (rows × columns) in linear power, so the ENL
grows by up to the number of pixels averaged and the pixel size grows by the same factors.
Blocks with fewer than `min_valid_fraction` (default 0.5) valid pixels become nodata.

### Radiometric calibration

```python
client.sar.calibrate(
    input, output_type="sigma0", output=None, in_db=True,
    calibration_constant=None, incidence_angle=None, approximate=None,
    polarisation="VV", remove_noise=True,
)
```

Converts SAR digital numbers (DN) to a backscatter coefficient. Which route is used depends on
the input:

| Input | What happens |
|---|---|
| Sentinel-1 product (`S1?_*.zip` or `.SAFE`) | Calibrated with the product's own annotation LUTs and thermal-noise removal (`GRDExtractor.extract_sigma0`): `(DN² − N) / A²`, both LUTs interpolated to every pixel. `gamma0` uses the product's `gamma` LUT (ellipsoid incidence per pixel; not terrain-flattened). |
| Generic DN raster with `calibration_constant=A` | `sigma0 = DN² / A²`. |
| Generic DN raster without a constant | **Deprecated.** `A = 1`, so the output is `DN²`, not a calibrated coefficient. A `DeprecationWarning` is raised and `metadata["radiometrically_calibrated"]` is `False`. Adequate only for relative, same-scene comparisons. |
| A bare Sentinel-1 measurement band (for example from `GRDExtractor.extract_band`) | Refused: calibrate the product instead, or pass `calibration_constant`. |
| A raster already calibrated by pygeofetch (`CALIBRATION` tag) | Refused, so a dB raster is never squared again. |

For generic rasters, `gamma0 = sigma0 / cos θ` and `beta0 = sigma0 / sin θ` need the incidence
angle θ. Pass `incidence_angle` in degrees, either as a number or as a raster (it is collocated
onto the input grid). `approximate=True` uses a fixed 38° for every pixel instead; Sentinel-1
IW incidence spans about 30–46° across the swath, so this is off by up to about 1.5 dB at the
swath edges, and the call warns and sets `metadata["approximate"]`. Omitting both is
deprecated and behaves like `approximate=True`.

Every output carries `CALIBRATION` and `UNITS` tags. The SAR pipelines read them and skip
calibration for inputs that are already calibrated (`input_is_calibrated`, auto-detected).

:::{note}
Before 2.8.0, `gamma0` was computed as `sigma0 · cos θ` instead of `sigma0 / cos θ`, which is
about 2.1 dB too low at 38°. Results from `output_type="gamma0"` change accordingly.
:::
### Automatic thresholds

A fixed threshold such as −15 dB is wrong for many scenes: it depends on incidence angle,
polarisation, wind and land cover. `client.sar.threshold` estimates one from the image, in dB
(linear or amplitude inputs are converted):

```python
r = client.sar.threshold("sigma0_vv_tc_db.tif")          # method="split" by default
r.metadata["threshold_db"], r.metadata["tiles_used"]
client.sar.flood_map("sigma0_vv_tc_db.tif", threshold=r.metadata["threshold_db"])
```

| Method | What it does | When |
|---|---|---|
| `"split"` (default) | Fits two Gaussians to every tile (half-overlapping, `tile=100` px) and keeps the tiles where they are clearly separated (Ashman's D ≥ 2) and each takes at least 10% of the tile. Then it thresholds the pooled pixels with Kittler–Illingworth and moves the threshold to the scene's own water fraction (`prior="scene"`). After Martinis et al. (2009) and Chini et al. (2017). | Most scenes, including those where water is a small part of the image |
| `"ki"` | Kittler–Illingworth minimum error: two Gaussian classes of unequal spread, whole image | Scenes with plenty of water |
| `"otsu"` | Otsu: maximum between-class variance, whole image | Comparison only: poor when one class is small |

If the image holds no two separable classes, `split` fails with an explanation rather than
returning a number: the scene may have no water, or the tile size may not suit it. Ashman's D is
taken from the fitted mixture, because a hard split of a single Gaussian at any threshold already
scores about 2.7.

On speckled 4-look test scenes (water −20 dB, land −9 dB), the misclassified fraction compares with
the best possible threshold as follows:

| Water in scene | Best possible | `split` | `ki` | `otsu` |
|---|---|---|---|---|
| 40% | 0.9% | 1.5% | 1.4% | 1.3% |
| 15% | 0.8% | 1.4% | 1.3% | 2.0% |
| 3% | 0.5% | 0.9% | 0.9% | 21% |
| 0.5% | 0.2% | 0.6% | 0.6% | 39% |

The remaining excess comes from speckle: in dB the classes are not quite Gaussian (land has a
heavier dark tail). Cleanup and masks (3.3, 3.6) reduce it further.

Command line: `pygeofetch sar threshold sigma0_vv_tc_db.tif --method split`.

Two more tools decide whether a single global threshold is defensible:

- **Bimodality.** `thresholds.bimodality(values)` returns Ashman's D of a fitted two-Gaussian
  mixture, the smaller class's weight and Sarle's bimodality coefficient. `admissible` is true
  when D > 2 and the minor class is at least 10%. `sar.threshold` reports this for every global
  method.
- **`method="otsu_kstd"`.** This is Otsu minus `k` standard deviations, which counters Otsu's
  over-calling of water in mostly dry scenes. By default the spread is that of the class below
  Otsu (`spread="low"`); `spread="image"` uses the whole image. Papers differ on which spread they
  mean, so record the choice.

### Flood classification (v2)

`client.sar.flood_classify` separates new flooding from permanent water and finds its thresholds
from the images. The older `flood_map` below still writes a binary mask with fixed thresholds.

```python
r = client.sar.flood_classify(
    "post_vv_qy.tif", "flood_classes.tif",
    pre="pre_vv_qy.tif",                          # pre-event image of the same track
    post_vh="post_vh_qy.tif", pre_vh="pre_vh_qy.tif",   # optional: dual polarisation
    layover_shadow_mask="post_vv_tc_mask.tif",    # from terrain_correct(mask=True)
    min_area_m2=2000,                             # drop smaller patches (classes 1 and 3)
    ratio_output="ratio_vv.tif",                  # 10·log10(post/pre), dB
)
r.metadata["area_km2"], r.metadata["thresholds"]
```

| Class | Meaning |
|---|---|
| 0 | not flooded |
| 1 | open flood water: dark after the event, not before, and backscatter dropped |
| 2 | permanent water: dark on both dates |
| 3 | backscatter rose by more than `increase_db` (double bounce: flooded vegetation or buildings); only with `detect_increase=True` |
| 255 | no data: missing on either date, or in layover or shadow |

How the thresholds are set:

- **Water thresholds** come from each image (`"auto"`, split-based; see
  [Automatic thresholds](#automatic-thresholds)), or are given in dB.
- **The drop** is a threshold on `10·log10(post/pre)`, found the same way from the ratio image.
- **No fallback.** If an image has no separable water, the call fails and asks for a threshold,
  rather than using a fixed value. The one exception: a pre-event image without water is
  thresholded with the post-event threshold.
- **Dual polarisation.** Each polarisation is thresholded on its own. `combine="both"` (default)
  needs VV and VH to agree, `"either"` takes one, and `"vv"` or `"vh"` uses only that one.
- **Without a pre-event image** dark pixels are class 1, and permanent water cannot be told
  apart.
- **Grid.** Inputs are put on the post-event image's grid (reprojected in linear power). They may
  be dB, linear or amplitude.

To score the result and count what it affects, see
[Validation and exposure](optical/postprocessing.md#validation-and-exposure).

**VV/VH disagreement.** With both polarisations, `disagreement=True` adds class 4 where exactly
one of them calls the pixel flooded. That marks genuine uncertainty instead of hiding it.
`ratio_vh_output` writes the VH change raster next to the VV one.

**Threshold sensitivity.** `flood_sensitivity` shows how much the flooded area depends on the
threshold. Each row changes one rule:

```python
from pygeofetch.sar.flood import flood_sensitivity

r = flood_sensitivity("post_vv.tif", "pre_vv.tif", change_db=(-2, -3, -4), absolute_db=(-15, -17, -20),
                      auto=("otsu", "otsu_kstd", "ki", "split"), exclude=["post_mask.tif"],
                      output_csv="sensitivity.csv")
r.metadata["rows"], r.metadata["spread_km2"], r.metadata["bimodality"]
```

The families of rows:

- **change:** `10·log10(post/pre) < c`.
- **absolute:** new water, `post < t` and `pre ≥ t`.
- **auto:** the same rule with `t` found from the post image.

Every row reports the flooded km² (true area), its share of the grid and of the observable part,
and the unobservable share. A method that finds no threshold says so in its row.

**Pass the layover/shadow mask.** Radar shadow is dark on every date, so without the mask it is
classified as permanent water (the tests check exactly this).

**Despeckle first** (Quegan–Yu across dates, or multilooking). Change detection compares two
noisy images. On raw 4-look data the ratio of an unchanged pixel scatters by about ±3 dB, which
cost about a tenth of the flood in the synthetic test. On a synthetic event at 16 looks (VV;
lake, new flood, built-up rise of 6 dB, radar shadow), the classes were recovered as follows:

| Class | Recall | Precision |
|---|---|---|
| Flood | 99.7% | 100% |
| Permanent water | 100% | 100% |
| Increase (with `min_area_m2`) | 97% | 98% |

Command line:

```bash
pygeofetch sar flood-classify post_vv.tif -o classes.tif --pre pre_vv.tif --layover-shadow-mask mask.tif --min-area 2000
```

### Ancillary layers and flood masks

`client.ancillary.get(layer, like, output)` reads a public layer onto the grid of `like`. It reads
only the needed windows of cloud-optimised tiles, with no login.

| `layer` | Source | Values |
|---|---|---|
| `gsw_occurrence` | JRC Global Surface Water 1984–2021, v1.4 | % of months with water |
| `worldcover` | ESA WorldCover 10 m 2021, v200 | land-cover class (10 tree cover … 50 built-up … 80 water) |
| `hand` | Height Above Nearest Drainage from Copernicus GLO-30 (ASF) | metres |

- WorldCover and GSW are resampled by nearest neighbour; HAND bilinearly.
- Tiles that do not exist, such as open ocean, are left as no data and listed in
  `metadata["missing_tiles"]`.
- **Offline use:** pass `tile_url=` to read a local copy. It can be a folder of tiles under their
  upstream names, or a template containing `{name}`. The environment variable
  `PYGEOFETCH_<LAYER>_URL` (for example `PYGEOFETCH_HAND_URL`) does the same.

These layers feed `flood_classify`:

```python
client.ancillary.get("hand", "post_vv.tif", "hand.tif")
client.ancillary.get("gsw_occurrence", "post_vv.tif", "gsw.tif")
client.sar.flood_classify("post_vv.tif", "classes.tif", pre="pre_vv.tif",
                          hand="hand.tif", hand_max_m=15,               # flood higher above drainage → 0
                          reference_water="gsw.tif", reference_water_min=80,  # → permanent water (2)
                          exclusion_mask="exclude.tif")                 # non-zero → no data
```

`reference_water` is the only way to separate permanent water when there is no pre-event image.
`hand_max_m=15` is a common starting value, not a universal one; set it for the terrain.

Command line: `pygeofetch dem ancillary hand post_vv.tif -o hand.tif`, then `--hand`,
`--reference-water` and `--exclusion-mask` on `sar flood-classify`.

### Flood mapping

```python
client.sar.flood_map(
    input, threshold=-15.0, output=None,
    reference=None, detect_direction="decrease",
    change_threshold_db=None, align="reproject",
)
```

Two real modes:
- **Simple threshold** (no `reference`): backscatter below `threshold`
  dB flags water (open water is a near-specular reflector at typical
  incidence angles, so it returns very little energy to the sensor).
- **Change detection** (`reference` given): the change is
  `reference_dB - input_dB` (that is, `-10·log10(post/pre)` in linear power).
  A pixel is flagged when the change exceeds `change_threshold_db`, in the
  direction set by `detect_direction`. `change_threshold_db=3` flags a 3 dB drop.

:::{admonition} Deprecated: change mode without `change_threshold_db`
:class: warning
If `change_threshold_db` is omitted in change mode, the legacy rule
`abs(threshold * 0.5)` is used and a `DeprecationWarning` is raised. With the
default `threshold=-15` that means a 7.5 dB change, and flagging a 3 dB drop
needed `threshold=-6`. Pass `change_threshold_db` explicitly.
:::

In change mode the reference must cover the same ground as the input. `flood_map` compares
CRS, transform and shape. If they differ, the reference is reprojected onto the input grid
(bilinear, in linear power) with `align="reproject"` (default), or the call fails with
`align="strict"`. `align="shape"` keeps the old behaviour (resample to the input's shape with
no georeferencing check), which misregisters offset grids; it is deprecated. To align rasters
yourself, use `client.preprocess.collocate()`.

The output is a `uint8` mask: `1` water, `0` land, `255` nodata. A pixel is nodata when it
is NaN or nodata in the input or, in change mode, in the reference; it is never written as
land. `result.metadata` reports `water_pixels`, `land_pixels` and `nodata_pixels`, and
`water_pct` is a percentage of valid pixels. The change, coherence-disturbance and
bright-target pipelines below follow the same convention.

`detect_direction` matters more than it might look:

| Value | Detects | Why |
|---|---|---|
| `"decrease"` (default) | Backscatter dropping | The correct signature for **open water** — a newly-flooded field becomes a smooth, near-specular surface |
| `"increase"` | Backscatter rising | The correct signature for **flooded urban/built-up areas** — water at a building's base creates a double-bounce (ground-wall-sensor) reflection stronger than dry ground alone |
| `"both"` | Either direction | The robust choice when an AOI mixes open water and dense urban flooding — a one-directional threshold **structurally cannot** detect the other pattern at all, not just detect it poorly |

:::{admonition} flood_map() alone is not a complete workflow
:class: note

Calling `flood_map()` directly on raw DN values gives poor,
unreliable results — its dB-scale threshold assumes calibrated
input. See [`flood_mapping_pipeline`](#flood_mapping_pipeline)
below, which handles the real prerequisite chain for you.
:::
### Time series: composites, Quegan–Yu, flood extent over time

```python
dates = ["s1_0601_db.tif", "s1_0613_db.tif", "s1_0625_db.tif"]

client.sar.temporal_composite(dates, "mean_db.tif", "mean")      # also median, min, max, std
client.sar.quegan_yu(dates, "filtered/", window=7)                # one filtered image per date
client.sar.max_extent(["flood_0613.tif", "flood_0625.tif"], "max_extent.tif")
client.sar.persistence(["flood_0613.tif", "flood_0625.tif"], "persistence.tif")
```

All four put the inputs on the first input's grid. Inputs on another grid are reprojected
(backscatter bilinear in linear power, masks nearest), or refused with `align="strict"`.

**Composites are computed in linear power**, whatever the scale of the inputs, and written in the
first input's scale (`out_scale=` to change it). A mean of dB values is the dB of a geometric
mean: two dates at −10 and −20 dB average to −12.6 dB, not −15. `min_observations=` turns pixels
seen on too few dates into no data. `client.preprocess.composite` now does the same for inputs
tagged dB or amplitude (`legacy=True` restores dB averaging, with a deprecation warning); untagged
inputs such as optical bands are composited as before.

**Quegan–Yu** (Quegan & Yu 2001) filters speckle across dates rather than across pixels:
`J_k = E[I_k] / N · Σ I_i / E[I_i]`, with `E[·]` the local mean over `window × window` pixels.
Each date keeps its own local level; edges that are present on every date stay sharp. With
1-look test stacks, the equivalent number of looks became 3.7, 7.2 and 13.3 for 4, 8 and 16
dates, and each date's level stayed within 2%.

**Flood masks over time** (1 water, 0 dry, 255 no data):

- `max_extent`: water on any date, dry where every observing date was dry, 255 where no date
  observed.
- `persistence`: band 1 is the fraction of observing dates that saw water (1 = permanent over the
  period); band 2 is the number of observing dates, which tells how much to trust band 1.

Command line: `pygeofetch sar composite`, `sar quegan-yu`, `sar max-extent`, `sar persistence`.

Flood masks can then be cleaned (minimum mapping unit, morphology) with
[`client.post.clean_mask`](optical/postprocessing.md#raster-mask-cleanup).

`persistence` also writes band 3, the number of **observed** wet acquisitions, and band 4,
re-flooded (wet, then dry, then wet again, in date order). Band 3 is not a duration: water can
come and go between overpasses. `area_series(masks, labels=dates)` gives the water area per date,
with the unobserved area of each date. Read it against the weather, because a second storm makes
the series rise again.

### Interferometric coherence

```python
client.sar.coherence(image1, image2, window=7, output=None)
```

Real formula: `coherence = |<s1·conj(s2)>| / sqrt(<|s1|^2><|s2|^2>)`,
range `[0, 1]`. Both inputs must be **co-registered complex SLC**
rasters (`complex64` GeoTIFFs). High coherence indicates a stable
surface between the two acquisition dates; low coherence indicates
change or temporal decorrelation (vegetation growth, surface
disturbance, etc.).

:::{admonition} A real, serious bug was fixed here — verify you're on a current version
:class: danger

A previous version of `coherence()` read complex SLC data through a
shared helper that unconditionally casts everything to real
float32 (discarding the imaginary/phase part), then tried to
reinterpret that already-real data as complex via a raw memory
`.view()`. **This made `coherence()` completely non-functional for
its entire stated purpose** — genuine complex SLC input — before
the fix. This wasn't found by code review; it was caught by an
actual test using a real synthetic complex64 GeoTIFF, which crashed
with a shape-mismatch error rather than silently returning
corrupted output. Fixed by reading complex bands directly via
rasterio, never through the lossy real-valued helper.

The underlying formula now lives in one shared, canonical place —
`pygeofetch.utils.sar_math.estimate_interferometric_coherence` —
used by both `client.sar.coherence()` and the pipelines below.
:::
:::{note}

For the *specific* case of Sentinel-1 InSAR coherence as part of a
full interferogram (not a standalone two-image comparison), see
[InSAR Processing](insar.md) -- `InterferogramGenerator` computes
coherence as part of real burst-aware, orbit-coregistered
interferogram formation, which is a substantially more involved
pipeline than this standalone `coherence()` method.
:::
## Orbit files

`client.sar.get_orbit(product, kind="auto", cache_dir=None)` returns the Sentinel-1 orbit file
for a GRD or SLC product, from the local cache or from ESA
(`step.esa.int/auxdata/orbits/Sentinel-1/`):

```python
orbit = client.sar.get_orbit("S1A_IW_GRDH_1SDV_20250721T004837_20250721T004904_060175_077A35_EF47")
orbit.path            # .../S1A_OPER_AUX_POEORB_OPOD_..._V20250719T225942_20250721T005942.EOF
orbit.kind            # "precise" or "restituted"
orbit.as_provenance() # {"orbit_id": ..., "orbit_kind": ..., "orbit_validity": [...]}
```

* `kind="auto"` takes the precise orbit (POEORB, published about 20 days after acquisition)
  when it exists and the restituted orbit (RESORB, about 3 hours) otherwise; `"precise"` and
  `"restituted"` ask for one kind.
* `product` is the SAFE product name, a path to the SAFE directory or zip, or a search result
  (its `properties["name"]`). Provider ids such as Copernicus UUIDs carry no acquisition time
  and are refused.
* The file must cover the whole acquisition, start to stop; among several (restituted files
  overlap) the most recently produced is used.
* Files are cached in `cache_dir`, by default `$PYGEOFETCH_ORBIT_DIR` or `~/.pygeofetch/orbits`,
  and reused without network access. A download that is not an EOF orbit file, such as an error
  page, is discarded rather than cached.
* No orbit raises `OrbitNotFoundError` (from `pygeofetch.core.orbits`).

The same from the command line: `pygeofetch sar orbit <PRODUCT> [--kind auto] [--cache-dir DIR]`.
The older `fetch_orbit_file(product_name, output_dir, orbit_type)` still returns a path or
`None` and now also accepts `orbit_type="auto"`.

## Terrain correction (range-Doppler)

`client.sar.terrain_correct(product)` calibrates a Sentinel-1 GRD `.SAFE.zip` and geocodes it onto
a map grid with the DEM and the orbit, without SNAP:

```python
r = client.sar.terrain_correct(
    "S1A_IW_GRDH_1SDV_20250721T004837_20250721T004904_060175_077A35_EF47.SAFE.zip",
    "sigma0_vv_tc.tif",
    aoi_bbox=(19.8, 49.8, 20.2, 50.2),   # optional: only this area
)
r.metadata["geolocation_grid_check"]    # residuals against the annotation, in pixels
r.metadata["orbit_kind"], r.metadata["dem"]
```

How it works (backward geocoding, as SNAP's Range-Doppler Terrain Correction and ISCE's
geo2rdr):

1. Calibration with the product's LUTs (and thermal noise), in radar geometry.
2. For every output pixel: its longitude/latitude and the DEM's ellipsoidal height give a position
   P; the zero-Doppler time t, where the satellite velocity is perpendicular to the line of sight
   `V(t) · (P − S(t)) = 0`, is found by Newton iteration; the slant range is `|P − S(t)|`.
3. GRD line = (t − first line time) / line interval; ground range from the annotation's
   slant-to-ground-range polynomial (interpolated in azimuth time); GRD sample = ground range /
   pixel spacing.
4. Bilinear sampling of the radar image there, in linear power. An output pixel is nodata unless
   all four radar pixels around it are valid.

| Argument | Default | |
|---|---|---|
| `polarisation` | `"VV"` | |
| `output_type` | `"sigma0"` | `"beta0"`, `"gamma0"` (the annotation's ellipsoid gamma0), `"gamma0_T"` (terrain-flattened, see below) |
| `in_db` | `True` | dB or linear power |
| `dem` | Copernicus GLO-30 over the scene, ellipsoidal (`client.dem.get`), kept as `<output>_dem.tif` | any DEM file |
| `dem_height` | `"auto"`: the DEM's `HEIGHT` tag; an untagged DEM is refused | `"ellipsoid"`, `"orthometric"` (EGM2008, converted) |
| `orbit` | `"auto"`: precise if published, else restituted (`get_orbit`) | `"precise"`, `"restituted"`, `"annotation"` (the product's own state vectors: no download, less accurate), or an `.EOF` path |
| `resolution` | 10 m | output pixel size |
| `crs` | UTM zone of the scene centre | |
| `aoi_bbox` | whole scene | (west, south, east, north) |
| `mask`, `incidence_angle` | `False` | `True` (written next to the output) or a path |
| `oversample` | 1 | DEM facets per pixel and axis for `gamma0_T` and the mask |

The output grid is snapped to multiples of `resolution`, so outputs of the same area and CRS line
up. Without `aoi_bbox` it covers the scene's footprint widened by 0.02°, because terrain above the
annotation's reference height appears farther out in ground range (about 1.7 km per 1000 m at 30°
incidence). The tags carry `TERRAIN_CORRECTED=range-Doppler (pygeofetch)`, the orbit, the DEM and
the calibration; the provenance sidecar lists the product, the DEM and the orbit file with
checksums.

**Accuracy.** On a synthetic acquisition with an exactly known orbit and DEM (Sentinel-1 orbit
parameters, ellipsoid ground range), every output pixel maps back to its radar position within
2·10⁻⁵ pixels, and agrees with the independent scalar solver of `pygeofetch.insar.geolocation`.
Raising the terrain by 1000 m moves pixels towards the sensor by `h / tan(incidence)`, as it
should. On a real product, accuracy is bounded by the orbit (precise orbits: a few centimetres),
the DEM, and the annotation's timing. Each run reports `geolocation_grid_check`: our mapping of the
annotation's own geolocation-grid points against the line and pixel ESA's processor gave them.
Values well below a pixel mean the geometry is read correctly; a warning is logged above
2 pixels.

### Terrain flattening, incidence angle, layover and shadow

On slopes, sigma0 and the ellipsoid gamma0 change with the slope's orientation to the sensor:
slopes facing it look bright, slopes facing away look dark. `output_type="gamma0_T"` removes that
(Small 2011, "Flattening Gamma", IEEE TGRS 49(8)):

```python
r = client.sar.terrain_correct(
    "S1A_IW_GRDH_...SAFE.zip", "gamma0t_vv.tif",
    output_type="gamma0_T",       # terrain-flattened gamma0
    mask=True,                    # gamma0t_vv_mask.tif: layover / shadow
    incidence_angle=True,         # gamma0t_vv_lia.tif: local incidence angle, degrees
    aoi_bbox=(19.8, 49.8, 20.2, 50.2),
)
r.metadata["mask_counts"]       # pixels clear / shadow / layover / both
```

`gamma0_T = beta0 · A_beta / A_gamma`, where:

- `A_gamma` is the terrain area each radar pixel sees, every DEM facet projected onto the plane
  perpendicular to the line of sight. It is simulated by mapping every facet of the DEM grid into the
  radar image, so several slopes seen at the same range (layover) add up and slopes facing away add
  nothing.
- `A_beta` is the radar pixel's area in the slant plane, from the orbit and the annotation.

On flat ground this gives the ellipsoid gamma0 (`beta0 · tan(incidence)`).

The mask uses the codes of OPERA RTC-S1:

| Value | Meaning |
|---|---|
| 0 | clear |
| 1 | shadow: the line of sight is blocked (a slope facing away, or ground behind a ridge) |
| 2 | layover: the radar pixel also receives other terrain at the same range (the slope that folds over, and the ground it overlays) |
| 3 | layover and shadow |
| 255 | no data |

The local incidence angle is the angle between the terrain normal, from the DEM at the output
resolution, and the direction to the satellite. It is above 90° on slopes facing away. Masks and
angles can be requested for any `output_type`; they need no flattening.

**Accuracy**, on the synthetic acquisition with known geometry:

- On flat ground, and on planes tilted 15° towards or away from the sensor, `A_beta / A_gamma`
  equals `tan(local incidence)` within 0.03% (0.001 dB). The local incidence angle equals the
  incidence angle minus or plus 15° within 0.3°.
- On a 300 m ridge (60° slope towards the sensor, 75° away, 30° incidence), layover starts
  `H / tan(incidence)` in front of the crest and shadow ends `H · tan(incidence)` behind it, as
  geometry predicts. Only the pixel nearest each slope break is uncertain.

The simulation samples the terrain at the output grid. `oversample=2` uses 4 facets per pixel
for finer layover and shadow edges, at about 4 times the cost. The radiometry does not need it:
each radar pixel's simulated area is divided by its simulated coverage, which is exactly 1 outside
layover, and that removes the error of sampling with discrete facets.

**Cost.** The flattened output, the mask and the angle take about 2.5 times as long as plain
terrain correction: measured at 2.8 s against 1.1 s per million output pixels on one core. A
whole scene at 10 m (about 400 million pixels) takes on the order of 20 minutes and keeps about
7 GB of temporary files next to the output. An `aoi_bbox`, or 20–30 m pixels (which match the
30 m Copernicus DEM), cut both.

Command line:

```bash
pygeofetch sar terrain-correct S1A_IW_GRDH_...zip -o sigma0_vv_tc.tif --bbox 19.8,49.8,20.2,50.2
pygeofetch sar terrain-correct S1A_IW_GRDH_...zip -o gamma0t_vv.tif --output-type gamma0_T --mask --lia
```

## DEMs and the geoid

Terrain correction needs heights above the WGS84 ellipsoid. The Copernicus DEM, like most DEMs,
gives heights above the EGM2008 geoid; the difference is the geoid undulation N (from about
−107 m to +86 m worldwide, +40 m in central Europe). Left uncorrected it moves a
terrain-corrected pixel by about N / tan(incidence angle), roughly 60 m at 35° with N = 40 m.

```python
r = client.dem.get((19.8, 49.8, 20.2, 50.2), "dem.tif")  # ellipsoidal heights by default
r.metadata["tiles"], r.metadata["sea_filled_tiles"]
client.dem.get(bbox, "dem_egm.tif", height="orthometric")    # EGM2008 heights, as published
client.dem.to_ellipsoidal("my_dem_egm2008.tif")               # convert a DEM you already have
client.dem.geoid_undulation(20.0, 50.0)                       # N in metres (39.7)
```

* **Tiles.** `get` reads only the AOI windows of the Copernicus DEM GLO-30 Cloud-Optimized
  GeoTIFF tiles from the public AWS Open Data bucket. These are the tiles the `cop-dem-glo-30`
  collections of the Planetary Computer, Element84 and AWS providers point to; no account is
  needed. Tiles are mosaicked on their own grid and resampled once (bilinear), so values are
  continuous across tile edges. GLO-30 widens its longitude spacing at 50°, 60°, 70° and 80°
  latitude; across those boundaries the 30 m strip between the two bands is interpolated linearly
  (within 1 m of the tiles on hilly test terrain). `PYGEOFETCH_COPDEM_URL` (a template with
  `{name}`) points to a mirror or a local copy.
* **Ocean.** Tiles that do not exist are open ocean; their area is filled with sea level and listed
  in `metadata["sea_filled_tiles"]`. `missing="error"` fails instead. GLO-30 also leaves out a few
  inland tiles (some countries are only in GLO-90), so check the list near such borders.
* **Output.** A GeoTIFF in EPSG:4326, 1 arc-second by default (`resolution_deg`), with
  `bbox` widened by `buffer_deg` (0.02°), tags `UNITS=m`, `HEIGHT` and `VERTICAL_DATUM`, and a
  provenance sidecar listing the tiles and the geoid grid.
* **Geoid grid.** PROJ-data's `us_nga_egm08_25.tif` (EGM2008, 2.5′, NGA, public domain, 80.6 MB).
  It is looked for at `geoid_path=`, `$PYGEOFETCH_GEOID`, the PROJ data directories (a grid
  fetched with `projsync` is reused), then `$PYGEOFETCH_GEOID_DIR` or `~/.pygeofetch/geoid`.
  Otherwise it is downloaded there once from `cdn.proj.org` and checked before it is kept.
  `download_geoid=False` (CLI `--no-download`) fails instead, for offline machines.
* `to_ellipsoidal` expects EGM2008 heights. DEMs on EGM96 (NASADEM, SRTM) differ from EGM2008
  by up to a few metres, and a DEM tagged `HEIGHT=ellipsoidal` is refused.

From the command line:

```bash
pygeofetch dem get --bbox 19.8,49.8,20.2,50.2 -o dem.tif
pygeofetch dem geoid   # print (or download once) the geoid grid's path
```

## Provenance sidecars

Every step above (`calibrate`, `despeckle`, `multilook`, `flood_map`, `coherence`,
`preprocess.collocate`, `GRDExtractor.extract_sigma0`) and every mask a pipeline writes gets a
JSON sidecar next to its output, named `<output>.json` (`flood.tif` → `flood.tif.json`):

```json
{
  "schema": "pygeofetch.provenance/1",
  "operation": "sar.despeckle",
  "created_utc": "2026-12-10T09:30:00+00:00",
  "software": {"python": "3.12.7", "pygeofetch": "2.8.0", "numpy": "...", "rasterio": "...", "gdal": "..."},
  "parameters": {"filter": "lee", "window": 5, "num_looks": 4.4, "input_scale": "linear", ...},
  "inputs":  [{"role": "input", "path": "/abs/sigma0.tif", "size_bytes": 1234, "sha256": "..."}],
  "outputs": [{"role": "output", "path": "/abs/sigma0_lee.tif", "size_bytes": 1234, "sha256": "..."}],
  "ancillary": {}
}
```

`ancillary` holds what the step depended on besides its inputs, such as the calibration LUT and
source product for `calibrate`. The result's `metadata["provenance"]` gives the sidecar path.
Writing a sidecar never fails the step: an error is logged and reported in
`metadata["provenance_error"]`. Set `PYGEOFETCH_PROVENANCE=0` to switch sidecars off.
`pygeofetch.processing.provenance.read_sidecar(path)` loads one.

## Five real, standard SAR processing pipelines

`pygeofetch.sar.pipelines` orchestrates the atomic operations above
into five real, widely-used end-to-end workflows — because remembering
and correctly ordering the real prerequisite steps each analysis
actually needs is easy to get wrong (e.g. flood mapping on raw,
uncalibrated DN gives poor results, a real, common mistake).

Every pipeline takes a `pygeofetch.sar.SARProcessor` instance (the
standalone, backend-pluggable facade, not `client.sar`), so it works
transparently with whichever backend you configure — though the native
backend (no extra deps) is the sensible default for most use.

```python
from pygeofetch.sar import SARProcessor
from pygeofetch.sar.pipelines import standard_grd_preprocessing_pipeline

proc = SARProcessor()  # native backend
result = standard_grd_preprocessing_pipeline(proc, "s1_grd_dn.tif")

if result.success:
    print(f"Ready for analysis: {result.final_output}")
else:
    print(f"Failed: {result.error}")  # names exactly which stage failed
```

Every pipeline returns a `PipelineResult`: `success`, `final_output`,
`stages` (every real intermediate `ProcessingResult`, not just the
final one — useful for inspecting exactly what each step produced),
and `metadata` (pipeline-specific extras, like a change mask path or
pixel counts).

### `standard_grd_preprocessing_pipeline`

The real, standard Sentinel-1 GRD chain nearly every real SAR analysis
starts with: calibrate (DN → sigma0/gamma0/beta0), then despeckle — in
that order, not the reverse. Despeckling raw, uncalibrated DN conflates
backscatter with the sensor's raw digital-number scaling. `calibrate()` writes dB, and
`despeckle()` converts it to linear power for the filter (speckle is multiplicative in
power) and back to dB, so the pipeline output is dB. Pass the data's equivalent number of
looks as `despeckle_num_looks` (default 1).

```python
from pygeofetch.sar.pipelines import standard_grd_preprocessing_pipeline

result = standard_grd_preprocessing_pipeline(
    proc, "s1_grd_dn.tif", output_type="sigma0", despeckle_filter="lee",
)
```

### `flood_mapping_pipeline`

Calibrates and despeckles the flood-event image (and a pre-event
reference, if doing change-based detection) before running
`flood_map()` — enforcing the real prerequisite chain rather than
leaving it to the caller.

```python
from pygeofetch.sar.pipelines import flood_mapping_pipeline

result = flood_mapping_pipeline(
    proc, "during_flood.tif", reference_path="before_flood.tif", threshold=-15.0,
)
```

### `change_detection_pipeline`

Real, standard bi-temporal amplitude change detection: calibrate and
despeckle both dates, then flag pixels whose backscatter changed by
more than `change_threshold_db`. Since both calibrated rasters are
already in dB, the log-ratio change metric reduces to a simple
subtraction (`post_dB - pre_dB`) — real, standard math, not an
approximation.

General-purpose beyond flood mapping: burn-scar mapping, deforestation
and clear-cut detection, construction/urban change, and disaster damage
assessment (collapsed structures show a real, sharp backscatter change).

```python
from pygeofetch.sar.pipelines import change_detection_pipeline

result = change_detection_pipeline(proc, "pre.tif", "post.tif", change_threshold_db=3.0)
print(f"{result.metadata['pct_changed']}% of pixels changed")
```

### `coherence_disturbance_pipeline`

Computes interferometric coherence between two co-registered SLC
acquisitions, then flags low-coherence pixels as a real disturbance
mask. Genuinely complementary to `change_detection_pipeline` above:
that one needs GRD (amplitude) data and detects backscatter magnitude
change; this one needs SLC (phase-preserving) data and detects
phase-stability loss. Real, common uses: deforestation and selective
logging (vegetation disturbance decorrelates radar phase almost
immediately), and general surface disturbance monitoring.

```python
from pygeofetch.sar.pipelines import coherence_disturbance_pipeline

result = coherence_disturbance_pipeline(proc, "slc_pre.tif", "slc_post.tif", coherence_threshold=0.3)
```

### `bright_target_detection_pipeline`

Real, standard CA-CFAR (cell-averaging Constant False Alarm Rate)
bright-target detection: calibrate — but deliberately **do not
despeckle**, since speckle filtering would smooth away exactly the
small, bright targets this pipeline looks for — then flag pixels
significantly brighter than their real local background, estimated
from a real annulus of pixels between a guard window and a larger
background window (excluding the guard region so a target's own bright
halo doesn't inflate its own background estimate).

Real, common uses: ship/vessel detection (maritime surveillance,
illegal fishing monitoring), and more generally any small,
strongly radar-reflective object against a comparatively uniform
background (metal structures, vehicles, equipment) — a real,
complementary technique to optical detection for conditions optical
can't cover: cloud cover and night-time passes.

```python
from pygeofetch.sar.pipelines import bright_target_detection_pipeline

result = bright_target_detection_pipeline(
    proc, "scene.tif", guard_window=5, background_window=21, k_factor=3.0,
)
print(f"{result.metadata['n_candidate_target_pixels']} candidate targets")
```

## The standalone, backend-pluggable `pygeofetch.sar.SARProcessor`

```python
from pygeofetch.sar import SARProcessor

# Native backend -- always available, no extra deps, delegates to client.sar's own implementation
proc = SARProcessor()   # backend="native" by default
result = proc.despeckle("s1_vv.tif", filter="lee")

# sarxarray backend -- richer xarray/Dask-native workflow for large-scale processing
proc = SARProcessor(backend="sarxarray")
result = proc.calibrate("s1_dn.tif", output_type="sigma0")

# Range-Doppler terrain correction needs no backend (no SNAP):
result = SARProcessor().terrain_correct("S1A_IW_GRDH_...SAFE.zip")
```

| Backend | Requires | Best for |
|---|---|---|
| `"native"` (default) | Nothing extra | Despeckle, calibrate, flood map, coherence -- delegates directly to `client.sar`'s own real implementation |
| `"sarxarray"` | `pygeofetch[sar]` | xarray/Dask-native large-scale processing |
| `"ost"` | `pygeofetch[ost]` + a working SNAP install | SNAP workflows (not wired in; `terrain_correct()` is native, see [Terrain correction](#terrain-correction-range-doppler)) |

Constructing with an unrecognised `backend` raises `ValueError`
immediately, not a delayed failure on first use.
