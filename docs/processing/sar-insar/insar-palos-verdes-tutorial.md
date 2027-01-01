# Complete Worked Example: Portuguese Bend Landslide

This page follows one real run from the first search to a displacement time series checked against GPS. The site is the Portuguese Bend landslide complex in Rancho Palos Verdes, California, a slope moving more than a metre a year. Everything is done with pygeofetch: Sentinel-1 and NISAR, both passes, no SNAP and no ISCE.

:::{figure} /_static/img/palos_rate_map.png
:alt: NISAR ascending line-of-sight rate over the Portuguese Bend landslide complex, with the moving area outlined and the city's GPS points

<span class="gf-tag real">Real</span> NISAR ascending line-of-sight rate, 16 June to 19 November 2026, relative to a stable ridge (▲). Red is motion away from the satellite. The black outline is the moving area found in the data; the dots are the City of Rancho Palos Verdes' GPS points.
:::

:::{tip}
The complete notebook, with every output and figure, is on GitHub: [palos-verdes-landslide-cs](https://github.com/appiahkubis14/palos-verdes-landslide-cs). The code on this page is taken from it and shortened; the notebook is the version that runs.
:::

## The question, and why it is hard

The Portuguese Bend complex reactivated after the wet winters of 2022 to 2024 and has cut roads, utilities and homes. In May 2026 the city reported about 1.2 inches per week (roughly 1.6 m per year) for Portuguese Bend, towards the sea. Three things make it a hard radar target:

- **Speed.** A 12-day Sentinel-1 pair can show at most about 0.42 m/yr of line-of-sight motion before neighbouring pixels become ambiguous (a quarter of the 5.5 cm wavelength per pair). The slide is faster. NISAR's L-band, with a 24 cm wavelength, raises the limit to about 1.8 m/yr.
- **Vegetation.** Scrub-covered slopes lose C-band coherence within days; L-band keeps it longer.
- **Direction.** The slide moves mostly south. Near-polar radar orbits see north-south motion poorly, so both passes and both sensors are needed.

## Results at a glance

| | |
|---|---|
| Data | 63 NISAR GUNW products (23 pairs used after one version per pair); 83 Sentinel-1 SLC products in the archive, 31 already on the drive |
| Interferograms | Sentinel-1: 34 ascending and 26 descending; NISAR: 11 ascending and 12 descending |
| Moving area, found in the data | **2.44 km²** between Abalone Cove and Portuguese Bend |
| NISAR ascending (looks west), line of sight | typical **−0.46 m/yr**, fastest 5% **−1.08 m/yr**; −20.7 cm typical and −47.5 cm fastest in five months |
| NISAR descending (looks east), line of sight | typical −0.27 m/yr, fastest 5% −0.72 m/yr |
| Noise on stable ground | 1.2 cm (ascending) and 1.0 cm (descending), 1σ at the end of the series |
| Against city GPS, with vertical motion (72 points) | correlation **r = 0.92** (ascending) and **0.90** (descending); RMS difference 0.13 and 0.08 m/yr |
| Against city GPS, horizontal motion only (101 points) | correlation r = 0.92 (ascending) and 0.79 (descending); RMS difference 0.12 and 0.17 m/yr |

Rates are along each radar's line of sight, relative to stable ground; negative means away from the satellite.

## The chain

| Stage | What pygeofetch does | Section below |
|---|---|---|
| 1 | Find NISAR GUNW products at ASF, keep one track and frame per pass, download only what is missing | [NISAR products](#stage-1-nisar-gunw-products) |
| 2 | List the Sentinel-1 archives on the drive, search the Copernicus archive, keep one track per pass and one product per date | [Sentinel-1 scenes](#stage-2-sentinel-1-scenes-on-the-drive-and-in-the-archive) |
| 3 | Fetch precise orbits; download and check the Copernicus 30 m DEM | [Orbits and DEM](#stage-3-precise-orbits-and-the-dem) |
| 4 | Form Sentinel-1 interferograms in batches, deleting downloaded scenes once their pairs are saved | [Interferograms](#stage-4-sentinel-1-interferograms-with-streaming-clean-up) |
| 5 | Put all four geometries on one map grid | [One map](#stage-5-four-geometries-on-one-map) |
| 6 | Build a NISAR time series from the products' unwrapped phase; find the moving area | [Time series](#stage-6-a-nisar-time-series-and-the-moving-area) |
| 7 | Check against the city's GPS, projected into each line of sight | [GPS check](#stage-7-checking-against-gps) |

## Setup

```bash
pip install "pygeofetch[geo,insar]" h5py pandas matplotlib openpyxl
```

Two accounts are needed: the [Copernicus Data Space](https://dataspace.copernicus.eu/) for Sentinel-1 and [NASA Earthdata](https://urs.earthdata.nasa.gov/) for NISAR at ASF (approve the ASF and NISAR applications in your Earthdata profile once). pygeofetch stores them encrypted on your machine; they never appear in the notebook. See [Authentication](../../data-access/authentication.md).

```python
from pathlib import Path
from getpass import getpass

from pygeofetch import PyGeoFetch
from pygeofetch.insar import archive, nisar

BBOX = (-118.405, 33.715, -118.315, 33.785)       # the complex, the coast and stable hills to the north
START, END = "2026-06-17", "2026-11-10"
REFERENCE_LONLAT = (-118.372, 33.772)             # a stable ridge north of the complex

WORK_DIR = Path("palos_verdes_work")
NISAR_DIR = WORK_DIR / "nisar"

client = PyGeoFetch()
# once per machine:
# client.add_credentials("copernicus", username=input("user: "), password=getpass("password: "))
# client.add_credentials("alaska_satellite_facility", username=input("Earthdata user: "), password=getpass("password: "))
```

## Stage 1: NISAR GUNW products

GUNW products are geocoded interferograms made by the NISAR project: one file per pair of consecutive acquisitions (12 days, 24 across a gap) on a 20 m UTM grid, with the unwrapped phase at 80 m. NISAR looks left and Sentinel-1 right, so Sentinel-1 ascending and NISAR descending look east, Sentinel-1 descending and NISAR ascending look west: four directions in all.

```python
from collections import Counter

from pygeofetch.models.download_task import DownloadOptions
from pygeofetch.models.search_query import BoundingBox, SearchQuery

aoi = BoundingBox(min_lon=BBOX[0], min_lat=BBOX[1], max_lon=BBOX[2], max_lat=BBOX[3])
gunw = client.search(SearchQuery(
    bbox=aoi, start_date=START, end_date=END, max_results=2000,
    provider_filters={"alaska_satellite_facility": {"api_params": {
        "dataset": "NISAR", "processingLevel": "GUNW", "productionConfiguration": "PR"}}},
), providers=["alaska_satellite_facility"])

def key(item):
    d = str(archive.item_property(item, "flightDirection") or "?").upper()[:1]
    return d, archive.item_property(item, "pathNumber"), archive.item_property(item, "frameNumber")

counts = Counter(key(i) for i in gunw)
for d in ("A", "D"):
    best = next(k for k, _ in counts.most_common() if k[0] == d)     # the track and frame with most pairs
    on_disk = {p.stem for p in NISAR_DIR.rglob("NISAR_L2_*GUNW*.h5")}
    to_get = [i for i in gunw if key(i) == best and not any(n.startswith(str(i.id).removesuffix(".h5")) for n in on_disk)]
    client.download(to_get, destination=NISAR_DIR, options=DownloadOptions(parallel=4, resume=True))
```

**In this run.** 63 GUNW products were found in 0.9 seconds. Ascending track 34, frame 19 and descending track 13, frame 71 were kept. ASF also holds reprocessed versions of some pairs; [`nisar.latest_per_pair`](insar.md#nisar-gunw-products) keeps one per pair, leaving 11 ascending and 12 descending pairs (17 duplicate versions left out). Re-running downloads only missing or broken files.

## Stage 2: Sentinel-1 scenes on the drive and in the archive

Archives already on a drive are used in place and are never deleted. [`archive.inventory_archives`](insar.md#archives-on-a-drive) reads each one's track from its own manifest, which is correct for Sentinel-1C and 1D as well; a truncated archive is listed and never used. One archive search then lists every acquisition of the period, and per pass one track is kept with one product per date.

```python
from pygeofetch.insar.extraction import SLCExtractor

MARGIN = 0.02                                                   # form interferograms over the area plus ~2 km
form = (BBOX[0] - MARGIN, BBOX[1] - MARGIN, BBOX[2] + MARGIN, BBOX[3] + MARGIN)
form_bbox = BoundingBox(min_lon=form[0], min_lat=form[1], max_lon=form[2], max_lat=form[3])
centre = (0.5 * (BBOX[0] + BBOX[2]), 0.5 * (BBOX[1] + BBOX[3]))
extractor = SLCExtractor(polarisation="VV")

local = archive.inventory_archives([Path("/path/to/drive")])
items = client.search(SearchQuery(bbox=form_bbox, start_date=START, end_date=END, product_type="SLC",
                                  satellites=["Sentinel-1A", "Sentinel-1C", "Sentinel-1D"], max_results=3000),
                      providers=["copernicus"])

S1 = {}
for name, pass_ in (("CA", "ASCENDING"), ("CD", "DESCENDING")):
    sel = archive.select_track(items, pass_, form)            # the track with most dates covering the area
    in_period = [a for a in local if START <= a.date <= END]
    on_drive = archive.one_per_date(in_period, sel.track, covers=lambda p: extractor.covers(p, *centre))
    S1[name] = {"track": sel.track, "search": sel.items, "on_drive": on_drive}
```

**In this run.** 31 archives were on the drive; the Copernicus search returned 83 products in 2.4 seconds. The run used the drive scenes only (`DOWNLOAD_MISSING = False`): 19 ascending dates and 12 descending dates, from Sentinel-1C and 1D.

## Stage 3: Precise orbits and the DEM

Each pixel's range-Doppler geometry is computed from a precise orbit. ESA publishes them about 20 days after acquisition, so the newest dates may not have one yet: those dates are left out rather than processed with a weaker orbit. The DEM must cover the whole area, or topography stays in the phase beyond its edge.

```python
from pygeofetch.core.orbits import fetch_orbit_file

for st in S1.values():
    st["orbits"] = {}
    for d, a in st["on_drive"].items():
        f = fetch_orbit_file(product_name=a.name, output_dir=str(WORK_DIR / "orbits"), orbit_type="precise")
        if f:
            st["orbits"][d] = f
    st["dates"] = sorted(st["orbits"])

dem_items = client.search(SearchQuery(bbox=form_bbox), providers=["opentopography"])
cop30 = next(r for r in dem_items if (r.properties or {}).get("dem_type") == "COP30")
dem = client.download([cop30], destination=WORK_DIR / "dem")[0].output_path
```

**In this run.** Every date had a precise orbit (19 of 19 ascending, 12 of 12 descending). The Copernicus 30 m DEM covered 99.8% of the processing area; its no-data over the sea was set to 0 m so the sea does not leave holes in the geometry.

## Stage 4: Sentinel-1 interferograms with streaming clean-up

Pairs are formed between dates of the same satellite (12 and 24 days), because mixed-satellite pairs suffer from burst-timing offsets. They are processed in batches; with streaming clean-up, pygeofetch deletes a downloaded input only after every pair that uses it has been saved and verified, and never a file listed in `keep_inputs`. See [Campaign tools](insar.md#pairs-and-batches-with-streaming-clean-up).

```python
from pygeofetch.insar import InterferogramGenerator

gen = InterferogramGenerator(coherence_window=5, esd_enabled=True, esd_field=True,
                             use_real_burst_processing=True, remove_flat_earth_phase=True)
common = dict(dem=str(dem), looks_azimuth=2, looks_range=8, apply_goldstein_filter=False,
              aoi_bbox=form_bbox, crop_after_deburst=True)

for name, st in S1.items():
    sat = {d: st["on_drive"][d].satellite for d in st["dates"]}
    pairs = archive.plan_pairs(st["dates"], sat, mode="same_satellite", n_same=2)
    for batch in archive.plan_batches(pairs, dates_per_batch=6):
        specs = [...]          # per pair: the extracted sub-swaths, the archives and the orbit files
        gen.process_pairs(specs, WORK_DIR / f"ifg_{name}", resume=True,
                          streaming_cleanup=True, keep_inputs=[a.path for a in st["on_drive"].values()],
                          **common)
```

Each saved pair records a fingerprint of how it was made (pygeofetch version, generator settings, arguments). On a re-run, a pair whose fingerprint matches is skipped before any data is read; a pair made differently is listed with the reason and formed again.

**In this run.** One sub-swath per pass (IW1 ascending, IW3 descending): 32 ascending pairs over 19 dates and 18 descending pairs over 12 dates, all already formed by an earlier run and therefore skipped. Together with earlier pairs, 34 ascending and 26 descending interferograms were on disk.

## Stage 5: Four geometries on one map

Sentinel-1 interferograms are in radar geometry; NISAR products are on a UTM grid. [`MapGrid`](insar.md#one-map-grid-for-every-sensor) puts both on one longitude-latitude grid: each Sentinel-1 pixel is placed with its pair's own saved geometry at the DEM height (`interferogram_pixels`), each NISAR pixel with its UTM coordinates (`nisar.read_gunw_wrapped`), and the wrapped phase is averaged as phasors.

```python
from pygeofetch.insar import MapGrid, interferogram_pixels, aliasing_limit_m_per_yr

grid = MapGrid(BBOX, spacing_m=60)
s1 = grid.bin(interferogram_pixels(WORK_DIR / "ifg_CA" / "2026-09-26_2026-10-08", dem), sign=-1)

files = nisar.latest_per_pair(nisar.select_gunw(sorted(NISAR_DIR.rglob("*.h5")), "A", 34, 19)[1])
l_band = grid.bin(nisar.read_gunw_wrapped(files[-1], BBOX), sign=-1)

aliasing_limit_m_per_yr(0.0555, 12)     # 0.42 m/yr for a 12-day Sentinel-1 pair
aliasing_limit_m_per_yr(0.2413, 12)     # 1.84 m/yr for NISAR
```

:::{figure} /_static/img/palos_phase_coherence.jpg
:alt: Top row, one interferogram for each of Sentinel-1 ascending, Sentinel-1 descending, NISAR ascending and NISAR descending; bottom row, the mean coherence of each

<span class="gf-tag real">Real</span> Top: one interferogram per geometry from the same weeks; one colour cycle is 2.8 cm of line-of-sight motion for Sentinel-1 and 12.1 cm for NISAR. Bottom: mean coherence over all pairs of each geometry; brighter means a steadier signal. The outline is the moving area. Inside it NISAR shows a clean patch, while the Sentinel-1 phase is broken up. In the Sentinel-1 ascending pair shown, the phase is also noise across the whole southern part of the scene, not only on the slide.
:::

| Geometry | Dates | Pairs | Median coherence on land | 12-day aliasing limit (line of sight) |
|---|---|---|---|---|
| Sentinel-1 ascending | 20 | 34 | 0.51 | 0.42 m/yr |
| Sentinel-1 descending | 16 | 26 | 0.48 | 0.42 m/yr |
| NISAR ascending | 12 | 11 | 0.68 | 1.84 m/yr |
| NISAR descending | 13 | 12 | 0.71 | 1.84 m/yr |

:::{figure} /_static/img/palos_coherence_time.png
:alt: Median coherence of every pair on the moving area and on stable ground, for all four geometries

<span class="gf-tag real">Real</span> Median coherence of every pair, on the moving area (left) and on stable ground (right), at each pair's middle date. Lines join the 12-day pairs. NISAR stays between about 0.6 and 0.7 on the slide; Sentinel-1 is lower and drops below 0.3 in two ascending pairs.
:::

The coherence alone does not rule Sentinel-1 out: its median on the slide is still 0.46 to 0.51. What rules it out is the speed: the slide moves faster than a 12-day C-band pair can resolve, so Sentinel-1 is used for the maps and the coherence comparison, not for displacement.

## Stage 6: A NISAR time series and the moving area

Every GUNW product includes the phase unwrapped by the NISAR processor (80 m, with *connected components*: areas within which the unwrapping is consistent). pygeofetch only reads it ([`nisar.read_gunw_unwrapped`](insar.md#nisar-gunw-products)), references each pair to the stable ridge, and sums the longest unbroken chain of pairs with its SBAS solver.

```python
import numpy as np
from pygeofetch.insar.timeseries import InterferogramPair, SBASTimeSeries

tgrid = MapGrid(BBOX, spacing_m=80)
pairs = []
for f in files:
    u = nisar.read_gunw_unwrapped(f, BBOX)
    ref = within_m(u.lon, u.lat, REFERENCE_LONLAT, 300)          # your helper: pixels within 300 m of the ridge
    comp = np.bincount(u.components[ref & np.isfinite(u.unwrapped)]).argmax()
    same = (u.components == comp) & np.isfinite(u.unwrapped)     # the reference's connected component only
    phase, _ = tgrid.bin_values(u.lon, u.lat, np.where(same, u.unwrapped - np.median(u.unwrapped[ref & same]), np.nan))
    coh, _ = tgrid.bin_values(u.lon, u.lat, np.where(same, u.coherence, np.nan))
    m = nisar.GUNWName.parse(f)
    pairs.append(InterferogramPair(m.reference_date, m.secondary_date, -phase, coh, 0.0))   # + = towards

ref_cell = (row, col)    # a cell of the reference disc with a usable value in every pair
ts = SBASTimeSeries(wavelength_m=u.wavelength_m).invert(
    pairs, coherence_threshold=0.3, correct_unwrap=False, correct_dem=False, reference_pixel=ref_cell)
ts.displacement          # metres, line of sight, per date
ts.velocity              # m/yr
```

**Sign.** Positive phase in GUNW products is an increase of range, motion away from the satellite (the convention MintPy uses too); the code flips it so that positive means towards. The notebook checks this: NISAR ascending looks west, so a slope sliding seaward and downward must move away from it, and it does.

**The moving area comes from the data.** A cell belongs to it when its total displacement in either pass exceeds four times the scatter of stable ground; isolated specks are removed. The place names are only labels.

:::{figure} /_static/img/palos_displacement.png
:alt: NISAR ascending displacement over time for the moving area, its fastest 5 percent, and the stable reference

<span class="gf-tag real">Real</span> NISAR ascending, June to November 2026: the typical moving cell, the fastest 5%, and the stable reference. The grey band is ±2σ of the scatter on stable ground, so anything outside it is motion, not noise.
:::

:::{figure} /_static/img/palos_timeseries_both_passes.png
:alt: Line-of-sight rate maps and time series for NISAR ascending and descending

<span class="gf-tag real">Real</span> Both passes. Ascending looks west, so seaward and downward motion both move the ground away from it. Descending looks east: the westward part moves the ground towards it and the downward part away, so the two partly cancel. An ascending signal about twice the descending one is what a slide moving south-west and down produces.
:::

| | NISAR ascending | NISAR descending |
|---|---|---|
| Pairs in the chain | 11 (12 dates) | 12 (13 dates) |
| Unwrapped and wrapped layers agree | 100% of cells | 100% of cells |
| Moving area, typical rate | −0.46 ± 0.01 m/yr | −0.27 ± 0.01 m/yr |
| Moving area, fastest 5% | −1.08 m/yr | −0.72 m/yr |
| Abalone Cove part / Portuguese Bend part | −0.53 / −0.28 m/yr | −0.15 / −0.19 m/yr |
| Stable reference, total change | −0.3 cm | −0.5 cm |
| Scatter on stable ground at the end | 1.2 cm | 1.0 cm |

## Stage 7: Checking against GPS

The City of Rancho Palos Verdes surveys GPS points on the landslide and publishes them as an Excel workbook ([Landslide Surveys](https://www.rpvca.gov/1426/Landslide-Surveys)). A radar sees one line of sight; a GPS point measures east, north and up. So each point's measured motion is **projected into each satellite's line of sight**, with the viewing geometry stored in the NISAR product, and compared with the NISAR rate in the point's cell over the same weeks. No assumption about the slide's direction is needed.

```python
los = nisar.read_gunw_los(files[0], lon, lat, height)       # unit vector from the ground to the satellite
predicted = los.east * v_east + los.north * v_north + los.up * v_up      # m/yr, + towards the satellite
```

The notebook downloads the city's workbook, reads it whatever its layout (coordinates per survey, or movements per period), converts the State Plane coordinates, and fits each point's rate over the surveys that span the NISAR period. The reader is part of the notebook, not of pygeofetch.

:::{figure} /_static/img/palos_gps.png
:alt: NISAR rate map with GPS points coloured by their predicted rate and arrows of horizontal motion, and the scatter of predicted against measured rates for both passes

<span class="gf-tag real">Real</span> Left: NISAR ascending rate, with each GPS point coloured by the rate the GPS predicts for the same line of sight (a point that disappears into its background agrees); arrows show GPS horizontal motion. Right: GPS prediction against NISAR for every point and both passes; on the dashed line they agree exactly.
:::

| | Points | Correlation r | Median NISAR − GPS | RMS difference | Slope NISAR / GPS |
|---|---|---|---|---|---|
| NISAR ascending | 101 | 0.92 | −0.03 m/yr | 0.12 m/yr | 1.00 |
| NISAR descending | 101 | 0.79 | −0.09 m/yr | 0.17 m/yr | 1.12 |

A GPS point is a monument; a radar cell is 80 m of ground, so points on block edges and scarps agree less. In this table and figure the predictions use horizontal motion only, because the notebook did not read the workbook's vertical movement.

**Adding the vertical.** A second notebook, [`gps_vertical_test.ipynb`](https://github.com/appiahkubis14/palos-verdes-landslide-cs/blob/main/gps_vertical_test.ipynb), adds each point's vertical rate, which is available for 72 of the 101 points:

| Same 72 points | | Correlation r | RMS difference | Slope NISAR / GPS |
|---|---|---|---|---|
| Horizontal only | NISAR ascending | 0.91 | 0.11 m/yr | 0.99 |
| Horizontal only | NISAR descending | 0.70 | 0.14 m/yr | 0.99 |
| With vertical | NISAR ascending | 0.92 | 0.13 m/yr | 0.76 |
| With vertical | NISAR descending | **0.90** | 0.08 m/yr | 0.82 |

:::{figure} /_static/img/palos_gps_vertical.png
:alt: NISAR line-of-sight rate against the GPS prediction including vertical motion, for 72 points, ascending and descending

<span class="gf-tag real">Real</span> NISAR against GPS with vertical motion included, for the 72 points that have it: ascending (left) and descending (right). On the dashed line they agree exactly. Colours show each point's horizontal speed.
:::

The descending correlation rises from 0.70 to 0.90 on the same points, and its RMS difference falls by almost half. The ascending pass hardly changes in correlation, and both slopes drop below 1: in the ascending pass NISAR reads about 17% less than GPS at the fastest points.

## Outputs

The notebook writes every figure to `figures/` and every number to `results/case_palos_verdes_pygeofetch.json`, with a plain-language reading of them in `results/case_palos_verdes_pygeofetch.md`. Account names are logged in shortened form and paths relative to the data folder, so the outputs can be shared.

## What this shows, and what it does not

- The rates are along each radar's line of sight, relative to one stable point. They are part of the slide's motion, not its full speed: both satellites see little north-south movement.
- The unwrapping is NISAR's own. Where the slide moves faster than about 1.8 m/yr along the line of sight, or splits into separate connected components, cells are left blank rather than guessed.
- Troposphere is not removed by default (`TS_APPLY_TROPOSPHERE` subtracts the products' own screen with [`nisar.troposphere_phase`](insar.md#nisar-gunw-products)), and tides are not removed.
- NISAR products before 21 October 2026 are provisional.
- Errors of single pairs add up along the chain; one missing pair breaks it, and the notebook then uses the longest unbroken chain.

## See also

- [Case studies](../../workflows/case-studies.md#portuguese-bend-landslide-sentinel-1-and-nisar-palos-verdes-2026) for a summary of this run next to the other studies.
- [InSAR processing](insar.md) for the campaign tools, NISAR readers and the map grid used here.
- The notebook: [github.com/appiahkubis14/palos-verdes-landslide-cs](https://github.com/appiahkubis14/palos-verdes-landslide-cs)
