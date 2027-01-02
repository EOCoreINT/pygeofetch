# Quick Start (5 Minutes)

The full path from nothing installed to a file on disk, using a
free, no-account provider — no login, no API key, no waiting on an
approval email.

## What you will do

This walk-through takes you from an empty environment to a scene on disk in four short steps, using a provider that needs no account so that nothing stands between you and a first result. You install the package, run a search that writes its findings to a GeoJSON file, download the best-ranked scene from that file, and check the result. Afterwards the same workflow is repeated in Python so you can see how the command line and the API map onto each other: every command in the command-line interface has a counterpart on the `PyGeoFetch` client, and they share the same query and download options.

Two ideas are worth holding on to as you read. First, search and download are separate steps. A search only returns descriptions of scenes (identifier, date, footprint, cloud cover and the list of files), which is why it is fast and why you can run it as often as you like before deciding what to download. Second, the GeoJSON results file is the hand-off between the two steps, so you can search today, review the file, and download later or on another machine. Once this works, move on to [Searching](../data-access/search.md) to learn the filters, and to [Authentication](../data-access/authentication.md) when you want providers that require a login.

## 1. Install

```bash
pip install pygeofetch
```

## 2. Search

```bash
pygeofetch search run \
  --bbox "-74.1,40.6,-73.7,40.9" \
  --start-date 2024-01-01 \
  --end-date 2024-03-01 \
  --cloud-cover 0-10 \
  --providers aws_earth \
  --output results.geojson
```

This searches AWS Earth's open Sentinel-2 archive and writes a real
GeoJSON results file rather than just printing to the terminal.

## 3. Download

```bash
pygeofetch download run \
  --from-search results.geojson \
  --output ./data/ \
  --max-items 1
```

Reads that same file and downloads the top-ranked scene.

## 4. Verify

```bash
ls -la ./data/
```

A Sentinel-2 scene, on disk, ready to open in QGIS or load with
rasterio.

## In Python

The same idea in Python, step by step. This example goes one step further and ends with a vegetation map of Central Park,
New York. It uses `element84`, which needs no account. Every output below comes from a real run.
The last steps also need two common packages: `pip install rasterio matplotlib`.

Start the client. `log_level="WARNING"` hides the routine messages.

```{code-block} python
:class: gf-in

from pygeofetch import PyGeoFetch
from pygeofetch.models import SearchQuery

client = PyGeoFetch(log_level="WARNING")
```

Search for clear Sentinel-2 scenes in May and June 2024. The best ones come first.

```{code-block} python
:class: gf-in

area = (-73.985, 40.760, -73.945, 40.805)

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
  ✓  element84                       24 scenes   1.3s
┌────────────────────────────────────────────┬────────────┬────────────────┬────────┬─────────┬──────────────┬─────────────┬───────┬───────┬──────────────────────┐
│                  SCENE ID                  │    DATE    │   SATELLITE    │ CLOUD  │ PRODUCT │ POLARISATION │    PASS     │ ORBIT │ SCORE │       PROVIDER       │
├────────────────────────────────────────────┼────────────┼────────────────┼────────┼─────────┼──────────────┼─────────────┼───────┼───────┼──────────────────────┤
│ S2B_18TWL_20240524_0_L2A                   │ 2024-05-24 │ sentinel-2b    │ 0%     │ —       │ —            │ —           │ —     │ 0.80  │ element84            │
│ S2A_18TWL_20240628_0_L2A                   │ 2024-06-28 │ sentinel-2a    │ 3%     │ —       │ —            │ —           │ —     │ 0.79  │ element84            │
│ S2A_18TWL_20240618_0_L2A                   │ 2024-06-18 │ sentinel-2a    │ 5%     │ —       │ —            │ —           │ —     │ 0.78  │ element84            │
└────────────────────────────────────────────┴────────────┴────────────────┴────────┴─────────┴──────────────┴─────────────┴───────┴───────┴──────────────────────┘
  3 scenes found  ·  1.3s
```

The archive returned 24 scenes, and 3 of them are under the 10 % cloud limit. The result is a normal Python list. Look at
the first scene:

```{code-block} python
:class: gf-in

best = scenes[0]
best.id, best.datetime.date(), best.cloud_cover
```

```{code-block} text
:class: gf-out

('S2B_18TWL_20240524_0_L2A', datetime.date(2024, 5, 24), 0.365695)
```

Read only the red and near infrared bands, and only inside the area. This saves downloading the whole scene.

```{code-block} python
:class: gf-in

files = client.stream(best, bbox=area, destination="data", bands=["red", "nir"])[0]
for path in files.output_paths:
    print(path.name, f"{path.stat().st_size / 1024:.0f} KB")
```

```{code-block} text
:class: gf-print

S2B_18TWL_20240524_0_L2A_red.tif 272 KB
S2B_18TWL_20240524_0_L2A_nir.tif 292 KB
```

Compute the vegetation index (NDVI):

```{code-block} python
:class: gf-in

red, nir = files.output_paths
ndvi = client.indices.ndvi(red=red, nir=nir, output="ndvi.tif")
ndvi.success, ndvi.output_path
```

```{code-block} text
:class: gf-out

(True, PosixPath('ndvi.tif'))
```

Draw it. Central Park stands out in green between the streets of Manhattan.

```{code-block} python
:class: gf-in

import matplotlib.pyplot as plt
import rasterio

with rasterio.open("ndvi.tif") as src:
    image = src.read(1, masked=True)

plt.figure(figsize=(6, 6))
plt.imshow(image, cmap="RdYlGn", vmin=-0.2, vmax=0.9)
plt.colorbar(label="NDVI", shrink=0.8)
plt.axis("off");
```

```{image} /_static/img/examples/quickstart-6.webp
:class: gf-shot
:alt: Figure drawn by example 6
```

To get the original files of a whole scene instead, use
`client.download(scenes[:1], destination="data")`. See [Downloading](../data-access/download.md) and
[Streaming](../data-access/streaming.md).

## What's next

- **See it on a map first** — before committing to a download, view
 footprints and hover for scene details. See
 [MapViewer](../visualization/mapviewer.md).
- **Compute something** — NDVI, water indices, burn severity, and more,
 one line each. See [Spectral Indices](../processing/optical/spectral-indices.md).
- **Skip cloudy/off-target scenes automatically** — a configurable
 pre-download quality gate for optical imagery. See
 [Optical Data Validation & Preflight](../data-access/optical-validation.md).
- **Working with SAR/Sentinel-1?** Despeckling, calibration, and the
 full InSAR chain are different from optical workflows. See
 [SAR Processing](../processing/sar-insar/sar.md) or [InSAR Processing](../processing/sar-insar/insar.md).
- **Doing this on a schedule?** Turn a one-off search into a repeatable
 pipeline. See [Pipelines & Batch Processing](../workflows/pipelines.md).
- **Something went wrong?** Auth errors, timeouts, zero results,
 keyring issues on Docker/SSH. See [Error Handling & Resilience](../reference/error-handling.md).
