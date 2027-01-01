<div align="center">

# pygeofetch

**Search, check, download and process satellite data from many providers, with one Python API and one command line.**

[![PyPI](https://img.shields.io/pypi/v/pygeofetch?label=PyPI)](https://pypi.org/project/pygeofetch/)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/pygeofetch?label=conda-forge)](https://anaconda.org/conda-forge/pygeofetch)
[![Python](https://img.shields.io/pypi/pyversions/pygeofetch?label=Python)](https://pypi.org/project/pygeofetch/)
[![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)](https://pypi.org/project/pygeofetch/)
[![Status](https://img.shields.io/pypi/status/pygeofetch)](https://pypi.org/project/pygeofetch/)

[![Tests](https://github.com/EOCoreINT/pygeofetch/actions/workflows/tests.yml/badge.svg)](https://github.com/EOCoreINT/pygeofetch/actions/workflows/tests.yml)
[![conda package](https://github.com/EOCoreINT/pygeofetch/actions/workflows/conda.yml/badge.svg)](https://github.com/EOCoreINT/pygeofetch/actions/workflows/conda.yml)
[![Docs](https://readthedocs.org/projects/pygeofetch/badge/?version=latest)](https://pygeofetch.readthedocs.io/en/latest/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/EOCoreINT/pygeofetch/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22086779.svg)](https://doi.org/10.5281/zenodo.22086779)

[![Downloads](https://static.pepy.tech/badge/pygeofetch)](https://pepy.tech/project/pygeofetch)
[![GitHub stars](https://img.shields.io/github/stars/EOCoreINT/pygeofetch?style=flat)](https://github.com/EOCoreINT/pygeofetch/stargazers)
[![Contributors](https://img.shields.io/github/contributors/EOCoreINT/pygeofetch)](https://github.com/EOCoreINT/pygeofetch/graphs/contributors)
[![Last commit](https://img.shields.io/github/last-commit/EOCoreINT/pygeofetch)](https://github.com/EOCoreINT/pygeofetch/commits/main)
[![Open issues](https://img.shields.io/github/issues/EOCoreINT/pygeofetch)](https://github.com/EOCoreINT/pygeofetch/issues)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen)](https://github.com/EOCoreINT/pygeofetch/blob/main/CONTRIBUTING.md)

**Sensors**

[![Sentinel-1](https://img.shields.io/badge/Sentinel--1-0f766e)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![NISAR](https://img.shields.io/badge/NISAR-0f766e)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![ALOS](https://img.shields.io/badge/ALOS-0f766e)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![Sentinel-2](https://img.shields.io/badge/Sentinel--2-1d4ed8)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![Sentinel-3](https://img.shields.io/badge/Sentinel--3-1d4ed8)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![Landsat](https://img.shields.io/badge/Landsat-1d4ed8)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![MODIS](https://img.shields.io/badge/MODIS-1d4ed8)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![CBERS](https://img.shields.io/badge/CBERS-1d4ed8)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![GOES](https://img.shields.io/badge/GOES-1d4ed8)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![PlanetScope](https://img.shields.io/badge/PlanetScope-b45309)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![WorldView](https://img.shields.io/badge/WorldView-b45309)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![Pleiades](https://img.shields.io/badge/Pleiades-b45309)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)
[![SPOT](https://img.shields.io/badge/SPOT-b45309)](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html)

[Installation](#installation) · [Quick start](#quick-start) · [Case studies](#case-studies) · [Providers](#providers) · [Documentation](https://pygeofetch.readthedocs.io/en/latest/)

</div>

## Why pygeofetch

Satellite data are spread across many archives, each with its own login, query interface and file format. The most expensive mistakes are often found only after downloading: a Sentinel-1 stack that mixes tracks, a date that covers part of the area, an optical scene full of cloud.

Tools such as EODAG, pystac-client and asf_search unify search and download. SNAP, ISCE2, MintPy and ASF HyP3 process data once the right inputs are in hand. pygeofetch covers the path between them, from an area of interest to a checked, consistent set of inputs and a first result:

- **One search across providers**, with STAC-style results.
- **Checks before download**: area coverage, track and date consistency, burst compatibility and cloud cover. Each check reports what it removed and why.
- **Reliable downloads**: parallel, resumable and checksum-verified.
- **Processing in Python**: optical corrections and spectral indices, radar flood mapping, and Sentinel-1 InSAR from orbits to SBAS time series, with no SNAP or ISCE installation.

## Installation

Requires Python 3.10 or later.

```bash
pip install pygeofetch                       # search and download
pip install "pygeofetch[geo]"                # + raster and vector processing
pip install "pygeofetch[geo,insar]"          # + InSAR
```

Or from conda-forge:

```bash
conda create -n pygeofetch -c conda-forge python=3.12 pygeofetch
conda activate pygeofetch
```

The conda package holds the search and download core. The [installation guide](https://pygeofetch.readthedocs.io/en/latest/getting-started/installation.html) lists the libraries to add for processing and InSAR, and every optional extra. Run `pygeofetch doctor` to check your setup.

## Quick start

**Python**

```python
from pygeofetch import PyGeoFetch
from pygeofetch.models.download_task import DownloadOptions
from pygeofetch.models.search_query import BoundingBox, SearchQuery

client = PyGeoFetch()

query = SearchQuery(
    bbox=BoundingBox.from_string("-74.1,40.6,-73.7,40.9"),
    start_date="2024-06-01",
    end_date="2024-06-30",
    cloud_cover_max=20,
)
scenes = client.search(query, providers=["planetary_computer", "aws_earth"])   # no account needed

client.download(scenes[:1], destination="./data/", options=DownloadOptions(parallel=4))
```

**Command line**

```bash
pygeofetch search run --bbox "-74.1,40.6,-73.7,40.9" --start-date 2024-06-01 --end-date 2024-06-30 \
    --providers aws_earth --output results.geojson
pygeofetch download run --from-search results.geojson --output ./data/
```

**A consistent Sentinel-1 stack for InSAR**

```python
from pygeofetch.insar import search_and_select_consistent_stack

aoi = BoundingBox(min_lon=18.40, min_lat=50.05, max_lon=18.80, max_lat=50.25)
scenes, report = search_and_select_consistent_stack(
    client, aoi, start_date="2017-04-01", end_date="2017-12-31"
)
print(report)   # the chosen track, the dates kept, and what was dropped and why
```

Next: the [quick start guide](https://pygeofetch.readthedocs.io/en/latest/getting-started/quickstart.html), the [command reference](https://pygeofetch.readthedocs.io/en/latest/reference/cli-commands.html) and [scheduled YAML pipelines](https://pygeofetch.readthedocs.io/en/latest/workflows/pipelines.html).

## Case studies

| Flood: Storm Daniel, Thessaly (2023) | Landslide: Portuguese Bend, California (2026) |
|:---:|:---:|
| <img src="https://raw.githubusercontent.com/EOCoreINT/storm-daniel-thessaly-flood/HEAD/figures/fig_09_before_after.png" width="420" alt="Sentinel-1 backscatter over Thessaly before and after Storm Daniel, with new water in red"> | <img src="https://raw.githubusercontent.com/appiahkubis14/palos-verdes-landslide-cs/main/figures/share_rate_map.png" width="360" alt="NISAR line-of-sight rate over the Portuguese Bend landslide, with the moving area outlined"> |
| Sentinel-1 before and after the storm. Red: new water. | NISAR line-of-sight rate. Red: moving away from the satellite. |
| [Notebook and results](https://github.com/EOCoreINT/storm-daniel-thessaly-flood) | [Notebook and results](https://github.com/appiahkubis14/palos-verdes-landslide-cs) |

**Flood.** pygeofetch mapped 386.7 km² of flood water on 7 September 2023. Against the Copernicus EMS map made three days later, precision is 0.93 and recall 0.47: almost everything mapped as flood is confirmed, but about half of the Copernicus flood is missed.

**Landslide.** The moving area covers 2.44 km², and its fastest parts moved 48 cm away from the satellite in five months. Against 72 city GPS points with vertical motion, the correlation is 0.92 (ascending) and 0.90 (descending).

Methods, limits and more studies are in the [documentation](https://pygeofetch.readthedocs.io/en/latest/workflows/case-studies.html).

## Providers

pygeofetch has connectors for 22 providers, including:

| Access | Providers |
|---|---|
| **No account** | Microsoft Planetary Computer, AWS Earth Search, Element 84, NOAA Big Data, JAXA Earth, INPE CBERS, any OGC GeoServer |
| **Free or paid account** | Copernicus Data Space, USGS, NASA Earthdata, Alaska Satellite Facility, OpenTopography, Google Earth Engine, Sentinel Hub, Planet, Maxar, Airbus OneAtlas |

`pygeofetch providers list` shows them all. Credentials are encrypted on your own machine, or kept in the system keyring. See the [provider guide](https://pygeofetch.readthedocs.io/en/latest/data-access/providers.html).

## Processing

| Area | What it covers |
|---|---|
| [Preprocessing](https://pygeofetch.readthedocs.io/en/latest/processing/optical/preprocessing.html) | Atmospheric correction, cloud masking, clipping, reprojection, pansharpening, mosaics |
| [Spectral indices](https://pygeofetch.readthedocs.io/en/latest/processing/optical/spectral-indices.html) | NDVI, EVI, SAVI, NDWI, NDBI, NBR and more, texture, band math |
| [SAR](https://pygeofetch.readthedocs.io/en/latest/processing/sar-insar/sar.html) | Calibration, speckle filtering, terrain correction, flood mapping, coherence |
| [InSAR](https://pygeofetch.readthedocs.io/en/latest/processing/sar-insar/insar.html) | Orbits and DEM, coregistration with ESD, interferograms, SNAPHU unwrapping, SBAS time series |
| [Post-processing](https://pygeofetch.readthedocs.io/en/latest/processing/optical/postprocessing.html) | Vectorizing, zonal statistics, accuracy assessment, cloud-optimized GeoTIFF |

## Citation

If you use pygeofetch in your research, please cite it:

```bibtex
@software{pygeofetch_2026,
  author    = {Appiah Kubi, Samuel},
  title     = {pygeofetch: A Unified Python Framework for Multi-Provider Satellite Data Acquisition, Pre-download Quality Control, and Geospatial Processing},
  year      = {2026},
  publisher = {Zenodo},
  version   = {2.7.4.5},
  doi       = {10.5281/zenodo.22086779},
  url       = {https://doi.org/10.5281/zenodo.22086779}
}
```

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](https://github.com/EOCoreINT/pygeofetch/blob/main/CONTRIBUTING.md), and report bugs or ideas in the [issue tracker](https://github.com/EOCoreINT/pygeofetch/issues).

```bash
git clone https://github.com/EOCoreINT/pygeofetch.git
cd pygeofetch
pip install -e ".[test]"
pytest tests/ -v
```

pygeofetch is maintained by one person. If it helps your work, you can support it through [GitHub Sponsors](https://github.com/sponsors/appiahkubis14).

## License

[MIT](https://github.com/EOCoreINT/pygeofetch/blob/main/LICENSE) © 2026 Samuel Appiah Kubi
