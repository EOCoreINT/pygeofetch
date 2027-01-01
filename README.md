<div align="center">

# pygeofetch

**Search, check, download and process satellite data from many providers, with one Python API and one CLI.**

[![PyPI version](https://badge.fury.io/py/pygeofetch.svg)](https://pypi.org/project/pygeofetch/)
[![Python Versions](https://img.shields.io/pypi/pyversions/pygeofetch.svg)](https://pypi.org/project/pygeofetch/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22086779.svg)](https://doi.org/10.5281/zenodo.22086779)
[![Tests](https://github.com/EOCoreINT/pygeofetch/actions/workflows/tests.yml/badge.svg)](https://github.com/EOCoreINT/pygeofetch/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/appiahkubis14/pygeofetch/graph/badge.svg?token=2PS2A2VZL6)](https://codecov.io/gh/appiahkubis14/pygeofetch)

[![Documentation](https://readthedocs.org/projects/pygeofetch/badge/?version=latest)](https://pygeofetch.readthedocs.io/en/latest/)
[![conda package](https://github.com/EOCoreINT/pygeofetch/actions/workflows/conda.yml/badge.svg)](https://github.com/EOCoreINT/pygeofetch/actions/workflows/conda.yml)
[![Downloads](https://static.pepy.tech/badge/pygeofetch)](https://pepy.tech/project/pygeofetch)
[![PyPI status](https://img.shields.io/pypi/status/pygeofetch.svg)](https://pypi.org/project/pygeofetch/)
[![Platforms](https://img.shields.io/badge/platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg)](https://pypi.org/project/pygeofetch/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-261230.svg)](https://github.com/astral-sh/ruff)
[![GitHub stars](https://img.shields.io/github/stars/EOCoreINT/pygeofetch.svg?style=social)](https://github.com/EOCoreINT/pygeofetch/stargazers)
[![Last commit](https://img.shields.io/github/last-commit/EOCoreINT/pygeofetch.svg)](https://github.com/EOCoreINT/pygeofetch/commits/main)
[![Open issues](https://img.shields.io/github/issues/EOCoreINT/pygeofetch.svg)](https://github.com/EOCoreINT/pygeofetch/issues)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/EOCoreINT/pygeofetch/blob/main/CONTRIBUTING.md)

[Statement of need](#statement-of-need) · [Install](#installation) · [Quick start](#quick-start) · [Case studies](#case-studies) · [Documentation](https://pygeofetch.readthedocs.io/en/latest/)

</div>

---

## Statement of need

Earth observation data are spread across many archives. Copernicus, USGS, NASA, ASF, OpenTopography and the commercial providers each have their own login, query interface and file format. Before any analysis, a researcher has to learn each of them, and the most expensive mistakes are found only after downloading: a Sentinel-1 stack mixing tracks or missing part of the area, a date with several overlapping slices, an optical scene too cloudy to use. For radar time series these mistakes cost hundreds of gigabytes and days of processing.

Existing tools solve parts of this. Clients such as EODAG, pystac-client and asf_search unify search and download; processors such as SNAP, ISCE2, MintPy and ASF HyP3 process data once suitable inputs are in hand. Getting from an area of interest to a consistent, complete set of inputs, and then to a first result, is still left to the user's own scripts.

pygeofetch covers that path in one pip-installable Python package:

- **One search across providers**, returning STAC-style results with footprint geometry where the provider supplies it.
- **Checks before download**: AOI coverage, one track and one product per date for Sentinel-1 stacks, temporal network connectivity, burst compatibility and cloud cover. Each check reports what it removed and why.
- **Reliable transfer**: parallel, resumable and checksum-verified downloads, with optional clean-up of inputs once they have been processed.
- **Native processing in Python**: optical preprocessing and spectral indices, and a Sentinel-1 InSAR chain (orbits, DEM, coregistration with ESD, interferograms, unwrapping with SNAPHU, SBAS time series) that needs no SNAP or ISCE installation.

It is meant for researchers, students and small teams who need analysis-ready stacks from several archives without maintaining a separate script for each provider.

---

## Installation

```bash
pip install pygeofetch                 # core: search and download
pip install "pygeofetch[geo]"          # + rasterio, geopandas, shapely
pip install "pygeofetch[insar]"        # + InSAR processing and SBAS time series
pip install "pygeofetch[insar-full]"   # + extra InSAR tools (Linux)
pip install "pygeofetch[all]"          # everything
```

Or with conda, from [conda-forge](https://anaconda.org/conda-forge/pygeofetch):

```bash
conda create -n pygeofetch -c conda-forge python=3.12 pygeofetch   # core: search and download
conda activate pygeofetch
```

The conda package holds the core only. For image processing and InSAR, add the geospatial libraries:

```bash
conda install -c conda-forge rasterio geopandas shapely pyproj scipy xarray h5py
conda install -c conda-forge snaphu        # phase unwrapping (Linux and macOS)
```

Requires Python 3.10 or later. Run `pygeofetch doctor` to check your installation and provider connections.

---

## Quick start

```python
from pygeofetch import PyGeoFetch
from pygeofetch.models.search_query import SearchQuery, BoundingBox
from pygeofetch.models.download_task import DownloadOptions

client = PyGeoFetch()
client.add_credentials("copernicus", username="you@example.com", password="...")  # stored once, on your machine

results = client.search(
    SearchQuery(bbox=BoundingBox.from_string("-74.1,40.6,-73.7,40.9"),
                start_date="2024-01-01", cloud_cover_max=20),
    providers=["copernicus", "planetary_computer", "aws_earth"],
)

downloads = client.download(results[:5], destination="./data/",
                            options=DownloadOptions(parallel=4, bands=["B02", "B03", "B04"]))

ndvi = client.indices.ndvi(red="B04.tif", nir="B08.tif")
```

A consistent Sentinel-1 stack for InSAR, in one call:

```python
from pygeofetch.insar import search_and_select_consistent_stack

aoi = BoundingBox(min_lon=18.40, min_lat=50.05, max_lon=18.80, max_lat=50.25)
scenes, report = search_and_select_consistent_stack(client, aoi, start_date="2017-04-01", end_date="2017-12-31")
print(report)  # chosen track, dates kept, and what was dropped and why
```

Everything is also available from the CLI (`pygeofetch search run ...`, `pygeofetch download run ...`) and as YAML pipelines.

---

## Case studies

### Flood: Storm Daniel, Thessaly

**Notebook, figures and results:** [github.com/EOCoreINT/storm-daniel-thessaly-flood](https://github.com/EOCoreINT/storm-daniel-thessaly-flood)

Storm Daniel flooded the Thessaly plain in Greece in September 2023. One notebook maps the water from Sentinel-1 radar, which sees through storm clouds.

<p align="center"><img src="https://raw.githubusercontent.com/EOCoreINT/storm-daniel-thessaly-flood/HEAD/figures/fig_09_before_after.png" width="85%" alt="Sentinel-1 backscatter over Thessaly before and after Storm Daniel, and a colour composite with new water in red"></p>
<p align="center"><em>Sentinel-1 before (26 August) and after (7 September 2023). Red in the lower map: new water.</em></p>

**Result.** 386.7 km² of flood water on 7 September 2023, in a study area of 4,771 km². Against the Copernicus Emergency Management Service map (EMSR692), precision is 0.93 and recall 0.47: nearly everything mapped as flood is flood in the Copernicus map too, but about half of the Copernicus flood is missed. That map is from 10 September, three days later, and flooded crops can look brighter rather than darker to the radar.

### Landslide: Portuguese Bend, Palos Verdes

**Notebook, figures and results:** [github.com/appiahkubis14/palos-verdes-landslide-cs](https://github.com/appiahkubis14/palos-verdes-landslide-cs)

The Portuguese Bend landslide complex in Rancho Palos Verdes, California, moved more than a metre a year in 2026. The notebook follows it from search to a check against GPS, using pygeofetch alone.

<p align="center"><img src="https://raw.githubusercontent.com/appiahkubis14/palos-verdes-landslide-cs/main/figures/share_rate_map.png" width="60%" alt="NISAR ascending line-of-sight rate over the Portuguese Bend landslide, with the moving area outlined and the city's GPS points"></p>
<p align="center"><em>NISAR ascending line-of-sight rate, 16 June to 19 November 2026. Red: away from the satellite. Outline: the moving area found in the data.</em></p>

<p align="center"><img src="https://raw.githubusercontent.com/appiahkubis14/palos-verdes-landslide-cs/main/figures/share_displacement.png" width="75%" alt="NISAR ascending displacement over time for the moving area and stable ground"></p>
<p align="center"><em>The fastest 5% of the slide moved 48 cm away from the satellite in five months. Stable ground stayed near zero.</em></p>

**Result.** A moving area of 2.44 km² was found from the data, with typical line-of-sight rates of −0.46 m/yr (ascending) and −0.27 m/yr (descending). The slide moves too fast for a 12-day Sentinel-1 pair to follow, so displacement was built from NISAR's unwrapped phase with pygeofetch's SBAS solver. Against the city's monthly GPS surveys, projected into each line of sight:

| GPS motion used | | GPS points | correlation r | RMS difference | slope NISAR / GPS |
|---|---|---|---|---|---|
| With vertical | NISAR ascending | 72 | 0.92 | 0.13 m/yr | 0.76 |
| With vertical | NISAR descending | 72 | 0.90 | 0.08 m/yr | 0.82 |
| Horizontal only | NISAR ascending | 101 | 0.92 | 0.12 m/yr | 1.00 |
| Horizontal only | NISAR descending | 101 | 0.79 | 0.17 m/yr | 1.12 |

Rates are along each radar's line of sight, relative to a stable ridge. NISAR products before 21 October 2026 are provisional.

---

## Providers

22 providers. Open access without login includes `planetary_computer`, `aws_earth`, `element84`, `noaa_big_data`, `jaxa_earth`, and `geoserver_generic` for any OGC WMS/WFS/WCS endpoint. With an account: USGS, Copernicus Data Space, NASA Earthdata (and Earthdata Cloud), Alaska Satellite Facility, OpenTopography, Planet, Sentinel Hub, Maxar, Airbus OneAtlas and Earth Explorer.

`pygeofetch providers list` shows the current table and `pygeofetch providers info PROVIDER` the details of one, including whether it returns real footprint geometry or only a bounding box.

Credentials are stored in a Fernet-encrypted local file by default, or in the system keyring (Keychain, Credential Manager, Secret Service) if you choose.

---

## Processing

| Area | Functions |
|---|---|
| **Preprocessing** (`client.preprocess`) | `atmos` (DOS1/DOS2, Sen2Cor, FLAASH, 6S, iCOR) · `cloud_mask` · `cloud_fill` · `topo_correct` · `clip` · `reproject` · `resample` · `pansharpen` · `tile` · `mosaic` · `composite` |
| **Spectral indices** (`client.indices`) | `ndvi` · `evi` · `savi` · `ndwi` · `mndwi` · `ndbi` · `ndsi` · `ndmi` · `nbr` / `dnbr` · `tct` · `pca` · `texture` (GLCM) · `lst` · `albedo` · `band_math` |
| **Post-processing** (`client.post`) | `vectorize` · `smooth` · `regularize` · `zonal_stats` · `buffer` · `centroids` · `compress` · `cog` |
| **SAR** (`client.sar`) | `despeckle` (Lee, Enhanced Lee, Frost, Gamma MAP) · `calibrate` (σ0/γ0/β0) · `flood_map` · `coherence` |
| **InSAR** (`pygeofetch.insar`) | `search_and_select_consistent_stack` · `SLCExtractor` · `InterferogramGenerator` · `AtmosphericCorrector` · `IonosphericCorrector` · `PhaseUnwrapper` (SNAPHU) · `SBASTimeSeries` · `InSARProject` |

Signatures and options: [documentation](https://pygeofetch.readthedocs.io/en/latest/) and [`pygeofetch/insar/README.md`](pygeofetch/insar/README.md).

---

## YAML pipelines

```yaml
name: weekly-sentinel2-ndvi
schedule: "0 6 * * 1"
steps:
  - search: {providers: [copernicus, aws_earth], date_range: last_7_days, cloud_cover: "0-10"}
  - filter: {expression: "data.cloud_cover < 5"}
  - download: {parallel: 4, output: ./raw/, bands: [B04, B08]}
  - ndvi: {red: B04.tif, nir: B08.tif}
  - vectorize: {threshold: 0.3, format: geojson}
  - cog: {compress: deflate}
```

```bash
pygeofetch proc-pipeline run weekly-sentinel2.yaml --input scene.tif
pygeofetch pipeline schedule weekly-sentinel2.yaml --name ndvi-weekly
```

Built-in templates: `ndvi` · `change_detection` · `flood_map` · `urban_mapping` · `sar_analysis` · `land_cover`.

---

## CLI

| Group | Example | Purpose |
|---|---|---|
| `auth` | `pygeofetch auth add copernicus --username U --password P` | Manage credentials |
| `providers` | `pygeofetch providers list --capabilities sar` | Discover and inspect providers |
| `search` | `pygeofetch search run --bbox "..." --providers aws_earth,copernicus` | Search across providers |
| `download` | `pygeofetch download run --from-search results.geojson --parallel 4` | Parallel, resumable downloads |
| `preprocess` | `pygeofetch preprocess clip scene.tif --bbox "..."` | Correction, clipping, reprojection |
| `index` | `pygeofetch index ndvi --red B04.tif --nir B08.tif` | Spectral indices |
| `post` | `pygeofetch post cog scene.tif --compress deflate` | Vectorizing, zonal statistics, COG |
| `sar` | `pygeofetch sar coherence slc1.tif slc2.tif` | Despeckling, calibration, coherence, flood maps |
| `proc-pipeline` / `pipeline` | `pygeofetch pipeline schedule weekly.yaml` | Run and schedule YAML pipelines |
| `cache` / `config` | `pygeofetch cache prune --max-size 1GB` | Cache and configuration |

`pygeofetch --help`, or `--help` on any command, gives the full option list.

---

## Citation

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

## Documentation

[pygeofetch.readthedocs.io](https://pygeofetch.readthedocs.io/en/latest/): CLI reference, provider login guides, pipeline configuration, processing catalogue and InSAR methods.

## Contributing

Contributions are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Good first issues: real footprint geometry for providers that return only a bounding box, completing stub providers, and new post-processing actions.

```bash
git clone git@github.com:EOCoreINT/pygeofetch.git && cd pygeofetch
pip install -e ".[test]" && pytest tests/ -v
```

## Support

pygeofetch is developed and maintained by one person. If it is useful in your research or organisation, [sponsoring it on GitHub](https://github.com/sponsors/appiahkubis14) funds the time spent keeping provider integrations working as their APIs change.

## License

MIT, see [LICENSE](LICENSE). © 2026 Samuel Appiah Kubi.
