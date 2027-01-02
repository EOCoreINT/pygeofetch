# Architecture

pygeofetch is a Python package with one client class, `PyGeoFetch`, in front of several independent parts. The
command line calls the same code, so a search gives the same scenes from either side.

## The layers

```{raw} html
<ol class="gf-steps gf-layers">
<li><b>Entry points</b>The <code>PyGeoFetch</code> client in Python, the <code>pygeofetch</code> command, and YAML pipelines.</li>
<li><b>Core services</b>Login manager, search engine, download manager, settings, cache and progress display.</li>
<li><b>Provider adapters</b>One class per archive. Each translates a common query into that archive's own interface.</li>
<li><b>Processing</b>Optical, SAR, InSAR and multi-sensor modules. They read and write ordinary files and do not depend on the provider.</li>
</ol>
```

Each layer only uses the layers below it. That is why you can process files that did not come from pygeofetch,
or use pygeofetch only to find data.

## Where each part lives

| Folder | What it holds |
|---|---|
| `pygeofetch/core` | The client, search, download, logins, orbit files, scheduling |
| `pygeofetch/providers` | The adapters and the base class they share |
| `pygeofetch/models` | The data classes passed between the parts |
| `pygeofetch/config` | Default settings and the code that merges them |
| `pygeofetch/streaming` | Reading only your area from a remote file |
| `pygeofetch/validation` | Optical checks before download, and accuracy assessment |
| `pygeofetch/processing`, `optical` | Optical processing, indices, classification, mosaics |
| `pygeofetch/sar` | Calibration, terrain correction, flood classes, time series of backscatter |
| `pygeofetch/insar` | The interferometry chain |
| `pygeofetch/multisensor` | Pipelines that combine two sensors |
| `pygeofetch/viz` | Plots and maps |
| `pygeofetch/cli` | The command line |

The [API reference](/api/index) lists every class and function in these folders with its source code.

## What the client sets up

Creating a client reads the settings, prepares the login manager, the search engine and the download manager, and
attaches the processing tools:

| Attribute | Tool |
|---|---|
| `client.auth` | Login manager |
| `client.searcher` | Search engine |
| `client.downloader` | Download manager |
| `client.preprocess`, `client.indices`, `client.post`, `client.classify` | Optical processing |
| `client.sar` | SAR processing |
| `client.dem`, `client.ancillary` | Elevation models and extra layers |
| `client.batch` | The same operation over many files |

No login or download happens at this point. An adapter is created, and its login made, the first time it is needed.

## The data that moves between the parts

Every adapter returns the same classes, so nothing after the search depends on the archive.

```{raw} html
<ol class="gf-steps">
<li><b>SearchQuery</b>What you want: area, dates, cloud cover, satellite, product type.</li>
<li><b>SatelliteData</b>One scene found: id, provider, time, footprint, and its files.</li>
<li><b>DownloadOptions</b>How to fetch it: parallel downloads, retries, bands, steps to run after.</li>
<li><b>DownloadResult</b>What happened: status, file paths, size, error, checksum result.</li>
</ol>
```

They are Pydantic models, which check values when you create them. A latitude outside its range or a cloud limit above
100 is refused at once, before any request is sent. Processing tools return a `ProcessingResult` with the output path,
the time taken and the settings that were used.

## Settings

Settings are merged from several places. A later source replaces an earlier one:

1. the defaults shipped with the package
2. `~/.pygeofetch/config.yaml`
3. `.pygeofetch.yaml` in the current folder
4. a file given as `PyGeoFetch(config_path=...)`
5. environment variables such as `PYGEOFETCH_DOWNLOAD__PARALLEL=4`
6. arguments in your code or on the command line

See [Configuration](../reference/configuration.md) for the full list.

## Optional parts

The base install covers search and download. Heavier libraries are loaded only when a function needs them, and a missing
one gives a message naming the extra to install, for example `pip install "pygeofetch[insar]"`. Run `pygeofetch doctor`
to see what your installation can do.
