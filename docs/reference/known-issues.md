# Known issues

Behaviours that differ from what you might expect, with workarounds. Each entry was checked
against the source or reproduced by running the code. Entries describe the current code; when
one is fixed, remove it here and note it in the [changelog](../project/changelog.md).

| Area | Issue | Impact |
|---|---|---|
| SAR | [Backends are not wired in](#sar-backends-are-not-wired-in) | `SARProcessor(backend=...)` raises `TypeError` |
| Configuration | [Legacy settings without runtime consumers](#settings-layer-is-not-applied-at-runtime) | Some historical fields are unsupported |
| Search | [Hidden search errors](#some-providers-hide-search-errors) | `abort` and `retry` do not see some ASF and Copernicus failures |
| Download | [`extract_archives` and archives](#archives-are-not-extracted-by-extract-archives) | Option has no effect |
| Install | [Undeclared dependencies](#undeclared-dependencies) | `import pygeofetch` fails after `pip install pygeofetch` 2.7.3.8 (needs shapely); fixed in 2.7.4.4 |
| Providers | [Registered but unusable](#registered-but-unusable-providers) | Two providers cannot return data |

## A search without provider names returns nothing

`client.search(query)` returns an empty list unless you pass `providers`. A list set only on the query is not used either.
Name them in the call: `client.search(query, providers=["planetary_computer"])`.

## Time series from more than 64 pairs

`SBASTimeSeries.invert()` can give wrong values when a network has more than 64 pairs, at pixels where some pairs are left
out for low coherence. `invert_weighted()` can ignore good pairs there and leave such a pixel empty. Pixels that are good in
every pair are not affected. Use at most 64 pairs in one inversion.

## SAR backends are not wired in

**Symptom.** `SARProcessor(backend="sarxarray")` raises
`TypeError: SARProcessor() takes no arguments`.

**Cause.** `SARProcessor` (`pygeofetch.processing.sar`, re-exported by `pygeofetch.sar`) has no `__init__`. The modules `_native.py`,
`_sarxarray.py` and `_ost.py` exist in `pygeofetch/sar/` but nothing imports them, so the
`sarxarray` and `ost` backends are unreachable. The `pygeofetch[sar]` and `pygeofetch[ost]`
extras install packages that are not currently used.

**Workaround.** Use `SARProcessor()` with no arguments for despeckle, calibrate, flood mapping,
coherence and range-Doppler terrain correction (`terrain_correct()`, which needs no backend or
SNAP).

(settings-layer-is-not-applied-at-runtime)=
## Legacy settings without runtime consumers

The [configuration reference](configuration.md#what-controls-behaviour) lists the
settings used at runtime. Other keys can still be stored and inspected. For example,
`search.sort_by` and `search.sort_ascending` do not change result ordering.
`download.checksum_algorithm` cannot select a provider's checksum algorithm.
Proxy, security, notification and provider settings remain inactive.
Pass `cache_dir` directly to `CacheManager` to change the disk cache location.

(some-providers-hide-search-errors)=
## Some providers hide search errors

The ASF provider, and Copernicus for a failed collection, log a search error and return an
empty or partial list instead of raising it. `--on-provider-failure abort` and `retry` cannot
see these failures.

**Workaround.** Check the log when a search with these providers returns fewer scenes than expected.

(archives-are-not-extracted-by-extract-archives)=
## Archives are not extracted by `extract_archives`

`DownloadOptions.extract_archives` is declared (default `True`) but no code reads it. Copernicus
delivers `.SAFE.zip` and USGS delivers `.tar`; neither is extracted unless you add the `unzip`
post-processing action. See [Downloading](../data-access/download.md#archives).

(checksum-verification-is-advisory)=
## Checksums are available from two providers only

With `verify_checksum=True`, a file that does not match the provider's checksum is downloaded again,
and the download fails if it never matches. Only `alaska_satellite_facility` and `copernicus` pass a
checksum on (MD5). For the others nothing can be compared, and `result.checksum_verified` is `None`.
`checksum_algorithm` does not select the algorithm.

Release 2.7.4.4 and earlier never compared anything: no provider passed its checksum on, and
`checksum_verified` was `True` whenever the check was requested.

## Undeclared dependencies

In release 2.7.3.8 on PyPI, `import pygeofetch` fails with `ModuleNotFoundError: No module named 'shapely'`
after a plain `pip install pygeofetch`: an import meant to load optical validation only when it is
enabled ran when the package was imported, and `shapely` is only in the `geo` and `insar` extras.
This is fixed in 2.7.4.4; optical validation (`validate_optical=True`) still needs `shapely`.

**Workaround for 2.7.3.8.** `pip install shapely`, or install the `geo` extra.

## Registered but unusable providers

`esa_scihub` targets a service ESA decommissioned on 2 November 2023, and `google_earth_engine`
is not implemented. Both are registered, so they appear in `providers list` and count towards
"22 providers", but every call fails with an explanatory message. Use `copernicus` instead of
`esa_scihub`. The source files `providers/eodag_provider.py` and `providers/terrabotics.py`
remain in the package but are not registered. See [Providers](../data-access/providers.md).

## Smaller items

**Search and scoring**

- Deduplication uses provider and ID only. The same scene returned by two providers appears twice. De-duplicate on your own key.
- The relevance score uses cloud cover, recency and processing level. The docstring's fourth factor (spatial coverage) is not applied.
- STAC providers ignore `sort_by`. Sort results yourself, for example `sorted(results, key=lambda s: s.cloud_cover or 100)`.
- Credentials are not read from environment variables.

**Download behaviour**

- `download()` falls back to **all** assets when a requested band matches nothing (`resolve_band_keys()`), and logs a warning. [Streaming](../data-access/streaming.md) treats it as an error.
- Files are written under `<destination>/<provider>/`, which surprises code that expects a flat folder.

**Packaging and code**

- Release 2.7.3.8 on PyPI reports `pygeofetch.__version__` as `2.7.3.8`, and its CLI banner says `v2.4.0`. In the source, `pyproject.toml` now reads the version from `pygeofetch.__version__`, the banner no longer names a version (`pygeofetch --version` prints it), and the conda build checks that the two agree.
- `Affine * tuple` arithmetic (deprecated in the `affine` library) remains in `insar/flatearth.py`, `insar/coregister.py`, `insar/extraction.py` and `processing/classification.py`. The multi-sensor modules no longer use it.
- Two overlapping streaming implementations exist: `pygeofetch.stac_compute` (single-URL windowed reads and Sentinel-1 burst reads) and `pygeofetch.streaming` (scene-level). See [Streaming](../data-access/streaming.md#other-streaming-tools).
- Release 2.7.3.8: importing `pygeofetch.insar` prints a SNAPHU message with an emoji, and on a Windows console using cp1252 the import fails with `UnicodeEncodeError` when SNAPHU is not installed. Fixed in the source: the check runs only when unwrapping needs it and logs instead of printing. Workaround for 2.7.3.8: `set PYTHONUTF8=1` before starting Python, or install SNAPHU.

**Processing limitations**

- SAR radiometric calibration uses a fixed constant and nominal incidence angle: suitable for relative comparison within a scene, not for absolute accuracy. See [SAR](../processing/sar-insar/sar.md#radiometric-calibration).
- Atmospheric correction: only `dos1` and `dos2` are full implementations. See [Preprocessing](../processing/optical/preprocessing.md).
- Sentinel-2 L2A at baseline 04.00 or later carries a +1000 DN offset that spectral indices do not remove automatically.
