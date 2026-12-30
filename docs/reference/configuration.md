# Configuration

Set `download.parallel` in `~/.pygeofetch/config.yaml` or run
`pygeofetch config set download.parallel 5`. New downloads will use five workers.
`PYGEOFETCH_DOWNLOAD__PARALLEL=7` overrides that value. An explicit
`DownloadOptions(parallel=4)` or `--parallel 2` still wins.

## What controls behaviour

| Setting | Where it takes effect |
|---|---|
| `download.parallel`, `retry_attempts`, `retry_delay_seconds`, `retry_strategy`, `verify_checksum` | [DownloadOptions](python-api.md#downloadoptions) and `download run`. The retry strategy controls jitter. Verification requires a provider checksum. |
| `download.chunk_size_mb`, `timeout_seconds`, `overwrite` | Download options for providers that implement them. |
| `search.max_results`, `page_size` | Search result limit and the limit in `SearchQuery.to_stac_filter()`. Providers can impose their own page limits. |
| `search.deduplicate` | Remove duplicate results before scoring. |
| `search.cache_ttl_seconds`, `cache.enabled` | In-memory search cache. Override with `PyGeoFetch(cache_ttl=...)`, `search(use_cache=...)` or `--cache` / `--no-cache`. |
| `cache.ttl_seconds` | Expiry for new disk entries in `CacheManager`, also shown by `cache ttl show`. |
| `general.output_dir` | Destination for `download run`. Python callers pass the destination explicitly. |
| `general.log_level` | `PyGeoFetch` and the search and download CLI commands. |

Other schema keys remain available for compatibility. For example, `search.sort_by`
and `sort_ascending` do not change the federated ranking by score. See
[Known issues](known-issues.md#settings-layer-is-not-applied-at-runtime).

## Credentials

Credentials are **not** read from environment variables. Pass them explicitly with
`add_credentials()` or `pygeofetch auth add`. See [Authentication](../data-access/authentication.md)
and [Security](security.md).

## The settings model

The `Settings` model and `pygeofetch config` commands provide a structured place to store
preferences. The schema and bundled defaults (`pygeofetch/config/defaults.yaml`) are:

```yaml
general:
  output_dir: "./satellite_data"
  temp_dir: null            # null = system temp
  log_level: "INFO"
  log_file: null            # null = stderr only

download:
  parallel: 2
  chunk_size_mb: 8.0
  retry_attempts: 3
  retry_strategy: "exponential_jitter"
  retry_delay_seconds: 1.0
  verify_checksum: true
  checksum_algorithm: "md5"
  bandwidth_limit_mbps: 0       # 0 = unlimited
  timeout_seconds: 300
  overwrite: false
  keep_original: false

search:
  max_results: 100
  page_size: 100
  cache_ttl_seconds: 3600
  deduplicate: true
  sort_by: "datetime"
  sort_ascending: false

cache:
  enabled: true
  directory: "~/.pygeofetch/cache"
  max_size_gb: 5.0
  ttl_seconds: 86400
  provider_ttl:
    usgs: 3600
    copernicus: 3600
    nasa_earthdata: 3600

providers:
  usgs:
    base_url: "https://m2m.cr.usgs.gov/api/api/json/stable"
    timeout: 60
  copernicus:
    base_url: "https://catalogue.dataspace.copernicus.eu/odata/v1"
    auth_url: "https://identity.dataspace.copernicus.eu/auth/realms/CDSE/protocol/openid-connect/token"
    timeout: 60
  # ... one block per provider with a non-default base_url or timeout

notifications:
  webhook: null
  email: null
  slack: null

proxy:
  http: null
  https: null
  no_proxy: []

security:
  verify_ssl: true
  credential_storage: "keyring"
  credential_file: "~/.pygeofetch/credentials.enc"
```

`config show` includes the bundled values. Only explicit settings replace the existing
runtime defaults. Without overrides, Python uses four download workers and the CLI uses
two. Retry delays are one and five seconds respectively. Both use 16 MB chunks and
leave checksum verification off. Use `--no-verify-checksum` or `--no-overwrite` to
override a configured true value.

### Precedence

Later sources take priority, including explicit `False`, `0` and values equal to a default.

1. User file `~/.pygeofetch/config.yaml`
2. Project file `.pygeofetch.yaml` in the working directory
3. Custom file from `PyGeoFetch(config_path=...)` or `pygeofetch --config FILE`
4. Environment variables `PYGEOFETCH_<SECTION>__<FIELD>`
5. Explicit Python arguments and CLI flags

```bash
export PYGEOFETCH_DOWNLOAD__PARALLEL=4
export PYGEOFETCH_GENERAL__LOG_LEVEL=DEBUG
export PYGEOFETCH_CACHE__TTL_SECONDS=7200
```

## Configuration commands

```bash
pygeofetch config show                    # merged settings
pygeofetch config get download.parallel
pygeofetch config set download.parallel 8
pygeofetch config path                    # location of config.yaml
pygeofetch config reset                   # remove user overrides
```

`config set` writes the user file and warns when a key only stores a value.
`cache ttl set N` writes `cache.ttl_seconds`. Neither command changes the project file.
External tools still use `PYGEOFETCH_SNAPHU_DIR` and `PYGEOFETCH_<METHOD>_BIN`.
The CLI also accepts `PYGEOFETCH_LOG_LEVEL` for its global log level.

## In Python

```python
from pygeofetch.config.settings import get_settings, reset_settings
from pygeofetch.models import DownloadOptions

print(get_settings().download.parallel)  # merged settings
print(DownloadOptions().parallel)         # effective worker count
```

`Settings()` alone reads environment variables and constructor arguments. Use
`get_settings()` for the file layers too. Call `reset_settings()` after editing files,
changing directories or changing environment variables in a running process.
Construct new models and clients to pick up the changes.
