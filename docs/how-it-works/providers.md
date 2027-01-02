# Providers

A provider is one data archive, and its adapter is the class that talks to it. pygeofetch has 22 adapters. This page
explains what an adapter does and how to write one. For the list of archives and what each holds, see
[Providers](../data-access/providers.md) under Data access.

## What an adapter is responsible for

```{raw} html
<ol class="gf-steps">
<li><b>Log in</b>Turn stored credentials into a session: a token, a key or a signed cookie.</li>
<li><b>Translate the query</b>Area, dates and filters become that archive's own parameters.</li>
<li><b>Translate the answer</b>Each record becomes a <code>SatelliteData</code> with its files.</li>
<li><b>Download</b>Write the files of one scene and say where they are.</li>
<li><b>Describe itself</b>What it holds, what login it needs, and its quota if known.</li>
</ol>
```

Everything else is shared and does not need to be written again: parallel searches, the cache, merging, retries, file
checks, progress bars and steps after the download.

## The base class

Every adapter extends {py:class}`pygeofetch.providers.base.AbstractBaseProvider` and fills in six methods:

| Method | Returns | Called when |
|---|---|---|
| `authenticate(credentials)` | `AuthSession` | The first request that needs a login |
| `validate_credentials(credentials)` | `bool` | A quick check before logging in |
| `search(query)` | list of `SatelliteData` | Every search that names this provider |
| `download(data, destination, options)` | `DownloadResult` | For each scene, possibly several at a time |
| `get_capabilities()` | `ProviderCapabilities` | Listing providers and filtering them |
| `get_quota_info()` | `QuotaInfo` | Asking how much of a limit is used |

The base class provides helpers:

- `_make_http_client()` opens a web client with a 60 second limit and the session's token.
- `_handle_http_error()` turns error codes into clear exceptions: 401 and 403 become `AuthenticationError`, 429 becomes
  `QuotaExceededError`, and 500 or above becomes `ProviderUnavailableError`.
- `require_auth()` stops with the command to run when a login is missing.
- `sign_href()` can be replaced when file addresses need a short-lived signature, so that streaming works.

## Write your own

This adapter is complete. It was run against a small test server, from the search to the file on disk.

```python
from datetime import datetime
from pathlib import Path

import httpx

from pygeofetch.models.download_task import DownloadOptions, DownloadResult, DownloadStatus
from pygeofetch.models.satellite_data import (
    ProviderCapabilities, QuotaInfo, SatelliteAsset, SatelliteData,
)
from pygeofetch.models.search_query import SearchQuery
from pygeofetch.models.user_auth import AuthSession, Credentials
from pygeofetch.providers.base import AbstractBaseProvider


class MyArchiveProvider(AbstractBaseProvider):
    PROVIDER_ID = "my_archive"
    DISPLAY_NAME = "My archive"
    DESCRIPTION = "Scenes served by our own server"
    REQUIRES_AUTH = False
    BASE_URL = "https://archive.example.org"

    def authenticate(self, credentials: Credentials) -> AuthSession:
        return AuthSession(provider=self.PROVIDER_ID, access_token="")

    def validate_credentials(self, credentials: Credentials) -> bool:
        return True

    def search(self, query: SearchQuery) -> list[SatelliteData]:
        # 1. translate the common query into this archive's own parameters
        params = {"limit": query.max_results}
        if query.bbox:
            b = query.bbox
            params["bbox"] = f"{b.min_lon},{b.min_lat},{b.max_lon},{b.max_lat}"
        with self._make_http_client() as http:
            reply = http.get(f"{self.BASE_URL}/scenes", params=params)
        self._handle_http_error(reply)          # 401, 403, 429, 5xx become clear errors

        # 2. translate every record into SatelliteData
        return [
            SatelliteData(
                id=item["id"],
                provider=self.PROVIDER_ID,
                datetime=datetime.fromisoformat(item["time"]),
                bbox=tuple(item["bbox"]),
                cloud_cover=item.get("clouds"),
                assets={"image": SatelliteAsset(key="image", href=item["url"])},
            )
            for item in reply.json()["scenes"]
        ]

    def download(
        self, data: SatelliteData, destination: Path, options: DownloadOptions
    ) -> DownloadResult:
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        target = destination / f"{data.id}.tif"
        with self._make_http_client() as http:
            with http.stream("GET", data.assets["image"].href) as reply:
                reply.raise_for_status()
                with open(target, "wb") as out:
                    for chunk in reply.iter_bytes():
                        out.write(chunk)
        return DownloadResult(
            status=DownloadStatus.COMPLETED,
            data_id=data.id,
            provider=self.PROVIDER_ID,
            output_path=target,
            output_paths=[target],
            bytes_downloaded=target.stat().st_size,
        )

    def get_capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            provider_id=self.PROVIDER_ID, name=self.DISPLAY_NAME, requires_auth=False
        )

    def get_quota_info(self) -> QuotaInfo:
        return QuotaInfo(provider=self.PROVIDER_ID)
```

### Register it

Add the class to the registry in `pygeofetch/providers/__init__.py`, in the dictionary returned by
`_lazy_load_providers`:

```python
"my_archive": MyArchiveProvider,
```

It then works like any other provider:

```python
scenes = client.search(query, providers=["my_archive"])
client.download(scenes, destination="data")
```

There is no plugin system yet, so an adapter kept outside the package has to be added when your program starts. This uses
an internal function that may change between versions:

```python
import pygeofetch.providers as registry

registry._get_registry()["my_archive"] = MyArchiveProvider
```

### Before you share it

- Give each scene a stable `id`. Merging and resuming both depend on it.
- Set `provider` to your `PROVIDER_ID`. The download step uses it to find your adapter again.
- Fill `checksum_md5` or `checksum_sha256` on the assets if the archive publishes them. `verify_checksum=True` then works.
- Raise an error when the archive fails. An empty list means "no scenes found", and hides the problem from the user.
- Add tests that run without the network. See [Testing](../reference/testing.md) and
  [Contributing](../project/contributing.md).
