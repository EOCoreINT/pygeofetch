# Search and download

This page follows one request from the query to the files on disk.

## Searching

```{raw} html
<ol class="gf-steps">
<li><b>Choose providers</b>The names you give. For SLC radar products, archives that only hold GRD are replaced by Copernicus.</li>
<li><b>Look in the cache</b>An identical query to the same provider within the last hour is answered from memory.</li>
<li><b>Ask in parallel</b>Up to eight providers at a time, each with its own translated query.</li>
<li><b>Merge</b>Repeated scenes from one provider are removed. One list is made from all answers.</li>
<li><b>Score and sort</b>Each scene gets a score from 0 to 1, and the best come first.</li>
<li><b>Apply the cloud limit</b>Checked again here, because some archives ignore it.</li>
</ol>
```

### Which providers are asked

1. The names in the call: `client.search(query, providers=["planetary_computer"])`.
2. If there are none, the names in `query.providers`.
3. If there are none there either, every free provider and every one you have a login for. For SLC products, only those
   that hold SLC.

Four providers are only asked when you name them: `esa_scihub` (closed), `google_earth_engine` (not implemented),
`geoserver_generic` (needs a server address) and `digitalglobe` (slow). Naming one or two providers is faster than asking
all of them.

### The cache key

Results are stored per provider. The key covers every field of the query that can change the answer, so searches that
differ only in product type, polarisation or orbit direction never share a result. The cache is in memory and ends with
the program. Its lifetime is `cache_ttl`, one hour by default.

### The score

With {math}`c` the cloud cover in percent and {math}`a` the age of the scene in days, the score is:

```{math}
s = 0.3 + 0.4\,\frac{100 - c}{100} + 0.3\,\max\!\left(0,\ 1 - \frac{a}{365}\right) + b
```

{math}`b` is 0.1 for level 2 or analysis-ready products, and 0 for others.

The result is capped at 1. A scene without a cloud value, such as a radar scene, starts at 0.5 instead of the first two terms, and only gains from
age and level. The score favours recent, clear scenes. It does not measure how well a scene covers your area, so check
coverage yourself or use the [checks before download](checks.md).

### What the merge does not do

Two scenes count as the same only if both the provider and the scene id match. The same image offered by two archives
therefore appears twice. Archives give it different ids and file layouts, and you choose which one to fetch.

Results are always ordered by score. `sort_by` on the query has no effect; sort the list yourself if you need another
order:

```python
results.sort(key=lambda s: s.datetime)
```

### When a provider fails

| `on_provider_failure` | What happens |
|---|---|
| `"skip"` (default) | The provider is left out, and the others are returned |
| `"retry"` | Up to three attempts, then it is left out |
| `"abort"` | A `SearchError` naming the provider stops the search |

## Downloading

```{raw} html
<ol class="gf-steps">
<li><b>Look for the file</b>With <code>resume=True</code>, a file already on disk that opens correctly is reused.</li>
<li><b>Log in</b>A stored login is used. A session that is still valid is reused.</li>
<li><b>Fetch</b>The adapter writes the file in pieces. Four scenes are fetched at a time by default.</li>
<li><b>Check the file</b>Archives are read through and rasters are opened, to catch cut-off downloads.</li>
<li><b>Compare the checksum</b>If you ask for it and the archive publishes one.</li>
<li><b>Run extra steps</b>Unzip, cloud mask, reproject, clip, compress or convert, if you asked for them.</li>
</ol>
```

If the fetch or a check fails, the bad file is removed and the download is tried again, three more times by default. The
wait before retry {math}`n` (counted from 0) is

```{math}
t_n = \min\left(d \cdot 2^{\,n},\ 60\ \text{s}\right) \times u, \qquad u \in [0.5,\ 1]
```

where {math}`d` is `retry_delay_seconds` and {math}`u` is random, so that parallel downloads do not all retry at the same
moment. A refused login is not retried, because repeated failures can lock an account.

Some details that matter in practice:

- **Results, not exceptions.** You get one `DownloadResult` per scene, in the order you gave them. A failed scene does not
  stop the others.
- **Files you already had.** A damaged file from an earlier run is renamed to `<name>.corrupt`, not deleted.
- **Partial files.** Only Copernicus downloads continue from where they stopped. Other archives start the file again.
- **Extra steps that fail** leave the original file in place, with a warning.

## Streaming

`client.stream()` reads only your area. It needs a Cloud-Optimized GeoTIFF: a file cut into tiles, on a server that can
send part of a file.

```{raw} html
<ol class="gf-steps">
<li><b>Refuse archives</b>A zip or tar cannot be read in pieces, so you get a clear error.</li>
<li><b>Find the window</b>Your area's bounding box is moved into the image's map system and rounded out to whole pixels.</li>
<li><b>Measure coverage</b>The share of your area inside the image is recorded in <code>aoi_coverage</code>.</li>
<li><b>Copy blocks</b>1024 by 1024 pixels at a time, so memory use does not grow with the area.</li>
</ol>
```

The window is a rectangle. Cutting to a polygon is a separate step after streaming.

## Where this is in the code

{py:mod}`pygeofetch.core.engine`, {py:mod}`pygeofetch.core.searcher`, {py:mod}`pygeofetch.core.downloader` and
{py:mod}`pygeofetch.streaming.windowed`.
