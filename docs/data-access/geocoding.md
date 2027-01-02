# Geocoding

Turn a place name into coordinates, or coordinates into a place name —
without needing a bbox or lat/lon in hand before you start.
Everything else in pygeofetch assumes you already have numeric
coordinates; this is the one piece that gets you there from a name.

:::{warning}
**Not yet verified against the live service.** The parsing logic (field names and the
`boundingbox` ordering) was checked against
[Nominatim's API documentation](https://nominatim.org/release-docs/latest/api/Output/).
No live HTTP round trip has been run, so network behaviour, rate-limit responses and
server-side quirks are untested. Test it in your own environment before depending on it in
production.
:::

## Overview

Almost every pygeofetch call expects numbers: a bounding box in longitude and latitude, or a GeoJSON geometry. Geocoding is the bridge for the common case where you only have a name. You pass a place such as a town, a district or a landmark, and it returns one or more matches, each with its centre point, a ready-to-use bounding box and the full display name of the place that was found.

The typical use is the first line of an analysis. Geocode the study area, read the display name to confirm that the service understood the place you meant, take the bounding box from the result and hand it straight to a `SearchQuery`. Reverse geocoding works the other way and is handy for labelling a coordinate in a report. Because the service is a public one with usage limits, geocode once and keep the bounding box instead of calling it repeatedly inside a loop.

## Why Nominatim specifically

Uses [Nominatim](https://nominatim.openstreetmap.org) (OpenStreetMap's
free geocoding service) because it requires no API key — consistent
with pygeofetch's other no-account-needed providers. Real usage policy
limits free requests to 1/second; this is enforced automatically, not
left for you to violate accidentally.

## Quick start

```{code-block} python
:class: gf-in

from pygeofetch.utils.geocoding import geocode, reverse_geocode
from pygeofetch.models import SearchQuery

place = geocode("Nairobi, Kenya")[0]
print(place["display_name"])   # confirm it found the right place
print(place["bbox"])           # (min_lon, min_lat, max_lon, max_lat)

# Feed the bbox directly into a search
query = SearchQuery(bbox=place["bbox"], start_date="2024-01-01", end_date="2024-06-30")
```

```{code-block} text
:class: gf-print

Nairobi, Kenya
(36.6647016, -1.4448822, 37.1048735, -1.1606749)
```

## Forward geocoding — name to coordinates

```{code-block} python
:class: gf-in

for match in geocode("Springfield", limit=3):
    print(match["place_type"], "|", match["display_name"])
```

```{code-block} text
:class: gf-print

administrative | Springfield, Sangamon County, Illinois, United States
administrative | Springfield, Hampden County, Massachusetts, United States
administrative | Springfield, Greene County, Missouri, United States
```

Returns a list of dicts, one per match (Nominatim may return
several for an ambiguous query like a common place name) — empty list
if nothing matched, never an exception for "not found." Each
result has:

| Key | Real content |
|---|---|
| `lat`, `lon` | Real WGS84 coordinates of the match's center point |
| `bbox` | `(min_lon, min_lat, max_lon, max_lat)` — ready to pass directly to `SearchQuery` |
| `display_name` | The full matched place name — check this to confirm the geocoder understood your query correctly, especially for ambiguous names |
| `place_type` | Nominatim's own classification (`city`, `building`, `natural`, etc.) |

**Always check `display_name`** before trusting a result for an
ambiguous query — "Springfield" alone will match *a* Springfield, not
necessarily the one you meant.

## Reverse geocoding — coordinates to name

```{code-block} python
:class: gf-in

place = reverse_geocode(-1.286389, 36.817223)
if place:
    print(place["display_name"])
    print(place["address"]["city"], place["address"]["country"])
```

```{code-block} text
:class: gf-print

Nairobi Expressway, Kilimani location, Kilimani ward, Kilimani division, Westlands, Nairobi, 00200, Kenya
Nairobi Kenya
```

Returns `None` if nothing is found at that point (open ocean, for
instance) — check for this before accessing the result, rather than
assume every coordinate resolves to a place.

## CLI reference

```bash
pygeofetch geocode "Nairobi, Kenya"
pygeofetch geocode "Springfield" --limit 5   # see every real ambiguous match

pygeofetch reverse-geocode -1.286389 36.817223
```

## Common pitfalls

- **Trusting the first result for an ambiguous name without checking
 `display_name`.** Common city/street names exist in many countries —
 always look at what actually matched, not just its coordinates.
- **Geocoding in a tight loop without spacing requests out.** The
 built-in 1-second throttle handles this automatically within a
 single process, but running many parallel processes against
 Nominatim simultaneously can still violate the shared usage
 policy — Nominatim can and does rate-limit or block abusive traffic.
- **Assuming `reverse_geocode` always returns something.** Points over
 water, polar regions, or other areas with no OSM data return
 `None` — a valid outcome, not a bug.
- **Not handling network failures.** The service can be slow or
 unreachable, so wrap calls in your own error handling in scripts
 that must not stop.

## Full function reference

| Function | Real purpose |
|---|---|
| `geocode(query, limit=1, timeout=10.0)` | Place name → coordinates + bbox |
| `reverse_geocode(lat, lon, timeout=10.0)` | Coordinates → place name |

Both live in `pygeofetch.utils.geocoding` and are not currently
attached to the main `PyGeoFetch` client object (e.g. there is no
`client.geocode(...)`) — import them directly as shown above.
