# Checks before download

A radar scene for interferometry is about 7.5 GB, and many failed analyses come from scenes that could never work
together. pygeofetch can find most of these problems from the catalogue alone, before anything is downloaded.

There are two sets of checks. Both are optional.

| | Optical images | InSAR stacks |
|---|---|---|
| Looks at | One scene at a time | All the scenes together |
| Tool | {py:class}`OpticalPreflightValidator <pygeofetch.validation.optical_validator.OpticalPreflightValidator>` | {py:class}`PreflightGate <pygeofetch.insar.preflight.PreflightGate>` |
| Switch on | `validate_optical=True` on search or download | Run it between search and download |
| Result | The scenes that pass | A report with proceed or blocked, and the corrected selection |

## Optical images

Each check can be switched on or off and has its own limit.

| Check | Default limit | If it fails |
|---|---|---|
| Your area is covered by the scene | 80 % | Rejected at 0 %, otherwise a warning |
| Cloud cover | 20 % | Warning; can be made a rejection |
| The bands you need are there | B02, B03, B04, B08 and SCL | Rejected |
| Processing level | Level-2A | Rejected |
| Date inside your range | the query's dates | Rejected |
| Snow and ice | off; 10 % | Warning |
| Your area lies near the empty edge | off | Warning |

Coverage is the share of **your area** inside the scene, not the overlap of two shapes:

```{math}
\text{coverage} = \frac{\text{area}(\text{scene} \cap \text{your area})}{\text{area}(\text{your area})}
```

**Limits.** The checks trust the catalogue. A cloud value describes the whole tile, so a 5 % scene can still have a cloud
over your field. A missing cloud value is counted as clear, and a missing processing level as correct. The default bands
are for optical images, so leave these checks off for radar searches. See
[Optical validation](../data-access/optical-validation.md) for every setting.

## InSAR stacks

Interferometry compares scenes with each other, so the question is whether the whole set fits together.

```{raw} html
<ol class="gf-steps">
<li><b>Is the search complete?</b>If the result hit its limit, the search is repeated with a higher one.</li>
<li><b>Does every scene cover the area?</b>Scenes below 99 % coverage are dropped and reported.</li>
<li><b>Does it fit the budget?</b>Optional. Dates are thinned evenly, without breaking the network.</li>
<li><b>Will the dates connect?</b>Pairs up to 60 days apart must link every date to every other.</li>
<li><b>Is it one track?</b>Scenes from different tracks cannot be paired.</li>
<li><b>Do the bursts line up?</b>Read from small metadata files, without the images.</li>
</ol>
```

```python
from pygeofetch.insar import PreflightGate

gate = PreflightGate(client, aoi_bbox, "2024-01-01", "2024-12-31")
report = gate.run(selected, search_report)
if report.go:
    client.download(report.selected, destination="slc")
```

### How the report decides

| Level | Meaning | Examples |
|---|---|---|
| Green | Fine, or corrected automatically | Search repeated with a higher limit; one burst family kept |
| Yellow | Continue, but know the risk | Few links between dates; a baseline above 200 m; bursts could not be checked |
| Red | Blocked | Fewer than two dates; dates that no pair can connect; several tracks |

A check that could not be made is reported as "unassessed". It is never counted as passed.

### Why burst timing matters

Sentinel-1 records land in short bursts, steering the antenna forwards during each one. Two dates interfere well only when
the satellite starts its bursts over the same ground at nearly the same moment in the cycle. The mission requirement is
5 ms. Outside it, the two images see the ground from different directions along the track, and coherence is lost. Careful
alignment afterwards cannot bring it back.

The gate measures this from the orbit and annotation files. Dates often fall into two timing families. If the larger family
connects by itself, only that one is kept.

### Why connection matters

A time series is solved from pairs. If the dates split into two groups with no pair between them, the offset between the
groups is unknown, and no method can recover it from the data. The date check is an upper bound: pairs lost later to low
coherence can still split the network.

To compare all the tracks over an area before choosing one, use
{py:func}`assess_insar_feasibility <pygeofetch.insar.feasibility.assess_insar_feasibility>`.
