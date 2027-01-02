# SAR methods

How pygeofetch turns a radar image into backscatter, and backscatter into maps. For use and examples, see
[SAR](../processing/sar-insar/sar.md).

## One rule: average in power

Backscatter is often shown in decibels, a logarithmic scale:

```{math}
\sigma^0_\text{dB} = 10\,\log_{10}\sigma^0
```

Averaging decibels gives a value that is too low. So filters, resampling, mosaics and composites first convert to linear
power, do the work, and convert back. Files written by pygeofetch carry a `UNITS` tag that says which scale they hold. For
other files, pass `input_scale`.

## Calibration

A radar product stores plain numbers {math}`DN`. For Sentinel-1 they become backscatter with the tables inside the product.
{math}`N` is the thermal noise and {math}`A` the calibration value, both interpolated to every pixel:

```{math}
\sigma^0 = \frac{DN^2 - N}{A^2}
```

If the noise table cannot be read, the image is still calibrated, and the file says that noise was not removed. For other
sensors you give one constant {math}`A`, and no noise is removed.

## Speckle filters

Speckle is the grainy look of radar images. It multiplies the signal, so bright areas have stronger speckle. With
{math}`m` the local mean, {math}`C_i` the local spread divided by the mean, and {math}`L` the number of looks, speckle alone
has a spread of {math}`C_u = 1/\sqrt{L}`. Filters compare the two.

| Filter | What it does |
|---|---|
| `boxcar` | Takes the local mean |
| `lee` | Mixes the pixel and the mean according to how much the area varies |
| `enhanced_lee` | The mean in flat areas, the pixel itself at strong targets, a mix between |
| `frost` | A weighted mean that narrows where the area varies more |
| `gamma` | The most likely value, assuming gamma distributions |

The Lee filter, the default, is:

```{math}
\hat I = m + W\,(I - m), \qquad W = 1 - \frac{C_u^2}{C_i^2}, \quad 0 \le W \le 1
```

**Set `num_looks`.** The default of 1 is for single-look images. Sentinel-1 GRD images have about 4.4, and with the wrong
value the filter smooths too much.

### Across dates

With several dates, the Quegan and Yu filter reduces speckle and keeps more detail. Each date keeps its own brightness
{math}`m_k`, and the grain is averaged over all {math}`N` dates:

```{math}
J_k = \frac{m_k}{N}\sum_{i=1}^{N}\frac{I_i}{m_i}
```

## Terrain correction

A radar sees sideways, so hills appear shifted. For each pixel of the output map, pygeofetch works backwards to the radar
image:

```{raw} html
<ol class="gf-steps">
<li><b>Place the point</b>Map position and height become a point in space.</li>
<li><b>Find the time</b>When did the satellite pass it at a right angle? The orbit gives the answer.</li>
<li><b>Find the distance</b>From the satellite at that time to the point.</li>
<li><b>Convert to a pixel</b>Time gives the row. Distance gives the column.</li>
<li><b>Read the value</b>From the surrounding pixels, in power.</li>
</ol>
```

Each run also tests itself. The product contains points whose positions were computed by ESA, and the difference from them
is reported in pixels.

### Brightness of slopes

Slopes facing the radar look bright because more ground falls into each pixel. Terrain flattening (Small, 2011) divides by
the area that is really seen:

```{math}
\gamma^0_T = \beta^0\,\frac{A_\beta}{A_\gamma}
```

{math}`A_\gamma` is simulated from the elevation model and {math}`A_\beta` is the pixel's area in the radar's own
geometry.

Some places cannot be corrected, and a mask marks them: 1 for shadow, 2 for layover, 3 for both, and 255 for no data.

## Water and flood

Calm water reflects the radar away and looks dark. The work is in choosing how dark.

### Choosing the threshold

- **Otsu** picks the value that best separates two groups.
- **Kittler and Illingworth** assumes two bell curves and picks the value with the fewest errors.
- **Split-based** first finds small tiles that clearly contain both water and land, and uses only those. This works when
  water covers a few percent of the scene, which hides it in a histogram of everything.

If no two groups can be found, you get an error, not a guess. Pass a threshold yourself in that case.

### Flood classes

`flood_classify` compares an image from before with one from after:

| Value | Class | Rule |
|---|---|---|
| 0 | Not flooded | None of the others |
| 1 | Flood | Dark after, not dark before, and clearly darker |
| 2 | Permanent water | Dark on both dates |
| 3 | Brighter | Possibly flooded plants or buildings; optional |
| 4 | Disagreement | One polarisation says flood, the other does not; optional |
| 255 | No data | Missing, or hidden by terrain |

`flood_map` is the simple version: one threshold, −15 dB by default, or one change limit.

**Limits.**

- Wind makes water rough and bright, and it is missed.
- Smooth roads, sand and radar shadow are dark and can look like water. Use the terrain mask.
- Water under trees and between buildings is mostly missed.
- Without an image from before, permanent water cannot be told from flood.
- Change between two noisy images is noisy. Reduce speckle first.

`flood_sensitivity` repeats the map with many thresholds and reports the flooded area for each. If the area changes a lot, report a
range, not one number.

## Where this is in the code

{py:mod}`pygeofetch.sar.extraction`, {py:mod}`pygeofetch.sar.geocoding`, {py:mod}`pygeofetch.sar.rtc`,
{py:mod}`pygeofetch.sar.flood`, {py:mod}`pygeofetch.sar.multitemporal`, {py:mod}`pygeofetch.processing.sar` and
{py:mod}`pygeofetch.processing.thresholds`.
