# Optical methods

What each optical step computes, and how exact it is. Some are complete methods, others are quick approximations. This page
says which, so you can choose. For use and examples, see [Optical processing](../processing/optical/index.md).

## At a glance

| Step | How exact |
|---|---|
| Spectral indices | Exact formulas |
| Cloud mask from the scene classification (`scl`) | As good as the classification in the product |
| Cloud mask `fmask` and `threshold` | Simple brightness tests |
| Atmospheric correction `dos1`, `dos2` | Simple; fine for comparing dates |
| Atmospheric correction `sen2cor` | Only rescales the numbers |
| Terrain correction | Rough approximation |
| Filling clouds | Copies from another date |
| Pansharpening | Simple ratios |
| Composites and mosaics | Exact, on one common grid |

For reflectance you will publish, download Level-2A or Landsat Level-2 products. They are already corrected by the agencies.

## Spectral indices

Most indices compare two bands, {math}`a` and {math}`b`:

```{math}
\frac{a - b}{a + b}
```

The result lies between −1 and 1, and a brightness factor shared by both bands cancels out.

| Index | {math}`a` | {math}`b` | Shows |
|---|---|---|---|
| NDVI | near infrared | red | Vegetation |
| NDRE | near infrared | red edge | Dense vegetation |
| NDWI | green | near infrared | Open water |
| MNDWI | green | short-wave infrared 1 | Water in towns |
| NDBI | short-wave infrared 1 | near infrared | Built-up land |
| NDMI | near infrared | short-wave infrared 1 | Moisture in plants |
| NDSI | green | short-wave infrared 1 | Snow |
| NBR | near infrared | short-wave infrared 2 | Burnt land |

Burn severity is the difference between two dates: {math}`\text{dNBR} = \text{NBR}_\text{before} - \text{NBR}_\text{after}`.

Two indices add constants for soil and haze:

```{math}
\text{SAVI} = \frac{(N - R)(1 + L)}{N + R + L}, \qquad
\text{EVI} = \frac{2.5\,(N - R)}{N + 6R - 7.5B + 1}
```

with {math}`N`, {math}`R` and {math}`B` the near infrared, red and blue bands.

:::{warning}
SAVI and EVI need reflectance from 0 to 1. Sentinel-2 files store it from 0 to 10000, and the constants then have almost
no effect. Divide by 10000 first. Sentinel-2 products since January 2022 also carry an offset of −1000, which changes
every index if it is ignored.
:::

## Atmospheric correction

Dark object subtraction assumes that the darkest surfaces should be almost black. What they show is haze. For each band the
value below which 1 % of pixels lie, {math}`p_1`, is subtracted:

```{math}
DN' = DN - p_1
```

| Method | What is done |
|---|---|
| `dos1` | The equation above |
| `dos2` | The same, then multiplied by 1.05 |
| `sen2cor` | Divides by 10000 and limits to 0 to 1. This is **not** ESA's Sen2Cor |
| `flaash`, `6s`, `icor` | Not included. A warning is given and `dos1` is used |

The darkest 1 % of pixels therefore become slightly negative.

**Assumes** that the image contains something dark, and that haze is the same everywhere.

## Terrain correction

Slopes facing the sun are bright and shaded slopes dark. The correction divides by how directly the sun hits the slope:

```{math}
\rho_\text{flat} = \rho\,\frac{\cos z}{\cos i}
```

**This is a rough version.** The sun is taken to be 45° above the horizon, and the direction a slope faces is not used. Both
sides of a ridge therefore get the same correction. Steepness is taken from the height difference between pixels without dividing by
the pixel size, so slopes come out too steep. Do not use it for measurements.

## Clouds

| Method | How a pixel is marked as cloud |
|---|---|
| `scl` | The Sentinel-2 scene classification says shadow, cloud, thin cloud or snow (classes 3, 8, 9, 10, 11) |
| `fmask` | The first four bands are bright and similar to each other. This is **not** the published Fmask |
| `threshold` | The first band is above 0.8 |

Use `scl` whenever the product has it. Bright roofs, sand and snow confuse the other two.

Filling clouds takes each missing pixel from the first other scene in your list that has a value. It does not interpolate in
time, whatever `method` says, so put the nearest date first.

## Composites and mosaics

A composite combines many dates into one image. The median is the usual choice, as it ignores a few leftover clouds:

```{math}
\rho(x, y) = \operatorname{median}_t\ \rho_t(x, y)
```

Images on different grids are first resampled to the first one, by position and not by shape. The bands of a median composite
can come from different dates.

## Pansharpening

A sharp grey image {math}`P` adds detail to the colour bands. Each band {math}`M_b` is scaled by the ratio of {math}`P` to
the average of the bands:

```{math}
M_b' = M_b\,\frac{P}{\bar M}
```

`brovey` divides by the sum of the bands instead of the average, so its values are smaller. `gram_schmidt` currently uses the
average, not the full Gram-Schmidt method. Use the results for looking, not for indices.

## Classification

**K-means** groups similar pixels without examples; you name the groups afterwards. **Random forest** learns from examples you
give. Test it on places it has not seen. Pixels next to the training pixels are too similar and make accuracy look better
than it is.

## Where this is in the code

{py:mod}`pygeofetch.processing.preprocessor`, {py:mod}`pygeofetch.processing.indices` and
{py:mod}`pygeofetch.validation.optical_validator`.
