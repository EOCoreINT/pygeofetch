# The InSAR chain

Radar interferometry (InSAR) compares the phase of two radar images of the same place to measure how far the ground moved
towards or away from the satellite. This page explains every step pygeofetch takes, the equation behind it, and what it
assumes. To run the chain, see [InSAR](../processing/sar-insar/insar.md).

## The whole chain

```{raw} html
<ol class="gf-steps">
<li><b>Prepare</b>Read the two images, their orbits and the elevation model. Check that they can be paired.</li>
<li><b>Align</b>Find where each pixel of the first image lies in the second, and resample.</li>
<li><b>Correct the bursts</b>Measure the last tiny shift along the track, and join the bursts.</li>
<li><b>Interfere</b>Multiply one image by the conjugate of the other.</li>
<li><b>Remove geometry</b>Subtract the phase caused by the orbits and the terrain.</li>
<li><b>Average and filter</b>Combine neighbouring pixels to reduce noise. Filtering is optional.</li>
<li><b>Estimate coherence</b>Measure how reliable the phase is at each pixel.</li>
<li><b>Unwrap</b>Turn phase that repeats every cycle into continuous phase.</li>
<li><b>Correct the air</b>Optional. Reduce delays from the atmosphere.</li>
<li><b>Invert</b>Combine many pairs into motion over time and a velocity.</li>
</ol>
```

{py:meth}`InterferogramGenerator.process_pair <pygeofetch.insar.interferogram.InterferogramGenerator.process_pair>` runs
everything from preparing to coherence for one pair. Unwrapping and the steps after it are separate calls, so you can look
at each result before going on.

## What the phase contains

The phase of an interferogram is a sum:

```{math}
\phi = \phi_\text{flat} + \phi_\text{topo} + \phi_\text{motion} + \phi_\text{atmosphere} + \phi_\text{noise}
```

Only the third term is wanted. The chain removes or reduces the others, and what is left of them is the error of the
result.

:::{important}
**Sign.** In pygeofetch a positive phase means a **longer** path, so positive motion is **away** from the satellite. Ground
that sinks gives positive values. Many published maps, including the European Ground Motion Service, use the opposite sign.
Reverse yours before comparing.
:::

## Alignment

Two images must match to a small fraction of a pixel. The default method computes the match from geometry.

For a ground point {math}`P`, taken from the elevation model, the satellite sees it when the line of sight is at right
angles to the flight direction. With {math}`S(t)` the satellite's position and {math}`V(t)` its velocity:

```{math}
V(t)\cdot\big(P - S(t)\big) = 0, \qquad R = \lvert P - S(t)\rvert = \frac{c\,\tau}{2}
```

The time {math}`t` gives the row, and the range {math}`R`, through the echo time {math}`\tau`, gives the column. Doing this
for both images gives the offset between them everywhere.

The images themselves then check the geometry. Small patches are matched by cross-correlation, and outliers are removed.
What happens next depends on how many good patches remain:

| Good patches | Correction added to the geometry |
|---|---|
| 8 or more | A plane |
| 2 to 7 | One constant shift |
| Fewer | None; the result is flagged |

**Assumes** accurate orbits and an elevation model with ellipsoidal heights. If yours has heights above sea level, give the
difference with `dem_geoid_offset_m`.

### Resampling Sentinel-1

During each burst the antenna sweeps, which puts a fast phase ramp on the data. Interpolating across it would damage the
phase, so the ramp is removed first and put back afterwards:

```{math}
\psi(\eta) = \pi k_t (\eta - \eta_\text{ref})^2 + 2\pi f_\text{dc}(\eta - \eta_\text{ref})
```

Here {math}`\eta` is time within the burst, {math}`k_t` the sweep rate and {math}`f_\text{dc}` the Doppler centre, all
from the product's own annotation.

## Burst correction

For Sentinel-1, an error along the track of one thousandth of a row, about 1.4 cm, already leaves a visible phase jump
between bursts. Enhanced spectral diversity (ESD) measures this shift where two bursts overlap. The same ground is seen from two
angles there, so a shift {math}`\Delta t` appears as a phase difference:

```{math}
\Delta t = \frac{\Delta\phi}{2\pi\,\Delta f}
```

{math}`\Delta f`, the difference in Doppler frequency, is about 5 kHz. The bursts are then joined at the middle of each overlap.

**Limit.** The phase repeats, so the shift is only known up to a multiple of about 0.1 rows. With precise orbits the
smallest answer is used. Otherwise the candidates are compared by coherence.

**Switch it on.** This step needs the original zip files and `use_real_burst_processing=True`. It is off by default.

## Interferogram and geometry

Each pixel of the first image is multiplied by the conjugate of the second:

```{math}
I = s_1\, s_2^{*}, \qquad \phi = \arg I = \frac{4\pi}{\lambda}\,(R_2 - R_1)
```

Most of this phase comes from the satellite not being in quite the same place. It is computed from the orbits and heights
{math}`h` and subtracted:

```{math}
\phi_\text{geom}(h) = \phi_\text{flat} + k_1 h + \tfrac{1}{2}k_2 h^2
```

{math}`\phi_\text{flat}` is the phase of a smooth Earth, and {math}`k_1` and {math}`k_2` describe how phase grows with height.
They are computed exactly on a grid of points and interpolated between them. {math}`k_1` also gives the perpendicular
baseline, with {math}`\theta` the incidence angle:

```{math}
B_\perp = \frac{\lambda\, R \sin\theta}{4\pi}\, k_1
```

This is done at full resolution, before averaging, because on steep ground the phase can change by radians from one pixel to
the next.

**Limits.** An error in the elevation model becomes phase, about 0.04 radians per metre at a 50 m baseline for Sentinel-1.
In layover and shadow only the smooth Earth part is removed.

## Averaging and filtering

**Multilooking** averages blocks of complex pixels. Noise falls, and so does resolution.

**The Goldstein filter** is optional and off by default. It works on small overlapping tiles. In each, the spectrum
{math}`S` is multiplied by its own strength, so strong, regular fringes are kept and scattered noise is reduced:

```{math}
S_\text{filtered} = S \cdot \lvert S\rvert^{\alpha}
```

{math}`\alpha` runs from 0, no filtering, to 1, and is 0.5 by default when the filter is on. A filtered interferogram looks
better than it is: filtering can create smooth fringes in noise, so judge quality from the coherence.

## Coherence

Coherence tells how alike the two images are, from 0 (noise) to 1 (identical):

```{math}
\gamma = \frac{\left\lvert\sum s_1 s_2^{*}\right\rvert}{\sqrt{\sum\lvert s_1\rvert^2\ \sum\lvert s_2\rvert^2}}
```

The sums run over a window of 5 by 5 pixels at full resolution.

**Limits.** With few pixels in the window, pure noise does not give zero: 25 independent pixels of noise average about 0.18.
Coherence can also be too low on steep slopes, because the terrain phase changes inside the window and is not removed
first.

## Quality grades

Each pair gets a grade, and the reasons are saved with it:

| Grade | Meaning |
|---|---|
| `science` | Every step ran as intended |
| `quicklook` | A step was skipped or flagged. Look before you measure |
| `degraded` | A step failed and was worked around. Only with `on_error="degrade"` |

By default a failed step stops the pair with an error, so a poor result is not mistaken for a good one.

## Unwrapping

Measured phase lies between {math}`-\pi` and {math}`\pi`. Unwrapping finds the whole number of cycles {math}`k` to add at
each pixel:

```{math}
\phi = \psi + 2\pi k
```

There is no unique answer from one image. SNAPHU, the default, looks for the most likely one, trusting coherent pixels more.
It also labels connected regions. Within a region differences are reliable. Between regions a whole number of cycles may be
missing, and {py:func}`bridge_unwrap_regions <pygeofetch.insar.unwrap.bridge_unwrap_regions>` estimates it. Learned and
hybrid unwrappers are available too. They were tuned on simulated data, so compare them with SNAPHU on your area.

**Assumes** that neighbouring pixels differ by less than half a cycle, about 1.4 cm of motion for Sentinel-1. Faster changes,
as at the edge of a landslide, are wrapped wrongly and without warning.

## Atmosphere

Water vapour and pressure delay the signal by amounts that can reach several centimetres. Three corrections are available.

| Method | Idea | Limit |
|---|---|---|
| Elevation | Fits phase against height and subtracts it | Also removes real motion that follows height; skipped if the fit is weak |
| Weather model (ERA5) | Delay from modelled air | Coarse; misses local weather |
| GACOS | Ready-made delay maps | You have to request the maps |

A vertical delay {math}`Z` is turned into phase along the line of sight:

```{math}
\phi_\text{atm} = \frac{4\pi}{\lambda}\,\frac{Z}{\cos\theta}
```

An ionosphere correction exists, but its data download has not been tested from start to finish.

## Time series

A single pair gives the motion between two dates. The small baseline method (SBAS) combines many pairs to find the motion at
every date.

### Checking closure

Around a triangle of three dates, correct phases add up to nearly zero:

```{math}
\phi_{ij} + \phi_{jk} - \phi_{ik} = 2\pi n
```

If {math}`n` is not zero, one pair has an unwrapping error. Whole cycles are corrected on the least coherent pair of the triangle.
A mistake shared by several pairs can go unseen, and a pair in no triangle cannot be checked.

### Solving

Each pair measures the difference between two dates. With {math}`A` the table of which dates each pair links,
{math}`d` the measurements and {math}`W` the weights, each pixel is solved by weighted least squares:

```{math}
\hat{x} = (A^{T} W A)^{-1} A^{T} W d, \qquad d = \frac{\lambda}{4\pi}\,\phi, \qquad w = \gamma^2
```

Measurements below 0.3 coherence are left out. A pixel whose remaining pairs do not connect all dates gets no value.

An error {math}`\Delta h` in the elevation model leaves a part that follows the baseline rather than time. It is fitted
together with the velocity {math}`v` and removed, if the baselines allow the two to be told apart:

```{math}
x = c + v\,t + g\,B_\perp
```

### Velocity and its error

The velocity is the slope of a straight line through the dates. With {math}`r` the distances from that line and
{math}`n` dates, its standard error is:

```{math}
\sigma_v = \frac{\sqrt{\sum r^2/(n-2)}}{\sqrt{\sum (t-\bar t)^2}}
```

**Limits.** This error assumes that dates are independent and motion is steady. It does not see a shared error, such as an
unstable reference pixel, and is usually too small.

:::{warning}
In the current version, a network of **more than 64 pairs** can give wrong values at pixels where some pairs are below the
coherence limit. Pixels that are good in every pair are not affected. Use at most 64 pairs in one inversion until this is
fixed.
:::

## What the result means

- **It is relative.** All motion is measured against the reference pixel. If that moves, the whole map shifts.
- **It is one direction.** Only motion along the line of sight is seen. North to south motion is almost invisible.
- **Vertical motion is an assumption.** {math}`d_\text{vertical} = d / \cos\theta` is only right if nothing moves sideways.
  Two viewing directions, ascending and descending, are needed to separate the two.
- **It needs stable surfaces.** Crops, forest, water and snow usually lose coherence.
- **Removing a trend removes wide motion.** `remove_spatial_trends` cannot tell an orbit error from a whole basin that sinks.

Compare with ground data, such as GNSS or levelling, before relying on a number.

## Where this is in the code

{py:mod}`pygeofetch.insar.interferogram`, {py:mod}`pygeofetch.insar.coregister`, {py:mod}`pygeofetch.insar.esd`,
{py:mod}`pygeofetch.insar.topo`, {py:mod}`pygeofetch.insar.unwrap`, {py:mod}`pygeofetch.insar.atmosphere` and
{py:mod}`pygeofetch.insar.timeseries`.
