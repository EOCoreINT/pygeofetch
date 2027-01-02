# SAR and InSAR

Radar backscatter, interferometry and displacement, all in Python.

::::{grid} 1 2 2 3
:gutter: 3
:class-container: gf-cards

:::{grid-item-card} {octicon}`broadcast;1.1em` SAR
:link: sar
:link-type: doc

Calibration, speckle, terrain correction and flood mapping.
:::

:::{grid-item-card} {octicon}`pulse;1.1em` InSAR
:link: insar
:link-type: doc

Interferograms, unwrapping and displacement time series.
:::

:::{grid-item-card} {octicon}`cpu;1.1em` Unwrapping with the pyunwrap model
:link: learned-unwrapping
:link-type: doc

A trained network for noisy phase, downloaded from Hugging Face.
:::

:::{grid-item-card} {octicon}`mortar-board;1.1em` Worked example: Portuguese Bend landslide
:link: insar-palos-verdes-tutorial
:link-type: doc

One real run, checked against GPS.
:::

:::{grid-item-card} {octicon}`arrow-switch;1.1em` Optical offset tracking
:link: optical-offset-tracking
:link-type: doc

Displacement from pairs of optical images.
:::

:::{grid-item-card} {octicon}`stack;1.1em` Advanced modules
:link: advanced-modules
:link-type: doc

Four modules that build on the InSAR and optical chains.
:::
::::

```{toctree}
:hidden:

sar
insar
learned-unwrapping
insar-palos-verdes-tutorial
optical-offset-tracking
advanced-modules
```
