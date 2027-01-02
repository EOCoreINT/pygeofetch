# How it works

What happens inside pygeofetch when you call it: the steps, the methods, the equations, and what each
method assumes. Read these pages to decide whether a result can be trusted, or to change the code.

::::{grid} 1 2 2 3
:gutter: 3
:class-container: gf-cards

:::{grid-item-card} {octicon}`stack;1.1em` Architecture
:link: architecture
:link-type: doc

The parts of the package and how a request moves through them.
:::

:::{grid-item-card} {octicon}`search;1.1em` Search and download
:link: search-and-download
:link-type: doc

From one query to files on disk, step by step.
:::

:::{grid-item-card} {octicon}`plug;1.1em` Providers
:link: providers
:link-type: doc

What an adapter does, and how to write your own.
:::

:::{grid-item-card} {octicon}`checklist;1.1em` Checks before download
:link: checks
:link-type: doc

How unsuitable scenes are found before they cost bandwidth.
:::

:::{grid-item-card} {octicon}`pulse;1.1em` The InSAR chain
:link: insar
:link-type: doc

Every step from two radar images to a velocity map, with its equations.
:::

:::{grid-item-card} {octicon}`broadcast;1.1em` SAR methods
:link: sar
:link-type: doc

Calibration, speckle, terrain correction, thresholds and flood classes.
:::

:::{grid-item-card} {octicon}`image;1.1em` Optical methods
:link: optical
:link-type: doc

Corrections, cloud masks, indices and composites, and how exact each one is.
:::

:::{grid-item-card} {octicon}`shield-check;1.1em` Errors, retries and credentials
:link: reliability
:link-type: doc

What happens when something fails, what is cached, and where logins are kept.
:::
::::
