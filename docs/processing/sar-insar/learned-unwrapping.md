# Unwrapping with the pyunwrap model

[pyunwrap](https://github.com/EOCoreINT/pyunwrap) provides a trained network, AmbiguityNet, that predicts the whole number of
phase cycles at every pixel of a wrapped Sentinel-1 interferogram. pygeofetch downloads the released model from Hugging Face and
runs it the way it was tested:

```python
from pygeofetch.insar import LearnedUnwrapper

unwrapper = LearnedUnwrapper.from_pretrained()
res = unwrapper.unwrap_pair(
    result.interferogram, result.coherence, result.profile, amplitude_db=result.amplitude,
)
```

Use it where coherence is low and SNAPHU struggles. Where coherence is good, SNAPHU is already reliable and remains the
default in pygeofetch.

:::{tip}
**Want more detail?** This page shows how to use the model in pygeofetch. The
[pyunwrap documentation](https://pyunwrap.readthedocs.io/en/latest/) explains [how the method works](https://pyunwrap.readthedocs.io/en/latest/how-it-works/index.html),
[how well it was tested](https://pyunwrap.readthedocs.io/en/latest/results/index.html) and [how to train your own](https://pyunwrap.readthedocs.io/en/latest/guides/training.html).
:::

:::{important}
**Access.** The model repository
[`Yamforo/pyunwrap-ambiguitynet`](https://huggingface.co/Yamforo/pyunwrap-ambiguitynet) is private while the research is under
review. Until it is public, you need access from the authors and a Hugging Face login.
:::

## How it works

```{raw} html
<ol class="gf-steps">
<li><b>Download</b>Get the settings and the weights from Hugging Face. Later runs use the local copy.</li>
<li><b>Check</b>Compare the weights with a known checksum, and test the network on a simple simulated tile.</li>
<li><b>Prepare</b>Measure the coherence from the scatter of the phase, and scale the amplitude.</li>
<li><b>Predict</b>Cut the scene into tiles. Predict each one in 16 turned, flipped and reversed views, and keep the median.</li>
<li><b>Join</b>Line the tiles up by whole cycles where they overlap.</li>
<li><b>Rebuild</b>Add the cycles to the measured phase, and give every pixel a trust level.</li>
</ol>
```

The network does not predict the unwrapped phase itself. It predicts the integer {math}`k`, and the phase is rebuilt from the
measured wrapped phase {math}`\psi`:

```{math}
\phi = \psi + 2\pi k
```

Wrapping the result again therefore always gives back the measured phase. The network can choose a wrong cycle, but it cannot
change the measurement.

## Install

```bash
pip install "pygeofetch[learned-unwrap]"
```

This installs PyTorch, `huggingface_hub`, `safetensors` and `pyunwrap-insar`, which holds the network's definition. It needs
Python 3.10 or newer. A GPU is recommended. The model also runs on a CPU, but more slowly.

## Log in to Hugging Face

While the repository is private, log in once with a token that has read access:

```bash
hf auth login
```

On a server, set the `HF_TOKEN` environment variable instead. Do not write a token into a script or notebook.

## Make the interferogram

```python
from pygeofetch.insar import InterferogramGenerator

result = InterferogramGenerator().process_pair(
    "ref.tif", "sec.tif", dem="dem.tif",
    reference_safe_zip="ref.SAFE.zip", secondary_safe_zip="sec.SAFE.zip",
    reference_orbit_file="ref.EOF", secondary_orbit_file="sec.EOF",
    looks_azimuth=2, looks_range=8,
)
```

Choose the looks with care. The model was trained on **C-band phase with square pixels of about 40 m and about 20 looks**. Far
from that, its results are untested. Leave the Goldstein filter off, which is the default: the training simulator makes
unfiltered phase, and a filter makes noisy phase look better than it is.

## Download and load the model

```python
from pygeofetch.insar import LearnedUnwrapper

unwrapper = LearnedUnwrapper.from_pretrained()
```

The first call downloads 98 MB. The files are kept in `~/.cache/huggingface` and used again.

| Argument | Use |
|---|---|
| `source` | Another Hugging Face model, or a folder with the same files |
| `revision` | A commit, tag or branch. The default model is fixed to one tested commit |
| `token` | A token, if you are not logged in. Prefer the login or `HF_TOKEN` |
| `device` | `"cpu"` or `"cuda"`. Chosen for you if left out |
| `local_files_only` | `True` uses only files that are already downloaded |
| `cache_dir` | Another folder for the downloaded files |
| `batch_size` | Tiles predicted at once, 4 by default. Use 1 if the GPU runs out of memory |
| `tta` | `False` uses one view instead of 16. Faster, but the votes then say nothing |

**What is downloaded.** Only `config.json` and `model.safetensors`, a format that cannot hold code. No program from the model
repository is run.

## Unwrap a pair

```python
res = unwrapper.unwrap_pair(
    result.interferogram, result.coherence, result.profile,
    reference_date=result.reference_date, secondary_date=result.secondary_date,
    amplitude_db=result.amplitude,
)
print(f"{res.reliable_fraction:.0%} of pixels trusted")
res.save("unwrapped/")
```

:::{important}
`result.amplitude` from pygeofetch is in **decibels**, so pass it as `amplitude_db`. Use `amplitude` only for linear amplitude.
:::

The scene can have any size. The coherence you pass is only stored with the result. The network measures its own from the
phase, as in training, and the two will differ.

| In the result | Meaning |
|---|---|
| `unwrapped_phase` | Unwrapped phase, radians |
| `ambiguity_map` | Whole cycles {math}`k` |
| `trust` | 2 trusted, 1 check, 0 not trusted |
| `votes` | Share of the 16 views that agree, 0 to 1 |
| `residue_prob` | The network's own probability that the cycle is wrong |
| `measured_coherence` | Coherence as the network sees it |
| `conncomp` | Connected areas of trusted pixels. 0 where a pixel is not trusted |
| `metadata["quality"]` | Every check that was made, and the flags it raised |
| `metadata["model"]` | The model, its revision and its checksum |

`save` writes the maps as GeoTIFF. Pixels that are not trusted are written as no data, unless you pass
`mask_unreliable=False`.

## Decide which pixels to trust

| Level | Rule | Share that differs from HyP3, Mexico City |
|---|---|---|
| Trusted | Error probability below 0.2 and all 16 views agree | 0.18 % |
| Check | Everything in between | 6.4 % |
| Not trusted | Fewer than 12 of the 16 views agree | 39.5 % |

With three or more connected pairs, also test triplet closure. A pixel whose three interferograms do not add up to zero has a
wrong cycle in at least one of them. The pyunwrap page [Stacks and closure](https://pyunwrap.readthedocs.io/en/latest/guides/stacks.html) shows how to test it and how to
correct the cycles it proves wrong.

Every result carries the flag `model_not_validated_on_real_data` until you pass `real_data_validated=True` to
`from_pretrained`. Do that only after you have checked the model on your own area.

:::{tip}
{py:meth}`SBASTimeSeries.invert <pygeofetch.insar.timeseries.SBASTimeSeries.invert>` leaves out pixels with coherence below 0.3
by default. That removes most of the pixels this model is meant to help. Lower `coherence_threshold` if you want them in the
time series, and use a mask to leave out the ones that are not trusted.
:::

## Combine it with SNAPHU

{py:class}`HybridUnwrapper <pygeofetch.insar.hybrid_unwrap.HybridUnwrapper>` takes the network where coherence is 0.15 or less
and where SNAPHU gave no answer, and SNAPHU elsewhere. It also lines up SNAPHU's separate areas by whole cycles:

```python
from pygeofetch.insar import HybridUnwrapper, PhaseUnwrapper

hybrid = HybridUnwrapper(unwrapper, PhaseUnwrapper(cost_mode="defo"))
res = hybrid.unwrap_pair(
    result.interferogram, result.coherence, result.profile,
    nlooks=16, amplitude_db=result.amplitude,
)
```

Set `nlooks` to the looks of your interferogram, here 2 × 8. SNAPHU needs `pip install snaphu`. `res.provenance` tells which
method supplied each pixel: 1 SNAPHU, 2 the network, 3 SNAPHU in an area that could not be lined up.

:::{note}
This is pygeofetch's own hybrid. It chooses by the coherence **you pass**, while the published hybrid chooses by the coherence
measured from the phase. The published hybrid results below therefore do not apply to it directly.
:::

## How well it works

Results of the released model with 16 views, from the pyunwrap evaluation. Hybrid means the network below a measured
coherence of 0.15 and SNAPHU elsewhere:

| Test | Measure | SNAPHU | Network alone | Hybrid |
|---|---|---|---|---|
| 400 simulated tiles, all pixels | Correct cycles, higher is better | 96.55 % | 98.03 % | 98.16 % |
| 400 simulated tiles, low coherence and moving ground | Correct cycles, higher is better | 92.61 % | 95.59 % | 95.68 % |
| Mexico City, windows held out of training | Closure failures, lower is better | 0.81 % | 0.13 % | 0.13 % |
| Upper Silesia, a site never seen in training | Closure failures, lower is better | 21.36 % | 9.16 % | 9.29 % |

The data, the baselines and the figures are on the [pyunwrap results pages](https://pyunwrap.readthedocs.io/en/latest/results/index.html). Read these with care:

- **Closure shows consistency, not truth.** At Upper Silesia, adding no cycles at all fails closure on only 5.54 %, fewer than
  any method, and that does not make it right.
- **On coherent ground there is little to gain.** On the simulated tiles SNAPHU is slightly better there, 99.93 % against
  99.75 %.
- **These tests were run with pyunwrap.** On the same simulated scene, `from_pretrained` gave identical cycles, votes and error
  probabilities.

## Limits

- Trained for Sentinel-1 C-band. Other satellites and wavelengths are untested.
- Like every unwrapping, the result is known only up to one constant for the whole scene. Choose a stable reference area.
- At most 10 cycles either side of zero can be predicted within one tile.
- It is a research model. Compare it with SNAPHU on your area, and do not rely on it alone where safety is at stake.

## Work without a connection

Once the files are downloaded, use the local copy only:

```python
unwrapper = LearnedUnwrapper.from_pretrained(local_files_only=True)
```

To move the model to a computer without internet, download it to a folder and load that folder there:

```bash
hf download Yamforo/pyunwrap-ambiguitynet config.json model.safetensors --local-dir ambiguitynet
```

```python
unwrapper = LearnedUnwrapper.from_pretrained("ambiguitynet")
```

## Your own checkpoint

`LearnedUnwrapper.from_checkpoint` loads a network you trained yourself. It predicts each tile once and uses the coherence you
pass, so it does not follow the recipe on this page:

```python
from pygeofetch.insar import LearnedUnwrapConfig

mine = LearnedUnwrapper.from_checkpoint("best.pt", config=LearnedUnwrapConfig(tile=256, overlap=128, k_max=10.0))
```

## If something goes wrong

| Message or sign | Likely cause | What to do |
|---|---|---|
| `the repository is private, or does not exist` | Not logged in, or no access | Ask the authors for access, then run `hf auth login` |
| `not in the local cache` | No connection, and the files were never downloaded | Connect once, or load a folder |
| `do not match their known checksum` | The file is damaged or was changed | Delete the file named in the message and download again |
| `huggingface_hub is not installed` | The optional packages are missing | `pip install "pygeofetch[learned-unwrap]"` |
| `CUDA out of memory` | Too little GPU memory. The batch is already reduced for you | Use `device="cpu"` |
| Flag `amplitude_not_supplied` | No amplitude was given | Pass `amplitude_db` |
| Flag `tiles_unaligned` | Parts of the scene do not touch, or are joined only through no data | Do not compare the phase between those parts |
| Flag `pixel_geometry_outside_training` | Pixels are far from 40 m, or not square | Change the looks |

## See also

- [InSAR](insar.md): how to make the interferogram and the time series
- [The InSAR chain](../../how-it-works/insar.md): what unwrapping does and what it assumes
- [pyunwrap documentation](https://pyunwrap.readthedocs.io/en/latest/): the method, the results, the simulator and every function
- [Trust levels](https://pyunwrap.readthedocs.io/en/latest/guides/trust-levels.html): the rules, and how they were tested
- [pyunwrap on GitHub](https://github.com/EOCoreINT/pyunwrap): the source code and the notebooks
