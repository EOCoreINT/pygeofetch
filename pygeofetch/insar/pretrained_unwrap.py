"""The released pyunwrap network, downloaded from Hugging Face and run with its published recipe.

    unwrapper = LearnedUnwrapper.from_pretrained()
    res = unwrapper.unwrap_pair(ifg.interferogram, ifg.coherence, ifg.profile, amplitude_db=ifg.amplitude)

``LearnedUnwrapper`` runs any checkpoint with one prediction per tile and the coherence it is given. The released network
was trained and evaluated differently, so ``PretrainedUnwrapper`` follows that recipe:

* the coherence channel is measured from the scatter of the phase, not taken from the product;
* every tile is predicted in 16 views (8 rotations and flips, each also with the phase reversed); each view is aligned to
  the first by a whole number of cycles and the median is kept. The share of views that agree is the vote;
* tiles are joined by the most common whole-cycle difference on their shared coherent pixels, largest overlap first, and
  every pixel is taken from the tile whose centre is nearest;
* a pixel is trusted when the error probability is low and every view agrees.

What is downloaded: ``config.json`` and the weights in ``.safetensors`` format, which cannot hold code. No Python file
from the model repository is run. The network class comes from the installed ``pyunwrap`` package. The default revision is
pinned, and its weights are compared with a known checksum.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .errors import InputError, ModelLoadError, UnwrapDependencyError
from .learned_unwrap import (
    _MIN_ALIGN_PIXELS,
    LearnedUnwrapConfig,
    LearnedUnwrapper,
    LearnedUnwrapResult,
    Predictor,
    Tile,
    UnwrapModel,
    _amplitude_from_db,
    _as_wrapped_phase,
    load_unwrap_model,
    normalize_amplitude,
    tile_grid,
)

logger = logging.getLogger("pygeofetch.insar.pretrained_unwrap")

PRETRAINED_REPO = "Yamforo/pyunwrap-ambiguitynet"
PRETRAINED_REVISION = "1ed33ccf0ec09919fe3c811d9f85094c5e375f45"
PRETRAINED_SHA256 = "1ac1204d472a51b1317e76accc3db04d08c58d3f241455e904a10dceef8eaac9"

_MIN_COHERENT_OVERLAP = 200  # shared coherent pixels needed to join two tiles on them
NOT_TRUSTED, CHECK, TRUSTED = 0, 1, 2


@dataclass(frozen=True)
class PretrainedConfig(LearnedUnwrapConfig):
    """Settings of the released network. ``load_pretrained_model`` fills them from the release's ``config.json``.

    ``tta``: predict 16 views per tile (the published recipe). False uses one view: faster, without votes.
    ``trust_*`` and ``reject_votes``: the published trust rule. Trusted: error probability below ``trust_error_prob`` and
    votes at least ``trust_votes``. Not trusted: votes below ``reject_votes``. Anything else: check.
    """

    overlap: int = 64
    batch_size: int = 4
    min_coherence: float = 0.15
    warn_median_coherence: float = 0.1
    trained_pixel_m: float = 40.0
    coherence_window: int = 5
    coherence_looks: float = 20.0
    tta: bool = True
    trust_error_prob: float = 0.2
    trust_votes: float = 1.0
    reject_votes: float = 0.75


@dataclass
class PretrainedUnwrapResult(LearnedUnwrapResult):
    """``LearnedUnwrapResult`` plus ``votes`` (share of views that agree), ``trust`` (0 not trusted, 1 check,
    2 trusted) and ``measured_coherence`` (what the network saw). ``residue_prob`` is the error probability.
    """

    votes: Any = None
    trust: Any = None
    measured_coherence: Any = None

    def save(
        self,
        output_dir: Union[str, Path],
        save_png: bool = False,
        mask_unreliable: bool = True,
    ) -> Dict[str, Path]:
        """Write the unwrapped phase files and the network's maps, including ``votes.tif`` and ``trust.tif``.

        Args:
            output_dir: Folder for the files.
            save_png: Also write a picture.
            mask_unreliable: Write no-data where the pixel is not trusted.
        """
        paths = super().save(
            output_dir, save_png=save_png, mask_unreliable=mask_unreliable
        )
        import rasterio

        for name, dtype, nodata in (
            ("votes", "float32", -9999.0),
            ("trust", "uint8", 255),
            ("measured_coherence", "float32", -9999.0),
        ):
            arr = getattr(self, name)
            if arr is None:
                continue
            path = Path(output_dir) / f"{name}.tif"
            with rasterio.open(
                path,
                "w",
                driver="GTiff",
                count=1,
                height=arr.shape[0],
                width=arr.shape[1],
                crs=self.profile.get("crs"),
                transform=self.profile.get("transform"),
                compress="deflate",
                dtype=dtype,
                nodata=nodata,
            ) as dst:
                dst.write(np.asarray(arr, dtype=dtype)[np.newaxis])
            paths[name] = path
        return paths


# ---------------------------------------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------------------------------------


def _hub_error(exc: Exception, repo: str, filename: str) -> ModelLoadError:
    """A message that says what to do. The names are compared because their module differs between hub versions."""
    names = {c.__name__ for c in type(exc).__mro__}
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if "LocalEntryNotFoundError" in names or "OfflineModeIsEnabled" in names:
        why = "it is not in the local cache and Hugging Face could not be reached"
    elif names & {"RepositoryNotFoundError", "GatedRepoError"} or status in (401, 403):
        why = (
            "the repository is private, or does not exist under this name. Ask its authors for access, then run "
            "`hf auth login` or set HF_TOKEN"
        )
    elif "RevisionNotFoundError" in names:
        why = "this revision does not exist"
    elif "EntryNotFoundError" in names:
        why = "the repository does not hold this file"
    else:
        why = f"{type(exc).__name__}: {exc}"
    return ModelLoadError(
        "model_download", f"cannot get {filename} from {repo} on Hugging Face: {why}"
    )


def _fetcher(
    source: Union[str, Path],
    revision: Optional[str],
    token: Optional[str],
    cache_dir: Optional[Union[str, Path]],
    local_files_only: bool,
) -> Callable[[str], Path]:
    """Function that returns the local path of one file of the release (a folder, or a Hugging Face repository)."""
    folder = Path(source).expanduser()
    if folder.is_dir():

        def from_folder(name: str) -> Path:
            path = folder / name
            if not path.is_file():
                raise ModelLoadError("model_load", f"{folder} has no file {name}")
            return path

        return from_folder

    repo = str(source)
    if repo.count("/") != 1 or repo.startswith((".", "/", "~")):
        raise ModelLoadError(
            "model_load",
            f"{repo!r} is neither an existing folder nor a Hugging Face name ('owner/model')",
        )
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise UnwrapDependencyError(
            "model_download",
            "huggingface_hub is not installed; it downloads the model "
            '(pip install "pygeofetch[learned-unwrap]")',
        ) from exc

    def from_hub(name: str) -> Path:
        try:
            return Path(
                hf_hub_download(
                    repo,
                    name,
                    revision=revision,
                    token=token,
                    cache_dir=None if cache_dir is None else str(cache_dir),
                    local_files_only=local_files_only,
                )
            )
        except Exception as exc:
            raise _hub_error(exc, repo, name) from exc

    return from_hub


def read_release_config(path: Union[str, Path], **overrides: Any) -> PretrainedConfig:
    """Settings from a release's ``config.json``. Every setting the recipe needs must be there; none is guessed.

    Args:
        path: The ``config.json`` file.
        overrides: Fields of ``PretrainedConfig`` to replace, for example ``batch_size=1``.
    """
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw["architecture"] != "AmbiguityNet":
            raise ModelLoadError(
                "model_load",
                f"this release holds {raw['architecture']!r}, not an AmbiguityNet",
            )
        channels = int(raw["model_args"]["in_channels"])
        if channels != 3:
            raise ModelLoadError(
                "model_load",
                f"the released recipe has 3 input channels, this model has {channels}",
            )
        fields: Dict[str, Any] = {
            "k_max": float(raw["model_args"]["k_max"]),
            "tile": int(raw["tiling"]["tile"]),
            "overlap": int(raw["tiling"]["overlap"]),
            "min_coherence": float(raw["tiling"]["stitch_coherence"]),
            "coherence_window": int(raw["input"]["coherence_window"]),
            "coherence_looks": float(raw["input"]["looks"]),
            "trained_pixel_m": float(raw["input"]["pixel_m"]),
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ModelLoadError(
            "model_load",
            f"{path} is not a usable release configuration ({type(exc).__name__}: {exc})",
        ) from exc
    return PretrainedConfig(**{**fields, **overrides})


def load_pretrained_model(
    source: Union[str, Path] = PRETRAINED_REPO,
    *,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    local_files_only: bool = False,
    device: Optional[str] = None,
    selftest: str = "warn",
    **overrides: Any,
) -> UnwrapModel:
    """Download a released network, or read it from a folder, and load it.

    Args:
        source: Hugging Face name ("owner/model") or a folder with the same files.
        revision: Commit, tag or branch. None uses the pinned revision for the default model, and the latest
            one for any other.
        token: Hugging Face token. None uses the saved login or the HF_TOKEN variable.
        cache_dir: Folder for the downloaded files. None uses Hugging Face's own cache.
        local_files_only: Use only files that are already downloaded.
        device: Torch device, e.g. "cpu" or "cuda". None chooses one.
        selftest: "warn", "strict" or "off", as in ``load_unwrap_model``.
        overrides: Fields of ``PretrainedConfig`` to replace, for example ``tta=False``.
    """
    if revision is None and str(source) == PRETRAINED_REPO:
        revision = PRETRAINED_REVISION
    get = _fetcher(source, revision, token, cache_dir, local_files_only)
    config_path = get("config.json")
    config = read_release_config(config_path, **overrides)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    weights = str(raw.get("weights", "model.safetensors"))
    if Path(weights).name != weights or not weights.endswith(".safetensors"):
        raise ModelLoadError(
            "model_load", f"the weights must be a .safetensors file, not {weights!r}"
        )
    model = load_unwrap_model(
        get(weights), config=config, device=device, selftest=selftest
    )
    pinned = str(source) == PRETRAINED_REPO and revision == PRETRAINED_REVISION
    if pinned and model.info["sha256"] != PRETRAINED_SHA256:
        raise ModelLoadError(
            "model_load",
            f"the weights of {source} do not match their known checksum; the file is damaged or was changed. "
            f"Delete {model.info['checkpoint']} and download again",
        )
    model.info.update(
        source=str(source),
        revision=revision,
        epoch=raw.get("epoch"),
        config_source=f"release:{source}",
    )
    return model


# ---------------------------------------------------------------------------------------------------------
# the published recipe
# ---------------------------------------------------------------------------------------------------------


def measured_coherence(
    wrapped: np.ndarray,
    valid: Optional[np.ndarray] = None,
    window: int = 5,
    looks: float = 20.0,
) -> np.ndarray:
    """Coherence measured from the scatter of the phase in a window: the network's coherence channel.

    Args:
        wrapped: Wrapped phase, radians.
        valid: True where a pixel may be used. None uses every finite pixel.
        window: Window size, pixels.
        looks: Number of looks the phase scatter is converted with.
    """
    from scipy.ndimage import uniform_filter

    v = np.isfinite(wrapped) if valid is None else np.asarray(valid, dtype=bool)
    z = np.where(v, np.exp(1j * np.where(v, wrapped, 0.0)), 0)
    n = np.maximum(uniform_filter(v.astype(float), window) * window**2, 2.0)
    zr = uniform_filter(z.real, window) * window**2
    zi = uniform_filter(z.imag, window) * window**2
    r2 = (zr**2 + zi**2) / n**2
    r2 = np.clip((n * r2 - 1.0) / (n - 1.0), 1e-6, 1.0)  # small-sample bias removed
    variance = np.clip(-np.log(r2), 0.0, None)
    gamma = 1.0 / np.sqrt(1.0 + 2.0 * looks * variance)
    return np.where(v, gamma, 0.0).astype(np.float32)


def _mode_offset(diff: np.ndarray) -> int:
    """The most common whole number in ``diff``."""
    d = np.round(diff[np.isfinite(diff)]).astype(np.int64)
    if d.size == 0:
        return 0
    lo = int(d.min())
    return int(np.bincount(d - lo).argmax()) + lo


class _VotingPredictor:
    """Median of 16 views of each tile. Keeps the votes of every tile it has predicted, in order."""

    def __init__(self, predictor: Predictor, tta: bool):
        self.predictor = predictor
        self.views: List[Tuple[int, bool, bool]] = (
            [
                (turns, flip, conj)
                for conj in (False, True)
                for flip in (False, True)
                for turns in range(4)
            ]
            if tta
            else [(0, False, False)]
        )
        self.votes: List[np.ndarray] = []

    def __call__(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        ks, ps = [], []
        for turns, flip, conj in self.views:
            view = np.rot90(x, turns, axes=(-2, -1))
            if flip:
                view = np.flip(view, axis=-1)
            if conj:  # the reversed phase has the reversed cycles
                view = np.concatenate([-view[:, :1], view[:, 1:]], axis=1)
            k, p = self.predictor(view)
            k, p = np.asarray(k), np.asarray(p)
            if conj:
                k = -k
            if flip:
                k, p = np.flip(k, axis=-1), np.flip(p, axis=-1)
            ks.append(np.rot90(k, -turns, axes=(-2, -1)))
            ps.append(np.rot90(p, -turns, axes=(-2, -1)))
        stack = np.stack(ks).astype(np.float32)
        for tile in range(stack.shape[1]):
            for view_no in range(1, stack.shape[0]):
                stack[view_no, tile] += _mode_offset(
                    stack[0, tile] - stack[view_no, tile]
                )
        merged = np.round(np.median(stack, axis=0))
        self.votes.extend(np.mean(stack == merged[None], axis=0).astype(np.float32))
        return merged, np.mean(ps, axis=0)


def _join_tiles(
    tiles: Sequence[Tile],
    cycles: Sequence[np.ndarray],
    valid: np.ndarray,
    coherent: np.ndarray,
) -> Tuple[List[int], int]:
    """Whole-cycle offset of every tile, and how many tiles could not be joined to the largest group.

    Two tiles are compared on their shared coherent pixels. Where there are too few, all their shared valid pixels are
    used, after every coherent overlap has been tried.
    """
    edges: List[Tuple[bool, int, int, int, int]] = []
    for a, ta in enumerate(tiles):
        for b in range(a + 1, len(tiles)):
            tb = tiles[b]
            r0, r1 = max(ta.row, tb.row), min(ta.row + ta.height, tb.row + tb.height)
            c0, c1 = max(ta.col, tb.col), min(ta.col + ta.width, tb.col + tb.width)
            if r1 <= r0 or c1 <= c0:
                continue
            use = coherent[r0:r1, c0:c1]
            is_coherent = int(use.sum()) > _MIN_COHERENT_OVERLAP
            if not is_coherent:
                use = valid[r0:r1, c0:c1]
                if int(use.sum()) < _MIN_ALIGN_PIXELS:
                    continue
            diff = (
                cycles[a][r0 - ta.row : r1 - ta.row, c0 - ta.col : c1 - ta.col]
                - cycles[b][r0 - tb.row : r1 - tb.row, c0 - tb.col : c1 - tb.col]
            )[use]
            edges.append((is_coherent, int(use.sum()), a, b, _mode_offset(diff)))
    edges.sort(reverse=True)

    # join the best overlap first (Kruskal); offset[t] is relative to the first tile of its group
    group = list(range(len(tiles)))
    offset = [0] * len(tiles)
    members = {t: [t] for t in range(len(tiles))}
    for _, _, a, b, d in edges:
        ga, gb = group[a], group[b]
        if ga == gb:
            continue
        shift = offset[a] + d - offset[b]  # moves b's group into a's frame
        for t in members.pop(gb):
            group[t] = ga
            offset[t] += shift
            members[ga].append(t)
    largest = max((len(m) for m in members.values()), default=0)
    return offset, len(tiles) - largest


class PretrainedUnwrapper(LearnedUnwrapper):
    """The released network with its published recipe. Make one with ``LearnedUnwrapper.from_pretrained()``.

    The call signatures are those of ``LearnedUnwrapper``. ``coherence`` is optional here: the network measures its own
    from the phase, and a coherence you pass is only stored with the result.
    """

    config: PretrainedConfig

    def __init__(self, model: UnwrapModel):
        if not isinstance(model.config, PretrainedConfig):
            raise TypeError(
                "PretrainedUnwrapper needs a model from load_pretrained_model()"
            )
        super().__init__(model)

    def predict_k(
        self, psi: np.ndarray, coh: np.ndarray, amp: np.ndarray, valid: np.ndarray
    ) -> Dict[str, Any]:
        """Integer cycle map for one scene: 16 views per tile, tiles joined by whole cycles.

        Args:
            psi: Wrapped phase, radians.
            coh: Coherence measured from the phase (``measured_coherence``).
            amp: Linear amplitude. A constant carries no information and becomes 0.5.
            valid: True where a pixel may be used.
        """
        cfg = self.config
        H, W = psi.shape
        Hp, Wp = max(H, cfg.tile), max(W, cfg.tile)
        pad = ((0, Hp - H), (0, Wp - W))
        amp_n = (
            np.full((H, W), 0.5, np.float32)
            if np.ptp(amp) == 0
            else normalize_amplitude(amp)
        )
        phase = np.where(valid, psi, 0.0).astype(np.float32)
        x = np.stack([phase / np.float32(np.pi), coh, amp_n]).astype(np.float32)
        x = np.pad(x, ((0, 0), *pad))
        vpad = np.pad(valid, pad)
        coherent = vpad & np.pad(coh >= cfg.min_coherence, pad)
        tiles = [
            s
            for s in tile_grid((Hp, Wp), cfg.tile, cfg.overlap)
            if vpad[s.row : s.row + s.height, s.col : s.col + s.width].any()
        ]

        voting = _VotingPredictor(self.model.predictor, cfg.tta)
        predicted = list(self._predict_batches(x, tiles, predictor=voting))
        offsets, n_unaligned = _join_tiles(
            tiles, [k for _, k, _ in predicted], vpad, coherent
        )

        k_out = np.zeros((Hp, Wp))
        p_out, v_out = (np.zeros((Hp, Wp), np.float32) for _ in range(2))
        best = np.full((Hp, Wp), np.inf)
        for (s, k, p), votes, off in zip(predicted, voting.votes, offsets):
            # distance to the centre of the part of the tile that lies inside the scene
            h, w = min(s.height, H - s.row), min(s.width, W - s.col)
            sl = (slice(s.row, s.row + h), slice(s.col, s.col + w))
            dist = np.maximum(
                np.abs(np.arange(h) - h / 2)[:, None], np.abs(np.arange(w) - w / 2)
            )
            nearer = dist < best[sl]
            for target, source in ((k_out, k + off), (p_out, p), (v_out, votes)):
                target[sl] = np.where(nearer, source[:h, :w], target[sl])
            best[sl] = np.where(nearer, dist, best[sl])

        p_out, v_out = p_out[:H, :W], v_out[:H, :W]
        trust = np.full((H, W), CHECK, np.uint8)
        trust[(p_out < cfg.trust_error_prob) & (v_out >= cfg.trust_votes)] = TRUSTED
        trust[(v_out < cfg.reject_votes) | ~valid] = NOT_TRUSTED
        return {
            "k": k_out[:H, :W],
            "residue": p_out,
            "spread": None,
            "n_tiles": len(tiles),
            "n_unaligned": n_unaligned,
            "pad_share": 1.0 - (H * W) / float(Hp * Wp),
            "good": trust == TRUSTED,
            "good_rule": (
                f"error probability < {cfg.trust_error_prob:g} and votes >= {cfg.trust_votes:g}"
            ),
            "votes": v_out,
            "trust": trust,
        }

    def unwrap_pair(  # type: ignore[override]
        self,
        interferogram: Any,
        coherence: Optional[Any] = None,
        profile: Optional[Dict[str, Any]] = None,
        reference_date: Optional[str] = None,
        secondary_date: Optional[str] = None,
        nlooks: float = 1.0,
        looks_azimuth: int = 1,
        looks_range: int = 1,
        amplitude: Optional[Any] = None,
        mask: Optional[Any] = None,
        pixel_size_m: Optional[Tuple[float, float]] = None,
        min_region_size: int = 100,
        amplitude_db: Optional[Any] = None,
    ) -> PretrainedUnwrapResult:
        """Unwrap one pair with the published recipe.

        Args:
            interferogram: Complex interferogram or wrapped phase, radians. Complex zeros are no data.
            coherence: Coherence of the product, stored with the result. The network does not use it.
            profile: Rasterio profile of the arrays.
            reference_date: First date, stored with the result.
            secondary_date: Second date, stored with the result.
            nlooks: Equivalent number of looks, stored with the result.
            looks_azimuth: Looks already applied in azimuth; scales the transform.
            looks_range: Looks already applied in range; scales the transform.
            amplitude: Linear amplitude on the same grid. Optional.
            mask: True where a pixel may be used. Optional.
            pixel_size_m: ``(azimuth, range)`` pixel size in metres; used to warn. Optional.
            min_region_size: Smallest connected region kept, pixels.
            amplitude_db: Amplitude in decibels, as ``InterferogramResult.amplitude`` holds it. Optional.
        """
        cfg = self.config
        psi = _as_wrapped_phase(interferogram)
        if np.iscomplexobj(np.asarray(interferogram)):
            psi = np.where(np.asarray(interferogram) == 0, np.nan, psi)
        if mask is not None:
            keep = np.asarray(mask, dtype=bool)
            if keep.shape != psi.shape:
                raise InputError(
                    "unwrap_inputs",
                    f"mask shape {keep.shape} differs from the interferogram {psi.shape}",
                )
            psi = np.where(keep, psi, np.nan)
        if coherence is not None and np.shape(coherence) != psi.shape:
            raise InputError(
                "unwrap_inputs",
                f"coherence shape {np.shape(coherence)} differs from the interferogram {psi.shape}",
            )
        amplitude = _amplitude_from_db(amplitude, amplitude_db)
        if amplitude is None and np.iscomplexobj(np.asarray(interferogram)):
            amplitude = np.abs(np.asarray(interferogram))
        if amplitude is not None:  # a gap in the amplitude is not a gap in the phase
            amp = np.asarray(amplitude, dtype=np.float64)
            known = np.isfinite(amp) & (amp > 0)
            amplitude = (
                np.where(known, amp, np.median(amp[known])) if known.any() else None
            )
        measured = measured_coherence(
            np.asarray(psi, np.float32),
            window=cfg.coherence_window,
            looks=cfg.coherence_looks,
        )
        base = super().unwrap_pair(
            psi,
            measured,
            profile or {},
            reference_date,
            secondary_date,
            nlooks,
            looks_azimuth,
            looks_range,
            amplitude=amplitude,
            pixel_size_m=pixel_size_m,
            min_region_size=min_region_size,
        )
        extra = base.metadata.pop("maps")
        fields = {name: getattr(base, name) for name in base.__dataclass_fields__}
        if coherence is not None:
            fields["coherence"] = np.asarray(coherence)
        return PretrainedUnwrapResult(
            **fields,
            votes=extra["votes"],
            trust=extra["trust"],
            measured_coherence=measured,
        )

    def unwrap(
        self,
        interferogram: Any,
        coherence: Optional[Any] = None,
        amplitude: Optional[Any] = None,
        mask: Optional[Any] = None,
        **kwargs: Any,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """``(unwrapped, conncomp)`` like ``PhaseUnwrapper.unwrap``. The network does not use ``coherence``.

        Args:
            interferogram: Complex interferogram or wrapped phase, radians.
            coherence: Coherence of the product. Optional.
            amplitude: Linear amplitude on the same grid. Optional.
            mask: True where a pixel may be used. Optional.
        """
        res = self.unwrap_pair(
            interferogram, coherence, {}, amplitude=amplitude, mask=mask, **kwargs
        )
        return res.unwrapped_phase, res.conncomp
