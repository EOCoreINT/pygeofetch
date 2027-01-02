"""The released pyunwrap network: download, configuration and the published recipe. No torch and no connection needed."""

import json
import sys
import types

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("rasterio")

from pygeofetch.insar import learned_unwrap as lu  # noqa: E402
from pygeofetch.insar import pretrained_unwrap as pu  # noqa: E402
from pygeofetch.insar.errors import (  # noqa: E402
    InputError,
    ModelLoadError,
    UnwrapDependencyError,
)

TWO_PI = 2 * np.pi

RELEASE = {
    "architecture": "AmbiguityNet",
    "weights": "model.safetensors",
    "model_args": {"in_channels": 3, "k_max": 10.0},
    "epoch": 52,
    "input": {"coherence_window": 5, "looks": 20, "pixel_m": 40.0},
    "tiling": {"tile": 64, "overlap": 32, "stitch_coherence": 0.15},
}


def band_predictor(shift=False):
    """Stands in for the network: k follows the phase, so it turns, flips and reverses with its input.

    ``shift`` adds another whole-cycle constant to every tile of every call, as a real network may.
    """
    rng = np.random.default_rng(0)

    def predict(x):
        k = np.round(4 * x[:, 0])
        if shift:
            k = k + rng.integers(-5, 6, (len(x), 1, 1))
        return k, np.full(k.shape, 0.05)

    return predict


def make_unwrapper(predictor=None, **settings):
    settings = {"tile": 64, "overlap": 32, **settings}
    model = lu.UnwrapModel(
        predictor or band_predictor(), pu.PretrainedConfig(**settings), {}
    )
    return pu.PretrainedUnwrapper(model)


def smooth_phase(shape=(150, 130)):
    rows, cols = np.mgrid[: shape[0], : shape[1]]
    return 2.5 * np.sin(cols / 40.0) * np.cos(rows / 35.0)


def same_up_to_a_constant(a, b):
    d = (a - b)[np.isfinite(a) & np.isfinite(b)]
    return np.ptp(d) == 0


# -- recipe -----------------------------------------------------------------------------------------------


def test_tiles_with_different_constants_are_joined():
    psi = smooth_phase()
    res = make_unwrapper(band_predictor(shift=True)).unwrap_pair(psi)
    assert same_up_to_a_constant(res.ambiguity_map, np.round(4 * psi / np.pi))
    assert np.all(res.votes == 1.0)
    assert "tiles_unaligned" not in res.metadata["quality"]["flags"]


def test_an_empty_corner_does_not_stop_the_joining():
    psi = smooth_phase()
    psi[:70, :70] = np.nan  # the whole first tile is no data
    res = make_unwrapper(band_predictor(shift=True)).unwrap_pair(psi)
    valid = np.isfinite(psi)
    k = np.where(valid, res.ambiguity_map, np.nan)
    assert same_up_to_a_constant(k, np.round(4 * psi / np.pi))
    assert np.array_equal(np.isfinite(res.unwrapped_phase), valid)
    assert np.all(res.conncomp[~valid] == 0)


def test_separate_areas_are_flagged():
    psi = smooth_phase((64, 300))
    psi[:, 60:240] = np.nan
    res = make_unwrapper(band_predictor(shift=True)).unwrap_pair(psi)
    assert "tiles_unaligned" in res.metadata["quality"]["flags"]


def test_rewrapping_returns_the_measured_phase():
    psi = smooth_phase()
    res = make_unwrapper(band_predictor(shift=True)).unwrap_pair(psi)
    error = np.angle(np.exp(1j * (res.unwrapped_phase - psi)))
    assert np.abs(error).max() < 1e-4


def test_every_view_is_undone():
    x = np.random.default_rng(1).uniform(-1, 1, (2, 3, 32, 32)).astype(np.float32)
    voting = pu._VotingPredictor(band_predictor(), tta=True)
    k, _ = voting(x)
    assert len(voting.views) == 16
    assert np.array_equal(k, np.round(4 * x[:, 0]))
    assert np.all(np.array(voting.votes) == 1.0)


def test_votes_and_trust_follow_the_published_rule():
    calls = []
    edge = np.ones((64, 64), bool)
    edge[1:-1, 1:-1] = False  # looks the same after every turn and flip

    def predict(x):
        calls.append(1)
        k = np.zeros(x[:, 0].shape)
        if 2 <= len(calls) <= 6:  # 5 of the 16 views disagree on the edge
            k[:, edge] = 1
        return k, np.full(k.shape, 0.05)

    psi = np.zeros((64, 64))
    res = make_unwrapper(predict).unwrap_pair(psi)
    assert res.votes[0, 5] == pytest.approx(11 / 16)
    assert res.trust[0, 5] == pu.NOT_TRUSTED
    assert res.trust[30, 30] == pu.TRUSTED
    assert res.conncomp[30, 30] == 1 and res.conncomp[0, 5] == 0


def test_a_high_error_probability_is_not_trusted_fully():
    def predict(x):
        return np.zeros(x[:, 0].shape), np.full(x[:, 0].shape, 0.3)

    res = make_unwrapper(predict).unwrap_pair(np.zeros((64, 64)))
    assert np.all(res.trust == pu.CHECK) and res.reliable_fraction == 0


def test_one_view_when_tta_is_off():
    calls = []

    def predict(x):
        calls.append(len(x))
        return np.zeros(x[:, 0].shape), np.zeros(x[:, 0].shape)

    make_unwrapper(predict, tta=False).unwrap_pair(np.zeros((64, 64)))
    assert calls == [1]


def test_memory_errors_shrink_the_batch():
    seen = []

    def predict(x):
        seen.append(len(x))
        if len(x) > 1:
            raise RuntimeError("CUDA out of memory")
        return np.round(4 * x[:, 0]), np.zeros(x[:, 0].shape)

    psi = smooth_phase()
    res = make_unwrapper(predict).unwrap_pair(psi)
    assert seen[0] > 1 and seen[-1] == 1
    assert same_up_to_a_constant(res.ambiguity_map, np.round(4 * psi / np.pi))


# -- input ------------------------------------------------------------------------------------------------


def capture():
    seen = []

    def predict(x):
        seen.append(np.array(x))
        return np.zeros(x[:, 0].shape), np.zeros(x[:, 0].shape)

    return seen, predict


def test_decibels_and_linear_amplitude_give_the_same_input():
    amp = np.random.default_rng(2).rayleigh(50, (64, 64))
    inputs = []
    for kw in ({"amplitude": amp}, {"amplitude_db": 20 * np.log10(amp)}):
        seen, predict = capture()
        make_unwrapper(predict, tta=False).unwrap_pair(np.zeros((64, 64)), **kw)
        inputs.append(seen[0])
    np.testing.assert_allclose(inputs[0], inputs[1], atol=1e-6)
    assert np.ptp(inputs[0][0, 2]) > 0.5


def test_both_amplitudes_are_refused():
    with pytest.raises(InputError, match="not both"):
        make_unwrapper().unwrap_pair(
            np.zeros((64, 64)),
            amplitude=np.ones((64, 64)),
            amplitude_db=np.ones((64, 64)),
        )


def test_missing_amplitude_becomes_one_half_and_is_flagged():
    seen, predict = capture()
    res = make_unwrapper(predict, tta=False).unwrap_pair(np.zeros((64, 64)))
    assert np.all(seen[0][0, 2] == 0.5)
    assert "amplitude_not_supplied" in res.metadata["quality"]["flags"]


def test_a_gap_in_the_amplitude_is_not_a_gap_in_the_phase():
    amp = np.random.default_rng(3).rayleigh(50, (64, 64))
    amp[10:20, 10:20] = np.nan
    res = make_unwrapper().unwrap_pair(np.zeros((64, 64)), amplitude=amp)
    assert np.isfinite(res.unwrapped_phase).all()


def test_the_network_measures_its_own_coherence():
    rng = np.random.default_rng(4)
    psi = np.angle(np.exp(1j * rng.normal(0, 0.2, (64, 64))))
    psi[:, 32:] = rng.uniform(-np.pi, np.pi, (64, 32))
    product = np.full((64, 64), 0.9)
    seen, predict = capture()
    res = make_unwrapper(predict, tta=False).unwrap_pair(psi, product)
    assert np.array_equal(res.coherence, product)
    assert np.array_equal(seen[0][0, 1], res.measured_coherence)
    assert res.measured_coherence[:, :28].mean() > 0.6
    assert res.measured_coherence[:, 36:].mean() < 0.2


def test_complex_zeros_and_the_mask_are_no_data():
    ifg = np.ones((64, 64), np.complex64)
    ifg[:10] = 0
    mask = np.ones((64, 64), bool)
    mask[-10:] = False
    res = make_unwrapper().unwrap_pair(ifg, mask=mask)
    assert np.isnan(res.unwrapped_phase[:10]).all()
    assert np.isnan(res.unwrapped_phase[-10:]).all()
    assert np.isfinite(res.unwrapped_phase[10:-10]).all()


def test_the_result_is_saved_with_votes_and_trust(tmp_path):
    from rasterio.transform import from_origin

    profile = {"crs": "EPSG:32614", "transform": from_origin(0, 0, 40, 40)}
    res = make_unwrapper().unwrap_pair(np.zeros((64, 64)), None, profile)
    paths = res.save(tmp_path)
    for name in ("unwrapped_phase", "votes", "trust", "measured_coherence"):
        assert paths[name].is_file()
    assert "maps" not in res.metadata
    json.dumps(res.metadata)


# -- the release ------------------------------------------------------------------------------------------


@pytest.fixture
def release(tmp_path):
    folder = tmp_path / "release"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps(RELEASE))
    (folder / "model.safetensors").write_bytes(b"weights")
    return folder


@pytest.fixture
def no_network_class(monkeypatch):
    """Replace the torch loader: returns a model with the configuration it was given."""
    opened = []

    def load(path, *, config, device, selftest):
        opened.append(str(path))
        info = {"sha256": lu._sha256(path), "checkpoint": str(path)}
        return lu.UnwrapModel(band_predictor(), config, info)

    monkeypatch.setattr(pu, "load_unwrap_model", load)
    return opened


def fake_hub(monkeypatch, folder=None, error=None):
    calls = []

    def hf_hub_download(repo, name, **kw):
        calls.append((repo, name, kw))
        if error is not None:
            raise error
        return str(folder / name)

    module = types.ModuleType("huggingface_hub")
    module.hf_hub_download = hf_hub_download
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    return calls


def test_settings_come_from_the_release(release):
    cfg = pu.read_release_config(release / "config.json", batch_size=1)
    assert (cfg.tile, cfg.overlap, cfg.k_max) == (64, 32, 10.0)
    assert (cfg.coherence_window, cfg.coherence_looks) == (5, 20.0)
    assert cfg.batch_size == 1 and cfg.tta


@pytest.mark.parametrize(
    "change",
    [
        {"architecture": "Other"},
        {"tiling": {"tile": 64}},
        {"model_args": {"in_channels": 5, "k_max": 10.0}},
    ],
)
def test_an_unusable_release_is_refused(release, change):
    (release / "config.json").write_text(json.dumps({**RELEASE, **change}))
    with pytest.raises(ModelLoadError):
        pu.read_release_config(release / "config.json")


def test_from_pretrained_reads_a_folder(release, no_network_class):
    unwrapper = lu.LearnedUnwrapper.from_pretrained(release)
    assert isinstance(unwrapper, pu.PretrainedUnwrapper)
    assert unwrapper.model.info["epoch"] == 52
    assert unwrapper.unwrap_pair(smooth_phase()).reliable_fraction > 0.9


def test_only_settings_and_weights_are_downloaded(
    monkeypatch, release, no_network_class
):
    calls = fake_hub(monkeypatch, release)
    lu.LearnedUnwrapper.from_pretrained("someone/model", token="secret")
    assert [name for _, name, _ in calls] == ["config.json", "model.safetensors"]
    assert all(kw["token"] == "secret" for _, _, kw in calls)
    assert all(kw["revision"] is None for _, _, kw in calls)


def test_the_default_model_is_pinned_and_checked(
    monkeypatch, release, no_network_class
):
    calls = fake_hub(monkeypatch, release)
    with pytest.raises(ModelLoadError, match="checksum"):
        lu.LearnedUnwrapper.from_pretrained()
    assert {(repo, kw["revision"]) for repo, _, kw in calls} == {
        (pu.PRETRAINED_REPO, pu.PRETRAINED_REVISION)
    }
    monkeypatch.setattr(
        pu, "PRETRAINED_SHA256", lu._sha256(release / "model.safetensors")
    )
    assert lu.LearnedUnwrapper.from_pretrained().model.info["revision"]


@pytest.mark.parametrize("weights", ["model.pt", "../model.safetensors"])
def test_only_safetensors_inside_the_release(release, no_network_class, weights):
    (release / "config.json").write_text(json.dumps({**RELEASE, "weights": weights}))
    with pytest.raises(ModelLoadError, match="safetensors"):
        lu.LearnedUnwrapper.from_pretrained(release)
    assert no_network_class == []


@pytest.mark.parametrize(
    "name, text",
    [
        ("RepositoryNotFoundError", "hf auth login"),
        ("GatedRepoError", "hf auth login"),
        ("LocalEntryNotFoundError", "not in the local cache"),
        ("RevisionNotFoundError", "revision does not exist"),
    ],
)
def test_download_errors_say_what_to_do(monkeypatch, name, text):
    fake_hub(monkeypatch, error=type(name, (Exception,), {})("hidden"))
    with pytest.raises(ModelLoadError, match=text) as caught:
        lu.LearnedUnwrapper.from_pretrained("someone/model", token="secret")
    assert "secret" not in str(caught.value)


def test_a_missing_package_is_named(monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    with pytest.raises(UnwrapDependencyError, match="learned-unwrap"):
        lu.LearnedUnwrapper.from_pretrained()


def test_a_wrong_path_is_not_sent_to_hugging_face(monkeypatch):
    calls = fake_hub(monkeypatch)
    with pytest.raises(ModelLoadError, match="neither an existing folder"):
        lu.LearnedUnwrapper.from_pretrained("./missing/model")
    assert calls == []


# -- the existing classes ---------------------------------------------------------------------------------


def test_learned_unwrapper_keeps_its_own_rule_and_takes_decibels():
    psi = smooth_phase()
    coh = np.full(psi.shape, 0.8)
    coh[:20] = 0.1
    amp = np.random.default_rng(5).rayleigh(50, psi.shape)
    unwrapper = lu.LearnedUnwrapper(
        lu.UnwrapModel(
            band_predictor(), lu.LearnedUnwrapConfig(tile=64, overlap=32), {}
        )
    )
    a = unwrapper.unwrap_pair(psi, coh, {}, amplitude=amp)
    b = unwrapper.unwrap_pair(psi, coh, {}, amplitude_db=20 * np.log10(amp))
    assert same_up_to_a_constant(a.ambiguity_map, np.round(4 * psi / np.pi))
    assert np.array_equal(a.unwrapped_phase, b.unwrapped_phase)
    assert np.all(a.conncomp[:20] == 0) and np.all(a.conncomp[20:] > 0)
    assert a.k_spread is not None and "maps" not in a.metadata


def test_the_hybrid_accepts_the_released_network():
    from pygeofetch.insar.hybrid_unwrap import HybridUnwrapper
    from pygeofetch.insar.unwrap import UnwrapResult

    psi = smooth_phase()
    truth = np.round(4 * psi / np.pi)

    class Classical:
        def unwrap_pair(self, phase, coherence, profile, **kw):
            return UnwrapResult(
                unwrapped_phase=phase + TWO_PI * (truth + 3),
                conncomp=np.ones(phase.shape, int),
                coherence=coherence,
                profile=profile,
                reliable_fraction=1.0,
            )

    coh = np.full(psi.shape, 0.8)
    coh[:30] = 0.1
    hybrid = HybridUnwrapper(make_unwrapper(), Classical())
    res = hybrid.unwrap_pair(psi, coh, {}, amplitude_db=np.zeros(psi.shape))
    assert same_up_to_a_constant(res.ambiguity_map, truth)
    assert set(np.unique(res.provenance)) == {1, 2}
