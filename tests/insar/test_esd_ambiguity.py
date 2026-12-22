"""ESD ambiguity: when the coherence scan may move off k = 0, and when the first stage pins k = 0 without a scan."""

from __future__ import annotations

import numpy as np
import pytest

from pygeofetch.insar.interferogram import (
    ESD_PEAK_TOLERANCE,
    InterferogramGenerator,
    _choose_esd_ambiguity,
)

# The coherence scans of the two Vienna pairs (Sentinel-1 track 73, IW1) for which argmax chose k = +1 and broke
# triplet closure (1.3 rad); k = 0 is right: the triplets close with it.
VIENNA_0917_1011 = {
    -4: 0.30333,
    -3: 0.30881,
    -2: 0.31311,
    -1: 0.31612,
    0: 0.31776,
    1: 0.31796,
    2: 0.31671,
    3: 0.31405,
    4: 0.31005,
}
VIENNA_1210_1222 = {
    -4: 0.39029,
    -3: 0.39928,
    -2: 0.40631,
    -1: 0.4112,
    0: 0.41376,
    1: 0.41382,
    2: 0.4114,
    3: 0.40659,
    4: 0.3995,
}
# A pair that closes: argmax already k = 0.
VIENNA_0905_0917 = {
    -4: 0.42243,
    -3: 0.43323,
    -2: 0.44126,
    -1: 0.44629,
    0: 0.44814,
    1: 0.44669,
    2: 0.44207,
    3: 0.4344,
    4: 0.42391,
}


@pytest.mark.parametrize("scan", [VIENNA_0917_1011, VIENNA_1210_1222])
def test_peak_between_ambiguities_keeps_zero(scan):
    k, peak = _choose_esd_ambiguity(scan)
    assert max(scan, key=scan.get) == 1  # what argmax picked
    assert k == 0 and abs(peak - 1) > ESD_PEAK_TOLERANCE and 0.25 < peak < 0.75


def test_peak_on_zero():
    k, peak = _choose_esd_ambiguity(VIENNA_0905_0917)
    assert k == 0 and abs(peak) < ESD_PEAK_TOLERANCE


@pytest.mark.parametrize("true_k", [-3, 2, 5])
def test_real_misregistration_is_kept(true_k):
    """A first stage off by whole ambiguities: coherence peaks on that k, and it is accepted."""
    ks = range(-6, 7)
    scan = {k: 0.5 - 0.002 * (k - true_k) ** 2 for k in ks}
    assert _choose_esd_ambiguity(scan) == (true_k, pytest.approx(true_k))


def test_slightly_off_peak_is_still_accepted():
    scan = {k: 0.5 - 0.002 * (k - 2.15) ** 2 for k in range(-4, 5)}
    k, peak = _choose_esd_ambiguity(scan)
    assert k == 2 and peak == pytest.approx(2.15)


def test_peak_at_scan_end_has_no_vertex():
    scan = {k: 0.3 + 0.01 * k for k in range(-4, 5)}
    assert _choose_esd_ambiguity(scan) == (4, None)


def _gen(policy="auto", **ctx):
    g = InterferogramGenerator.__new__(InterferogramGenerator)
    g._esd_ambiguity_scan = policy
    g._tops_ctx = ctx
    return g


def test_geometry_only_with_precise_orbits_is_not_scanned():
    scan, why = _gen(
        coreg_mode="geometry_only", coreg_n=0, coreg_rms_px=None, orbits_precise=True
    )._esd_scan_needed(0.102)
    assert scan is False and "precise orbits" in why


def test_geometry_only_without_precise_orbits_is_scanned():
    scan, _ = _gen(
        coreg_mode="geometry_only", coreg_n=0, coreg_rms_px=None, orbits_precise=False
    )._esd_scan_needed(0.102)
    assert scan is True


def test_cross_correlation_rule_unchanged():
    assert (
        _gen(
            coreg_mode="geometry_first", coreg_n=40, coreg_rms_px=0.1
        )._esd_scan_needed(0.102)[0]
        is False
    )
    assert (
        _gen(coreg_mode="geometry_first", coreg_n=4, coreg_rms_px=0.5)._esd_scan_needed(
            0.102
        )[0]
        is True
    )


def test_policies_override():
    ctx = dict(coreg_mode="geometry_only", orbits_precise=True)
    assert _gen("always", **ctx)._esd_scan_needed(0.1)[0] is True
    assert _gen("never", coreg_mode=None)._esd_scan_needed(0.1)[0] is False
