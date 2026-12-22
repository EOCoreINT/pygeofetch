"""
Interferogram reliability fixes, seen on the Vienna IW2 stack (2023):

(a, b) ESD on an extract whose crop edge cuts a burst overlap: the backward-
       and forward-look rows of the overlap used to be bounds-checked
       separately, giving e.g. (171, w) against (167, w) and a NumPy
       broadcast error that dropped the pair. They are now paired line by line.
(c)    A geometry-only coregistration (no cross-correlation GCPs) no longer
       reports "RMS mean 0.000 px" as if a residual had been fitted.
(d)    Orbit .EOF files and SAFE annotation .zip files are parsed once per
       file (and sub-swath), not once per call.
"""

from __future__ import annotations

import logging
import math
import os
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pytest

from pygeofetch.insar import _file_cache
from pygeofetch.insar.annotation import (
    BurstInfo,
    SwathTiming,
    parse_burst_info,
    parse_slc_geometry,
)
from pygeofetch.insar.coregister import (
    CoregistrationQuality,
    fit_geometry_first_offsets,
)
from pygeofetch.insar.esd import (
    SENTINEL1_IW_DELTA_F_OVL_HZ,
    estimate_esd_shift_per_burst_overlap,
)
from pygeofetch.insar.geolocation import parse_orbit_file

# ── (a, b) burst overlaps cut by the crop edge ──────────────────────────────

DT = 2.055e-3  # IW azimuth time interval, s
L = 1513  # IW2 lines per burst
OVL = 171  # lines in each burst overlap (as in the Vienna IW2 log)
W = 16  # range columns (small: the shape logic does not depend on width)


def _timing(n_bursts=3):
    t0 = datetime(2023, 9, 5, 16, 43, 20)
    step = timedelta(
        seconds=(L - OVL) * DT
    )  # burst i+1 starts OVL lines before burst i ends
    zeros = np.zeros(L, dtype=np.int32)
    bursts = [
        BurstInfo(i, t0 + i * step, None, -1, zeros, zeros + W - 1)
        for i in range(n_bursts)
    ]
    return SwathTiming(lines_per_burst=L, samples_per_burst=W, bursts=bursts)


def _pair(n_rows, fw_phase=0.0, seed=0):
    """A coherent pair; the secondary's forward-look rows of overlap 0 carry an extra phase."""
    rng = np.random.default_rng(seed)
    ref = (rng.normal(size=(n_rows, W)) + 1j * rng.normal(size=(n_rows, W))).astype(
        np.complex64
    )
    sec = ref.copy()
    # overlap 0: backward rows L-OVL .. L-1, forward rows L .. L+OVL-1
    fw = slice(L, min(L + OVL, n_rows))
    sec[fw] *= np.exp(-1j * fw_phase).astype(np.complex64)
    return ref, sec


def test_unequal_overlap_rows_are_paired_not_broadcast(caplog):
    # crop ends 4 lines into the forward look of overlap 0: 171 backward rows
    # are inside but only 167 forward rows, the shapes of the Vienna failure
    n_rows = L + OVL - 4
    phi = 0.3  # rad of double-difference phase -> a known shift
    ref, sec = _pair(n_rows, fw_phase=phi)
    with caplog.at_level(logging.WARNING, logger="pygeofetch.insar.esd"):
        shift_s, per = estimate_esd_shift_per_burst_overlap(
            ref, sec, _timing(), DT, context="IW2 20230905-20230917"
        )
    assert shift_s is not None
    assert per[0] == pytest.approx(phi / (2 * math.pi * SENTINEL1_IW_DELTA_F_OVL_HZ))
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "[IW2 20230905-20230917] overlap 0" in msg
    assert "171 backward-look and 167 forward-look" in msg
    assert "keeping the 167 lines" in msg


def test_overlap_with_one_look_outside_is_skipped_quietly(caplog):
    # crop ends exactly where the forward look of overlap 0 starts: 0 common rows
    ref, sec = _pair(L)
    with caplog.at_level(logging.WARNING, logger="pygeofetch.insar.esd"):
        shift_s, per = estimate_esd_shift_per_burst_overlap(ref, sec, _timing(), DT)
    assert shift_s is None and per == [None, None]
    msgs = [r.getMessage() for r in caplog.records]
    assert not any("forward-look" in m for m in msgs)  # nothing was trimmed
    assert any("2 outside array bounds" in m for m in msgs)


def test_grid_mismatch_raises_clear_value_error():
    ref, _ = _pair(L + OVL)
    sec = ref[:, : W - 1]
    with pytest.raises(ValueError, match=r"IW2 a-b.*\(1684, 16\).*\(1684, 15\)"):
        estimate_esd_shift_per_burst_overlap(ref, sec, _timing(), DT, context="IW2 a-b")


# ── (c) geometry-only coregistration vs a fitted residual ───────────────────


def _geometry_points():
    rows, cols = np.meshgrid(np.linspace(0, 3000, 5), np.linspace(0, 8000, 5))
    rows, cols = rows.ravel(), cols.ravel()
    return rows, cols, 2.0 + 1e-4 * rows, -1.5 + 2e-5 * cols


def test_geometry_only_has_no_residual_and_says_so(caplog):
    gr, gc, gor, goc = _geometry_points()
    empty = np.empty(0)
    with caplog.at_level(logging.INFO, logger="pygeofetch.insar.coregister"):
        row_fn, _, q = fit_geometry_first_offsets(
            gr, gc, gor, goc, empty, empty, empty, empty
        )
        q.log_summary()
    assert q.mode == "geometry_only" and q.n_gcps_final == 0
    assert not q.has_residual_fit
    assert math.isnan(q.rms_mean) and q.fitted_rms_mean() is None
    assert q.to_dict()["rms_mean"] is None and q.to_dict()["col_residual_std"] is None
    assert not q.is_reliable()
    assert float(row_fn(1000.0, 1000.0)) == pytest.approx(2.1)
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "no cross-correlation GCPs were available" in text
    assert "RMS mean 0.000" not in text


def test_all_gcps_rejected_is_reported_as_such(caplog):
    nan = float("nan")
    q = CoregistrationQuality(
        5,
        0,
        5,
        nan,
        nan,
        nan,
        nan,
        nan,
        nan,
        [],
        2,
        1,
        mode="geometry_only",
        n_geometry_points=40,
    )
    with caplog.at_level(logging.INFO, logger="pygeofetch.insar.coregister"):
        q.log_summary()
    text = caplog.records[-1].getMessage()
    assert "all 5 cross-correlation GCPs were rejected" in text
    assert "from 40 orbit/DEM points" in text and "RMS" not in text


def test_fitted_residual_is_still_reported(caplog):
    gr, gc, gor, goc = _geometry_points()
    rng = np.random.default_rng(1)
    xr, xc = rng.uniform(0, 3000, 12), rng.uniform(0, 8000, 12)
    xor_ = 2.0 + 1e-4 * xr + 0.05 + rng.normal(0, 0.01, 12)
    xoc = -1.5 + 2e-5 * xc + rng.normal(0, 0.01, 12)
    with caplog.at_level(logging.INFO, logger="pygeofetch.insar.coregister"):
        _, _, q = fit_geometry_first_offsets(gr, gc, gor, goc, xr, xc, xor_, xoc)
        q.log_summary()
    assert q.has_residual_fit and q.mode != "geometry_only"
    assert q.fitted_rms_mean() == pytest.approx(q.rms_mean) and q.rms_mean < 0.1
    assert "RMS mean" in caplog.records[-1].getMessage()


# ── (d) parse cache ──────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def _fresh_cache():
    _file_cache.clear_metadata_cache()
    yield
    _file_cache.clear_metadata_cache()


def _eof(path, n=4, x0=7.0e6):
    t0 = datetime(2023, 9, 5, 16, 0, 0)
    osvs = "".join(
        f"<OSV><UTC>UTC={(t0 + timedelta(seconds=10 * k)).isoformat()}</UTC>"
        f'<X unit="m">{x0 + k}</X><Y unit="m">1.0</Y><Z unit="m">2.0</Z>'
        f'<VX unit="m/s">0.1</VX><VY unit="m/s">0.2</VY><VZ unit="m/s">7500.0</VZ></OSV>'
        for k in range(n)
    )
    path.write_text(
        "<Earth_Explorer_File><Data_Block><List_of_OSVs>"
        f"{osvs}</List_of_OSVs></Data_Block></Earth_Explorer_File>"
    )
    return path


def _annotation(n_lines_per_burst):
    t0 = datetime(2023, 9, 5, 16, 43, 20)
    bursts = "".join(
        f"<burst><azimuthTime>{(t0 + timedelta(seconds=2.75 * i)).isoformat()}</azimuthTime>"
        f"<byteOffset>{i}</byteOffset>"
        f"<firstValidSample>{' '.join(['0'] * n_lines_per_burst)}</firstValidSample>"
        f"<lastValidSample>{' '.join(['9'] * n_lines_per_burst)}</lastValidSample></burst>"
        for i in range(3)
    )
    return (
        "<product><imageAnnotation><imageInformation>"
        f"<productFirstLineUtcTime>{t0.isoformat()}</productFirstLineUtcTime>"
        "<azimuthTimeInterval>0.002055</azimuthTimeInterval>"
        "<slantRangeTime>0.0053</slantRangeTime>"
        f"<numberOfLines>{3 * n_lines_per_burst}</numberOfLines>"
        "<numberOfSamples>10</numberOfSamples>"
        "</imageInformation></imageAnnotation><generalAnnotation><productInformation>"
        "<rangeSamplingRate>64345238.1</rangeSamplingRate>"
        "</productInformation></generalAnnotation>"
        f"<swathTiming><linesPerBurst>{n_lines_per_burst}</linesPerBurst>"
        f"<samplesPerBurst>10</samplesPerBurst><burstList>{bursts}</burstList>"
        "</swathTiming></product>"
    )


def _safe_zip(path):
    base = "S1A_IW_SLC__1SDV_20230905T164319_20230905T164346_050195_060AA8_0CD4.SAFE"
    with zipfile.ZipFile(path, "w") as zf:
        for swath, lpb in (("iw1", 4), ("iw2", 5)):
            zf.writestr(
                f"{base}/annotation/s1a-{swath}-slc-vv-20230905t164319-001.xml",
                _annotation(lpb),
            )
    return path


def test_eof_parsed_once_and_copies_are_independent(tmp_path, caplog):
    eof = _eof(tmp_path / "S1A_OPER_AUX_POEORB_OPOD_x_V1_2.EOF")
    with caplog.at_level(logging.INFO, logger="pygeofetch.insar.geolocation"):
        t1, p1, v1 = parse_orbit_file(eof)
        p1.append("changed by caller")
        t2, p2, v2 = parse_orbit_file(str(eof))  # str and Path: the same file
    assert len(p2) == 4 and p2 is not p1
    assert sum("orbit state vectors" in r.getMessage() for r in caplog.records) == 1
    assert _file_cache.metadata_cache_stats() == {"hits": 1, "misses": 1, "entries": 1}


def test_changed_eof_is_parsed_again(tmp_path):
    eof = _eof(tmp_path / "orbit.EOF")
    assert len(parse_orbit_file(eof)[0]) == 4
    _eof(eof, n=6)
    st = os.stat(eof)
    os.utime(eof, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
    assert len(parse_orbit_file(eof)[0]) == 6
    assert _file_cache.metadata_cache_stats()["misses"] == 2


def test_annotation_cached_per_zip_and_subswath(tmp_path, caplog):
    z = _safe_zip(tmp_path / "scene.zip")
    with caplog.at_level(logging.INFO, logger="pygeofetch.insar.annotation"):
        b2 = parse_burst_info(z, member_hint="IW2")
        b2.bursts.clear()  # a caller changing its copy must not change the cache
        b2_again = parse_burst_info(z, "iw2")  # positional and lower case: same key
        b1 = parse_burst_info(z, member_hint="IW1")
        g2 = parse_slc_geometry(z, member_hint="IW2")
        parse_slc_geometry(z, member_hint="IW2")
    assert len(b2_again.bursts) == 3 and b2_again.lines_per_burst == 5
    assert b1.lines_per_burst == 4 and g2.lines_per_burst == 5
    assert _file_cache.metadata_cache_stats() == {"hits": 2, "misses": 3, "entries": 3}
    parsed = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("Parsed")
    ]
    assert len(parsed) == 3
    assert any("burst metadata (IW2)" in m for m in parsed)
    assert any("burst metadata (IW1)" in m for m in parsed)
    assert any("SLC geometry (IW2)" in m for m in parsed)


def test_file_like_objects_are_not_cached(tmp_path):
    z = _safe_zip(tmp_path / "scene.zip")
    with open(z, "rb") as fh:
        parse_burst_info(fh, member_hint="IW2")
    assert _file_cache.metadata_cache_stats()["entries"] == 0
