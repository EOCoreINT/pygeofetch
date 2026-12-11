"""
Provenance sidecars (Ground Rule 5): every SAR processing step writes
``<output>.json`` recording operation, parameters, inputs and outputs with
SHA-256, and software versions. A sidecar failure never fails the step.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.processing import provenance  # noqa: E402
from pygeofetch.processing.sar import SARProcessor  # noqa: E402


def _write(path, data, units="linear power", transform=None):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:32631",
        transform=transform or from_origin(500000, 4000000, 10, 10),
    ) as dst:
        dst.write(data.astype("float32"), 1)
        dst.update_tags(UNITS=units)
    return path


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


@pytest.fixture
def power(tmp_path):
    rng = np.random.default_rng(0)
    return _write(tmp_path / "in.tif", rng.gamma(4, 0.25, (16, 16)) * 0.05)


def test_despeckle_sidecar_contents(tmp_path, power):
    r = SARProcessor().despeckle(
        power, filter="lee", window=5, num_looks=4.4, output=str(tmp_path / "d.tif")
    )
    assert r.success, r.error
    side = provenance.sidecar_path(r.output_path)
    assert side.name == "d.tif.json"
    assert r.metadata["provenance"] == str(side)
    doc = json.loads(side.read_text())
    assert doc["schema"] == "pygeofetch.provenance/1"
    assert doc["operation"] == "sar.despeckle"
    assert doc["parameters"]["filter"] == "lee"
    assert doc["parameters"]["num_looks"] == 4.4
    assert doc["parameters"]["input_scale"] == "linear"
    (inp,) = doc["inputs"]
    assert inp["role"] == "input" and inp["sha256"] == _sha(power)
    assert doc["outputs"][0]["sha256"] == _sha(r.output_path)
    assert doc["software"]["pygeofetch"]
    assert "numpy" in doc["software"] and "python" in doc["software"]


@pytest.mark.parametrize("op", ["multilook", "calibrate", "flood_map", "coherence"])
def test_every_sar_operation_writes_a_sidecar(tmp_path, power, op):
    sar = SARProcessor()
    out = str(tmp_path / f"{op}.tif")
    if op == "multilook":
        r = sar.multilook(power, output=out)
    elif op == "calibrate":
        dn = _write(tmp_path / "dn.tif", np.full((8, 8), 100.0), units="DN")
        r = sar.calibrate(
            dn, calibration_constant=500.0, incidence_angle=35.0, output=out
        )
    elif op == "flood_map":
        db = _write(tmp_path / "db.tif", np.full((8, 8), -20.0), units="dB")
        r = sar.flood_map(db, threshold=-15.0, output=out)
    else:
        a = _write(tmp_path / "a.tif", np.ones((8, 8)))
        b = _write(tmp_path / "b.tif", np.ones((8, 8)))
        r = sar.coherence(a, b, window=3, output=out)
    assert r.success, r.error
    doc = provenance.read_sidecar(r.output_path)
    assert doc["operation"] == f"sar.{op}"
    assert all("sha256" in i for i in doc["inputs"])


def test_collocate_sidecar_lists_all_outputs(tmp_path):
    from pygeofetch.processing.preprocessor import Preprocessor

    m = _write(tmp_path / "m.tif", np.ones((8, 8)))
    a = _write(
        tmp_path / "a.tif",
        np.ones((8, 8)),
        transform=from_origin(500020, 3999980, 10, 10),
    )
    b = _write(
        tmp_path / "b.tif",
        np.ones((8, 8)) * 2,
        transform=from_origin(500010, 3999990, 10, 10),
    )
    r = Preprocessor().collocate([a, b], master=m, output_dir=tmp_path / "o")
    assert r.success, r.error
    doc = provenance.read_sidecar(r.output_path)
    assert doc["operation"] == "preprocess.collocate"
    assert [i["role"] for i in doc["inputs"]] == ["master", "input", "input"]
    assert len(doc["outputs"]) == 2


def test_sidecar_failure_does_not_fail_the_step(tmp_path, power, monkeypatch):
    def boom(*a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(provenance, "write_sidecar", boom)
    r = SARProcessor().despeckle(power, output=str(tmp_path / "d.tif"))
    assert r.success
    assert "disk full" in r.metadata["provenance_error"]


def test_env_switch_disables_sidecars(tmp_path, power, monkeypatch):
    monkeypatch.setenv("PYGEOFETCH_PROVENANCE", "0")
    r = SARProcessor().despeckle(power, output=str(tmp_path / "d.tif"))
    assert r.success
    assert not provenance.sidecar_path(r.output_path).exists()
    assert "provenance" not in r.metadata


def test_failed_step_writes_no_sidecar(tmp_path):
    r = SARProcessor().despeckle(
        tmp_path / "missing.tif", output=str(tmp_path / "d.tif")
    )
    assert not r.success
    assert not provenance.sidecar_path(tmp_path / "d.tif").exists()


def test_parameters_are_made_json_safe(tmp_path):
    out = _write(tmp_path / "o.tif", np.ones((2, 2)))
    provenance.write_sidecar(
        out,
        "x",
        {
            "p": tmp_path,
            "n": np.float32(1.5),
            "t": (1, 2),
            "nan": float("nan"),
            "arr": np.zeros((3, 4)),
        },
    )
    doc = provenance.read_sidecar(out)
    assert doc["parameters"] == {
        "p": str(tmp_path),
        "n": 1.5,
        "t": [1, 2],
        "nan": "nan",
        "arr": "<array shape=(3, 4)>",
    }
