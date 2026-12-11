"""
P6: the YAML pipeline (flood_map template, step order check, new SAR and
validation steps, output extensions, vectorize no data) and CLI parity with
the command-line walkthrough (docs/workflows/s1-flood-cli.md).
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import numpy as np
import pytest
import yaml
from click.testing import CliRunner

from pygeofetch.processing.pipeline import STEP_TYPES, ProcessingPipeline

ROOT = Path(__file__).resolve().parents[1]


def _template(tmp_path, name):
    from pygeofetch.cli.pipeline_process_commands import proc_pipeline

    out = tmp_path / f"{name}.yaml"
    res = CliRunner().invoke(proc_pipeline, ["template", name, "-o", str(out)])
    assert res.exit_code == 0, res.output
    return out


def test_every_step_type_maps_to_a_client_method():
    from pygeofetch.core.engine import PyGeoFetch

    e = PyGeoFetch()
    assert [
        k for k, (ns, m, _) in STEP_TYPES.items() if not hasattr(getattr(e, ns), m)
    ] == []


@pytest.mark.parametrize(
    "name",
    [
        "ndvi",
        "change_detection",
        "flood_map",
        "urban_mapping",
        "sar_analysis",
        "land_cover",
    ],
)
def test_templates_have_known_steps_in_order(tmp_path, name):
    pl = ProcessingPipeline.from_yaml(_template(tmp_path, name))
    assert pl.check() == []


def test_flood_template_calibrates_first_and_thresholds_automatically(tmp_path):
    d = yaml.safe_load(_template(tmp_path, "flood_map").read_text())
    steps = [next(iter(s)) for s in d["steps"]]
    assert (
        steps.index("terrain_correct")
        < steps.index("despeckle")
        < steps.index("flood_classify")
    )
    fc = d["steps"][steps.index("flood_classify")]["flood_classify"]
    assert "threshold_db" not in fc and fc["layover_shadow_mask"] == "auto"
    assert d["steps"][steps.index("terrain_correct")]["terrain_correct"]["mask"] is True


def test_order_check_and_unknown_steps(tmp_path):
    from pygeofetch.cli.pipeline_process_commands import proc_pipeline

    bad = tmp_path / "old.yaml"
    bad.write_text(
        yaml.dump(
            {
                "name": "old",
                "steps": [
                    {"despeckle": {"filter": "lee"}},
                    {"calibrate": {}},
                    {"flood_map": {"threshold": -15}},
                ],
            }
        )
    )
    pl = ProcessingPipeline.from_yaml(bad)
    assert any(p.startswith("order:") for p in pl.check())
    res = CliRunner().invoke(proc_pipeline, ["validate", str(bad)])
    assert res.exit_code == 0 and "Calibrate" in res.output  # a warning, still valid
    with pytest.warns(UserWarning, match="Calibrate"):
        pl.run(
            tmp_path / "x.tif", tmp_path
        )  # no engine: the steps fail, the warning comes first
    typo = tmp_path / "typo.yaml"
    typo.write_text(yaml.dump({"name": "t", "steps": [{"flood_clasify": {}}]}))
    assert CliRunner().invoke(proc_pipeline, ["validate", str(typo)]).exit_code == 1


# ── running SAR/validation steps through the pipeline ────────────────────

rasterio = pytest.importorskip("rasterio")


def _event(tmp_path):
    """dB post/pre images and a layover/shadow mask, as terrain_correct writes them."""
    import tests.test_flood_classify as tf

    post = tf._write(tmp_path / "post.tif", tf._image("vv", 1, 1))
    pre = tf._write(tmp_path / "pre.tif", tf._image("vv", 0, 0))
    m = np.zeros((tf.H, tf.W), np.uint8)
    m[tf.SHADOW] = 1
    mask = tf._write(
        tmp_path / "post_mask.tif", m, units=None, dtype="uint8", nodata=255
    )
    return post, pre, mask, tf


def test_flood_pipeline_runs_end_to_end(tmp_path, monkeypatch):
    """The flood_map template's chain; terrain_correct (needs a real SAFE) is
    stood in for by a function returning the image and its mask, as the real
    one reports them."""
    from pygeofetch.core.engine import PyGeoFetch
    from pygeofetch.processing.base import ProcessingResult

    post, pre, mask, tf = _event(tmp_path)
    e = PyGeoFetch()
    monkeypatch.setattr(
        e.sar,
        "terrain_correct",
        lambda input, output=None, **kw: ProcessingResult(
            success=True,
            operation="terrain_correct",
            output_path=Path(input),
            metadata={"mask": str(mask)},
        ),
    )
    d = yaml.safe_load(_template(tmp_path, "flood_map").read_text())
    d["steps"][2]["flood_classify"]["pre"] = str(pre)
    (tmp_path / "flood.yaml").write_text(yaml.dump(d))
    pl = ProcessingPipeline.from_yaml(tmp_path / "flood.yaml", engine=e)
    r = pl.run(post, tmp_path / "out")
    assert r.success, r.steps
    names = [Path(o).name for o in r.outputs]
    assert names[-1] == "step04_vectorize.geojson"
    with rasterio.open(tmp_path / "out" / "step03_flood_classify.tif") as s:
        c = s.read(1)
    assert (c[tf.SHADOW] == 255).all()
    rec, prec = tf._scores(c, 1, tf._truth("flood"))
    assert rec > 0.95 and prec > 0.95
    import geopandas as gpd

    polys = gpd.read_file(tmp_path / "out" / "step04_vectorize.geojson")
    assert set(polys["value"]) == {1.0}
    assert polys.area.sum() == pytest.approx(tf._truth("flood").sum() * 100, rel=0.05)


def test_layover_mask_auto_needs_terrain_correct(tmp_path):
    from pygeofetch.core.engine import PyGeoFetch
    from pygeofetch.processing.pipeline import ProcessingStep

    post, pre, _, _ = _event(tmp_path)
    pl = ProcessingPipeline("x", engine=PyGeoFetch())
    pl._steps.append(
        ProcessingStep(
            "flood_classify", {"pre": str(pre), "layover_shadow_mask": "auto"}
        )
    )
    r = pl.run(post, tmp_path)
    assert not r.success and "terrain_correct" in r.steps[0]["error"]


def test_vectorize_threshold_skips_nodata(tmp_path):
    from rasterio.transform import from_origin

    from pygeofetch.processing.postprocessor import PostProcessor

    m = np.zeros((20, 20), np.uint8)
    m[2:6, 2:6] = 1
    m[10:, :] = 255
    p = tmp_path / "m.tif"
    with rasterio.open(
        p,
        "w",
        driver="GTiff",
        width=20,
        height=20,
        count=1,
        dtype="uint8",
        crs="EPSG:32630",
        transform=from_origin(0, 200, 10, 10),
        nodata=255,
    ) as d:
        d.write(m, 1)
    r = PostProcessor().vectorize(p, tmp_path / "v.geojson", threshold=0.5)
    import geopandas as gpd

    g = gpd.read_file(tmp_path / "v.geojson")
    assert r.metadata["n_features"] == 1 and g.area.sum() == pytest.approx(1600)


# ── CLI parity: every command and option in the walkthrough exists ───────


def test_walkthrough_commands_exist():
    from pygeofetch.cli.main import cli

    page = (ROOT / "docs/workflows/s1-flood-cli.md").read_text()
    cmds = re.findall(r"```bash\n(pygeofetch .+?)\n```", page)
    assert len(cmds) >= 15
    for line in cmds:
        words = shlex.split(line)[1:]
        c = cli
        while words and hasattr(c, "commands") and words[0] in c.commands:
            c = c.commands[words.pop(0)]
        assert not hasattr(c, "commands"), f"{line}: not a full command"
        opts = {o for p in c.params for o in p.opts}
        used = [w.split("=")[0] for w in words if w.startswith("--")]
        missing = [u for u in used if u not in opts]
        assert not missing, f"{line}: unknown options {missing}"
