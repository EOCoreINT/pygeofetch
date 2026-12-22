"""Stack jobs: the job file, the output store, and a full run with every download and heavy step faked.

The real ``plan_synchronized_pairs``, ``MapGrid``, ``merge_pixels`` and ``save_binned``/``load_binned`` are used, so
the binned pairs are checked against the notebook's own computation.
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from pygeofetch.insar import stack_job as sj
from pygeofetch.insar.mapgrid import MapGrid, load_binned, merge_pixels
from pygeofetch.insar.stack_job import JOB_TEMPLATE, JobSpec, OutputStore, StackJob

AOI = (16.18, 48.12, 16.58, 48.32)
DATES = ["2023-01-08", "2023-01-20", "2023-02-01", "2023-02-13"]


# --- job file -------------------------------------------------------------------------------------------
def test_template_parses_with_its_defaults():
    spec = JobSpec.from_dict(yaml.safe_load(JOB_TEMPLATE))
    assert spec.aoi == AOI and spec.track == 73 and spec.pass_direction == "ASCENDING"
    default = JobSpec(aoi=AOI, start="2023-01-01", end="2024-01-01")
    for block in ("sync", "pairs", "interferogram", "grid"):
        assert getattr(spec, block) == getattr(default, block)
    assert spec.binned_name == "binned_pairs_iw1_iw2_coh0.05.npz"


def test_bad_job_files():
    with pytest.raises(ValueError, match="unknown key"):
        JobSpec.from_dict(dict(aoi=AOI, start="2023-01-01", end="2023-02-01", trak=73))
    with pytest.raises(ValueError, match="unknown key"):
        JobSpec.from_dict(
            dict(aoi=AOI, start="2023-01-01", end="2023-02-01", grid=dict(spacing=60))
        )
    with pytest.raises(ValueError, match="aoi"):
        JobSpec(aoi=(1, 2, 0, 3), start="2023-01-01", end="2023-02-01")
    with pytest.raises(ValueError, match="download"):
        JobSpec(aoi=AOI, start="2023-01-01", end="2023-02-01", download="some")


def test_partial_block_keeps_other_defaults_and_paths_are_relative_to_the_file(
    tmp_path,
):
    f = tmp_path / "job.yaml"
    f.write_text(
        yaml.safe_dump(
            dict(
                aoi=list(AOI),
                start="2023-01-01",
                end="2023-02-01",
                grid=dict(spacing_m=90),
                work_dir="w",
                output="out",
            )
        )
    )
    spec = JobSpec.load(f)
    assert spec.grid == dict(
        spacing_m=90, min_pixel_coherence=0.05, min_pair_coherence=0.20
    )
    assert (
        Path(spec.work_dir) == tmp_path / "w" and Path(spec.output) == tmp_path / "out"
    )


# --- output store ---------------------------------------------------------------------------------------
def test_folder_store(tmp_path):
    store = OutputStore(str(tmp_path / "out"))
    src = tmp_path / "a.txt"
    src.write_text("x")
    assert Path(store.put(src)).read_text() == "x"
    assert (
        store.get("a.txt", tmp_path / "b.txt")
        and (tmp_path / "b.txt").read_text() == "x"
    )
    assert not store.get("missing", tmp_path / "c.txt")


class FakeS3:
    def __init__(self):
        self.objects = {}

    def upload_file(self, filename, bucket, key):
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def download_file(self, bucket, key, filename):
        Path(filename).write_bytes(self.objects[(bucket, key)])


def test_s3_store(tmp_path):
    s3 = FakeS3()
    store = OutputStore("s3://bucket/jobs/vienna/", s3_client=s3)
    src = tmp_path / "a.txt"
    src.write_text("x")
    assert store.put(src) == "s3://bucket/jobs/vienna/a.txt"
    assert ("bucket", "jobs/vienna/a.txt") in s3.objects
    assert store.get("a.txt", tmp_path / "b.txt") and not store.get(
        "nope", tmp_path / "c.txt"
    )
    with pytest.raises(ValueError):
        OutputStore("s3:///x", s3_client=s3)


# --- a full run with fakes ------------------------------------------------------------------------------
GRID = MapGrid(AOI, spacing_m=600)


def _pixels(a, b, swath):
    """Deterministic pixels of one sub-swath's pair: IW1 the west part of the AOI, IW2 the east, overlapping."""
    seed = abs(hash((a, b, swath))) % 2**32
    rng = np.random.default_rng(seed)
    n = 4000
    west, east = (AOI[0], AOI[0] + 0.25) if swath == "IW1" else (AOI[0] + 0.2, AOI[2])
    return dict(
        lon=rng.uniform(west, east, n),
        lat=rng.uniform(AOI[1], AOI[3], n),
        phase=rng.uniform(-np.pi, np.pi, n),
        coherence=rng.uniform(0.3, 0.9, n),
    )


class Calls:
    def __init__(self):
        self.process_pair = 0
        self.fetch = 0
        self.search = 0


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    calls = Calls()

    def search(client, aoi_bbox, start_date, end_date, **kw):
        calls.search += 1
        items = [
            SimpleNamespace(
                date=d,
                datetime=f"{d}T16:43:00",
                name=f"S1A_IW_SLC__1SDV_{d.replace('-', '')}-SLC",
            )
            for d in DATES
        ]
        return items, {}

    import pygeofetch.insar.archive as archive
    import pygeofetch.insar.stack_selection as stack_selection

    monkeypatch.setattr(stack_selection, "search_and_select_consistent_stack", search)
    monkeypatch.setattr(archive, "item_date", lambda s: s.date)
    monkeypatch.setattr(archive, "item_name", lambda s: s.name)
    monkeypatch.setattr(archive, "item_track", lambda s: 73)
    monkeypatch.setattr(archive, "item_direction", lambda s: "ASCENDING")

    import pygeofetch.utils.run_record as run_record

    def cached_dem(client, aoi, path, height):
        Path(path).write_text("dem")
        return Path(path)

    monkeypatch.setattr(run_record, "cached_dem", cached_dem)
    monkeypatch.setattr(run_record, "read_raster", lambda p: np.full((4, 4), 180.0))

    import pygeofetch.insar.burst_access as ba

    monkeypatch.setattr(
        ba,
        "plan_scene_bursts",
        lambda url, aoi, **kw: SimpleNamespace(name=url.rsplit("/", 1)[-1][:-4]),
    )

    def fetch(plan, out_dir, session=None):
        calls.fetch += 1
        z = Path(out_dir) / f"{plan.name}.zip"
        with zipfile.ZipFile(z, "w") as zf:
            zf.writestr(f"{plan.name}.SAFE/manifest.safe", "m")
        return z

    monkeypatch.setattr(ba, "fetch_scene_bursts", fetch)
    import pygeofetch.core.orbits as orbits

    def fetch_orbit(product_name, output_dir, orbit_type):
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        f = Path(output_dir) / f"{product_name}.EOF"
        f.write_text("o")
        return str(f)

    monkeypatch.setattr(orbits, "fetch_orbit_file", fetch_orbit)

    def sync(dates, zips, orbit_files, centre, min_majority_dates, redundancy):
        res = [
            SimpleNamespace(
                date1=a,
                date2=b,
                sync_offset_ms=1.0 if (a, b) != (DATES[0], DATES[2]) else 9.0,
            )
            for i, a in enumerate(dates)
            for b in dates[i + 1 :]
        ]
        return list(dates), {"sync_results": res, "bridge_only_dates": []}

    monkeypatch.setattr(stack_selection, "select_burst_synchronized_dates", sync)

    import rasterio

    class Extractor:
        def __init__(self, polarisation):
            pass

        def extract_consistent_stack(self, zips, aoi, out, resume, azimuth_margin_px):
            assert azimuth_margin_px == 200.0
            return {d: str(Path(out) / f"{d}.tif") for d in zips}, {
                "matched_swath": "IW1",
                "reference_rows": 1000,
            }

        def extract_scene(
            self,
            zip_path,
            aoi,
            output_dir,
            label,
            resume,
            preferred_swath,
            azimuth_margin_px,
        ):
            return str(Path(output_dir) / f"{label}_{preferred_swath}.tif")

    import pygeofetch.insar as insar

    monkeypatch.setattr(insar, "SLCExtractor", Extractor)

    class Src:
        height = 900

        def __init__(self, path):
            self.path = path

        def tags(self):
            return {"matched_swath": "IW2"}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(rasterio, "open", lambda p: Src(p))

    class Result:
        def __init__(self, a, b):
            self.a, self.b = a, b
            self.perpendicular_baseline_m = -42.0
            self.esd_azimuth_shift_px = 0.001
            self.coherence = np.full((3, 3), 0.6)

        def save(self, folder, auto_visualize=True):
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "result.json").write_text(json.dumps(dict(a=self.a, b=self.b)))

    class Generator:
        def __init__(self, esd_enabled, use_real_burst_processing):
            pass

        def process_pair(
            self, reference, secondary, reference_date, secondary_date, **kw
        ):
            calls.process_pair += 1
            assert (
                kw["looks_azimuth"] == 2
                and kw["looks_range"] == 8
                and kw["goldstein_alpha"] == 0.5
            )
            assert (
                Path(kw["reference_safe_zip"]).exists()
                and Path(kw["secondary_safe_zip"]).exists()
            )
            return Result(reference_date, secondary_date)

    monkeypatch.setattr(insar, "InterferogramGenerator", Generator)
    import pygeofetch.insar.interferogram as interferogram

    monkeypatch.setattr(
        interferogram.InterferogramResult,
        "load",
        staticmethod(lambda folder: Result(*Path(folder).name.split("_"))),
    )

    import pygeofetch.insar.mapgrid as mapgrid

    def masked(folder, dem, min_coherence):
        a, b = Path(folder).name.split("_")
        sw = "IW1" if Path(folder).parent.name == "interferograms" else "IW2"
        px = _pixels(a, b, sw)
        px["phase"] = np.where(px["coherence"] >= min_coherence, px["phase"], np.nan)
        return px

    monkeypatch.setattr(mapgrid, "masked_pixels", masked)
    return calls


def _spec(tmp_path, **kw):
    d = dict(
        aoi=AOI,
        start="2023-01-01",
        end="2023-02-20",
        name="test",
        track=73,
        pass_direction="ASCENDING",
        preflight=False,
        grid=dict(spacing_m=600),
        pairs=dict(max_span_days=24, sync_max_ms=5.0),
        work_dir=str(tmp_path / "work"),
        output=str(tmp_path / "out"),
    )
    d.update(kw)
    return JobSpec(**d)


def test_full_run_matches_the_notebook_computation(tmp_path, fakes):
    job = StackJob(_spec(tmp_path), client=object())
    summary = job.run()
    # 24-day span: 5 candidates; 01-08 -> 02-01 is over 5 ms and not needed as a bridge
    expected = [
        ("2023-01-08", "2023-01-20"),
        ("2023-01-20", "2023-02-01"),
        ("2023-01-20", "2023-02-13"),
        ("2023-02-01", "2023-02-13"),
    ]
    assert (
        summary["pairs_planned"] == 4
        and summary["pairs_formed"] == 4
        and summary["binned_pairs"] == 4
    )
    assert (
        fakes.process_pair == 8 and fakes.fetch == 4
    )  # two sub-swaths per pair, one burst fetch per date

    out = tmp_path / "out"
    binned = load_binned(out / "binned_pairs_iw1_iw2_coh0.05.npz")
    assert sorted(binned) == expected
    for (
        a,
        b,
    ) in (
        expected
    ):  # the notebook's cell: grid.bin(merge_pixels(swath_pixels(...) for s in SUBSWATHS), sign=-1)
        parts = []
        for sw in ("IW1", "IW2"):
            px = _pixels(a, b, sw)
            px["phase"] = np.where(px["coherence"] >= 0.05, px["phase"], np.nan)
            parts.append(px)
        want = GRID.bin(merge_pixels(parts), sign=-1)
        for f in ("phase", "phase_coherence", "coherence", "n"):
            assert np.array_equal(binned[(a, b)][f], want[f], equal_nan=True)

    table = pd.read_csv(out / "pairs.csv")
    assert table.pair.tolist() == [f"{a}_{b}" for a, b in expected]
    assert (
        table.formed.all()
        and "coherence_median_iw2" in table
        and (table.bperp_m == -42.0).all()
    )
    for name in ("search.csv", "burst_sync_pairs.csv", "job_state.json"):
        assert (out / name).exists()
    # every zip the job fetched is gone once its pairs are formed
    assert not list((tmp_path / "work" / "slc_zip").glob("*.zip"))
    assert sorted(job.state["released"]) == DATES
    assert job.status()["done"] and job.status()["pairs_formed"] == 4


def test_resume_does_no_work_again(tmp_path, fakes):
    StackJob(_spec(tmp_path), client=object()).run()
    n_pairs, n_fetch, n_search = fakes.process_pair, fakes.fetch, fakes.search
    again = StackJob(_spec(tmp_path), client=object()).run()
    assert (fakes.process_pair, fakes.fetch, fakes.search) == (
        n_pairs,
        n_fetch,
        n_search,
    )
    assert again["binned_pairs"] == 4


def test_a_new_machine_resumes_from_the_output(tmp_path, fakes):
    """The work folder is lost (a new cloud worker): the state and binned pairs come back from the output."""
    StackJob(_spec(tmp_path, keep_zips=True), client=object()).run()
    n_pairs = fakes.process_pair
    import shutil

    for sub in (
        "interferograms",
        "interferograms_iw2",
    ):  # interferograms lost, zips and crops kept
        shutil.rmtree(tmp_path / "work" / sub)
    (tmp_path / "work" / "job_state.json").unlink()
    (tmp_path / "work" / "binned_pairs_iw1_iw2_coh0.05.npz").unlink()
    StackJob(_spec(tmp_path, keep_zips=True), client=object()).run()
    assert (
        fakes.process_pair == n_pairs
    )  # nothing reformed: every pair was in the output's binned file


def test_keep_zips(tmp_path, fakes):
    StackJob(_spec(tmp_path, keep_zips=True), client=object()).run()
    assert len(list((tmp_path / "work" / "slc_zip").glob("*.zip"))) == 4


def test_zips_not_downloaded_by_the_job_are_never_deleted(tmp_path, fakes):
    zdir = tmp_path / "work" / "slc_zip"
    zdir.mkdir(parents=True)
    for d in DATES:
        name = f"S1A_IW_SLC__1SDV_{d.replace('-', '')}"
        with zipfile.ZipFile(zdir / f"{name}.zip", "w") as zf:
            zf.writestr(f"{name}.SAFE/manifest.safe", "m")
    StackJob(_spec(tmp_path), client=object()).run()
    assert fakes.fetch == 0 and len(list(zdir.glob("*.zip"))) == 4


def test_changed_settings_are_refused(tmp_path, fakes):
    StackJob(_spec(tmp_path), client=object()).run()
    with pytest.raises(RuntimeError, match="different settings"):
        StackJob(_spec(tmp_path, grid=dict(spacing_m=300)), client=object())
    StackJob(
        _spec(tmp_path, output=str(tmp_path / "other")), client=object()
    )  # the output may change


def test_failed_pair_is_recorded_and_the_rest_go_on(tmp_path, fakes, monkeypatch):
    import pygeofetch.insar as insar

    gen = insar.InterferogramGenerator

    class Failing(gen):
        def process_pair(
            self, reference, secondary, reference_date, secondary_date, **kw
        ):
            if reference_date == "2023-01-20" and secondary_date == "2023-02-13":
                raise RuntimeError("ESD failed")
            return super().process_pair(
                reference, secondary, reference_date, secondary_date, **kw
            )

    monkeypatch.setattr(insar, "InterferogramGenerator", Failing)
    summary = StackJob(_spec(tmp_path, keep_zips=True), client=object()).run()
    assert summary["pairs_formed"] == 3 and summary["binned_pairs"] == 3
    table = pd.read_csv(tmp_path / "out" / "pairs.csv")
    assert (
        table.set_index("pair").loc["2023-01-20_2023-02-13", "reason"] == "ESD failed"
    )


def test_cli(tmp_path):
    from click.testing import CliRunner

    from pygeofetch.cli.main import cli

    f = tmp_path / "job.yaml"
    r = CliRunner().invoke(cli, ["job", "init", str(f)])
    assert r.exit_code == 0 and f.exists()
    assert CliRunner().invoke(cli, ["job", "init", str(f)]).exit_code != 0
    r = CliRunner().invoke(
        cli,
        [
            "job",
            "status",
            str(f),
            "--work-dir",
            str(tmp_path / "w"),
            "--output",
            str(tmp_path / "o"),
        ],
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.output)["pairs_formed"] == 0
