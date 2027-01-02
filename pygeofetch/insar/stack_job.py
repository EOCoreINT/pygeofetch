"""
A Sentinel-1 stack, from search to the pairs on a common grid, as one job: a YAML file and a resumable runner.

The steps run in this order, and the binned pairs are written as
``outputs/binned_pairs_*.npz``:

1. search one track (``search_and_select_consistent_stack``), optionally the preflight gate;
2. the Copernicus DEM over the AOI, above the ellipsoid;
3. per date: the scene (only the bursts the AOI needs, :mod:`pygeofetch.insar.burst_access`, or the full zip) and
   its precise orbit;
4. burst synchronisation (``select_burst_synchronized_dates``);
5. the SLC crops of every sub-swath (``extract_consistent_stack`` for the first, ``extract_scene`` for the others);
6. the pairs (``plan_synchronized_pairs``);
7. per pair: the interferogram of every sub-swath, merged and averaged onto one lon/lat grid (``MapGrid.bin``).

Every step is saved in the work folder and recorded in ``job_state.json``: a run that stops resumes where it
stopped. Results go to the output, a folder or ``s3://bucket/prefix``: ``search.csv``, ``burst_sync_pairs.csv``,
``pairs.csv``, the binned pairs and ``job_state.json``. With ``keep_zips: false`` a scene zip the job downloaded
is deleted once every pair that uses it is formed.

Usage::

    pygeofetch job init vienna.yaml        # a template to edit
    pygeofetch job run vienna.yaml         # or: StackJob.load("vienna.yaml").run()

Nothing here needs software outside pygeofetch; ``s3://`` outputs need ``boto3``.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
import zipfile
from dataclasses import asdict, dataclass, field, fields
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

logger = logging.getLogger("pygeofetch.insar.stack_job")

PathLike = Union[str, Path]
STATE_FILE = "job_state.json"

__all__ = ["JobSpec", "StackJob", "OutputStore", "JOB_TEMPLATE"]

JOB_TEMPLATE = """\
# A Sentinel-1 stack job for pygeofetch: run it with `pygeofetch job run <this file>`.
# Every key below except aoi, start and end has a default (the values shown).
name: vienna_2023
aoi: [16.18, 48.12, 16.58, 48.32]       # west, south, east, north
start: "2023-01-01"
end: "2024-01-01"
track: 73                               # one relative orbit for every date
pass: ASCENDING
satellites: [Sentinel-1A]
polarisation: VV
subswaths: [IW1, IW2]                   # the first one sets the stack's crop; dates without all of them are left out
download: bursts                        # "bursts": only the bursts the AOI needs; "full": the whole scene zip
preflight: true                         # run the preflight gate on the search result
azimuth_margin_px: 200                  # rows kept above and below the AOI in each crop
sync:
  min_majority_dates: 8                 # select_burst_synchronized_dates
  redundancy: 3
pairs:
  max_span_days: 36                     # each date with every later date up to this many days
  sync_max_ms: 5.0                      # whose bursts start within this many ms (ESA's requirement)
interferogram:
  looks_azimuth: 2
  looks_range: 8
  goldstein_alpha: 0.5                  # null: no Goldstein filter
  esd: true
grid:
  spacing_m: 60                         # every pair averaged onto one lon/lat grid with cells of this size
  min_pixel_coherence: 0.05             # pixels below this are swath edges, left out of the average
  min_pair_coherence: 0.20              # pairs.csv marks a pair "kept" if its median phase consistency reaches this
work_dir: work/vienna_2023              # scenes, crops and interferograms (about 1 GB per date with bursts)
output: results/vienna_2023             # a folder or s3://bucket/prefix
keep_zips: false                        # delete a downloaded scene once all its pairs are formed
"""


# ---------------------------------------------------------------------------------------------------------
# the job file
# ---------------------------------------------------------------------------------------------------------
@dataclass
class JobSpec:
    """What a stack job does; see :data:`JOB_TEMPLATE` for every key and its default."""

    aoi: Tuple[float, float, float, float]
    start: str
    end: str
    name: str = "stack"
    track: Optional[int] = None
    pass_direction: Optional[str] = None
    satellites: List[str] = field(default_factory=lambda: ["Sentinel-1A"])
    polarisation: str = "VV"
    subswaths: List[str] = field(default_factory=lambda: ["IW1", "IW2"])
    download: str = "bursts"
    preflight: bool = True
    azimuth_margin_px: float = 200.0
    sync: Dict[str, Any] = field(
        default_factory=lambda: dict(min_majority_dates=8, redundancy=3)
    )
    pairs: Dict[str, Any] = field(
        default_factory=lambda: dict(max_span_days=36, sync_max_ms=5.0)
    )
    interferogram: Dict[str, Any] = field(
        default_factory=lambda: dict(
            looks_azimuth=2, looks_range=8, goldstein_alpha=0.5, esd=True
        )
    )
    grid: Dict[str, Any] = field(
        default_factory=lambda: dict(
            spacing_m=60, min_pixel_coherence=0.05, min_pair_coherence=0.20
        )
    )
    work_dir: str = "work"
    output: str = "results"
    keep_zips: bool = False

    def __post_init__(self):
        self.aoi = tuple(float(v) for v in self.aoi)  # type: ignore[assignment]
        if len(self.aoi) != 4 or not (
            self.aoi[0] < self.aoi[2] and self.aoi[1] < self.aoi[3]
        ):
            raise ValueError(
                f"aoi must be [west, south, east, north], not {list(self.aoi)}"
            )
        self.start, self.end = str(self.start), str(self.end)
        date.fromisoformat(self.start), date.fromisoformat(self.end)
        if self.download not in ("bursts", "full"):
            raise ValueError(
                f"download must be 'bursts' or 'full', not {self.download!r}"
            )
        if not self.subswaths:
            raise ValueError("subswaths is empty")
        self.subswaths = [s.upper() for s in self.subswaths]
        self.polarisation = self.polarisation.upper()
        if self.pass_direction:
            self.pass_direction = self.pass_direction.upper()
        # nested blocks: the defaults, overridden key by key
        for name in ("sync", "pairs", "interferogram", "grid"):
            default = next(f for f in fields(JobSpec) if f.name == name).default_factory()  # type: ignore[misc]
            given = getattr(self, name) or {}
            unknown = set(given) - set(default)
            if unknown:
                raise ValueError(
                    f"unknown key(s) in {name}: {sorted(unknown)} (known: {sorted(default)})"
                )
            setattr(self, name, {**default, **given})

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "JobSpec":
        """Build a job from a dictionary.

        Raises ValueError for an unknown key.

        Args:
            d: Settings by name.
        """
        d = dict(d)
        if "pass" in d:
            d["pass_direction"] = d.pop("pass")
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown key(s) in the job file: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def load(cls, path: PathLike) -> "JobSpec":
        """Read a job from a YAML file.

        Relative folders are relative to that file.

        Args:
            path: YAML file.
        """
        import yaml

        spec = cls.from_dict(yaml.safe_load(Path(path).read_text()) or {})
        base = (
            Path(path).resolve().parent
        )  # relative folders are relative to the job file
        if not Path(spec.work_dir).is_absolute():
            spec.work_dir = str(base / spec.work_dir)
        if "://" not in spec.output and not Path(spec.output).is_absolute():
            spec.output = str(base / spec.output)
        return spec

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["aoi"] = list(self.aoi)
        d["pass"] = d.pop("pass_direction")
        return d

    @property
    def binned_name(self) -> str:
        """File name of the binned pairs."""
        return (
            "binned_pairs_"
            + "_".join(s.lower() for s in self.subswaths)
            + f"_coh{self.grid['min_pixel_coherence']:g}.npz"
        )


# ---------------------------------------------------------------------------------------------------------
# where results go
# ---------------------------------------------------------------------------------------------------------
class OutputStore:
    """A folder or ``s3://bucket/prefix``: files are copied there by name."""

    def __init__(self, target: str, s3_client: Any = None):
        self.target = str(target)
        self.is_s3 = self.target.startswith("s3://")
        if self.is_s3:
            bucket, _, prefix = self.target[5:].partition("/")
            if not bucket:
                raise ValueError(f"no bucket in {self.target!r}")
            self.bucket, self.prefix = bucket, prefix.strip("/")
            if s3_client is None:
                try:
                    import boto3
                except ImportError as exc:
                    raise ImportError(
                        "an s3:// output needs boto3 (pip install boto3)"
                    ) from exc
                s3_client = boto3.client("s3")
            self._s3 = s3_client
        else:
            self.folder = Path(self.target)
            self.folder.mkdir(parents=True, exist_ok=True)

    def _key(self, name: str) -> str:
        return f"{self.prefix}/{name}" if self.prefix else name

    def put(self, local: PathLike, name: Optional[str] = None) -> str:
        """Copy a file to the output folder or bucket and return its address.

        Args:
            local: File to copy.
            name: Name in the output. None keeps the file's name.
        """
        local = Path(local)
        name = name or local.name
        if self.is_s3:
            self._s3.upload_file(str(local), self.bucket, self._key(name))
            return f"s3://{self.bucket}/{self._key(name)}"
        dest = self.folder / name
        if dest.resolve() != local.resolve():
            tmp = dest.with_name(dest.name + ".part")
            shutil.copyfile(local, tmp)
            tmp.replace(dest)
        return str(dest)

    def get(self, name: str, local: PathLike) -> bool:
        """Copy ``name`` to ``local``; False if the store does not have it."""
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        if self.is_s3:
            try:
                self._s3.download_file(self.bucket, self._key(name), str(local))
                return True
            except (
                Exception
            ) as exc:  # botocore ClientError 404, or a fake client's KeyError
                logger.debug("s3 get %s: %s", name, exc)
                return False
        src = self.folder / name
        if not src.exists():
            return False
        if src.resolve() != local.resolve():
            shutil.copyfile(src, local)
        return True


# ---------------------------------------------------------------------------------------------------------
# the runner
# ---------------------------------------------------------------------------------------------------------
def _days(d1: str, d2: str) -> int:
    return (date.fromisoformat(d2) - date.fromisoformat(d1)).days


def _zip_opens(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as zf:
            return any(n.endswith("manifest.safe") for n in zf.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


class StackJob:
    """
    Run a :class:`JobSpec`. Each ``step_*`` method can be called on its own; :meth:`run` calls them in order.

    Args:
        spec: the job (or a path to its YAML file).
        client: a :class:`pygeofetch.PyGeoFetch` (made when needed: search, DEM and full downloads use it).
        store: where results go (default: ``spec.output``).
        session: a logged-in Earthdata session for burst downloads (default: the stored login).
    """

    def __init__(
        self,
        spec: Union[JobSpec, PathLike],
        client: Any = None,
        store: Optional[OutputStore] = None,
        session: Any = None,
    ):
        self.spec = spec if isinstance(spec, JobSpec) else JobSpec.load(spec)
        self._client = client
        self.store = store or OutputStore(self.spec.output)
        self._session = session
        self.work = Path(self.spec.work_dir)
        self.work.mkdir(parents=True, exist_ok=True)
        self.state: Dict[str, Any] = self._load_state()
        self._items: Optional[list] = (
            None  # search results of this session (for full downloads)
        )

    # -- state ----------------------------------------------------------------------------------------
    def _load_state(self) -> Dict[str, Any]:
        path = self.work / STATE_FILE
        if not path.exists():
            self.store.get(
                STATE_FILE, path
            )  # a fresh machine resumes from the output's copy
        state = json.loads(path.read_text()) if path.exists() else {}
        if state.get("spec") and state["spec"] != self.spec.to_dict():
            changed = sorted(
                k
                for k in self.spec.to_dict()
                if state["spec"].get(k) != self.spec.to_dict()[k]
            )
            if set(changed) - {"work_dir", "output", "keep_zips", "name"}:
                raise RuntimeError(
                    f"{path} belongs to a job with different settings ({changed}): use another work_dir, "
                    "or delete the state file to start again"
                )
        state["spec"] = self.spec.to_dict()
        return state

    def _save_state(self, upload: bool = True) -> None:
        path = self.work / STATE_FILE
        tmp = path.with_suffix(".json.part")
        tmp.write_text(json.dumps(self.state, indent=1, default=str))
        tmp.replace(path)
        if upload:
            self.store.put(path)

    @property
    def client(self):
        if self._client is None:
            from pygeofetch import PyGeoFetch

            self._client = PyGeoFetch()
        return self._client

    @property
    def aoi_bbox(self):
        from pygeofetch.models import BoundingBox

        w, s, e, n = self.spec.aoi
        return BoundingBox(min_lon=w, min_lat=s, max_lon=e, max_lat=n)

    def _log(self, msg: str, *args) -> None:
        logger.info("[%s] " + msg, self.spec.name, *args)

    # -- 1. search ------------------------------------------------------------------------------------
    def step_search(self) -> List[Dict[str, str]]:
        if "search" in self.state:
            return self.state["search"]
        import pandas as pd

        from pygeofetch.insar.archive import (
            item_date,
            item_direction,
            item_name,
            item_track,
        )
        from pygeofetch.insar.stack_selection import search_and_select_consistent_stack

        sp = self.spec
        selected, report = search_and_select_consistent_stack(
            self.client,
            self.aoi_bbox,
            start_date=sp.start,
            end_date=sp.end,
            satellites=sp.satellites,
            providers=["alaska_satellite_facility"],
            preferred_track=sp.track,
            max_results=3000,
        )
        tracks = sorted(
            {item_track(s) for s in selected}, key=lambda t: (t is None, t or 0)
        )
        passes = sorted({str(item_direction(s)).upper() for s in selected})
        if (sp.track is not None and tracks != [sp.track]) or (
            sp.pass_direction and passes != [sp.pass_direction]
        ):
            raise RuntimeError(
                f"track {sp.track} {sp.pass_direction or ''} does not cover the AOI on its own "
                f"(kept: tracks {tracks}, passes {passes})"
            )
        if sp.preflight:
            from pygeofetch.insar.preflight import PreflightGate

            gate = PreflightGate(
                self.client,
                self.aoi_bbox,
                sp.start,
                sp.end,
                satellites=sp.satellites,
                providers=["alaska_satellite_facility"],
                preferred_track=sp.track,
                max_results=3000,
            )
            pre = gate.run(selected, report)
            if not pre.go:
                raise RuntimeError("the preflight gate blocked the stack")
            selected = pre.selected
        self._items = list(selected)
        rows = sorted(
            (
                dict(
                    date=item_date(s),
                    time_utc=str(s.datetime)[11:19],
                    track=item_track(s),
                    **{"pass": item_direction(s)},
                    product=item_name(s),
                )
                for s in selected
            ),
            key=lambda r: str(r["date"]),
        )
        if not rows:
            raise RuntimeError("the search found no scenes")
        pd.DataFrame(rows).to_csv(self.work / "search.csv", index=False)
        self.store.put(self.work / "search.csv")
        self.state["search"] = [
            dict(date=r["date"], product=r["product"]) for r in rows
        ]
        self._save_state()
        self._log("%d dates, %s … %s", len(rows), rows[0]["date"], rows[-1]["date"])
        return self.state["search"]

    # -- 2. DEM ---------------------------------------------------------------------------------------
    def step_dem(self) -> Path:
        from pygeofetch.utils.run_record import cached_dem

        return cached_dem(
            self.client, self.spec.aoi, self.work / "dem_ellipsoid.tif", "ellipsoid"
        )

    # -- 3. scenes and orbits -------------------------------------------------------------------------
    def scene_zip(self, product: str) -> Optional[Path]:
        """The scene's zip in the work folder if it is there and opens.

        Args:
            product: Product name.
        """
        name = product.removesuffix("-SLC")
        for z in (self.work / "slc_zip").rglob(f"{name}.zip"):
            if _zip_opens(z):
                return z
        return None

    def step_scenes(self) -> Tuple[Dict[str, Path], Dict[str, str]]:
        """Every date's scene zip and precise orbit; dates whose pairs are all formed (and zip released) are skipped."""
        from pygeofetch.core.orbits import fetch_orbit_file

        sp = self.spec
        released = set(self.state.get("released", []))
        fetched = set(self.state.get("fetched", []))
        zip_dir, orbit_dir = self.work / "slc_zip", self.work / "orbits"
        zip_dir.mkdir(parents=True, exist_ok=True)
        zips: Dict[str, Path] = {}
        missing = []
        for r in self.state["search"]:
            if r["date"] in released:
                continue
            z = self.scene_zip(r["product"])
            if z is None:
                missing.append(r)
            else:
                zips[r["date"]] = z
        if missing and sp.download == "bursts":
            from pygeofetch.insar.burst_access import (
                asf_scene_url,
                fetch_scene_bursts,
                plan_scene_bursts,
            )

            for r in missing:
                t0 = time.time()
                plan = plan_scene_bursts(
                    asf_scene_url(r["product"].removesuffix("-SLC")),
                    sp.aoi,
                    subswaths=sp.subswaths,
                    polarisation=sp.polarisation,
                    azimuth_margin_px=sp.azimuth_margin_px,
                    session=self._session,
                )
                zips[r["date"]] = fetch_scene_bursts(
                    plan, zip_dir, session=self._session
                )
                fetched.add(r["date"])
                self.state["fetched"] = sorted(fetched)
                self._save_state(upload=False)
                self._log("%s: bursts fetched in %.0f s", r["date"], time.time() - t0)
        elif missing:
            from pygeofetch.insar.archive import item_date
            from pygeofetch.models.download_task import DownloadOptions

            if self._items is None:  # resumed: the search result is not in memory
                self.state.pop("search")
                kept = {r["date"] for r in missing}
                self.step_search()
            else:
                kept = {r["date"] for r in missing}
            assert self._items is not None
            items = [s for s in self._items if item_date(s) in kept]
            self.client.download(
                items,
                destination=zip_dir,
                options=DownloadOptions(
                    parallel=2, resume=True, extract_archives=False
                ),
            )
            for r in missing:
                z = self.scene_zip(r["product"])
                if z is not None:
                    zips[r["date"]] = z
                    fetched.add(r["date"])
            self.state["fetched"] = sorted(fetched)
        orbits: Dict[str, str] = dict(self.state.get("orbits", {}))
        for d, z in sorted(zips.items()):
            if d in orbits and Path(orbits[d]).exists():
                continue
            f = fetch_orbit_file(
                product_name=z.name, output_dir=str(orbit_dir), orbit_type="precise"
            )
            if f:
                orbits[d] = str(f)
            else:
                self._log("%s: no precise orbit, date left out", d)
        self.state["orbits"] = orbits
        self._save_state()
        return zips, orbits

    # -- 4. burst synchronisation ---------------------------------------------------------------------
    def step_sync(
        self, zips: Dict[str, Path], orbits: Dict[str, str], dem_path: Path
    ) -> Dict[str, Any]:
        """Choose the dates whose bursts are synchronized.

        Args:
            zips: SAFE zip of each date.
            orbits: Orbit file of each date.
            dem_path: DEM file.
        """
        if "sync" in self.state:
            return self.state["sync"]
        import numpy as np

        from pygeofetch.insar.geolocation import geodetic_to_ecef
        from pygeofetch.insar.stack_selection import select_burst_synchronized_dates
        from pygeofetch.utils.run_record import read_raster

        w, s, e, n = self.spec.aoi
        dem = read_raster(dem_path)
        centre = geodetic_to_ecef(
            0.5 * (s + n), 0.5 * (w + e), float(np.nanmedian(dem))
        )
        usable = sorted(d for d in orbits if d in zips)
        dates, report = select_burst_synchronized_dates(
            usable,
            zips,
            orbits,
            centre,
            min_majority_dates=self.spec.sync["min_majority_dates"],
            redundancy=self.spec.sync["redundancy"],
        )
        sync_ms = [
            [*sorted((r.date1, r.date2)), r.sync_offset_ms]
            for r in report["sync_results"]
        ]
        self.state["sync"] = dict(
            dates=sorted(dates),
            sync_ms=sync_ms,
            bridge_only=list(report.get("bridge_only_dates", [])),
        )
        self._save_state()
        self._log("%d dates in the synchronised family", len(dates))
        return self.state["sync"]

    # -- 5. SLC crops ---------------------------------------------------------------------------------
    def step_extract(self, zips: Dict[str, Path]) -> Dict[str, Dict[str, str]]:
        """``{subswath: {date: crop}}`` for the dates that have every sub-swath.

        Args:
            zips: SAFE zip of each date.
        """
        if "slcs" in self.state:
            return self.state["slcs"]
        import rasterio

        from pygeofetch.insar import SLCExtractor

        sp = self.spec
        first, others = sp.subswaths[0], sp.subswaths[1:]
        dates = self.state["sync"]["dates"]
        extractor = SLCExtractor(polarisation=sp.polarisation)
        slcs, extraction = extractor.extract_consistent_stack(
            {d: zips[d] for d in dates},
            self.aoi_bbox,
            self.work / "slc",
            resume=True,
            azimuth_margin_px=sp.azimuth_margin_px,
        )
        if (extraction.get("matched_swath") or "").upper() != first:
            raise RuntimeError(
                f"the stack was extracted from {extraction.get('matched_swath')}, not {first}: "
                "put that sub-swath first in subswaths"
            )
        by_swath = {first: {d: str(p) for d, p in slcs.items()}}
        excluded: Dict[str, str] = {
            d: str(v) for d, v in (extraction.get("excluded") or {}).items()
        }
        dates = sorted(slcs)
        for sw in others:
            got = {}
            for d in dates:
                path = extractor.extract_scene(
                    zip_path=zips[d],
                    aoi=self.aoi_bbox,
                    output_dir=self.work / f"slc_{sw.lower()}" / d,
                    label=d,
                    resume=True,
                    preferred_swath=sw,
                    azimuth_margin_px=sp.azimuth_margin_px,
                )
                if path is None:
                    excluded[d] = f"{sw}: no crop"
                    continue
                with rasterio.open(path) as src:
                    swath, rows = (
                        src.tags().get("matched_swath") or ""
                    ).upper(), src.height
                if swath != sw:
                    excluded[d] = f"{sw}: cut from {swath}"
                elif rows > 3 * extraction["reference_rows"]:
                    excluded[d] = f"{sw}: full, uncropped sub-swath ({rows} rows)"
                else:
                    got[d] = str(path)
            by_swath[sw] = got
        both = sorted(set.intersection(*(set(v) for v in by_swath.values())))
        self.state["slcs"] = {sw: {d: v[d] for d in both} for sw, v in by_swath.items()}
        self.state["excluded_at_extraction"] = excluded
        self._save_state()
        self._log("%d dates with %s", len(both), " and ".join(sp.subswaths))
        return self.state["slcs"]

    # -- 6. pairs -------------------------------------------------------------------------------------
    def step_plan(self) -> List[Tuple[str, str]]:
        if "plan" in self.state:
            return [tuple(p) for p in self.state["plan"]["pairs"]]  # type: ignore[misc]
        from pygeofetch.insar.stack_selection import plan_synchronized_pairs

        dates = sorted(next(iter(self.state["slcs"].values())))
        sync_ms = {(a, b): ms for a, b, ms in self.state["sync"]["sync_ms"]}
        plan = plan_synchronized_pairs(
            dates,
            sync_ms,
            max_span_days=self.spec.pairs["max_span_days"],
            max_sync_ms=self.spec.pairs["sync_max_ms"],
        )
        plan.table.to_csv(self.work / "burst_sync_pairs.csv", index=False)
        self.store.put(self.work / "burst_sync_pairs.csv")
        self.state["plan"] = dict(
            pairs=[list(p) for p in plan.pairs],
            bridges=[list(p) for p in plan.bridges],
            candidates=len(plan.candidates),
        )
        self._save_state()
        self._log(
            "%d of %d pairs, bridges %s",
            len(plan.pairs),
            len(plan.candidates),
            plan.bridges,
        )
        return list(plan.pairs)

    # -- 7. interferograms and the common grid --------------------------------------------------------
    def pair_folder(self, a: str, b: str, swath: str) -> Path:
        """Folder where a pair of one sub-swath is saved.

        Args:
            b: Second date of the pair.
        """
        first = self.spec.subswaths[0]
        return (
            self.work
            / (
                "interferograms"
                if swath == first
                else f"interferograms_{swath.lower()}"
            )
        ) / f"{a}_{b}"

    def _form(self, generator, a, b, swath, zips, orbits, dem_path):
        from pygeofetch.insar.interferogram import InterferogramResult

        folder = self.pair_folder(a, b, swath)
        if (folder / "result.json").exists():
            return InterferogramResult.load(folder)
        slc = self.state["slcs"][swath]
        ig = self.spec.interferogram
        result = generator.process_pair(
            reference=slc[a],
            secondary=slc[b],
            dem=str(dem_path),
            reference_date=a,
            secondary_date=b,
            reference_safe_zip=zips[a],
            secondary_safe_zip=zips[b],
            reference_orbit_file=orbits[a],
            secondary_orbit_file=orbits[b],
            looks_azimuth=ig["looks_azimuth"],
            looks_range=ig["looks_range"],
            apply_goldstein_filter=ig["goldstein_alpha"] is not None,
            goldstein_alpha=ig["goldstein_alpha"] or 0.5,
            aoi_bbox=self.aoi_bbox,
            crop_after_deburst=True,
            resume=True,
        )
        result.save(folder, auto_visualize=False)
        return result

    def step_pairs(
        self,
        zips: Dict[str, Path],
        orbits: Dict[str, str],
        dem_path: Path,
        upload_every: int = 5,
    ) -> Dict[Tuple[str, str], Dict[str, Any]]:
        """Form, bin and save the interferograms.

        Args:
            zips: SAFE zip of each date.
            orbits: Orbit file of each date.
            dem_path: DEM file.
            upload_every: Save the results to the output after this many pairs.
        """
        import numpy as np
        import pandas as pd

        from pygeofetch.insar import InterferogramGenerator
        from pygeofetch.insar.mapgrid import (
            MapGrid,
            load_binned,
            masked_pixels,
            merge_pixels,
            save_binned,
        )

        sp = self.spec
        pairs = self.step_plan()
        binned_path = self.work / sp.binned_name
        if not binned_path.exists():
            self.store.get(sp.binned_name, binned_path)
        binned = load_binned(binned_path)
        rows = {r["pair"]: r for r in self.state.get("pairs", [])}
        grid = MapGrid(sp.aoi, spacing_m=sp.grid["spacing_m"])
        generator = InterferogramGenerator(
            esd_enabled=sp.interferogram["esd"], use_real_burst_processing=True
        )
        last_use = {}
        for a, b in pairs:
            last_use[a] = last_use[b] = (a, b)
        released = set(self.state.get("released", []))
        fetched = set(self.state.get("fetched", []))
        since_upload = 0

        for a, b in pairs:
            key = f"{a}_{b}"
            if key not in rows or ((a, b) not in binned and rows[key].get("formed")):
                t0 = time.perf_counter()
                try:
                    results = {
                        sw: self._form(generator, a, b, sw, zips, orbits, dem_path)
                        for sw in sp.subswaths
                    }
                except (
                    Exception
                ) as exc:  # noqa: BLE001 -- recorded per pair, as in the notebooks
                    self._log("%s: not formed (%s)", key, exc)
                    rows[key] = dict(
                        pair=key, days=_days(a, b), formed=False, reason=str(exc)[:120]
                    )
                else:
                    first = results[sp.subswaths[0]]
                    row = dict(
                        pair=key,
                        days=_days(a, b),
                        formed=True,
                        bperp_m=first.perpendicular_baseline_m,
                        esd_shift_px=first.esd_azimuth_shift_px,
                        coherence_median=float(np.nanmedian(first.coherence)),
                    )
                    for sw in sp.subswaths[1:]:
                        row[f"coherence_median_{sw.lower()}"] = float(
                            np.nanmedian(results[sw].coherence)
                        )
                    del results
                    # sign = -1: positive phase = motion towards the satellite (EGMS convention)
                    px = merge_pixels(
                        masked_pixels(
                            self.pair_folder(a, b, sw),
                            dem_path,
                            sp.grid["min_pixel_coherence"],
                        )
                        for sw in sp.subswaths
                    )
                    binned[(a, b)] = grid.bin(px, sign=-1)
                    row["consistency_median"] = float(
                        np.nanmedian(binned[(a, b)]["phase_coherence"])
                    )
                    row["kept"] = bool(
                        row["consistency_median"] >= sp.grid["min_pair_coherence"]
                    )
                    row["minutes"] = (time.perf_counter() - t0) / 60
                    rows[key] = row
                    save_binned(binned_path, binned)
                    since_upload += 1
                self.state["pairs"] = list(rows.values())
                self._save_state(upload=False)
                if since_upload >= upload_every:
                    self.store.put(binned_path)
                    since_upload = 0
            # a scene the job downloaded is deleted once its last pair is formed
            for d in (a, b):
                if (
                    not sp.keep_zips
                    and last_use.get(d) == (a, b)
                    and d in fetched
                    and d not in released
                    and d in zips
                ):
                    Path(zips[d]).unlink(missing_ok=True)
                    released.add(d)
                    self.state["released"] = sorted(released)
                    self._save_state(upload=False)

        order = {f"{a}_{b}": i for i, (a, b) in enumerate(pairs)}
        table = pd.DataFrame(
            sorted(rows.values(), key=lambda r: order.get(r["pair"], 1e9))
        )
        table.to_csv(self.work / "pairs.csv", index=False)
        self.store.put(self.work / "pairs.csv")
        if binned:
            self.store.put(binned_path)
        self._save_state()
        formed = int(table.formed.sum()) if "formed" in table else 0
        self._log(
            "%d of %d pairs formed; binned pairs in %s",
            formed,
            len(table),
            self.store.target,
        )
        if not formed:
            raise RuntimeError(f"0 of {len(table)} pairs formed")
        return binned

    # -- everything -----------------------------------------------------------------------------------
    def run(self) -> Dict[str, Any]:
        """Every step, resuming from the work folder. Returns a short summary."""
        t0 = time.time()
        self.step_search()
        dem_path = self.step_dem()
        zips, orbits = self.step_scenes()
        self.step_sync(zips, orbits, dem_path)
        self.step_extract(zips)
        binned = self.step_pairs(zips, orbits, dem_path)
        rows = self.state["pairs"]
        summary = dict(
            name=self.spec.name,
            dates=len(self.state["search"]),
            dates_synchronised=len(self.state["sync"]["dates"]),
            dates_with_all_subswaths=len(next(iter(self.state["slcs"].values()))),
            pairs_planned=len(self.state["plan"]["pairs"]),
            pairs_formed=sum(bool(r.get("formed")) for r in rows),
            pairs_kept=sum(bool(r.get("kept")) for r in rows),
            binned_pairs=len(binned),
            output=self.store.target,
            minutes=round((time.time() - t0) / 60, 1),
        )
        self.state["summary"] = summary
        self._save_state()
        return summary

    def status(self) -> Dict[str, Any]:
        """What is done, from the state file only (nothing is downloaded or computed)."""
        s = self.state
        pairs = s.get("pairs", [])
        return dict(
            name=self.spec.name,
            searched=len(s.get("search", [])),
            orbits=len(s.get("orbits", {})),
            synchronised=len(s.get("sync", {}).get("dates", [])),
            extracted=len(next(iter(s["slcs"].values()))) if s.get("slcs") else 0,
            pairs_planned=len(s.get("plan", {}).get("pairs", [])),
            pairs_formed=sum(bool(r.get("formed")) for r in pairs),
            pairs_failed=sum(not r.get("formed") for r in pairs),
            zips_released=len(s.get("released", [])),
            done="summary" in s,
        )
