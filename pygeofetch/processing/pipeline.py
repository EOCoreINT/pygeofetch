"""
ProcessingPipeline — chain preprocessing, indices, and post-processing steps.
"""

from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import yaml

if TYPE_CHECKING:
    from pygeofetch.processing.base import ProcessingResult

logger = logging.getLogger(__name__)


_PRE = (
    "atmos",
    "cloud_mask",
    "cloud_fill",
    "clip",
    "reproject",
    "resample",
    "mosaic",
    "composite",
    "tile",
    "pansharpen",
    "topo_correct",
)
_IDX = (
    "ndvi",
    "evi",
    "savi",
    "ndwi",
    "mndwi",
    "ndbi",
    "ndsi",
    "ndmi",
    "nbr",
    "dnbr",
    "tct",
    "pca",
    "texture",
    "lst",
    "albedo",
    "band_math",
    "stack",
)
_POST = (
    "vectorize",
    "smooth",
    "regularize",
    "zonal_stats",
    "buffer",
    "centroids",
    "compress",
    "cog",
    "clean_mask",
    "rasterize",
    "add_geometry_metrics",
)

# step type -> (client namespace, method, keyword that receives the pipeline input or None)
STEP_TYPES: dict[str, tuple[str, str, str | None]] = {
    **{k: ("preprocess", k, None) for k in _PRE},
    **{k: ("indices", k, None) for k in _IDX},
    **{k: ("post", k, None) for k in _POST},
    "accuracy": ("post", "accuracy", "prediction"),
    "exposure": ("post", "exposure", "hazard"),
    "despeckle": ("sar", "despeckle", None),
    "calibrate": ("sar", "calibrate", None),
    "terrain_correct": ("sar", "terrain_correct", None),
    "threshold": ("sar", "threshold", None),
    "flood_map": ("sar", "flood_map", None),
    "flood_classify": ("sar", "flood_classify", "post"),
    "coherence": ("sar", "coherence", "image1"),
}

# output file extension of steps that do not write a raster
_OUTPUT_EXT = {
    "vectorize": None,
    "smooth": ".geojson",
    "regularize": ".geojson",
    "buffer": ".geojson",
    "centroids": ".geojson",
    "zonal_stats": ".csv",
    "exposure": ".csv",
    "accuracy": ".json",
}
_VECTOR_EXT = {"geojson": ".geojson", "gpkg": ".gpkg", "shp": ".shp"}
_CALIBRATING = ("calibrate", "terrain_correct")


class ProcessingStep:
    """A single step in a processing pipeline."""

    def __init__(self, step_type: str, config: dict[str, Any]) -> None:
        self.step_type = step_type
        self.config = config

    def __repr__(self) -> str:
        return f"ProcessingStep({self.step_type!r}, {self.config})"


class PipelineRunResult:
    """Result of a complete pipeline execution."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.steps: list[dict[str, Any]] = []
        self.success = False
        self.duration_seconds = 0.0
        self.outputs: list[Path] = []

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "success": self.success,
            "duration_seconds": round(self.duration_seconds, 2),
            "steps": self.steps,
            "outputs": [str(p) for p in self.outputs],
        }


class ProcessingPipeline:
    """
    Chainable geospatial processing pipeline.

    Define steps in Python or from YAML, then run them sequentially.
    Each step's output is passed as input to the next step.

    Example::

        from pygeofetch import PyGeoFetch
        client = PyGeoFetch()

        result = (
            client.pipeline("my-ndvi")
            .clip(bbox=(-74.1, 40.6, -73.7, 40.9))
            .reproject(crs="EPSG:4326")
            .ndvi(red="B04", nir="B08")
            .cog()
            .run(input="scene.tif")
        )

    Or from YAML::

        client.pipeline.from_yaml("ndvi_workflow.yaml").run()
    """

    def __init__(self, name: str, engine=None) -> None:
        self.name = name
        self._engine = engine
        self._steps: list[ProcessingStep] = []
        self._artifacts: dict[str, Any] = {}
        self._schedule: str | None = None
        self._description: str = ""
        self._output_dir: Path | None = None

    # ── Builder methods ───────────────────────────────────────────────────

    def clip(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("clip", kwargs))
        return self

    def reproject(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("reproject", kwargs))
        return self

    def resample(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("resample", kwargs))
        return self

    def cloud_mask(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("cloud_mask", kwargs))
        return self

    def cloud_fill(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("cloud_fill", kwargs))
        return self

    def atmos(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("atmos", kwargs))
        return self

    def composite(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("composite", kwargs))
        return self

    def mosaic(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("mosaic", kwargs))
        return self

    def ndvi(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("ndvi", kwargs))
        return self

    def evi(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("evi", kwargs))
        return self

    def ndwi(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("ndwi", kwargs))
        return self

    def ndbi(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("ndbi", kwargs))
        return self

    def tct(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("tct", kwargs))
        return self

    def pca(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("pca", kwargs))
        return self

    def lst(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("lst", kwargs))
        return self

    def vectorize(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("vectorize", kwargs))
        return self

    def smooth(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("smooth", kwargs))
        return self

    def zonal_stats(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("zonal_stats", kwargs))
        return self

    def compress(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("compress", kwargs))
        return self

    def cog(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("cog", kwargs))
        return self

    def topo_correct(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("topo_correct", kwargs))
        return self

    def pansharpen(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("pansharpen", kwargs))
        return self

    def dnbr(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("dnbr", kwargs))
        return self

    def savi(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("savi", kwargs))
        return self

    def nbr(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("nbr", kwargs))
        return self

    def mndwi(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("mndwi", kwargs))
        return self

    def ndsi(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("ndsi", kwargs))
        return self

    def ndmi(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("ndmi", kwargs))
        return self

    def albedo(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("albedo", kwargs))
        return self

    def band_math(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("band_math", kwargs))
        return self

    def buffer(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("buffer", kwargs))
        return self

    def centroids(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("centroids", kwargs))
        return self

    def add_geometry_metrics(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("add_geometry_metrics", kwargs))
        return self

    def despeckle(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("despeckle", kwargs))
        return self

    def calibrate(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("calibrate", kwargs))
        return self

    def flood_map(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("flood_map", kwargs))
        return self

    def terrain_correct(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("terrain_correct", kwargs))
        return self

    def threshold(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("threshold", kwargs))
        return self

    def flood_classify(self, **kwargs) -> ProcessingPipeline:
        """Flood classes; ``layover_shadow_mask="auto"`` takes the mask of the
        last ``terrain_correct(mask=True)`` step."""
        self._steps.append(ProcessingStep("flood_classify", kwargs))
        return self

    def clean_mask(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("clean_mask", kwargs))
        return self

    def accuracy(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("accuracy", kwargs))
        return self

    def exposure(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("exposure", kwargs))
        return self

    def coherence(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("coherence", kwargs))
        return self

    def tile(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("tile", kwargs))
        return self

    def stack(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("stack", kwargs))
        return self

    def texture(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("texture", kwargs))
        return self

    def regularize(self, **kwargs) -> ProcessingPipeline:
        self._steps.append(ProcessingStep("regularize", kwargs))
        return self

    def custom(self, func: Callable, **kwargs) -> ProcessingPipeline:
        """Add a custom processing function as a step."""
        self._steps.append(ProcessingStep("custom", {"func": func, **kwargs}))
        return self

    def set_schedule(self, cron: str) -> ProcessingPipeline:
        self._schedule = cron
        return self

    def output_dir(self, path: str | Path) -> ProcessingPipeline:
        self._output_dir = Path(path)
        return self

    # ── Execution ─────────────────────────────────────────────────────────

    def run(
        self,
        input: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> PipelineRunResult:
        """
        Execute all pipeline steps sequentially.

        Args:
            input:      Starting input file (required for first step).
            output_dir: Override output directory for all steps.

        Returns:
            :class:`PipelineRunResult` with step details and output paths.
        """
        run_result = PipelineRunResult(self.name)
        t_pipeline_start = time.time()
        out_dir = Path(output_dir or self._output_dir or ".")
        out_dir.mkdir(parents=True, exist_ok=True)

        current_input = Path(input) if input else None
        self._artifacts = {}
        for problem in self.check():
            if problem.startswith("order:"):
                warnings.warn(problem[len("order: ") :], UserWarning, stacklevel=2)

        logger.info(f"Pipeline '{self.name}': {len(self._steps)} steps")

        for i, step in enumerate(self._steps, 1):
            step_t0 = time.time()
            step_record: dict[str, Any] = {
                "step": step.step_type,
                "status": "pending",
                "index": i,
            }

            logger.info(f"  Step {i}/{len(self._steps)}: {step.step_type}")

            try:
                result = self._execute_step(step, current_input, out_dir, i)
                if result.success and result.output_path:
                    current_input = result.output_path
                    run_result.outputs.append(result.output_path)
                step_record["status"] = "ok" if result.success else "failed"
                step_record["output"] = (
                    str(result.output_path) if result.output_path else None
                )
                step_record["duration"] = round(time.time() - step_t0, 2)
                if result.error:
                    step_record["error"] = result.error
            except Exception as exc:
                step_record["status"] = "error"
                step_record["error"] = str(exc)
                step_record["duration"] = round(time.time() - step_t0, 2)
                logger.error(f"  Step {i} ({step.step_type}) failed: {exc}")

            run_result.steps.append(step_record)

        run_result.success = all(s["status"] == "ok" for s in run_result.steps)
        run_result.duration_seconds = time.time() - t_pipeline_start

        logger.info(
            f"Pipeline '{self.name}' complete in {run_result.duration_seconds:.1f}s "
            f"({'success' if run_result.success else 'FAILED'})"
        )
        return run_result

    def _execute_step(
        self,
        step: ProcessingStep,
        current_input: Path | None,
        out_dir: Path,
        step_num: int,
    ) -> ProcessingResult:
        """Dispatch a step to the appropriate processing method."""
        if self._engine is None:
            msg = "Pipeline has no engine — create via client.pipeline('name')"
            raise RuntimeError(msg)

        cfg = dict(step.config)
        # Auto-set output dir, with the extension of what the step writes
        if "output" not in cfg and current_input:
            ext = _OUTPUT_EXT.get(step.step_type, ".tif")
            if step.step_type == "vectorize":
                ext = _VECTOR_EXT.get(cfg.get("format", "geojson"), ".geojson")
            cfg["output"] = str(out_dir / f"step{step_num:02d}_{step.step_type}{ext}")

        # Auto-set input from pipeline state
        if current_input and "input" not in cfg:
            cfg["input"] = str(current_input)

        # Dispatch
        st = step.step_type

        if st == "custom":
            func = cfg.pop("func")
            return func(current_input, **cfg)
        if st not in STEP_TYPES:
            msg = f"Unknown pipeline step type: {st!r}"
            raise ValueError(msg)
        ns, method, rename = STEP_TYPES[st]
        if rename and "input" in cfg:
            cfg[rename] = cfg.pop("input")
        if st == "flood_classify" and cfg.get("layover_shadow_mask") == "auto":
            m = self._artifacts.get("layover_shadow_mask")
            if m is None:
                raise ValueError(
                    "layover_shadow_mask: auto needs an earlier terrain_correct "
                    "step with mask: true"
                )
            cfg["layover_shadow_mask"] = m
        result = getattr(getattr(self._engine, ns), method)(**cfg)
        if (
            st == "terrain_correct"
            and result.success
            and (result.metadata or {}).get("mask")
        ):
            self._artifacts["layover_shadow_mask"] = result.metadata["mask"]
        return result

    def check(self) -> list[str]:
        """
        Problems found without running: unknown step types (``"unknown: ..."``)
        and SAR steps in the wrong order (``"order: ..."``; despeckling DN
        before calibration mixes the calibration's range dependence into the
        filter windows, and a terrain-corrected product is already
        calibrated).
        """
        problems = []
        seen = []
        for s in self._steps:
            t = s.step_type
            if t != "custom" and t not in STEP_TYPES:
                problems.append(f"unknown: step type {t!r}")
            if t in _CALIBRATING and "despeckle" in seen:
                problems.append(
                    f"order: 'despeckle' runs before '{t}'. Calibrate (or terrain-correct) "
                    "first, then despeckle the calibrated backscatter."
                )
            if t == "calibrate" and "terrain_correct" in seen:
                problems.append(
                    "order: 'calibrate' after 'terrain_correct': the terrain-"
                    "corrected product is already calibrated."
                )
            seen.append(t)
        return problems

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Export pipeline to YAML file."""
        pipeline_dict = {
            "name": self.name,
            "description": self._description,
            "schedule": self._schedule,
            "steps": [{s.step_type: s.config} for s in self._steps],
        }
        Path(path).write_text(yaml.dump(pipeline_dict, default_flow_style=False))
        logger.info(f"Pipeline saved → {path}")

    @classmethod
    def from_yaml(cls, path: str | Path, engine=None) -> ProcessingPipeline:
        """Load pipeline from a YAML definition file."""
        with open(path) as f:
            d = yaml.safe_load(f)
        pl = cls(name=d.get("name", Path(path).stem), engine=engine)
        pl._description = d.get("description", "")
        pl._schedule = d.get("schedule")
        for step_dict in d.get("steps", []):
            for step_type, config in step_dict.items():
                pl._steps.append(ProcessingStep(step_type, config or {}))
        return pl

    def __repr__(self) -> str:
        return f"ProcessingPipeline(name={self.name!r}, steps={len(self._steps)})"
