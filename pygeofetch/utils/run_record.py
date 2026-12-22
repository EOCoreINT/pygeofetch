"""
Keep a processing run reproducible: every reported number in one JSON file, every figure numbered with its caption.

A notebook or script makes one :class:`RunRecord` at the top and calls :meth:`RunRecord.record` for each number it
reports and :meth:`RunRecord.save_fig` for each figure. The result is ``results.json``::

    {"values":  {"aoi_area_km2": {"value": 512.3, "unit": "km²"}, ...},
     "figures": {"study_area": {"n": 1, "caption": "..."}, ...}}

and ``figures/fig_01_study_area.png``, ... A figure keeps its number when its cell is run again.

The module also has the small raster and download helpers such runs need: :func:`read_raster`,
:func:`write_geotiff`, :func:`download_once` and :func:`cached_dem`.

Example::

    from pygeofetch.utils.run_record import RunRecord
    run = RunRecord()                       # results.json and figures/ in the current folder
    run.record("relief_m", 310, "m")
    run.save_fig(fig, "study_area", "The study area and the Sentinel-1 frame.")
    run.checks({"stack closes": True})
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger(__name__)

PathLike = Union[str, Path]

__all__ = ["RunRecord", "read_raster", "write_geotiff", "download_once", "cached_dem"]


class RunRecord:
    """
    The numbers and figures of one run, written to ``results.json`` after every change.

    Args:
        folder: the run's folder; ``results.json``, ``figures/`` and ``outputs/`` go here.
        results_file: name of the JSON file, inside ``folder``.
        figures_dir: folder for the figures, inside ``folder``.
        dpi: resolution of the saved figures.
        show: show each figure after saving it (in a notebook); False closes it instead.
        resume: start from an existing ``results.json`` instead of an empty record.
    """

    def __init__(
        self,
        folder: PathLike = ".",
        results_file: str = "results.json",
        figures_dir: str = "figures",
        dpi: int = 150,
        show: bool = True,
        resume: bool = False,
    ):
        self.folder = Path(folder)
        self.path = self.folder / results_file
        self.figures_dir = self.folder / figures_dir
        self.outputs_dir = self.folder / "outputs"
        self.dpi = dpi
        self.show = show
        for d in (self.folder, self.figures_dir, self.outputs_dir):
            d.mkdir(parents=True, exist_ok=True)
        self.data: Dict[str, Dict[str, Any]] = {"values": {}, "figures": {}}
        if resume and self.path.exists():
            self.data = json.loads(self.path.read_text())
            self.data.setdefault("values", {})
            self.data.setdefault("figures", {})

    # -- numbers -------------------------------------------------------------------------------------
    @property
    def values(self) -> Dict[str, Dict[str, Any]]:
        return self.data["values"]

    @property
    def figures(self) -> Dict[str, Dict[str, Any]]:
        return self.data["figures"]

    def record(self, key: str, value: Any, unit: str = "") -> Any:
        """Store a reported number (or list, dict, string) under ``key`` and write the file; returns ``value``."""
        self.values[key] = {"value": value, "unit": unit}
        self._write()
        return value

    def get(self, key: str, default: Any = None) -> Any:
        """The value recorded under ``key``, or ``default``."""
        return self.values.get(key, {}).get("value", default)

    def _write(self) -> None:
        self.path.write_text(json.dumps(self.data, indent=1, default=str))

    # -- figures -------------------------------------------------------------------------------------
    def figure_path(self, name: str) -> Path:
        """Where the figure ``name`` is (or will be) saved: ``figures/fig_NN_name.png``."""
        n = self.figures.setdefault(name, {"n": len(self.figures) + 1})["n"]
        return self.figures_dir / f"fig_{n:02d}_{name}.png"

    def save_fig(
        self, fig, name: Optional[str] = None, caption: Optional[str] = None
    ) -> Path:
        """
        Save ``fig`` as the next numbered figure (or under its old number), with its caption.

        ``fig`` is a matplotlib figure with ``name`` and ``caption``, or a figure object from
        :mod:`pygeofetch.viz.ground_motion`, which carries its own (``name`` / ``caption`` given here win).
        """
        import matplotlib.pyplot as plt

        if (
            hasattr(fig, "figure")
            and hasattr(fig, "caption")
            and not hasattr(fig, "savefig")
        ):
            name, caption, fig = name or fig.name, caption or fig.caption, fig.figure
        if not name or caption is None:
            raise ValueError("save_fig needs a name and a caption")
        path = self.figure_path(name)
        self.figures[name]["caption"] = caption
        fig.savefig(path, dpi=self.dpi, bbox_inches="tight")
        if self.show:
            plt.show()
        else:
            plt.close(fig)
        self.record("_figures", len(self.figures))
        return path

    def all_figures_saved(self) -> bool:
        """True if every figure in the record exists on disk."""
        return all(self.figure_path(k).exists() for k in self.figures)

    # -- end of the run ------------------------------------------------------------------------------
    def checks(self, checks: Mapping[str, Any]) -> Dict[str, bool]:
        """Record the run's final checks (name -> passed) and return them as plain booleans."""
        result = {k: bool(v) for k, v in checks.items()}
        self.record("checks", result)
        failed = [k for k, v in result.items() if not v]
        if failed:
            logger.warning("run checks failed: %s", ", ".join(failed))
        return result

    def freeze_environment(self, path: PathLike = "environment.lock.txt") -> Path:
        """Write the exact package versions of this Python (``pip freeze``) next to the results."""
        path = self.folder / path
        out = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            check=False,
        )
        path.write_text(out.stdout)
        return path


# ---------------------------------------------------------------------------------------------------
def read_raster(path: PathLike, band: int = 1) -> np.ndarray:
    """One band of a raster as float, with its nodata value turned into NaN."""
    import rasterio

    with rasterio.open(path) as src:
        a = src.read(band).astype(float)
        if src.nodata is not None:
            a[a == src.nodata] = np.nan
    return a


def write_geotiff(
    array: np.ndarray,
    path: PathLike,
    transform,
    crs: str = "EPSG:4326",
    nodata: float = np.nan,
) -> Path:
    """Write a 2-D array (row 0 = north) as a float32 GeoTIFF."""
    import rasterio

    a = np.asarray(array, dtype=np.float32)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=a.shape[0],
        width=a.shape[1],
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(a, 1)
    return path


def download_once(url: str, path: PathLike, timeout: float = 300.0) -> Path:
    """Download ``url`` to ``path`` unless the file is already there (written via a temporary file)."""
    import httpx

    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with httpx.stream("GET", url, timeout=timeout, follow_redirects=True) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    tmp.replace(path)
    return path


def cached_dem(
    client,
    aoi: Tuple[float, float, float, float],
    path: PathLike,
    height: str = "ellipsoid",
    buffer_deg: float = 0.05,
) -> Path:
    """
    The Copernicus 30 m DEM over ``aoi`` (west, south, east, north) with a margin, downloaded once and reused.

    Args:
        client: a ``pygeofetch`` client (its ``dem`` service does the download).
        height: ``"ellipsoid"`` (heights above WGS84: for radar geometry) or ``"orthometric"`` (above sea level: for maps).
    """
    path = Path(path)
    if path.exists():
        return path
    return Path(
        client.dem.get(
            aoi, output=str(path), height=height, buffer_deg=buffer_deg
        ).output_path
    )
