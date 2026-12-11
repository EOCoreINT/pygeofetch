"""
Provenance sidecars for processing outputs.

Every processing step in the SAR hazard-mapping chain writes a JSON sidecar
next to its output, named ``<output>.json`` (for ``flood.tif`` that is
``flood.tif.json``, so it never collides with a GeoJSON output). It records
what was run, with which parameters, on which inputs (path, size, SHA-256),
what it produced, the software versions, and ancillary data such as
calibration LUT names, orbit-file IDs or DEM tiles::

    {
      "schema": "pygeofetch.provenance/1",
      "operation": "sar.despeckle",
      "created_utc": "...",
      "software": {"pygeofetch": "...", "python": "...", "numpy": "...", ...},
      "parameters": {...},
      "inputs":  [{"role": "input", "path": "...", "size_bytes": ..., "sha256": "..."}],
      "outputs": [{"role": "output", "path": "...", "size_bytes": ..., "sha256": "..."}],
      "ancillary": {...}
    }

Writing a sidecar never fails the step it describes: an error is logged and
returned to the caller instead. Set the environment variable
``PYGEOFETCH_PROVENANCE=0`` to switch sidecars off.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

logger = logging.getLogger(__name__)

SCHEMA = "pygeofetch.provenance/1"
SIDECAR_SUFFIX = ".json"

_HASH_CACHE: dict[tuple, str] = {}
_HASH_LOCK = threading.Lock()


def provenance_enabled() -> bool:
    """False when ``PYGEOFETCH_PROVENANCE`` is set to 0/false/no/off."""
    value = os.environ.get("PYGEOFETCH_PROVENANCE", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def sidecar_path(output: str | Path) -> Path:
    """Path of the sidecar for ``output`` (``<output>.json``)."""
    output = Path(output)
    return output.with_name(output.name + SIDECAR_SUFFIX)


def sha256_file(path: str | Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    """SHA-256 of a file, cached by (path, size, mtime) for repeated inputs."""
    p = Path(path).resolve()
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns)
    with _HASH_LOCK:
        hit = _HASH_CACHE.get(key)
    if hit:
        return hit
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    digest = h.hexdigest()
    with _HASH_LOCK:
        _HASH_CACHE[key] = digest
    return digest


def describe_file(path: str | Path, role: str) -> dict:
    """Path, size and SHA-256 of a file (directories: path only)."""
    p = Path(path)
    entry: dict[str, Any] = {"role": role, "path": str(p.resolve())}
    if p.is_file():
        entry["size_bytes"] = p.stat().st_size
        entry["sha256"] = sha256_file(p)
    elif p.is_dir():
        entry["kind"] = "directory"
    else:
        entry["missing"] = True
    return entry


def _software() -> dict:
    info: dict[str, Any] = {"python": platform.python_version()}
    try:
        from pygeofetch import __version__

        info["pygeofetch"] = __version__
    except Exception:  # noqa: BLE001
        info["pygeofetch"] = None
    for mod in ("numpy", "scipy", "rasterio"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            pass
    try:
        import rasterio

        info["gdal"] = rasterio.__gdal_version__
    except Exception:  # noqa: BLE001
        pass
    return info


def _jsonable(value: Any) -> Any:
    """Convert parameters to JSON-safe values (paths, numpy, tuples...)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if value == value and abs(value) != float("inf") else str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item") and callable(value.item):  # numpy scalar
        try:
            return _jsonable(value.item())
        except Exception:  # noqa: BLE001
            pass
    if hasattr(value, "shape"):  # arrays are not parameters; summarise
        return f"<array shape={tuple(value.shape)}>"
    return repr(value)


def write_sidecar(
    output: str | Path,
    operation: str,
    parameters: Mapping[str, Any] | None = None,
    inputs: Iterable[tuple[str, str | Path]] | None = None,
    ancillary: Mapping[str, Any] | None = None,
    extra_outputs: Iterable[str | Path] | None = None,
) -> Path | None:
    """
    Write ``<output>.json`` describing one processing step.

    Args:
        output:        The step's main output file.
        operation:     Dotted name, e.g. ``"sar.despeckle"``.
        parameters:    The step's parameters (made JSON-safe).
        inputs:        ``(role, path)`` pairs, e.g. ``[("input", p), ("reference", r)]``.
        ancillary:     Orbit-file IDs, DEM tiles, LUT names, ... (JSON-safe).
        extra_outputs: Further files the step produced.

    Returns:
        The sidecar path, or None when provenance is disabled.

    Raises:
        OSError and friends on failure; use :func:`record` for the
        never-raising variant used by processing steps.
    """
    if not provenance_enabled():
        return None
    output = Path(output)
    doc = {
        "schema": SCHEMA,
        "operation": operation,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "software": _software(),
        "parameters": _jsonable(dict(parameters or {})),
        "inputs": [describe_file(p, role) for role, p in (inputs or [])],
        "outputs": [describe_file(output, "output")]
        + [describe_file(p, "output") for p in (extra_outputs or [])],
        "ancillary": _jsonable(dict(ancillary or {})),
    }
    path = sidecar_path(output)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n")
    os.replace(tmp, path)
    return path


def record(
    result: Any,
    operation: str,
    parameters=None,
    inputs=None,
    ancillary=None,
    extra_outputs=None,
) -> Any:
    """
    Write the sidecar for a successful ProcessingResult, never raising.

    Sets ``result.metadata["provenance"]`` to the sidecar path, or
    ``result.metadata["provenance_error"]`` if writing failed. Returns
    ``result`` for chaining.
    """
    out = getattr(result, "output_path", None)
    if not getattr(result, "success", False) or out is None:
        return result
    try:
        path = write_sidecar(
            out, operation, parameters, inputs, ancillary, extra_outputs
        )
        if path is not None:
            result.metadata["provenance"] = str(path)
    except Exception as exc:  # noqa: BLE001 — provenance must not fail a step
        logger.warning("Could not write provenance for %s: %s", out, exc)
        result.metadata["provenance_error"] = str(exc)
    return result


def read_sidecar(output: str | Path) -> dict:
    """Load the sidecar of ``output``."""
    return json.loads(sidecar_path(output).read_text())
