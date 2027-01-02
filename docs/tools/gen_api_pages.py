#!/usr/bin/env python3
"""Write one API page per pygeofetch module into ``docs/api/``.

``conf.py`` runs this at the start of every English HTML build, so the API
reference always matches the code. The pages are not committed. The text on them
comes from the docstrings, through ``sphinx.ext.autodoc``.
"""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "pygeofetch"

# (package, title, what it holds), in sidebar order
PACKAGES = [
    ("core", "Client and core", "The `PyGeoFetch` client and the parts behind it: login, search, download, scheduling, monitoring and cache."),
    ("models", "Models", "Queries, scenes, download options and results."),
    ("providers", "Providers", "The common provider interface and one module for each data archive."),
    ("validation", "Validation", "Checks on optical scenes before download, and accuracy measures."),
    ("streaming", "Streaming", "Reading only your area from Cloud-Optimized GeoTIFFs."),
    ("stac_compute", "STAC compute", "Window calculation and partial reads from remote files."),
    ("processing", "Processing", "Preprocessing, indices, masks, classification, DEMs, mosaics and postprocessing."),
    ("processor", "Processor", "Loading, stacking, Landsat extraction and time series."),
    ("sar", "SAR", "Calibration, terrain correction, speckle, flood mapping and multitemporal analysis."),
    ("insar", "InSAR", "From bursts and orbits to interferograms, unwrapping and displacement time series."),
    ("optical", "Optical offset tracking", "Ground displacement from pairs of optical images."),
    ("multisensor", "Multi-sensor", "Pipelines that combine two kinds of sensor."),
    ("geotech", "Geotechnical risk", "Risk maps from displacement results."),
    ("viz", "Visualization", "Plots and interactive maps."),
    ("config", "Configuration", "Settings and where they are read from."),
    ("utils", "Utilities", "Files, geometry, retries, remote archives and logging helpers."),
    ("cli", "Command line code", "The code behind the `pygeofetch` command. To use the command, see the [CLI guide](../../reference/cli.md)."),
]


def _directive(module: str, *options: str) -> str:
    body = "\n".join(f"   :{o}:" for o in options)
    return f"```{{eval-rst}}\n.. automodule:: {module}\n{body}\n```\n"


def _modules(pkg: Path) -> list[Path]:
    """Public modules; names starting with an underscore are left out."""
    return sorted(p for p in pkg.glob("*.py") if not p.name.startswith("_"))


def generate(docs: Path) -> int:
    """Rewrite ``docs/api`` and return the number of module pages."""
    on_disk = {p.parent.name for p in PACKAGE.glob("*/__init__.py")}
    missing = on_disk - {p[0] for p in PACKAGES}
    if missing:
        msg = f"add these packages to PACKAGES in {Path(__file__).name}: {sorted(missing)}"
        raise RuntimeError(msg)

    out = docs / "api"
    pages: dict[Path, str] = {}
    count = 0
    toc = []
    rows = []
    for name, title, summary in PACKAGES:
        pkg = PACKAGE / name
        entries = []
        for mod in _modules(pkg):
            dotted = f"pygeofetch.{name}.{mod.stem}"
            pages[out / name / f"{mod.stem}.md"] = f"# {name}.{mod.stem}\n\n" + _directive(
                dotted, "members", "undoc-members", "show-inheritance", "ignore-module-all"
            )
            entries.append(f"{mod.stem} <{mod.stem}>")
            count += 1
        doc = ast.get_docstring(ast.parse((pkg / "__init__.py").read_text(encoding="utf-8")))
        intro = _directive(f"pygeofetch.{name}", "no-members", "no-index") if doc else ""
        pages[out / name / "index.md"] = (
            f"# {title}\n\n{summary}\n\n{intro}\n## Modules\n\n"
            "```{toctree}\n:maxdepth: 1\n\n" + "\n".join(entries) + "\n```\n"
        )
        toc.append(f"{name}/index")
        rows.append(f"| [{title}]({name}/index.md) | `pygeofetch.{name}` | {summary.replace('../../', '../')} |")

    pages[out / "index.md"] = (
        "# API reference\n\n"
        "Every public module, class and function in pygeofetch, built from the code itself. "
        "Each entry shows its inputs and what it returns. **[source]** opens the code.\n\n"
        "New to the package? Start with the [Python API guide](../reference/python-api.md), "
        "which shows the usual order of calls.\n\n"
        "| Section | Import path | What it holds |\n|---|---|---|\n" + "\n".join(rows) + "\n\n"
        "```{toctree}\n:hidden:\n:maxdepth: 2\n\n" + "\n".join(toc) + "\n```\n"
    )

    # Write only what changed, so a repeat build does not read every page again.
    for old in set(out.rglob("*.md")) - set(pages):
        old.unlink()
    for path, text in pages.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
    return count


if __name__ == "__main__":
    print(generate(ROOT / "docs"), "module pages")
