"""CLI commands for stack jobs (:mod:`pygeofetch.insar.stack_job`)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click


@click.group()
def job() -> None:
    """Sentinel-1 stack jobs: search to binned pairs, resumable, to a folder or s3://."""


@job.command("init")
@click.argument("path", type=click.Path(dir_okay=False))
@click.option("--force", is_flag=True, help="Overwrite an existing file.")
def init(path: str, force: bool) -> None:
    """Write a job file template to PATH."""
    from pygeofetch.insar.stack_job import JOB_TEMPLATE

    p = Path(path)
    if p.exists() and not force:
        raise click.ClickException(f"{p} exists (use --force to overwrite it)")
    p.write_text(JOB_TEMPLATE)
    click.echo(f"wrote {p}: edit it, then run `pygeofetch job run {p}`")


def _spec(path, work_dir, output):
    from pygeofetch.insar.stack_job import JobSpec

    spec = JobSpec.load(path)
    if work_dir:
        spec.work_dir = str(Path(work_dir).resolve())
    if output:
        spec.output = output if "://" in output else str(Path(output).resolve())
    return spec


@job.command("run")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--work-dir", default=None, help="Override the job file's work_dir.")
@click.option(
    "--output",
    default=None,
    help="Override the job file's output (a folder or s3://bucket/prefix).",
)
def run(path: str, work_dir: str, output: str) -> None:
    """Run (or resume) the job in PATH."""
    from pygeofetch.insar.stack_job import StackJob

    logging.getLogger("pygeofetch.insar.stack_job").setLevel(logging.INFO)
    summary = StackJob(_spec(path, work_dir, output)).run()
    click.echo(json.dumps(summary, indent=1))


@job.command("status")
@click.argument("path", type=click.Path(exists=True, dir_okay=False))
@click.option("--work-dir", default=None, help="Override the job file's work_dir.")
@click.option("--output", default=None, help="Override the job file's output.")
def status(path: str, work_dir: str, output: str) -> None:
    """What is done for the job in PATH (reads its state file only)."""
    from pygeofetch.insar.stack_job import StackJob

    click.echo(json.dumps(StackJob(_spec(path, work_dir, output)).status(), indent=1))
