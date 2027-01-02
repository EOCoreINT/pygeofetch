"""
pygeofetch monitor — CLI entry point for Feature 4 (Automated
Monitoring).

Scope: this command searches, finds dates that are new since the last run, plans
the pairs they need, and saves the result, using
pygeofetch.core.state.ProjectState and
pygeofetch.core.monitor.plan_monitoring_run. It does not download, coregister,
form interferograms or run invert_weighted(); those are separate pipeline stages
that you run yourself. Use it to see what a scheduled run would do.
"""

from __future__ import annotations

import logging

import click
from rich.console import Console
from rich.markup import escape

from pygeofetch.core.monitor import plan_monitoring_run
from pygeofetch.core.state import ProjectState, RunSummary

console = Console()
logger = logging.getLogger("pygeofetch.cli.monitor")


@click.group(
    name="monitor", help="Automated, incremental InSAR monitoring (Feature 4)."
)
def monitor():
    pass


@monitor.command(
    name="run",
    help="Run one real monitoring cycle: search for new scenes, plan incremental processing.",
)
@click.option(
    "--state-db",
    required=True,
    type=click.Path(),
    help="Path to this project's real state database.",
)
@click.option(
    "--bbox",
    required=True,
    type=str,
    help="Real AOI bounding box, 'minlon,minlat,maxlon,maxlat'.",
)
@click.option(
    "--satellites",
    default="Sentinel-1A,Sentinel-1B",
    help="Comma-separated real satellite names.",
)
@click.option(
    "--provider",
    default="alaska_satellite_facility",
    show_default=True,
    help="Provider to search.",
)
@click.option(
    "--relative-orbit",
    type=int,
    default=None,
    help="Sentinel-1 track. Scenes from different tracks cannot form a pair, so set this.",
)
@click.option(
    "--start-date",
    default=None,
    help="Earliest acquisition date, YYYY-MM-DD.",
)
@click.option(
    "--max-results",
    default=1000,
    show_default=True,
    type=int,
    help="Most scenes to read from the search.",
)
@click.option(
    "--n-neighbors",
    default=3,
    type=int,
    help="Real neighbors each new date connects to (spec default: 3).",
)
@click.option(
    "--cron-daily",
    is_flag=True,
    help="Marker flag for scheduled invocation (real cron job); does not change behavior, documents intent in logs.",
)
@click.pass_context
def monitor_run(
    ctx,
    state_db,
    bbox,
    satellites,
    provider,
    relative_orbit,
    start_date,
    max_results,
    n_neighbors,
    cron_daily,
):
    client = ctx.obj.get("client") if ctx.obj else None
    if client is None:
        from pygeofetch import PyGeoFetch

        client = PyGeoFetch()

    state = ProjectState(state_db)

    minlon, minlat, maxlon, maxlat = (float(x) for x in bbox.split(","))
    sat_list = [s.strip() for s in satellites.split(",")]

    from pygeofetch.models.search_query import SearchQuery

    query = SearchQuery(
        bbox=(minlon, minlat, maxlon, maxlat),
        satellites=sat_list,
        product_type="SLC",
        relative_orbit=relative_orbit,
        start_date=state.last_download_timestamp or start_date,
        max_results=max_results,
    )

    console.print(
        f"[bold]pygeofetch monitor[/bold] — {'scheduled' if cron_daily else 'manual'} run"
    )
    console.print(f"State: {state_db}")

    try:
        results = client.search(query, providers=[provider])
    except Exception as exc:
        state.record_run(RunSummary(status="failed", detail=f"search failed: {exc}"))
        console.print(f"[red]Search failed:[/red] {exc}")
        raise

    tracks = sorted({r.relative_orbit for r in results if r.relative_orbit})
    if len(tracks) > 1:
        raise click.ClickException(
            f"the scenes come from tracks {tracks}, which cannot be paired with each "
            "other; choose one with --relative-orbit"
        )
    if len(results) >= max_results:
        console.print(
            f"[yellow]The search stopped at {max_results} scenes, so dates may be "
            "missing. Raise --max-results or set --start-date.[/yellow]"
        )

    available_dates = sorted(
        {str(r.datetime)[:10] for r in results if getattr(r, "datetime", None)}
    )
    plan = plan_monitoring_run(state, available_dates, n_neighbors=n_neighbors)

    console.print(plan.message)
    if plan.new_dates:
        console.print(f"  New dates: {plan.new_dates}")
        console.print(f"  New pairs needed: {len(plan.new_pairs)}")

    state.record_run(
        RunSummary(
            status="success" if plan.network_changed else "no_new_scenes",
            n_new_scenes=len(plan.new_dates),
            detail=plan.message,
        )
    )

    return plan


@monitor.command(name="history", help="Show real run history for a monitoring project.")
@click.option("--state-db", required=True, type=click.Path(exists=True))
@click.option("--limit", default=20, type=int)
def monitor_history(state_db, limit):
    state = ProjectState(state_db)
    runs = state.run_history(limit=limit)
    if not runs:
        console.print("No real runs recorded yet.")
        return
    for run in runs:
        console.print(
            escape(f"[{run['status']}] {run['started_at']} — {run['detail']}")
        )
