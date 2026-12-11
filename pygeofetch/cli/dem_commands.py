"""CLI commands for DEMs and the EGM2008 geoid."""

from __future__ import annotations

import click

from pygeofetch.cli.sar_commands import _pr


@click.group()
def dem() -> None:
    """DEMs for terrain correction (Copernicus GLO-30, EGM2008 geoid)."""


@dem.command("get")
@click.option(
    "--bbox",
    required=True,
    help="west,south,east,north in degrees, e.g. 19.8,49.8,20.2,50.2",
)
@click.option("--output", "-o", default=None)
@click.option(
    "--height",
    type=click.Choice(["ellipsoid", "orthometric"]),
    default="ellipsoid",
    show_default=True,
    help="ellipsoid: WGS84 ellipsoidal heights (for geocoding); "
    "orthometric: EGM2008 heights as published.",
)
@click.option(
    "--resolution",
    default=1.0 / 3600.0,
    show_default="1 arc-second",
    type=float,
    help="Pixel size in degrees.",
)
@click.option(
    "--buffer",
    "buffer_deg",
    default=0.02,
    show_default=True,
    type=float,
    help="Margin around the bbox, degrees.",
)
@click.option(
    "--missing",
    type=click.Choice(["sea", "error"]),
    default="sea",
    show_default=True,
    help="Absent tiles (open ocean): fill with sea level, or fail.",
)
@click.option(
    "--geoid-path",
    default=None,
    help="EGM2008 grid (us_nga_egm08_25.tif). Default: found or downloaded once.",
)
@click.option(
    "--no-download",
    is_flag=True,
    help="Never download the geoid grid; fail if it is not on disk.",
)
def get_cmd(
    bbox, output, height, resolution, buffer_deg, missing, geoid_path, no_download
):
    """Copernicus DEM GLO-30 over a bbox, as a GeoTIFF (EPSG:4326)."""
    from pygeofetch.processing.dem import DEMService

    try:
        box = tuple(float(v) for v in bbox.split(","))
    except ValueError as exc:
        raise click.BadParameter(
            "expected four numbers: west,south,east,north"
        ) from exc
    if len(box) != 4:
        raise click.BadParameter("expected four numbers: west,south,east,north")
    r = DEMService().get(
        box,
        output,
        height=height,
        resolution_deg=resolution,
        buffer_deg=buffer_deg,
        missing=missing,
        geoid_path=geoid_path,
        download_geoid=not no_download,
    )
    _pr(r, "dem get")


@dem.command("geoid")
@click.option("--geoid-path", default=None, help="Use this grid instead of searching.")
@click.option("--no-download", is_flag=True, help="Only report; never download.")
def geoid_cmd(geoid_path, no_download):
    """Locate (or download once) the EGM2008 geoid grid and print its path."""
    from pygeofetch.processing.geoid import GeoidUnavailableError, get_geoid_grid

    try:
        click.echo(str(get_geoid_grid(geoid_path, download=not no_download)))
    except (GeoidUnavailableError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc


@dem.command("ancillary")
@click.argument("layer", type=click.Choice(["gsw_occurrence", "worldcover", "hand"]))
@click.argument("like")
@click.option("--output", "-o", required=True)
@click.option(
    "--tile-url", default=None, help="Template with {name}, or a local tile folder."
)
def ancillary_cmd(layer, like, output, tile_url):
    """Read a public ancillary layer (GSW, WorldCover, HAND) onto LIKE's grid."""
    from pygeofetch.processing.ancillary import AncillaryService

    r = AncillaryService().get(layer, like, output, tile_url=tile_url)
    click.echo(
        f"{layer} -> {r.output_path} (tiles {', '.join(r.metadata['tiles'])}; "
        f"valid {r.metadata['valid_fraction']:.0%})"
    )
