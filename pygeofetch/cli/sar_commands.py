"""CLI commands for SAR processing."""

from __future__ import annotations

import sys

import click
from rich.console import Console

console = Console()


def _engine():
    from pygeofetch.core.engine import PyGeoFetch

    return PyGeoFetch(log_level="WARNING")


def _pr(result, name):
    if result.success:
        size = (
            result.output_path.stat().st_size / (1024 * 1024)
            if result.output_path and result.output_path.exists()
            else 0
        )
        console.print(
            f"[green]✓[/] {name} → {result.output_path}"
            f" ({size:.1f} MB, {result.duration_seconds:.2f}s)"
        )
        for k, v in (result.metadata or {}).items():
            console.print(f"  {k}: {v}")
    else:
        console.print(f"[red]✗[/] {name} failed: {result.error}")
        sys.exit(1)


@click.group()
def sar() -> None:
    """SAR processing — despeckle, calibrate, flood map, coherence."""


@sar.command("despeckle")
@click.argument("input", type=click.Path(exists=True))
@click.option(
    "--filter",
    "-f",
    "filter_name",
    default="lee",
    show_default=True,
    type=click.Choice(["lee", "enhanced_lee", "frost", "gamma", "boxcar"]),
)
@click.option("--window", "-w", default=5, show_default=True, type=int)
@click.option(
    "--looks",
    default=1.0,
    show_default=True,
    type=float,
    help="Equivalent number of looks (ENL) of the input power image.",
)
@click.option(
    "--input-scale",
    default=None,
    type=click.Choice(["linear", "amplitude", "db"]),
    help="What the file holds. Default: read the UNITS tag. Filtering is always "
    "done in linear power.",
)
@click.option(
    "--damping",
    default=1.0,
    show_default=True,
    type=float,
    help="Damping factor K for enhanced_lee and frost.",
)
@click.option("--output", "-o", default=None)
def despeckle_cmd(input, filter_name, window, looks, input_scale, damping, output):
    """SAR speckle filtering (Lee, Enhanced Lee, Frost, Gamma MAP, Boxcar)."""
    e = _engine()
    r = e.sar.despeckle(
        input,
        filter=filter_name,
        window=window,
        num_looks=looks,
        output=output,
        input_scale=input_scale,
        damping=damping,
    )
    _pr(r, f"despeckle ({filter_name}, {window}×{window})")


@sar.command("calibrate")
@click.argument("input", type=click.Path(exists=True))
@click.option(
    "--output-type", default="sigma0", type=click.Choice(["sigma0", "gamma0", "beta0"])
)
@click.option("--db/--linear", "in_db", default=True, show_default=True)
@click.option(
    "--calibration-constant",
    default=None,
    type=float,
    help="Calibration constant A for a generic DN raster (sigma0 = DN^2 / A^2). "
    "Not needed for a Sentinel-1 .zip/.SAFE, which uses its own LUTs.",
)
@click.option(
    "--incidence-angle",
    default=None,
    help="Incidence angle for gamma0/beta0 on a generic raster: degrees, or a raster path.",
)
@click.option(
    "--approximate",
    is_flag=True,
    default=False,
    help="Allow gamma0/beta0 with a fixed nominal 38 deg incidence angle.",
)
@click.option(
    "--polarisation",
    default="VV",
    show_default=True,
    help="Band to calibrate from a Sentinel-1 product.",
)
@click.option("--output", "-o", default=None)
def calibrate_cmd(
    input,
    output_type,
    in_db,
    calibration_constant,
    incidence_angle,
    approximate,
    polarisation,
    output,
):
    """Radiometric calibration: DN → sigma0/gamma0/beta0 backscatter coefficient."""
    e = _engine()
    if incidence_angle is not None:
        try:
            incidence_angle = float(incidence_angle)
        except ValueError:
            pass  # a raster path
    r = e.sar.calibrate(
        input,
        output_type=output_type,
        in_db=in_db,
        output=output,
        calibration_constant=calibration_constant,
        incidence_angle=incidence_angle,
        approximate=True if approximate else None,
        polarisation=polarisation,
    )
    _pr(r, f"calibrate ({output_type}, {'dB' if in_db else 'linear'})")


@sar.command("flood-map")
@click.argument("input", type=click.Path(exists=True))
@click.option(
    "--threshold",
    "-t",
    default=-15.0,
    show_default=True,
    type=float,
    help="Backscatter threshold below which pixels = water (dB).",
)
@click.option(
    "--reference",
    "-r",
    default=None,
    type=click.Path(exists=True),
    help="Pre-event reference image for change-based detection.",
)
@click.option(
    "--change-threshold-db",
    default=None,
    type=float,
    help="With --reference: minimum backscatter change (dB) that flags a pixel. "
    "If omitted, the deprecated legacy rule abs(threshold * 0.5) is used.",
)
@click.option("--output", "-o", default=None)
def flood_map_cmd(input, threshold, reference, change_threshold_db, output):
    """Flood mapping from SAR backscatter (simple threshold or change-based)."""
    e = _engine()
    r = e.sar.flood_map(
        input,
        threshold=threshold,
        reference=reference,
        output=output,
        change_threshold_db=change_threshold_db,
    )
    _pr(r, "flood-map")


@sar.command("coherence")
@click.argument("image1", type=click.Path(exists=True))
@click.argument("image2", type=click.Path(exists=True))
@click.option("--window", "-w", default=7, show_default=True, type=int)
@click.option("--output", "-o", default=None)
def coherence_cmd(image1, image2, window, output):
    """Interferometric coherence between two co-registered SAR images."""
    e = _engine()
    r = e.sar.coherence(image1, image2, window=window, output=output)
    _pr(r, "coherence")


@sar.command("orbit")
@click.argument("product")
@click.option(
    "--kind",
    type=click.Choice(["auto", "precise", "restituted"]),
    default="auto",
    show_default=True,
    help="auto: precise (POEORB) if published, else restituted (RESORB).",
)
@click.option(
    "--cache-dir",
    default=None,
    help="Orbit cache. Default: $PYGEOFETCH_ORBIT_DIR or ~/.pygeofetch/orbits.",
)
def orbit_cmd(product, kind, cache_dir):
    """Download (or reuse) the orbit file for a Sentinel-1 product name."""
    from pygeofetch.core.orbits import OrbitNotFoundError, get_orbit

    try:
        orbit = get_orbit(product, kind=kind, cache_dir=cache_dir)
    except (OrbitNotFoundError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"{orbit.kind}: {orbit.path}")
    click.echo(
        f"valid {orbit.validity_start.isoformat()} .. "
        f"{orbit.validity_stop.isoformat()}"
    )


@sar.command("terrain-correct")
@click.argument("product")
@click.option("--output", "-o", default=None)
@click.option("--polarisation", "-p", default="VV", show_default=True)
@click.option(
    "--output-type",
    type=click.Choice(["sigma0", "beta0", "gamma0", "gamma0_T"]),
    default="sigma0",
    show_default=True,
    help="gamma0_T: terrain-flattened gamma0 (Small 2011).",
)
@click.option("--db/--linear", "in_db", default=True, show_default=True)
@click.option(
    "--dem",
    default=None,
    help="DEM file. Default: Copernicus GLO-30 over the scene (ellipsoidal).",
)
@click.option(
    "--dem-height",
    type=click.Choice(["auto", "ellipsoid", "orthometric"]),
    default="auto",
    show_default=True,
    help="Heights of --dem; auto reads its HEIGHT tag.",
)
@click.option(
    "--orbit",
    default="auto",
    show_default=True,
    help="auto, precise, restituted, annotation, or an .EOF file.",
)
@click.option(
    "--resolution",
    default=10.0,
    show_default=True,
    type=float,
    help="Output pixel size in metres.",
)
@click.option("--crs", default=None, help="Output CRS. Default: UTM zone of the scene.")
@click.option(
    "--bbox", default=None, help="west,south,east,north: process only this AOI."
)
@click.option("--no-noise-removal", is_flag=True, help="Keep thermal noise.")
@click.option(
    "--mask",
    "mask",
    is_flag=True,
    help="Also write the layover/shadow mask (<output>_mask.tif).",
)
@click.option(
    "--lia",
    "lia",
    is_flag=True,
    help="Also write the local incidence angle (<output>_lia.tif).",
)
@click.option(
    "--oversample",
    default=1,
    show_default=True,
    type=int,
    help="DEM facets per output pixel and axis for gamma0_T and the mask.",
)
def terrain_correct_cmd(
    product,
    output,
    polarisation,
    output_type,
    in_db,
    dem,
    dem_height,
    orbit,
    resolution,
    crs,
    bbox,
    no_noise_removal,
    mask,
    lia,
    oversample,
):
    """Calibrate and terrain-correct a Sentinel-1 GRD .SAFE.zip (range-Doppler)."""
    aoi = None
    if bbox:
        try:
            aoi = tuple(float(v) for v in bbox.split(","))
        except ValueError as exc:
            raise click.BadParameter("expected west,south,east,north") from exc
        if len(aoi) != 4:
            raise click.BadParameter("expected west,south,east,north")
    e = _engine()
    r = e.sar.terrain_correct(
        product,
        output,
        polarisation=polarisation,
        output_type=output_type,
        in_db=in_db,
        dem=dem,
        dem_height=dem_height,
        orbit=orbit,
        resolution=resolution,
        crs=crs,
        aoi_bbox=aoi,
        remove_noise=not no_noise_removal,
        mask=mask,
        incidence_angle=lia,
        oversample=oversample,
    )
    _pr(r, "terrain-correct")


@sar.command("threshold")
@click.argument("input")
@click.option(
    "--method",
    type=click.Choice(["split", "ki", "otsu", "otsu_kstd"]),
    default="split",
    show_default=True,
)
@click.option(
    "--scale",
    "input_scale",
    type=click.Choice(["db", "linear", "amplitude"]),
    default=None,
    help="Input scale; default the UNITS tag.",
)
@click.option(
    "--tile",
    default=100,
    show_default=True,
    type=int,
    help="split: tile size in pixels.",
)
@click.option(
    "--prior",
    type=click.Choice(["scene", "balanced"]),
    default="scene",
    show_default=True,
    help="split: class proportions of the threshold.",
)
@click.option(
    "--k",
    "k",
    default=1.0,
    show_default=True,
    type=float,
    help="otsu_kstd: standard deviations below Otsu.",
)
@click.option(
    "--spread",
    type=click.Choice(["low", "image"]),
    default="low",
    show_default=True,
    help="otsu_kstd: std of the low class or of the image.",
)
def threshold_cmd(input, method, input_scale, tile, prior, k, spread):
    """Automatic water/land threshold (dB) of a backscatter raster."""
    r = _engine().sar.threshold(
        input,
        method,
        input_scale=input_scale,
        tile=tile,
        prior=prior,
        k=k,
        spread=spread,
    )
    if not r.success:
        console.print(f"[red]✗[/] threshold: {r.error}")
        raise SystemExit(1)
    m = r.metadata
    console.print(
        f"[green]✓[/] {m['threshold_db']:.2f} dB ({method}, {m['n_samples']} pixels)"
    )
    if method == "split":
        console.print(
            f"  tiles bimodal/used/total: {m['tiles_bimodal']}/{m['tiles_used']}"
            f"/{m['tiles_total']}"
        )


@sar.command("composite")
@click.argument("inputs", nargs=-1, required=True)
@click.option("--output", "-o", required=True)
@click.option(
    "--method",
    type=click.Choice(["mean", "median", "min", "max", "std"]),
    default="mean",
    show_default=True,
)
@click.option(
    "--scale",
    "input_scale",
    type=click.Choice(["db", "linear", "amplitude"]),
    default=None,
    help="Input scale; default each input's UNITS tag.",
)
@click.option("--min-observations", default=1, show_default=True, type=int)
def composite_cmd(inputs, output, method, input_scale, min_observations):
    """Per-pixel composite over time of backscatter rasters (in linear power)."""
    r = _engine().sar.temporal_composite(
        list(inputs),
        output,
        method,
        input_scale=input_scale,
        min_observations=min_observations,
    )
    _pr(r, "composite")


@sar.command("quegan-yu")
@click.argument("inputs", nargs=-1, required=True)
@click.option("--output-dir", "-o", required=True)
@click.option("--window", default=7, show_default=True, type=int)
@click.option(
    "--scale",
    "input_scale",
    type=click.Choice(["db", "linear", "amplitude"]),
    default=None,
    help="Input scale; default each input's UNITS tag.",
)
def quegan_yu_cmd(inputs, output_dir, window, input_scale):
    """Quegan-Yu multitemporal speckle filter (one output per date)."""
    r = _engine().sar.quegan_yu(
        list(inputs), output_dir, window=window, input_scale=input_scale
    )
    _pr(r, "quegan-yu")


@sar.command("max-extent")
@click.argument("masks", nargs=-1, required=True)
@click.option("--output", "-o", required=True)
def max_extent_cmd(masks, output):
    """Maximum flood extent of a series of masks (1 water, 0 dry, 255 no data)."""
    _pr(_engine().sar.max_extent(list(masks), output), "max-extent")


@sar.command("persistence")
@click.argument("masks", nargs=-1, required=True)
@click.option("--output", "-o", required=True)
def persistence_cmd(masks, output):
    """Water frequency of a series of flood masks (band 1), observations (band 2)."""
    _pr(_engine().sar.persistence(list(masks), output), "persistence")


def _thr(v):
    return v if v in (None, "auto") else float(v)


@sar.command("flood-classify")
@click.argument("post")
@click.option("--output", "-o", required=True)
@click.option("--pre", default=None, help="Pre-event backscatter (VV).")
@click.option("--post-vh", default=None)
@click.option("--pre-vh", default=None)
@click.option(
    "--threshold",
    default="auto",
    show_default=True,
    help="Water threshold of VV in dB, or auto.",
)
@click.option("--threshold-vh", default="auto", show_default=True)
@click.option(
    "--change",
    default="auto",
    show_default=True,
    help="Drop of 10 log10(post/pre) in dB (negative), or auto.",
)
@click.option("--change-vh", default="auto", show_default=True)
@click.option(
    "--combine",
    type=click.Choice(["both", "either", "vv", "vh"]),
    default="both",
    show_default=True,
)
@click.option(
    "--increase",
    "increase_db",
    type=float,
    default=None,
    help="Also flag rises above this many dB (class 3).",
)
@click.option("--layover-shadow-mask", default=None)
@click.option(
    "--min-area",
    "min_area_m2",
    type=float,
    default=None,
    help="Drop flood patches below this many m².",
)
@click.option("--ratio-output", default=None, help="Also write 10 log10(post/pre), dB.")
@click.option("--ratio-vh-output", default=None, help="Also write the VH ratio, dB.")
@click.option("--disagreement", is_flag=True, help="Class 4 where VV and VH disagree.")
@click.option(
    "--hand", default=None, help="HAND raster (m); flood above --hand-max is dropped."
)
@click.option("--hand-max", "hand_max_m", default=15.0, show_default=True, type=float)
@click.option("--reference-water", default=None, help="Water occurrence raster (%).")
@click.option("--reference-water-min", default=80.0, show_default=True, type=float)
@click.option(
    "--exclusion-mask", default=None, help="Non-zero pixels are not classified."
)
def flood_classify_cmd(
    post,
    output,
    pre,
    post_vh,
    pre_vh,
    threshold,
    threshold_vh,
    change,
    change_vh,
    combine,
    increase_db,
    layover_shadow_mask,
    min_area_m2,
    ratio_output,
    ratio_vh_output,
    disagreement,
    hand,
    hand_max_m,
    reference_water,
    reference_water_min,
    exclusion_mask,
):
    """Flood classes from post- (and pre-) event backscatter, automatic thresholds."""
    kw = dict(
        pre=pre,
        post_vh=post_vh,
        pre_vh=pre_vh,
        threshold_db=_thr(threshold),
        threshold_vh_db=_thr(threshold_vh),
        change_db=_thr(change),
        change_vh_db=_thr(change_vh),
        combine=combine,
        layover_shadow_mask=layover_shadow_mask,
        min_area_m2=min_area_m2,
        ratio_output=ratio_output,
        ratio_vh_output=ratio_vh_output,
        disagreement=disagreement,
        hand=hand,
        hand_max_m=hand_max_m,
        reference_water=reference_water,
        reference_water_min=reference_water_min,
        exclusion_mask=exclusion_mask,
    )
    if increase_db is not None:
        kw.update(detect_increase=True, increase_db=increase_db)
    r = _engine().sar.flood_classify(post, output, **kw)
    _pr(r, "flood-classify")
    if r.success:
        for k, v in r.metadata["area_km2"].items():
            console.print(f"  {k}: {v:.3f} km²")
