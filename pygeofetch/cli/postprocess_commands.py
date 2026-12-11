"""CLI commands for post-processing: vectorize, smooth, zonal-stats, COG, etc."""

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
def post() -> None:
    """Post-process outputs — vectorize, smooth, zonal stats, buffer, COG, compress."""


@post.command("vectorize")
@click.argument("input", type=click.Path(exists=True))
@click.option("--output", "-o", default=None)
@click.option("--band", "-b", default=1, show_default=True, type=int)
@click.option(
    "--threshold",
    "-t",
    default=None,
    type=float,
    help="Binary threshold before vectorizing.",
)
@click.option(
    "--format", "-f", default="geojson", type=click.Choice(["geojson", "gpkg", "shp"])
)
@click.option(
    "--min-area",
    default=None,
    type=float,
    help="Minimum polygon area to keep (CRS units²).",
)
@click.option(
    "--values",
    default=None,
    help="Keep only these raster values, comma-separated (e.g. 1 for open flood).",
)
def vectorize_cmd(input, output, band, threshold, format, min_area, values):
    """Convert raster to vector polygons (polygonize)."""
    e = _engine()
    r = e.post.vectorize(
        input,
        output=output,
        band=band,
        threshold=threshold,
        format=format,
        min_area=min_area,
        values=[float(v) for v in values.split(",")] if values else None,
    )
    _pr(r, "vectorize")


@post.command("smooth")
@click.argument("input", type=click.Path(exists=True))
@click.option("--tolerance", "-t", default=1.0, show_default=True, type=float)
@click.option(
    "--method", "-m", default="simplify", type=click.Choice(["simplify", "buffer"])
)
@click.option("--output", "-o", default=None)
def smooth_cmd(input, tolerance, method, output):
    """Smooth/simplify vector geometries (Douglas-Peucker or buffer-unbuffer)."""
    e = _engine()
    r = e.post.smooth(input, tolerance=tolerance, method=method, output=output)
    _pr(r, f"smooth ({method}, tol={tolerance})")


@post.command("regularize")
@click.argument("input", type=click.Path(exists=True))
@click.option("--output", "-o", default=None)
def regularize_cmd(input, output):
    """Regularize (orthogonalize) building footprints or polygons."""
    e = _engine()
    r = e.post.regularize(input, output=output)
    _pr(r, "regularize")


@post.command("zonal-stats")
@click.argument("raster", type=click.Path(exists=True))
@click.argument("zones", type=click.Path(exists=True))
@click.option("--output", "-o", default=None, help="Output CSV path.")
@click.option(
    "--stats",
    default="count,mean,median,min,max,std",
    help="Comma-separated statistics to compute.",
)
@click.option("--band", "-b", default=1, show_default=True, type=int)
def zonal_stats_cmd(raster, zones, output, stats, band):
    """Compute zonal statistics for each polygon zone."""
    e = _engine()
    stat_list = [s.strip() for s in stats.split(",")]
    r = e.post.zonal_stats(
        raster=raster, zones=zones, output=output, stats=stat_list, band=band
    )
    _pr(r, "zonal-stats")


@post.command("buffer")
@click.argument("input", type=click.Path(exists=True))
@click.option("--distance", "-d", required=True, type=float)
@click.option(
    "--cap-style", default="round", type=click.Choice(["round", "flat", "square"])
)
@click.option("--output", "-o", default=None)
def buffer_cmd(input, distance, cap_style, output):
    """Add buffer around vector geometries."""
    e = _engine()
    r = e.post.buffer(input, distance=distance, cap_style=cap_style, output=output)
    _pr(r, f"buffer ({distance} units)")


@post.command("centroids")
@click.argument("input", type=click.Path(exists=True))
@click.option("--output", "-o", default=None)
def centroids_cmd(input, output):
    """Extract centroid points from polygons."""
    e = _engine()
    r = e.post.centroids(input, output=output)
    _pr(r, "centroids")


@post.command("geometry-metrics")
@click.argument("input", type=click.Path(exists=True))
@click.option("--output", "-o", default=None)
def metrics_cmd(input, output):
    """Add area, perimeter, and compactness columns to vector file."""
    e = _engine()
    r = e.post.add_geometry_metrics(input, output=output)
    _pr(r, "geometry-metrics")


@post.command("compress")
@click.argument("input", type=click.Path(exists=True))
@click.option(
    "--method",
    "-m",
    default="lzw",
    show_default=True,
    type=click.Choice(["lzw", "deflate", "zstd", "packbits"]),
)
@click.option("--output", "-o", default=None)
def compress_cmd(input, method, output):
    """Apply lossless compression to a GeoTIFF."""
    e = _engine()
    r = e.post.compress(input, method=method, output=output)
    _pr(r, f"compress ({method})")


@post.command("cog")
@click.argument("input", type=click.Path(exists=True))
@click.option(
    "--compress",
    "-c",
    default="deflate",
    type=click.Choice(["deflate", "lzw", "zstd", "none"]),
)
@click.option("--blocksize", "-b", default=512, show_default=True, type=int)
@click.option("--output", "-o", default=None)
def cog_cmd(input, compress, blocksize, output):
    """Convert to Cloud Optimized GeoTIFF (COG) with internal tiling and overviews."""
    e = _engine()
    r = e.post.cog(input, compress=compress, blocksize=blocksize, output=output)
    _pr(r, f"COG ({compress}, {blocksize}px)")


@post.command("overlay")
@click.argument("left", type=click.Path(exists=True))
@click.argument("right", type=click.Path(exists=True))
@click.option("--output", "-o", required=True)
@click.option(
    "--how",
    default="intersection",
    show_default=True,
    type=click.Choice(
        ["intersection", "union", "difference", "symmetric_difference", "identity"]
    ),
)
def overlay_cmd(left, right, output, how):
    """Real polygon overlay between two vector layers.

    Example: pygeofetch post overlay flood.geojson parcels.geojson -o flooded_parcels.geojson --how intersection
    """
    e = _engine()
    r = e.post.overlay(left, right, output=output, how=how)
    _pr(r, f"overlay ({how})")


@post.command("dissolve")
@click.argument("input", type=click.Path(exists=True))
@click.option("--output", "-o", required=True)
@click.option(
    "--by", default=None, help="Attribute column to group by before dissolving."
)
@click.option(
    "--aggfunc",
    default="first",
    show_default=True,
    help="How to aggregate other columns within each group.",
)
def dissolve_cmd(input, output, by, aggfunc):
    """Merge polygons sharing the same attribute value into single geometries.

    Example: pygeofetch post dissolve parcels.geojson -o zones.geojson --by land_use
    """
    e = _engine()
    r = e.post.dissolve(input, output=output, by=by, aggfunc=aggfunc)
    _pr(r, f"dissolve (by={by})")


@post.command("spatial-join")
@click.argument("left", type=click.Path(exists=True))
@click.argument("right", type=click.Path(exists=True))
@click.option("--output", "-o", required=True)
@click.option(
    "--how",
    default="inner",
    show_default=True,
    type=click.Choice(["inner", "left", "right"]),
)
@click.option(
    "--predicate",
    default="intersects",
    show_default=True,
    type=click.Choice(
        ["intersects", "contains", "within", "touches", "crosses", "overlaps"]
    ),
)
def spatial_join_cmd(left, right, output, how, predicate):
    """Attach attributes from one vector layer to another by real spatial relationship.

    Example: pygeofetch post spatial-join points.geojson zones.geojson -o joined.geojson --predicate within
    """
    e = _engine()
    r = e.post.spatial_join(left, right, output=output, how=how, predicate=predicate)
    _pr(r, f"spatial-join ({predicate})")


@post.command("clean-mask")
@click.argument("input")
@click.option("--output", "-o", default=None)
@click.option(
    "--min-area",
    "min_area_m2",
    type=float,
    default=None,
    help="Minimum mapping unit, m² of ground.",
)
@click.option(
    "--min-pixels", type=int, default=None, help="Minimum mapping unit, pixels."
)
@click.option(
    "--fill-holes", is_flag=True, help="Also fill enclosed holes below the unit."
)
@click.option("--morphology", type=click.Choice(["open", "close"]), default=None)
@click.option("--radius", type=int, default=1, show_default=True)
@click.option(
    "--connectivity", type=click.Choice(["4", "8"]), default="8", show_default=True
)
def clean_mask_cmd(
    input, output, min_area_m2, min_pixels, fill_holes, morphology, radius, connectivity
):
    """Clean a binary mask (1/0/255): morphology, then minimum mapping unit."""
    r = _engine().post.clean_mask(
        input,
        output,
        min_area_m2=min_area_m2,
        min_pixels=min_pixels,
        fill_holes=fill_holes,
        morphology=morphology,
        radius=radius,
        connectivity=int(connectivity),
    )
    _pr(r, "clean-mask")


def _classes(spec):
    """'dry=0,3;water=1,2' -> {'dry': [0, 3], 'water': [1, 2]}"""
    if not spec:
        return None
    out = {}
    for part in spec.split(";"):
        name, vals = part.split("=")
        out[name.strip()] = [int(v) for v in vals.split(",")]
    return out


@post.command("rasterize")
@click.argument("vector")
@click.argument("like")
@click.option("--output", "-o", required=True)
@click.option("--attribute", default=None)
@click.option("--value", type=int, default=1, show_default=True)
@click.option("--all-touched", is_flag=True)
@click.option(
    "--extent", default=None, help="Mapped area; outside becomes no data (255)."
)
def rasterize_cmd(vector, like, output, attribute, value, all_touched, extent):
    """Burn VECTOR onto the grid of LIKE."""
    r = _engine().post.rasterize(
        vector,
        like,
        output,
        attribute=attribute,
        value=value,
        all_touched=all_touched,
        extent=extent,
    )
    _pr(r, "rasterize")


@post.command("accuracy")
@click.argument("prediction")
@click.argument("reference")
@click.option("--prediction-classes", default=None, help="e.g. 'dry=0,3;water=1,2'")
@click.option("--reference-classes", default=None, help="e.g. 'dry=0;water=1'")
@click.option("--exclude", default=None, help="Raster; non-zero pixels are left out.")
@click.option("--output", "-o", default=None, help="JSON report.")
def accuracy_cmd(
    prediction, reference, prediction_classes, reference_classes, exclude, output
):
    """Accuracy of PREDICTION against REFERENCE (matrix in km², OA, kappa, F1, IoU)."""
    r = _engine().post.accuracy(
        prediction,
        reference,
        prediction_classes=_classes(prediction_classes),
        reference_classes=_classes(reference_classes),
        exclude=exclude,
        output=output,
    )
    _pr(r, "accuracy")
    if r.success:
        m = r.metadata
        console.print(f"  OA {m['overall_accuracy']:.4f}  kappa {m['kappa']:.4f}")
        for k, v in m["classes"].items():
            console.print(
                f"  {k}: UA {v['users_accuracy']:.3f} PA {v['producers_accuracy']:.3f}"
                f" F1 {v['f1']:.3f} IoU {v['iou']:.3f}"
            )


@post.command("exposure")
@click.argument("hazard")
@click.option("--output", "-o", default=None, help="CSV, one row per zone.")
@click.option(
    "--classes",
    "hazard_classes",
    default="1",
    show_default=True,
    help="Comma-separated exposed values.",
)
@click.option("--zones", default=None)
@click.option("--zone-field", default=None)
@click.option("--population", default=None, help="People per pixel raster.")
@click.option("--landcover", default=None)
def exposure_cmd(
    hazard, output, hazard_classes, zones, zone_field, population, landcover
):
    """Exposed ground area, population and land cover per zone."""
    r = _engine().post.exposure(
        hazard,
        output,
        hazard_classes=[int(v) for v in hazard_classes.split(",")],
        zones=zones,
        zone_field=zone_field,
        population=population,
        landcover=landcover,
    )
    _pr(r, "exposure")
    if r.success:
        t = r.metadata["total"]
        console.print(
            f"  exposed {t['exposed_km2']:.3f} km² of {t['mapped_km2']:.3f} km² mapped"
        )
        if "population_exposed" in t:
            console.print(f"  population exposed {t['population_exposed']:.0f}")


@post.command("water-reference")
@click.argument("green")
@click.argument("other")
@click.option("--output", "-o", required=True)
@click.option(
    "--index", type=click.Choice(["mndwi", "ndwi"]), default="mndwi", show_default=True
)
@click.option("--threshold", default="auto", show_default=True)
@click.option(
    "--scl", default=None, help="Sentinel-2 SCL raster (clouds, shadow, snow masked)."
)
@click.option(
    "--offset",
    type=float,
    default=0.0,
    show_default=True,
    help="BOA offset (-1000 for processing baseline >= 04.00).",
)
def water_reference_cmd(green, other, output, index, threshold, scl, offset):
    """Sentinel-2 water mask (1/0/255) from GREEN and SWIR/NIR."""
    r = _engine().post.water_reference(
        green,
        other,
        output,
        index=index,
        scl=scl,
        offset=offset,
        threshold=threshold if threshold == "auto" else float(threshold),
    )
    _pr(r, "water-reference")
