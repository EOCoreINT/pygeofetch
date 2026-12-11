"""
Exposure statistics (AUDIT.md P4.3): how much ground, how many people and
which land cover a hazard map touches, per zone.

* **Areas** are true ground areas (:func:`cleanup.ground_areas`): exact on
  geographic grids, corrected for the projection's areal scale on projected
  ones (Web Mercator would otherwise overstate areas by sec² latitude).
* **Population** rasters hold counts per pixel (e.g. WorldPop, GHS-POP), and
  counts must not be interpolated. When the hazard pixels are finer than the
  population pixels, each hazard pixel takes the density of the population
  pixel its centre falls in times its own ground area; otherwise the hazard
  class is sampled at each population pixel's centre. Either way each person
  is counted once, and only inside the hazard map.
* **No data** in the hazard map is reported as its own area, and people in
  it as "unmapped", never as "not exposed".
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

NODATA = 255


def _rows(grid, r0, r1):
    cols = np.arange(grid.shape[1]) + 0.5
    rows = np.arange(r0, r1) + 0.5
    C, R = np.meshgrid(cols, rows)
    t = grid.transform
    return t.c + C * t.a + R * t.b, t.f + C * t.d + R * t.e


def _sample(src_grid, values, xs, ys, crs):
    """Values of the ``src_grid`` pixels containing points (xs, ys in ``crs``)."""
    from rasterio.warp import transform as warp

    if crs != src_grid.crs:
        xs, ys = (
            np.asarray(v).reshape(np.shape(xs))
            for v in warp(crs, src_grid.crs, xs.ravel(), ys.ravel())
        )
    col, row = ~src_grid.transform * (xs, ys)
    col, row = np.floor(col).astype(np.int64), np.floor(row).astype(np.int64)
    inside = (
        (row >= 0) & (row < src_grid.shape[0]) & (col >= 0) & (col < src_grid.shape[1])
    )
    out = np.full(xs.shape, np.nan)
    out[inside] = values[row[inside], col[inside]]
    return out


def exposure(
    hazard,
    output=None,
    *,
    hazard_classes: Sequence = (1,),
    zones=None,
    zone_field: Optional[str] = None,
    population=None,
    landcover=None,
    landcover_names: Optional[dict] = None,
    nodata=NODATA,
    block_rows: int = 512,
):
    """
    Exposure of ``hazard`` (a class raster, e.g. flood_classify output).

    Args:
        hazard_classes:  Values counted as exposed (default 1, open flood).
        zones, zone_field: Polygons (path or GeoDataFrame) for per-zone rows;
                         ``zone_field`` names them (default: row number).
                         Without zones, one row for the whole map.
        population:      Raster of people per pixel.
        landcover:       Class raster; exposed area per class. Names from
                         ``landcover_names`` (WorldCover names by default
                         when the values match).
        output:          CSV, one row per zone.

    Returns a ProcessingResult with ``metadata["zones"]`` (the rows) and
    ``metadata["total"]``.
    """
    import rasterio

    from pygeofetch.processing import provenance as _provenance
    from pygeofetch.processing.base import ProcessingResult
    from pygeofetch.processing.cleanup import ground_areas
    from pygeofetch.processing.grid import grid_of, read_on_grid
    from pygeofetch.processing.rasterize import burn

    hazard = Path(hazard)
    grid = grid_of(hazard)
    if not grid.georeferenced or grid.crs is None:
        raise ValueError("the hazard map needs georeferencing for areas")
    with rasterio.open(hazard) as s:
        haz = s.read(1)
        nd = s.nodata if s.nodata is not None else nodata
    exposed = np.isin(haz, list(hazard_classes))
    valid = haz != nd
    area = ground_areas(grid.transform, grid.crs, grid.shape) / 1e6  # km²

    names = ["all"]
    zid = np.ones(grid.shape, np.int32)
    zone_frame = None
    if zones is not None:
        import geopandas as gpd

        from pygeofetch.processing.rasterize import _frame

        zone_frame = _frame(zones, grid.crs).reset_index(drop=True)
        zone_frame = gpd.GeoDataFrame(
            zone_frame.assign(_zid=np.arange(1, len(zone_frame) + 1)),
            geometry="geometry",
            crs=zone_frame.crs,
        )
        zid = burn(zone_frame, grid, attribute="_zid", fill=0, dtype="int32")
        names = (
            [str(v) for v in zone_frame[zone_field]]
            if zone_field
            else [str(i) for i in range(len(zone_frame))]
        )
    nz = len(names)

    def per_zone(weights, mask):
        z = zid[mask]
        w = weights[mask] if np.ndim(weights) else np.full(z.size, weights)
        return np.bincount(z, weights=w, minlength=nz + 1)[1:]

    rows: list[dict[str, Any]] = [{"zone": n} for n in names]
    cols = {
        "zone_km2": per_zone(area, zid > 0),
        "mapped_km2": per_zone(area, valid & (zid > 0)),
        "no_data_km2": per_zone(area, ~valid & (zid > 0)),
        "exposed_km2": per_zone(area, exposed & valid & (zid > 0)),
    }
    lc_names = {}
    if landcover is not None:
        from pygeofetch.processing.ancillary import WORLDCOVER_CLASSES

        lc, _ = read_on_grid(Path(landcover), grid, input_scale="categorical")
        vals = np.unique(lc[np.isfinite(lc) & exposed & valid]).astype(int)
        lookup = landcover_names or (
            WORLDCOVER_CLASSES if set(vals) <= set(WORLDCOVER_CLASSES) else {}
        )
        for v in vals:
            key = f"exposed_km2_{lookup.get(int(v), v)}".replace(" ", "_").replace(
                "/", ""
            )
            lc_names[int(v)] = key
            cols[key] = per_zone(area, exposed & valid & (zid > 0) & (lc == v))

    pop_method = None
    if population is not None:
        pg = grid_of(Path(population))
        with rasterio.open(population) as s:
            pop = s.read(1).astype(np.float64)
            if s.nodata is not None:
                pop[pop == s.nodata] = np.nan
        pop[~np.isfinite(pop) | (pop < 0)] = 0.0
        pop_area = ground_areas(pg.transform, pg.crs, pg.shape) / 1e6
        density = pop / pop_area  # people per km²
        # compare pixel sizes in km² (median of each grid)
        fine = np.median(area) <= np.median(pop_area) / 4
        e_pop, m_pop, u_pop = (np.zeros(nz) for _ in range(3))
        if fine:
            pop_method = "density at hazard pixel centres"
            for r0 in range(0, grid.shape[0], block_rows):
                r1 = min(r0 + block_rows, grid.shape[0])
                xs, ys = _rows(grid, r0, r1)
                d = _sample(pg, density, xs, ys, grid.crs)
                d[~np.isfinite(d)] = 0.0
                people = d * area[r0:r1]
                z = zid[r0:r1]
                for acc, m in (
                    (e_pop, exposed[r0:r1] & valid[r0:r1]),
                    (m_pop, valid[r0:r1]),
                    (u_pop, ~valid[r0:r1]),
                ):
                    acc += np.bincount(
                        z[m & (z > 0)], weights=people[m & (z > 0)], minlength=nz + 1
                    )[1:]
        else:
            pop_method = "hazard sampled at population pixel centres"
            xs, ys = _rows(pg, 0, pg.shape[0])
            h = _sample(grid, haz.astype(np.float64), xs, ys, pg.crs)
            z = _sample(grid, zid.astype(np.float64), xs, ys, pg.crs)
            z = np.where(np.isfinite(z), z, 0).astype(np.int64)
            inside = np.isfinite(h) & (z > 0)
            hv = inside & (h != nd)
            for acc, m in (
                (e_pop, hv & np.isin(h, list(hazard_classes))),
                (m_pop, hv),
                (u_pop, inside & (h == nd)),
            ):
                acc += np.bincount(z[m], weights=pop[m], minlength=nz + 1)[1:]
        cols.update(
            population_exposed=e_pop, population_mapped=m_pop, population_unmapped=u_pop
        )

    for k, v in cols.items():
        for i, r in enumerate(rows):
            r[k] = float(v[i])
    for r in rows:
        r["exposed_fraction_of_mapped"] = (
            r["exposed_km2"] / r["mapped_km2"] if r["mapped_km2"] > 0 else float("nan")
        )
    total = {k: float(np.sum(v)) for k, v in cols.items()}
    if output is not None:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    meta = {
        "zones": rows,
        "total": total,
        "hazard_classes": list(hazard_classes),
        "population_method": pop_method,
        "landcover_columns": lc_names,
        "area_method": "ground area (ellipsoid / areal scale)",
    }
    logger.info(
        "Exposure: %.3f km² exposed of %.3f km² mapped",
        total["exposed_km2"],
        total["mapped_km2"],
    )
    return _provenance.record(
        ProcessingResult(
            success=True,
            operation="exposure",
            input_path=hazard,
            output_path=Path(output) if output else None,
            metadata=meta,
        ),
        "post.exposure",
        parameters={"hazard_classes": list(hazard_classes), "zone_field": zone_field},
        inputs=[
            (r, Path(p))
            for r, p in (
                ("hazard", hazard),
                ("zones", zones),
                ("population", population),
                ("landcover", landcover),
            )
            if isinstance(p, (str, Path))
        ],
    )


def vector_exposure(
    hazard,
    features,
    *,
    hazard_classes: Sequence = (1,),
    nodata=NODATA,
    name: Optional[str] = None,
):
    """
    Exposure of vector features (buildings, roads, rail, facilities) to a
    hazard class raster.

    * points: number inside the exposed area;
    * lines: length inside the exposed area (km, in the local UTM zone);
    * polygons: number touching the exposed area, and the exposed part of
      their area (km², equal-area).

    Features over no-data pixels of the hazard map are counted separately
    as ``unobserved``: the map cannot say whether they were exposed.
    Exposure is not damage: inside the mapped water at overpass time.
    """
    import geopandas as gpd
    import rasterio
    from rasterio.features import shapes
    from shapely.geometry import shape
    from shapely.ops import unary_union

    from pygeofetch.processing.grid import grid_of
    from pygeofetch.processing.rasterize import _frame

    hazard = Path(hazard)
    grid = grid_of(hazard)
    with rasterio.open(hazard) as s:
        haz = s.read(1)
        nd = s.nodata if s.nodata is not None else nodata

    def polys(mask):
        geoms = [
            shape(g)
            for g, v in shapes(
                mask.astype(np.uint8), mask=mask, transform=grid.transform
            )
            if v == 1
        ]
        return unary_union(geoms) if geoms else None

    exposed = polys(np.isin(haz, list(hazard_classes)) & (haz != nd))
    unobserved = polys(haz == nd)
    gdf = _frame(features, grid.crs)
    kinds = set(gdf.geom_type.str.replace("Multi", ""))
    if len(kinds) != 1:
        raise ValueError(
            f"mixed geometry types {sorted(kinds)}; pass one type at a time"
        )
    kind = kinds.pop()
    zone = gpd.GeoSeries([exposed], crs=grid.crs) if exposed is not None else None
    out = {
        "layer": name
        or (Path(features).stem if isinstance(features, (str, Path)) else "features"),
        "geometry": kind.lower(),
        "n_features": int(len(gdf)),
    }

    def hits(region):
        if region is None:
            return np.zeros(len(gdf), bool)
        return gdf.intersects(region).to_numpy()

    hit = hits(exposed)
    in_unobs = hits(unobserved) & ~hit
    out["n_exposed"] = int(hit.sum())
    out["n_unobserved"] = int(in_unobs.sum())
    if kind == "LineString":
        utm = gdf.estimate_utm_crs()
        lines = gdf.to_crs(utm)
        total_km = float(lines.length.sum() / 1e3)
        inside_km = (
            float(lines.intersection(zone.to_crs(utm).iloc[0]).length.sum() / 1e3)
            if zone is not None
            else 0.0
        )
        out.update(length_km=total_km, exposed_length_km=inside_km)
    elif kind == "Polygon":
        c = (
            gdf.to_crs(4326).union_all().centroid
            if hasattr(gdf, "union_all")
            else gdf.to_crs(4326).unary_union.centroid
        )
        laea = f"+proj=laea +lat_0={c.y} +lon_0={c.x} +datum=WGS84 +units=m"
        g = gdf.to_crs(laea)
        out["area_km2"] = float(g.area.sum() / 1e6)
        out["exposed_area_km2"] = (
            float(g.intersection(zone.to_crs(laea).iloc[0]).area.sum() / 1e6)
            if zone is not None
            else 0.0
        )
    return out
