"""
The figures of an SBAS ground-motion study, from the study area to the EGMS benchmark.

Each function draws one figure from results a study already has and returns a :class:`ReportFigure` (the
matplotlib figure, a file name and a caption); :meth:`pygeofetch.utils.run_record.RunRecord.save_fig` numbers and
saves it::

    from pygeofetch.utils.run_record import RunRecord
    from pygeofetch.viz import ground_motion as figs
    run = RunRecord()
    run.save_fig(figs.study_area(AOI, austria, vienna, "data/dem_sea_level.tif", rivers=danube, towns=towns))
    run.save_fig(figs.vertical_velocity(vertical, grid, sites, ts, incidence, datum, ref_lonlat=(lon, lat)))

Maps on a :class:`~pygeofetch.insar.mapgrid.MapGrid` are drawn in lon/lat with row 0 at the top (north). Every
function only draws: nothing is computed that changes a reported number.
"""

from __future__ import annotations

import logging
import textwrap
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "ReportFigure",
    "ViewingGeometry",
    "viewing_geometry",
    "study_area",
    "orbit_and_bursts",
    "acquisitions_and_baselines",
    "subswath_merge",
    "interferograms",
    "closure",
    "closure_mask",
    "vertical_velocity",
    "ground_motion_map",
    "egms_comparison",
]

AOI = Tuple[float, float, float, float]  # west, south, east, north


@dataclass
class ReportFigure:
    """A drawn figure, the name it is saved under and its caption (``info``: numbers the figure computed)."""

    figure: Any
    name: str
    caption: str
    info: Dict[str, Any] = field(default_factory=dict)


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _lat0(bbox) -> float:
    return np.radians(0.5 * (bbox[1] + bbox[3]))


def _days(d1: str, d2: str) -> int:
    return (date.fromisoformat(d2) - date.fromisoformat(d1)).days


def _north(ax):
    ax.annotate(
        "N ↑", xy=(0.95, 0.93), xycoords="axes fraction", ha="center", weight="bold"
    )


def _on_map(ax, array, grid, title, **style):
    """A grid array (row 0 = north) in lon/lat."""
    im = ax.imshow(array, extent=grid.extent, interpolation="nearest", **style)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    _north(ax)
    return im


def _show_tif(ax, path, title, band=1, **style):
    """A GeoTIFF in its own coordinates."""
    import rasterio

    from pygeofetch.utils.run_record import read_raster

    with rasterio.open(path) as src:
        b = src.bounds
    im = ax.imshow(
        read_raster(path, band),
        extent=(b.left, b.right, b.bottom, b.top),
        interpolation="nearest",
        **style,
    )
    ax.set_title(title, fontsize=10)
    _north(ax)
    return im


def _aoi_box(ax, aoi, lw=2):
    ax.add_patch(
        _plt().Rectangle(
            aoi[:2], aoi[2] - aoi[0], aoi[3] - aoi[1], fill=False, color="red", lw=lw
        )
    )


# ---------------------------------------------------------------------------------------------------
def study_area(
    aoi: AOI,
    country,
    region,
    dem_path,
    rivers=None,
    towns=None,
    country_name: str = "Austria",
    region_name: str = "Vienna",
    dem_range: Tuple[float, float] = (100, 600),
    rivers_label: str = "rivers",
) -> ReportFigure:
    """
    Country -> region -> area of interest, with rivers, towns and the elevation (heights above sea level).

    Args:
        country, region: GeoDataFrames (EPSG:4326) of the country's units and of the region of the study.
        dem_path: GeoTIFF of heights above sea level over the area.
        rivers: optional GeoDataFrame of lines; towns: optional GeoDataFrame of points with a ``name`` column.
        rivers_label: how the caption names the rivers, e.g. ``"the Danube"``.
    """
    plt = _plt()
    lat0 = _lat0(aoi)
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(17, 5))
    country.plot(ax=a1, color="lightgrey", edgecolor="white")
    region.plot(ax=a1, color="salmon")
    _aoi_box(a1, aoi, lw=1)
    a1.set_title(f"{country_name}, {region_name} in red")

    country.plot(ax=a2, color="whitesmoke", edgecolor="grey")
    region.plot(ax=a2, color="mistyrose", edgecolor="grey")
    if rivers is not None:
        rivers.plot(ax=a2, color="royalblue")
    if towns is not None:
        shown = towns.cx[aoi[0] - 0.08 : aoi[2] + 0.02, aoi[1] - 0.08 : aoi[3] + 0.08]
        shown.plot(ax=a2, color="black", markersize=10)
        for _, t in shown.iterrows():
            a2.annotate(
                t["name"],
                (t.geometry.x, t.geometry.y),
                fontsize=8,
                xytext=(3, 3),
                textcoords="offset points",
            )
    _aoi_box(a2, aoi)
    a2.set_xlim(aoi[0] - 0.1, aoi[2] + 0.1)
    a2.set_ylim(aoi[1] - 0.1, aoi[3] + 0.1)
    a2.set_aspect(1 / np.cos(lat0))
    a2.set_title(f"{region_name}: study area in red")

    im = _show_tif(
        a3,
        dem_path,
        "Elevation (m above sea level)",
        cmap="terrain",
        vmin=dem_range[0],
        vmax=dem_range[1],
    )
    if rivers is not None:
        rivers.plot(ax=a3, color="royalblue")
    a3.set_xlim(aoi[0], aoi[2])
    a3.set_ylim(aoi[1], aoi[3])
    a3.set_aspect(1 / np.cos(lat0))
    plt.colorbar(im, ax=a3, shrink=0.7)
    caption = (
        f"Study area: {country_name} → {region_name} → the area of interest, with {rivers_label} and towns (OpenStreetMap)."
        if rivers is not None and towns is not None
        else f"Study area: {country_name} → {region_name} → the area of interest."
    )
    return ReportFigure(fig, "study_area", caption)


# ---------------------------------------------------------------------------------------------------
@dataclass
class ViewingGeometry:
    """Flight and look direction of a frame, and an approximate ground track (lon/lat) for drawing."""

    heading_deg: float  # flight direction, degrees from north
    look_deg: float  # look direction (right-looking), degrees from north, not wrapped
    nadir_offset_km: (
        float  # ground distance from the swath's near edge to the satellite's nadir
    )
    ground_track: np.ndarray  # (2, 2): two lon/lat points on the ground track
    track_mid: np.ndarray  # lon/lat of the ground track beside the frame
    along_vec: (
        np.ndarray
    )  # one degree of latitude along the flight direction, in lon/lat units


def viewing_geometry(
    frame,
    aoi: AOI,
    pass_direction: str = "ASCENDING",
    orbit_height_km: float = 693.0,
    near_incidence_deg: float = 29.0,
) -> ViewingGeometry:
    """
    The flight direction from a Sentinel-1 frame footprint (its along-track edges run roughly north-south), the
    right-looking direction, and where the ground track lies (about 340 km from the near edge for IW).

    Args:
        frame: the frame footprint (shapely polygon, lon/lat).
    """
    lat0 = _lat0(aoi)
    corners = np.array(frame.exterior.coords)[:4]
    edges = [(corners[i], corners[(i + 1) % 4]) for i in range(4)]
    along = [
        (p, q) if q[1] > p[1] else (q, p)
        for p, q in edges
        if abs(q[1] - p[1]) > abs(q[0] - p[0]) * np.cos(lat0)
    ]
    heading = float(
        np.mean(
            [
                np.degrees(np.arctan2((q[0] - p[0]) * np.cos(lat0), q[1] - p[1]))
                for p, q in along
            ]
        )
    )
    if pass_direction.upper() == "DESCENDING":
        heading += 180
    look = heading + 90  # Sentinel-1 looks to the right of its flight direction
    r_earth = 6371.0
    nadir_offset_km = r_earth * np.radians(
        near_incidence_deg
        - np.degrees(
            np.arcsin(
                r_earth
                / (r_earth + orbit_height_km)
                * np.sin(np.radians(near_incidence_deg))
            )
        )
    )
    near_edge = (
        min(along, key=lambda e: e[0][0] + e[1][0])
        if pass_direction.upper() == "ASCENDING"
        else max(along, key=lambda e: e[0][0] + e[1][0])
    )
    mid = 0.5 * (near_edge[0] + near_edge[1])
    away = np.radians(look + 180)
    track_mid = mid + nadir_offset_km / 111.32 * np.array(
        [np.sin(away) / np.cos(lat0), np.cos(away)]
    )
    along_vec = np.array(
        [np.sin(np.radians(heading)) / np.cos(lat0), np.cos(np.radians(heading))]
    )
    ground_track = np.array([track_mid - 3.0 * along_vec, track_mid + 3.0 * along_vec])
    return ViewingGeometry(
        heading, look, float(nadir_offset_km), ground_track, track_mid, along_vec
    )


def orbit_and_bursts(
    aoi: AOI,
    frame,
    bursts,
    geometry: ViewingGeometry,
    track: int,
    pass_direction: str,
    countries=None,
    swath_cover: Optional[Mapping[str, float]] = None,
    rivers=None,
    pass_label: Optional[str] = None,
) -> ReportFigure:
    """
    The viewing geometry (frame, ground track, flight and look direction) and the bursts over the study area.

    Args:
        bursts: GeoDataFrame of burst footprints with ``burst_id`` and ``subswath`` columns.
        countries: optional GeoDataFrame drawn as the background of the orbit panel.
        swath_cover: optional ``{subswath: % of the area}`` for the title.
        pass_label: text after the heading, e.g. ``"ascending, ~16:43 UTC"`` (default: the pass in lower case).
    """
    import geopandas as gpd
    from matplotlib.patches import FancyArrowPatch

    plt = _plt()
    lat0 = _lat0(aoi)
    g = geometry
    centre = np.array([(aoi[0] + aoi[2]) / 2, (aoi[1] + aoi[3]) / 2])
    fig, (a1, a2) = plt.subplots(
        1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.15, 1]}
    )
    if countries is not None:
        countries.plot(ax=a1, color="whitesmoke", edgecolor="grey", lw=0.6)
    gpd.GeoSeries([frame], crs=4326).plot(
        ax=a1, color="steelblue", alpha=0.18, edgecolor="steelblue"
    )
    a1.plot(*g.ground_track.T, color="black", lw=1.5, ls="--")
    a1.add_patch(
        FancyArrowPatch(
            *(g.track_mid - 0.6 * g.along_vec, g.track_mid + 0.6 * g.along_vec),
            arrowstyle="-|>",
            mutation_scale=22,
            color="black",
        )
    )
    a1.annotate(
        f"Sentinel-1A ground track\nflies {g.heading_deg:.0f}° from north\n({pass_label or pass_direction.lower()})",
        g.track_mid,
        xytext=(12, 0),
        textcoords="offset points",
        fontsize=8,
        ha="left",
        va="center",
    )
    look_vec = np.array(
        [np.sin(np.radians(g.look_deg)) / np.cos(lat0), np.cos(np.radians(g.look_deg))]
    )
    a1.add_patch(
        FancyArrowPatch(
            *(centre - 1.6 * look_vec, centre - 0.15 * look_vec),
            arrowstyle="-|>",
            mutation_scale=20,
            color="darkorange",
            lw=2,
        )
    )
    a1.annotate(
        f"radar looks {g.look_deg % 360:.0f}°\n(to the right of the flight)",
        centre - 0.9 * look_vec,
        xytext=(0, -10),
        textcoords="offset points",
        color="darkorange",
        fontsize=8,
        ha="center",
        va="top",
    )
    _aoi_box(a1, aoi)
    a1.set_xlim(g.ground_track[:, 0].min() - 0.5, frame.bounds[2] + 0.3)
    a1.set_ylim(frame.bounds[1] - 0.3, frame.bounds[3] + 0.3)
    a1.set_aspect(1 / np.cos(lat0))
    a1.set_title(
        f"Orbit: track {track} {pass_direction.lower()}, one frame (blue), study area (red)"
    )

    colours = {"IW1": "#3b4fd8", "IW2": "#4fc1c6", "IW3": "#e8a33d"}
    for _, b in bursts.iterrows():
        gpd.GeoSeries([b.geometry], crs=4326).plot(
            ax=a2,
            color=colours[b.subswath],
            alpha=0.25,
            edgecolor=colours[b.subswath],
            lw=1.2,
        )
        c = b.geometry.representative_point()
        a2.annotate(b.burst_id, (c.x, c.y), fontsize=8, ha="center", va="center")
    if rivers is not None:
        rivers.plot(ax=a2, color="royalblue", lw=1)
    _aoi_box(a2, aoi)
    xmin, ymin, xmax, ymax = bursts.total_bounds
    a2.set_xlim(min(xmin, aoi[0]) - 0.05, max(xmax, aoi[2]) + 0.05)
    a2.set_ylim(min(ymin, aoi[1]) - 0.05, max(ymax, aoi[3]) + 0.05)
    a2.set_aspect(1 / np.cos(lat0))
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colours[s], alpha=0.4)
        for s in sorted(set(bursts.subswath))
    ]
    a2.legend(
        handles,
        sorted(set(bursts.subswath)),
        title="sub-swath",
        loc="lower right",
        fontsize=8,
    )
    a2.set_title(
        "Bursts over the study area"
        + (
            ": " + ", ".join(f"{sw} covers {v:.0f}%" for sw, v in swath_cover.items())
            if swath_cover
            else ""
        )
    )
    caption = (
        f"Viewing geometry of track {track} {pass_direction.lower()} (flight direction, look direction, "
        "ground track) and the bursts that cover the study area."
    )
    return ReportFigure(fig, "orbit_and_bursts", caption)


def acquisitions_and_baselines(
    baselines, spans: Optional[Mapping[int, str]] = None
) -> ReportFigure:
    """
    Acquisition dates (coloured by season, gaps over 12 days marked) and each date's perpendicular baseline with
    the pairs of the given spans.

    Args:
        baselines: DataFrame with ``date`` (ISO) and ``bperp_m``, sorted by date.
        spans: ``{days: colour}`` of the pairs to draw; default 12, 24 and 36 days.

    ``info`` has ``revisit_days_median`` and ``gaps_over_12_days``.
    """
    import pandas as pd

    plt = _plt()
    spans = spans or {12: "#3b4fd8", 24: "#4fc1c6", 36: "#e8a33d"}
    t = pd.to_datetime(baselines.date)
    fig, (a3, a4) = plt.subplots(
        2, 1, figsize=(14, 6), sharex=True, gridspec_kw={"height_ratios": [0.45, 2.2]}
    )
    season = {
        12: "#4f7bd8",
        1: "#4f7bd8",
        2: "#4f7bd8",
        3: "#5fb760",
        4: "#5fb760",
        5: "#5fb760",
        6: "#e8a33d",
        7: "#e8a33d",
        8: "#e8a33d",
        9: "#b5651d",
        10: "#b5651d",
        11: "#b5651d",
    }
    a3.vlines(t, 0, 1, colors=[season[d.month] for d in t], lw=2.5)
    gaps = np.diff(t.values).astype("timedelta64[D]").astype(int)
    for i, gp in enumerate(gaps):
        if gp > 12:
            a3.annotate(
                f"{gp} d gap",
                (t.iloc[i] + (t.iloc[i + 1] - t.iloc[i]) / 2, 1.05),
                ha="center",
                fontsize=8,
                color="crimson",
            )
    a3.set_yticks([])
    a3.set_ylim(0, 1.3)
    for side in ("left", "right", "top"):
        a3.spines[side].set_visible(False)
    a3.set_title(
        f"Acquisitions: {len(t)} dates, every {int(np.median(gaps))} days (colour = season)"
    )

    pos = dict(zip(baselines.date, zip(t, baselines.bperp_m)))
    for i, a in enumerate(baselines.date):
        for b in baselines.date[i + 1 :]:
            d = _days(a, b)
            if d in spans:
                (x1, y1), (x2, y2) = pos[a], pos[b]
                a4.plot([x1, x2], [y1, y2], color=spans[d], lw=1, alpha=0.7, zorder=1)
    a4.scatter(t, baselines.bperp_m, color="black", s=22, zorder=2)
    for d, c in spans.items():
        a4.plot([], [], color=c, label=f"{d}-day pairs")
    a4.axhline(0, color="grey", lw=0.6)
    a4.legend(fontsize=8, loc="upper right")
    a4.set_ylabel("perpendicular baseline (m)")
    a4.set_title(
        f"Perpendicular baselines relative to {baselines.date.iloc[0]}: "
        f"{baselines.bperp_m.min():.0f} to {baselines.bperp_m.max():.0f} m"
    )
    fig.tight_layout()
    caption = (
        f"Acquisition dates through {t.iloc[0].year}, and the perpendicular baseline of each date with "
        f"the {', '.join(f'{d}-' for d in list(spans)[:-1])}{' and ' if len(spans) > 1 else ''}"
        f"{list(spans)[-1]}-day pairs the network will use."
    )
    return ReportFigure(
        fig,
        "acquisitions_and_baselines",
        caption,
        {
            "revisit_days_median": int(np.median(gaps)),
            "gaps_over_12_days": [int(x) for x in gaps if x > 12],
        },
    )


# ---------------------------------------------------------------------------------------------------
def subswath_merge(
    coverage: np.ndarray,
    seam,
    aoi: AOI,
    subswaths: Sequence[str] = ("IW1", "IW2"),
    seam_max_rad: float = 0.3,
) -> ReportFigure:
    """
    Which sub-swath fills each grid cell, and the phase difference of the two over their overlap, per pair.

    Args:
        coverage: (H, W) 0 = no data, 1 = first sub-swath only, 2 = second only, 3 = both.
        seam: DataFrame with ``overlap_cells`` and ``seam_offset_rad`` per pair.
    """
    plt = _plt()
    covered = 100 * (coverage > 0).mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 4.8), constrained_layout=True)
    cmap = plt.matplotlib.colors.ListedColormap(
        ["white", "#3b4fd8", "#e8a33d", "#2a9d5c"]
    )
    a1.imshow(
        coverage,
        cmap=cmap,
        vmin=-0.5,
        vmax=3.5,
        extent=(aoi[0], aoi[2], aoi[1], aoi[3]),
        interpolation="nearest",
    )
    a1.legend(
        [plt.Rectangle((0, 0), 1, 1, color=c) for c in cmap.colors[1:]],
        [subswaths[0], subswaths[1], "both"],
        loc="lower left",
        fontsize=8,
    )
    a1.set_title(
        f"Which sub-swath fills each cell ({covered:.0f}% of the box has data)"
    )
    a1.set_aspect(1 / np.cos(np.radians((aoi[1] + aoi[3]) / 2)))
    a2.scatter(seam.overlap_cells, seam.seam_offset_rad, s=14, color="#3b4fd8")
    a2.axhline(0, color="grey", lw=0.8)
    for y in (-seam_max_rad, seam_max_rad):
        a2.axhline(y, color="crimson", ls="--", lw=0.8)
    a2.set_xlabel("overlap cells used")
    a2.set_ylabel(f"phase {subswaths[0]} − {subswaths[1]} (rad)")
    a2.set_title("Phase difference where the sub-swaths overlap, one point per pair")
    return ReportFigure(
        fig,
        "subswath_merge",
        "Grid cells filled by each sub-swath, and the mean phase difference of the "
        "two sub-swaths over their overlap for every pair.",
    )


def interferograms(
    phase: np.ndarray,
    pair: Tuple[str, str],
    mean_consistency: np.ndarray,
    pair_table,
    grid,
    min_coherence: float = 0.2,
) -> ReportFigure:
    """
    One wrapped interferogram, the mean phase consistency of the stack, and pair quality by time span.

    Args:
        pair_table: DataFrame with ``formed``, ``days`` and ``consistency_median`` per pair.
    """
    plt = _plt()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
    _on_map(
        a1,
        phase,
        grid,
        f"Wrapped phase {pair[0]} → {pair[1]} ({_days(*pair)} d)",
        cmap="hsv",
        vmin=-np.pi,
        vmax=np.pi,
    )
    im2 = _on_map(
        a2,
        mean_consistency,
        grid,
        "Mean phase consistency over all kept pairs",
        cmap="gray",
        vmin=0,
        vmax=1,
    )
    fig.colorbar(im2, ax=a2, shrink=0.8)
    by_span = pair_table[pair_table.formed].groupby("days").consistency_median
    a3.boxplot(
        [g.dropna() for _, g in by_span], tick_labels=[f"{d} d" for d in by_span.groups]
    )
    a3.axhline(min_coherence, color="crimson", ls="--", label="kept above")
    a3.legend()
    a3.set_title("Median phase consistency per pair, by time span")
    return ReportFigure(
        fig,
        "interferograms",
        "The most consistent interferogram, the mean phase consistency, and pair "
        "quality by span.",
    )


def closure(
    sequential: Mapping[int, Any], orders: Sequence[int], whole, grid
) -> ReportFigure:
    """
    Per-cell mean closure angle of each sequential-closure order, and the whole-stack triplet closures.

    Args:
        sequential: ``{order: result of pygeofetch.insar.closure.sequential_closure}``.
        whole: result of ``stack_closure`` (its ``used`` triplets).
    """
    plt = _plt()
    shown = [o for o in orders if sequential[o].n_closures]
    fig, axes = plt.subplots(
        1, len(shown) + 1, figsize=(6 * (len(shown) + 1), 5), constrained_layout=True
    )
    for ax, o in zip(axes, shown):
        im = _on_map(
            ax,
            sequential[o].mean_angle,
            grid,
            f"Order {o}: mean closure angle ({sequential[o].n_closures} closures)",
            cmap="magma",
            vmin=0,
            vmax=0.6,
        )
        fig.colorbar(im, ax=ax, shrink=0.8, label="rad")
    axes[-1].hist(
        [abs(t.median_abs_rad) for t in whole.used if np.isfinite(t.median_abs_rad)],
        bins=30,
        color="steelblue",
    )
    axes[-1].set_title("Whole-stack triplets: median |closure| each")
    axes[-1].set_xlabel("rad")
    return ReportFigure(
        fig,
        "closure",
        "Per-pixel mean closure angle (sequential closure) and the whole-stack triplet closures.",
    )


def closure_mask(
    cmask, grid, order: int, ref_lonlat: Optional[Tuple[float, float]] = None
) -> ReportFigure:
    """The mean closure angle behind the mask, and which cells are kept, unjudged or masked (star: reference)."""
    from matplotlib.colors import ListedColormap

    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5), constrained_layout=True)
    im = _on_map(
        a1,
        cmask.statistic_map,
        grid,
        f"Mean closure angle, order {order}",
        cmap="magma",
        vmin=0,
        vmax=2 * cmask.threshold_rad,
    )
    fig.colorbar(im, ax=a1, shrink=0.8, label="rad")
    state = np.where(~cmask.judged, 1, np.where(cmask.mask, 0, 2)).astype(float)
    state[np.isnan(cmask.statistic_map) & ~cmask.judged] = 1
    _on_map(
        a2,
        state,
        grid,
        f"Kept / unjudged / masked (threshold {cmask.threshold_rad:.2f} rad)",
        cmap=ListedColormap(["#d9d9d9", "#9ecae1", "#e8452c"]),
        vmin=0,
        vmax=2,
    )
    if ref_lonlat is not None:
        for ax in (a1, a2):
            ax.plot(*ref_lonlat, marker="*", color="yellow", mec="black", ms=16)
    return ReportFigure(
        fig,
        "closure_mask",
        "Mean closure angle and the closure mask: grey kept, blue unjudged, red "
        "masked. Star: reference.",
    )


# ---------------------------------------------------------------------------------------------------
def vertical_velocity(
    vertical: np.ndarray,
    grid,
    sites,
    ts,
    incidence,
    datum_mm_yr: float = 0.0,
    ref_lonlat: Optional[Tuple[float, float]] = None,
    ref_box=None,
    title: str = "Vertical velocity (from LOS)",
    period_label: str = "",
) -> ReportFigure:
    """
    The vertical velocity map with the numbered fastest sites, and each site's displacement history.

    Args:
        sites: :func:`pygeofetch.insar.results.fastest_sites` (needs ``row``, ``col``, ``vertical_mm_yr`` and, for
            the coverage note, ``sparse_patch`` and ``valid_cells_of_25``).
        ts, incidence, datum_mm_yr: for the histories (:func:`pygeofetch.insar.results.vertical_history`).
        ref_box: (west, south, east, north) of a reference area, drawn as a square.
        period_label: e.g. ``"2023"``, used in the history title.
    """
    import matplotlib.dates as mdates
    import matplotlib.patheffects as pe

    from pygeofetch.insar.results import vertical_history

    plt = _plt()
    lat0 = _lat0(grid.bbox)
    fig, (ax_map, ax_ts) = plt.subplots(
        1,
        2,
        figsize=(19, 7),
        gridspec_kw=dict(width_ratios=[1.25, 1]),
        constrained_layout=True,
    )
    lim = max(5.0, float(np.nanpercentile(np.abs(vertical), 99)))
    im = _on_map(ax_map, vertical, grid, title, cmap="RdBu", vmin=-lim, vmax=lim)
    ax_map.set_aspect(1 / np.cos(lat0))
    if ref_box is not None:
        ax_map.add_patch(
            plt.Rectangle(
                ref_box[:2],
                ref_box[2] - ref_box[0],
                ref_box[3] - ref_box[1],
                fill=False,
                ec="black",
                lw=1.8,
            )
        )
    if ref_lonlat is not None:
        ax_map.plot(
            *ref_lonlat,
            marker="*",
            color="yellow",
            mec="black",
            ms=16,
            ls="none",
            label="reference area" if ref_box is not None else "reference",
        )
    fig.colorbar(im, ax=ax_map, shrink=0.85, label="mm/yr (negative = subsidence)")

    colours = plt.cm.tab10.colors
    count_col = next(
        (c for c in sites.columns if c.startswith("valid_cells_of_")), None
    )
    for k, site in enumerate(sites.itertuples(index=False), 1):
        r, c = int(site.row), int(site.col)
        col = colours[(k - 1) % len(colours)]
        halo = [pe.withStroke(linewidth=3.5, foreground="white")]
        ax_map.plot(
            grid.lon[c],
            grid.lat[r],
            marker="o",
            ms=12,
            mfc="none",
            mec=col,
            mew=2.2,
            ls="none",
            path_effects=halo,
        )
        ax_map.annotate(
            str(k),
            (grid.lon[c], grid.lat[r]),
            xytext=(8, 8),
            textcoords="offset points",
            color=col,
            weight="bold",
            fontsize=12,
            path_effects=halo,
        )
        series = vertical_history(ts, r, c, incidence, datum_mm_yr)
        sparse = bool(getattr(site, "sparse_patch", False))
        ax_ts.plot(
            series.index, series, marker="o", ms=2.5, lw=0.6, color=col, alpha=0.35
        )
        ax_ts.plot(
            series.index,
            series.rolling(3, center=True, min_periods=1).median(),
            lw=2.2,
            color=col,
            label=f"{k}: {grid.lon[c]:.3f}, {grid.lat[r]:.3f} ({site.vertical_mm_yr:.1f} mm/yr, 5 x 5 mean)"
            + (
                f"; sparse: {getattr(site, count_col)} of {count_col.rsplit('_', 1)[-1]} cells"
                if sparse and count_col is not None
                else ""
            ),
        )
    ax_map.legend(loc="lower right")
    ax_ts.axhline(0, color="k", lw=0.6)
    ax_ts.set_ylabel("vertical displacement (mm)")
    ax_ts.xaxis.set_major_locator(mdates.MonthLocator())
    ax_ts.xaxis.set_major_formatter(
        mdates.ConciseDateFormatter(ax_ts.xaxis.get_major_locator())
    )
    ax_ts.set_title(
        (
            f"Displacement through {period_label} at the fastest-subsiding cells".replace(
                "through  ", ""
            )
            if period_label
            else "Displacement at the fastest-subsiding cells"
        ),
        fontsize=10,
    )
    if len(sites):
        ax_ts.legend(fontsize=8)
    else:
        ax_ts.text(
            0.5,
            0.5,
            "no cell subsides faster than 2 mm/yr",
            transform=ax_ts.transAxes,
            ha="center",
            va="center",
        )
    caption = (
        f"Vertical velocity{' in ' + period_label if period_label else ''} (LOS / cos incidence, assumes no "
        "horizontal motion), and the displacement history at the fastest-subsiding cells (numbered; separate "
        "sites, > 900 m apart)."
    )
    return ReportFigure(fig, "vertical_velocity", caption)


def ground_motion_map(
    vertical: np.ndarray,
    grid,
    sites=None,
    ref_lonlat: Optional[Tuple[float, float]] = None,
    ref_box=None,
    ref_value: Optional[float] = None,
    boundary=None,
    city: str = "",
    dates: Optional[Tuple[str, str, int]] = None,
    track: Optional[int] = None,
    cell_m: Optional[float] = None,
    datum: str = "median",
    reference_area_km: Optional[float] = None,
    classes=None,
    basemap_zoom: int = 12,
    period_label: str = "",
) -> ReportFigure:
    """
    A ground-motion map for decision makers: vertical velocity in classes on a street basemap, the fastest sites
    (grey with a cross when on a sparse patch), the reference, a legend with each class's share and a reading guide.

    Args:
        boundary: optional GeoDataFrame of the city boundary (dashed line).
        dates: (first date, last date, number of images) for the reading guide.
        ref_value: the map's value at the reference (shown next to the star).
        classes: (lower, upper, colour, label) classes; default :data:`pygeofetch.insar.results.MOTION_CLASSES`.

    Needs contextily for the basemap (``pip install "pygeofetch[viz]"``). ``info`` has the class shares and the
    map's robust scatter.
    """
    import contextily as cx
    import matplotlib.patheffects as pe
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import FancyArrow, Patch
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, calculate_default_transform, reproject
    from xyzservices import TileProvider

    from pygeofetch.insar.results import MOTION_CLASSES, classify_motion, robust_scatter

    plt = _plt()
    classes = classes or MOTION_CLASSES
    aoi = grid.bbox
    lat0 = _lat0(aoi)
    gray_labels = TileProvider(
        name="Esri.WorldGrayReference",
        attribution="Esri",
        url="https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
    )

    # 1. the velocity grid in Web Mercator (the basemap's projection); nearest cell, so no values are invented
    src_transform = from_origin(aoi[0], aoi[3], grid.dlon, grid.dlat)
    dst_transform, dst_w, dst_h = calculate_default_transform(
        "EPSG:4326", "EPSG:3857", grid.nx, grid.ny, *aoi
    )
    v_merc = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
    reproject(
        np.asarray(vertical, dtype=np.float32),
        v_merc,
        src_transform=src_transform,
        src_crs="EPSG:4326",
        dst_transform=dst_transform,
        dst_crs="EPSG:3857",
        resampling=Resampling.nearest,
        src_nodata=np.nan,
        dst_nodata=np.nan,
    )
    x0, y1 = dst_transform * (0, 0)
    x1, y0 = dst_transform * (dst_w, dst_h)

    # 2. classes
    bounds = [-1e9] + [c[1] for c in classes[:-1]] + [1e9]
    cmap = ListedColormap([c[2] for c in classes])
    norm = BoundaryNorm(bounds, cmap.N)
    share = classify_motion(vertical, classes)
    sigma = robust_scatter(vertical)

    # 3. the map on the left, the legend and reading guide on the right
    fig, (ax, side) = plt.subplots(
        1, 2, figsize=(19, 11), gridspec_kw=dict(width_ratios=[3.3, 1], wspace=0.03)
    )
    side.axis("off")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    cx.add_basemap(
        ax,
        crs="EPSG:3857",
        source=cx.providers.Esri.WorldGrayCanvas,
        attribution=False,
        zoom=basemap_zoom,
    )
    stable_merc = np.abs(v_merc) <= 2  # stable: faint, so the streets stay readable
    ax.imshow(
        np.ma.masked_where(~stable_merc, v_merc),
        extent=(x0, x1, y0, y1),
        cmap=cmap,
        norm=norm,
        alpha=0.35,
        interpolation="nearest",
        zorder=2,
    )
    ax.imshow(
        np.ma.masked_where(stable_merc | ~np.isfinite(v_merc), v_merc),
        extent=(x0, x1, y0, y1),
        cmap=cmap,
        norm=norm,
        alpha=0.9,
        interpolation="nearest",
        zorder=2,
    )
    cx.add_basemap(
        ax,
        crs="EPSG:3857",
        source=gray_labels,
        attribution=False,
        zoom=basemap_zoom,
        zorder=3,
    )
    if boundary is not None:
        boundary.to_crs(3857).boundary.plot(
            ax=ax, color="#333333", lw=1.2, ls="--", zorder=4
        )

    halo = [pe.withStroke(linewidth=3, foreground="white")]

    def to_merc(lon, lat):
        return (
            np.radians(lon) * 6378137.0,
            np.log(np.tan(np.pi / 4 + np.radians(lat) / 2)) * 6378137.0,
        )

    if ref_lonlat is not None:
        rx, ry = to_merc(*ref_lonlat)
        ax.plot(rx, ry, marker="*", color="yellow", mec="black", ms=18, zorder=6)
        if ref_box is not None:
            bx0, by0 = to_merc(ref_box[0], ref_box[1])
            bx1, by1 = to_merc(ref_box[2], ref_box[3])
            ax.add_patch(
                plt.Rectangle(
                    (bx0, by0),
                    bx1 - bx0,
                    by1 - by0,
                    fill=False,
                    ec="black",
                    lw=1.8,
                    zorder=6,
                )
            )
        if ref_value is not None:
            ax.annotate(
                f"{'reference area' if ref_box is not None else 'reference point'} ({ref_value:+.1f} mm/yr)",
                (rx, ry),
                xytext=(10, -14),
                textcoords="offset points",
                fontsize=9,
                path_effects=halo,
                zorder=6,
            )
    if sites is not None:
        count_col = next(
            (c for c in sites.columns if c.startswith("valid_cells_of_")), None
        )
        for k, s in enumerate(sites.itertuples(index=False), 1):
            hx, hy = to_merc(s.lon, s.lat)
            right_side = hx > x0 + 0.75 * (
                x1 - x0
            )  # labels near the right edge go to the left
            flagged = bool(getattr(s, "sparse_patch", False))
            ax.plot(
                hx,
                hy,
                marker="o",
                ms=16,
                mfc="none",
                mec="#777777" if flagged else "black",
                mew=2,
                ls="none",
                zorder=6,
                path_effects=halo,
            )
            if flagged:
                ax.plot(
                    hx,
                    hy,
                    marker="x",
                    ms=9,
                    color="#777777",
                    mew=2,
                    ls="none",
                    zorder=6,
                )
            ax.annotate(
                f"{k}  {s.vertical_mm_yr:+.1f} mm/yr"
                + (
                    f"  (sparse: {getattr(s, count_col)} of {count_col.rsplit('_', 1)[-1]} cells)"
                    if flagged and count_col is not None
                    else ""
                ),
                (hx, hy),
                xytext=(-12 if right_side else 12, 8),
                textcoords="offset points",
                ha="right" if right_side else "left",
                fontsize=11,
                weight="bold",
                path_effects=halo,
                zorder=6,
            )

    # scale bar (Web Mercator stretches distances by 1/cos(latitude)) and north arrow
    k_merc = 1 / np.cos(lat0)
    bar_m = 5000
    bx, by = x0 + 0.04 * (x1 - x0), y0 + 0.05 * (y1 - y0)
    ax.plot(
        [bx, bx + bar_m * k_merc],
        [by, by],
        color="black",
        lw=5,
        solid_capstyle="butt",
        zorder=7,
    )
    ax.plot(
        [bx, bx + bar_m * k_merc / 2],
        [by, by],
        color="white",
        lw=3,
        solid_capstyle="butt",
        zorder=8,
    )
    ax.text(
        bx + bar_m * k_merc / 2,
        by + 0.015 * (y1 - y0),
        f"{bar_m // 1000} km",
        ha="center",
        fontsize=10,
        weight="bold",
        path_effects=halo,
        zorder=8,
    )
    ax.add_patch(
        FancyArrow(
            x1 - 0.05 * (x1 - x0),
            y1 - 0.13 * (y1 - y0),
            0,
            0.06 * (y1 - y0),
            width=0.006 * (x1 - x0),
            head_width=0.02 * (x1 - x0),
            head_length=0.025 * (y1 - y0),
            color="black",
            zorder=7,
        )
    )
    ax.text(
        x1 - 0.05 * (x1 - x0),
        y1 - 0.16 * (y1 - y0),
        "N",
        ha="center",
        fontsize=14,
        weight="bold",
        zorder=7,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")

    handles = [
        Patch(
            facecolor=c[2], edgecolor="#999999", label=f"{c[3]}  ({share[c[3]]:.0f}%)"
        )
        for c in classes
    ]
    handles += [
        Patch(
            facecolor="none",
            edgecolor="#999999",
            label="No colour: no reliable measurement\n(water, fields, forest, masked)",
        )
    ]
    if boundary is not None:
        handles += [
            plt.Line2D([], [], color="#333333", ls="--", label=f"{city} city boundary")
        ]
    if ref_lonlat is not None:
        handles += [
            plt.Line2D(
                [],
                [],
                marker="*",
                color="yellow",
                mec="black",
                ms=14,
                ls="none",
                label=(
                    f"Reference area ({reference_area_km:g} km square of stable ground)"
                    if ref_box is not None
                    else "Reference point"
                ),
            )
        ]
    handles += [
        plt.Line2D(
            [],
            [],
            marker="o",
            mfc="none",
            mec="black",
            mew=2,
            ms=12,
            ls="none",
            label="Fastest-subsiding site (candidate)",
        ),
        plt.Line2D(
            [],
            [],
            marker="X",
            mfc="#777777",
            mec="#777777",
            ms=11,
            ls="none",
            label="Suspect: few cells with a value around it\n(sparse patch, weak radar signal)",
        ),
    ]
    leg = side.legend(
        handles=handles,
        title=f"Vertical ground motion in {period_label}\n(share of measured area)".replace(
            " in \n", "\n"
        ),
        loc="upper left",
        bbox_to_anchor=(0, 1),
        fontsize=10,
        title_fontsize=11,
        frameon=False,
        alignment="left",
        handlelength=2.2,
        handleheight=1.4,
        labelspacing=0.7,
    )
    leg.get_title().set_weight("bold")
    points = []
    if dates is not None:
        points.append(
            f"Average vertical motion from {dates[0]} to {dates[1]} ({dates[2]} Sentinel-1 images"
            + (f", track {track} ascending)" if track is not None else ")")
            + (f", on {cell_m} m cells." if cell_m else ".")
        )
    points += [
        (
            "Values are relative to the median of the measured area, taken as stable ground."
            if datum == "median"
            else "Values are relative to the reference point (★), assumed stable."
        ),
        "Vertical is derived from one viewing direction, assuming no horizontal motion.",
        f"Typical scatter of the map: ±{sigma:.1f} mm/yr; only areas beyond ±2 mm/yr are coloured as moving.",
        "Numbered circles: the fastest-subsiding candidates. Grey with a cross: suspect, it rests on few "
        "cells (sparse patch). Each is checked against EGMS (section 12); confirm with levelling or GNSS before acting.",
    ]
    side.text(
        0,
        0.50,
        "How to read this map",
        transform=side.transAxes,
        fontsize=11,
        weight="bold",
        va="top",
    )
    side.text(
        0,
        0.465,
        "\n".join(
            textwrap.fill(p, 42, initial_indent="• ", subsequent_indent="   ")
            for p in points
        ),
        transform=side.transAxes,
        fontsize=9.5,
        va="top",
        linespacing=1.45,
    )
    side.text(
        0,
        0.0,
        textwrap.fill(
            f"Contains modified Copernicus Sentinel data ({period_label or 'see dates'}), processed with "
            "pygeofetch. Basemap: Esri, HERE, Garmin, © OpenStreetMap contributors.",
            52,
        ),
        transform=side.transAxes,
        fontsize=8,
        color="#555555",
        va="bottom",
    )
    ax.set_title(
        f"{city}: where the ground moved in {period_label} (Sentinel-1 InSAR)".replace(
            " in  ", " "
        ),
        fontsize=17,
        weight="bold",
        loc="left",
        pad=12,
    )
    caption = (
        f"Ground-motion map of {city} for {period_label}: vertical velocity in classes on a street basemap, "
        "with the fastest-subsiding sites, the reference area and how to read it."
    )
    return ReportFigure(
        fig,
        "ground_motion_map",
        caption,
        {
            "class_shares_pct": {k: round(v, 1) for k, v in share.items()},
            "robust_scatter_mm_yr": round(sigma, 2),
        },
    )


def egms_comparison(
    comparison,
    grid,
    name: str,
    tag: str,
    ref_lonlat: Optional[Tuple[float, float]] = None,
    ref_is_area: bool = False,
    study_label: str = "This study",
) -> ReportFigure:
    """
    Where and how much a map differs from EGMS: the difference map, the cell-by-cell plot and the differences.

    Args:
        comparison: :func:`pygeofetch.insar.egms.compare_to_egms` result (with metrics).
        name: figure name, e.g. ``"egms_comparison_asc_los"``; tag: e.g. ``"ascending LOS (L2b)"``.
        study_label: how the caption names the study, e.g. ``"This study (2023)"``.
    """
    plt = _plt()
    df = comparison.cells
    m = comparison.metrics
    lat0 = _lat0(grid.bbox)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), constrained_layout=True)
    diff_grid = np.full(grid.shape, np.nan)
    diff_grid[df.row.values, df.col.values] = df.diff_aligned.values
    im = _on_map(
        axes[0],
        diff_grid,
        grid,
        f"A. This study − EGMS, {tag}",
        cmap="RdBu_r",
        vmin=-15,
        vmax=15,
    )
    axes[0].set_aspect(1 / np.cos(lat0))
    if ref_lonlat is not None:
        axes[0].plot(
            *ref_lonlat,
            marker="*",
            color="gold",
            mec="black",
            ms=14,
            ls="none",
            label="reference area" if ref_is_area else "reference",
        )
        axes[0].legend(loc="lower right")
    fig.colorbar(im, ax=axes[0], shrink=0.85, label="mm/yr")

    core = df.sbas_aligned.between(-40, 40) & df.egms_vel.between(-40, 40)
    hb = axes[1].hexbin(
        df.egms_vel[core],
        df.sbas_aligned[core],
        gridsize=45,
        cmap="viridis",
        mincnt=1,
        bins="log",
    )
    axes[1].plot([-40, 40], [-40, 40], "r--", lw=1.2, label="1:1")
    axes[1].set(
        xlabel="EGMS (mm/yr)",
        ylabel="this study, offset removed (mm/yr)",
        title=f"B. Cell by cell: {m['matched_cells']} cells (on the line = same value)",
    )
    axes[1].legend(loc="upper left")
    fig.colorbar(hb, ax=axes[1], label="cells (log)")

    axes[2].hist(
        df.diff_aligned.clip(-30, 30), bins=60, color="#4C72B0", edgecolor="white"
    )
    for x, ls in ((0, "--"), (-5, ":"), (5, ":")):
        axes[2].axvline(x, color="black" if x == 0 else "gray", lw=1, ls=ls)
    axes[2].set(
        xlabel="this study − EGMS (mm/yr, clipped to ±30)",
        ylabel="60 m cells",
        title=f"C. Differences: NMAD {m['nmad_mm_yr']:.1f} mm/yr, {m['within_5mm_yr_pct']:.0f}% within ±5",
    )
    caption = (
        f"{study_label} against EGMS {tag}, after removing one constant offset ({m['datum_offset_mm_yr']:+.1f} mm/yr). "
        f"EGMS velocity over: {comparison.period}."
    )
    return ReportFigure(fig, name, caption)
