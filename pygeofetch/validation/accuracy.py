"""
Accuracy assessment of a classified map against a reference (AUDIT.md P4.2).

Two routes:

* **Wall-to-wall** (:func:`assess`): the reference covers the area (a
  rasterised flood outline, an optical water mask). The confusion matrix is
  in true ground area (km²), so pixels of a geographic grid weigh what they
  cover; pixel counts are reported too.
* **Sample-based** (:func:`stratified_sample`, :func:`area_estimate`): a
  stratified random sample of the map is labelled by an interpreter, and
  area and accuracy are estimated with confidence intervals following
  Olofsson et al. (2014), *Good practices for estimating area and assessing
  accuracy of land change*, RSE 148:42-57. Map pixel counts are biased area
  estimates; the sample-based estimate is not.

Matrix convention (Olofsson): rows are **map** classes, columns are
**reference** classes. User's accuracy (precision) is the row ratio,
producer's accuracy (recall) the column ratio.

No data (255 by default, NaN, and values that no class claims) in either
map is left out and counted.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)

NODATA = 255


# ── metrics from a matrix ────────────────────────────────────────────────


def metrics(cm, labels: Sequence) -> dict:
    """
    Accuracy measures of a confusion matrix (rows map, columns reference;
    counts or areas).

    Returns overall accuracy, Cohen's kappa, and per class: user's and
    producer's accuracy, F1, IoU (critical success index for one class),
    commission and omission error, and the bias (map / reference total).
    """
    cm = np.asarray(cm, float)
    n = cm.sum()
    if n <= 0:
        raise ValueError(
            "the confusion matrix is empty: no pixel is valid in both maps"
        )
    diag, rows, cols = np.diag(cm), cm.sum(1), cm.sum(0)
    oa = diag.sum() / n
    pe = (rows * cols).sum() / n**2
    kappa = (oa - pe) / (1 - pe) if pe < 1 else float("nan")

    def ratio(a, b):
        return float(a / b) if b > 0 else float("nan")

    per = {}
    for i, lab in enumerate(labels):
        ua, pa = ratio(diag[i], rows[i]), ratio(diag[i], cols[i])
        per[str(lab)] = {
            "users_accuracy": ua,
            "producers_accuracy": pa,
            "precision": ua,
            "recall": pa,
            "f1": ratio(2 * diag[i], rows[i] + cols[i]),
            "iou": ratio(diag[i], rows[i] + cols[i] - diag[i]),
            "commission_error": 1 - ua if ua == ua else ua,
            "omission_error": 1 - pa if pa == pa else pa,
            "bias": ratio(rows[i], cols[i]),
            "map_total": float(rows[i]),
            "reference_total": float(cols[i]),
        }
    out = {"overall_accuracy": float(oa), "kappa": float(kappa), "classes": per}
    if len(labels) == 2:  # Matthews correlation for the binary case
        tp, fp, fn, tn = cm[1, 1], cm[1, 0], cm[0, 1], cm[0, 0]
        d = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        out["mcc"] = float((tp * tn - fp * fn) / d) if d > 0 else float("nan")
    return out


# ── wall-to-wall ─────────────────────────────────────────────────────────


def _labels_of(arr, classes, nodata):
    """Integer label index per pixel (-1 = excluded) and the label names."""
    valid = np.isfinite(arr)
    if nodata is not None:
        valid &= arr != nodata
    if classes is None:
        vals = np.unique(arr[valid]).astype(int)
        classes = {str(v): [int(v)] for v in vals}
    names = list(classes)
    idx = np.full(arr.shape, -1, np.int64)
    for k, name in enumerate(names):
        vs = classes[name]
        vs = [vs] if np.isscalar(vs) else list(vs)
        idx[valid & np.isin(arr, vs)] = k
    return idx, names


def assess(
    prediction,
    reference,
    *,
    prediction_classes: Optional[dict] = None,
    reference_classes: Optional[dict] = None,
    exclude=None,
    nodata=NODATA,
    output=None,
    agreement_output=None,
    positive: Optional[str] = None,
):
    """
    Compare ``prediction`` with ``reference`` (put on the prediction grid,
    nearest neighbour).

    Args:
        prediction_classes, reference_classes: ``{name: [values]}``, the same
            names in both, e.g. flood classes against a binary reference::

                prediction_classes={"dry": [0, 3], "water": [1, 2]}
                reference_classes={"dry": [0], "water": [1]}

            Default: every value present is its own class (then both maps
            must use the same values).
        exclude:  Raster whose non-zero pixels are left out (e.g. permanent
                  water when scoring only new flooding).
        output:   Write the report as JSON.
        agreement_output, positive: Write a map of where the two agree for
                  class ``positive`` (default: the second of two classes):
                  1 both, 2 map only (commission), 3 reference only
                  (omission), 0 neither, 255 not compared.

    Returns a ProcessingResult whose metadata holds the matrix (km² and
    pixels), the measures (:func:`metrics`, area-weighted) and the counts
    of excluded pixels.
    """
    import rasterio

    from pygeofetch.processing import provenance as _provenance
    from pygeofetch.processing.base import ProcessingResult
    from pygeofetch.processing.cleanup import ground_areas
    from pygeofetch.processing.grid import grid_of, read_on_grid

    prediction = Path(prediction)
    grid = grid_of(prediction)
    with rasterio.open(prediction) as s:
        pred = s.read(1).astype(np.float64)
        if s.nodata is not None and s.nodata != nodata and np.isfinite(s.nodata):
            pred[pred == s.nodata] = np.nan
    ref, info = read_on_grid(Path(reference), grid, input_scale="categorical")
    p_idx, p_names = _labels_of(pred, prediction_classes, nodata)
    r_idx, r_names = _labels_of(ref, reference_classes, nodata)
    if prediction_classes is None and reference_classes is None:
        names = sorted(set(p_names) | set(r_names), key=lambda v: float(v))
        p_idx, p_names = _labels_of(pred, {n: [int(n)] for n in names}, nodata)
        r_idx, r_names = _labels_of(ref, {n: [int(n)] for n in names}, nodata)
    if p_names != r_names:
        raise ValueError(f"class names differ: map {p_names}, reference {r_names}")
    use = (p_idx >= 0) & (r_idx >= 0)
    excluded = 0
    if exclude is not None:
        ex, _ = read_on_grid(Path(exclude), grid, input_scale="categorical")
        ex_bad = np.isfinite(ex) & (ex != 0)
        excluded = int((use & ex_bad).sum())
        use &= ~ex_bad
    k = len(p_names)
    area = (
        ground_areas(grid.transform, grid.crs, grid.shape) / 1e6 if grid.crs else None
    )
    flat = p_idx[use] * k + r_idx[use]
    cm_px = np.bincount(flat, minlength=k * k).reshape(k, k)
    cm_km2 = (
        np.bincount(flat, weights=area[use], minlength=k * k).reshape(k, k)
        if area is not None
        else cm_px.astype(float)
    )
    m = metrics(cm_km2, p_names)
    agree_path = None
    if agreement_output is not None:
        import rasterio as _rio

        if positive is None:
            if k != 2:
                raise ValueError(
                    "agreement_output needs positive= with more than two classes"
                )
            positive = p_names[1]
        if positive not in p_names:
            raise ValueError(f"positive {positive!r} is not one of {p_names}")
        pi = p_names.index(positive)
        mp, rp = p_idx == pi, r_idx == pi
        ag = np.full(grid.shape, NODATA, np.uint8)
        ag[use] = 0
        ag[use & mp & rp] = 1
        ag[use & mp & ~rp] = 2
        ag[use & ~mp & rp] = 3
        agree_path = Path(agreement_output)
        agree_path.parent.mkdir(parents=True, exist_ok=True)
        with _rio.open(
            agree_path,
            "w",
            driver="GTiff",
            height=grid.shape[0],
            width=grid.shape[1],
            count=1,
            dtype="uint8",
            crs=grid.crs,
            transform=grid.transform,
            nodata=NODATA,
            compress="deflate",
        ) as dst:
            dst.write(ag, 1)
            dst.update_tags(
                CLASSES="0 neither, 1 both, 2 map only, 3 reference only, "
                "255 not compared",
                POSITIVE=positive,
            )
    meta = {
        "labels": p_names,
        "matrix_km2": cm_km2.tolist(),
        "matrix_pixels": cm_px.tolist(),
        "convention": "rows map, columns reference",
        **m,
        "pixels_compared": int(use.sum()),
        "pixels_no_data_map": int(((p_idx < 0) & np.isfinite(ref)).sum()),
        "pixels_no_data_reference": int(((r_idx < 0) & (p_idx >= 0)).sum()),
        "pixels_excluded": excluded,
        "reference_alignment": "resampled" if info.get("resampled") else "same grid",
        "agreement_output": str(agree_path) if agree_path else None,
    }
    if output is not None:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(meta, indent=2))
    logger.info(
        "Accuracy: OA %.4f, kappa %.4f over %d pixels",
        m["overall_accuracy"],
        m["kappa"],
        meta["pixels_compared"],
    )
    return _provenance.record(
        ProcessingResult(
            success=True,
            operation="accuracy",
            input_path=prediction,
            output_path=Path(output) if output else None,
            metadata=meta,
        ),
        "validation.accuracy",
        parameters={
            "prediction_classes": prediction_classes,
            "reference_classes": reference_classes,
            "nodata": nodata,
        },
        inputs=[
            (r, Path(p))
            for r, p in (
                ("prediction", prediction),
                ("reference", reference),
                ("exclude", exclude),
            )
            if p is not None
        ],
    )


# ── sample-based (Olofsson et al. 2014) ──────────────────────────────────


def stratified_sample(
    classified,
    n_per_class,
    *,
    classes: Optional[Sequence] = None,
    seed: int = 0,
    nodata=NODATA,
    output=None,
):
    """
    Stratified random sample of map pixels for interpretation.

    Args:
        n_per_class: int, or ``{class value: n}``. Olofsson et al. suggest
                     at least 50-100 per class, more for rare classes.
        classes:     Map values to sample (default: all valid values).
        output:      Write the points (GeoJSON when ``.geojson``/``.gpkg``,
                     else CSV) with an empty ``reference`` column to fill in.

    Returns a list of dicts: ``row, col, x, y, map_class``, plus the map
    area of each stratum (km²) in ``sample.strata`` when written as JSON.
    """
    import rasterio

    from pygeofetch.processing.cleanup import ground_areas

    with rasterio.open(classified) as s:
        arr, tr, crs = s.read(1), s.transform, s.crs
    valid = arr != nodata
    vals = classes if classes is not None else np.unique(arr[valid]).tolist()
    area = ground_areas(tr, crs, arr.shape) / 1e6
    rng = np.random.default_rng(seed)
    points, strata = [], {}
    for v in vals:
        n = n_per_class[v] if isinstance(n_per_class, dict) else int(n_per_class)
        rr, cc = np.nonzero(arr == v)
        strata[int(v)] = {
            "area_km2": float(area[rr, cc].sum()),
            "pixels": int(rr.size),
            "n": int(min(n, rr.size)),
        }
        if rr.size == 0:
            continue
        pick = rng.choice(rr.size, size=min(n, rr.size), replace=False)
        for i in pick:
            x, y = tr * (cc[i] + 0.5, rr[i] + 0.5)
            points.append(
                {
                    "row": int(rr[i]),
                    "col": int(cc[i]),
                    "x": float(x),
                    "y": float(y),
                    "map_class": int(v),
                    "reference": None,
                }
            )
    if output is not None:
        out = Path(output)
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() in (".geojson", ".gpkg", ".shp"):
            import geopandas as gpd
            from shapely.geometry import Point

            gpd.GeoDataFrame(
                points, geometry=[Point(p["x"], p["y"]) for p in points], crs=crs
            ).to_file(out)
        elif out.suffix.lower() == ".json":
            out.write_text(json.dumps({"strata": strata, "points": points}, indent=2))
        else:
            import csv

            with open(out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(points[0]) if points else ["row"])
                w.writeheader()
                w.writerows(points)
    return points, strata


def area_estimate(
    counts, map_areas, labels: Optional[Sequence] = None, z: float = 1.96
):
    """
    Stratified estimators of area and accuracy (Olofsson et al. 2014, eqs.
    2-10) from sample counts.

    Args:
        counts:    n_ij, rows map class (stratum) i, columns reference class
                   j; the same classes in the same order.
        map_areas: Mapped area of each class (any unit; results are in it).
        z:         1.96 for 95 % confidence intervals.

    Returns per class: the estimated area with ± CI, user's and producer's
    accuracy with ± CI; and overall accuracy ± CI.
    """
    n = np.asarray(counts, float)
    a = np.asarray(map_areas, float)
    k = n.shape[0]
    if n.shape != (k, k) or a.shape != (k,):
        raise ValueError("counts must be k×k and map_areas length k")
    ni = n.sum(1)
    if (ni < 2).any():
        raise ValueError("every stratum needs at least 2 sample units")
    total = a.sum()
    W = a / total
    p = W[:, None] * n / ni[:, None]  # estimated area proportions p_ij
    pj = p.sum(0)
    labels = [str(v) for v in (labels or range(k))]
    nij = n / ni[:, None]
    se_pj = np.sqrt((W[:, None] ** 2 * nij * (1 - nij) / (ni[:, None] - 1)).sum(0))
    ua = np.diag(p) / p.sum(1)
    pa = np.divide(np.diag(p), pj, out=np.full(k, np.nan), where=pj > 0)
    oa = np.trace(p)
    se_oa = np.sqrt((W**2 * ua * (1 - ua) / (ni - 1)).sum())
    out = {}
    for j in range(k):
        # producer's accuracy variance, eq. 7
        Nj = (a / ni * n[:, j]).sum()  # estimated reference total of class j (area)
        Ni = a
        term1 = Ni[j] ** 2 * (1 - pa[j]) ** 2 * ua[j] * (1 - ua[j]) / (ni[j] - 1)
        others = [i for i in range(k) if i != j]
        term2 = pa[j] ** 2 * sum(
            Ni[i] ** 2 * nij[i, j] * (1 - nij[i, j]) / (ni[i] - 1) for i in others
        )
        var_pa = (term1 + term2) / Nj**2 if Nj > 0 else np.nan
        se_ua = np.sqrt(ua[j] * (1 - ua[j]) / (ni[j] - 1))
        out[labels[j]] = {
            "area": float(pj[j] * total),
            "area_ci": float(z * se_pj[j] * total),
            "map_area": float(a[j]),
            "users_accuracy": float(ua[j]),
            "users_accuracy_ci": float(z * se_ua),
            "producers_accuracy": float(pa[j]),
            "producers_accuracy_ci": float(z * np.sqrt(var_pa)),
        }
    return {
        "overall_accuracy": float(oa),
        "overall_accuracy_ci": float(z * se_oa),
        "classes": out,
        "proportions": p.tolist(),
    }
