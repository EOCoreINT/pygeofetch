"""
SLCExtractor — extract usable VV/VH measurement GeoTIFFs from downloaded
Sentinel-1 SLC .SAFE archives.

Sentinel-1 SLC products are delivered as a .SAFE folder (inside a .zip)
containing 6 separate measurement TIFFs — one per sub-swath (IW1/IW2/IW3)
per polarisation (VV/VH). InterferogramGenerator needs a single flat
complex GeoTIFF per scene, so this module:

  1. Lists the measurement TIFFs inside the downloaded zip for a given
     polarisation.
  2. Reads each sub-swath's embedded Ground Control Points (GCPs) via
     rasterio — Sentinel-1 SLC TIFFs carry these directly, so no
     annotation XML parsing is needed for a coverage check.
  3. Picks the sub-swath whose GCP-derived footprint actually overlaps
     the requested AOI.
  4. Extracts just that one TIFF to disk as a flat, directly-usable file.

Takes DownloadResult objects directly (from client.download()) rather than
re-deriving file paths from scene metadata — DownloadResult.output_path
already holds the exact path the provider wrote to, which avoids an entire
class of filename/subfolder-mismatch bugs.
"""

from __future__ import annotations

import logging
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from pygeofetch.models.download_task import DownloadResult
    from pygeofetch.models.search_query import BoundingBox

logger = logging.getLogger("pygeofetch.insar.extraction")


class SLCExtractor:
    """
    Extract usable measurement GeoTIFFs from downloaded Sentinel-1 SLC archives.

    Example::

        from pygeofetch import PyGeoFetch
        from pygeofetch.insar import SLCExtractor

        client = PyGeoFetch()
        results = client.download([ref_scene, sec_scene], destination=out_dir)

        extractor = SLCExtractor(polarisation="VV")
        ref_tif, sec_tif = extractor.extract_pair(
            results[0], results[1], aoi=aoi_bbox, output_dir=out_dir,
        )

        # ref_tif / sec_tif are now flat GeoTIFFs ready for
        # InterferogramGenerator.process_pair(ref_tif, sec_tif, ...)
    """

    def __init__(self, polarisation: str = "VV") -> None:
        self._pol = polarisation.lower()

    # ── public API ────────────────────────────────────────────────────────────

    def extract_pair(
        self,
        reference: Union["DownloadResult", str, Path],
        secondary: Union["DownloadResult", str, Path],
        aoi: "BoundingBox",
        output_dir: Union[str, Path],
    ) -> Tuple[Optional[Path], Optional[Path]]:
        """
        Extract the AOI-matching sub-swath from both a reference and
        secondary SLC download in one call.

        Args:
            reference: DownloadResult from client.download() (preferred —
                       uses its .output_path directly, no guessing), or a
                       direct path to the downloaded .SAFE.zip.
            secondary: Same, for the secondary scene.
            aoi:       BoundingBox to match against sub-swath footprints.
            output_dir: Where to write the extracted flat GeoTIFFs.

        Returns:
            (reference_tif, secondary_tif) — either may be None if
            extraction failed for that scene (see logged warnings for why).
        """
        ref_zip = self._resolve_path(reference)
        sec_zip = self._resolve_path(secondary)

        if ref_zip is None or sec_zip is None:
            missing = "reference" if ref_zip is None else "secondary"
            logger.error(
                "Could not resolve a usable file path for the %s scene — "
                "check that its download completed successfully.",
                missing,
            )
            return None, None

        logger.info("Reference archive: %s", ref_zip.name)
        ref_tif = self.extract_scene(ref_zip, aoi, output_dir, label="reference")

        logger.info("Secondary archive: %s", sec_zip.name)
        sec_tif = self.extract_scene(sec_zip, aoi, output_dir, label="secondary")

        return ref_tif, sec_tif

    def extract_scene(
        self,
        zip_path: Union[str, Path],
        aoi: "BoundingBox",
        output_dir: Union[str, Path],
        label: str = "",
        resume: bool = False,
        preferred_swath: Optional[str] = None,
        azimuth_margin_px: float = 1000.0,  # NEW
        extract_full_swath: bool = False,
    ) -> Optional[Path]:
        """
        Find the sub-swath covering the AOI in one SLC archive and extract it.

        Args:
            zip_path:   Path to the downloaded .SAFE.zip.
            aoi:        BoundingBox to match against sub-swath footprints.
            output_dir: Where to write the extracted flat GeoTIFF.
            label:      Used to build the output filename
                       (f"{label}_{polarisation}.tif").
            resume:     If True and the expected output file already exists
                       AND opens as a genuine, valid raster, skip extraction
                       entirely and return that existing path. A corrupted
                       or partially-written file at that path always
                       triggers a fresh extraction regardless of this flag
                       — resume never means "tolerate a broken file", the
                       same contract already established and tested for
                       AdaptiveDownloader's own resume parameter. Default
                       False preserves the original always-extract
                       behaviour for existing callers.
            preferred_swath: Real, confirmed fix, added directly in
                       response to a real, observed pipeline failure: by
                       default (None), this method independently
                       re-searches EVERY call's own sub-swath footprints
                       for whichever one overlaps the AOI -- with no
                       awareness of which sub-swath any other date in the
                       same real stack chose. Confirmed directly against
                       this project's own Amatrice dataset: three
                       real scenes acquired within an 8-minute window of
                       each other, same real AOI, still resolved to two
                       different sub-swaths (IW1 for two dates, IW3 for
                       the third) purely from small, real orbit-to-orbit
                       variation placing the AOI right at a sub-swath
                       boundary -- and that mismatch was later confirmed,
                       directly in this project's own real coregistration
                       and ESD logs, to be a real, independent, direct
                       cause of degraded results for any pair involving
                       the odd-one-out date.
                       ESA's own SNAP-StaMPS reference workflow avoids
                       this by construction (Foumelis et al. 2018,
                       IGARSS): "the selected TOPS master scene is first
                       split by defining sub-swath... covering entirely
                       the AOI. Then, the rest of the dataset (slave
                       images) must also be split based only on the
                       defined single sub-swath" -- the sub-swath is
                       chosen ONCE, from the reference/master scene, and
                       every other date in the stack is explicitly forced
                       onto that same choice, not independently
                       re-decided per date.
                       Pass the real, matched sub-swath label from an
                       already-extracted reference scene (e.g. via
                       list_subswaths() or the matched_swath tag this
                       method itself writes) to reproduce that same,
                       deliberate behaviour here: if the named sub-swath
                       genuinely exists in this archive, it is used
                       directly, without the automatic per-date overlap
                       search running at all. If it does not exist in
                       this specific archive, falls back to the normal,
                       automatic search with a real, explicit warning --
                       never a silent substitution.

        Returns:
            Path to the extracted GeoTIFF, or None if no sub-swath in this
            archive overlaps the AOI (check logs for per-sub-swath
            footprints when this happens).
        """
        zip_path = Path(zip_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if resume:
            expected_path = (
                output_dir / f"{label}_{self._pol}.tif"
                if label
                else output_dir / f"{zip_path.stem}_{self._pol}.tif"
            )
            if expected_path.exists():
                try:
                    import rasterio

                    with rasterio.open(expected_path) as src:
                        if src.width > 0 and src.height > 0:
                            logger.info(
                                "Resume: %s already extracted and valid (%dx%d) — skipping",
                                expected_path.name,
                                src.width,
                                src.height,
                            )
                            return expected_path
                except Exception as exc:
                    logger.warning(
                        "Resume: %s exists but failed to open (%s) — re-extracting",
                        expected_path.name,
                        exc,
                    )

        if not zip_path.exists():
            logger.error("Archive not found: %s", zip_path)
            return None

        aoi_tuple = (aoi.min_lon, aoi.min_lat, aoi.max_lon, aoi.max_lat)
        members = self._find_subswaths(zip_path)

        if not members:
            logger.warning(
                "No %s measurement TIFFs found inside %s. This archive may "
                "not be a standard Sentinel-1 SLC .SAFE.zip, or the "
                "polarisation requested (%s) is not present.",
                self._pol.upper(),
                zip_path.name,
                self._pol.upper(),
            )
            return None

        logger.info(
            "Found %d %s sub-swath(s) in %s",
            len(members),
            self._pol.upper(),
            zip_path.name,
        )

        matched_member = None

        if preferred_swath is not None:
            for member in members:
                if self._swath_label(member).lower() == preferred_swath.lower():
                    matched_member = member
                    break
            if matched_member is not None:
                logger.info(
                    "Using preferred sub-swath %s (matching the real "
                    "sub-swath already chosen for another date in this "
                    "stack) — skipping the automatic per-date overlap "
                    "search.",
                    preferred_swath,
                )
            else:
                logger.warning(
                    "Preferred sub-swath %s not found in %s (real "
                    "sub-swaths present: %s) — falling back to the "
                    "automatic per-date overlap search. This scene may "
                    "end up on a different real sub-swath than the rest "
                    "of the stack.",
                    preferred_swath,
                    zip_path.name,
                    [self._swath_label(m) for m in members],
                )

        if matched_member is None:
            for member in members:
                footprint = self._gcp_footprint(zip_path, member)
                if footprint is None:
                    continue
                swath = self._swath_label(member)
                overlaps = self._bbox_overlaps(footprint, aoi_tuple)
                logger.debug(
                    "  %s: footprint=%s  overlaps AOI: %s",
                    swath,
                    tuple(round(v, 2) for v in footprint),
                    overlaps,
                )
                if overlaps and matched_member is None:
                    matched_member = member

        if matched_member is None:
            logger.warning(
                "No sub-swath in %s overlaps the requested AOI %s. "
                "Check your bbox or scene selection — the scene's overall "
                "footprint may cover the AOI while no single sub-swath does "
                "if the AOI straddles a sub-swath boundary.",
                zip_path.name,
                aoi_tuple,
            )
            return None

        out_path = (
            output_dir / f"{label}_{self._pol}.tif"
            if label
            else output_dir / f"{zip_path.stem}_{self._pol}.tif"
        )

        # --- NEW: Full Swath Extraction Path ---
        if extract_full_swath:
            logger.info(
                "Extracting FULL sub-swath %s (no AOI crop) -> %s",
                self._swath_label(matched_member),
                out_path.name,
            )
            with zipfile.ZipFile(zip_path) as zf:
                with zf.open(matched_member) as src_f, open(out_path, "wb") as dst_f:
                    dst_f.write(src_f.read())
            self._tag_matched_swath(out_path, matched_member)
            return out_path

        # --- Existing Cropped Path ---
        cropped = self._crop_to_aoi(
            zip_path,
            matched_member,
            aoi_tuple,
            out_path,
            azimuth_margin_px=azimuth_margin_px,
        )

        if cropped is None:
            logger.warning(
                "Cropping %s to AOI failed — falling back to extracting the "
                "full, uncropped sub-swath (this will be much larger and "
                "slower for everything downstream).",
                self._swath_label(matched_member),
            )
            with zipfile.ZipFile(zip_path) as zf:
                with zf.open(matched_member) as src_f, open(out_path, "wb") as dst_f:
                    dst_f.write(src_f.read())
            self._tag_matched_swath(out_path, matched_member)

        logger.info(
            "Extracted %s -> %s", self._swath_label(matched_member), out_path.name
        )
        return out_path

    def extract_consistent_stack(
        self,
        scenes: "Dict[str, Union[str, Path]]",
        aoi: "BoundingBox",
        output_dir: Union[str, Path],
        resume: bool = False,
        max_crop_ratio: float = 3.0,
        azimuth_margin_px: float = 200.0,  # NEW
        extract_full_swath: bool = False,
    ) -> Tuple[Dict[str, Path], Dict[str, Any]]:
        """
        Real, combined fix, moved here directly from what was previously
        hand-written, per-project notebook code (first built and
        verified against this project's own Amatrice dataset): extract
        a reference scene, force every other real scene in the stack
        onto that same real sub-swath, and automatically reject any
        date whose forced extraction falls back to the full, uncropped
        swath rather than a real, genuine crop -- all in one call,
        instead of re-deriving this same real logic by hand in every
        new project's own notebook.

        The reference scene is the first key in `scenes` (dict order is
        assumed meaningful — pass an already-ordered dict, e.g. sorted
        by real date). It is extracted first, with no sub-swath
        preference, letting it naturally determine its own real
        best-matching sub-swath (matching ESA's own SNAP-StaMPS
        reference workflow, Foumelis et al. 2018: the sub-swath is
        chosen once, from the master, not independently re-decided per
        date). Every other scene is then extracted with that same
        sub-swath forced via `preferred_swath`.

        Real, confirmed failure mode this method also detects and
        rejects automatically: forcing a date onto the reference's
        sub-swath does not guarantee a real, usable crop. If that
        date's real orbit geometry genuinely places the AOI outside
        real coverage in that sub-swath, extract_scene() falls back to
        the full, uncropped swath instead of failing outright — a real,
        valid file, but not a safe, reliable basis for a real
        interferogram (the actual ground area of interest is very
        likely still not reliably present in it). Detected here by real
        output row count: a genuine crop stays close to the reference's
        row count; a silent full-swath fallback is dramatically larger
        (more than `max_crop_ratio` times the reference), not a
        borderline case that could be mistaken for real variation
        between dates.

        Args:
            scenes:          {label: zip_path} for every real, already-
                              downloaded scene to extract, in the real
                              order the reference should be picked from
                              (first key = reference).
            aoi:              Real BoundingBox to crop to.
            output_dir:       Real base output directory; each date's
                              real crop is written to
                              output_dir / label / f"{label}_{pol}.tif".
            resume:           Passed straight through to each real
                              extract_scene() call.
            max_crop_ratio:   A real extraction is rejected as an
                              unreliable full-swath fallback if its real
                              row count exceeds this multiple of the
                              reference's real row count.

        Returns:
            (kept, report) where kept is {label: Path} for every real,
            reliable extraction (reference plus every date that matched
            and produced a genuine crop), and report is a dict with:
                "reference": the real reference label used
                "matched_swath": the real sub-swath forced across the
                                  stack
                "reference_rows": the real reference crop's row count
                "excluded": {label: real reason string} for every real
                             date dropped, whether from no overlap at
                             all or a rejected full-swath fallback.
        """
        import rasterio

        scenes = dict(scenes)
        if not scenes:
            raise ValueError(
                "extract_consistent_stack() received no real scenes to extract."
            )

        output_dir = Path(output_dir)
        kept: Dict[str, Path] = {}
        excluded: Dict[str, str] = {}

        reference_label = next(iter(scenes))
        # reference_path = self.extract_scene(
        #     zip_path=scenes[reference_label], aoi=aoi,
        #     output_dir=output_dir / reference_label, label=reference_label, resume=resume,
        # )

        reference_path = self.extract_scene(
            zip_path=scenes[reference_label],
            aoi=aoi,
            output_dir=output_dir / reference_label,
            label=reference_label,
            resume=resume,
            azimuth_margin_px=azimuth_margin_px,
            extract_full_swath=extract_full_swath,
        )

        if reference_path is None:
            raise RuntimeError(
                f"Reference scene {reference_label}: no real sub-swath overlaps this AOI at all."
            )
        kept[reference_label] = reference_path

        with rasterio.open(reference_path) as src:
            reference_swath = src.tags().get("matched_swath")
            reference_rows = src.height

        logger.info(
            "Reference scene %s matched real sub-swath %s (%d real cropped rows) "
            "— forcing all other dates onto %s.",
            reference_label,
            reference_swath,
            reference_rows,
            reference_swath,
        )

        for label, zip_path in scenes.items():
            if label == reference_label:
                continue

            extracted_path = self.extract_scene(
                zip_path=zip_path,
                aoi=aoi,
                output_dir=output_dir / label,
                label=label,
                resume=resume,
                preferred_swath=reference_swath,
                azimuth_margin_px=azimuth_margin_px,
                extract_full_swath=extract_full_swath,  # <--- PASS FLAG
            )

            if extracted_path is None:
                excluded[label] = "no real sub-swath overlaps this AOI"
                logger.warning("  %s: excluded — %s", label, excluded[label])
                continue

            # Only enforce the crop-ratio check if we are actually cropping
            if not extract_full_swath:
                with rasterio.open(extracted_path) as src:
                    actual_rows = src.height
                if actual_rows > max_crop_ratio * reference_rows:
                    excluded[label] = (
                        f"real crop fell back to the full, uncropped swath "
                        f"({actual_rows} rows vs reference's {reference_rows})"
                    )
                    logger.warning("  %s: excluded — %s", label, excluded[label])
                    continue

            kept[label] = extracted_path
            logger.info(
                "  %s: extracted (%s)",
                label,
                "FULL SWATH" if extract_full_swath else f"{src.height} rows",
            )

        report = {
            "reference": reference_label,
            "matched_swath": reference_swath,
            "reference_rows": reference_rows,
            "excluded": excluded,
        }
        logger.info(
            "%d/%d real, reliable scenes kept%s",
            len(kept),
            len(scenes),
            f" — excluded: {list(excluded.keys())}" if excluded else "",
        )
        return kept, report

    def show_on_map(
        self,
        extracted_path: Union[str, Path],
        colormap: str = "gray",
        opacity: float = 0.85,
    ) -> Any:
        """
        Display an extracted SLC/amplitude GeoTIFF on a real,
        georeferenced satellite basemap, using the same MapViewer
        infrastructure already proven earlier this session (real
        coherence and location maps).

        Real amplitude data has an extreme dynamic range (a handful of
        very bright, isolated returns next to a broad, dim background),
        so this reads real percentile bounds from the actual raster
        before display rather than using a fixed, likely-wrong vmin/vmax
        — a raw min/max would let a few bright outliers wash out
        everything else, an easy, real mistake to make with SAR
        amplitude specifically (unlike more evenly-distributed data).

        Args:
            extracted_path: Path returned by extract_scene().
            colormap:       Matplotlib colormap name. "gray" (default)
                            matches how SAR amplitude/intensity is
                            conventionally displayed (as in both
                            uploaded tutorials' own intensity figures).
            opacity:        Layer opacity, 0-1.

        Returns:
            The real MapViewer instance (call .show() in a notebook,
            or it can be displayed directly if that's the last
            expression in a cell).
        """
        import numpy as np
        import rasterio

        from pygeofetch.viz.map import MapViewer

        extracted_path = Path(extracted_path)
        with rasterio.open(extracted_path) as src:
            data = src.read(1)
            profile = src.profile.copy()

        # Real, necessary step, not just for the percentile math: the
        # underlying map rendering library (leafmap/localtileserver)
        # has no complex-dtype support at all -- confirmed directly,
        # no dtype/complex handling exists anywhere in that code path.
        # A real, complex-valued SLC file cannot be displayed directly
        # regardless of vmin/vmax; a real, temporary, real-valued
        # amplitude GeoTIFF must be written first.
        display_data = np.abs(data) if np.iscomplexobj(data) else data
        finite = display_data[np.isfinite(display_data) & (display_data != 0)]
        vmin, vmax = (
            (float(np.percentile(finite, 2)), float(np.percentile(finite, 98)))
            if finite.size > 0
            else (None, None)
        )

        import tempfile

        tmp_path = Path(tempfile.mkdtemp()) / f"{extracted_path.stem}_amplitude.tif"
        profile.update(dtype="float32", count=1, nodata=0.0)
        with rasterio.open(tmp_path, "w", **profile) as dst:
            dst.write(display_data.astype(np.float32)[np.newaxis])

        with rasterio.open(tmp_path) as src:
            bounds = src.bounds
        center_lat = (bounds.bottom + bounds.top) / 2
        center_lon = (bounds.left + bounds.right) / 2

        mv = MapViewer(center=(center_lat, center_lon), zoom=12)
        mv.add_basemap("SATELLITE")
        mv.add_raster(
            str(tmp_path),
            colormap=colormap,
            layer_name=extracted_path.stem,
            opacity=opacity,
            vmin=vmin,
            vmax=vmax,
        )
        logger.info(
            "Real amplitude display range (2nd-98th percentile): [%.3f, %.3f]",
            vmin if vmin is not None else float("nan"),
            vmax if vmax is not None else float("nan"),
        )
        # Real fix: MapViewer needs .show() called explicitly to
        # trigger Jupyter's rich display -- confirmed directly earlier
        # this session (mv_social.show() case). Returning the raw
        # MapViewer without calling .show() meant the layer was really
        # added (confirmed by the log line) but nothing ever rendered.
        return mv.show()

    def _tag_matched_swath(self, out_path: Path, member_name: str) -> None:
        """Tag an already-written GeoTIFF with its matched sub-swath label,
        for the fallback (raw-copy) extraction path, which doesn't go
        through rasterio for its initial write the way _crop_to_aoi()
        does. Failure here is non-fatal -- the file itself is still
        correct, just missing this one piece of discoverable metadata,
        so downstream code falls back to arbitrary-first-match behaviour
        rather than losing the extraction entirely."""
        try:
            import rasterio

            with rasterio.open(out_path, "r+") as dst:
                dst.update_tags(matched_swath=self._swath_label(member_name).lower())
        except Exception as exc:
            logger.warning(
                "Could not tag %s with its matched sub-swath: %s", out_path.name, exc
            )

    def _crop_to_aoi(
        self,
        zip_path: Path,
        member_name: str,
        aoi_tuple: Tuple[float, float, float, float],
        out_path: Path,
        margin_frac: float = 0.15,
        azimuth_margin_px: float = 0.0,
    ) -> Optional[Path]:
        """
        Crop a zipped Sentinel-1 measurement TIFF to the AOI, reading
        directly from inside the zip (no full-file extraction) and
        writing only the windowed AOI region.

        Sentinel-1 SLC TIFFs are GCP-georeferenced, not a simple affine
        transform, so an exact pixel window can't be computed directly.
        This fits an approximate affine transform from the real embedded
        GCPs (rasterio.transform.from_gcps — the standard technique for
        this), then adds a safety margin around the computed window to
        protect against that approximation's error rather than risk
        cutting off the real AOI.

        Args:
            margin_frac: Fractional padding added to the computed window
                       on each side (0.15 = 15%) — generous on purpose,
                       since padding too much only costs a little extra
                       size, while padding too little risks silently
                       losing part of the real area of interest.

        Returns:
            out_path on success, None if cropping wasn't possible for
            any reason (missing GCPs, unreadable TIFF, degenerate
            transform) — callers should fall back to full extraction
            rather than fail outright.
        """
        import rasterio
        from rasterio.crs import CRS

        vsi_path = f"/vsizip/{zip_path}/{member_name}"
        try:
            with rasterio.open(vsi_path) as src:
                gcps, _gcp_crs = src.gcps
                if not gcps or len(gcps) < 4:
                    logger.warning(
                        "%s: too few GCPs (%d) to fit a reliable crop transform",
                        member_name,
                        len(gcps) if gcps else 0,
                    )
                    return None

                found = aoi_crop_window(
                    gcps,
                    src.width,
                    src.height,
                    aoi_tuple,
                    margin_frac,
                    azimuth_margin_px,
                )
                if found is None:
                    logger.warning(
                        "%s: computed crop window falls entirely outside the "
                        "raster bounds -- GCP transform may be unreliable",
                        member_name,
                    )
                    return None
                read_window, approx_transform = found
                row_off_clamped, col_off_clamped = int(read_window.row_off), int(
                    read_window.col_off
                )
                data = src.read(1, window=read_window)

                if data.size == 0:
                    return None

                # Real, locally-accurate transform for the cropped region,
                # derived from the same GCP-fit transform used to locate it.
                crop_transform = rasterio.windows.transform(
                    read_window, approx_transform
                )

                out_path.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(
                    out_path,
                    "w",
                    driver="GTiff",
                    dtype=data.dtype,
                    count=1,
                    width=data.shape[1],
                    height=data.shape[0],
                    crs=CRS.from_epsg(4326),
                    transform=crop_transform,
                    compress="deflate",
                ) as dst:
                    dst.write(data, 1)
                    # Record the crop's origin in the FULL, UNCROPPED
                    # scene's pixel coordinates. Real orbit-based
                    # coregistration computes offset fields using
                    # annotation.py's real acquisition timing, which
                    # describes the full, uncropped sub-swath -- without
                    # this offset recorded, downstream code has no way to
                    # know that local row/col 0,0 in this cropped file is
                    # actually row/col crop_row_off,crop_col_off in the
                    # scene the orbit math is expressed in, and would
                    # silently evaluate the fitted offset polynomial at
                    # the wrong coordinates.
                    dst.update_tags(
                        crop_row_off=str(row_off_clamped),
                        crop_col_off=str(col_off_clamped),
                        matched_swath=self._swath_label(member_name).lower(),
                    )

                logger.info(
                    "Cropped %s: %dx%d -> %dx%d (%.1fx smaller)",
                    self._swath_label(member_name),
                    src.width,
                    src.height,
                    data.shape[1],
                    data.shape[0],
                    (src.width * src.height) / max(data.size, 1),
                )
                return out_path
        except Exception as exc:
            logger.warning("Could not crop %s to AOI: %s", member_name, exc)
            return None

    def list_subswaths(self, zip_path: Union[str, Path]) -> List[str]:
        """
        List the measurement TIFF entries for the configured polarisation
        inside an SLC .SAFE zip, without extracting anything.
        """
        return self._find_subswaths(Path(zip_path))

    def locate(
        self, zip_path: Union[str, Path], lon: float, lat: float
    ) -> List["SwathLocation"]:
        """Where a lon/lat point falls in each sub-swath of an SLC .SAFE zip (configured polarisation).

        Reads only the measurement TIFFs' ground control points (no pixel data). Sub-swaths whose GCPs cannot be
        read are left out. See :func:`locate_in_swath` for the accuracy of the position.
        """
        zip_path = Path(zip_path)
        out = []
        for member in self._find_subswaths(zip_path):
            try:
                loc = locate_in_swath(f"/vsizip/{zip_path}/{member}", lon, lat)
            except Exception as exc:  # unreadable member: say so, keep the others
                logger.warning("Could not locate the point in %s: %s", member, exc)
                continue
            out.append(
                SwathLocation(swath=self._swath_label(member), member=member, **loc)
            )
        return out

    def swath_containing(
        self, zip_path: Union[str, Path], lon: float, lat: float
    ) -> Optional[str]:
        """The sub-swath label ("IW1", "IW2", ...) that contains the point, or None if none does.

        When two sub-swaths overlap at the point, the one where it lies farthest from the image's left and right
        edges is chosen, so the area around the point is least likely to be cut by the sub-swath edge.
        """
        inside = [loc for loc in self.locate(zip_path, lon, lat) if loc.inside]
        return max(inside, key=lambda loc: loc.edge_margin_px).swath if inside else None

    def covers(self, zip_path: Union[str, Path], lon: float, lat: float) -> bool:
        """True if any sub-swath of the archive contains the point (False also for unreadable archives)."""
        try:
            return self.swath_containing(zip_path, lon, lat) is not None
        except Exception:
            return False

    # ── internal helpers ──────────────────────────────────────────────────────

    def _resolve_path(
        self, source: Union["DownloadResult", str, Path]
    ) -> Optional[Path]:
        """
        Resolve a usable file path from a DownloadResult, string, or Path.

        Prefers DownloadResult.output_path (the exact path the provider
        actually wrote to) over any path re-derivation, which avoids
        filename/subfolder-mismatch bugs entirely.
        """
        # DownloadResult (duck-typed check to avoid a hard import dependency)
        if hasattr(source, "output_path") or hasattr(source, "output_paths"):
            output_path = getattr(source, "output_path", None)
            if output_path is not None:
                p = Path(output_path)
                if p.exists():
                    return p
                logger.warning(
                    "DownloadResult.output_path does not exist on disk: %s", p
                )
            output_paths = getattr(source, "output_paths", None) or []
            for p in output_paths:
                p = Path(p)
                if p.exists():
                    return p
            success = getattr(source, "success", None)
            error = getattr(source, "error", None)
            if success is False:
                logger.error("Download did not succeed: %s", error)
            return None

        # Plain path
        p = Path(source)
        if p.exists():
            return p
        logger.error("Path does not exist: %s", p)
        return None

    def _find_subswaths(self, zip_path: Path) -> List[str]:
        try:
            with zipfile.ZipFile(zip_path) as zf:
                names = zf.namelist()
        except zipfile.BadZipFile as exc:
            logger.error("Cannot open %s as a zip archive: %s", zip_path.name, exc)
            return []

        marker = f"-{self._pol}-"
        matches = [
            n
            for n in names
            if "/measurement/" in n and marker in n and n.endswith(".tiff")
        ]
        return sorted(matches)

    def _gcp_footprint(
        self, zip_path: Path, member_name: str
    ) -> Optional[Tuple[float, float, float, float]]:
        """Read embedded GCPs from a zipped measurement TIFF and return its
        approximate (min_lon, min_lat, max_lon, max_lat) footprint."""
        try:
            import rasterio
        except ImportError:
            raise ImportError('rasterio required: pip install "pygeofetch[geo]"')

        vsi_path = f"/vsizip/{zip_path}/{member_name}"
        try:
            with rasterio.open(vsi_path) as src:
                gcps, _gcp_crs = src.gcps
                if not gcps:
                    return None
                lons = [g.x for g in gcps]
                lats = [g.y for g in gcps]
                return (min(lons), min(lats), max(lons), max(lats))
        except Exception as exc:
            logger.warning("Could not read GCPs from %s: %s", member_name, exc)
            return None

    def _bbox_overlaps(
        self, a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]
    ) -> bool:
        """a, b = (min_lon, min_lat, max_lon, max_lat)."""
        return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])

    def _swath_label(self, member_name: str) -> str:
        lower = member_name.lower()
        for swath in ("iw1", "iw2", "iw3", "ew1", "ew2", "ew3", "ew4", "ew5"):
            if swath in lower:
                return swath.upper()
        return "?"


@dataclass(frozen=True)
class SwathLocation:
    """Position of a lon/lat point in one sub-swath image (see :meth:`SLCExtractor.locate`)."""

    swath: str
    member: str
    row: float
    col: float
    shape: Tuple[int, int]
    inside: bool

    @property
    def edge_margin_px(self) -> float:
        """Distance in pixels from the point to the nearer of the image's left and right (range) edges."""
        return min(self.col, self.shape[1] - 1 - self.col)


def locate_in_swath(
    path: Union[str, Path], lon: float, lat: float, n_nearest: int = 12
) -> Dict[str, Any]:
    """Row and column of a lon/lat point in a GCP-referenced image (e.g. a Sentinel-1 measurement TIFF).

    An affine model is fitted to the ``n_nearest`` ground control points closest to the point, so the position is
    good to a few pixels near the point even though a single affine model does not fit a whole Sentinel-1 swath.
    The point is ``inside`` when its row and column fall within the image. ``path`` may be a GDAL virtual path such
    as ``/vsizip/<zip>/<member>``.

    Returns:
        ``{"row": float, "col": float, "shape": (rows, cols), "inside": bool}``
    """
    import numpy as np

    try:
        import rasterio
    except ImportError:
        raise ImportError('rasterio required: pip install "pygeofetch[geo]"')

    with rasterio.open(str(path)) as src:
        gcps, _crs = src.gcps
        shape = (src.height, src.width)
    if not gcps or len(gcps) < 3:
        raise ValueError(f"{path} has fewer than 3 ground control points")
    xy = np.array([[g.x, g.y] for g in gcps], dtype=np.float64)
    rc = np.array([[g.row, g.col] for g in gcps], dtype=np.float64)
    scale = np.array([np.cos(np.radians(lat)), 1.0])  # distances in roughly equal units
    order = np.argsort(np.hypot(*((xy - [lon, lat]) * scale).T))[: max(3, n_nearest)]
    a = np.column_stack([xy[order], np.ones(order.size)])
    coef, *_ = np.linalg.lstsq(a, rc[order], rcond=None)
    row, col = (np.array([lon, lat, 1.0]) @ coef).tolist()
    return {
        "row": row,
        "col": col,
        "shape": shape,
        "inside": bool(0 <= row <= shape[0] - 1 and 0 <= col <= shape[1] - 1),
    }


def subset_continuous_raster(
    continuous_raster_path: Union[str, Path],
    aoi: "BoundingBox",
    output_path: Union[str, Path],
    margin_frac: float = 0.05,
) -> Optional[Path]:
    """
    Apply AOI crop to a continuous, debursted SLC (or coherence/interferogram).
    Uses GCPs to find the correct pixel window.
    """
    import logging

    import rasterio
    from rasterio.transform import from_gcps
    from rasterio.windows import Window

    logger = logging.getLogger("pygeofetch.insar.subset")

    with rasterio.open(continuous_raster_path) as src:
        gcps, crs = src.gcps
        if not gcps or len(gcps) < 4:
            logger.warning(
                "No GCPs found in continuous raster, cannot subset geographically."
            )
            return None

        # Fit an approximate affine transform from the GCPs
        approx_transform = from_gcps(gcps)
        inv_transform = ~approx_transform

        min_lon, min_lat, max_lon, max_lat = (
            aoi.min_lon,
            aoi.min_lat,
            aoi.max_lon,
            aoi.max_lat,
        )
        corners = [
            (min_lon, min_lat),
            (min_lon, max_lat),
            (max_lon, min_lat),
            (max_lon, max_lat),
        ]
        cols, rows = [], []
        for lon, lat in corners:
            col, row = inv_transform * (lon, lat)
            cols.append(col)
            rows.append(row)

        # Add a safety margin
        pad_w = max((max(cols) - min(cols)) * margin_frac, 50)
        pad_h = max((max(rows) - min(rows)) * margin_frac, 50)

        col_off = max(0, int(min(cols) - pad_w))
        row_off = max(0, int(min(rows) - pad_h))
        width = min(src.width - col_off, int(max(cols) - min(cols) + 2 * pad_w))
        height = min(src.height - row_off, int(max(rows) - min(rows) + 2 * pad_h))

        if width <= 0 or height <= 0:
            logger.warning("AOI falls entirely outside the continuous raster extent.")
            return None

        window = Window(col_off, row_off, width, height)
        data = src.read(1, window=window)
        crop_transform = rasterio.windows.transform(window, approx_transform)

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with rasterio.open(
            output_path,
            "w",
            driver="GTiff",
            dtype=data.dtype,
            count=1,
            width=data.shape[1],
            height=data.shape[0],
            crs=crs,
            transform=crop_transform,
            compress="deflate",
        ) as dst:
            dst.write(data, 1)

    logger.info(
        f"Subset continuous raster: {src.width}x{src.height} -> {data.shape[1]}x{data.shape[0]}"
    )
    return output_path


def aoi_crop_window(
    gcps,
    raster_width,
    raster_height,
    aoi_tuple,
    margin_frac=0.15,
    azimuth_margin_px=0.0,
):
    """The pixel window :meth:`SLCExtractor.extract_scene` crops from a measurement TIFF, and the fitted transform.

    An affine transform is fitted to the TIFF's GCPs; the AOI corners are mapped through its inverse; the window is
    padded by ``margin_frac`` (at least 50 px) on each side plus ``azimuth_margin_px`` rows, then clamped to the
    raster in whole pixels. Shared with :mod:`pygeofetch.insar.burst_access`, which needs to know before any pixel is
    downloaded which rows the crop will read. Returns ``(window, transform)``, or None when the window falls entirely
    outside the raster.
    """
    from rasterio.transform import from_gcps
    from rasterio.windows import Window

    approx_transform = from_gcps(gcps)

    min_lon, min_lat, max_lon, max_lat = aoi_tuple
    # Inverse-transform all 4 AOI corners and take the bounding
    # box of the results, rather than rasterio.windows.from_bounds()
    # -- that function assumes a standard north-up transform
    # (row increases as latitude decreases) and raises "Bounds
    # and transform are inconsistent" when it doesn't, which is
    # exactly the orientation real ascending-pass Sentinel-1
    # data has (confirmed directly against real product
    # footprints). This corner-based approach makes no
    # assumption about orientation at all.
    inv_transform = ~approx_transform
    corners = [
        (min_lon, min_lat),
        (min_lon, max_lat),
        (max_lon, min_lat),
        (max_lon, max_lat),
    ]
    cols, rows = [], []
    for lon, lat in corners:
        col, row = inv_transform * (lon, lat)
        cols.append(col)
        rows.append(row)
    window = Window(
        col_off=min(cols),
        row_off=min(rows),
        width=max(cols) - min(cols),
        height=max(rows) - min(rows),
    )

    # Safety margin: the GCP-fitted transform is only an
    # approximation, so pad the window generously rather than
    # risk cropping out part of the real AOI.
    pad_w = max(window.width * margin_frac, 50)
    pad_h = max(window.height * margin_frac, 50) + azimuth_margin_px
    col_off = window.col_off - pad_w
    row_off = window.row_off - pad_h
    width = window.width + 2 * pad_w
    height = window.height + 2 * pad_h

    # Clamp to the actual raster extent -- the padded window
    # can legitimately extend past the real data bounds.
    # Whole pixels only: rasterio reads a window with fractional
    # offsets starting at the NEAREST whole pixel, so a fractional
    # offset recorded in the tags (as before 2026-11-09) put the
    # crop's true origin up to half a pixel away from where the
    # orbit geometry assumed it, differently for every date. That
    # misregistered pairs by up to ~0.5 px in azimuth and range.
    import math

    col_off_clamped = max(0, int(math.floor(col_off)))
    row_off_clamped = max(0, int(math.floor(row_off)))
    width_clamped = min(
        int(math.ceil(col_off + width)) - col_off_clamped,
        raster_width - col_off_clamped,
    )
    height_clamped = min(
        int(math.ceil(row_off + height)) - row_off_clamped,
        raster_height - row_off_clamped,
    )

    if width_clamped <= 0 or height_clamped <= 0:
        return None

    read_window = Window(
        col_off_clamped, row_off_clamped, width_clamped, height_clamped
    )
    return read_window, approx_transform
