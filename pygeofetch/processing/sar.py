"""
SARProcessor — SAR-specific processing operations.
Speckle filtering, radiometric calibration, flood mapping, coherence.
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any, Dict

from pygeofetch.processing import provenance as _provenance
from pygeofetch.processing.base import (
    ProcessingResult,
    _require_numpy,
    _require_rasterio,
    _require_scipy,
    _resolve_output,
    _safe_read_band,
    _safe_write_band,
    _timed,
)

logger = logging.getLogger(__name__)


def _is_s1_product(path: Path) -> bool:
    """A Sentinel-1 product archive or SAFE folder (not an extracted band)."""
    name = path.name.upper()
    return name.endswith(".SAFE") or (
        name.endswith(".ZIP") and name.startswith(("S1A_", "S1B_", "S1C_", "S1D_"))
    )


def _raster_tags(path: Path) -> dict:
    rasterio = _require_rasterio()
    with rasterio.open(path) as src:
        tags = dict(src.tags())
    return tags


def _looks_like_s1_measurement(tags: dict) -> bool:
    """Tags of a raw Sentinel-1 measurement band (or one we extracted)."""
    if tags.get("SENSOR", "").upper().startswith("SENTINEL-1"):
        return True
    text = " ".join(
        tags.get(k, "") for k in ("TIFFTAG_IMAGEDESCRIPTION", "TIFFTAG_SOFTWARE")
    )
    return "SENTINEL-1" in text.upper()


def _write_tags(path: Path, tags: dict) -> None:
    rasterio = _require_rasterio()
    with rasterio.open(path, "r+") as dst:
        dst.update_tags(**tags)


class SARProcessor:
    """
    SAR (Synthetic Aperture Radar) processing engine.

    All read operations use the block-by-block fallback so they work on
    tiled/COG/compressed GeoTIFFs without crashing.

    Example::

        from pygeofetch import PyGeoFetch
        client = PyGeoFetch()
        result = client.sar.despeckle("sentinel1_vv.tif", filter="lee")
        result = client.sar.flood_map("sentinel1.tif", threshold=-15.0)
    """

    @staticmethod
    def _read(path: str | Path, ref_shape=None):
        return _safe_read_band(path, band=1, out_shape=ref_shape)

    # ── Orbits ───────────────────────────────────────────────────────────

    @staticmethod
    def get_orbit(product, kind: str = "auto", cache_dir=None, timeout: int = 60):
        """
        Orbit file for a Sentinel-1 product; see
        :func:`pygeofetch.core.orbits.get_orbit`.

        Example::

            orbit = client.sar.get_orbit("S1A_IW_GRDH_1SDV_20250721T004837_...")
            orbit.path, orbit.kind, orbit.id
        """
        from pygeofetch.core.orbits import get_orbit

        return get_orbit(product, kind=kind, cache_dir=cache_dir, timeout=timeout)

    # ── Despeckle ────────────────────────────────────────────────────────

    @_timed
    def despeckle(
        self,
        input: str | Path,
        filter: str = "lee",
        window: int = 5,
        output: str | None = None,
        num_looks: float = 1,
        *,
        input_scale: str | None = None,
        damping: float = 1.0,
        legacy: bool = False,
    ) -> ProcessingResult:
        """
        SAR speckle filtering, always computed in linear power.

        Filters (I pixel intensity, m and v local mean and variance,
        ``Ci² = v/m²``, ``Cu² = 1/L``, ``Cmax² = 1 + 2/L``):

        * ``boxcar``: ``m``.
        * ``lee`` (Lee 1980/1981): ``m + W (I - m)``, ``W = 1 - Cu²/Ci²``
          clipped to [0, 1], so homogeneous areas (Ci <= Cu) get the full
          local mean.
        * ``enhanced_lee`` (Lopes et al. 1990): ``m`` if Ci <= Cu, ``I`` if
          Ci >= Cmax, otherwise ``m W + I (1 - W)`` with
          ``W = exp(-K (Ci - Cu) / (Cmax - Ci))``.
        * ``frost`` (Frost et al. 1982): weighted mean with per-pixel kernel
          ``exp(-K Ci² |t|)``, |t| the distance in pixels from the centre.
        * ``gamma`` (Gamma-MAP, Lopes et al. 1990): ``m`` if Ci <= Cu, ``I`` if
          Ci >= Cmax, otherwise the MAP estimate with
          ``alpha = (1 + Cu²) / (Ci² - Cu²)``.

        K is ``damping`` (default 1). ``legacy=True`` restores the formulas
        used before 2.8.0, which deviate from these references (Lee kept half
        the speckle in homogeneous areas; Frost used a global smoothing scale;
        "gamma" was not Gamma-MAP); it is deprecated.

        Speckle is multiplicative in power (intensity), and the Lee, enhanced
        Lee, Frost and Gamma filters model it that way, so the filter runs on
        power whatever the input scale: dB input is converted to power,
        filtered, and converted back; amplitude input is squared and then
        square-rooted.

        Window statistics are nodata-aware (normalized convolution): NaN and
        nodata pixels are left out of the local means and variances instead
        of being counted as zeros, so valid pixels next to nodata are not
        pulled down. Nodata pixels stay nodata.

        Args:
            input:     SAR GeoTIFF.
            filter:    ``"lee"`` (default), ``"enhanced_lee"``, ``"frost"``,
                       ``"gamma"``, ``"boxcar"``.
            window:    Filter window size (odd, default 5).
            output:    Output path.
            num_looks: Equivalent number of looks (ENL) of the *input* power
                       image, L. The speckle coefficient of variation is
                       ``Cu = 1/sqrt(L)``. Use the product's ENL (Sentinel-1
                       IW GRDH is about 4.4 per the product specification) or
                       estimate it as ``mean²/variance`` over a homogeneous
                       area; the default 1 means single-look.
            input_scale: ``"linear"`` (power / intensity), ``"amplitude"`` or
                       ``"db"``. None reads the raster's ``UNITS`` tag (written
                       by calibrate() and GRDExtractor.extract_sigma0); an
                       untagged raster is treated as linear power with a
                       DeprecationWarning (the old behaviour).
            damping:   K for ``enhanced_lee`` and ``frost`` (default 1).
            legacy:    Use the pre-2.8.0 filter formulas (deprecated).

        Example::

            result = client.sar.despeckle("s1_sigma0_db.tif", filter="lee",
                                          num_looks=4.4, input_scale="db")
        """
        ndimage = _require_scipy()
        np = _require_numpy()

        if window < 1 or window % 2 == 0:
            raise ValueError(f"window must be a positive odd integer, got {window}")
        if num_looks <= 0:
            raise ValueError(f"num_looks must be positive, got {num_looks}")
        if damping <= 0:
            raise ValueError(f"damping must be positive, got {damping}")
        if legacy:
            warnings.warn(
                "despeckle(legacy=True) uses the pre-2.8.0 filter formulas, "
                "which deviate from the published Lee/Frost/Gamma-MAP filters. "
                "It will be removed.",
                DeprecationWarning,
                stacklevel=3,
            )

        inp = Path(input)
        out_path = _resolve_output(inp, output, f"despeckle_{filter}")
        scale, scale_source, tags = _resolve_input_scale(inp, input_scale, "despeckle")

        data, profile, nodata = self._read(inp)
        valid = np.isfinite(data)
        if nodata is not None:
            valid &= data != float(nodata)
        power = _to_power(data, scale, valid, np)
        valid &= np.isfinite(power)
        if scale == "db":
            pass  # any finite dB value is a positive power
        elif scale == "amplitude":
            valid &= data >= 0

        if legacy:
            result = _speckle_filter_legacy(
                power, valid, filter, window, num_looks, ndimage, np
            )
        else:
            result = _speckle_filter(
                power, valid, filter, window, num_looks, damping, ndimage, np
            )
        out_vals = _from_power(result, scale, np)

        nd_fill = float(nodata) if nodata is not None else -9999.0
        out_vals = np.where(valid & np.isfinite(out_vals), out_vals, nd_fill)
        _safe_write_band(out_vals.astype(np.float32), profile, out_path, nodata=nd_fill)
        _write_tags(
            out_path,
            {
                **{
                    k: v
                    for k, v in tags.items()
                    if k in ("CALIBRATION", "SENSOR", "POLARISATION")
                },
                "UNITS": _SCALE_UNITS[scale],
                "SPECKLE_FILTER": (
                    f"{filter}{' (legacy)' if legacy else ''} window={window} "
                    f"looks={num_looks} damping={damping}"
                ),
            },
        )

        logger.info("SAR despeckle (%s, window=%d) → %s", filter, window, out_path.name)
        return _provenance.record(
            ProcessingResult(
                success=True,
                operation=f"despeckle:{filter}",
                input_path=inp,
                output_path=out_path,
                metadata={
                    "filter": filter,
                    "window": window,
                    "num_looks": num_looks,
                    "damping": damping,
                    "legacy_formulas": legacy,
                    "input_scale": scale,
                    "input_scale_source": scale_source,
                    "filtered_in": "linear power",
                    "nodata_pixels": int((~valid).sum()),
                },
            ),
            "sar.despeckle",
            parameters={
                "filter": filter,
                "window": window,
                "num_looks": num_looks,
                "input_scale": scale,
                "input_scale_source": scale_source,
                "damping": damping,
                "legacy": legacy,
            },
            inputs=[("input", inp)],
            ancillary=None,
        )

    # ── Multilook ────────────────────────────────────────────────────────

    @_timed
    def multilook(
        self,
        input: str | Path,
        looks_range: int = 2,
        looks_azimuth: int = 2,
        output: str | None = None,
        *,
        input_scale: str | None = None,
        min_valid_fraction: float = 0.5,
    ) -> ProcessingResult:
        """
        Multilook: average non-overlapping blocks in linear power.

        Each ``looks_azimuth`` × ``looks_range`` block (rows × columns) becomes
        one output pixel whose value is the mean *power* of the block's valid
        pixels, so the ENL grows by up to the number of pixels averaged and the
        pixel size grows by the same factors. dB and amplitude inputs are
        converted to power for the average and back afterwards. A block with
        fewer than ``min_valid_fraction`` valid pixels is nodata. Trailing rows
        and columns that do not fill a whole block are dropped.

        Columns are taken as range and rows as azimuth, which holds for GRD in
        radar geometry; for a map-projected raster they are simply x and y.

        Args:
            input:          SAR GeoTIFF.
            looks_range:    Block width in pixels (columns).
            looks_azimuth:  Block height in pixels (rows).
            output:         Output path.
            input_scale:    As for :meth:`despeckle`.
            min_valid_fraction: Minimum valid share of a block (0-1].
        """
        np = _require_numpy()

        if looks_range < 1 or looks_azimuth < 1:
            raise ValueError("looks_range and looks_azimuth must be >= 1")
        if not 0.0 < min_valid_fraction <= 1.0:
            raise ValueError("min_valid_fraction must be in (0, 1]")

        inp = Path(input)
        out_path = _resolve_output(inp, output, f"ml{looks_azimuth}x{looks_range}")
        scale, scale_source, tags = _resolve_input_scale(inp, input_scale, "multilook")
        data, profile, nodata = self._read(inp)
        valid = np.isfinite(data)
        if nodata is not None:
            valid &= data != float(nodata)
        power = _to_power(data, scale, valid, np)
        valid &= np.isfinite(power)

        h = (data.shape[0] // looks_azimuth) * looks_azimuth
        w = (data.shape[1] // looks_range) * looks_range
        if h == 0 or w == 0:
            raise ValueError("raster is smaller than one multilook block")
        shp = (h // looks_azimuth, looks_azimuth, w // looks_range, looks_range)
        p = np.where(valid, power, 0.0)[:h, :w].reshape(shp)
        n = valid[:h, :w].reshape(shp).sum(axis=(1, 3))
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = p.sum(axis=(1, 3)) / n
        ok = n >= min_valid_fraction * looks_azimuth * looks_range
        out_vals = _from_power(mean, scale, np)

        nd_fill = float(nodata) if nodata is not None else -9999.0
        out_vals = np.where(ok & np.isfinite(out_vals), out_vals, nd_fill)
        t = profile.get("transform")
        if t is not None:
            from rasterio.transform import Affine

            t = t * Affine.scale(looks_range, looks_azimuth)
        out_profile = {
            **profile,
            "height": out_vals.shape[0],
            "width": out_vals.shape[1],
            "transform": t,
        }
        _safe_write_band(
            out_vals.astype(np.float32), out_profile, out_path, nodata=nd_fill
        )
        _write_tags(
            out_path,
            {
                **{
                    k: v
                    for k, v in tags.items()
                    if k in ("CALIBRATION", "SENSOR", "POLARISATION")
                },
                "UNITS": _SCALE_UNITS[scale],
                "MULTILOOK": f"{looks_azimuth}x{looks_range} (az x rg)",
            },
        )
        return _provenance.record(
            ProcessingResult(
                success=True,
                operation="multilook",
                input_path=inp,
                output_path=out_path,
                metadata={
                    "looks_range": looks_range,
                    "looks_azimuth": looks_azimuth,
                    "input_scale": scale,
                    "input_scale_source": scale_source,
                    "averaged_in": "linear power",
                    "shape": tuple(int(v) for v in out_vals.shape),
                },
            ),
            "sar.multilook",
            parameters={
                "looks_range": looks_range,
                "looks_azimuth": looks_azimuth,
                "input_scale": scale,
                "min_valid_fraction": min_valid_fraction,
            },
            inputs=[("input", inp)],
            ancillary=None,
        )

    # ── Calibrate ────────────────────────────────────────────────────────

    #: Nominal IW mid-swath incidence used only by ``approximate=True``.
    APPROX_INCIDENCE_DEG = 38.0

    @_timed
    def calibrate(
        self,
        input: str | Path,
        output_type: str = "sigma0",
        output: str | None = None,
        in_db: bool = True,
        *,
        calibration_constant: float | None = None,
        incidence_angle: float | str | Path | None = None,
        approximate: bool | None = None,
        polarisation: str = "VV",
        remove_noise: bool = True,
    ) -> ProcessingResult:
        """
        Radiometric calibration — convert SAR DN to a backscatter coefficient.

        Three input routes:

        * **Sentinel-1 product** (``.zip`` / ``.SAFE``): calibrated with the
          product's own annotation LUTs and thermal-noise removal, by
          :meth:`pygeofetch.sar.GRDExtractor.extract_sigma0`. ``gamma0`` uses
          the product's ``gamma`` LUT (ellipsoid incidence per pixel; not
          terrain-flattened).
        * **Generic DN raster** with ``calibration_constant`` A:
          ``sigma0 = DN² / A²``.
        * **Generic DN raster without a constant** (deprecated): A = 1, i.e.
          the output is ``DN²`` and is *not* radiometrically calibrated. A
          DeprecationWarning is raised and the metadata says so. A raster
          that is recognisably Sentinel-1 (extracted measurement band) is
          refused instead: calibrate the product, not the bare band.

        Rasters already calibrated by pygeofetch (``CALIBRATION`` tag) are
        refused, so a dB raster is never squared again.

        ``gamma0 = sigma0 / cos(θ)`` and ``beta0 = sigma0 / sin(θ)`` on generic
        rasters need the incidence angle θ: pass ``incidence_angle`` (degrees,
        a number or a raster on any grid; it is collocated). ``approximate=True``
        uses a fixed nominal 38° instead, with a warning and a metadata flag.
        Omitting both is deprecated and behaves like ``approximate=True``.

        Args:
            input:       Sentinel-1 ``.zip``/``.SAFE``, or a DN raster.
            output_type: ``"sigma0"`` (default), ``"gamma0"``, ``"beta0"``.
            output:      Output path.
            in_db:       Write 10·log10 of the result (default True).
            calibration_constant: A for generic rasters (``DN² / A²``).
            incidence_angle: θ in degrees (number or raster) for gamma0/beta0
                         on generic rasters.
            approximate: Allow the fixed-38° gamma0/beta0 approximation.
            polarisation: Band to calibrate from a Sentinel-1 product.
            remove_noise: Thermal-noise removal for Sentinel-1 products.

        Example::

            result = client.sar.calibrate("S1A_IW_GRDH_....zip",
                                           output_type="sigma0", in_db=True)
        """
        np = _require_numpy()

        if output_type not in ("sigma0", "gamma0", "beta0"):
            raise ValueError(
                f"output_type must be 'sigma0', 'gamma0' or 'beta0', got {output_type!r}"
            )
        inp = Path(input)
        if _is_s1_product(inp):
            return self._calibrate_s1_product(
                inp, output_type, output, in_db, polarisation, remove_noise
            )

        tags = _raster_tags(inp)
        if "CALIBRATION" in tags:
            raise ValueError(
                f"{inp.name} is already calibrated (CALIBRATION="
                f"{tags['CALIBRATION']}, UNITS={tags.get('UNITS', '?')}); "
                "calibrating it again would square calibrated values."
            )

        out_path = _resolve_output(inp, output, f"cal_{output_type}")
        data, profile, nodata = self._read(inp)
        data = data.astype(np.float64)
        invalid = ~np.isfinite(data)
        if nodata is not None:
            invalid |= data == float(nodata)

        meta: Dict[str, Any] = {"output_type": output_type, "in_db": in_db}
        if calibration_constant is not None:
            A = float(calibration_constant)
            if not np.isfinite(A) or A <= 0:
                raise ValueError("calibration_constant must be a positive number")
            meta["calibration"] = f"DN^2 / A^2 with A={A:g} (user-supplied)"
        else:
            if _looks_like_s1_measurement(tags):
                raise ValueError(
                    f"{inp.name} is a Sentinel-1 measurement band without its "
                    "calibration LUTs. Calibrate the product instead "
                    "(calibrate('<product>.zip') or "
                    "GRDExtractor.extract_sigma0), or pass calibration_constant."
                )
            A = 1.0
            warnings.warn(
                f"calibrate({inp.name!r}): no calibration_constant, so A=1 and "
                "the output is DN², NOT a calibrated backscatter coefficient. "
                "Pass calibration_constant, or calibrate a Sentinel-1 product "
                "(.zip/.SAFE) to use its LUTs. This fallback is deprecated.",
                DeprecationWarning,
                stacklevel=3,
            )
            meta["calibration"] = "identity A=1 (NOT radiometrically calibrated)"
            meta["radiometrically_calibrated"] = False

        calibrated = (data**2) / (A**2)

        if output_type in ("gamma0", "beta0"):
            theta, source = self._incidence(
                inp, profile, data.shape, incidence_angle, approximate
            )
            meta["incidence_angle_source"] = source
            meta["approximate"] = source.startswith("approximate")
            with np.errstate(divide="ignore", invalid="ignore"):
                if output_type == "gamma0":
                    calibrated = calibrated / np.cos(np.deg2rad(theta))
                else:
                    calibrated = calibrated / np.sin(np.deg2rad(theta))
            invalid |= ~np.isfinite(calibrated)

        if in_db:
            with np.errstate(divide="ignore", invalid="ignore"):
                calibrated = 10 * np.log10(np.maximum(calibrated, 1e-10))

        nd_fill = float(nodata) if nodata is not None else -9999.0
        calibrated = np.where(invalid, nd_fill, calibrated)

        _safe_write_band(
            calibrated.astype(np.float32), profile, out_path, nodata=nd_fill
        )
        _write_tags(
            out_path,
            {
                "CALIBRATION": output_type,
                "UNITS": "dB" if in_db else "linear power",
                "CALIBRATION_METHOD": meta["calibration"],
                "TERRAIN_CORRECTED": "no",
            },
        )
        logger.info(
            "SAR calibration (%s, dB=%s) → %s", output_type, in_db, out_path.name
        )
        return _provenance.record(
            ProcessingResult(
                success=True,
                operation=f"calibrate:{output_type}",
                input_path=inp,
                output_path=out_path,
                metadata=meta,
            ),
            "sar.calibrate",
            parameters={
                "output_type": output_type,
                "in_db": in_db,
                "calibration_constant": calibration_constant,
                "approximate": approximate,
            },
            inputs=[("input", inp)]
            + (
                [("incidence_angle", incidence_angle)]
                if isinstance(incidence_angle, (str, Path))
                else []
            ),
            ancillary={
                "calibration": meta.get("calibration"),
                "incidence_angle_source": meta.get("incidence_angle_source"),
                "incidence_angle_deg": (
                    incidence_angle
                    if isinstance(incidence_angle, (int, float))
                    else None
                ),
            },
        )

    def _incidence(self, inp, profile, shape, incidence_angle, approximate):
        """Incidence angle θ (degrees, scalar or per-pixel) and its source."""
        np = _require_numpy()
        if incidence_angle is not None:
            if isinstance(incidence_angle, (int, float)):
                theta = float(incidence_angle)
                if not 0.0 < theta < 90.0:
                    raise ValueError("incidence_angle must be in (0, 90) degrees")
                return theta, f"constant {theta:g} deg (user-supplied)"
            from pygeofetch.processing.grid import grid_of, read_on_grid

            target = grid_of({**profile, "height": shape[0], "width": shape[1]})
            theta, _ = read_on_grid(Path(incidence_angle), target, input_scale="linear")
            theta = np.where((theta > 0) & (theta < 90), theta, np.nan)
            return theta, f"raster {Path(incidence_angle).name}"

        if approximate is False:
            raise ValueError(
                "gamma0/beta0 need the incidence angle: pass incidence_angle "
                "(degrees or a raster), or approximate=True for a fixed nominal "
                f"{self.APPROX_INCIDENCE_DEG:g} deg."
            )
        msg = (
            f"calibrate({inp.name!r}): gamma0/beta0 with a FIXED incidence of "
            f"{self.APPROX_INCIDENCE_DEG:g} deg for every pixel. Real Sentinel-1 "
            "IW incidence spans about 30-46 deg across the swath, so this is off "
            "by up to ~1.5 dB at the swath edges. Pass incidence_angle for a "
            "real per-pixel value."
        )
        if approximate is None:
            warnings.warn(
                msg + " Omitting both incidence_angle and approximate is "
                "deprecated; pass approximate=True to keep this behaviour.",
                DeprecationWarning,
                stacklevel=4,
            )
        else:
            warnings.warn(msg, UserWarning, stacklevel=4)
        return self.APPROX_INCIDENCE_DEG, (
            f"approximate fixed {self.APPROX_INCIDENCE_DEG:g} deg"
        )

    def _calibrate_s1_product(
        self, inp, output_type, output, in_db, polarisation, remove_noise
    ) -> ProcessingResult:
        """Sentinel-1 .zip/.SAFE: delegate to GRDExtractor's LUT calibration."""
        import shutil

        from pygeofetch.sar.extraction import GRDExtractor

        lut = {"sigma0": "sigmaNought", "beta0": "betaNought", "gamma0": "gamma"}[
            output_type
        ]
        out_path = (
            Path(output)
            if output
            else inp.parent / f"{inp.stem.replace('.SAFE', '')}_{polarisation.lower()}"
            f"_{output_type}{'_db' if in_db else ''}.tif"
        )
        work = out_path.parent / f".{out_path.stem}_work"
        produced = GRDExtractor(polarisation=polarisation).extract_sigma0(
            inp, work, lut=lut, remove_noise=remove_noise, out_db=in_db
        )
        if produced is None:
            raise RuntimeError(
                f"Sentinel-1 calibration of {inp.name} failed (see the log): "
                "no uncalibrated fallback is written."
            )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(produced), out_path)
        shutil.rmtree(work, ignore_errors=True)
        tags = _raster_tags(out_path)
        meta = {
            "output_type": output_type,
            "in_db": in_db,
            "calibration": f"Sentinel-1 annotation LUT '{lut}'",
            "noise_removed": tags.get("NOISE_REMOVED"),
            "incidence_angle_source": (
                "per-pixel (annotation LUT, ellipsoid)"
                if output_type != "sigma0"
                else None
            ),
            "approximate": False,
            "radiometrically_calibrated": True,
        }
        logger.info("Sentinel-1 LUT calibration (%s) → %s", lut, out_path.name)
        return _provenance.record(
            ProcessingResult(
                success=True,
                operation=f"calibrate:{output_type}",
                input_path=inp,
                output_path=out_path,
                metadata=meta,
            ),
            "sar.calibrate",
            parameters={
                "output_type": output_type,
                "in_db": in_db,
                "polarisation": polarisation,
                "remove_noise": remove_noise,
            },
            inputs=[("product", inp)],
            ancillary={
                "calibration_lut": lut,
                "noise_removed": tags.get("NOISE_REMOVED"),
                "source_product": inp.name,
                "terrain_corrected": tags.get("TERRAIN_CORRECTED"),
            },
        )

    # ── Terrain correction ───────────────────────────────────────────────

    @_timed
    def terrain_correct(
        self,
        input: str | Path,
        output: str | Path | None = None,
        *,
        polarisation: str = "VV",
        output_type: str = "sigma0",
        in_db: bool = True,
        dem: str | Path | None = None,
        dem_height: str = "auto",
        orbit: str | Path = "auto",
        orbit_dir: str | Path | None = None,
        resolution: float = 10.0,
        crs: str | None = None,
        aoi_bbox: tuple | None = None,
        remove_noise: bool = True,
        geoid_path: str | Path | None = None,
        mask: bool | str | Path = False,
        incidence_angle: bool | str | Path = False,
        oversample: int = 1,
        noise_floor_db: float | None = None,
    ) -> ProcessingResult:
        """
        Calibrate and terrain-correct a Sentinel-1 GRD product (range-Doppler).

        ``noise_floor_db``: pixels whose power is <= 0 after thermal-noise
        removal are NaN by default; give a value (e.g. -30) to set them to that
        floor instead. Calm water is often at the noise floor, so flood mapping
        should use a floor or those pixels become no-data.

        Calibration uses the product's LUTs (and thermal noise), in radar
        geometry; then every output map pixel is located in the radar image
        from the orbit, the DEM height and the annotation's timing and range
        polynomials (see :mod:`pygeofetch.sar.geocoding`).

        Args:
            input:        GRD ``.SAFE.zip``.
            output:       Output GeoTIFF (default next to the input).
            polarisation: ``"VV"``, ``"VH"``, ``"HH"`` or ``"HV"``.
            output_type:  ``"sigma0"``, ``"beta0"``, ``"gamma0"`` (the
                          annotation's ellipsoid gamma0, not terrain-flattened)
                          or ``"gamma0_T"``: terrain-flattened gamma0 (Small
                          2011), from beta0 and the simulated illuminated area
                          (see :mod:`pygeofetch.sar.rtc`).
            in_db:        Write dB (default) or linear power.
            dem:          DEM path; default the Copernicus DEM over the scene
                          from ``client.dem.get`` (written next to the output
                          as ``<output>_dem.tif``).
            dem_height:   ``"auto"`` (the DEM's HEIGHT tag), ``"ellipsoid"`` or
                          ``"orthometric"`` (EGM2008; converted).
            orbit:        ``"auto"`` (precise if published, else restituted),
                          ``"precise"``, ``"restituted"``, ``"annotation"``
                          (the product's own state vectors, no download, less
                          accurate) or the path of an ``.EOF`` file.
            orbit_dir:    Orbit cache (default ``~/.pygeofetch/orbits``).
            resolution:   Output pixel size in metres (default 10).
            crs:          Output CRS (default the UTM zone of the scene centre).
            aoi_bbox:     (west, south, east, north): process only this area.
            remove_noise: Subtract thermal noise before calibrating.
            geoid_path:   EGM2008 grid; see :mod:`pygeofetch.processing.geoid`.
            mask:         Also write the layover/shadow mask (uint8: 0 clear,
                          1 shadow, 2 layover, 3 both, 255 no data): True for
                          ``<output>_mask.tif``, or a path.
            incidence_angle: Also write the local incidence angle (degrees):
                          True for ``<output>_lia.tif``, or a path.
            oversample:   DEM facets per output pixel and axis for the area
                          simulation of ``gamma0_T`` and the mask (default 1).

        ``metadata["geolocation_grid_check"]`` gives the residuals (pixels)
        between this mapping and the annotation's geolocation grid.
        """
        import shutil
        import tempfile
        import zipfile

        import rasterio

        from pygeofetch.sar import geocoding as geo
        from pygeofetch.sar.extraction import GRDExtractor

        if output_type not in ("sigma0", "beta0", "gamma0", "gamma0_T"):
            raise ValueError(
                "output_type must be 'sigma0', 'beta0', 'gamma0' or "
                f"'gamma0_T', got {output_type!r}"
            )
        flatten = output_type == "gamma0_T"
        quantity = "beta0" if flatten else output_type
        inp = Path(input)
        if not (inp.is_file() and zipfile.is_zipfile(inp)):
            raise ValueError(f"{inp} is not a Sentinel-1 GRD .SAFE.zip")
        lut = {"sigma0": "sigmaNought", "beta0": "betaNought", "gamma0": "gamma"}[
            quantity
        ]
        pol = polarisation.upper()
        geometry = geo.parse_grd_geometry(inp, pol)

        orbit_file = None
        if str(orbit) == "annotation":
            orb = geo.Orbit.from_geometry(geometry)
            orbit_info = {"orbit_kind": "annotation"}
        elif str(orbit) in ("auto", "precise", "restituted"):
            from pygeofetch.core.orbits import get_orbit

            found = get_orbit(inp.name, kind=str(orbit), cache_dir=orbit_dir)
            orbit_file = found.path
            orb = geo.Orbit.from_eof(orbit_file, geometry.first_line_time)
            orbit_info = found.as_provenance()
        else:
            orbit_file = Path(orbit)
            orb = geo.Orbit.from_eof(orbit_file, geometry.first_line_time)
            orbit_info = {"orbit_id": orbit_file.stem}

        stem = inp.name.replace(".zip", "").replace(".SAFE", "")
        out_path = (
            Path(output)
            if output
            else inp.parent
            / (
                f"{stem}_{pol.lower()}_{output_type.lower()}_tc{'_db' if in_db else ''}.tif"
            )
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)

        def _side(opt, suffix):
            if not opt:
                return None
            return (
                out_path.with_name(out_path.stem + suffix) if opt is True else Path(opt)
            )

        mask_path = _side(mask, "_mask.tif")
        lia_path = _side(incidence_angle, "_lia.tif")
        work = Path(tempfile.mkdtemp(prefix=f".{out_path.stem}_", dir=out_path.parent))
        try:
            radar, raw = work / "radar.tif", work / "raw.tif"
            with zipfile.ZipFile(inp) as zf:
                tags, _ = GRDExtractor(polarisation=pol)._calibrate_to_radar_tif(
                    zf,
                    raw,
                    radar,
                    lut,
                    quantity,
                    remove_noise,
                    False,
                    noise_floor_db,
                    512,
                    aoi_bbox,
                )
            if tags is None:
                raise RuntimeError(f"Calibration of {inp.name} failed (see the log)")
            import warnings as _w

            with _w.catch_warnings():
                _w.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
                with rasterio.open(radar, "r+") as ds:
                    ds.update_tags(**tags)
                nrows, ncols = ds.height, ds.width
            r_off, c_off = int(tags["RADAR_ROW_OFFSET"]), int(tags["RADAR_COL_OFFSET"])
            bounds = (
                tuple(aoi_bbox)
                if aoi_bbox is not None
                else geo.footprint_lonlat(geometry, r_off, c_off, nrows, ncols)
            )

            if dem is None:
                from pygeofetch.processing.dem import DEMService

                dem_path = out_path.with_name(out_path.stem + "_dem.tif")
                got = DEMService().get(
                    bounds, dem_path, buffer_deg=0.05, geoid_path=geoid_path
                )
                if not got.success:
                    raise RuntimeError(f"DEM: {got.error}")
            else:
                dem_path = Path(dem)

            common: Dict[str, Any] = dict(
                row_offset=r_off,
                col_offset=c_off,
                resolution=resolution,
                crs=crs,
                bounds=bounds,
                dem_height=dem_height,
                input_scale="linear",
                out_scale="db" if in_db else "linear",
                geoid_path=geoid_path,
                extra_tags={"SOURCE_PRODUCT": inp.name, "POLARISATION": pol},
            )
            if flatten or mask_path or lia_path:
                from pygeofetch.sar.rtc import geocode_rtc

                meta = geocode_rtc(
                    radar,
                    geometry,
                    orb,
                    dem_path,
                    out_path,
                    flatten=flatten,
                    mask_output=mask_path,
                    lia_output=lia_path,
                    oversample=oversample,
                    **common,
                )
            else:
                meta = geo.geocode_grd(
                    radar, geometry, orb, dem_path, out_path, **common
                )
        finally:
            shutil.rmtree(work, ignore_errors=True)

        meta.update(orbit_info)
        extras = [p for p in (mask_path, lia_path) if p]
        meta.update(
            {
                "mask": str(mask_path) if mask_path else None,
                "incidence_angle": str(lia_path) if lia_path else None,
            }
        )
        meta.update(
            {
                "dem": str(dem_path),
                "calibration_lut": lut,
                "output_type": output_type,
                "in_db": in_db,
                "noise_removed": tags.get("NOISE_REMOVED"),
            }
        )
        inputs = [("product", inp), ("dem", dem_path)]
        if orbit_file is not None:
            inputs.append(("orbit", orbit_file))
        return _provenance.record(
            ProcessingResult(
                success=True,
                operation="terrain_correct",
                input_path=inp,
                output_path=out_path,
                metadata=meta,
            ),
            "sar.terrain_correct",
            parameters={
                "polarisation": pol,
                "output_type": output_type,
                "in_db": in_db,
                "resolution": resolution,
                "crs": meta["crs"],
                "aoi_bbox": aoi_bbox,
                "remove_noise": remove_noise,
                "orbit": str(orbit),
                "dem_height": meta["dem_height"],
                "oversample": oversample if (flatten or extras) else None,
            },
            inputs=inputs,
            extra_outputs=extras,
            ancillary={
                **orbit_info,
                "calibration_lut": lut,
                "geolocation_grid_check": meta["geolocation_grid_check"],
                "conversion_check_m": meta["conversion_check_m"],
            },
        )

    # ── Multitemporal ────────────────────────────────────────────────────

    @_timed
    def temporal_composite(
        self, inputs, output, method: str = "mean", **kw
    ) -> ProcessingResult:
        """Per-pixel composite over time, in linear power; see
        :func:`pygeofetch.sar.multitemporal.temporal_composite`."""
        from pygeofetch.sar.multitemporal import temporal_composite

        return temporal_composite(inputs, output, method, **kw)

    @_timed
    def quegan_yu(self, inputs, output_dir, window: int = 7, **kw) -> ProcessingResult:
        """Quegan-Yu multitemporal speckle filter; see
        :func:`pygeofetch.sar.multitemporal.quegan_yu`."""
        from pygeofetch.sar.multitemporal import quegan_yu

        return quegan_yu(inputs, output_dir, window=window, **kw)

    @_timed
    def max_extent(self, masks, output, **kw) -> ProcessingResult:
        """Water on any date of a series of flood masks; see
        :func:`pygeofetch.sar.multitemporal.max_extent`."""
        from pygeofetch.sar.multitemporal import max_extent

        return max_extent(masks, output, **kw)

    @_timed
    def persistence(self, masks, output, **kw) -> ProcessingResult:
        """Water frequency over a series of flood masks; see
        :func:`pygeofetch.sar.multitemporal.persistence`."""
        from pygeofetch.sar.multitemporal import persistence

        return persistence(masks, output, **kw)

    # ── Flood classification (v2) ────────────────────────────────────────

    @_timed
    def flood_classify(self, post, output, **kw) -> ProcessingResult:
        """
        Flood classes (not flooded, open flood water, permanent water,
        backscatter increase, no data) from post- and pre-event backscatter,
        with automatic thresholds, dual polarisation and the layover/shadow
        mask; see :func:`pygeofetch.sar.flood.flood_classify`.
        """
        from pygeofetch.sar.flood import flood_classify

        return flood_classify(post, output, **kw)

    # ── Threshold ────────────────────────────────────────────────────────

    @_timed
    def threshold(
        self,
        input: str | Path,
        method: str = "split",
        *,
        input_scale: str | None = None,
        band: int = 1,
        tile: int = 100,
        prior: str = "scene",
        bins: int = 256,
        k: float = 1.0,
        spread: str = "low",
    ) -> ProcessingResult:
        """
        Automatic water/land (or change) threshold of a backscatter raster.

        The threshold is found on dB values; linear power and amplitude
        inputs are converted (scale from ``input_scale`` or the UNITS tag).
        Nodata and NaN are ignored.

        Args:
            method: ``"split"`` (default: only the clearly bimodal tiles,
                    see :func:`pygeofetch.processing.thresholds.split_based`),
                    ``"ki"`` (Kittler-Illingworth minimum error, whole image)
                    ``"otsu"``, or ``"otsu_kstd"`` (Otsu minus ``k``
                    standard deviations; ``spread`` ``"low"`` or ``"image"``,
                    see :func:`pygeofetch.processing.thresholds.otsu_kstd`).
            tile, prior: For ``"split"``: tile size in pixels; ``"scene"``
                    (default) or ``"balanced"`` class proportions.

        Global methods also report ``metadata["bimodality"]``
        (:func:`pygeofetch.processing.thresholds.bimodality`): whether the
        whole image is two separable classes, i.e. whether a global
        threshold is admissible at all.

        Returns a result without an output file: ``metadata["threshold_db"]``
        and the method's diagnostics. If the image holds no two separable
        classes the result fails (``success=False``) rather than falling back
        to a fixed value.
        """
        from pygeofetch.processing import thresholds as _thr

        np = _require_numpy()
        rasterio = _require_rasterio()
        if method not in _thr.METHODS:
            raise ValueError(f"method must be one of {_thr.METHODS}, got {method!r}")
        inp = Path(input)
        scale, scale_source, _ = _resolve_input_scale(inp, input_scale, "threshold")
        with rasterio.open(inp) as src:
            data = src.read(band).astype(np.float64)
            nodata = src.nodata
        valid = np.isfinite(data)
        if nodata is not None and not np.isnan(nodata):
            valid &= data != nodata
        db = (
            data
            if scale == "db"
            else _from_power(_to_power(data, scale, valid, np), "db", np)
        )
        db = np.where(valid, db, np.nan)
        if method == "split":
            res = _thr.split_based(db, tile=tile, prior=prior, bins=bins)
        else:
            res = _thr.threshold(db, method, bins=bins, k=k, spread=spread)
        meta = {
            "threshold_db": res.threshold,
            "method": method,
            "input_scale": scale,
            "input_scale_source": scale_source,
            "n_samples": res.n_samples,
            **res.diagnostics,
        }
        if method != "split":
            b = _thr.bimodality(db, bins=bins)
            meta["bimodality"] = {k_: v for k_, v in b.items() if k_ != "mixture"}
        logger.info("Threshold (%s) of %s: %.2f dB", method, inp.name, res.threshold)
        return ProcessingResult(
            success=True, operation="threshold", input_path=inp, metadata=meta
        )

    # ── Flood Map ────────────────────────────────────────────────────────

    @_timed
    def flood_map(
        self,
        input: str | Path,
        threshold: float = -15.0,
        output: str | None = None,
        reference: str | Path | None = None,
        detect_direction: str = "decrease",
        change_threshold_db: float | None = None,
        align: str = "reproject",
    ) -> ProcessingResult:
        """
        Flood mapping from SAR backscatter via simple threshold or change detection.

        Args:
            input:     SAR raster in dB (VV or VH polarisation).
            threshold: Absolute mode (no ``reference``): backscatter below
                     this many dB = water (typical -15 to -20 dB).
            output:    Output mask (uint8): 1=water, 0=land, 255=nodata. A pixel
                     is nodata if it is NaN/nodata in ``input`` or (change
                     mode) in ``reference``; it is never written as land.
            reference: Optional pre-event reference (dB) for change-based
                     detection. The change is ``reference - input`` in dB,
                     i.e. ``-10*log10(post/pre)`` in linear power.
            change_threshold_db: Change mode only. Minimum backscatter
                     change, in dB, for a pixel to be flagged (a positive
                     number; the direction comes from ``detect_direction``).
                     Example: ``change_threshold_db=3`` flags a 3 dB drop.
                     If omitted in change mode, the legacy rule
                     ``abs(threshold * 0.5)`` is used and a
                     DeprecationWarning is raised (with the default
                     ``threshold=-15`` that is 7.5 dB).
            align:   Change mode only: what to do when ``reference`` is not on
                     the input's grid (CRS, transform and shape are compared).
                     ``"reproject"`` (default) resamples the reference onto
                     the input grid (bilinear, in linear power); ``"strict"``
                     fails instead; ``"shape"`` is the deprecated legacy
                     behaviour (resample to the input's shape with no
                     CRS/transform check, which misregisters offset grids).
            detect_direction: For change detection only. "decrease" (default)
                     flags pixels where backscatter DROPPED — the correct
                     signature for open water (smooth surfaces are
                     near-specular reflectors). "increase" flags pixels
                     where backscatter ROSE — the signature of flooded
                     urban/built-up areas, where water at the base of
                     buildings creates a double-bounce reflection
                     (ground-wall-sensor) stronger than dry ground alone.
                     "both" flags either direction — the most robust
                     choice when an AOI mixes open water and dense urban
                     flooding, since a one-directional
                     threshold structurally cannot detect the other
                     pattern at all, not just detect it poorly.

        Example::

            result = client.sar.flood_map("post_event.tif",
                                           reference="pre_event.tif",
                                           change_threshold_db=3.0,
                                           detect_direction="both")
        """
        np = _require_numpy()
        rasterio = _require_rasterio()

        if align not in ("reproject", "strict", "shape"):
            raise ValueError(
                f"align must be 'reproject', 'strict' or 'shape', got {align!r}"
            )
        if detect_direction not in ("decrease", "increase", "both"):
            raise ValueError(
                f"detect_direction must be 'decrease', 'increase', or "
                f"'both', got {detect_direction!r}"
            )

        if change_threshold_db is not None:
            change_threshold_db = float(change_threshold_db)
            if not np.isfinite(change_threshold_db) or change_threshold_db < 0:
                raise ValueError(
                    "change_threshold_db must be a finite, non-negative number "
                    f"of dB, got {change_threshold_db!r}"
                )

        inp = Path(input)
        out_path = _resolve_output(inp, output, "flood_map")

        data, profile, nodata = self._read(inp)
        valid = np.isfinite(data)
        if nodata is not None:
            valid &= data != float(nodata)

        if reference is not None:
            ref_d, ref_nodata, grid_info = self._reference_on_grid(
                Path(reference), profile, data.shape, align
            )
            # A pixel is only classifiable where BOTH dates are valid.
            ref_valid = np.isfinite(ref_d)
            if ref_nodata is not None:
                ref_valid &= ref_d != float(ref_nodata)
            valid &= ref_valid
            change = ref_d - data  # positive = backscatter dropped (open water)
            if change_threshold_db is None:
                change_threshold = abs(threshold * 0.5)
                warnings.warn(
                    "flood_map: change mode without change_threshold_db uses the "
                    f"legacy rule abs(threshold * 0.5) = {change_threshold:g} dB "
                    f"(threshold={threshold:g}). Pass change_threshold_db "
                    "explicitly; the legacy coupling will be removed.",
                    DeprecationWarning,
                    stacklevel=3,
                )
                threshold_source = "legacy:abs(threshold*0.5)"
            else:
                change_threshold = change_threshold_db
                threshold_source = "change_threshold_db"
            if detect_direction == "decrease":
                water_mask = (change > change_threshold) & valid
            elif detect_direction == "increase":
                water_mask = (change < -change_threshold) & valid
            else:  # "both"
                water_mask = (np.abs(change) > change_threshold) & valid
        else:
            water_mask = (data < threshold) & valid

        # 1 = water, 0 = land, 255 = nodata. Invalid pixels (input or
        # reference nodata/NaN) must never be written as 0 (land).
        result = water_mask.astype(np.uint8)
        result[~valid] = 255
        n_valid = int(np.sum(valid))
        n_water = int(np.sum(water_mask))
        water_pct = 100 * n_water / (n_valid + 1e-10)

        # Write uint8 binary mask — use a clean profile, not float profile
        clean = {
            "driver": "GTiff",
            "dtype": "uint8",
            "count": 1,
            "height": profile.get("height", data.shape[0]),
            "width": profile.get("width", data.shape[1]),
            "crs": profile.get("crs"),
            "transform": profile.get("transform"),
            "nodata": 255,
            "compress": "lzw",
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(out_path, "w", **clean) as dst:
            dst.write(result[None, :, :])

        logger.info("Flood map: %.1f%% water → %s", water_pct, out_path.name)
        metadata: Dict[str, Any] = {
            "threshold_db": threshold,
            "water_pct": round(float(water_pct), 2),
            "water_pixels": n_water,
            "land_pixels": n_valid - n_water,
            "nodata_pixels": int(valid.size - n_valid),
            "nodata_value": 255,
        }
        if reference is not None:
            metadata["detect_direction"] = detect_direction
            metadata["change_threshold_db"] = float(change_threshold)
            metadata["change_threshold_source"] = threshold_source
            metadata["reference_alignment"] = grid_info
            decrease_pct = (
                100
                * np.sum((change > change_threshold) & valid)
                / (np.sum(valid) + 1e-10)
            )
            increase_pct = (
                100
                * np.sum((change < -change_threshold) & valid)
                / (np.sum(valid) + 1e-10)
            )
            metadata["decrease_pct"] = round(float(decrease_pct), 2)
            metadata["increase_pct"] = round(float(increase_pct), 2)

        return _provenance.record(
            ProcessingResult(
                success=True,
                operation="flood_map",
                input_path=inp,
                output_path=out_path,
                metadata=metadata,
            ),
            "sar.flood_map",
            parameters={
                "threshold_db": threshold,
                "detect_direction": detect_direction,
                "change_threshold_db": change_threshold_db,
                "align": align,
            },
            inputs=[("input", inp)]
            + ([("reference", Path(reference))] if reference is not None else []),
            ancillary={"reference_alignment": metadata.get("reference_alignment")},
        )

    def _reference_on_grid(self, ref_path: Path, profile: dict, shape, align: str):
        """Reference band on the input grid: (array, nodata, info)."""
        from pygeofetch.processing.grid import (
            GridMismatchError,
            grid_of,
            read_on_grid,
            same_grid,
        )

        if align == "shape":
            warnings.warn(
                "flood_map(align='shape') resamples the reference to the input's "
                "shape without checking CRS or transform, which silently "
                "misregisters grids that differ. Use align='reproject'.",
                DeprecationWarning,
                stacklevel=4,
            )
            ref_d, _, ref_nodata = self._read(ref_path, ref_shape=shape)
            return ref_d, ref_nodata, {"mode": "shape (legacy, unchecked)"}

        target = grid_of({**profile, "height": shape[0], "width": shape[1]})
        if same_grid(ref_path, target):
            ref_d, _, ref_nodata = self._read(ref_path)
            return ref_d, ref_nodata, {"mode": "same grid"}
        if align == "strict":
            raise GridMismatchError(
                f"flood_map: reference {ref_path.name} is not on the input grid "
                f"({grid_of(ref_path).describe()} vs {target.describe()}). "
                "Collocate it first (client.preprocess.collocate) or pass "
                "align='reproject'."
            )
        try:
            ref_d, info = read_on_grid(
                ref_path, target, resampling="bilinear", input_scale="db"
            )
        except GridMismatchError as exc:
            raise GridMismatchError(
                f"{exc}\nGeoreference both rasters, or pass align='shape' "
                "(deprecated) if they are known to cover the same ground."
            ) from None
        return ref_d, None, {"mode": "reprojected", **info}

    # ── Coherence ────────────────────────────────────────────────────────

    @_timed
    def coherence(
        self,
        image1: str | Path,
        image2: str | Path,
        window: int = 7,
        output: str | None = None,
    ) -> ProcessingResult:
        """
        Interferometric coherence between two co-registered SLC images.
        Coherence = |<s1·s2*>| / sqrt(<|s1|²><|s2|²>)  — range 0 to 1.
        High coherence = stable surface; low = change/decorrelation.

        Args:
            image1, image2: Co-registered complex SLC rasters (float or complex64).
            window:         Estimation window size (default 7).
            output:         Output coherence raster.

        Example::

            result = client.sar.coherence("slc_20260601.tif", "slc_20260613.tif")

        The estimator is the shared one in
        :func:`pygeofetch.utils.sar_math.estimate_interferometric_coherence`.
        """
        np = _require_numpy()
        rasterio = _require_rasterio()

        from pygeofetch.utils.sar_math import estimate_interferometric_coherence

        inp1, inp2 = Path(image1), Path(image2)
        out_path = _resolve_output(inp1, output, "coherence")

        # Complex bands are read directly with rasterio. _safe_read_band
        # casts to real float32, which drops the imaginary part (the phase).
        with rasterio.open(inp1) as src:
            profile = src.profile.copy()
            if src.dtypes[0].startswith("complex"):
                s1 = src.read(1)
            else:
                s1_r, _, _ = _safe_read_band(inp1, band=1)
                s1 = s1_r.astype(np.float32) + 0j

        with rasterio.open(inp2) as src2:
            if src2.dtypes[0].startswith("complex"):
                s2 = src2.read(1)
                if s2.shape != s1.shape:
                    raise ValueError(
                        f"coherence: complex SLC shape mismatch {s1.shape} vs "
                        f"{s2.shape} -- co-register onto the same grid first "
                        f"(resampling a complex raster would corrupt its phase)."
                    )
            else:
                # Resample to s1 shape if needed
                s2_r, _, _ = _safe_read_band(
                    inp2, band=1, out_shape=s1.shape if s1.ndim == 2 else None
                )
                s2 = s2_r.astype(np.float32) + 0j

        coh = estimate_interferometric_coherence(s1, s2, window=window)

        _safe_write_band(coh, profile, out_path, nodata=-1.0)
        mean_coh = float(coh[coh >= 0].mean()) if (coh >= 0).any() else 0.0
        logger.info("Coherence mean=%.3f → %s", mean_coh, out_path.name)
        return _provenance.record(
            ProcessingResult(
                success=True,
                operation="coherence",
                output_path=out_path,
                metadata={"mean_coherence": round(mean_coh, 4), "window": window},
            ),
            "sar.coherence",
            parameters={"window": window},
            inputs=[("image1", inp1), ("image2", inp2)],
            ancillary=None,
        )


# ── Speckle filtering helpers (all operate on linear power) ──────────────────

_SCALES = ("linear", "amplitude", "db")
_SCALE_UNITS = {"linear": "linear power", "amplitude": "amplitude", "db": "dB"}
_UNITS_TO_SCALE = {
    "db": "db",
    "linear power": "linear",
    "linear": "linear",
    "amplitude": "amplitude",
}


def _resolve_input_scale(path: Path, input_scale, op: str):
    """(scale, source, tags) for an op that must know its input domain."""
    tags = _raster_tags(path)
    if input_scale is not None:
        if input_scale not in _SCALES:
            raise ValueError(
                f"input_scale must be one of {_SCALES}, got {input_scale!r}"
            )
        return input_scale, "argument", tags
    units = (tags.get("UNITS") or "").strip().lower()
    if units in _UNITS_TO_SCALE:
        return _UNITS_TO_SCALE[units], "UNITS tag", tags
    if units == "dn":
        raise ValueError(
            f"{op}: {path.name} holds raw DN; calibrate it first, or pass "
            "input_scale explicitly."
        )
    warnings.warn(
        f"{op}({path.name!r}): input scale unknown (no UNITS tag), treating "
        "values as linear power. Pass input_scale='linear', 'amplitude' or "
        "'db'; guessing will become an error.",
        DeprecationWarning,
        stacklevel=4,
    )
    return "linear", "assumed (no UNITS tag)", tags


def _to_power(data, scale, valid, np):
    with np.errstate(over="ignore", invalid="ignore"):
        if scale == "db":
            p = np.power(10.0, data.astype(np.float64) / 10.0)
        elif scale == "amplitude":
            p = data.astype(np.float64) ** 2
        else:
            p = data.astype(np.float64)
    return np.where(valid, p, np.nan)


def _from_power(p, scale, np):
    with np.errstate(divide="ignore", invalid="ignore"):
        if scale == "db":
            return np.where(p > 0, 10.0 * np.log10(p), np.nan)
        if scale == "amplitude":
            return np.sqrt(np.maximum(p, 0.0))
        return p


def _local_moments(work, valid, size, ndimage, np):
    """Nodata-aware local mean and variance (normalized convolution).

    Invalid pixels get zero weight; the weights are renormalized by the
    number of valid pixels in each window. The image border is treated the
    same way (pixels outside the image do not exist), so border windows use
    only in-image valid pixels.
    """
    v = valid.astype(np.float64)
    x = np.where(valid, work, 0.0)
    n = ndimage.uniform_filter(v, size=size, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = ndimage.uniform_filter(x, size=size, mode="constant") / n
        sq = ndimage.uniform_filter(x * x, size=size, mode="constant") / n
    var = np.maximum(sq - mean * mean, 0.0)
    return mean, var


def _speckle_filter(power, valid, name, window, num_looks, damping, ndimage, np):
    """Filter linear power with the published filter forms (see despeckle)."""
    if name not in ("boxcar", "lee", "enhanced_lee", "frost", "gamma"):
        raise ValueError(
            f"Unknown SAR filter: {name!r}. "
            "Choose from: lee, enhanced_lee, frost, gamma, boxcar"
        )
    work = np.where(valid, power, 0.0)
    mean, var = _local_moments(work, valid, window, ndimage, np)
    if name == "boxcar":
        return mean

    L = float(num_looks)
    cu2 = 1.0 / L
    cmax2 = 1.0 + 2.0 / L
    pos = mean > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        ci2 = np.where(pos, var / (mean * mean), 0.0)
    homogeneous = ci2 <= cu2
    heterogeneous = ci2 >= cmax2

    if name == "lee":
        with np.errstate(divide="ignore", invalid="ignore"):
            w = np.where(ci2 > 0, 1.0 - cu2 / ci2, 0.0)
        w = np.clip(w, 0.0, 1.0)
        return mean + w * (work - mean)

    if name == "enhanced_lee":
        ci, cu, cmax = np.sqrt(ci2), np.sqrt(cu2), np.sqrt(cmax2)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            w = np.exp(-damping * (ci - cu) / (cmax - ci))
        mid = mean * w + work * (1.0 - w)
        return np.where(homogeneous, mean, np.where(heterogeneous, work, mid))

    if name == "gamma":
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = (1.0 + cu2) / (ci2 - cu2)
            b = alpha - L - 1.0
            mid = (
                b * mean + np.sqrt(mean * mean * b * b + 4.0 * alpha * L * work * mean)
            ) / (2.0 * alpha)
        return np.where(homogeneous, mean, np.where(heterogeneous, work, mid))

    # frost: per-pixel exponential kernel exp(-K * Ci² * |t|), nodata-aware
    half = window // 2
    h, w_ = work.shape
    pad_v = np.pad(valid, half, mode="constant", constant_values=False)
    pad_x = np.pad(work, half, mode="constant", constant_values=0.0)
    k = damping * ci2
    num = np.zeros_like(work)
    den = np.zeros_like(work)
    for dy in range(-half, half + 1):
        for dx in range(-half, half + 1):
            shifted_v = pad_v[half + dy : half + dy + h, half + dx : half + dx + w_]
            shifted_x = pad_x[half + dy : half + dy + h, half + dx : half + dx + w_]
            wt = np.exp(-k * np.hypot(dy, dx)) * shifted_v
            num += wt * shifted_x
            den += wt
    with np.errstate(divide="ignore", invalid="ignore"):
        return num / den


def _speckle_filter_legacy(power, valid, name, window, num_looks, ndimage, np):
    """Pre-2.8.0 filter formulas (despeckle(legacy=True)), nodata-aware."""
    work = np.where(valid, power, 0.0)
    if name == "boxcar":
        mean, _ = _local_moments(work, valid, window, ndimage, np)
        return mean

    mean, var = _local_moments(work, valid, window, ndimage, np)
    if name == "lee":
        weight = var / (var + mean**2 / (num_looks + 1e-10) + 1e-10)
        return mean + weight * (work - mean)
    if name == "enhanced_lee":
        cv_local = np.sqrt(var) / (mean + 1e-10)
        cv_thresh = 1.0 / np.sqrt(num_looks + 1e-10)
        weight = np.where(
            cv_local <= cv_thresh,
            0.0,
            np.where(
                cv_local > 3 * cv_thresh,
                1.0,
                (cv_local - cv_thresh) / (2 * cv_thresh + 1e-10),
            ),
        )
        return (1 - weight) * mean + weight * work
    if name == "frost":
        cv = np.sqrt(var) / (mean + 1e-10)
        sigma = window / (2 * (1 + np.nanmean(cv[valid])) + 1e-10)
        sigma = max(float(sigma), 0.1)
        v = valid.astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            smoothed = ndimage.gaussian_filter(work, sigma=sigma, mode="constant") / (
                ndimage.gaussian_filter(v, sigma=sigma, mode="constant")
            )
        alpha = np.exp(-cv * window)
        return alpha * work + (1 - alpha) * smoothed
    if name == "gamma":
        b = (var - mean**2 / (num_looks + 1e-10)) / (
            var + mean**2 / (num_looks + 1e-10) + 1e-10
        )
        b = np.clip(b, 0, 1)
        return mean + b * (work - mean)
    raise ValueError(
        f"Unknown SAR filter: {name!r}. "
        "Choose from: lee, enhanced_lee, frost, gamma, boxcar"
    )
