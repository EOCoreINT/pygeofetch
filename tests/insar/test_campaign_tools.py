"""Tests for pygeofetch.insar.archive, .nisar, .mapgrid, SLCExtractor.locate, InterferogramResult.terrain_lonlat,
the restricted geometry unpickler and account masking. Synthetic data only."""

from __future__ import annotations

import json
import os
import pickle
import random
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pygeofetch.insar import archive
from pygeofetch.insar.archive import (
    S1Product,
    inventory_archives,
    one_per_date,
    plan_batches,
    plan_pairs,
    relative_orbit,
    safe_delete,
    select_track,
)
from pygeofetch.insar.mapgrid import MapGrid, aliasing_limit_m_per_yr

S1A = "S1A_IW_SLC__1SDV_20260617T135012_20260617T135039_059731_076A3F_1C2B"
S1C = "S1C_IW_SLC__1SDV_20260623T135001_20260623T135028_008123_00F1A2_9D0E"


def _manifest(track: int) -> bytes:
    return (
        f'<xfdu><metadataSection><safe:orbitReference><safe:relativeOrbitNumber type="start">{track}'
        f"</safe:relativeOrbitNumber></safe:orbitReference></metadataSection></xfdu>"
    ).encode()


def _fake_zip(path: Path, track: int, members: dict | None = None) -> Path:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as z:
        z.writestr(f"{path.stem}.SAFE/manifest.safe", _manifest(track))
        for name, data in (members or {}).items():
            z.writestr(f"{path.stem}.SAFE/{name}", data)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# names and tracks
# ---------------------------------------------------------------------------------------------------------------------
def test_parse_product_name():
    p = S1Product.parse(f"/data/{S1A}.zip")
    assert (
        p.satellite,
        p.mode,
        p.product_type,
        p.polarisation,
        p.date,
        p.absolute_orbit,
    ) == ("S1A", "IW", "SLC", "DV", "2026-06-17", 59731)
    assert p.track == (59731 - 73) % 175 + 1
    assert S1Product.parse("not_a_product.zip") is None


def test_relative_orbit_only_for_1a_1b():
    assert relative_orbit("S1A", 73) == 1 and relative_orbit("S1B", 27 + 174) == 175
    assert relative_orbit("S1C", 8123) is None and S1Product.parse(S1C).track is None


def test_viz_relative_orbit_no_longer_guesses_for_1c():
    from pygeofetch.viz.insar import relative_orbit as viz_ro

    assert viz_ro(S1A) == S1Product.parse(S1A).track
    assert viz_ro(S1C) is None  # used to apply the Sentinel-1B offset
    assert viz_ro("") is None


# ---------------------------------------------------------------------------------------------------------------------
# archives on disk
# ---------------------------------------------------------------------------------------------------------------------
def test_inventory_reads_track_from_manifest_and_flags_broken(tmp_path):
    good = _fake_zip(tmp_path / f"{S1A}.zip", 71)
    c = (
        _fake_zip(tmp_path / "sub" / f"{S1C}.zip", 71)
        if (tmp_path / "sub").mkdir() is None
        else None
    )
    broken = (
        tmp_path
        / "S1A_IW_SLC__1SDV_20260629T135012_20260629T135039_059906_077000_AAAA.zip"
    )
    broken.write_bytes(good.read_bytes()[:100])  # interrupted download
    os.symlink(
        good, tmp_path / "sub" / "link.zip"
    )  # same file twice: listed once (and the name does not match)
    inv = inventory_archives([tmp_path, tmp_path / "sub", tmp_path / "missing"])
    by_name = {a.name: a for a in inv}
    assert len(inv) == 3
    assert by_name[S1A].track == 71 and by_name[S1A].valid
    assert (
        by_name[S1C].track == 71 and by_name[S1C].satellite == "S1C"
    )  # 1C: only the manifest knows
    assert not by_name[broken.stem].valid
    assert c is not None


def test_one_per_date_prefers_the_covering_archive(tmp_path):
    a = _fake_zip(
        tmp_path / f"{S1A}.zip", 71, {"pad.bin": b"x" * 5000}
    )  # larger, does not cover
    b_name = S1A.replace("135012_20260617T135039", "135037_20260617T135104")
    b = _fake_zip(tmp_path / f"{b_name}.zip", 71)
    inv = inventory_archives([tmp_path])
    assert one_per_date(inv, 71)["2026-06-17"].path == a  # without covers: the largest
    assert one_per_date(inv, 71, covers=lambda p: p == b)["2026-06-17"].path == b
    assert one_per_date(inv, 12) == {}


# ---------------------------------------------------------------------------------------------------------------------
# search results
# ---------------------------------------------------------------------------------------------------------------------
def _item(day, track, direction, lon0=-118.6, name="S1A_x"):
    geom = {
        "type": "Polygon",
        "coordinates": [
            [
                (lon0, 33.5),
                (lon0 + 0.5, 33.5),
                (lon0 + 0.5, 34.0),
                (lon0, 34.0),
                (lon0, 33.5),
            ]
        ],
    }
    return SimpleNamespace(
        id=f"{name}_{day}.SAFE",
        datetime=f"2026-06-{day:02d}T13:50:00Z",
        geometry=geom,
        properties={"relativeOrbit": track, "flightDirection": direction},
    )


def test_select_track_picks_most_dates_and_best_coverage():
    bbox = (-118.405, 33.715, -118.315, 33.785)
    items = [_item(d, 71, "ASCENDING") for d in (5, 17, 29)] + [
        _item(d, 166, "ASCENDING") for d in (10, 22)
    ]
    items.append(
        _item(17, 71, "ASCENDING", lon0=-118.36, name="partial")
    )  # same date, covers less
    items.append(_item(29, 71, "ASCENDING", lon0=-119.5, name="elsewhere"))
    items.append(
        _item(3, 71, "ASCENDING", lon0=-118.37, name="edge")
    )  # only partial cover on this date
    sel = select_track(items, "ascending", bbox)
    assert sel.track == 71 and sel.dates == ["2026-06-05", "2026-06-17", "2026-06-29"]
    assert archive.item_name(sel.items["2026-06-17"]).startswith("S1A_x")
    assert list(sel.low_coverage) == ["2026-06-03"]
    assert select_track(items, "DESCENDING", bbox).track is None
    assert archive.track_date_counts(items)[("ASCENDING", 71)] == 4


# ---------------------------------------------------------------------------------------------------------------------
# pairs and batches
# ---------------------------------------------------------------------------------------------------------------------
def _dates(n, seed):
    rng = random.Random(seed)
    d0 = datetime(2026, 6, 5)
    days = sorted(rng.sample(range(0, 200, 6), n))
    return [(d0 + timedelta(days=k)).strftime("%Y-%m-%d") for k in days], rng


def test_plan_pairs_modes():
    dates = ["2026-06-05", "2026-06-11", "2026-06-17", "2026-06-23", "2026-06-29"]
    sats = {d: ("S1A" if i % 2 == 0 else "S1C") for i, d in enumerate(dates)}
    same = plan_pairs(dates, sats, "same_satellite", n_same=1)
    assert same == [
        ("2026-06-05", "2026-06-17"),
        ("2026-06-11", "2026-06-23"),
        ("2026-06-17", "2026-06-29"),
    ]
    assert len(plan_pairs(dates, sats, "neighbours", n_any=2)) == 7
    assert set(same) <= set(plan_pairs(dates, sats, "both", n_same=1, n_any=1))
    assert all(
        (np.datetime64(b) - np.datetime64(a)).astype(int) <= 6
        for a, b in plan_pairs(dates, sats, "neighbours", n_any=4, max_days=6)
    )
    with pytest.raises(ValueError):
        plan_pairs(dates, sats, "all")


@pytest.mark.parametrize("seed", range(8))
def test_batches_cover_every_pair_once_and_keep_what_later_batches_need(seed):
    dates, rng = _dates(25, seed)
    sats = {d: rng.choice(["S1A", "S1C"]) for d in dates}
    pairs = plan_pairs(dates, sats, "both", n_same=2, n_any=2)
    batches = plan_batches(pairs, dates_per_batch=rng.randint(1, 9))
    flat = [p for b in batches for p in b.pairs]
    assert sorted(flat) == sorted(pairs) and len(flat) == len(set(flat))
    for i, b in enumerate(batches):
        later = {d for bb in batches[i + 1 :] for p in bb.pairs for d in p}
        assert set(b.needed_later) == set(b.dates) & later
        assert set(b.dates) == {d for p in b.pairs for d in p}


# ---------------------------------------------------------------------------------------------------------------------
# disk
# ---------------------------------------------------------------------------------------------------------------------
def test_safe_delete_refuses_outside_protected_links_and_folders(tmp_path):
    allowed, other = tmp_path / "downloads", tmp_path / "drive"
    allowed.mkdir()
    other.mkdir()
    f, keep, out = allowed / "a.zip", allowed / "keep.zip", other / "scene.zip"
    for p in (f, keep, out):
        p.write_bytes(b"x")
    os.symlink(out, allowed / "link.zip")
    assert not safe_delete(out, [allowed])  # outside the allowed folder
    assert not safe_delete(
        allowed / "link.zip", [allowed]
    )  # a link (its target is elsewhere)
    assert not safe_delete(keep, [allowed], protected=[str(keep)])
    assert not safe_delete(allowed, [tmp_path])  # never a directory
    assert safe_delete(f, [allowed]) and not f.exists()
    assert out.exists() and keep.exists()
    assert archive.free_space_gb(tmp_path / "not" / "yet") > 0


# ---------------------------------------------------------------------------------------------------------------------
# locating a point in a sub-swath
# ---------------------------------------------------------------------------------------------------------------------
def _gcp_tiff(lon0, lat0, shape=(400, 300)) -> bytes:
    import rasterio
    from rasterio.control import GroundControlPoint
    from rasterio.io import MemoryFile

    gcps = [
        GroundControlPoint(
            row=r, col=c, x=lon0 + c * 1e-3 + r * 2e-5, y=lat0 - r * 1e-3
        )
        for r in np.linspace(0, shape[0] - 1, 6)
        for c in np.linspace(0, shape[1] - 1, 6)
    ]
    with MemoryFile() as mem:
        with mem.open(
            driver="GTiff", width=shape[1], height=shape[0], count=1, dtype="uint8"
        ) as ds:
            ds.gcps = (gcps, rasterio.crs.CRS.from_epsg(4326))
        return mem.read()


def test_locate_and_swath_containing(tmp_path):
    from pygeofetch.insar import SLCExtractor

    members = {
        f"measurement/s1a-iw{k}-slc-vv-20260617t135012-20260617t135039-059731-076a3f-00{k}.tiff": _gcp_tiff(
            -118.6 + 0.25 * (k - 1), 34.0
        )
        for k in (1, 2)
    }
    z = _fake_zip(tmp_path / f"{S1A}.zip", 71, members)
    ex = SLCExtractor(polarisation="VV")
    locs = {loc.swath: loc for loc in ex.locate(z, -118.30, 33.85)}
    assert set(locs) == {"IW1", "IW2"}
    # lon = lon0 + col*1e-3 + row*2e-5, lat = 34 - row*1e-3: at (-118.30, 33.85) IW2 has row 150, col 47; IW1 col 297
    assert (
        locs["IW2"].inside
        and abs(locs["IW2"].col - 47) < 0.01
        and abs(locs["IW2"].row - 150) < 0.01
    )
    assert ex.swath_containing(z, -118.30, 33.85) == "IW2"
    assert ex.covers(z, -118.30, 33.85) and not ex.covers(z, -110.0, 33.85)
    assert not ex.covers(tmp_path / "missing.zip", -118.3, 33.85)


# ---------------------------------------------------------------------------------------------------------------------
# NISAR GUNW
# ---------------------------------------------------------------------------------------------------------------------
BBOX = (-118.405, 33.715, -118.315, 33.785)


def _truth(x, y, x0):
    return (x - x0) / 3000.0 * 2 * np.pi


def _gunw(
    folder: Path, d1: str, d2: str, track=71, direction="A", frame=9, pol="HH"
) -> Path:
    h5py = pytest.importorskip("h5py")
    from pyproj import Transformer

    to = Transformer.from_crs("EPSG:4326", "EPSG:32611", always_xy=True)
    x0, y0 = to.transform(BBOX[0] - 0.02, BBOX[3] + 0.02)
    x1, y1 = to.transform(BBOX[2] + 0.02, BBOX[1] - 0.02)
    x, y = np.arange(x0, x1, 20.0), np.arange(y0, y1, -20.0)
    X, Y = np.meshgrid(x, y)
    name = (
        f"NISAR_L2_PR_GUNW_003_{track:03d}_{direction}_{frame:03d}_4020_{pol}_{d1}T013000_{d1}T013010_"
        f"{d2}T013000_{d2}T013010_X05007_N_P_J_001.h5"
    )
    with h5py.File(folder / name, "w") as f:
        g = f.create_group("science/LSAR/GUNW/grids/frequencyA")
        g["centerFrequency"] = 1.2425e9
        w = g.create_group("wrappedInterferogram")
        w["xCoordinates"], w["yCoordinates"] = x, y
        w.create_dataset("projection", data=32611).attrs["epsg_code"] = 32611
        ifg = np.exp(1j * _truth(X, Y, x0)).astype(np.complex64)
        ifg[:, :3] = 0  # no-data columns
        w.create_group(pol)["wrappedInterferogram"] = ifg
        w[pol]["coherenceMagnitude"] = np.full(ifg.shape, 0.7, np.float32)
    return folder / name


def test_gunw_names_and_selection(tmp_path):
    from pygeofetch.insar.nisar import GUNWName, select_gunw

    files = [
        _gunw(tmp_path, "20260617", "20260629"),
        _gunw(tmp_path, "20260629", "20260711"),
        _gunw(tmp_path, "20260617", "20260629", track=150, direction="D", frame=44),
    ]
    g = GUNWName.parse(files[0])
    assert (
        g.track,
        g.direction,
        g.frame,
        g.reference_date,
        g.secondary_date,
        g.days,
    ) == (71, "A", 9, "2026-06-17", "2026-06-29", 12)
    assert GUNWName.parse("S1A_something.h5") is None
    assert select_gunw(files, "ASCENDING") == (
        (71, 9),
        sorted(files[:2], key=lambda p: p.name),
    )
    assert select_gunw(files, "D", 150, 44)[1] == [files[2]]
    assert select_gunw(files[:2], "D") == (None, [])


def test_read_gunw_wrapped_and_bin(tmp_path):
    from pyproj import Transformer

    from pygeofetch.insar.nisar import read_gunw_wrapped

    f = _gunw(tmp_path, "20260617", "20260629")
    w = read_gunw_wrapped(f, BBOX)
    assert (
        w.polarisation == "HH"
        and w.epsg == 32611
        and abs(w.wavelength_m - 0.2413) < 1e-3
    )
    assert w.phase.shape == w.lon.shape == w.coherence.shape
    assert (
        BBOX[0] - 0.003 < w.lon.min() and w.lon.max() < BBOX[2] + 0.003
    )  # the UTM rectangle enclosing the box
    grid = MapGrid(BBOX, 60.0)
    g = grid.bin(w, sign=-1)
    assert g["phase"].shape == grid.shape and not np.isnan(g["phase"]).any()
    assert np.nanmin(g["phase_coherence"]) > 0.9
    to = Transformer.from_crs("EPSG:4326", "EPSG:32611", always_xy=True)
    x0, _ = to.transform(BBOX[0] - 0.02, BBOX[3] + 0.02)
    glon, glat = grid.mesh()
    gx, gy = to.transform(glon, glat)
    err = np.angle(
        np.exp(1j * (g["phase"] + _truth(gx, gy, x0)))
    )  # sign -1: binned = -truth
    assert np.abs(err).max() < 0.05
    with pytest.raises(ValueError):
        read_gunw_wrapped(f, BBOX, polarisation="VV")
    with pytest.raises(ValueError):
        read_gunw_wrapped(f, (10.0, 50.0, 10.1, 50.1))


# ---------------------------------------------------------------------------------------------------------------------
# map grid
# ---------------------------------------------------------------------------------------------------------------------
def test_map_grid_binning_and_extent():
    grid = MapGrid((10.0, 50.0, 10.1, 50.05), 100.0)
    assert (
        grid.extent[0] == 10.0
        and grid.extent[3] == 50.05
        and grid.extent[1] >= 10.1
        and grid.extent[2] <= 50.0
    )
    lon = np.array([10.0001, 10.0002, 10.05, 11.0, np.nan])
    lat = np.array([50.0499, 50.0498, 50.02, 50.02, 50.02])
    g = grid.bin(
        {
            "phase": np.array([3.1, -3.1, 1.0, 0.0, 0.0]),
            "coherence": np.array([0.2, 0.4, 0.9, 1, 1]),
            "lon": lon,
            "lat": lat,
        }
    )
    assert g["n"].sum() == 3 and g["n"][0, 0] == 2
    assert (
        abs(abs(g["phase"][0, 0]) - np.pi) < 1e-6
    )  # +3.1 and -3.1 average to pi, not 0
    assert abs(g["coherence"][0, 0] - 0.3) < 1e-12
    assert np.isnan(g["phase"][-1, -1])
    flipped = grid.bin(
        {
            "phase": np.array([1.0]),
            "coherence": np.array([1.0]),
            "lon": lon[2:3],
            "lat": lat[2:3],
        },
        -1,
    )
    assert (
        abs(np.nanmax(flipped["phase"]) + 1.0) < 1e-12
        or abs(np.nanmin(flipped["phase"]) + 1.0) < 1e-12
    )
    with pytest.raises(ValueError):
        grid.bin(
            {
                "phase": np.zeros(2),
                "coherence": np.zeros(3),
                "lon": np.zeros(2),
                "lat": np.zeros(2),
            }
        )
    with pytest.raises(ValueError):
        MapGrid((1, 1, 0, 2), 10)


def test_aliasing_limit():
    assert abs(aliasing_limit_m_per_yr(0.05546576, 12) - 0.422) < 1e-3
    assert abs(aliasing_limit_m_per_yr(0.2413, 12) - 1.836) < 1e-3
    with pytest.raises(ValueError):
        aliasing_limit_m_per_yr(0.05, 0)


# ---------------------------------------------------------------------------------------------------------------------
# saved interferogram: restricted unpickler, terrain_lonlat, interferogram_pixels
# ---------------------------------------------------------------------------------------------------------------------
def _geometry(shape=(20, 30)):
    from pygeofetch.insar.annotation import SLCGeometry
    from pygeofetch.insar.radar_geometry import GeometryNodes, PixelFrame

    rows, cols = np.linspace(0, shape[0] - 1, 5), np.linspace(0, shape[1] - 1, 6)
    R, C = np.meshgrid(rows, cols, indexing="ij")
    vals = {
        "lon": 10.0 + C * 1e-3,
        "lat": 50.0 - R * 1e-3,
        "dlon_dh": np.full(R.shape, -2e-6),
        "dlat_dh": np.zeros(R.shape),
    }
    for k in ("phase_flat", "k1", "k2", "theta_deg", "range_m"):
        vals[k] = np.zeros(R.shape)
    t0 = datetime(2026, 6, 17, 13, 50)
    slc = SLCGeometry(
        first_line_time=t0,
        azimuth_time_interval_s=2e-3,
        near_range_time_s=5e-3,
        range_sampling_rate_hz=6.4e7,
        n_lines=100,
        n_columns=100,
        burst_azimuth_times=[t0, t0 + timedelta(seconds=2.7)],
        lines_per_burst=50,
    )
    g = GeometryNodes(
        shape=shape,
        rows=rows,
        cols=cols,
        values=vals,
        wavelength_m=0.05546576,
        frame=PixelFrame(shape=shape, geometry=slc),
    )
    g.dense("lon")  # caches a scipy spline, as a geometry used before saving would
    return g


def _saved_pair(folder: Path, geometry, payload: bytes | None = None) -> Path:
    import rasterio

    folder.mkdir(parents=True)
    shape = geometry.shape
    for name in ("coherence.tif", "amplitude.tif"):
        with rasterio.open(
            folder / name,
            "w",
            driver="GTiff",
            width=shape[1],
            height=shape[0],
            count=1,
            dtype="float32",
        ) as ds:
            ds.write(np.full((1, *shape), 0.5, np.float32))
    np.save(
        folder / "interferogram_complex.npy",
        np.exp(1j * np.linspace(0, 1, shape[0] * shape[1]))
        .reshape(shape)
        .astype(np.complex64),
    )
    (folder / "geometry.pkl").write_bytes(
        payload if payload is not None else pickle.dumps(geometry, protocol=4)
    )
    (folder / "result.json").write_text(
        json.dumps(
            {
                "has_geometry": True,
                "reference_date": "2026-06-17",
                "secondary_date": "2026-06-29",
            }
        )
    )
    return folder


def _dem(path: Path, height: float = 100.0):
    import rasterio
    from rasterio.transform import from_origin

    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=200,
        height=200,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(9.95, 50.05, 0.001, 0.001),
    ) as ds:
        ds.write(np.full((1, 200, 200), height, np.float32))
    return path


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo should-not-run",))


def test_load_uses_restricted_unpickler(tmp_path):
    from pygeofetch.insar import InterferogramResult

    g = _geometry()
    res = InterferogramResult.load(_saved_pair(tmp_path / "good", g))
    assert res.geometry.shape == g.shape and np.allclose(
        res.geometry.dense("lon"), g.dense("lon")
    )
    bad = _saved_pair(tmp_path / "bad", g, payload=pickle.dumps(_Evil()))
    with pytest.raises(
        pickle.UnpicklingError, match="posix.system|nt.system|os.system"
    ):
        InterferogramResult.load(bad)


def test_terrain_lonlat_and_interferogram_pixels(tmp_path):
    from pygeofetch.insar import InterferogramResult, interferogram_pixels

    g = _geometry()
    folder = _saved_pair(tmp_path / "pair", g)
    dem = _dem(tmp_path / "dem.tif", 100.0)
    lon, lat = InterferogramResult.load(folder).terrain_lonlat(dem)
    assert lon.shape == g.shape
    assert np.allclose(lon, g.dense("lon", dtype=np.float64) - 2e-6 * 100.0, atol=1e-9)
    assert np.allclose(lat, g.dense("lat", dtype=np.float64), atol=1e-9)
    px = interferogram_pixels(folder, dem)
    assert (
        set(px) == {"phase", "coherence", "lon", "lat", "wavelength_m"}
        and px["phase"].shape == g.shape
    )
    assert MapGrid((10.0, 49.98, 10.03, 50.0), 50.0).bin(px)["n"].sum() > 0
    no_geom = InterferogramResult.load(folder)
    no_geom.geometry = None
    with pytest.raises(ValueError):
        no_geom.terrain_lonlat(dem)


# ---------------------------------------------------------------------------------------------------------------------
# account names in logs
# ---------------------------------------------------------------------------------------------------------------------
def test_account_names_are_masked():
    from pygeofetch.core.logging import _redact, mask_account

    assert mask_account("samuel.example@gmail.com") == "s***@***"
    assert mask_account("myuser") == "m***" and mask_account("") == "***"
    out = _redact(
        "Authenticated with Copernicus Data Space as 'first.last@example.org'"
    )
    assert "example" not in out and "f***@***" in out
