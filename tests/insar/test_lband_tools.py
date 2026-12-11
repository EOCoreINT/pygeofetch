"""Tests for pygeofetch.utils.remote_zip, pygeofetch.insar.alos2 and pygeofetch.insar.geocoded (synthetic data
only: a local HTTP server with range requests and redirects, fake ALOS-2 granules, geocoded products on disk)."""

from __future__ import annotations

import io
import re
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from pygeofetch.insar import alos2
from pygeofetch.insar.geocoded import read_geocoded_pair
from pygeofetch.insar.mapgrid import MapGrid
from pygeofetch.utils.remote_zip import (
    RemoteFile,
    fetch_remote_zip_members,
    list_remote_zip,
)

G1 = "ALOS2481372640-230712-WBDR1.1__D"


# ---------------------------------------------------------------------------------------------------------------------
# a server like ASF: /files/<name> redirects to /signed/<name>?sig=..., which answers range requests
# ---------------------------------------------------------------------------------------------------------------------
class _Server:
    def __init__(self, files: dict, ranges: bool = True):
        self.files, self.ranges, self.signed_hits, self.requests, self.min_sig = (
            files,
            ranges,
            0,
            [],
            0,
        )
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                outer.requests.append((self.path, self.headers.get("Range")))
                path = self.path.split("?", 1)[0]
                if path.startswith("/files/"):
                    self.send_response(302)
                    self.send_header(
                        "Location", f"/signed/{path[7:]}?sig={len(outer.requests)}"
                    )
                    self.end_headers()
                    return
                name = path[len("/signed/") :]
                data = outer.files.get(name)
                if data is None:
                    self.send_error(404)
                    return
                outer.signed_hits += 1
                if int(self.path.rsplit("sig=", 1)[1]) < outer.min_sig:
                    self.send_error(403)  # an old signature: expired
                    return
                rng = self.headers.get("Range")
                if rng and outer.ranges:
                    a, b = (
                        int(x) for x in re.match(r"bytes=(\d+)-(\d+)", rng).groups()
                    )
                    chunk = data[a : b + 1]
                    self.send_response(206)
                    self.send_header(
                        "Content-Range", f"bytes {a}-{a + len(chunk) - 1}/{len(data)}"
                    )
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def _granule_zip() -> bytes:
    buf = io.BytesIO()
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(
            f"{G1}/VOL-ALOS2481372640-230712-WBDR1.1__D",
            b"vol" * 10,
            compress_type=zipfile.ZIP_STORED,
        )
        z.writestr(
            f"{G1}/LED-ALOS2481372640-230712-WBDR1.1__D",
            b"led" * 1000,
            compress_type=zipfile.ZIP_DEFLATED,
        )
        z.writestr(
            f"{G1}/TRL-ALOS2481372640-230712-WBDR1.1__D",
            b"trl",
            compress_type=zipfile.ZIP_STORED,
        )
        for pol in ("HH", "HV"):
            for f in range(1, 6):
                z.writestr(
                    f"{G1}/IMG-{pol}-ALOS2481372640-230712-WBDR1.1__D-F{f}",
                    rng.integers(0, 255, 300_000, dtype=np.uint8).tobytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
        z.writestr(f"{G1}/summary.txt", b"x", compress_type=zipfile.ZIP_STORED)
    return buf.getvalue()


@pytest.fixture()
def server():
    s = _Server({f"{G1}.zip": _granule_zip()})
    yield s
    s.close()


def test_remote_zip_lists_and_fetches_only_what_is_asked(server, tmp_path):
    import requests

    url = f"{server.url}/files/{G1}.zip"
    members = list_remote_zip(url, requests.Session())
    assert len(members) == 14
    n_before = len(server.requests)
    rep = fetch_remote_zip_members(
        url, tmp_path, lambda n: n.endswith("-F2") and "-HH-" in n
    )
    assert [p.name for p in rep.fetched] == [
        "IMG-HH-ALOS2481372640-230712-WBDR1.1__D-F2"
    ]
    data = zipfile.ZipFile(io.BytesIO(server.files[f"{G1}.zip"])).read(
        f"{G1}/IMG-HH-ALOS2481372640-230712-WBDR1.1__D-F2"
    )
    assert rep.fetched[0].read_bytes() == data
    assert (
        sum(1 for p, _ in server.requests[n_before:] if p.startswith("/files/")) == 1
    )  # resolved once
    again = fetch_remote_zip_members(
        url, tmp_path, lambda n: n.endswith("-F2") and "-HH-" in n
    )
    assert again.fetched == [] and len(again.skipped) == 1
    with pytest.raises(ValueError, match="exceeds"):
        fetch_remote_zip_members(
            url,
            tmp_path / "b",
            lambda n: n.startswith(f"{G1}/IMG"),
            max_bytes=1_000_000,
        )
    assert not list((tmp_path).rglob("*.part"))


def test_remote_zip_refuses_servers_without_ranges_and_unsafe_members(tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("ok.txt", b"fine")
        z.writestr("../evil.txt", b"no")
    s = _Server({"a.zip": buf.getvalue()}, ranges=False)
    try:
        with pytest.raises(OSError, match="range requests"):
            list_remote_zip(f"{s.url}/files/a.zip")
        s.ranges = True
        with pytest.raises(ValueError, match="refusing"):
            fetch_remote_zip_members(f"{s.url}/files/a.zip", tmp_path, lambda n: True)
        assert (
            not (tmp_path.parent / "evil.txt").exists()
            and not (tmp_path / "ok.txt").exists()
        )
    finally:
        s.close()


def test_remote_zip_detects_corrupt_member(tmp_path):
    data = bytearray(_granule_zip())
    z = zipfile.ZipFile(io.BytesIO(bytes(data)))
    info = z.getinfo(
        f"{G1}/VOL-ALOS2481372640-230712-WBDR1.1__D"
    )  # stored: flip one payload byte
    off = info.header_offset + 30 + len(info.filename.encode()) + len(info.extra)
    data[off] ^= 0xFF
    s = _Server({"g.zip": bytes(data)})
    try:
        with pytest.raises(zipfile.BadZipFile):
            fetch_remote_zip_members(
                f"{s.url}/files/g.zip", tmp_path, lambda n: "VOL-" in n
            )
        assert not any(
            p.suffix != ".part" and p.is_file() for p in tmp_path.rglob("VOL-*")
        )
    finally:
        s.close()


def test_expired_signed_address_is_resolved_again(server):
    data = server.files[f"{G1}.zip"]
    f = RemoteFile(f"{server.url}/files/{G1}.zip", chunk_size=1024)
    assert f.read(10) == data[:10]
    server.min_sig = (
        len(server.requests) + 1
    )  # every signature handed out so far has expired
    f.seek(50_000)
    assert f.read(20) == data[50_000:50_020]
    assert sum(1 for p, _ in server.requests if p.startswith("/files/")) == 2


def test_remote_file_reads_like_a_file(server):
    data = server.files[f"{G1}.zip"]
    f = RemoteFile(f"{server.url}/files/{G1}.zip", chunk_size=4096)
    assert f.size == len(data)
    f.seek(-100, 2)
    assert f.read() == data[-100:]
    f.seek(10)
    assert f.read(5) == data[10:15] and f.tell() == 15


# ---------------------------------------------------------------------------------------------------------------------
# ALOS-2 granules, tracks and pairs
# ---------------------------------------------------------------------------------------------------------------------
def _poly(w, s, e, n):
    return {
        "type": "Polygon",
        "coordinates": [[(w, s), (e, s), (e, n), (w, n), (w, s)]],
    }


def _item(
    orbit, frame, yymmdd, mode="WBD", look="R", d="D", size=61000.0, geom=None, url=True
):
    name = f"ALOS2{orbit:05d}{frame:04d}-{yymmdd}-{mode}{look}1.1__{d}"
    props = {"title": name, "granule_size": size}
    if url:
        props["related_urls"] = [{"URL": f"https://example.org/{name}.zip"}]
    return SimpleNamespace(
        id=name,
        properties=props,
        datetime=None,
        geometry=geom or _poly(6.0, 45.5, 9.5, 47.5),
    )


def test_granule_names_and_tracks():
    g = alos2.ALOS2Granule.parse(G1)
    assert (g.orbit, g.frame, g.date, g.mode, g.look, g.direction, g.track) == (
        48137,
        2640,
        "2023-07-12",
        "WBD",
        "R",
        "DESCENDING",
        48137 % 207,
    )
    assert alos2.ALOS2Granule.parse("S1A_IW_SLC__1SDV_x") is None
    assert abs(alos2.ALOS2_WAVELENGTH_M - 0.24245) < 1e-4
    it = _item(48137, 2640, "230712")
    it.properties["time_start"] = "2023-07-12T22:10:00Z"
    gg = alos2.ALOS2Granule.from_item(it)
    assert gg.size_mb == 61000.0 and gg.item is it
    assert (
        len(
            alos2.granules_from_items(
                [it, it, SimpleNamespace(id="junk", properties={}, datetime=None)]
            )
        )
        == 1
    )


def _archive():
    # track A (orbit % 207 = 113, frame 2640): summers 2022 (4 dates) and 2023 (3 dates), one winter date
    items = []
    for k, d in enumerate(
        ["220615", "220629", "220713", "220810", "221214", "230712", "230726", "230823"]
    ):
        items.append(_item(113 + 207 * (100 + k), 2640, d))
    # track B (orbit % 207 = 79): two summer dates only
    items += [
        _item(79 + 207 * 300, 2650, "230705"),
        _item(79 + 207 * 301, 2650, "230719"),
    ]
    items.append(_item(50 + 207 * 300, 600, "230701", d="A"))
    return alos2.granules_from_items(items)


def test_track_summary_and_seasonal_pairs():
    gr = _archive()
    rows = alos2.track_summary(gr, months=(6, 10))
    assert (
        rows[0]["track"],
        rows[0]["frame"],
        rows[0]["season_dates"],
        rows[0]["dates"],
    ) == (113, 2640, 7, 8)
    plan = alos2.plan_track_pairs(
        gr, direction="DESCENDING", months=(6, 10), n_next=2, max_days=60
    )
    assert plan.track == 113 and "2022-12-14" not in plan.all_dates
    assert plan.pairs == [
        ("2022-06-15", "2022-06-29"),
        ("2022-06-15", "2022-07-13"),
        ("2022-06-29", "2022-07-13"),
        ("2022-06-29", "2022-08-10"),
        ("2022-07-13", "2022-08-10"),
        ("2023-07-12", "2023-07-26"),
        ("2023-07-12", "2023-08-23"),
        ("2023-07-26", "2023-08-23"),
    ]  # no pair across the winter
    assert set(plan.dates) <= set(plan.granules)
    other = alos2.plan_track_pairs(gr, direction="DESCENDING", track=79)
    assert other.pairs == [("2023-07-05", "2023-07-19")]
    assert alos2.plan_track_pairs(gr, direction="DESCENDING", track=5) is None
    short = alos2.plan_track_pairs(gr, direction="DESCENDING", max_pairs=2)
    assert all(
        (np.datetime64(b) - np.datetime64(a)).astype(int) == 14 for a, b in short.pairs
    )
    kept = alos2.keep_shortest_per_year(plan.pairs, {"default": 1, 2022: 2})
    assert kept == [
        ("2022-06-15", "2022-06-29"),
        ("2022-06-29", "2022-07-13"),
        ("2023-07-12", "2023-07-26"),
    ]
    assert alos2.keep_shortest_per_year(plan.pairs, 1, years=[2023]) == [
        ("2023-07-12", "2023-07-26")
    ]


def test_sub_swaths_from_footprint():
    # footprint 6.0-9.5 E; descending, right-looking: near range is east (fraction 0 at 9.5 E)
    gr = alos2.granules_from_items([_item(48137, 2640, "230712")])
    assert (
        alos2.across_track_fraction(
            _poly(6.0, 45.5, 9.5, 47.5), 9.5, 46.4, near_east=True
        )
        == 0.0
    )
    assert alos2.scansar_swaths_for_box(gr, (7.80, 46.38, 7.86, 46.44)) == [
        3
    ]  # (9.5-7.8)/3.5 = 0.49
    assert alos2.scansar_swaths_for_box(gr, (9.30, 46.38, 9.40, 46.44)) == [1]
    asc = alos2.granules_from_items(
        [_item(50 + 207 * 300, 600, "230701", d="A")]
    )  # ascending: near range west
    assert alos2.scansar_swaths_for_box(asc, (6.1, 46.38, 6.2, 46.44)) == [1]
    assert (
        alos2.scansar_swaths_for_box(
            alos2.granules_from_items(
                [_item(1, 1, "230701", geom={"type": "Polygon", "coordinates": []})]
            ),
            (7, 46, 8, 47),
        )
        is None
    )


def test_needed_members_and_zip_url():
    assert alos2.is_needed_member(f"{G1}/LED-ALOS2481372640-230712-WBDR1.1__D")
    assert alos2.is_needed_member(
        f"{G1}/IMG-HH-ALOS2481372640-230712-WBDR1.1__D-F3", ("HH",), [3]
    )
    assert not alos2.is_needed_member(
        f"{G1}/IMG-HV-ALOS2481372640-230712-WBDR1.1__D-F3", ("HH",), [3]
    )
    assert not alos2.is_needed_member(
        f"{G1}/IMG-HH-ALOS2481372640-230712-WBDR1.1__D-F4", ("HH",), [3]
    )
    assert not alos2.is_needed_member(f"{G1}/summary.txt")
    assert (
        alos2.granule_zip_url(_item(1, 1, "230701"))
        == "https://example.org/ALOS2000010001-230701-WBDR1.1__D.zip"
    )
    assert alos2.granule_zip_url(_item(1, 1, "230701", url=False)) is None


def test_fetch_granule_files(server, tmp_path):
    import requests

    it = _item(48137, 2640, "230712", url=False)
    it.properties["url"] = "https://placeholder/x.zip"
    g = alos2.ALOS2Granule.from_item(it)
    # point the item at the local server (http, so call the lower-level fetch through the same selection)
    rep = fetch_remote_zip_members(
        f"{server.url}/files/{G1}.zip",
        tmp_path,
        lambda n: alos2.is_needed_member(n, ("HH",), [2, 3]),
        requests.Session(),
    )
    names = sorted(p.name for p in rep.paths)
    assert len(names) == 5 and sum(n.startswith("IMG-HH") for n in names) == 2
    with pytest.raises(ValueError, match="no https .zip"):
        alos2.fetch_granule_files(
            alos2.ALOS2Granule.from_item(_item(1, 1, "230701", url=False)), tmp_path
        )
    assert g.item is it


# reading geocoded pairs formed elsewhere
# ---------------------------------------------------------------------------------------------------------------------
def _write(path, bands, transform, driver="GTiff"):
    import rasterio

    bands = [np.asarray(b, np.float32) for b in bands]
    with rasterio.open(
        path,
        "w",
        driver=driver,
        width=bands[0].shape[1],
        height=bands[0].shape[0],
        count=len(bands),
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
    ) as ds:
        for k, b in enumerate(bands, 1):
            ds.write(b, k)


def test_read_geocoded_pair_isce_layout_and_geotiffs(tmp_path):
    from rasterio.transform import from_origin

    tr = from_origin(7.70, 46.50, 0.001, 0.001)
    yy, xx = np.mgrid[0:200, 0:300]
    unw = 0.05 * xx + 0.0  # radians, a ramp
    unw[0:5, :] = 0  # no-data rows
    coh = np.clip(0.3 + 0.002 * yy, 0, 0.95)
    pair = tmp_path / "LD" / "2023-07-12_2023-08-09"
    ins = pair / "insar"
    ins.mkdir(parents=True)
    _write(
        ins / "filt_230712-230809_5rlks_28alks.unw.geo",
        [np.full(unw.shape, 9.0), unw],
        tr,
    )
    _write(
        ins / "230712-230809_5rlks_28alks.phsig.cor.geo",
        [np.full(unw.shape, 0.999)],
        tr,
    )  # filtered: ~1
    _write(
        ins / "230712-230809_5rlks_28alks.cor.geo", [np.full(unw.shape, 40.0), coh], tr
    )  # amplitude, coh
    _write(
        ins / "230712-230809.los.geo",
        [np.full(unw.shape, 34.0), np.full(unw.shape, 100.0)],
        tr,
    )
    (pair / "230712.track.xml").write_text(
        '<property name="radarWavelength"><value>0.2425</value></property>'
    )
    bbox = (7.75, 46.40, 7.90, 46.48)
    p = read_geocoded_pair(pair, bbox)
    assert (
        p.reference_date == "2023-07-12"
        and p.days == 28
        and p.wavelength_m == 0.2425
        and p.looks == 140
    )
    assert p.coherence_source.startswith("230712-230809_5rlks_28alks.cor.geo band 2")
    assert 0.3 <= p.coherence.min() and p.coherence.max() <= 0.95
    assert np.allclose(p.phase, np.angle(np.exp(1j * p.unwrapped)))
    assert np.allclose(np.linalg.norm(p.los_enu, axis=1), 1.0) and np.all(
        p.los_enu[:, 2] > 0
    )
    assert bbox[0] <= p.lon.min() and p.lon.max() <= bbox[2]
    g = MapGrid(bbox, 200.0).bin(p, sign=-1)
    assert np.isfinite(g["phase"]).mean() > 0.9
    # the same pair as GeoTIFFs from another processor
    alt = tmp_path / "alt" / "2023-07-12_2023-08-09"
    alt.mkdir(parents=True)
    _write(alt / "phase.tif", [unw], tr)
    _write(alt / "coherence.tif", [coh], tr)
    _write(alt / "los.tif", [np.full(unw.shape, 34.0), np.full(unw.shape, 100.0)], tr)
    q = read_geocoded_pair(alt, bbox, wavelength_m=alos2.ALOS2_WAVELENGTH_M)
    assert np.allclose(
        np.sort(q.unwrapped), np.sort(p.unwrapped)
    ) and q.wavelength_m == pytest.approx(alos2.ALOS2_WAVELENGTH_M)
    assert read_geocoded_pair(alt, bbox).wavelength_m is None  # not stated, not given
    # no usable coherence: an error unless a constant is allowed
    nocoh = tmp_path / "nocoh" / "2023-07-12_2023-08-09"
    nocoh.mkdir(parents=True)
    for n in ("phase.tif", "los.tif"):
        (nocoh / n).write_bytes((alt / n).read_bytes())
    with pytest.raises(ValueError, match="coherence"):
        read_geocoded_pair(nocoh, bbox)
    assert (
        read_geocoded_pair(nocoh, bbox, coherence_fallback=0.4).coherence_source
        == "constant 0.4"
    )
    assert (
        read_geocoded_pair(tmp_path / "LD", bbox) is None
    )  # no dates in the folder name
