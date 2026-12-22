"""insar.burst_access on a simulated Sentinel-1 zip served over fake range requests (no network)."""

from __future__ import annotations

import io
import json
import re
import zipfile

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.control import GroundControlPoint  # noqa: E402
from rasterio.crs import CRS  # noqa: E402

from pygeofetch.insar import burst_access as ba  # noqa: E402
from pygeofetch.insar.extraction import SLCExtractor  # noqa: E402
from pygeofetch.models import BoundingBox  # noqa: E402

W, H, LPB = 200, 300, 30  # 10 bursts of 30 lines
SAFE = "S1A_IW_SLC__1SDV_20230108T164311_20230108T164339_046695_0598E3_934E.SAFE"
URL = "https://example.test/S1A_IW_SLC__1SDV_20230108T164311_20230108T164339_046695_0598E3_934E.zip"
AOI = (16.05, 48.255, 16.10, 48.27)  # rows ~60-90, columns ~50-100


def _lonlat(r, c):
    return 16.0 + 0.001 * c, 48.3 - 0.0005 * r


def _gcps():
    return [
        GroundControlPoint(
            row=float(r),
            col=float(c),
            x=_lonlat(r, c)[0],
            y=_lonlat(r, c)[1],
            z=180.0 + r / 10,
        )
        for r in range(0, H + 1, 50)
        for c in range(0, W + 1, 40)
    ]


def _measurement_tiff(tmp_path, seed):
    """A GDAL-written complex int16 image whose tags were changed after the pixels (ESA's layout)."""
    rng = np.random.default_rng(seed)
    data = (
        rng.integers(-300, 300, (H, W)) + 1j * rng.integers(-300, 300, (H, W))
    ).astype(np.complex64)
    path = tmp_path / f"img{seed}.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=W,
        height=H,
        count=1,
        dtype="complex_int16",
        blockysize=1,
        tiled=False,
    ) as dst:
        dst.write(data, 1)
    with rasterio.open(path, "r+") as dst:
        dst.gcps = (_gcps(), CRS.from_epsg(4326))
    return path.read_bytes(), data


def _annotation():
    points = "".join(
        f"<geolocationGridPoint><azimuthTime>t</azimuthTime><slantRangeTime>0</slantRangeTime><line>{int(g.row)}</line>"
        f"<pixel>{int(g.col)}</pixel><latitude>{g.y!r}</latitude><longitude>{g.x!r}</longitude><height>{g.z!r}</height>"
        "<incidenceAngle>30</incidenceAngle><elevationAngle>0</elevationAngle></geolocationGridPoint>"
        for g in _gcps()
    )
    bursts = "".join(
        f"<burst><azimuthTime>2023-01-08T16:43:{12 + 3 * b:02d}</azimuthTime></burst>"
        for b in range(H // LPB)
    )
    return (
        f"<product><imageAnnotation><imageInformation><numberOfSamples>{W}</numberOfSamples>"
        f"<numberOfLines>{H}</numberOfLines></imageInformation></imageAnnotation><swathTiming>"
        f"<linesPerBurst>{LPB}</linesPerBurst><burstList>{bursts}</burstList></swathTiming>"
        f"<geolocationGrid><geolocationGridPointList>{points}</geolocationGridPointList></geolocationGrid></product>"
    )


@pytest.fixture
def scene(tmp_path):
    vv, vv_data = _measurement_tiff(tmp_path, 1)
    vh, _ = _measurement_tiff(tmp_path, 2)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{SAFE}/manifest.safe", "<manifest/>")
        z.writestr(
            f"{SAFE}/annotation/s1a-iw1-slc-vv-20230108t164312-004.xml", _annotation()
        )
        z.writestr(
            f"{SAFE}/annotation/s1a-iw1-slc-vh-20230108t164312-001.xml", _annotation()
        )
        z.writestr(f"{SAFE}/measurement/s1a-iw1-slc-vv-20230108t164312-004.tiff", vv)
        z.writestr(f"{SAFE}/measurement/s1a-iw1-slc-vh-20230108t164312-001.tiff", vh)
    full = tmp_path / "full" / f"{SAFE[:-5]}.zip"
    full.parent.mkdir()
    full.write_bytes(buf.getvalue())
    return dict(bytes=buf.getvalue(), path=full, vv=vv_data)


class _Response:
    def __init__(self, status, content=b"", headers=None):
        self.status_code, self.content, self.headers, self.url = (
            status,
            content,
            headers or {},
            URL,
        )

    def close(self):
        pass


class FakeSession:
    """Answers range requests on one file; counts the bytes it serves."""

    def __init__(self, data):
        self.data, self.served = data, 0

    def get(self, url, headers=None, **kwargs):
        m = re.match(r"bytes=(\d+)-(\d+)", (headers or {}).get("Range", ""))
        if not m:
            return _Response(200, self.data)
        a, b = int(m.group(1)), min(int(m.group(2)), len(self.data) - 1)
        self.served += b - a + 1
        return _Response(
            206,
            self.data[a : b + 1],
            {"Content-Range": f"bytes {a}-{b}/{len(self.data)}"},
        )


def test_plan_finds_the_bursts_the_crop_reads(scene):
    plan = ba.plan_scene_bursts(
        URL,
        AOI,
        subswaths=("IW1",),
        azimuth_margin_px=0.0,
        session=FakeSession(scene["bytes"]),
    )
    s = plan.swaths["IW1"]
    assert (s.width, s.height, s.lines_per_burst, s.n_bursts) == (W, H, LPB, 10)
    r0, r1 = s.crop_rows
    assert r0 < 60 and 90 < r1 < H  # the AOI rows plus the crop's margin
    assert s.rows_needed % LPB == 0 and s.rows_needed >= r1 and s.rows_needed - r1 < LPB
    assert s.bursts == list(range(r0 // LPB, (r1 - 1) // LPB + 1))
    assert (
        all("/measurement/" not in m for m in plan.other_members)
        and len(plan.other_members) == 3
    )
    with pytest.raises(ValueError):
        ba.plan_scene_bursts(
            URL, AOI, subswaths=("IW2",), session=FakeSession(scene["bytes"])
        )


def test_gcps_from_annotation_match_the_tiff(scene):
    with zipfile.ZipFile(scene["path"]) as z:
        xml = z.read(f"{SAFE}/annotation/s1a-iw1-slc-vv-20230108t164312-004.xml")
    with rasterio.open(
        f"/vsizip/{scene['path']}/{SAFE}/measurement/s1a-iw1-slc-vv-20230108t164312-004.tiff"
    ) as src:
        real = [(g.row, g.col, g.x, g.y, g.z) for g in src.gcps[0]]
    assert [(g.row, g.col, g.x, g.y, g.z) for g in ba.gcps_from_annotation(xml)] == real


def test_fetch_writes_a_drop_in_zip_and_the_crop_is_identical(scene, tmp_path):
    session = FakeSession(scene["bytes"])
    plan = ba.plan_scene_bursts(
        URL, AOI, subswaths=("IW1",), azimuth_margin_px=0.0, session=session
    )
    session.served = 0
    path = ba.fetch_scene_bursts(
        plan, tmp_path / "bursts", session=session, chunk_size=4096
    )
    # random pixels do not compress: about half the VV image (150 of 300 rows) and none of VH is read
    assert session.served < 0.4 * len(scene["bytes"])
    member = f"{SAFE}/measurement/s1a-iw1-slc-vv-20230108t164312-004.tiff"
    with rasterio.open(f"/vsizip/{path}/{member}") as src:
        img = src.read(1)
        assert [(g.row, g.col, g.x, g.y) for g in src.gcps[0]] == [
            (g.row, g.col, g.x, g.y) for g in _gcps()
        ]
    n = plan.swaths["IW1"].rows_needed
    assert np.array_equal(img[:n], scene["vv"][:n]) and not img[n:].any()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    assert not any("slc-vh" in m and m.endswith(".tiff") for m in names)
    assert f"{SAFE}/annotation/s1a-iw1-slc-vh-20230108t164312-001.xml" in names
    info = ba.burst_subset_info(path)
    assert (
        info["rows_needed"] == {"IW1": n}
        and ba.burst_subset_info(scene["path"]) is None
    )
    # the extractor's own crop, from the burst subset and from the full scene: identical
    ex = SLCExtractor(polarisation="vv")
    box = BoundingBox(min_lon=AOI[0], min_lat=AOI[1], max_lon=AOI[2], max_lat=AOI[3])
    a = ex.extract_scene(path, box, tmp_path / "a", label="d", azimuth_margin_px=0.0)
    b = ex.extract_scene(
        scene["path"], box, tmp_path / "b", label="d", azimuth_margin_px=0.0
    )
    with rasterio.open(a) as fa, rasterio.open(b) as fb:
        assert np.array_equal(fa.read(1), fb.read(1)) and fa.transform == fb.transform
        assert fa.tags()["crop_row_off"] == fb.tags()["crop_row_off"]
    # kept on a rerun; refused for a different plan
    assert ba.fetch_scene_bursts(plan, tmp_path / "bursts", session=session) == path
    plan.swaths["IW1"].rows_needed += LPB
    with pytest.raises(FileExistsError):
        ba.fetch_scene_bursts(plan, tmp_path / "bursts", session=session)


def test_layout_check_refuses_an_unexpected_file(scene):
    with zipfile.ZipFile(scene["path"]) as z:
        head = z.read(f"{SAFE}/measurement/s1a-iw1-slc-vv-20230108t164312-004.tiff")[
            : 1 << 20
        ]
    with pytest.raises(ValueError):
        ba._TiffLayout(head, W + 1, H)
    broken = head[:4] + (123).to_bytes(4, "little") + head[8:]
    with pytest.raises(ValueError):
        ba._TiffLayout(broken, W, H)


def test_asf_url():
    assert ba.asf_scene_url(
        "S1A_IW_SLC__1SDV_20230108T164311_20230108T164339_046695_0598E3_934E-SLC"
    ) == (
        "https://datapool.asf.alaska.edu/SLC/SA/S1A_IW_SLC__1SDV_20230108T164311_20230108T164339_046695_0598E3_934E.zip"
    )


def test_remote_file_never_downloads_a_byte_twice_when_read_in_order():
    from pygeofetch.utils.remote_zip import RemoteFile

    data = bytes(range(256)) * 4000  # 1 MB
    session = FakeSession(data)
    f = RemoteFile(URL, session, chunk_size=10_000)
    session.served = 0
    out, k = [], 0
    while True:
        b = f.read(7_000 + (k % 5) * 1_111)  # reads that keep crossing the buffer's end
        if not b:
            break
        out.append(b)
        k += 1
    assert b"".join(out) == data and session.served == len(data)
    f.seek(100)
    assert f.read(50) == data[100:150]
