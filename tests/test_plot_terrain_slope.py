"""The terrain summary must compute slope from the true pixel size."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")
rasterio = pytest.importorskip("rasterio")

from rasterio.transform import from_origin  # noqa: E402

from pygeofetch.viz import Plotter  # noqa: E402


@pytest.mark.parametrize(
    ("crs", "pixel", "metres"),
    [("EPSG:32630", 30.0, 30.0), ("EPSG:4326", 1 / 3600, 110_574 / 3600)],
)
@pytest.mark.parametrize(("degrees", "steep"), [(20, "0.0%"), (40, "100.0%")])
def test_slope_uses_pixel_size(tmp_path, crs, pixel, metres, degrees, steep):
    import matplotlib

    matplotlib.use("Agg")
    rows = np.arange(40)[:, None] * metres * np.tan(np.radians(degrees))
    dem = np.repeat(rows, 40, axis=1).astype("float32")
    path = tmp_path / "dem.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=40,
        height=40,
        count=1,
        dtype="float32",
        crs=crs,
        transform=from_origin(0, 0.01, pixel, pixel),
    ) as dst:
        dst.write(dem, 1)

    fig = Plotter().plot_terrain_summary(dem=path, steep_threshold=30.0)
    titles = [ax.get_title() for ax in fig.axes]
    assert any(f" {steep} exceeds" in title for title in titles), titles
