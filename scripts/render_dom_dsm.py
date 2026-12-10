#!/usr/bin/env python3
"""Render one RGB query from aligned DOM/DSM GeoTIFFs and a nadir camera pose."""

import argparse
import ctypes
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from PIL import Image
from pyproj import CRS, Transformer, datadir, network
from pyproj.crs import CompoundCRS
import rasterio


ROOT = Path(__file__).resolve().parents[1]


def camera_pose(lon, lat, altitude, yaw, crs):
    """WGS84 ellipsoidal height -> DHHN2016; yaw is CCW from geographic north."""
    grid_directory = ROOT / ".cache/proj"
    if not (grid_directory / "de_bkg_gcg2016.tif").is_file():
        raise FileNotFoundError(
            "Missing .cache/proj/de_bkg_gcg2016.tif; see scripts/render_dom_dsm.md"
        )
    datadir.append_data_dir(str(grid_directory))
    network.set_network_enabled(False)
    target = CompoundCRS("Map with DHHN2016 height", [CRS(crs), CRS("EPSG:7837")])
    converter = Transformer.from_crs(
        "EPSG:4979", target, always_xy=True, allow_ballpark=False, only_best=True
    )
    # A short north step accounts for UTM grid/geographic-north convergence.
    x, y, z = converter.transform(
        [lon, lon], [lat, lat + 1e-5], [altitude, altitude], errcheck=True
    )
    north = np.array([x[1] - x[0], y[1] - y[0], 0.0])
    north /= np.linalg.norm(north)
    east = np.array([north[1], -north[0], 0.0])
    angle = np.radians(yaw)
    top = np.cos(angle) * north - np.sin(angle) * east
    right = np.cos(angle) * east + np.sin(angle) * north
    rotation = np.column_stack((right, -top, [0.0, 0.0, -1.0]))
    return np.array([x[0], y[0], z[0]]), rotation


def renderer():
    source = Path(__file__).with_suffix(".cpp")
    library = ROOT / "build/dom_dsm_renderer/render.so"
    if not library.exists() or source.stat().st_mtime_ns > library.stat().st_mtime_ns:
        library.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["/usr/bin/g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp",
             str(source), "-o", str(library)], check=True,
        )
    function = ctypes.CDLL(str(library)).render
    float_array = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    byte_array = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    double_array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    integer, real = ctypes.c_int, ctypes.c_double
    function.argtypes = [
        float_array, byte_array, integer, integer,
        real, real, real, real, real, double_array,
        real, real, real, real, integer, integer, byte_array,
    ]
    function.restype = integer
    return function


def render(height, texture, camera, rotation, spacing, intrinsics):
    """Camera XY is in DSM pixel-center coordinates; Z is in map elevation meters."""
    rows, cols = height.shape
    width, image_height = int(intrinsics["width"]), int(intrinsics["height"])
    output = np.zeros((image_height, width, 3), dtype=np.uint8)
    hits = renderer()(
        np.ascontiguousarray(height, dtype=np.float32),
        np.ascontiguousarray(texture, dtype=np.uint8), rows, cols,
        *camera, *spacing, np.ascontiguousarray(rotation, dtype=np.float64),
        *(float(intrinsics[key]) for key in ("fx", "fy", "cx", "cy")),
        width, image_height, output,
    )
    return output, hits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pose", type=Path,
                        help="One line: lon lat ellipsoidal_height roll pitch yaw; angles in degrees")
    parser.add_argument("--dom", type=Path, default=ROOT / "outputs/geotiff/estrel/dom_2024.tif")
    parser.add_argument("--dsm", type=Path, default=ROOT / "outputs/geotiff/estrel/dsm.tif")
    parser.add_argument("--intrinsics", type=Path,
                        default=ROOT / "downloads/MovingDrone/scenes/estrel/intrinsics.json")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/render/query.png")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}; choose another output path")
    pose = np.loadtxt(args.pose, dtype=float, encoding="utf-8-sig")
    if pose.shape != (6,) or not np.isfinite(pose).all():
        parser.error("Pose must contain exactly six finite numbers: lon lat height roll pitch yaw")
    lon, lat, altitude, roll, pitch, yaw = pose
    if not (-180 <= lon <= 180 and -90 < lat < 90):
        parser.error("Invalid longitude or latitude")
    if not np.allclose([roll, pitch], 0, atol=1e-8):
        parser.error("This renderer uses the requested nadir convention: roll = pitch = 0")

    intrinsics = json.loads(args.intrinsics.read_text())
    if any(float(intrinsics[k]) <= 0 for k in ("width", "height", "fx", "fy")):
        parser.error("Image dimensions and focal lengths must be positive")
    begin = time.perf_counter()
    with rasterio.open(args.dom) as dom, rasterio.open(args.dsm) as dsm:
        if (dom.crs != dsm.crs or dom.shape != dsm.shape or
                not dom.transform.almost_equals(dsm.transform)):
            parser.error("DOM and DSM must have matching CRS, dimensions and pixel grids")
        grid, crs = dsm.transform, dsm.crs
        if (crs is None or not crs.is_projected or crs.linear_units_factor[1] != 1 or
                grid.b != 0 or grid.d != 0 or grid.a <= 0 or grid.e >= 0):
            parser.error("Expected north-up maps in a projected meter CRS")
        if dsm.count != 1 or dom.count < 3 or any(t != "uint8" for t in dom.dtypes[:3]):
            parser.error("Expected a single-band DSM and an 8-bit RGB DOM")
        height = dsm.read(1, masked=True).astype(np.float32).filled(np.nan)
        texture = np.moveaxis(dom.read([1, 2, 3], masked=True).filled(0), 0, -1)
    if min(height.shape) < 2 or not np.isfinite(height).any():
        parser.error("DSM needs at least a 2 by 2 grid with finite elevations")

    center, rotation = camera_pose(lon, lat, altitude, yaw, crs)
    col = (center[0] - grid.c) / grid.a - 0.5
    row = (center[1] - grid.f) / grid.e - 0.5
    print("Rendering nadir RGB query...", flush=True)
    output, hits = render(height, texture, (col, row, center[2]), rotation,
                          (grid.a, -grid.e), intrinsics)
    if hits == 0:
        parser.error("No DSM surface visible; check pose location and elevation reference")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(output).save(args.output)
    print(f"Saved: {args.output.resolve()}")
    print(f"Visible pixels: {100 * hits / (output.shape[0] * output.shape[1]):.2f}%; "
          f"elapsed: {time.perf_counter() - begin:.2f} s")


if __name__ == "__main__":
    main()
