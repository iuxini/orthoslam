#!/usr/bin/env python3
"""Render 100 overlapping nadir RGB queries across the full OrthoSLAM estrel trajectory."""

import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
from pyproj import CRS, Transformer, datadir, network
from pyproj.crs import CompoundCRS
import rasterio

from render_dom_dsm import ROOT, camera_pose, render


def select_poses(centers, rotations, intrinsics, ground, count=100):
    """Maximize the lowest neighboring planar-footprint overlap, keeping both endpoints."""
    top = -rotations[:, :2, 1].copy()
    top /= np.linalg.norm(top, axis=1)[:, None]
    right = np.column_stack((top[:, 1], -top[:, 0]))
    corners = np.array([
        [-0.5, -0.5], [intrinsics["width"] - 0.5, -0.5],
        [intrinsics["width"] - 0.5, intrinsics["height"] - 0.5],
        [-0.5, intrinsics["height"] - 0.5],
    ])
    rays = (corners - [intrinsics["cx"], intrinsics["cy"]]) / [intrinsics["fx"], intrinsics["fy"]]
    polygons = []
    for center, up, side in zip(centers, top, right):
        xy = center[:2] - centers[0, :2] + (center[2] - ground) * (
            rays[:, 0, None] * side - rays[:, 1, None] * up
        )
        polygons.append(cv2.convexHull(xy.astype(np.float32)))
    areas = np.array([cv2.contourArea(p) for p in polygons])
    n = len(centers)
    overlap = np.zeros((n, n), np.float32)
    for i in range(n - 1):
        for j in range(i + 1, n):
            intersection, _ = cv2.intersectConvexConvex(polygons[i], polygons[j])
            overlap[i, j] = np.clip(100 * intersection / max(areas[i], areas[j]), 0, 100)

    previous = np.full(n, -1, np.float32)
    previous[0] = 100
    parents = np.full((count, n), -1, np.int32)
    for length in range(1, count):
        current = np.full(n, -1, np.float32)
        for j in range(length, n):
            options = np.minimum(previous[:j], overlap[:j, j])
            best = int(np.argmax(options))
            current[j], parents[length, j] = options[best], best
        previous = current
    indices = [n - 1]
    for length in range(count - 1, 0, -1):
        indices.append(int(parents[length, indices[-1]]))
    indices = np.array(indices[::-1])
    return indices, overlap[indices[:-1], indices[1:]], top[indices]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/estrel_nadir_100")
    parser.add_argument("--dsm", type=Path, default=ROOT / "outputs/geotiff/estrel/dsm.tif")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")
    begin = time.perf_counter()
    scene = ROOT / "data/MovingDrone/scenes/estrel"
    raw = ROOT / "downloads/MovingDrone/scenes/estrel"
    trajectory = ROOT / "outputs/estrel/MovingDrone/estrel/trajectory.npz"
    dom_path = ROOT / "outputs/geotiff/estrel/dom_2024.tif"
    meta = json.loads((raw / "meta.json").read_text())
    benchmark = json.loads((scene / "benchmark.json").read_text())
    intrinsics = json.loads((raw / "intrinsics.json").read_text())
    with np.load(trajectory) as data:
        frames, centers, rotations = data["frames"], data["C"], data["R"]
    if len(frames) < 100 or not np.isfinite(centers).all() or not np.isfinite(rotations).all():
        parser.error("Expected at least 100 finite OrthoSLAM final poses")
    # Estimator Z is relative to its first camera; map XY uses the scene-local origin.
    centers = centers + np.asarray(benchmark["offset"]) + np.asarray(meta["utm_offset"])
    with rasterio.open(dom_path) as dom, rasterio.open(args.dsm) as dsm:
        if dom.crs != dsm.crs or dom.shape != dsm.shape or not dom.transform.almost_equals(dsm.transform):
            parser.error("DOM and DSM must share the same projected grid")
        grid, crs = dsm.transform, dsm.crs
        terrain = np.ascontiguousarray(dsm.read(1, masked=True).astype(np.float32).filled(np.nan))
        texture = np.ascontiguousarray(np.moveaxis(dom.read([1, 2, 3]), 0, -1))
    level = float(np.nanmedian(terrain))
    selected, overlaps, tops = select_poses(centers, rotations, intrinsics, level)
    print(f"Selected 100 frames from {frames[selected[0]]} to {frames[selected[-1]]}; "
          f"planar overlap minimum {overlaps.min():.2f}%, mean {overlaps.mean():.2f}%", flush=True)

    datadir.append_data_dir(str(ROOT / ".cache/proj"))
    network.set_network_enabled(False)
    compound = CompoundCRS("Map with DHHN2016 height", [CRS(crs), CRS("EPSG:7837")])
    inverse = Transformer.from_crs(compound, "EPSG:4979", always_xy=True,
                                   allow_ballpark=False, only_best=True)
    lon, lat, altitude = inverse.transform(*centers[selected].T, errcheck=True)
    poses, nadir = [], []
    for i, up in enumerate(tops):
        checked, base = camera_pose(lon[i], lat[i], altitude[i], 0, crs)
        if not np.allclose(checked, centers[selected[i]], atol=1e-5, rtol=0):
            raise ValueError("Geographic pose conversion failed its round-trip check")
        yaw = np.degrees(np.arctan2(-np.dot(up, base[:2, 0]), np.dot(up, -base[:2, 1])))
        poses.append([lon[i], lat[i], altitude[i], 0, 0, yaw])
        nadir.append(np.array([[up[1], -up[0], 0], [-up[0], -up[1], 0], [0, 0, -1.0]]))

    images = args.output / "images"
    images.mkdir(parents=True)
    np.savetxt(args.output / "poses.txt", poses,
               fmt=["%.12f", "%.12f", "%.9f", "%.1f", "%.1f", "%.9f"])
    (args.output / "intrinsics.json").write_text(json.dumps(intrinsics, indent=2) + "\n")
    coverage = []
    for i, (index, rotation) in enumerate(zip(selected, nadir)):
        center = centers[index]
        camera = ((center[0] - grid.c) / grid.a - 0.5,
                  (center[1] - grid.f) / grid.e - 0.5, center[2])
        image, hits = render(terrain, texture, camera, rotation, (grid.a, -grid.e), intrinsics)
        if hits == 0:
            raise ValueError(f"No visible map for source frame {frames[index]}")
        Image.fromarray(image).save(images / f"query_{i:04d}.png")
        coverage.append(100 * hits / (image.shape[0] * image.shape[1]))
        if i == 0 or (i + 1) % 5 == 0:
            print(f"Rendered {i + 1}/100; source frame {frames[index]}; "
                  f"map coverage {coverage[-1]:.2f}%", flush=True)
    report = dict(
        image_count=100, trajectory=str(trajectory.relative_to(ROOT)), stream="final",
        dom=str(dom_path), dsm=str(args.dsm.resolve()),
        source_frames=frames[selected].tolist(),
        pose_columns=["longitude_deg", "latitude_deg", "WGS84_ellipsoidal_height_m", "roll_deg", "pitch_deg", "yaw_deg"],
        pose_convention="roll=pitch=0 is nadir; yaw 0 north, +90 west, -90 east",
        planar_overlap=dict(
            reference_elevation_DHHN2016_m=level,
            definition="footprint intersection divided by larger footprint area; flat-plane estimate, not image matching",
            minimum_percent=float(overlaps.min()), mean_percent=float(overlaps.mean()),
            maximum_percent=float(overlaps.max()), adjacent_percent=overlaps.tolist(),
        ),
        map_coverage_percent=coverage, elapsed_s=time.perf_counter() - begin,
    )
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved 100 RGB queries and corresponding poses to {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
