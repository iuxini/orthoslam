#!/usr/bin/env python3
"""Add independent uniform height noise in [-5, 5] meters to a DSM GeoTIFF."""

import argparse
from pathlib import Path

import numpy as np
import rasterio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Input single-band DSM in meters")
    parser.add_argument("output", type=Path, help="New GeoTIFF; existing files are refused")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    rng = np.random.default_rng(args.seed)
    with rasterio.open(args.input) as source:
        if source.count != 1:
            parser.error("Expected a single-band DSM")
        height = source.read(1).astype(np.float32)
        valid = (source.read_masks(1) != 0) & np.isfinite(height)
        count = int(valid.sum())
        noise = rng.uniform(-5.0, 5.0, size=count).astype(np.float32)
        height[valid] += noise

        profile = source.profile.copy()
        profile.update(driver="GTiff", dtype="float32")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            with rasterio.open(args.output, "w", **profile) as target:
                target.write(height, 1)
                target.write_mask(valid.astype(np.uint8) * 255)
                target.update_tags(**source.tags())
                target.update_tags(1, **source.tags(1))
                if source.descriptions[0] is not None:
                    target.set_band_description(1, source.descriptions[0])
                if source.units[0] is not None:
                    target.set_band_unit(1, source.units[0])

    print(f"Saved: {args.output.resolve()}")
    print(f"Valid pixels: {count}; noise: uniform [-5, 5] m; seed: {args.seed}")


if __name__ == "__main__":
    main()
