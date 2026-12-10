# Render an RGB query from DOM and DSM

Run with the existing `orthoslam` environment. The script uses NumPy, Rasterio,
Pillow, PyProj, and the installed `/usr/bin/g++`. On first use it compiles the ray caster
under `build/dom_dsm_renderer/`. It does not install or change dependencies.

The pose TXT contains one line of six whitespace-separated numbers:

```text
longitude latitude ellipsoidal_height roll pitch yaw
```

Do not include the column names. Longitude and latitude are WGS84 degrees;
height is WGS84 ellipsoidal height in meters; angles are in degrees. This renderer follows the requested
nadir convention: **roll = pitch = 0 means looking vertically down**. Nonzero
roll or pitch is rejected. Yaw follows the user's ENU heading convention:

| Yaw | Direction at image top |
| --- | --- |
| 0 degrees | North |
| +90 degrees | West |
| +/-180 degrees | South |
| -90 degrees | East |

The DSM elevations must use **DHHN2016**, as the current `estrel` DSM does.
The script converts the WGS84 ellipsoidal height to DHHN2016 using PROJ's
GCG2016 grid. Missing grids and unavailable datum transformations raise errors;
the script does not silently treat ellipsoidal height as DSM elevation.

The grid is cached inside this project at `.cache/proj/de_bkg_gcg2016.tif`.
It is already present in this workspace. To fetch it in a fresh checkout:

```bash
mkdir -p .cache/proj
curl -fL -o .cache/proj/de_bkg_gcg2016.tif.part \
    https://cdn.proj.org/de_bkg_gcg2016.tif \
&& mv .cache/proj/de_bkg_gcg2016.tif.part .cache/proj/de_bkg_gcg2016.tif
```

Grid source: [PROJ/BKG GCG2016](https://cdn.proj.org/de_bkg_README.txt),
(c) Bundesamt fuer Kartographie und Geodaesie (BKG), CC BY 4.0.
No grid is installed into the Conda environment or a global user cache.

From the project root:

```bash
conda activate orthoslam
python scripts/render_dom_dsm.py pose.txt \
    --output outputs/render/query.png
```

The defaults use `outputs/geotiff/estrel/dom_2024.tif`,
`outputs/geotiff/estrel/dsm.tif`, and
`downloads/MovingDrone/scenes/estrel/intrinsics.json` (1920 by 1080 pixels).
Use `--dom`, `--dsm`, and `--intrinsics` to select other input files. For example,
use `--dsm outputs/geotiff/estrel/dsm_noise_5m.tif` for the noisy DSM.

Only the RGB image is exported. Rays outside the map or through missing DSM
data appear black. DOM and DSM must have the same CRS, dimensions, and pixel
grid. The DSM is triangulated between pixel centers, the first visible surface
is selected, and DOM colors are bilinearly sampled without added lighting.
Existing output files are refused; use another output filename for another pose.

## Render 100 queries along the full OrthoSLAM trajectory

```bash
python scripts/render_nadir_sequence.py
```

This reads the final `C` and `R` arrays from
`outputs/estrel/MovingDrone/estrel/trajectory.npz`. It restores the scene XY
offset and initial-camera height offset, retains the camera centers, and makes
the camera nadir while retaining its projected image-top direction. It selects
100 original poses, including the first and last, to maximize the lowest
adjacent footprint overlap. Selection uses the median DSM elevation as a common
reference plane; the reported overlap is a geometric estimate, not a measured
image-matching rate. Rendering itself uses the full DSM surface.

The output is `outputs/estrel_nadir_100/`:

- `images/query_0000.png` through `images/query_0099.png`: RGB queries.
- `poses.txt`: one `lon lat ellipsoidal_height roll pitch yaw` row per image.
- `intrinsics.json`: the unchanged source camera calibration.
- `manifest.json`: source frame IDs, input paths, footprint overlap estimates,
  and valid rendered-map coverage.

Use `--output` for a new output directory or `--dsm` to select the noisy DSM.
An existing output directory is refused rather than overwritten.
