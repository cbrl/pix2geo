# pix2geo

pix2geo traces a ray from a camera through an image pixel and finds the first point
where it meets a digital elevation model (DEM). The result gives the point's WGS84
latitude, longitude, and height. You can also project a geographic point into the
image and check whether terrain blocks the view.

## Install

From the repository root, run `python -m pip install -e .`. The Python backend
works on its own. For large images, choose an accelerator that fits your machine.

| To use | Install |
| --- | --- |
| Multiple CPU cores | `python -m pip install -e ".[numba]"` |
| NVIDIA GPU with CUDA 12 | `python -m pip install -e ".[cuda12]"` |
| NVIDIA GPU with CUDA 13 | `python -m pip install -e ".[cuda13]"` |
| Test suite | `python -m pip install -e ".[test]"` |

The GPU extras install Numba CUDA MLIR and matching CUDA libraries, including
nvJitLink. They require Python 3.11 or newer and a compatible NVIDIA driver.
The CPU and GPU accelerators are independent. Install both with, for example,
`python -m pip install -e ".[numba,cuda13]"`.

## Quick start

This example uses a flat DEM so you can run it without downloading terrain data.
The camera looks straight down from 1,000 m above the surface. The center pixel
should land at the camera's latitude and longitude, at an elevation of 1,500 m.

```python
import numpy as np
from rasterio.transform import from_origin
from pix2geo import CameraIntrinsics, CameraPose, Geolocator, Terrain

heights = np.full((201, 201), 1500.0)
transform = from_origin(-105.4005, 40.1005, 0.001, 0.001)
terrain = Terrain.from_array(heights, transform, "EPSG:4326")
cam = CameraIntrinsics.from_fov(1921, 1081, hfov=60)
pose = CameraPose.from_euler(40.0, -105.3, 2500.0, yaw=0, pitch=-90, roll=0)
geo = Geolocator(terrain)

res = geo.pixel_to_geo(cam, pose, (960, 540))
if res.hit:
    print(float(res.lat), float(res.lon), float(res.alt))
    u, v, visible = geo.geo_to_pixel(cam, pose, res.lat, res.lon, res.alt,
                                     check_occlusion=True)
```

To sample every eighth row and column, call `geo.image_to_geo(cam, pose, step=8)`.
For an example with hills and an oblique view, run `python examples/quickstart.py`.

### Outputs

Pass one `(u, v)` pair or an array of shape `(..., 2)` to `pixel_to_geo`.
Each scalar field in `GeoResult` has the shape of the input without the final axis.

| Field | Meaning |
|---|---|
| `lat`, `lon` | WGS84 geodetic degrees. |
| `alt` | Height above the WGS84 ellipsoid (m). |
| `alt_msl` | Height above the geoid (m), or `None` without a geoid. |
| `ecef` | ECEF position (m), shape `(..., 3)`. |
| `range` | Slant range from the camera (m). |
| `status` | What happened to the ray. |
| `hit` | True when the ray hit the DEM (`status == RayStatus.HIT`). |

pix2geo computes `alt_msl` and `ecef` the first time you read each property.

### Handle misses

Check `hit` before treating a point as terrain. By default, a miss gives NaN
coordinates and range. If you pass `fallback_height=h`, pix2geo also tries to
intersect the ray with the WGS84 ellipsoid expanded by `h` meters. Even when
that gives you coordinates, `hit` stays false and `status` explains the miss.

| `RayStatus` | Meaning |
| --- | --- |
| `HIT` | The ray intersected the terrain from above. |
| `SKY` | The ray rose above the highest elevation in the DEM. |
| `OUTSIDE` | The ray ended outside the DEM or entered it below the surface. |
| `HOLE` | The ray emerged from a gap in the data below the surface. |
| `UNDERGROUND` | The ray started below the terrain. |
| `MAX_RANGE` | The ray reached `max_range` while still above the DEM. |
| `INVALID` | The lens model could not produce a ray for this pixel. |

If the ray enters mapped terrain below the surface, there's no way to tell
where it first crossed the ground.

`max_range` limits the terrain search for forward casts. With
`geo_to_pixel(..., check_occlusion=True)`, each point's distance sets the
limit instead. A sightline that reenters mapped terrain below the surface
before reaching the point is blocked, even if it crossed a gap.

## Set up the camera

Pixel coordinates follow OpenCV conventions. The column `u` increases to the
right and the row `v` increases downward. The top-left pixel has its center at
`(0, 0)` and its outer corner at `(-0.5, -0.5)`. In the camera frame, +X points
right, +Y down, and +Z forward along the optical axis.

### Orientation

`CameraPose.from_euler` takes yaw, pitch, and roll in degrees by default. It uses intrinsic
Z-Y′-X″ rotations starting from local north, east, down (NED). The body axes
point forward, right, and down.

- Yaw is the heading, clockwise from north.
- Positive pitch raises the nose.
- Positive roll lowers the right side.
- Without a `mount`, the optical axis is the body forward axis. With zero pitch and roll the camera looks horizontally, and `pitch=-90` looks straight down.

To combine a platform attitude with gimbal angles, pass
`mount=euler_rotation(g_yaw, g_pitch, g_roll)`. This is the rotation from the camera head to the
platform body.

Use `CameraPose.from_rotation(lat, lon, alt, R, frame="NED")` if you already
have a rotation from camera axes to NED, ENU, or ECEF. Set `frame` to the
destination frame. Supply `R` as a SciPy `Rotation`, a 3×3 matrix, or an
`(x, y, z, w)` quaternion. To aim at a known target, use `CameraPose.look_at`.

### Camera altitude

Set `alt_ref` on the pose to match the reference for your camera altitude in meters.

| `alt_ref=` | Meaning |
|---|---|
| `"ellipsoid"` (default) | Height above the WGS84 ellipsoid. |
| `"geoid"` | Height above MSL. Requires a terrain geoid. |
| `"agl"` | Height above the DEM below the camera. |

## Load terrain

Choose a loader based on how you store your elevations. For a window, supply
west, south, east, and north bounds in WGS84 degrees.

```python
Terrain.from_file("tile.dt2", geoid="egm96")                       # DTED
Terrain.from_file("big.tif", bounds=(w, s, e, n), margin=0.01)     # read only a window
Terrain.from_files(["n40w106.dt1", "n40w105.dt1"], geoid="egm96")  # mosaic of tiles
Terrain.from_array(heights, affine, "EPSG:32613", nodata=-9999)    # in memory, any CRS
Terrain.from_file("dem.tif", fill_nodata="interpolate")            # fill holes

from rasterio.vrt import WarpedVRT

with WarpedVRT(src, crs="EPSG:4326") as vrt:
    terrain = Terrain.from_file(vrt)
```

Both file loaders accept open rasterio datasets. If you open a dataset yourself,
you also close it.

### Match the DEM's height reference

pix2geo uses heights above the WGS84 ellipsoid internally. If your DEM reports
heights above mean sea level (MSL), choose the geoid that the dataset uses.
For example, SRTM uses EGM96. The loader adds the geoid undulation to each
elevation once. It warns if you load MSL heights from DTED without a geoid.

| `geoid=` | Model |
|---|---|
| `None` | The DEM heights are already ellipsoidal. |
| `"egm96"`, `"egm2008"`, `"EPSG:5773"` | Install the PROJ grid with `projsync` or use `PyprojGeoid(..., network=True)`. |
| `"us_nga_egm96_15.tif"` | A geoid grid file, read with rasterio (`RasterGeoid`). |
| `-17.3` | A fixed offset in meters for areas where the undulation varies little. |

### Combine tiles

`Terrain.from_files` expects north-up tiles in the same coordinate reference
system (CRS). Use a rasterio `WarpedVRT` to reproject other tiles first.
The loader copies aligned samples directly. If the resolutions differ, it
uses the finest spacing and resamples coarser tiles with bilinear interpolation.
At overlaps, the first valid elevation in input order wins. A resampled value
is available once all the posts it needs have been supplied.

### Handle missing elevations

Each pixel center supplies one elevation sample, or *post*. pix2geo interpolates
bilinearly between four neighboring posts. If any post is missing, the entire
cell is a hole. Missing values include NaN, infinity, masked samples in NumPy
arrays or raster files, and values matching `nodata`. A complete cell includes
its edges and corners, even where it borders a hole. Height and normal queries
prefer the cell below and to the right when it has data.

A ray can pass over a hole. If it emerges below the terrain, the result is
`HOLE`. Use `fill_nodata="interpolate"` to estimate missing elevations before
tracing rays. Interpolation requires at least one valid post. Posts beyond
the interpolation search radius remain missing. To fill every hole with a
known height, pass a number such as `fill_nodata=0`.

## Command line

The following example samples two pixels from an SRTM tile. It requires the
EGM96 grid. Run `pix2geo --help` for all options.

```bash
pix2geo --dem n40_w106_1arc_v3.tif --geoid egm96 --radius 30 \
    --lat 40.5 --lon -105.3 --alt 2500 --yaw 45 --pitch -30 --roll 0 \
    --size 1920 1080 --hfov 60 --pixel 960 540 --pixel 0 0 \
    --json
```

## Interactive explorer

Inspect the camera, its field of view, and individual rays in 3D or through
the camera. The browser needs network access to load three.js from jsDelivr.

*__Note__: This explorer is entirely AI-generated and has had only basic testing.*

```bash
python -m pix2geo.explorer dem.tif --geoid egm96 --yaw 250 --pitch -15
python -m pix2geo.explorer                    # a synthetic DEM
pix2geo-explorer dem.tif --dist -0.2 0.05 0 0 # use the installed command
```

```python
from pix2geo.explorer import serve

serve(geo, cam, pose)  # Press Ctrl+C to stop the server.

# In a notebook, use this instead and call server.shutdown() when done.
server = serve(geo, cam, pose, block=False)
```

## Use a different lens

`CameraIntrinsics` models a pinhole camera with OpenCV distortion. For other
lenses, implement the `CameraModel` protocol. This example uses an equidistant
fisheye lens.

```python
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Fisheye:
    """Image radius equals f times the angle from the optical axis in radians."""

    width: int
    height: int
    f: float  # pixels per radian

    def pixel_to_ray(self, u, v):
        x, y = u - (self.width - 1) / 2, v - (self.height - 1) / 2
        angle, side = np.hypot(x, y) / self.f, np.arctan2(y, x)
        angle = np.where(angle <= np.pi, angle, np.nan)
        across = np.sin(angle)
        return np.stack([across * np.cos(side), across * np.sin(side), np.cos(angle)], axis=-1)

    def ray_to_pixel(self, rays):
        x, y, z = np.moveaxis(rays, -1, 0)
        r, side = self.f * np.arctan2(np.hypot(x, y), z), np.arctan2(y, x)
        return r * np.cos(side) + (self.width - 1) / 2, r * np.sin(side) + (self.height - 1) / 2

res = geo.image_to_geo(Fisheye(2000, 2000, f=600.0), pose, step=32)
```

Return unit vectors of shape `(..., 3)` from `pixel_to_ray`. Accept vectors of
any length in `ray_to_pixel`. Use NaN for undefined rays or projections.

If your camera can be hashed by value, `image_to_geo` can reuse its rays across
frames. Otherwise it recomputes them on each call. The cache copies writable
arrays and views, so a camera can reuse those buffers after the call. To avoid
the copy, return a `float64` array that owns its data, call
`rays.setflags(write=False)` before returning it, and never modify the data
through another view.

## Atmospheric refraction

By default, rays travel in straight lines. To model light bending toward Earth,
set the sea-level refraction coefficient `k`.

```python
geo = Geolocator(terrain, refraction=0.13)
```

`k` compares the curvature of a horizontal ray at sea level with Earth's
curvature. Typical values are 0.13 for daytime visible light and 0.17 for a
standard atmosphere. Over a horizontal distance `L` near sea level, the ray
drops about `k L² / (2R)` below a straight line, where `R` is Earth's radius.
At 0.13, that gives about 1 m at 10 km and 9 m at 30 km.

The model assumes that bending decreases exponentially with altitude. Near
warm or cold ground, the actual coefficient can be large or even negative.
Treat long paths close to the ground with caution. `Geolocator` accepts values
from 0 to 0.5 and uses the same model for both projection directions. Long
paths through the atmosphere use finer integration steps. If the inverse solver
cannot reach the target, `geo_to_pixel` returns NaN pixel coordinates and
`visible=False` for that point. `CameraPose.look_at` always aims along a
straight line.

## Choose a backend

| Name | Requires | Notes |
|---|---|---|
| `numba` | Numba | Multi-threaded. The code compiles on first use and goes into a disk cache. |
| `cuda` | Numba CUDA MLIR, NVIDIA GPU | Each GPU thread traces rays using a private quadtree stack. Terrain arrays upload once per device. |
| `python` | - | The same algorithm in pure Python. Use it when you have only a few rays, or as a reference. |
| `auto` | varies | Batches of 20,000 or more rays use CUDA (if available). Other batches use CPU Numba, then CUDA, then Python. |

`pix2geo.available_backends()` lists the backends that work on the system. Set
`PIX2GEO_DISABLE_NUMBA=1` or `PIX2GEO_DISABLE_CUDA=1` to hide a backend.

If an explicitly selected backend fails to load, `BackendUnavailableError.__cause__`
holds the original exception. Numba CUDA MLIR compiles the kernel when the backend loads,
so a missing CUDA compiler surfaces then. Automatic selection skips unavailable
backends.

All backends share [one kernel](src/pix2geo/backends/_kernel.py). On many GPUs,
double precision is much slower than single precision. CUDA keeps geodetic
calculations in float64 to preserve precision at Earth-scale distances. It uses
float32 and int32 for the quadtree traversal, with coordinates relative to the
segment.

### Sharing a geolocator across threads

Threads can share a `Geolocator` and its `Terrain`. CUDA processes one batch at
a time, so a small request can end up waiting behind a large one.

Numba also serializes pix2geo batches when it uses the `workqueue` threading
layer. That layer can abort the process if two parallel functions overlap.
The pix2geo lock covers only its own kernel. If other threads run parallel
Numba functions, you must manually serialize these calls or use TBB or OpenMP.

## How the search works

1. The camera model converts the pixel to a unit vector. The pose rotates it
   into Earth-centered, Earth-fixed (ECEF) coordinates and supplies the ray origin.
2. The kernel clips the ray to a sphere around the DEM and to the elevation
   band between two ellipsoids. This skips empty space above and around the DEM.
3. The kernel divides the remaining path into segments of at most 500 m by
   default. It converts each endpoint to geodetic coordinates with two Bowring
   iterations, then to grid coordinates. Within a segment, row and column vary
   linearly. A parabola approximates the change in height due to Earth's curvature.
4. A quadtree stores the maximum elevation in each block. The search starts at
   the finest level where the segment fits in at most 2 × 2 blocks. It visits
   blocks depth first, nearest first. A slab test clips the segment to each
   block's footprint. If that part stays above the maximum, the search skips
   the block and all its children.
5. At a single cell, the kernel reads the maximum from the four posts to avoid
   storing another grid. It solves a quadratic equation for the intersection
   with the bilinear surface. When a segment follows a shared edge, the kernel
   compares both sides to find the nearest crossing. Entering a cell below
   the surface ends the search with a miss.
6. The kernel evaluates the hit on the ECEF ray and converts it to latitude,
   longitude, and height.

For WGS84 geographic rasters, the affine transform gives grid coordinates
directly. For projected rasters, pyproj builds a lookup table at roughly
four-pixel intervals. Near a pole the table uses planar coordinates because
longitude is undefined at the pole. The kernel clips segments at the table boundary.

## Accuracy

For context, vertical errors in SRTM and Copernicus data are typically on the
order of a meter. The figures below describe numerical errors in specific tests,
not the accuracy of a location from a real camera.

| Calculation | Reported error |
| --- | --- |
| Grid approximation over 500 m | Below 0.1 mm vertically and about 5 mm horizontally, estimated as `L² / (8R)` horizontally. |
| Range compared with 20 m segments | Median difference at most 1 mm in ten random scenes. Reduce `max_segment_length` to refine the approximation on slopes. |
| ECEF to geodetic | Within 1e-10 degrees and 1 µm in height from -500 m to 1,000 km altitude. |
| Geodetic to ECEF | Within 1e-8 m of PROJ. |
| Projected grid lookup | Within 0.001 pixel of pyproj in tests. |
| Ellipsoid clipping | Below 3 cm for heights under 20 km. The kernel allows a 1 m margin. |
| CUDA compared with CPU Numba | Across three 1080p views (nadir and oblique, with and without refraction for the oblique view), all ray states agreed. Median range differences were below 0.06 mm in each view. The 99.9th percentile was below 1.1 mm. |

Grazing rays can amplify a small height difference. The largest range
difference between CUDA and CPU Numba in those views was 0.13 m.

### Refraction error

At `k = 0.17`, intersections agreed with a numerical solution of the ray
equation to within 2 cm for ranges up to 150 km and for a camera at 500 km
looking 60° down. For a grazing ray from space traveling 2,300 km, the
difference was 0.6 m.

The choice of atmosphere can matter more. Below 20 km, the modeled drop was
within about 10% of the standard-atmosphere drop. From space, the model
overestimated the drop by about 25%, or 0.4 m for the camera at 500 km looking
60° down.

## Performance

The following run of `python benchmarks/bench_backends.py` used a 4,096 × 4,096
DEM with 13 quadtree levels and a 1,920 × 1,080 image (2,073,600 rays).
The machine had an AMD Ryzen 7 7700X and an NVIDIA RTX 5070 Ti.

| View | numba | cuda | python |
|---|---|---|---|
| nadir | 0.43 s (4.8 M rays/s) | 0.13 s (15.9 M rays/s) | 11.9 k rays/s |
| oblique (pitch -20 degrees) | 0.72 s (2.9 M rays/s) | 0.14 s (14.8 M rays/s) | 4.4 k rays/s |

These timings include camera processing and result transfers after warm-up.
The Python column uses a sample of 2,000 rays.
