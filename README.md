# pix2geo

pix2geo finds the geographic coordinate of the terrain that a camera pixel sees. It casts a ray
from the pixel into a digital elevation model (DEM) and returns the first intersection as WGS84
latitude, longitude, and height.

## Install

```bash
pip install -e .
pip install -e .[numba]   # multi-core CPU backend
pip install -e .[cuda13]  # GPU backend for CUDA 13 (cupy-cuda13x)
pip install -e .[cuda12]  # GPU backend for CUDA 12 (cupy-cuda12x)
pip install -e .[test]
```

Numba and CuPy are optional. The library falls back to the next best backend when one is missing.

CuPy has one wheel for each CUDA major version. Choose the extra for the CUDA Toolkit on the
system, or manually install one of the `cupy-cudaNNx` packages. Without a CUDA Toolkit on the
system, install `cupy-cuda13x[ctk]` or `cupy-cuda12x[ctk]`. This extra gets the CUDA libraries from
PyPI, so only the GPU driver is necessary. 

## Quick start

```python
from pix2geo import CameraIntrinsics, CameraPose, Terrain, Geolocator

terrain = Terrain.from_file("n40_w106_1arc_v3.tif", geoid="egm96")   # SRTM heights are MSL
cam = CameraIntrinsics.from_fov(1920, 1080, hfov=60)
pose = CameraPose.from_euler(40.0, -105.3, 2500.0, yaw=45, pitch=-30, roll=0)

geo = Geolocator(terrain, backend="auto")
res = geo.pixel_to_geo(cam, pose, (960, 540))
print(float(res.lat), float(res.lon), float(res.alt), bool(res.hit))

grid = geo.image_to_geo(cam, pose, step=8)      # every 8th pixel of the frame
u, v, visible = geo.geo_to_pixel(cam, pose, res.lat, res.lon, res.alt, check_occlusion=True)
```

`pixel_to_geo` accepts `(2,)` or `(..., 2)` arrays. Every field of the `GeoResult` has the input
batch shape:

| Field | Meaning |
|---|---|
| `lat`, `lon` | WGS84 geodetic degrees. NaN on a miss. |
| `alt` | Height above the WGS84 ellipsoid (m). |
| `alt_msl` | Height above the geoid (m), when the terrain has a geoid. |
| `ecef` | ECEF position (m), shape `(..., 3)`. |
| `range` | Slant range from the camera (m). |
| `status` | What happened to the ray. |
| `hit` | True when the ray hit the DEM (`status == RayStatus.HIT`). |

`alt_msl` and `ecef` are computed on the first access. A full image that does not use them does not
pay for them.

Rays that miss the DEM result in a NaN value. With `fallback_height=h`, they hit the ellipsoid
grown by `h` meters instead. Then `hit` stays False, and `status` keeps the reason for the miss.

| `RayStatus` | Meaning |
|---|---|
| `HIT` | The ray met the terrain surface from above. |
| `SKY` | The ray went above the highest terrain of the DEM. |
| `OUTSIDE` | The ray ended outside the DEM, or it came into the DEM below the surface. |
| `HOLE` | The ray went below the surface in an area without data. |
| `UNDERGROUND` | The camera is below the terrain surface. |
| `MAX_RANGE` | The ray reached `max_range` above the DEM, before it hit anything. |
| `INVALID` | The pixel has no ray, because it is outside the valid area of the lens model. |

A ray that goes below the surface in a hole or beyond the DEM edge crossed the true terrain at an
unknown place. The library counts this as a miss.

### Refraction

Air bends light down toward the earth, so a pixel sees a point that is a little nearer than what a
straight ray would point to. By default, the rays are straight. Give the refraction coefficient `k`
to include this effect:

```python
geo = Geolocator(terrain, refraction=0.13)
```

`k` is the curvature of a horizontal ray at sea level, in units of the curvature of the earth. 0.13
is a usual value for visible light in the daytime, and 0.17 is the value of the standard atmosphere.
The ray drops below the straight line by about `k L² / 2R`. For `k = 0.13`, this is 1 m at 10 km and
9 m at 30 km.

The true value changes with the weather. Near warm or cold ground, `k` can take on large or even
negative values. Because of this, the correction is less reliable for long rays that stay close to
the ground.

All the methods of the `Geolocator` use the same bent rays, so `geo_to_pixel` stays the inverse of
`pixel_to_geo`. `CameraPose.look_at` points the camera along the straight line.

## Conventions

These conventions are the usual cause of wrong answers, so read them before you use the library.

### Pixels

`u` is the column and `v` is the row. The origin is the top-left of the image. Integer values are
pixel centers, like in OpenCV, so the top-left image corner is `(-0.5, -0.5)`.

### Camera frame

The camera frame is the same optical frame as OpenCV: +X right, +Y down, +Z forward.

### Other lens models

`CameraIntrinsics` is a pinhole camera with OpenCV distortion. For another lens, such as a fisheye,
write a class that implements the members of the `CameraModel` protocol.

```python
@dataclass(frozen=True)
class Fisheye:
    """Equidistant: the distance from the image center is f times the angle to the axis."""

    width: int
    height: int
    f: float  # pixels per radian

    def pixel_to_ray(self, u, v):  # unit vectors (..., 3) in the camera frame. NaN for no ray.
        x, y = u - (self.width - 1) / 2, v - (self.height - 1) / 2
        angle, side = np.hypot(x, y) / self.f, np.arctan2(y, x)
        angle = np.where(angle <= np.pi, angle, np.nan)
        across = np.sin(angle)
        return np.stack([across * np.cos(side), across * np.sin(side), np.cos(angle)], axis=-1)

    def ray_to_pixel(self, rays):  # (u, v) of directions of any length. NaN when not visible.
        x, y, z = np.moveaxis(rays, -1, 0)
        r, side = self.f * np.arctan2(np.hypot(x, y), z), np.arctan2(y, x)
        return r * np.cos(side) + (self.width - 1) / 2, r * np.sin(side) + (self.height - 1) / 2

res = geo.image_to_geo(Fisheye(2000, 2000, f=600.0), pose)
```

`image_to_geo` caches the camera-frame rays for the next frame when the camera can be hashed by
value, such as a frozen dataclass. It computes them again on each call for other cameras.

### Orientation

`CameraPose.from_euler` takes aerospace yaw, pitch and roll. These are intrinsic Z-Y'-X'' rotations
from local NED to a body frame (forward, right, down).

- Yaw is the heading, clockwise from north.
- Positive pitch raises the nose.
- Positive roll lowers the right side.
- Without a `mount`, the optical axis is the body forward axis. Thus `(yaw, 0, 0)` looks at the horizon, and `pitch=-90` looks straight down.

To combine a platform attitude with gimbal angles, pass
`mount=euler_rotation(g_yaw, g_pitch, g_roll)`. This is the rotation from the camera head to the
platform body.

`CameraPose.from_rotation(lat, lon, alt, R, frame="NED" | "ENU" | "ECEF")` takes any rotation that
maps camera optical-frame vectors into that frame. `R` can be a SciPy `Rotation`, a 3x3 matrix or
an `(x, y, z, w)` quaternion.

`CameraPose.look_at(...)` points the optical axis at a target.

### Altitude

Multiple altitude references are supported via `CameraPose`'s `alt_ref` parameter.

| `alt_ref=` | Meaning |
|---|---|
| `"ellipsoid"` (default) | Height above the WGS84 ellipsoid. |
| `"geoid"` | Height above MSL. Requires a terrain geoid. |
| `"agl"` | Height above the DEM below the camera. |

### Heights and geoids

The library works in WGS84 ellipsoidal heights. Most DEM products (DTED, SRTM, Copernicus GLO-30)
store MSL heights, so give the `Terrain` a geoid:

| `geoid=` | Model |
|---|---|
| `None` | The DEM heights are already ellipsoidal. |
| `"egm96"`, `"egm2008"`, `"EPSG:5773"` | PROJ geoid grid. PROJ must have the grid (`projsync`, or `PyprojGeoid(..., network=True)`). |
| `"us_nga_egm96_15.tif"` | A geoid grid file, read with rasterio (`RasterGeoid`). |
| `-17.3` | A constant undulation. This is good enough for a small area. |

The loader adds the undulation to the DEM once at load time. A DTED tile with MSL heights and no
geoid results in a warning.

## Elevation models

```python
Terrain.from_file("tile.dt2", geoid="egm96")                       # DTED
Terrain.from_file("big.tif", bounds=(w, s, e, n), margin=0.01)     # read only a window
Terrain.from_files(["n40w106.dt1", "n40w105.dt1"], geoid="egm96")  # mosaic of tiles
Terrain.from_array(heights, affine, "EPSG:32613", nodata=-9999)    # in memory, any CRS
Terrain.from_file("dem.tif", fill_nodata="interpolate")            # fill holes
Terrain.from_file(WarpedVRT(src, crs="EPSG:4326"))                 # an open rasterio dataset
```

The surface is the bilinear interpolation of the elevation posts at the pixel centers. Cells with a
nodata post are treated as holes. These can be filled using `fill_nodata`. A ray can go over a hole,
but a ray that is below the surface at the far side of the hole stops with the status `HOLE`.

### Mosaics

`from_files` copies tiles without a change when their posts line up. A mosaic of tiles with
different spacings uses the finest one, and uses bilinear interpolation for the other tiles. The
tiles must be north-up and have the same CRS. Open other tiles as a `WarpedVRT` first.

### Nodata

These values are considered nodata:
- NaN
- Infinity
- The masked entries of a NumPy masked array
- The `nodata=` value
- The raster nodata mask of a file

### Open datasets

`from_file` and `from_files` accept an open rasterio dataset in place of a path. The caller owns
that dataset, so the loader does not close it.

## How it works

1. The camera model turns each pixel into a unit ray in the camera frame. The pose rotates the ray
  into ECEF.
2. The kernel clips each ray to the height band of the DEM with two ray / ellipsoid intersections.
  It also clips the ray to a sphere around the DEM. Empty space above the terrain and around the
  DEM costs nothing, even from orbit.
3. The kernel cuts the clipped ray into segments of at most `max_segment_length` (500 m by
  default). For each segment end, it converts ECEF to geodetic (Bowring's method, two iterations)
  and then to grid coordinates `(column, row, height)`. Between the ends, the column and the row
  are linear, and the height is a parabola that follows the curvature of the earth.
   - A WGS84 geographic raster (DTED, SRTM, Copernicus) maps with its exact affine transform.
   - A projected raster (UTM and others) maps through a lon/lat lookup table that pyproj fills. The
     table spacing is about 4 raster pixels. A raster at a pole uses a table in the plane of the
     pole, because longitude has no value there. The kernel cuts a segment that crosses the border
     of the table, and uses only the inner part.
4. For each grid-space segment, the kernel walks a max quadtree (i.e. maximum mipmap) of the DEM,
  depth-first and near-to-far. The walk starts at the smallest nodes that hold the segment in a
  block of at most 2 x 2 nodes, not at the root:
   - A slab test clips the segment to the node footprint.
   - If the clipped segment stays above the node maximum, the kernel skips the whole node.
   - The quadtree does not store the cells, which would need as much memory as the DEM. At a leaf
     cell, the kernel gets the maximum from the four posts. Then it solves the exact segment / bilinear-patch intersection. This is a
     quadratic equation in the segment parameter.
   - The near-to-far order makes the first leaf hit the nearest hit, so the ray stops there.
   - A ray that is already below the surface when it enters a cell also stops, without a hit. It
     came from a hole, from outside the DEM, or from a camera below the terrain.
5. The kernel maps the hit back onto the exact ECEF ray, and it converts the hit point to latitude,
  longitude and height.

With refraction, the kernel adds an offset to each point of the ray. The bend gets smaller with the
height by an exponential law.

Steps 2 to 5 run in the kernel, one thread per ray.

## Backends

| Name | Requires | Notes |
|---|---|---|
| `numba` | Numba | Multi-threaded. The code compiles on first use and goes into a disk cache. |
| `cupy` | CuPy, NVIDIA GPU | One CUDA thread per ray. `cupyx.jit` compiles the kernel to CUDA. Uses 32-bit floats for some math. |
| `python` | - | The same algorithm without compilation. Use it for a few rays or as a reference. |
| `auto` | varies | Batches of 20,000 or more rays use CuPy (if available). Other batches use Numba, then CuPy, then Python. |

`pix2geo.available_backends()` lists the backends that work on the system. Set
`PIX2GEO_DISABLE_NUMBA=1` or `PIX2GEO_DISABLE_CUPY=1` to hide a backend.

A backend that is requested by name and cannot run raises `BackendUnavailableError`. Its
`__cause__` is the original error, such as `ImportError` from a Numba that does not match NumPy.
The CuPy backend compiles its kernel when the backend is requested, so a missing CUDA compiler
notifies immediately. `auto` falls back to the first available backend, so itnever raises an error.

All three backends run the same Python kernel source (`backends/_kernel.py`). Numba compiles it for
the CPU and `cupyx.jit` compiles it to CUDA.

Due to the significantly lower 64-bit performance on many GPUs (often 1/64 of 32-bit performance),
the CuPy backend walks the quadtree in float32 and int32, with grid coordinates relative to each
segment. The geodetic math stays float64, as ECEF coordinates in float32 have poor precision.

### Threads

Many Python threads can share one `Geolocator` and one `Terrain`.

- The `cupy` backend runs one batch of rays at a time, so a small call can wait for a large one.
- The `numba` backend does the same when Numba uses its `workqueue` threading layer. This layer is
  used on systems without TBB or OpenMP. This layer aborts the process when two parallel functions
  run at the same time. The library prevents this only for its own kernel. If other threads in your
  program run their own parallel Numba functions, make sure that Numba can use TBB or OpenMP.

## Accuracy

- Segments in grid space approximate the slightly curved image of a straight ECEF line. The
  height is a parabola, which leaves an error of less than 0.1 mm for the default segment length
  `L = 500 m`. The horizontal position is linear, with an error of about `L^2 / (8 R)`, or 5 mm.
  It has an effect only on a slope. Make `max_segment_length` smaller for a smaller error. Against
  segments of 20 m, the median range error in ten random scenes is at most 1 mm.
- The geodetic conversion (Bowring's method, in the kernel and on the host) is within 1e-10 degrees
  and 1 µm in height of the exact coordinates, from 500 m below the surface to 1000 km above it
  (tested).
- The conversion from geodetic coordinates to ECEF is within 1e-8 m of PROJ (tested).
- The projected-CRS lookup table agrees with pyproj to better than 0.001 pixel (tested).
- The grown-ellipsoid clipping errs by less than 3 cm for heights below 20 km. The clip band has a
  1 m margin.
- With refraction (`k = 0.17`), the hits are within 2 cm of an accurate solution of the ray equation,
  for ranges up to 150 km and for a camera at 500 km that looks 60° down (tested). For a flat ray from
  space with a range of 2300 km, the error is 0.6 m. The model of the air is less accurate than this. For
  `k = 0.17`, the drop is within about 10 % of the drop in the standard atmosphere for cameras below
  20 km. From space, it is about 25 % too large, which is 0.4 m for a camera at 500 km that looks 60°
  down.
- The CuPy backend walks the quadtree in float32, so its hits differ slightly from the CPU
  backends. In the benchmark views, the median difference is 0.03 to 0.08 mm, and 99.9 % of rays
  differ by less than 1.5 mm, with no ray changing between hit and miss. DEM accuracy remains the
  largest error source by an extreme factor.

The DEM is almost always the largest error source. For example, SRTM and Copernicus have vertical
errors on the order of 1 m.

## Performance

These results come from `python benchmarks/bench_backends.py` with the following configuration:

- **Terrain:** 4096 x 4096 DEM (13 quadtree levels)
- **Image Size:** 1920 x 1080 (2,073,600 rays)
- **CPU:** AMD Ryzen 7 7700x
- **GPU:** RTX 5070 Ti

| View | numba | cupy | python |
|---|---|---|---|
| nadir | 0.25 s (8.2 M rays/s) | 0.11 s (19.1 M rays/s) | 11.5 k rays/s |
| oblique (pitch -20°, 30 km max range) | 0.93 s (2.2 M rays/s) | 0.12 s (17.4 M rays/s) | 4.7 k rays/s |

## Command line

```bash
pix2geo --dem n40_w106_1arc_v3.tif --geoid egm96 --radius 30 \
    --lat 40.0 --lon -105.3 --alt 2500 --yaw 45 --pitch -30 --roll 0 \
    --size 1920 1080 --hfov 60 --pixel 960 540 --pixel 0 0 \
	--json
```

Run `pix2geo --help` to see all the options.

## Interactive explorer

`pix2geo.explorer` starts an interactive web app that shows the terrain, the camera, its frustum,
and the raycasts (in 3D and from the 2D camera POV).

*__Note__: This app has been AI-generated with little validation beyond basic testing.*

```bash
python -m pix2geo.explorer dem.tif --geoid egm96 --yaw 250 --pitch -15
python -m pix2geo.explorer                    # a synthetic DEM
pix2geo-explorer dem.tif --dist -0.2 0.05 0 0 # the same command after pip install
```

```python
from pix2geo.explorer import serve

serve(geo, cam, pose)                         # opens the browser; Ctrl+C stops the server
server = serve(geo, cam, pose, block=False)   # for a notebook; server.shutdown() stops it
```
The page loads three.js from jsDelivr, so the browser needs a network connection.
