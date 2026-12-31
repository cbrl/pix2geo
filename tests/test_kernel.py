import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from affine import Affine

from conftest import (
    BACKEND_ATOL,
    LAT0,
    LON0,
    ecef_reference,
    enu_axes_reference,
    polar_terrain,
    utm_terrain,
)
from pix2geo import (
    Backend,
    BackendUnavailableError,
    CameraIntrinsics,
    CameraPose,
    Geolocator,
    RayOutput,
    RayStatus,
    Terrain,
    _kernel_data,
    available_backends,
    get_backend,
    ray_ellipsoid_intersection,
)
from pix2geo._geodesy import (
    WGS84_A,
    WGS84_B,
    ecef_to_geodetic,
    geodetic_to_ecef,
)
from pix2geo.backends import AutoBackend, _kernel
from pix2geo.backends.python_backend import kernels


def test_cuda_selection(backends):
    if "cuda" in backends:
        assert get_backend("cuda").name == "cuda"
        assert AutoBackend().select(20000).name == "cuda"
    else:
        with pytest.raises(BackendUnavailableError) as error:
            get_backend("cuda")
        assert error.value.__cause__ is not None
        assert AutoBackend().select(20000).name == backends[0]
    assert AutoBackend().select(1).name == backends[0]


def test_ray_output(backend_name):
    terrain = Terrain.from_array(
        np.full((2, 2), 123.0), Affine(0.01, 0, LON0 - 0.01, 0, -0.01, LAT0 + 0.01)
    )
    origin = ecef_reference(LAT0, LON0, 1123.0).reshape(1, 3)
    up = enu_axes_reference(LAT0, LON0)[2]
    backend = get_backend(backend_name)
    output = backend.trace_rays(terrain, origin, [-up, up])
    assert isinstance(output, RayOutput)
    for field in output:
        assert field.shape == (2,)
        assert field.dtype == np.float64
        assert field.flags.writeable
    np.testing.assert_array_equal(output.status, [RayStatus.HIT, RayStatus.SKY])
    for field, expected in zip(
        (output.t, output.lat, output.lon, output.height), (1000.0, LAT0, LON0, 123.0)
    ):
        np.testing.assert_allclose(
            field, [expected, np.nan], rtol=0, atol=BACKEND_ATOL[backend_name]
        )

    empty = backend.trace_rays(terrain, origin, np.empty((0, 3)))
    assert isinstance(empty, RayOutput)
    assert all(field.shape == (0,) for field in empty)


def test_kernel_bowring_matches_true_coordinates():
    rng = np.random.default_rng(5)
    lat = rng.uniform(-89.9, 89.9, 2000)
    lon = rng.uniform(-180, 180, 2000)
    h = rng.uniform(-1000, 50000, 2000)
    points = ecef_reference(lat, lon, h)
    for i in range(len(lat)):
        la, lo, hh = kernels.ecef_to_geodetic(tuple(points[i]))
        assert np.degrees(la) == pytest.approx(lat[i], abs=1e-10)
        assert np.degrees(lo) == pytest.approx(lon[i], abs=1e-10)
        assert hh == pytest.approx(h[i], abs=1e-6)


@pytest.mark.parametrize("make", ["wgs84", "utm", "pole", "near_pole"])
def test_kernel_grid_mapping_matches_pyproj(make, hills_terrain):
    ter = {
        "wgs84": lambda: hills_terrain,
        "utm": lambda: utm_terrain(300),
        "pole": lambda: polar_terrain(200),
        "near_pole": lambda: polar_terrain(200, spacing=1000.0, center=(150e3, -60e3)),
    }[make]()
    mapping = ter.grid_mapping()
    assert mapping.params.use_lut == (make != "wgs84")
    assert mapping.params.pole == (1 if "pole" in make else 0)
    rng = np.random.default_rng(9)
    gx = rng.uniform(0, ter.shape[1] - 1, 500)
    gy = rng.uniform(0, ter.shape[0] - 1, 500)
    lon, lat = ter.grid_to_lonlat(gx, gy)
    x, y, z = ecef_reference(lat, lon, 1234.0).T
    for i in range(len(gx)):
        kx, ky, kh = kernels.ecef_to_grid((x[i], y[i], z[i]), mapping)
        assert kx == pytest.approx(gx[i], abs=1e-3)
        assert ky == pytest.approx(gy[i], abs=1e-3)
        assert kh == pytest.approx(1234.0, abs=1e-6)


def test_backends_agree_on_projected_terrain(backends):
    ter = utm_terrain(300)
    origin = ecef_reference(LAT0, LON0, 2000.0)
    rng = np.random.default_rng(2)
    dirs = []
    for _ in range(200):
        pose = CameraPose.from_euler(
            LAT0, LON0, 2000.0, yaw=rng.uniform(0, 360), pitch=rng.uniform(-80, -10), roll=0
        )
        dirs.append(pose.rays_to_ecef(np.array([0.0, 0.0, 1.0])))
    dirs = np.array(dirs)
    ref = Geolocator(ter, backend="python").rays_to_geo(origin, dirs)
    assert ref.hit.mean() > 0.9
    for name in backends:
        res = Geolocator(ter, backend=name).rays_to_geo(origin, dirs)
        np.testing.assert_array_equal(res.hit, ref.hit)
        np.testing.assert_allclose(
            res.range, ref.range, rtol=0, atol=BACKEND_ATOL[name], equal_nan=True
        )


def counting_backend():
    """Count calls to each kernel function while running the Python backend."""
    calls = Counter()

    def counting(func):
        def wrapper(*args, **kwargs):
            calls[func.__name__] += 1
            return func(*args, **kwargs)

        return wrapper

    counted = _kernel.build_kernels(counting, counting, range)

    class CountingBackend(Backend):
        name = "counting"

        def _trace_rays(self, terrain, orig, dirs, limits):
            return _kernel.run_cpu_kernel(counted.trace_rays, terrain, orig, dirs, limits)

    return CountingBackend(), calls


def test_quadtree_prunes_cell_tests():
    # Flat terrain at 100 m with one 2000 m post in a corner. The post makes the
    # height band 2 km thick, so the shallow ray crosses about 200 cells in the band.
    n, res = 1000, 1.0 / 1000
    h = np.full((n, n), 100.0, np.float32)
    h[0, 0] = 2000.0
    ter = Terrain.from_array(h, Affine(res, 0, LON0 - n * res / 2, 0, -res, LAT0 + n * res / 2))
    pose = CameraPose.from_euler(LAT0, LON0, 1500.0, yaw=45, pitch=-5, roll=0)
    origin = ecef_reference(LAT0, LON0, 1500.0)
    d = pose.rays_to_ecef(np.array([0.0, 0.0, 1.0]))
    backend, calls = counting_backend()
    out = Geolocator(ter, backend=backend).rays_to_geo(origin, d)
    assert bool(out.hit)
    assert float(out.alt) == pytest.approx(100.0, abs=0.01)

    # The quadtree skips every cell above which the ray passes. Only the cells
    # near the hit get the exact test.
    assert calls["trace_segment"] > 25
    assert 0 < calls["bilinear_hit"] < 20


def test_walk_matches_a_test_of_each_cell():
    # Rough terrain with holes. The reference tests each cell, with no quadtree.
    rng = np.random.default_rng(4)
    rows, cols = 13, 21
    h = rng.uniform(0, 10, (rows + 1, cols + 1)).astype(np.float32)
    h[rng.uniform(size=h.shape) < 0.08] = np.nan
    ter = Terrain.from_array(h, Affine(1e-3, 0, LON0, 0, -1e-3, LAT0))
    surface = _kernel_data.TerrainData.from_terrain(ter).surface
    stack = np.empty((_kernel.stack_size(ter.pyramid.num_levels), 3), np.int64)

    def reference(x0, y0, z0, x1, y1, z1, curve):
        first = (2.0, _kernel.S_CONTINUE)
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        for i, j in np.ndindex(rows, cols):
            ta, tb = kernels.clip_slab(x0, dx, j, j + 1, 0.0, 1.0)
            ta, tb = kernels.clip_slab(y0, dy, i, i + 1, ta, tb)
            if ta > tb or np.isnan(h[i : i + 2, j : j + 2]).any():
                continue
            posts = h[[i, i, i + 1, i + 1], [j, j + 1, j, j + 1]].astype(float)
            t = kernels.bilinear_hit(
                tuple(posts), (x0 - j, y0 - i, z0), (dx, dy, dz), curve, ta, tb
            )
            if t >= 0.0:
                first = min(first, (t, _kernel.S_HIT))
            elif t == _kernel.BELOW:
                first = min(first, (ta, _kernel.S_HOLE))
        return first

    states = Counter()
    for n in range(3000):
        # Short, long and vertical segments. Some ends are outside the raster, and
        # half of the segments have their ends on the borders of the cells.
        size = rng.choice([0.0, 0.7, 3.0, 25.0])
        a = rng.uniform(-1, [cols + 1, rows + 1])
        b = a + rng.uniform(-size, size, 2)
        if n % 2:
            a, b = np.round(a), np.round(b)
        if (np.maximum(a, b) < 0).any() or (np.minimum(a, b) > [cols, rows]).any():
            continue
        z0, z1 = rng.uniform(4, 16), rng.uniform(-4, 12)
        curve = rng.choice([0.0, 3.0])
        t_ref, state_ref = reference(*a, z0, *b, z1, curve)
        row0, col0 = int(a[1]), int(a[0])
        t, state = kernels.trace_segment(
            surface, row0, col0,
            (a[0] - col0, a[1] - row0, z0), (b[0] - col0, b[1] - row0, z1), curve, stack,
        )  # fmt: skip
        states[state] += 1
        assert (state == _kernel.S_HIT) == (state_ref == _kernel.S_HIT)
        assert (state == _kernel.S_CONTINUE) == (state_ref == _kernel.S_CONTINUE)
        if state != _kernel.S_CONTINUE:
            assert t == pytest.approx(t_ref, abs=1e-9)
    assert min(states[_kernel.S_HIT], states[_kernel.S_CONTINUE], states[_kernel.S_HOLE]) > 100


def test_walk_starts_near_the_segment():
    # A vertical ray above one cell of a raster with 12 quadtree levels. The walk
    # tests only this cell, with one slab test for each grid axis.
    n, res = 2049, 1.0 / 3600
    ter = Terrain.from_array(
        np.zeros((n, n), np.float32),
        Affine(res, 0, LON0 - (n // 2 + 0.7) * res, 0, -res, LAT0 + (n // 2 + 0.7) * res),
    )
    assert ter.pyramid.num_levels == 12
    backend, calls = counting_backend()
    down = CameraPose.from_euler(LAT0, LON0, 100.0, yaw=0, pitch=-90, roll=0)
    ray = down.rays_to_ecef(np.array([0.0, 0.0, 1.0]))
    out = Geolocator(ter, backend=backend).rays_to_geo(ecef_reference(LAT0, LON0, 100.0), ray)
    assert float(out.range) == pytest.approx(100.0, abs=1e-6)
    assert calls["trace_segment"] == 1
    assert calls["clip_slab"] == 2


@pytest.mark.parametrize(
    ("lat", "alt", "pitch", "yaw", "expected"),
    [
        (LAT0, 900.0, 0, 0, RayStatus.OUTSIDE),  # it leaves the DEM below the high post
        (LAT0 - 0.5, 900.0, 0, 0, RayStatus.OUTSIDE),  # it goes across the DEM
        (LAT0 - 0.5, 900.0, 0, 90, RayStatus.OUTSIDE),  # it goes past the DEM
        (LAT0 - 0.5, -200.0, -30, 0, RayStatus.OUTSIDE),  # it goes through the earth
        (LAT0, -20000.0, 80, 0, RayStatus.UNDERGROUND),
        (LAT0, -20000.0, -80, 0, RayStatus.UNDERGROUND),
    ],
)
def test_rays_are_clipped_to_the_terrain(lat, alt, pitch, yaw, expected):
    # A flat DEM about 11 km wide with one post at 5000 m. In its height band, a
    # horizontal ray is more than 200 km long.
    n = 400
    h = np.full((n, n), 500.0, np.float32)
    h[0, 0] = 5000.0
    half = n / 7200
    ter = Terrain.from_array(h, Affine(1 / 3600, 0, LON0 - half, 0, -1 / 3600, LAT0 + half))
    backend, calls = counting_backend()
    geo = Geolocator(ter, backend=backend)
    pose = CameraPose.from_euler(lat, LON0, alt, yaw=yaw, pitch=pitch, roll=0)
    ray = pose.rays_to_ecef(np.array([0.0, 0.0, 1.0]))
    out = geo.rays_to_geo(ecef_reference(lat, LON0, alt), ray)
    assert RayStatus(int(out.status)) is expected

    # At most one point for each 500 m of the largest sphere, plus the start. A camera
    # outside the DEM and below its lowest post gives a larger sphere.
    _, radius = ter.bounding_sphere()
    if alt < 500.0:
        radius += 60e3
    assert calls["ecef_to_table"] <= 2 * radius / 500 + 2
    if lat == LAT0 and alt == 900.0:
        assert calls["ecef_to_table"] > 0


def test_numba_cache_works_in_a_new_process(tmp_path):
    pytest.importorskip("numba")
    script = """
import numpy as np
from affine import Affine
from pix2geo import Terrain, get_backend
from pix2geo.backends.numba_backend import kernels

terrain = Terrain.from_array(np.zeros((4, 4), np.float32), Affine(1, 0, 0, 0, -1, 4))
get_backend("numba").trace_rays(terrain, [[7e6, 0, 0]], [[-1.0, 0, 0]])
stats = kernels.trace_rays.stats
print(len(stats.cache_hits), len(stats.cache_misses))
"""
    env = {
        **os.environ,
        "NUMBA_CACHE_DIR": str(tmp_path),
        "PYTHONPATH": str(Path(_kernel.__file__).parents[2]),
    }

    # The first process compiles the kernel. The second one only loads it, and it
    # adds no files.
    counts, files = [], []
    for _ in range(2):
        run = subprocess.run(
            [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True
        )
        counts.append(run.stdout.split())
        files.append(sorted(p.name for p in tmp_path.rglob("*.nb*")))
    assert counts == [["0", "1"], ["1", "0"]]
    assert files[0] == files[1]


def test_numba_threads_with_the_workqueue_layer():
    # Numba uses this layer on systems without TBB and OpenMP. It stops the process
    # when two parallel kernels run at the same time.
    pytest.importorskip("numba")
    script = """
import threading
import numba
import numpy as np
from affine import Affine
from pix2geo import Terrain, get_backend

terrain = Terrain.from_array(np.zeros((64, 64), np.float32), Affine(1e-3, 0, 0, 0, -1e-3, 0.064))
backend = get_backend("numba")
orig = np.array([[6.4e6, 3e3, 3e3]])
dirs = np.tile([-1.0, 0.0, 0.0], (5000, 1))
start = threading.Barrier(4)
results = []

# The threads also make the first call, in which Numba chooses its layer.
def work():
    start.wait()
    for _ in range(50):
        results.append(backend.trace_rays(terrain, orig, dirs))

threads = [threading.Thread(target=work) for _ in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
want = backend.trace_rays(terrain, orig, dirs)
same = sum(np.array_equal(res, want, equal_nan=True) for res in results)
print(numba.threading_layer(), same, int(want.status.min()))
"""
    env = {
        **os.environ,
        "NUMBA_THREADING_LAYER": "workqueue",
        "PYTHONPATH": str(Path(_kernel.__file__).parents[2]),
    }
    run = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert run.stdout.split() == ["workqueue", "200", str(int(RayStatus.HIT))]


def test_host_bowring_matches_true_coordinates():
    # From 500 m below the surface up to 1000 km above it. NaN points stay NaN.
    rng = np.random.default_rng(6)
    lat = rng.uniform(-90, 90, 20000)
    lon = rng.uniform(-180, 180, 20000)
    h = rng.uniform(-500, 1e6, 20000)
    points = ecef_reference(lat, lon, h)
    points[0] = np.nan
    la, lo, hh = ecef_to_geodetic(points)
    assert np.isnan(la[0]) and np.isnan(lo[0]) and np.isnan(hh[0])
    np.testing.assert_allclose(la[1:], lat[1:], rtol=0, atol=1e-10)
    np.testing.assert_allclose(lo[1:], lon[1:], rtol=0, atol=1e-9)
    np.testing.assert_allclose(hh[1:], h[1:], rtol=0, atol=1e-6)


def test_host_geodetic_to_ecef_matches_proj():
    # Random points from 500 m below the surface up to 1000 km above it, then
    # the poles, the antimeridian and longitudes outside [-180, 180].
    rng = np.random.default_rng(7)
    lat = np.concatenate([rng.uniform(-90, 90, 20000), [90, -90, 0, 89.9999999, -45]])
    lon = np.concatenate([rng.uniform(-180, 180, 20000), [0, 180, -180, 540, -200]])
    h = np.concatenate([rng.uniform(-500, 1e6, 20000), [0, 100, 1e6, -400, 5]])
    want = ecef_reference(lat, lon, h)
    np.testing.assert_allclose(geodetic_to_ecef(lat, lon, h), want, rtol=0, atol=1e-8)

    # One point uses Python floats, with the same steps. One point in 0-d
    # arrays uses the NumPy steps.
    for i in (0, 20000, 20001, 20003, 20004):
        for point in ((lat[i], lon[i], h[i]), (np.array(lat[i]), np.array(lon[i]), np.array(h[i]))):
            got = geodetic_to_ecef(*point)
            assert got.shape == (3,)
            np.testing.assert_allclose(got, want[i], rtol=0, atol=1e-8)

    # The inputs broadcast against each other.
    grid = (lat[:300, None], lon[None, :400], 250.0)
    want = ecef_reference(*grid)
    got = geodetic_to_ecef(*grid)
    assert got.shape == (300, 400, 3)
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-8)

    # An infinite angle gives NaN, also for one point.
    with np.errstate(invalid="ignore"):
        assert np.isnan(geodetic_to_ecef(np.inf, 0.0, 0.0)).all()
        assert np.isnan(geodetic_to_ecef([10.0], [-np.inf], [0.0])[0, :2]).all()


def test_kernel_ellipsoid_hits_match_numpy():
    # Random rays from points between 100 m below the surface and 1000 km above it.
    rng = np.random.default_rng(3)
    n = 500
    lat = rng.uniform(-89, 89, n)
    lon = rng.uniform(-180, 180, n)
    alt = rng.uniform(-100, 1e6, n)
    o = ecef_reference(lat, lon, alt)
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    for h in (-500.0, 0.0, 9000.0):
        near, far = ray_ellipsoid_intersection(o, d, h)
        assert 0 < np.isnan(near).mean() < 1
        for i in range(n):
            kn, kf = kernels.ellipsoid_hits(tuple(o[i]), tuple(d[i]), WGS84_A + h, WGS84_B + h, 0.0)
            assert kn == pytest.approx(near[i], rel=1e-9, abs=1e-6, nan_ok=True)
            assert kf == pytest.approx(far[i], rel=1e-9, abs=1e-6, nan_ok=True)


@pytest.mark.skipif("cuda" not in available_backends(), reason="needs the CUDA backend")
def test_cuda_terrain_cache_is_per_device():
    from pix2geo.backends import cuda_backend

    # Simulate a device switch on a single GPU while doing real uploads.
    terrain = utm_terrain(30)
    first = cuda_backend._device_terrain(terrain, 0)
    second = cuda_backend._device_terrain(terrain, 1)
    assert second is not first
    assert cuda_backend._device_terrain(terrain, 1) is second
    assert cuda_backend._device_terrain(terrain, 0) is first
    data = _kernel_data.TerrainData.from_terrain(terrain)
    assert first.mapping.params is data.mapping.params
    for host, gpu in zip(data.surface, first.surface):
        np.testing.assert_array_equal(host, gpu.copy_to_host())
    np.testing.assert_array_equal(data.mapping.lut_x, first.mapping.lut_x.copy_to_host())
    np.testing.assert_array_equal(data.mapping.lut_y, first.mapping.lut_y.copy_to_host())
    assert first.surface.offsets.dtype == np.int64
    assert first.surface.shapes.dtype == np.int32


@pytest.mark.skipif("cuda" not in available_backends(), reason="needs the CUDA backend")
def test_cuda_float32_walk_keeps_precision_on_wide_raster():
    # A raster 40000 columns wide, with the camera near column 39000. There,
    # float32 grid coordinates are 0.004 cells (9 cm) apart. The walk uses
    # coordinates relative to each segment, so the hits keep millimeter precision.
    rows, cols, res = 128, 40000, 1.0 / 3600
    yy, xx = np.mgrid[0:rows, 0:cols].astype(np.float32)
    h = (1000 + 50 * np.sin(xx / 13.0) * np.cos(yy / 7.0)).astype(np.float32)
    transform = Affine(res, 0, LON0 - 39000 * res, 0, -res, LAT0 + rows * res / 2)
    ter = Terrain.from_array(h, transform, "EPSG:4326")
    cam = CameraIntrinsics.from_fov(640, 480, hfov=60)
    pose = CameraPose.from_euler(LAT0, LON0, 2000.0, yaw=270, pitch=-35, roll=0)
    uv = np.stack(np.meshgrid(np.arange(0, 640, 64.0), np.arange(240, 480, 24.0)), -1)

    ref = Geolocator(ter, backend="python").pixel_to_geo(cam, pose, uv)
    out = Geolocator(ter, backend="cuda").pixel_to_geo(cam, pose, uv)
    assert ref.hit.all()
    np.testing.assert_array_equal(out.hit, ref.hit)
    np.testing.assert_allclose(out.range, ref.range, rtol=0, atol=2e-3)


@pytest.mark.skipif("cuda" not in available_backends(), reason="needs the CUDA backend")
def test_cuda_grid_stride_reuses_stack(hills_terrain):
    from pix2geo.backends import cuda_backend

    # Repeat a pattern of different rays across more than two full device
    # grids. Each thread must start each walk with an empty stack.
    device = cuda_backend.cuda.get_current_device()
    n = 2 * device.MULTIPROCESSOR_COUNT * device.MAX_THREADS_PER_MULTIPROCESSOR + 1
    pose = CameraPose.from_euler(LAT0, LON0, 3000, yaw=10, pitch=-35, roll=0)
    rays = np.array([[0, 0, 1], [1, 0, 1], [0, -1, 1], [0, 1, 1], [-1, 0, 1]], float)
    dirs = pose.rays_to_ecef(rays / np.linalg.norm(rays, axis=1, keepdims=True))
    orig = ecef_reference(LAT0, LON0, 3000).reshape(1, 3)
    backend = get_backend("cuda")
    ref = backend.trace_rays(hills_terrain, orig, dirs, refraction=0.17)
    indices = np.random.default_rng(12).integers(len(dirs), size=n)
    got = backend.trace_rays(hills_terrain, orig, dirs[indices], refraction=0.17)
    for actual, expected in zip(got, ref):
        np.testing.assert_array_equal(actual, expected[indices])
