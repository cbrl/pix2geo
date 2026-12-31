import threading
import warnings
from dataclasses import dataclass, make_dataclass
from typing import NamedTuple

import numpy as np
import pytest
from affine import Affine

from conftest import (
    BACKEND_ATOL,
    LAT0,
    LON0,
    UTM,
    ecef_reference,
    enu_axes_reference,
    geodetic_reference,
    hills,
    polar_terrain,
    utm_terrain,
    utm_transform,
)
from pix2geo import (
    CameraIntrinsics,
    CameraPose,
    Geolocator,
    RayStatus,
    Terrain,
    ray_ellipsoid_intersection,
)

CAM = CameraIntrinsics.from_fov(640, 480, hfov=60)


def flat_terrain(height=500.0, n=600, res=1.0 / 1000):
    h = np.full((n, n), height, np.float32)
    tr = Affine(res, 0, LON0 - n * res / 2, 0, -res, LAT0 + n * res / 2)
    return Terrain.from_array(h, tr, "EPSG:4326")


def march_reference(terrain, origin, direction, t_max, step=0.05):
    """Brute-force first crossing by dense sampling along the exact ECEF ray."""
    t = np.arange(0.0, t_max, step)
    p = origin + t[:, None] * direction
    lat, lon, h = geodetic_reference(p)
    g = h - terrain.height_at(lat, lon)
    below = np.flatnonzero(g <= 0)
    if below.size == 0:
        return np.nan
    k = below[0]
    if k == 0:
        return 0.0
    return t[k - 1] + step * g[k - 1] / (g[k - 1] - g[k])


def test_flat_terrain_matches_ellipsoid(backend_name):
    ter = flat_terrain(500.0)
    geo = Geolocator(ter, backend=backend_name)
    pose = CameraPose.from_euler(LAT0, LON0, 2500.0, yaw=60, pitch=-35, roll=10)
    uv = np.stack(np.meshgrid(np.linspace(0, 639, 9), np.linspace(0, 479, 7)), -1)
    res = geo.pixel_to_geo(CAM, pose, uv)
    assert res.hit.all()
    np.testing.assert_allclose(res.alt, 500.0, atol=0.02)
    o = geo.camera_position_ecef(pose)
    d = pose.rays_to_ecef(CAM.pixel_to_ray(uv[..., 0], uv[..., 1]))
    t_ref, _ = ray_ellipsoid_intersection(o, d, 500.0)
    np.testing.assert_allclose(res.range, t_ref, atol=0.05)


@pytest.mark.parametrize("pitch", [-1.5, -5])
def test_long_segments_follow_the_earth_curvature(backend_name, pitch):
    # The ellipsoid gives an exact reference. One high post forces long segments.
    # Linear height interpolation overshoots by 8 cm halfway along a 2 km
    # segment, enough to shift the range by up to 24 cm.
    n, res = 700, 1.0 / 3600
    h = np.zeros((n, n), np.float32)
    h[0, 0] = 1000.0
    ter = Terrain.from_array(h, Affine(res, 0, LON0 - n * res / 2, 0, -res, LAT0 + n * res / 2))
    geo = Geolocator(ter, backend=backend_name, max_segment_length=2000.0)
    rng = np.random.default_rng(8)
    alt = rng.uniform(50.0, 200.0, 60)
    o = ecef_reference(LAT0, LON0, alt)
    poses = [
        CameraPose.from_euler(LAT0, LON0, 0.0, yaw=yaw, pitch=pitch, roll=0)
        for yaw in rng.uniform(0, 360, 60)
    ]
    d = np.array([pose.rays_to_ecef([0.0, 0.0, 1.0]) for pose in poses])
    res = geo.rays_to_geo(o, d)
    t_ref, _ = ray_ellipsoid_intersection(o, d, 0.0)
    assert res.hit.all()
    np.testing.assert_allclose(res.range, t_ref, rtol=0, atol=5e-3)


def test_matches_brute_force(hills_terrain, backend_name):
    geo = Geolocator(hills_terrain, backend=backend_name, max_segment_length=100.0)
    rng = np.random.default_rng(7)
    origin = ecef_reference(LAT0, LON0, 2200.0)
    for _ in range(15):
        pose = CameraPose.from_euler(
            LAT0, LON0, 2200.0, yaw=rng.uniform(0, 360), pitch=rng.uniform(-40, -8), roll=0
        )
        d = pose.rays_to_ecef(np.array([0.0, 0.0, 1.0]))
        res = geo.rays_to_geo(origin, d)
        ref = march_reference(hills_terrain, origin, d, t_max=20000.0, step=0.5)
        assert np.isfinite(ref)
        assert float(res.range) == pytest.approx(ref, abs=0.05)


def test_roundtrip_ground_points(hills_terrain, backend_name):
    geo = Geolocator(hills_terrain, backend=backend_name)
    cam = CameraIntrinsics.from_fov(1920, 1080, hfov=70)
    pose = CameraPose.from_euler(LAT0 - 0.03, LON0 + 0.02, 6000.0, yaw=320, pitch=-55, roll=3)
    rng = np.random.default_rng(11)
    lat = LAT0 + rng.uniform(-0.06, 0.06, 4000)
    lon = LON0 + rng.uniform(-0.06, 0.06, 4000)
    alt = hills_terrain.height_at(lat, lon)
    u, v, visible = geo.geo_to_pixel(cam, pose, lat, lon, alt, check_occlusion=True)
    assert visible.sum() > 500
    res = geo.pixel_to_geo(cam, pose, np.c_[u[visible], v[visible]])
    assert res.hit.all()
    # The ENU distance is the same as the ECEF distance.
    found = ecef_reference(res.lat, res.lon, res.alt)
    err = np.linalg.norm(found - ecef_reference(lat[visible], lon[visible], alt[visible]), axis=-1)
    assert np.max(err) < 0.05


def test_occlusion_casts_only_points_in_view(hills_terrain, monkeypatch):
    geo = Geolocator(hills_terrain, backend="python")
    pose = CameraPose.from_euler(LAT0, LON0, 2200.0, yaw=20, pitch=-12, roll=0)
    rng = np.random.default_rng(5)
    lat = LAT0 + rng.uniform(-0.2, 0.2, 600)
    lon = LON0 + rng.uniform(-0.2, 0.2, 600)
    alt = hills_terrain.height_at(lat, lon)
    _, _, in_view = geo.geo_to_pixel(CAM, pose, lat, lon, alt)

    # A ray from the camera to each point in view, as the reference.
    cam = geo.camera_position_ecef(pose)
    vec = ecef_reference(lat, lon, alt)[in_view] - cam
    first = geo.rays_to_geo(cam, vec)
    expected = in_view.copy()
    expected[in_view] = ~(first.hit & (first.range < np.linalg.norm(vec, axis=-1) - 1.0))

    # Only the points in view need a ray.
    calls = []
    trace = geo._trace

    def record_trace(o, d, targets):
        calls.append(len(d))
        return trace(o, d, targets)

    monkeypatch.setattr(geo, "_trace", record_trace)
    _, _, visible = geo.geo_to_pixel(CAM, pose, lat, lon, alt, check_occlusion=True)
    assert calls == [in_view.sum()]
    assert 0 < visible.sum() < in_view.sum()
    np.testing.assert_array_equal(visible, expected)

    # One point gives one NumPy bool, as before.
    k = int(np.flatnonzero(in_view)[0])
    _, _, one = geo.geo_to_pixel(CAM, pose, lat[k], lon[k], alt[k], check_occlusion=True)
    assert isinstance(one, np.bool_) and one == expected[k]


def test_backends_agree(hills_terrain, backends):
    pose = CameraPose.from_euler(LAT0 + 0.05, LON0, 4000.0, yaw=200, pitch=-25, roll=-4)
    uv = np.stack(np.meshgrid(np.arange(0, 640, 16.0), np.arange(0, 480, 16.0)), -1)
    ref = Geolocator(hills_terrain, backend="python").pixel_to_geo(CAM, pose, uv)
    for name in backends:
        res = Geolocator(hills_terrain, backend=name).pixel_to_geo(CAM, pose, uv)
        np.testing.assert_array_equal(res.hit, ref.hit)
        np.testing.assert_allclose(
            res.range, ref.range, rtol=0, atol=BACKEND_ATOL[name], equal_nan=True
        )


def test_sky_misses_and_fallback(hills_terrain):
    geo = Geolocator(hills_terrain)
    pose = CameraPose.from_euler(LAT0, LON0, 3000.0, yaw=0, pitch=30, roll=0)
    res = geo.pixel_to_geo(CAM, pose, (CAM.cx, CAM.cy))
    assert not bool(res.hit) and np.isnan(res.lat)
    # Looking down but far outside the DEM: fallback to a constant height.
    pose = CameraPose.from_euler(LAT0 + 3.0, LON0, 3000.0, yaw=0, pitch=-60, roll=0)
    res = geo.pixel_to_geo(CAM, pose, (CAM.cx, CAM.cy))
    assert np.isnan(res.lat)
    res = geo.pixel_to_geo(CAM, pose, (CAM.cx, CAM.cy), fallback_height=100.0)
    assert not bool(res.hit)
    assert float(res.alt) == pytest.approx(100.0, abs=0.05)


def test_max_range(hills_terrain):
    pose = CameraPose.from_euler(LAT0, LON0, 3000.0, yaw=0, pitch=-20, roll=0)
    full = Geolocator(hills_terrain).pixel_to_geo(CAM, pose, (CAM.cx, CAM.cy))
    short = Geolocator(hills_terrain, max_range=float(full.range) - 10).pixel_to_geo(
        CAM, pose, (CAM.cx, CAM.cy)
    )
    assert bool(full.hit) and not bool(short.hit)


def test_nodata_hole_is_transparent(backend_name):
    h, tr = hills(rows=200, cols=200)
    h[90:110, 90:110] = np.nan
    ter = Terrain.from_array(h, tr, "EPSG:4326")
    lon, lat = ter.grid_to_lonlat(100.0, 100.0)
    pose = CameraPose.from_euler(float(lat), float(lon), 3000.0, yaw=0, pitch=-90, roll=0)
    res = Geolocator(ter, backend=backend_name).pixel_to_geo(CAM, pose, (CAM.cx, CAM.cy))
    assert not bool(res.hit)
    filled = Terrain.from_array(h, tr, "EPSG:4326", fill_nodata=1000.0)
    res = Geolocator(filled, backend=backend_name).pixel_to_geo(CAM, pose, (CAM.cx, CAM.cy))
    assert float(res.alt) == pytest.approx(1000.0, abs=0.01)


@pytest.mark.parametrize("segment", [20.0, 500.0])
@pytest.mark.parametrize("flip", [False, True])
def test_shared_edge_next_to_hole(backend_name, segment, flip):
    # The equator follows the common edge of two rows of cells. A hole in
    # one row can make the walk see a later, underground cell first.
    step = 0.0005
    h = np.array([[np.nan, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 100, -100]])
    transform = Affine(step, 0, -0.5 * step, 0, -step, 1.5 * step)
    terrain = Terrain.from_array(h[::-1] if flip else h, transform)
    geo = Geolocator(terrain, backend_name, max_segment_length=segment)
    origin = ecef_reference(0, 0.25 * step, 20)
    target = ecef_reference(0, 0.75 * step, 0)
    result = geo.rays_to_geo(origin, target - origin)
    assert result.hit
    assert float(result.range) == pytest.approx(np.linalg.norm(target - origin), abs=1e-3)
    assert terrain.height_at(result.lat, result.lon) == 0
    np.testing.assert_allclose(geo.hit_geometry(origin, result).normal, [0, 0, 1], atol=1e-6)


def test_raster_with_one_cell(backend_name):
    # This raster has no quadtree level above its cell.
    h = np.array([[100.0, 110.0], [120.0, 130.0]])
    ter = Terrain.from_array(h, Affine(0.01, 0, LON0 - 0.01, 0, -0.01, LAT0 + 0.01))
    assert ter.pyramid.num_levels == 1 and ter.pyramid.data.size == 0
    down = CameraPose.from_euler(LAT0, LON0, 1000.0, yaw=0, pitch=-90, roll=0)
    res = Geolocator(ter, backend=backend_name).pixel_to_geo(CAM, down, CENTER)
    assert bool(res.hit) and float(res.alt) == pytest.approx(115.0, abs=0.01)


def test_ecef_and_alt_msl_are_computed_on_request():
    class CountingGeoid:
        calls = 0

        def undulation(self, lat, lon):
            assert np.isfinite(lat).all() and np.isfinite(lon).all()
            self.calls += 1
            return -20.0 + 0.1 * np.asarray(lat)

    h, tr = hills()
    geoid = CountingGeoid()
    geo = Geolocator(Terrain.from_array(h, tr, "EPSG:4326", geoid=geoid), backend="python")
    pose = CameraPose.from_euler(LAT0, LON0, 3000.0, yaw=45, pitch=-15, roll=0)
    uv = np.stack(np.meshgrid([50.0, 320.0, 600.0], [10.0, 100.0, 300.0, 470.0]), axis=-1)
    geoid.calls = 0
    res = geo.pixel_to_geo(CAM, pose, uv)
    assert 0 < res.hit.sum() < res.hit.size

    # Slicing should leave both cached properties unevaluated.
    part = res[1:, ::2]
    assert geoid.calls == 0
    assert not {"ecef", "alt_msl"} & (vars(res).keys() | vars(part).keys())

    # The second access does no work.
    assert res.alt_msl is res.alt_msl and res.ecef is res.ecef
    assert geoid.calls == 1
    np.testing.assert_allclose(res.alt_msl, res.alt + 20.0 - 0.1 * res.lat, rtol=0, atol=1e-9)

    # The position is on the ray. A miss gives NaN.
    d = pose.rays_to_ecef(CAM.pixel_to_ray(uv[..., 0], uv[..., 1]))
    point = geo.camera_position_ecef(pose) + res.range[..., None] * d
    np.testing.assert_allclose(res.ecef, point, rtol=0, atol=1e-6)
    assert (np.isnan(res.ecef).all(axis=-1) == ~res.hit).all()

    # A selection has the same values, also for one ray.
    np.testing.assert_array_equal(part.ecef, res.ecef[1:, ::2])
    np.testing.assert_array_equal(part.alt_msl, res.alt_msl[1:, ::2])
    one = res[2, 1]
    np.testing.assert_allclose(one.ecef, res.ecef[2, 1], rtol=0, atol=1e-8)
    assert float(one.alt_msl) == res.alt_msl[2, 1]


def test_geoid_and_altitude_references():
    h, tr = hills()
    ortho = Terrain.from_array(h, tr, "EPSG:4326", geoid=-20.0)
    ellip = Terrain.from_array(h - 20.0, tr, "EPSG:4326")
    pose = CameraPose.from_euler(LAT0, LON0, 3000.0, yaw=45, pitch=-50, roll=0)
    uv = np.array([[100.0, 100.0], [500.0, 400.0]])
    a = Geolocator(ortho).pixel_to_geo(CAM, pose, uv)
    b = Geolocator(ellip).pixel_to_geo(CAM, pose, uv)
    np.testing.assert_allclose(a.as_array(), b.as_array(), atol=1e-6)
    np.testing.assert_allclose(a.alt_msl, a.alt + 20.0, atol=1e-9)
    assert b.alt_msl is None
    # Camera altitude 3020 m above the geoid is 3000 m above the ellipsoid.
    msl = Geolocator(ortho).pixel_to_geo(CAM, pose.with_altitude(3020.0, "geoid"), uv)
    np.testing.assert_allclose(msl.range, a.range, atol=1e-6)
    # AGL altitude is relative to the terrain below the camera.
    ground = float(ortho.height_at(LAT0, LON0))
    agl = Geolocator(ortho).pixel_to_geo(CAM, pose.with_altitude(3000.0 - ground, "agl"), uv)
    np.testing.assert_allclose(agl.range, a.range, atol=1e-6)


def test_utm_terrain():
    ter = utm_terrain(400)
    geo = Geolocator(ter)
    pose = CameraPose.from_euler(LAT0, LON0, 2500.0, yaw=135, pitch=-40, roll=0)
    uv = np.stack(np.meshgrid(np.arange(0, 640, 32.0), np.arange(0, 480, 32.0)), -1)
    res = geo.pixel_to_geo(CAM, pose, uv)
    assert res.hit.all()
    np.testing.assert_allclose(res.alt, ter.height_at(res.lat, res.lon), atol=0.01)


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("offset", [-0.000002, 0.000002])
def test_global_wrap_crossing(backend_name, direction, offset):
    # A remote ridge raises the clip ceiling. The segment straddles the
    # seam, with the true hit either just before or just after the split.
    h = np.full((3, 361), 100, np.float32)
    h[:, 179:182] = 200
    terrain = Terrain.from_array(h, Affine(1, 0, -180.5, 0, -0.01, 0.015))
    target = direction * (180 + offset)
    pose = CameraPose.look_at(0, direction * 179.99, 1100, 0, target, 100)
    result = Geolocator(terrain, backend_name).pixel_to_geo(CAM, pose, (CAM.cx, CAM.cy))
    assert result.hit
    assert (float(result.lon) - target + 180) % 360 - 180 == pytest.approx(0, abs=1e-7)
    assert float(result.alt) == pytest.approx(terrain.height_at(result.lat, result.lon), abs=0.01)


def test_antimeridian():
    # A DEM from 179.5 E to 180.5 E (= 179.5 W), stored with longitudes > 180.
    n = 400
    res = 1.0 / n
    h = np.full((n, n), 50.0, np.float32)
    ter = Terrain.from_array(h, Affine(res, 0, 179.5, 0, -res, 10.5), "EPSG:4326")
    # The camera is east of the antimeridian. It looks west, across it.
    pose = CameraPose.from_euler(10.3, -179.99, 2000.0, yaw=270, pitch=-30, roll=0)
    out = Geolocator(ter).pixel_to_geo(CAM, pose, (CAM.cx, CAM.cy))
    assert bool(out.hit)
    assert 179.5 < float(out.lon) < 180.0
    assert float(out.alt) == pytest.approx(50.0, abs=0.01)


@pytest.mark.parametrize(
    "kwargs",
    [{"max_range": 0.0}, {"max_segment_length": -1.0}, {"batch_size": 0}],
)
def test_geolocator_validation(hills_terrain, kwargs):
    with pytest.raises(ValueError):
        Geolocator(hills_terrain, **kwargs)


# ---- Ray status -------------------------------------------------------------

CENTER = (CAM.cx, CAM.cy)

# The DEM of the status tests: 400 x 400 posts at 500 m, about 12 km wide.
N_FLAT = 400
SOUTH_EDGE = LAT0 - N_FLAT / 7200
HOLE_LAT = LAT0 + 55 / 3600


def holed_terrain():
    """A flat DEM at 500 m with a hole from 0.9 to 2.5 km north of the center.

    One low and one high corner post make the height band deep, so a ray can go
    far below the surface before it leaves the band.
    """
    h = np.full((N_FLAT, N_FLAT), 500.0, np.float32)
    h[0, 0] = 0.0
    h[0, -1] = 2000.0
    h[120:170, 190:210] = np.nan
    half = N_FLAT / 7200
    return Terrain.from_array(h, Affine(1 / 3600, 0, LON0 - half, 0, -1 / 3600, LAT0 + half))


@pytest.mark.parametrize("segment", [500.0, 40.0])
@pytest.mark.parametrize(
    ("lat", "alt", "pitch", "expected"),
    [
        (LAT0, 900.0, -60, RayStatus.HIT),
        (LAT0, 900.0, 45, RayStatus.SKY),
        (LAT0, 9000.0, 10, RayStatus.SKY),  # it never gets to the height band
        (LAT0, 900.0, 0, RayStatus.OUTSIDE),  # it leaves the DEM below its highest post
        (LAT0 + 1.0, 900.0, -30, RayStatus.OUTSIDE),  # it never gets to the DEM
        (SOUTH_EDGE - 0.02, 400.0, 0, RayStatus.OUTSIDE),  # it comes in below the edge
        (LAT0, 700.0, -10, RayStatus.HOLE),  # it meets the far side of the hole
        (HOLE_LAT, 700.0, -90, RayStatus.HOLE),  # it goes down to the lowest height
        (LAT0, 450.0, 45, RayStatus.UNDERGROUND),
        (LAT0, 450.0, -45, RayStatus.UNDERGROUND),
        (LAT0, -300.0, 80, RayStatus.UNDERGROUND),  # below the lowest post too
    ],
)
def test_status(backend_name, lat, alt, pitch, expected, segment):
    geo = Geolocator(holed_terrain(), backend=backend_name, max_segment_length=segment)
    pose = CameraPose.from_euler(lat, LON0, alt, yaw=0, pitch=pitch, roll=0)
    res = geo.pixel_to_geo(CAM, pose, CENTER)
    assert RayStatus(int(res.status)) is expected
    assert bool(res.hit) == (expected is RayStatus.HIT)

    # Only a hit has a position, and it is on the terrain.
    if expected is RayStatus.HIT:
        assert float(res.alt) == pytest.approx(500.0, abs=0.01)
    else:
        assert np.isnan([res.lat, res.lon, res.alt, res.range, *res.ecef]).all()


def test_status_max_range_and_invalid(backend_name):
    ter = holed_terrain()
    down = CameraPose.from_euler(LAT0, LON0, 900.0, yaw=0, pitch=-90, roll=0)
    short = Geolocator(ter, backend=backend_name, max_range=300.0)
    assert int(short.pixel_to_geo(CAM, down, CENTER).status) == RayStatus.MAX_RANGE
    # Also when the ray ends above the height band.
    high = down.with_altitude(5000.0)
    assert int(short.pixel_to_geo(CAM, high, CENTER).status) == RayStatus.MAX_RANGE

    # A pixel outside the valid area of the lens model has no ray.
    lens = CameraIntrinsics.from_fov(1920, 1080, hfov=80, dist=(-0.3, 0, 0, 0))
    res = Geolocator(ter, backend=backend_name).pixel_to_geo(lens, down, [(0, 0), (960, 540)])
    assert res.status.tolist() == [RayStatus.INVALID, RayStatus.HIT]
    assert res[1:].status.tolist() == [RayStatus.HIT]


def test_camera_on_the_surface(hills_terrain, backend_name):
    geo = Geolocator(hills_terrain, backend=backend_name)
    up = CameraPose.from_euler(LAT0, LON0, 0.0, yaw=0, pitch=60, roll=0, alt_ref="agl")
    assert int(geo.pixel_to_geo(CAM, up, CENTER).status) == RayStatus.SKY
    down = CameraPose.from_euler(LAT0, LON0, 0.0, yaw=0, pitch=-60, roll=0, alt_ref="agl")
    res = geo.pixel_to_geo(CAM, down, CENTER)
    assert bool(res.hit) and float(res.range) == pytest.approx(0.0, abs=0.01)


def test_occlusion_past_range_limit(backend_name):
    h = np.zeros((21, 101), np.float32)
    h[:, 60] = 100
    ter = Terrain.from_array(h, Affine(0.0001, 0, -0.00105, 0, -0.0001, 0.00105))
    pose = CameraPose.look_at(0, 0, 100, 0, 0.008, 0)
    geo = Geolocator(ter, backend_name, max_range=100, batch_size=2)
    assert geo.pixel_to_geo(CAM, pose, CENTER).status == RayStatus.MAX_RANGE
    # Both ground points exceed the forward range limit. Only the far one is hidden.
    _, _, seen = geo.geo_to_pixel(CAM, pose, 0, [0.004, 0.008, 0.004], 0, check_occlusion=True)
    assert seen.tolist() == [True, False, True]


@pytest.mark.parametrize("low", [0, -100])
@pytest.mark.parametrize("refraction", [0.0, 0.17])
def test_occlusion_below_height_band(backend_name, low, refraction):
    # The first crossing is in a gap. The ray then passes 5 m below known
    # terrain. Changing an unrelated corner must not change visibility.
    h = np.zeros((21, 301), np.float32)
    h[:, 55:120] = np.nan
    h[0, 0] = low
    ter = Terrain.from_array(h, Affine(0.001, 0, -0.0105, 0, -0.001, 0.0105))
    pose = CameraPose.look_at(0, 0, 10, 0, 0.2, 0)
    geo = Geolocator(ter, backend_name, refraction=refraction)
    assert geo.pixel_to_geo(CAM, pose, CENTER).status == RayStatus.HOLE
    _, _, seen = geo.geo_to_pixel(CAM, pose, 0, 0.2, 0, check_occlusion=True)
    assert not seen


def test_occlusion_through_a_hole(backend_name):
    # The line of sight goes below the surface in the hole, then below the DEM
    # north of it. It has no terrain hit, but it does not see the last point.
    geo = Geolocator(holed_terrain(), backend=backend_name)
    pose = CameraPose.from_euler(LAT0, LON0, 700.0, yaw=0, pitch=-10, roll=0)
    o, d = geo.camera_position_ecef(pose), pose.rays_to_ecef([0.0, 0.0, 1.0])
    for distance, seen in ((800.0, True), (2000.0, True), (3000.0, False)):
        lat, lon, alt = geodetic_reference(o + distance * d)
        _, _, visible = geo.geo_to_pixel(CAM, pose, lat, lon, alt, check_occlusion=True)
        assert bool(visible) == seen


@pytest.mark.parametrize(
    ("crs", "n", "spacing"),
    [
        (UTM, 300, 30.0),
        (UTM, 12, 4.0),  # 44 m wide, so both ends of each segment are outside the raster
        ("EPSG:3031", 300, 30.0),  # the south pole is in the center
    ],
)
def test_terrain_near_the_edge_of_a_projected_raster(backend_name, crs, n, spacing):
    # A flat DEM at 900 m. One high post makes the height band deep, so the
    # segments are long.
    h = np.full((n, n), 900.0, np.float32)
    h[0, 0] = 2500.0
    half = n * spacing / 2
    polar = Affine(spacing, 0, -half, 0, -spacing, half)
    ter = Terrain.from_array(h, utm_transform(n, n, spacing) if crs == UTM else polar, crs)
    geo = Geolocator(ter, backend=backend_name)

    # Points on the ground from 0.1 to 40 posts inside each edge. The cameras are 3 to
    # 7 km outside the same edge.
    rng = np.random.default_rng(12)
    m = 400
    inside = np.minimum(np.geomspace(0.1, 40.0, m), (n - 1) / 2)
    along = rng.uniform(0.2, 0.8, m) * (n - 1)
    outside = -rng.uniform(3000.0, 7000.0, m) / spacing
    for flip in (False, True):
        for swap in (False, True):
            ends = []
            for across, height in ((inside, 900.0), (outside, 2400.0)):
                p = n - 1 - across if flip else across
                x, y = (along, p) if swap else (p, along)
                lon, lat = ter.grid_to_lonlat(x, y)
                ends.append(ecef_reference(lat, lon, height))
            target, camera = ends
            res = geo.rays_to_geo(camera, target - camera)
            assert (res.status == RayStatus.HIT).all()
            distance = np.linalg.norm(target - camera, axis=-1)
            np.testing.assert_allclose(res.range, distance, rtol=0, atol=0.02)


# ---- Lens model and polar rasters -------------------------------------------


def test_point_outside_the_lens_area_is_not_visible():
    # The distortion polynomial puts a point 61 degrees off the axis near the
    # center of the image.
    cam = CameraIntrinsics.from_fov(1920, 1080, hfov=80, dist=(-0.3, 0, 0, 0))
    geo = Geolocator(flat_terrain(), backend="python")
    pose = CameraPose.from_euler(LAT0, LON0, 1000.0, yaw=0, pitch=0, roll=0)
    off_axis = CameraPose.from_euler(LAT0, LON0, 1000.0, yaw=61, pitch=0, roll=0)
    point = geo.camera_position_ecef(pose) + 1000.0 * off_axis.rays_to_ecef([0.0, 0.0, 1.0])
    u, v, visible = geo.geo_to_pixel(cam, pose, *geodetic_reference(point))
    assert np.isnan(u) and np.isnan(v) and not visible


@pytest.mark.parametrize(("crs", "pole"), [("EPSG:3413", 90.0), ("EPSG:3031", -90.0)])
def test_raster_that_holds_a_pole(backend_name, crs, pole):
    ter = polar_terrain(200, crs=crs)
    geo = Geolocator(ter, backend=backend_name)

    # Slant rays over the pole, from cameras around it and at it.
    for off, lon in ((0.0, 0.0), (0.001, 20.0), (0.03, -100.0), (0.06, 170.0)):
        lat = pole - np.sign(pole) * off
        pose = CameraPose.from_euler(lat, lon, 2500.0, yaw=30, pitch=-60, roll=0)
        res = geo.pixel_to_geo(CAM, pose, [(0, 0), CENTER, (639, 479)])
        assert res.hit.all()
        np.testing.assert_allclose(res.alt, ter.height_at(res.lat, res.lon), atol=0.02)


# ---- Quality of the hits ----------------------------------------------------


def test_hit_geometry_on_flat_terrain():
    # The terrain is the ellipsoid at 500 m. The upper pixels see the sky. The middle
    # ones stop at the largest range, so they get a point on the fallback surface,
    # which is below the terrain.
    geo = Geolocator(flat_terrain(500.0, n=200), backend="python", max_range=1000.0)
    pose = CameraPose.from_euler(LAT0, LON0, 900.0, yaw=60, pitch=-12, roll=4)
    px = np.stack(np.meshgrid(np.linspace(0, 639, 5), np.linspace(0, 479, 6)), -1)
    res = geo.pixel_to_geo(CAM, pose, px, fallback_height=490.0)
    q = geo.hit_geometry(pose, res)
    fallback = ~res.hit & np.isfinite(geo.terrain.height_at(res.lat, res.lon))
    kinds = [res.hit, fallback, np.isnan(res.lat)]
    assert all(kind.any() for kind in kinds)
    for values in (q.slope, q.grazing, q.sensitivity, q.normal[..., 0]):
        np.testing.assert_array_equal(np.isfinite(values), res.hit)

    # The angle of the ray below the horizontal at the hit, with the axes of PROJ.
    rays = pose.rays_to_ecef(CAM.pixel_to_ray(px[..., 0], px[..., 1]))[res.hit]
    up = [enu_axes_reference(*p)[2] for p in zip(res.lat[res.hit], res.lon[res.hit])]
    angle = np.arcsin(-np.vecdot(rays, up))
    np.testing.assert_allclose(q.normal[res.hit], [[0.0, 0.0, 1.0]] * res.hit.sum(), atol=1e-9)
    np.testing.assert_allclose(q.slope[res.hit], 0.0, atol=1e-5)
    np.testing.assert_allclose(q.grazing[res.hit], np.degrees(angle), rtol=1e-6)
    np.testing.assert_allclose(q.sensitivity[res.hit], 1.0 / np.tan(angle), rtol=1e-6)

    # One pixel gives 0-d arrays.
    one = geo.hit_geometry(pose, res[-1, 2])
    assert one.grazing.shape == () and one.normal.shape == (3,)
    assert float(one.grazing) == q.grazing[-1, 2]


def test_sensitivity_predicts_the_move_of_the_hits(backend_name):
    # Raise a rough DEM a little. Each hit then moves by its sensitivity.
    dh = 1.0 / 256
    h, tr = hills()
    h = np.round(h + np.random.default_rng(1).uniform(-50, 50, h.shape)).astype(np.float32)
    ter = Terrain.from_array(h, tr)
    geo = Geolocator(ter, backend=backend_name)
    pose = CameraPose.from_euler(LAT0, LON0, 2300.0, yaw=200, pitch=-25, roll=0)
    px = np.random.default_rng(2).uniform(0, [639, 479], (300, 2))
    res = geo.pixel_to_geo(CAM, pose, px)
    raised = Geolocator(Terrain.from_array(h + dh, tr), backend=backend_name)
    move = raised.pixel_to_geo(CAM, pose, px).ecef - res.ecef

    # A hit that moves into another cell has another slope there.
    cell = np.floor(ter.lonlat_to_grid(res.lon, res.lat))
    after = raised.pixel_to_geo(CAM, pose, px)
    same = res.hit & (cell == np.floor(ter.lonlat_to_grid(after.lon, after.lat))).all(axis=0)
    assert same.sum() > 200
    up = np.array([enu_axes_reference(*p)[2] for p in zip(res.lat[same], res.lon[same])])
    move = move[same]
    move = np.linalg.norm(move - np.vecdot(move, up)[:, None] * up, axis=-1)

    # The cells are not planes. The CUDA backend has a height noise of about 0.1 mm,
    # which is 3 % of dh.
    q = geo.hit_geometry(pose, res)
    assert (q.grazing[res.hit] > 0).all() and np.median(q.slope[res.hit]) > 20
    np.testing.assert_allclose(move, dh * q.sensitivity[same], rtol=0.05, atol=1e-3)


def test_hit_geometry_of_rays_with_many_origins(hills_terrain):
    # Vertical rays onto known points. The angle to the surface is 90 minus the slope.
    geo = Geolocator(hills_terrain, backend="python")
    lat, lon = LAT0 + np.linspace(-0.1, 0.1, 8), LON0 + np.linspace(0.1, -0.1, 8)
    up = np.array([enu_axes_reference(*p)[2] for p in zip(lat, lon)])
    origins = ecef_reference(lat, lon, 3000.0)
    q = geo.hit_geometry(origins, geo.rays_to_geo(origins, -up))
    np.testing.assert_allclose(q.normal, hills_terrain.normal_at(lat, lon), atol=1e-6)
    np.testing.assert_allclose(q.grazing, 90.0 - q.slope, atol=1e-5)
    np.testing.assert_allclose(q.sensitivity, 0.0, atol=1e-6)
    assert q.slope.max() > 4

    # The pose gives the same as the camera position.
    pose = CameraPose.from_euler(LAT0, LON0, 700.0, yaw=10, pitch=-50, roll=0, alt_ref="agl")
    res = geo.pixel_to_geo(CAM, pose, [(0, 0), (300, 200)])
    a = geo.hit_geometry(pose, res)
    b = geo.hit_geometry(geo.camera_position_ecef(pose), res)
    np.testing.assert_array_equal(a.grazing, b.grazing)
    with pytest.raises(ValueError, match="origins"):
        geo.hit_geometry([1.0, 2.0], res)


def test_ground_sample_distance():
    # Straight down on flat terrain, one pixel covers the height over the focal length.
    cam = CameraIntrinsics(40, 30, 50.0, 80.0, 19.5, 14.5)
    geo = Geolocator(flat_terrain(500.0), backend="python")
    down = CameraPose.from_euler(LAT0, LON0, 900.0, yaw=0, pitch=-90, roll=0)
    gsd_u, gsd_v = geo.ground_sample_distance(cam, down, (19, 14))
    assert gsd_u.shape == gsd_v.shape == ()
    assert float(gsd_u) == pytest.approx(400.0 / 50.0, rel=1e-4)
    assert float(gsd_v) == pytest.approx(400.0 / 80.0, rel=1e-4)

    # The upper rows see the sky. The last row and the last column of a grid have no
    # neighbor in the grid.
    pose = CameraPose.from_euler(LAT0, LON0, 900.0, yaw=20, pitch=-3, roll=5)
    px = np.stack(np.meshgrid(np.arange(40.0), np.arange(30.0)), -1)
    one_u, one_v = geo.ground_sample_distance(cam, pose, px)
    grid_u, grid_v = geo.image_to_geo(cam, pose).ground_sample_distance(1)
    assert 0.2 < np.isfinite(one_v).mean() < 0.9
    np.testing.assert_allclose(grid_u[:, :-1], one_u[:, :-1], rtol=1e-6)
    np.testing.assert_allclose(grid_v[:-1], one_v[:-1], rtol=1e-6)
    np.testing.assert_array_equal(grid_u[:, -1], grid_u[:, -2])
    np.testing.assert_array_equal(grid_v[-1], grid_v[-2])

    # A coarse grid gives the mean of its step. The fallback surface counts too.
    res = geo.image_to_geo(cam, down, step=5)
    for gsd, size in zip(res.ground_sample_distance(5), (8.0, 5.0)):
        np.testing.assert_allclose(gsd, size, rtol=1e-3)
    far = Geolocator(geo.terrain, backend="python", max_range=100.0)
    assert np.isnan(far.ground_sample_distance(cam, down, (19, 14))).all()
    below = far.ground_sample_distance(cam, down, (19, 14), fallback_height=0.0)
    np.testing.assert_allclose(below, [900.0 / 50.0, 900.0 / 80.0], rtol=1e-3)

    # One row has no lower neighbors. A list of pixels is not a grid.
    row_u, row_v = res[:1].ground_sample_distance(5)
    assert np.isfinite(row_u).all() and np.isnan(row_v).all()
    with pytest.raises(ValueError, match="image_to_geo"):
        res[0].ground_sample_distance(5)


# ---- Other camera models ----------------------------------------------------


@dataclass
class Fisheye:
    """An equidistant fisheye: the distance from the image center is f times the angle."""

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


def test_a_pixel_without_a_ray_is_invalid(backend_name):
    # The image circle of a full sphere touches the image edges, not the corners.
    cam = Fisheye(401, 401, f=200 / np.pi)
    geo = Geolocator(flat_terrain(), backend=backend_name)
    pose = CameraPose.from_euler(LAT0, LON0, 1000.0, yaw=0, pitch=-90, roll=0)
    res = geo.pixel_to_geo(cam, pose, [(0, 0), (200, 200), (200, 0.5)])
    assert res.status.tolist() == [RayStatus.INVALID, RayStatus.HIT, RayStatus.SKY]


@pytest.mark.parametrize("readonly_view", [False, True])
def test_cached_grid_survives_camera_buffer_reuse(hills_terrain, readonly_view):
    buffer = np.empty((3, 3, 3))
    output = buffer
    if readonly_view:
        output = buffer.view()
        output.setflags(write=False)

    @dataclass(unsafe_hash=True)
    class BufferedCamera(Fisheye):
        def pixel_to_ray(self, u, v):
            buffer[:] = super().pixel_to_ray(u, v)
            return output

    cam = BufferedCamera(3, 3, f=3.0)
    geo = Geolocator(hills_terrain, "python")
    pose = CameraPose.from_euler(LAT0, LON0, 2500, 0, -90, 0)
    first = geo.image_to_geo(cam, pose)
    assert first.hit.all()
    geo.pixel_to_geo(cam, pose, np.zeros((3, 3, 2)))
    again = geo.image_to_geo(cam, pose)
    np.testing.assert_array_equal(again.ecef, first.ecef)


def test_cache_retains_readonly_owned_rays():
    from pix2geo.geolocator import _image_rays

    rays = np.zeros((3, 3, 3))
    rays[..., 2] = 1
    rays.setflags(write=False)

    @dataclass(unsafe_hash=True)
    class StableCamera(Fisheye):
        def pixel_to_ray(self, u, v):
            return rays

    cam = StableCamera(3, 3, f=3.0)
    assert _image_rays(cam, 1) is rays


def test_grid_rays_follow_a_changed_camera(hills_terrain):
    geo = Geolocator(hills_terrain, backend="python")
    pose = CameraPose.from_euler(LAT0, LON0, 2500.0, yaw=60, pitch=-90, roll=0)

    # An object with the default hash, and a mutable dataclass without a hash.
    class Plain(Fisheye):
        __eq__ = object.__eq__
        __hash__ = object.__hash__

    for kind in (Plain, Fisheye):
        cam = kind(40, 40, f=30.0)
        wide = geo.image_to_geo(cam, pose, step=8).range
        cam.f = 60.0
        narrow = geo.image_to_geo(cam, pose, step=8).range
        assert narrow[0, 0] < 0.9 * wide[0, 0]

    # A frozen dataclass hashes by value, so equal cameras compute the grid once.
    # Named tuples of different types can be equal, but they do not share a grid.
    calls = []

    def pixel_to_ray(self, u, v):
        calls.append(self)
        return Fisheye(40, 40, self.f * self.scale).pixel_to_ray(u, v)

    fields = [("width", int), ("height", int), ("f", float)]
    frozen = make_dataclass(
        "Frozen", fields, frozen=True, namespace={"pixel_to_ray": pixel_to_ray, "scale": 1.0}
    )
    for _ in range(2):
        geo.image_to_geo(frozen(40, 40, 30.0), pose, step=8)
    assert len(calls) == 1

    ranges = []
    for scale in (1.0, 2.0):
        body = {"pixel_to_ray": pixel_to_ray, "scale": scale}
        kind = type("Tuple", (NamedTuple("Fields", fields),), body)
        ranges.append(geo.image_to_geo(kind(40, 40, 30.0), pose, step=8).range[0, 0])
    assert ranges[1] < 0.9 * ranges[0]


# ---- Threads ----------------------------------------------------------------


def test_threads_share_a_geolocator(backend_name):
    # Each thread has its own view. The terrain is new for the threads, so its lookup
    # tables and its device copy are made while they run.
    n_rays = 40 if backend_name == "python" else 4000
    rng = np.random.default_rng(4)
    pixels = rng.uniform(0, 479, (n_rays, 2))
    poses = [
        CameraPose.from_euler(LAT0, LON0, 2000.0 + 100 * k, yaw=50 * k, pitch=-40, roll=0)
        for k in range(6)
    ]
    ref = Geolocator(utm_terrain(300), backend=backend_name)
    want = [ref.pixel_to_geo(CAM, pose, pixels) for pose in poses]

    geo = Geolocator(utm_terrain(300), backend=backend_name)
    start = threading.Barrier(len(poses))
    errors = []

    def work(k):
        try:
            start.wait()
            for _ in range(2 if backend_name == "python" else 20):
                res = geo.pixel_to_geo(CAM, poses[k], pixels)
                for name in ("lat", "lon", "alt", "range", "status"):
                    np.testing.assert_array_equal(getattr(res, name), getattr(want[k], name))
        except BaseException as exc:
            errors.append(exc)

    # The calls must not change the warning filters, which all the threads share.
    filters = list(warnings.filters)
    threads = [threading.Thread(target=work, args=(k,)) for k in range(len(poses))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors
    assert warnings.filters == filters
