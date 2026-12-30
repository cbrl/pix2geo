import numpy as np
import pytest
from affine import Affine

from pix2geo import CameraIntrinsics, CameraPose, Geolocator, Terrain
from pix2geo._refraction import aim_rays

CAM = CameraIntrinsics.from_fov(641, 481, hfov=60)
CENTER = (CAM.cx, CAM.cy)


def sea(lat, lon, span=1):
    step = span / 101
    transform = Affine(step, 0, lon - span / 2, 0, -step, lat + span / 2)
    return Terrain.from_array(np.zeros((101, 101)), transform)


def test_fallback_near_horizon(backend_name):
    # Both meridional rays miss the ellipsoid without refraction. Their
    # closest approach to Earth's center is far from minimum altitude.
    local = Geolocator(sea(45, 0), backend_name, refraction=0.17)
    remote = Geolocator(sea(10, 20), backend_name, refraction=0.17)
    poses = [
        CameraPose.from_euler(45, 0, 10, yaw, pitch, 0)
        for yaw, pitch in [(0, -0.095), (180, -0.095), (90, -0.095), (0, 15), (0, -30)]
    ]
    directions = np.array([p.rays_to_ecef([0, 0, 1]) for p in poses])
    origin = local.camera_position_ecef(poses[0])
    actual = local.rays_to_geo(origin, directions)
    fallback = remote.rays_to_geo(origin, directions, fallback_height=0)
    assert actual.hit.tolist() == [True, True, True, False, True]
    assert not fallback.hit.any()
    np.testing.assert_allclose(fallback.range, actual.range, rtol=0, atol=0.05)
    np.testing.assert_allclose(fallback.range[:2], [9831.334605, 9831.543812], rtol=0, atol=0.01)


@pytest.mark.parametrize(
    "k,pitch,reference",
    [(0.17, -21.95, 2550635.371343), (0.5, -21.87, 2679909.436581)],
)
def test_orbital_grazing_round_trip(backend_name, k, pitch, reference):
    # Independent reference ranges from SciPy DOP853 integrating the
    # model from AIR_TOP to the first zero of geodetic height.
    pose = CameraPose.from_euler(0, 0, 500_000, 90, pitch, 0)
    geo = Geolocator(sea(0, 0, 90), backend_name, refraction=k)
    hit = geo.pixel_to_geo(CAM, pose, CENTER)
    assert hit.hit
    assert float(hit.range) == pytest.approx(reference, abs=0.05)
    u, v, visible = geo.geo_to_pixel(CAM, pose, hit.lat, hit.lon, hit.alt, check_occlusion=True)
    assert visible
    recast = geo.pixel_to_geo(CAM, pose, (u, v))
    assert float(recast.range) == pytest.approx(float(hit.range), abs=0.05)


def test_fallback_strong_bend_near_tangency():
    # At this angle the first five tangents all miss the ellipsoid.
    pose = CameraPose.from_euler(45, 0, 10, 0, -0.071855, 0)
    terrain = sea(45, 0)
    local = Geolocator(terrain, "python", refraction=0.5)
    limited = Geolocator(terrain, "python", refraction=0.5, max_range=1)
    hit = local.pixel_to_geo(CAM, pose, CENTER)
    fallback = limited.pixel_to_geo(CAM, pose, CENTER, fallback_height=0)
    assert hit.hit and not fallback.hit
    assert float(fallback.range) == pytest.approx(float(hit.range), abs=0.05)


def test_mixed_aiming_distances(monkeypatch):
    # Mix long and short paths in the same chunk, then cross a chunk boundary.
    from pix2geo import _refraction

    monkeypatch.setattr(_refraction, "_CHUNK", 2)
    origins = np.array([[6378137.0 + h, 0, 0] for h in (500_000, 100, 1000)])
    targets = np.array([[-900_000.0, 2_300_000, 0], [-100, 50, 0], [-1000, 0, 250]])
    start, end = aim_rays(origins, targets, 0.17)
    assert np.isfinite(start).all()
    for i in range(3):
        a, b = aim_rays(origins[[i]], targets[[i]], 0.17)
        np.testing.assert_allclose(start[i], a[0], atol=1e-12, rtol=0)
        np.testing.assert_allclose(end[i], b[0], atol=1e-12, rtol=0)


def test_aim_convergence_is_per_ray():
    # One pass is enough for the vertical ray. The horizontal ray still
    # needs a correction, and the coincident point has no direction.
    origin = np.array([[6378137.0 + 100, 0, 0]])
    targets = np.array([[-100.0, 0, 0], [0, 10_000, 0], [0, 0, 0]])
    start, end = aim_rays(origin, targets, 0.17, passes=1)
    for rays in (start, end):
        np.testing.assert_allclose(rays[0], [-1, 0, 0])
        assert np.isnan(rays[1:]).all()

    start, end = aim_rays(origin, targets, 0.17)
    assert start[1, 0] > 0 > end[1, 0]
    assert np.isnan(start[2]).all()
