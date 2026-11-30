import numpy as np
import pytest

from pix2geo import CameraIntrinsics


def test_from_fov_square_pixels():
    cam = CameraIntrinsics.from_fov(1920, 1080, hfov=90)
    assert cam.fx == pytest.approx(960.0)
    assert cam.fy == pytest.approx(960.0)
    assert (cam.cx, cam.cy) == (959.5, 539.5)
    assert cam.hfov == pytest.approx(90.0)


def test_from_fov_vfov_and_dfov():
    cam = CameraIntrinsics.from_fov(640, 480, vfov=40)
    assert cam.vfov == pytest.approx(40.0)
    assert cam.fx == cam.fy
    cam = CameraIntrinsics.from_fov(640, 480, dfov=70)
    half_diag = np.hypot(640, 480) / 2
    assert np.degrees(2 * np.arctan(half_diag / cam.fx)) == pytest.approx(70.0)
    with pytest.raises(ValueError):
        CameraIntrinsics.from_fov(640, 480)


def test_center_ray_is_optical_axis():
    cam = CameraIntrinsics.from_fov(641, 481, hfov=60)
    ray = cam.pixel_to_ray(320, 240)
    np.testing.assert_allclose(ray, [0, 0, 1], atol=1e-12)


def test_edge_ray_matches_half_fov():
    cam = CameraIntrinsics.from_fov(800, 600, hfov=70)
    ray = cam.pixel_to_ray(-0.5, cam.cy)  # left image edge
    assert np.degrees(np.arctan2(-ray[0], ray[2])) == pytest.approx(35.0)
    ray = cam.pixel_to_ray(cam.cx, cam.height - 0.5)  # bottom edge: +y is down
    assert ray[1] > 0


def test_from_matrix_roundtrip():
    K = [[1000.0, 0.0, 400.0], [0.0, 1100.0, 300.0], [0.0, 0.0, 1.0]]
    cam = CameraIntrinsics.from_matrix(K, 800, 600)
    np.testing.assert_allclose(cam.K, K)


@pytest.mark.parametrize(
    "dist",
    [
        None,
        (-0.2, 0.05, 0.001, -0.002),
        (-0.1, 0.02, 0.0, 0.0, -0.005),
        (0.1, -0.05, 0.001, 0.001, 0.0, 0.05, -0.01, 0.0),
    ],
)
def test_pixel_ray_roundtrip(dist):
    cam = CameraIntrinsics.from_fov(1280, 720, hfov=80, dist=dist)
    rng = np.random.default_rng(0)
    uv = rng.uniform([0, 0], [1279, 719], size=(500, 2))
    rays = cam.pixel_to_ray(uv[:, 0], uv[:, 1])
    np.testing.assert_allclose(np.linalg.norm(rays, axis=1), 1.0)
    u, v = cam.ray_to_pixel(rays)
    np.testing.assert_allclose(np.c_[u, v], uv, atol=1e-6)


def test_behind_camera_projects_to_nan():
    cam = CameraIntrinsics.from_fov(100, 100, hfov=60)
    u, v = cam.ray_to_pixel(np.array([[0.0, 0.0, -1.0]]))
    assert np.isnan(u).all() and np.isnan(v).all()


def test_bad_distortion_length():
    with pytest.raises(ValueError):
        CameraIntrinsics.from_fov(100, 100, hfov=60, dist=(0.1, 0.2, 0.3))


@pytest.mark.parametrize("fov", [0.0, 180.0, -10.0, np.nan])
def test_bad_field_of_view(fov):
    with pytest.raises(ValueError, match="field of view"):
        CameraIntrinsics.from_fov(640, 480, hfov=fov)


def test_bad_intrinsics():
    K = np.array([[1000.0, 0.0, 400.0], [0.0, 1100.0, 300.0], [0.0, 0.0, 1.0]])
    # A transposed K would otherwise give a principal point of (0, 0).
    with pytest.raises(ValueError, match="form"):
        CameraIntrinsics.from_matrix(K.T, 800, 600)
    with pytest.raises(ValueError, match="finite"):
        CameraIntrinsics.from_matrix(np.where(K == 1000.0, np.nan, K), 800, 600)
    with pytest.raises(ValueError, match="finite"):
        CameraIntrinsics(800, 600, np.inf, 1000.0, 400.0, 300.0)
    with pytest.raises(ValueError, match="size"):
        CameraIntrinsics(0, 600, 1000.0, 1000.0, 400.0, 300.0)


def test_distortion_fold():
    # x (1 - 0.3 x^2) grows up to x = sqrt(1 / 0.9), which is 46.5 degrees off the axis.
    cam = CameraIntrinsics.from_fov(1920, 1080, hfov=80, dist=(-0.3, 0, 0, 0))
    angle = np.radians([-70.0, -46.6, -46.4, 0.0, 30.0, 46.4, 46.6, 61.0, 70.0])
    u, v = cam.ray_to_pixel(np.stack([np.sin(angle), 0 * angle, np.cos(angle)], axis=-1))
    expected = np.abs(np.degrees(angle)) < 46.5
    np.testing.assert_array_equal(np.isfinite(u), expected)
    np.testing.assert_array_equal(np.isfinite(v), expected)

    # No pixel gives a ray past the fold. The image corners see nothing.
    uu, vv = np.meshgrid(np.arange(0, 1920, 7.0), np.arange(0, 1080, 7.0))
    rays = cam.pixel_to_ray(uu, vv)
    assert np.nanmax(np.degrees(np.arccos(rays[..., 2]))) < 46.6
    assert np.isnan(rays[0, 0]).all() and np.isfinite(rays[77, 137]).all()


def test_no_fold_without_distortion_limit():
    # Pincushion distortion always grows, so each direction in front has a pixel.
    cam = CameraIntrinsics.from_fov(640, 480, hfov=60, dist=(0.2, 0.0, 0.0, 0.0))
    u, _ = cam.ray_to_pixel([[np.tan(np.radians(80.0)), 0.0, 1.0]])
    assert np.isfinite(u).all()


def test_distortion_inverse_covers_the_lens_area():
    # Random lenses: each direction inside the valid area comes back from its pixel.
    rng = np.random.default_rng(8)
    for _ in range(40):
        k1, k2, k3 = rng.uniform([-0.4, -0.1, -0.05], [0.3, 0.2, 0.05])
        p1, p2 = rng.uniform(-2e-3, 2e-3, 2)
        cam = CameraIntrinsics.from_fov(1000, 800, hfov=90, dist=(k1, k2, p1, p2, k3))
        r = min(1.2, 0.95 * np.sqrt(cam._fold_r2)) * np.sqrt(rng.uniform(0, 1, 300))
        a = rng.uniform(0, 2 * np.pi, 300)
        rays = np.stack([r * np.cos(a), r * np.sin(a), np.ones(300)], axis=-1)
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        np.testing.assert_allclose(cam.pixel_to_ray(*cam.ray_to_pixel(rays)), rays, atol=1e-7)


def test_distortion_inverse_finds_each_pixel_of_a_wide_lens():
    # Plain Newton steps from the distorted point miss up to a half of these pixels.
    dists = [
        (-0.3, 0.02, 1e-3, -1e-3),
        (-0.38, 0.12, 5e-4, 1e-3, -0.012),
        (0.3, 0.2, 0, 0, 0.05),
        (-0.1, -0.05, 1e-3, 0, -0.01, 0.2, -0.05, 0.0),
        # The error of a full Newton step grows on these: one lens is almost flat in
        # the middle, and one has a pole.
        (-0.0459, -0.0756, 0.0131, -0.0129, 0.0126, -0.1355, 0.0645, -0.0196),
        (-0.2839, -0.1583, -2e-4, -1e-3, -0.0052, -0.2516, -0.1632, -0.0136),
    ]
    rng = np.random.default_rng(4)
    a = rng.uniform(0, 2 * np.pi, 20000)
    near = 1 - 10 ** rng.uniform(-6, -2, 20000)
    share = np.where(rng.random(20000) < 0.5, near, np.sqrt(rng.uniform(0, 1, 20000)))
    for dist in dists:
        cam = CameraIntrinsics.from_fov(1920, 1080, hfov=150, dist=dist)
        r = min(4.0, np.sqrt(cam._fold_r2)) * share
        u, v = cam.ray_to_pixel(np.stack([r * np.cos(a), r * np.sin(a), np.ones_like(r)], axis=-1))
        seen = cam.contains(u, v)
        assert seen.sum() > 1000
        x, y = cam.pixel_to_normalized(u[seen], v[seen])
        np.testing.assert_allclose(x, (r * np.cos(a))[seen], atol=1e-4)
        np.testing.assert_allclose(y, (r * np.sin(a))[seen], atol=1e-4)


@pytest.mark.parametrize(
    "dist",
    [
        # The radial part of these lenses is almost flat in the middle, so the
        # tangential terms make a fold there on one side.
        (-0.3801, 0.0202, 0.0014, -0.001, 0.0209),
        (-0.1893, -0.1047, 0.0087, 0.003, 0.0338, -0.0002, -0.0302, -0.009),
        (-0.3204, 0.0665, -0.0364, -0.0138, 0.0228, 0.1094, 0.0976, -0.0092),
    ],
)
def test_no_pixel_behind_a_tangential_fold(dist):
    cam = CameraIntrinsics.from_fov(1920, 1080, hfov=150, dist=dist)
    rng = np.random.default_rng(6)
    r = min(4.0, np.sqrt(cam._fold_r2)) * np.sqrt(rng.uniform(0, 1, 8000))
    a = rng.uniform(0, 2 * np.pi, 8000)
    x, y = r * np.cos(a), r * np.sin(a)

    # The smallest determinant on the line from the center to each point. The
    # steps can miss the exact minimum, so values near zero do not count.
    smallest = np.full(8000, np.inf)
    for t in np.linspace(0, 1, 400):
        _, _, j11, j12, j22 = cam._distort_with_jacobian(t * x, t * y)
        det = j11 * j22 - j12 * j12
        smallest = np.minimum(smallest, det)
    behind = (smallest < -1e-4) & (det > 0)
    assert behind.sum() > 10

    u, v = cam.ray_to_pixel(np.stack([x, y, np.ones_like(x)], axis=-1))
    assert np.isnan(u[behind]).all() and np.isnan(v[behind]).all()
    assert np.isfinite(u[smallest > 1e-4]).all()

    # Each pixel that a direction gives comes back to this direction, also at the
    # edge of the hidden area.
    seen = np.isfinite(u)
    xy = cam.pixel_to_normalized(u[seen], v[seen])
    np.testing.assert_allclose(xy, (x[seen], y[seen]), atol=1e-4)


def test_undistort_shapes():
    # The inverse works in blocks, and it keeps the shape of the input.
    cam = CameraIntrinsics.from_fov(640, 480, hfov=70, dist=(-0.2, 0.05, 1e-3, 0))
    u, v = np.meshgrid(np.arange(0, 640, 3.0), np.arange(0, 480, 3.0))
    x, y = cam.pixel_to_normalized(u, v)
    assert x.shape == y.shape == u.shape
    row = cam.pixel_to_normalized(u[100], v[100, 0])
    np.testing.assert_allclose(row, (x[100], y[100]), atol=1e-12)
    np.testing.assert_allclose(cam.pixel_to_normalized(u[7, 9], v[7, 9]), (x[7, 9], y[7, 9]))
    assert cam.pixel_to_ray(u[:0], v[:0]).shape == (0, 214, 3)
