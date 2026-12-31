"""Trace camera rays through terrain and project geographic points into images.

From pixel to terrain
---------------------
1. The lens maps each pixel to a unit direction in the camera frame.
2. The pose rotates that direction into Earth-centered, Earth-fixed (ECEF)
   coordinates and sets the ray origin.
3. :mod:`pix2geo.backends._kernel` finds the first terrain intersection
   and converts it to latitude, longitude, and height.
4. If the ray misses, an optional fallback ellipsoid can supply coordinates.
   The result keeps the original miss status.

See :mod:`pix2geo._refraction` for the ray model used in both directions.
"""

from __future__ import annotations

from collections.abc import Hashable
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import Any, cast

import numpy as np

from ._geodesy import (
    ecef_to_geodetic,
    geodetic_to_ecef,
    ray_ellipsoid_intersection,
    rotate_to_enu,
)
from ._refraction import aim_rays, bent_ray_ellipsoid_intersection
from ._typing import ArrayLike, BoolArray, FloatArray, StatusArray
from .backends import Backend, BackendChoice, RayOutput, get_backend
from .camera import CameraModel, in_image
from .geoid import SupportsUndulation
from .pose import CameraPose
from .status import RayStatus
from .terrain import Terrain

__all__ = ["GeoResult", "Geolocator", "HitGeometry", "pixel_to_geo"]


def _as_pixels(pixels: ArrayLike) -> FloatArray:
    """The pixels as a float array of shape ``(2,)`` or ``(..., 2)``."""
    px = np.asarray(pixels, dtype=float)
    if px.ndim == 0 or px.shape[-1] != 2:
        raise ValueError("pixels must have shape (2,) or (..., 2)")

    return px


def _camera_rays(camera: CameraModel, u: FloatArray, v: FloatArray) -> FloatArray:
    """Check the shape and normalization of the rays returned by the camera."""
    rays = np.asarray(camera.pixel_to_ray(u, v), dtype=float)
    if rays.shape != (*u.shape, 3):
        raise ValueError(
            f"pixel_to_ray gave the shape {rays.shape} for pixels of shape {u.shape}; "
            "it must add one axis of length 3"
        )

    # Non-unit rays give the wrong range. A sample of the rays is usually enough
    # to identify a camera that doesn't normalize them. NaN means "no ray", and
    # it compares False.
    sample = rays.reshape(-1, 3)[:: 1 + rays.size // 3000]
    if np.any(np.abs(np.vecdot(sample, sample) - 1.0) > 1e-6):
        raise ValueError("pixel_to_ray must give unit vectors")

    return rays


def _grid_rays(camera: CameraModel, step: int) -> FloatArray:
    """Build a grid of camera-frame rays for the requested pixel spacing."""
    u = np.arange(0, camera.width, step, dtype=float)
    v = np.arange(0, camera.height, step, dtype=float)
    uu, vv = np.meshgrid(u, v)

    return _camera_rays(camera, uu, vv)


# Reuse the last two grids to avoid inverting lens distortion on every frame.
# Include the type because named tuples of different types can compare equal.
@lru_cache(maxsize=2, typed=True)
def _cached_grid_rays(camera: CameraModel, step: int) -> FloatArray:
    rays = _grid_rays(camera, step)
    # A writable owner could be scratch space. A read-only view can have a
    # writable base. Only a read-only owner guarantees stable storage.
    if rays.flags.writeable or not rays.flags.owndata:
        rays = rays.copy()
        rays.setflags(write=False)
    return rays


def _image_rays(camera: CameraModel, step: int) -> FloatArray:
    """Reuse a grid only when the camera hashes by value.

    An identity hash survives changes to lens parameters and can return stale
    rays. Some cameras are unhashable, including frozen dataclasses with array
    fields.
    """
    if type(camera).__hash__ is object.__hash__:
        return _grid_rays(camera, step)
    try:
        hash(camera)
    except TypeError:
        return _grid_rays(camera, step)

    return _cached_grid_rays(cast(Hashable, camera), step)


@dataclass
class GeoResult:
    """Coordinates and status for each ray in the input batch.

    Scalar fields follow the batch shape. Coordinates and range are NaN when
    neither the terrain nor a fallback surface supplies a point. Check
    :attr:`hit` to distinguish terrain hits from fallback points.

    Attributes
    ----------
    lat, lon:
        WGS84 latitude and longitude in degrees.
    alt:
        Height above the WGS84 ellipsoid in meters.
    range:
        Slant range from the camera in meters.
    status:
        A :class:`~pix2geo.status.RayStatus` code stored as uint8. Fallback
        points retain the original reason for the miss.
    geoid:
        The terrain's geoid model, or ``None``.

    The first access to :attr:`ecef` or :attr:`alt_msl` computes and caches that field.
    """

    lat: FloatArray
    lon: FloatArray
    alt: FloatArray
    range: FloatArray
    status: StatusArray
    geoid: SupportsUndulation | None = field(default=None, repr=False)

    @cached_property
    def ecef(self) -> FloatArray:
        """ECEF coordinates in meters, with shape ``(..., 3)``."""
        return geodetic_to_ecef(self.lat, self.lon, self.alt)

    @cached_property
    def alt_msl(self) -> FloatArray | None:
        """Height above the geoid in meters, or ``None`` if the terrain has no geoid."""
        if self.geoid is None:
            return None

        # The geoid model gets only the points that exist.
        lat, lon, alt = np.asarray(self.lat), np.asarray(self.lon), np.asarray(self.alt)
        alt_msl = np.full(alt.shape, np.nan)
        ok = np.isfinite(lat)
        if ok.any():
            alt_msl[ok] = alt[ok] - self.geoid.undulation(lat[ok], lon[ok])

        return alt_msl

    @property
    def hit(self) -> BoolArray:
        """True where the ray hit the terrain model (``status`` is ``HIT``)."""
        return np.asarray(self.status == RayStatus.HIT)

    def as_array(self) -> FloatArray:
        """``(..., 3)`` array of ``(lat, lon, alt)``."""
        return np.stack([self.lat, self.lon, self.alt], axis=-1)

    def ground_sample_distance(self, step: int) -> tuple[FloatArray, FloatArray]:
        """Estimate horizontal and vertical pixel spacing on the ground in meters.

        Pass the same ``step`` used for :meth:`Geolocator.image_to_geo`. This method
        divides the ECEF distance between adjacent grid points by that step.
        The last column and row repeat the preceding spacing. Missing coordinates
        or an axis with only one sample give NaN.

        For individual pixels, use :meth:`Geolocator.ground_sample_distance`.
        """
        if self.lat.ndim != 2:
            raise ValueError("the result must be a pixel grid from image_to_geo")

        def spacing(axis: int) -> FloatArray:
            if self.lat.shape[axis] < 2:
                return np.full(self.lat.shape, np.nan)
            d = np.linalg.norm(np.diff(self.ecef, axis=axis), axis=-1) / step
            return np.concatenate([d, np.take(d, [-1], axis=axis)], axis=axis)

        return spacing(1), spacing(0)

    def __getitem__(self, idx: Any) -> GeoResult:
        """Select rays with a NumPy index over the batch axes."""
        return GeoResult(
            lat=self.lat[idx],
            lon=self.lon[idx],
            alt=self.alt[idx],
            range=self.range[idx],
            status=self.status[idx],
            geoid=self.geoid,
        )


@dataclass(frozen=True)
class HitGeometry:
    """Surface geometry at each terrain hit.

    Scalar fields follow the batch shape. Misses and fallback points give
    NaN for every field.

    Attributes
    ----------
    normal:
        Unit vector in east, north, up order with shape ``(..., 3)``.
        See :meth:`~pix2geo.Terrain.normal_at`.
    slope:
        Angle between the surface and the horizontal in degrees.
    grazing:
        Angle between the ray and the surface in degrees. A perpendicular
        ray has a grazing angle of 90°.
    sensitivity:
        Estimated horizontal shift in meters for a 1 m elevation error.
        The linear estimate assumes the hit stays in the same cell. A
        nonpositive grazing angle at a cell boundary gives NaN.
    """

    normal: FloatArray
    slope: FloatArray
    grazing: FloatArray
    sensitivity: FloatArray


class Geolocator:
    """Ray caster that maps camera pixels onto a terrain model.

    Parameters
    ----------
    terrain:
        The elevation model.
    backend:
        ``"auto"``, ``"numba"``, ``"cuda"``, ``"python"`` or a
        :class:`~pix2geo.backends.Backend` instance.
    max_segment_length:
        The longest grid-space segment, in meters. A segment is straight in the
        horizontal plane, and its height follows the curvature of the earth.
    max_range:
        Maximum terrain search range in meters, or ``None`` for no limit.
        Occlusion checks always trace to the requested point.
    refraction:
        Ratio of horizontal ray curvature at sea level to Earth's curvature
        (0 to 0.5). Zero gives straight rays. Typical values are 0.13 for
        daytime visible light and 0.17 for a standard atmosphere. The model
        reduces curvature with altitude.
    batch_size:
        The largest number of rays in one kernel call. This limits the
        memory use for very large batches.

    Use :class:`~pix2geo.CameraIntrinsics` or any camera that implements
    :class:`~pix2geo.CameraModel`. Threads can share a geolocator.
    """

    def __init__(
        self,
        terrain: Terrain,
        backend: BackendChoice | Backend = "auto",
        *,
        max_segment_length: float = 500.0,
        max_range: float | None = None,
        refraction: float = 0.0,
        batch_size: int = 1 << 22,
    ) -> None:
        if not max_segment_length > 0:
            raise ValueError("max_segment_length must be positive")
        if max_range is not None and not max_range > 0:
            raise ValueError("max_range must be positive, or None for no limit")
        if not 0 <= refraction <= 0.5:
            raise ValueError("refraction must be from 0 to 0.5")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.terrain = terrain
        self.backend = get_backend(backend)
        self.max_segment_length = float(max_segment_length)
        self.max_range = None if max_range is None else float(max_range)
        self.refraction = float(refraction)
        self.batch_size = int(batch_size)

    # ---- Public API ---------------------------------------------------------

    def camera_position_ecef(self, pose: CameraPose) -> FloatArray:
        """ECEF position of the camera, with the altitude reference resolved."""
        h = pose.ellipsoidal_altitude(self.terrain.geoid, self.terrain)
        return geodetic_to_ecef(pose.lat, pose.lon, h)

    def pixel_to_geo(
        self,
        camera: CameraModel,
        pose: CameraPose,
        pixels: ArrayLike,
        *,
        fallback_height: float | None = None,
    ) -> GeoResult:
        """Locate one pixel ``(u, v)`` or a batch of pixels with shape ``(..., 2)``.

        Set ``fallback_height`` in meters to try an ellipsoid expanded by that
        amount when a ray misses the terrain. A fallback point has ``hit=False`.
        """
        px = _as_pixels(pixels)

        # The rays have unit length, and they all start at the camera.
        dirs = pose.rays_to_ecef(_camera_rays(camera, px[..., 0], px[..., 1]))
        origin = self.camera_position_ecef(pose).reshape(1, 3)

        return self._locate(origin, dirs.reshape(-1, 3), px.shape[:-1], fallback_height)

    def image_to_geo(
        self,
        camera: CameraModel,
        pose: CameraPose,
        step: int = 1,
        *,
        fallback_height: float | None = None,
    ) -> GeoResult:
        """Sample every ``step`` rows and columns, starting at pixel (0, 0).

        The batch shape is ``(ceil(height/step), ceil(width/step))``. Cameras
        that hash by value can reuse the same ray grid across frames.
        """
        rays = _image_rays(camera, int(step))
        dirs = pose.rays_to_ecef(rays)
        origin = self.camera_position_ecef(pose).reshape(1, 3)

        return self._locate(origin, dirs.reshape(-1, 3), rays.shape[:-1], fallback_height)

    def rays_to_geo(
        self,
        origins: ArrayLike,
        directions: ArrayLike,
        *,
        fallback_height: float | None = None,
    ) -> GeoResult:
        """Trace rays from ECEF origins along ECEF directions.

        Both inputs accept shape ``(3,)`` or ``(..., 3)`` and broadcast together.
        Share an origin for camera rays or a direction for parallel rays.
        Directions need no normalization. With refraction, supply the initial
        direction at each origin.
        """
        o = np.asarray(origins, dtype=float)
        d = np.asarray(directions, dtype=float)
        if o.shape[-1:] != (3,) or d.shape[-1:] != (3,):
            raise ValueError("origins and directions must have shape (3,) or (..., 3)")
        shape = np.broadcast_shapes(o.shape, d.shape)[:-1]

        # Flatten the batch. One origin stays one row, which all the rays share.
        # Unit directions make the ray parameter the range in meters.
        o = o.reshape(1, 3) if o.size == 3 else np.broadcast_to(o, (*shape, 3)).reshape(-1, 3)
        d = np.broadcast_to(d, (*shape, 3)).reshape(-1, 3)
        d = d / np.linalg.norm(d, axis=1, keepdims=True)

        return self._locate(o, d, shape, fallback_height)

    def geo_to_pixel(
        self,
        camera: CameraModel,
        pose: CameraPose,
        lat: ArrayLike,
        lon: ArrayLike,
        alt: ArrayLike,
        *,
        check_occlusion: bool = False,
        tolerance: float = 1.0,
    ) -> tuple[FloatArray, FloatArray, BoolArray]:
        """Project geographic points into the image.

        ``alt`` is the WGS84 ellipsoidal height. Returns ``(u, v, visible)``.
        ``visible`` is True for points that the lens sees inside the image.
        With ``check_occlusion=True``, ``visible`` is also False when the terrain
        blocks the line of sight by more than ``tolerance`` meters. A line of
        sight that goes below the surface in a hole or beyond the DEM edge is
        blocked too. The target distance replaces ``max_range`` for this check.
        If refracted aiming fails to converge, the pixel coordinates are NaN
        and ``visible`` is False.
        """
        # The line of sight from the camera to each point. With refraction, the camera
        # sees the point in the direction in which the bent ray starts.
        cam = self.camera_position_ecef(pose)
        vec = geodetic_to_ecef(lat, lon, alt) - cam
        sight = vec
        if self.refraction:
            start, _ = aim_rays(cam.reshape(1, 3), vec.reshape(-1, 3), self.refraction)
            sight = start.reshape(vec.shape)
        u, v = camera.ray_to_pixel(pose.ecef_to_camera(sight))
        if self.refraction:
            valid = np.isfinite(sight).all(axis=-1)
            u, v = np.where(valid, u, np.nan), np.where(valid, v, np.nan)
        visible = in_image(camera, u, v)

        # Cast a ray only to the points in view. A ray that stops before the
        # point blocks it, also when it has no hit but is below the surface. A
        # ray that does not stop gives NaN, which compares False. The flat array
        # is a view of `blocked`.
        if check_occlusion and np.any(visible):
            idx = np.flatnonzero(visible)
            vec_in = vec.reshape(-1, 3)[idx]
            sight_in = sight.reshape(-1, 3)[idx]
            sight_in = sight_in / np.linalg.norm(sight_in, axis=-1, keepdims=True)
            dist = np.vecdot(vec_in, sight_in)
            t_stop = self._trace(cam.reshape(1, 3), sight_in, dist).t
            blocked = np.zeros(np.shape(visible), dtype=bool)
            flat = blocked.reshape(-1)
            flat[idx] = t_stop < dist - tolerance
            visible = visible & ~blocked

        return u, v, visible

    def ground_sample_distance(
        self,
        camera: CameraModel,
        pose: CameraPose,
        pixels: ArrayLike,
        *,
        fallback_height: float | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Measure ground spacing to the right and down in meters per pixel.

        Each input pixel and its two neighbors cost three rays in total.
        The two output arrays follow the pixel batch shape. Missing coordinates
        give NaN. A large spacing can indicate a depth change across a ridge.

        For an existing image grid, :meth:`GeoResult.ground_sample_distance`
        reuses the coordinates without tracing more rays.
        """
        # One call for each pixel, its right neighbor and its lower neighbor.
        offsets = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        around = _as_pixels(pixels)[..., None, :] + offsets
        ecef = self.pixel_to_geo(camera, pose, around, fallback_height=fallback_height).ecef
        spacing = np.linalg.norm(ecef[..., 1:, :] - ecef[..., :1, :], axis=-1)

        return spacing[..., 0], spacing[..., 1]

    def hit_geometry(self, origins: CameraPose | ArrayLike, result: GeoResult) -> HitGeometry:
        """Compute surface and viewing angles at terrain hits in ``result``.

        Pass the pose or the ECEF origins used in :meth:`rays_to_geo` as ``origins``.
        """
        if isinstance(origins, CameraPose):
            origins = self.camera_position_ecef(origins)
        o = np.asarray(origins, dtype=float)
        if o.shape[-1:] != (3,):
            raise ValueError("origins must be a CameraPose, or have shape (3,) or (..., 3)")

        hit = result.hit
        lat, lon = np.asarray(result.lat)[hit], np.asarray(result.lon)[hit]
        normal = self.terrain.normal_at(lat, lon)

        # The unit ray directions at the hits, in the same local axes as the normals.
        origin = np.broadcast_to(o, (*hit.shape, 3))[hit]
        ray = result.ecef[hit] - origin
        if self.refraction:
            _, ray = aim_rays(origin, ray, self.refraction)
        else:
            ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        ray = rotate_to_enu(ray, lat, lon)

        # A height error dh moves the surface by dh * up along its normal, so the hit
        # moves along the ray by dh * up / sin(grazing). The sensitivity is the
        # horizontal part of that. At a cell border, a small error of the hit can put
        # it on the next cell, which can face away from the ray.
        up = normal[:, 2]
        sin_grazing = -np.vecdot(ray, normal)
        with np.errstate(divide="ignore", invalid="ignore"):
            move = np.hypot(ray[:, 0], ray[:, 1]) * up / sin_grazing
        move[~(sin_grazing > 1e-6)] = np.nan

        def scatter(values: FloatArray) -> FloatArray:
            out = np.full(hit.shape + values.shape[1:], np.nan)
            out[hit] = values
            return out

        return HitGeometry(
            normal=scatter(normal),
            slope=scatter(np.degrees(np.arccos(np.minimum(up, 1.0)))),
            grazing=scatter(np.degrees(np.arcsin(np.clip(sin_grazing, -1.0, 1.0)))),
            sensitivity=scatter(move),
        )

    # ---- Internals ----------------------------------------------------------

    def _locate(
        self,
        o: FloatArray,
        d: FloatArray,
        shape: tuple[int, ...],
        fallback_height: float | None,
    ) -> GeoResult:
        """Trace flattened rays and restore the batch shape.

        Each row of ``d`` is a unit vector. Supply one shared origin in ``o``
        or one row per ray.
        """
        # The kernel gives the ray parameter where each ray stops, the geodetic
        # coordinates of each hit, and the status. Only a hit has a range.
        out = self._trace(o, d)
        status = out.status.astype(np.uint8)
        hit = status == RayStatus.HIT
        out.t[~hit] = np.nan

        # Rays that miss the terrain can hit the fallback ellipsoid. A hit
        # behind the camera (t <= 0) does not count.
        if fallback_height is not None and not hit.all():
            miss = np.flatnonzero(~hit)
            o_miss = np.broadcast_to(o, d.shape)[miss]
            height = float(fallback_height)
            if self.refraction:
                out.t[miss], points = bent_ray_ellipsoid_intersection(
                    o_miss, d[miss], height, self.refraction
                )
            else:
                t_near, _ = ray_ellipsoid_intersection(o_miss, d[miss], height)
                out.t[miss] = np.where(t_near > 0, t_near, np.nan)
                points = o_miss + out.t[miss, None] * d[miss]
            out.lat[miss], out.lon[miss], out.height[miss] = ecef_to_geodetic(points)

        return GeoResult(
            lat=out.lat.reshape(shape),
            lon=out.lon.reshape(shape),
            alt=out.height.reshape(shape),
            range=out.t.reshape(shape),
            status=status.reshape(shape),
            geoid=self.terrain.geoid,
        )

    def _trace(self, o: FloatArray, d: FloatArray, targets: FloatArray | None = None) -> RayOutput:
        """Trace batches and combine their results in ray order."""
        # Batches limit the memory of each backend call. An empty batch also
        # makes one call, so the result always comes from the backend.
        batches = []
        for start in range(0, max(len(d), 1), self.batch_size):
            part = slice(start, start + self.batch_size)
            batch = self.backend.trace_rays(
                self.terrain,
                o if len(o) == 1 else o[part],
                d[part],
                max_range=self.max_range,
                max_segment_length=self.max_segment_length,
                refraction=self.refraction,
                occlusion_distances=None if targets is None else targets[part],
            )
            batches.append(batch)

        return RayOutput.concatenate(batches)


def pixel_to_geo(
    pixels: ArrayLike,
    camera: CameraModel,
    pose: CameraPose,
    terrain: Terrain,
    *,
    backend: BackendChoice | Backend = "auto",
    fallback_height: float | None = None,
    **kwargs: Any,
) -> GeoResult:
    """One-call form of :meth:`Geolocator.pixel_to_geo`.

    A single pixel ``(u, v)`` gives 0-d result arrays. Use ``float()`` on them.
    ``kwargs`` go to :class:`Geolocator`.
    """
    geo = Geolocator(terrain, backend=backend, **kwargs)
    return geo.pixel_to_geo(camera, pose, pixels, fallback_height=fallback_height)
