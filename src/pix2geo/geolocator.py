"""Pixel to geographic coordinate: the main ray casting pipeline.

Pipeline
--------
1. The camera model turns each pixel into a unit ray in the camera frame.
2. The camera pose rotates the ray into ECEF. The ray starts at the camera
   ECEF position.
3. The backend kernel clips each ray to the height band of the terrain
   (``h_min`` to ``h_max``) and to a sphere around the terrain. It cuts the
   rest into segments of at most ``max_segment_length`` meters. It finds the
   first intersection with the bilinear terrain surface, and converts the hit
   point to latitude, longitude, and height. See
   :mod:`pix2geo.backends._kernel`.
4. Rays that miss can hit a fallback ellipsoid instead.

With a refraction coefficient, the air bends each ray down a little. See
:mod:`pix2geo._refraction`.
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
from .backends import Backend, get_backend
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
    """The camera-frame rays of some pixels, with a check of what the camera gives."""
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
    if np.any(np.abs(np.einsum("ij,ij->i", sample, sample) - 1.0) > 1e-6):
        raise ValueError("pixel_to_ray must give unit vectors")

    return rays


def _grid_rays(camera: CameraModel, step: int) -> FloatArray:
    """The read-only camera-frame rays of the pixel grid of :meth:`Geolocator.image_to_geo`."""
    u = np.arange(0, camera.width, step, dtype=float)
    v = np.arange(0, camera.height, step, dtype=float)
    uu, vv = np.meshgrid(u, v)

    # The view leaves an array that the camera keeps writeable.
    rays = _camera_rays(camera, uu, vv).view()
    rays.setflags(write=False)

    return rays


# The rays depend only on the camera and the step, so a video with one camera
# computes them once. This matters most with lens distortion, where the inversion
# is the slowest host step. The cache keeps the last two grids. Cameras of
# different types can be equal (named tuples), so the type is a part of the key.
_cached_grid_rays = lru_cache(maxsize=2, typed=True)(_grid_rays)


def _image_rays(camera: CameraModel, step: int) -> FloatArray:
    """:func:`_grid_rays`, from the cache when the camera hashes by value.

    The default hash of a class stays the same when a parameter changes, so it
    would find old rays in the cache. A mutable dataclass has no hash, and a frozen
    one with an array in a field raises an error.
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
    """The geolocation result. All arrays have the shape of the input batch.

    Attributes
    ----------
    lat, lon:
        WGS84 geodetic latitude and longitude in degrees. NaN on a miss.
    alt:
        Height above the WGS84 ellipsoid in meters.
    range:
        Slant range from the camera in meters.
    status:
        The :class:`~pix2geo.status.RayStatus` of each ray, as uint8: a hit, or
        the reason why the ray has no terrain point. A ray that gets its point
        from the fallback surface keeps the reason why it missed the terrain.
    geoid:
        The geoid model of the terrain, or ``None``.

    :attr:`ecef` and :attr:`alt_msl` are not computed until the first access,
    because a full image does not always need them.
    """

    lat: FloatArray
    lon: FloatArray
    alt: FloatArray
    range: FloatArray
    status: StatusArray
    geoid: SupportsUndulation | None = field(default=None, repr=False)

    @cached_property
    def ecef(self) -> FloatArray:
        """ECEF position in meters, shape ``(..., 3)``. NaN on a miss."""
        return geodetic_to_ecef(self.lat, self.lon, self.alt)

    @cached_property
    def alt_msl(self) -> FloatArray | None:
        """Orthometric height (above the geoid of the terrain) in meters.

        ``None`` when the terrain has no geoid model.
        """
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
        """Ground distance (m) of one pixel to the right, and of one pixel down.

        This is for a result of :meth:`Geolocator.image_to_geo` with the same
        ``step``. It is the distance between neighbor points of the grid, divided by
        ``step``, so it needs no new rays. The last column and the last row repeat
        the values before them. NaN where one of the two points is a miss.

        The distance is large where the neighbor sees terrain behind a ridge.
        :meth:`Geolocator.ground_sample_distance` is for single pixels.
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
    """How the rays meet the terrain surface. The arrays have the same shape as the result.

    All values are NaN if the ray has no terrain hit or has a hit on the
    fallback surface.

    Attributes
    ----------
    normal:
        Unit surface normal ``(east, north, up)`` at the hit, shape ``(..., 3)``. See
        :meth:`~pix2geo.Terrain.normal_at`.
    slope:
        Angle between the surface and the horizontal (degrees).
    grazing:
        Angle between the ray and the surface (degrees). 90 is a ray along the
        normal.
    sensitivity:
        Horizontal distance (m) that the hit moves for 1 m of DEM height error. This
        is a linear estimate, which is good while the hit stays in its cell. NaN when
        the grazing angle is not positive, which can occur at a cell border.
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
        ``"auto"``, ``"numba"``, ``"cupy"``, ``"python"`` or a
        :class:`~pix2geo.backends.Backend` instance.
    max_segment_length:
        The longest grid-space segment, in meters. A segment is straight in the
        horizontal plane, and its height follows the curvature of the earth.
    max_range:
        Optional largest slant range in meters. Rays that do not hit
        within this range miss.
    refraction:
        The refraction coefficient ``k`` of the air at sea level, from 0 to 0.5. It
        is the curvature of a horizontal ray, in units of the curvature of the earth.
        The bend gets smaller with the height. 0 (the default) gives straight rays.
        0.13 is a usual value for visible light in the daytime, and 0.17 is the value
        of the standard atmosphere.
    batch_size:
        The largest number of rays in one kernel call. This limits the
        memory use for very large batches.

    The ``camera`` of each method is a :class:`~pix2geo.CameraIntrinsics`, or any
    object with the members of :class:`~pix2geo.CameraModel`.

    Many threads can share one geolocator, because its methods do not change it.
    """

    def __init__(
        self,
        terrain: Terrain,
        backend: str | Backend = "auto",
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
        """Geolocate one pixel ``(u, v)`` or an array of pixels ``(..., 2)``.

        ``fallback_height`` is an optional WGS84 ellipsoidal height. Rays
        that miss the terrain model then hit the ellipsoid grown by that
        height (``hit`` stays False for them).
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
        """Geolocate a regular grid of pixels over the whole image.

        The result has shape ``(ceil(height/step), ceil(width/step))``. The
        camera-frame rays of the grid stay in a cache for the next frame, when
        the camera hashes by value (see :class:`~pix2geo.CameraModel`).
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
        """Intersect ECEF rays with the terrain.

        ``origins`` and ``directions`` have shape ``(3,)`` or ``(..., 3)``, and
        they broadcast against each other. Thus many rays can share one
        origin (a camera), and many origins can share one direction (parallel
        rays). ``directions`` does not need unit length. With refraction, these are
        the directions at the origins.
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
        blocked too.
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
            dist = np.einsum("ij,ij->i", vec_in, sight_in)
            t_stop = self._trace(cam.reshape(1, 3), sight_in)[0]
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
        """Ground distance (m) from each pixel to its right and to its lower neighbor.

        ``pixels`` and ``fallback_height`` are the same as in :meth:`pixel_to_geo`.
        Both arrays have the shape of the pixel batch. NaN where the pixel or its
        neighbor misses. The distance is large where the neighbor sees terrain
        behind a ridge.

        This casts three rays for each pixel. For a whole image,
        :meth:`GeoResult.ground_sample_distance` needs no new rays.
        """
        # One call for each pixel, its right neighbor and its lower neighbor.
        offsets = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        around = _as_pixels(pixels)[..., None, :] + offsets
        ecef = self.pixel_to_geo(camera, pose, around, fallback_height=fallback_height).ecef
        spacing = np.linalg.norm(ecef[..., 1:, :] - ecef[..., :1, :], axis=-1)

        return spacing[..., 0], spacing[..., 1]

    def hit_geometry(self, origins: CameraPose | ArrayLike, result: GeoResult) -> HitGeometry:
        """Calculate the geometric properties of the ray-surface intersection point.

        ``result`` comes from a method of this geolocator. ``origins`` is the camera
        pose, or the ECEF ray origins of :meth:`rays_to_geo`.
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
        # With refraction, a few steps are enough. For k = 0.17, the error is less than
        # 0.01 degrees.
        origin = np.broadcast_to(o, (*hit.shape, 3))[hit]
        ray = result.ecef[hit] - origin
        ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
        if self.refraction:
            _, ray = aim_rays(origin, result.ecef[hit] - origin, self.refraction, 2, passes=1)
        ray = rotate_to_enu(ray, lat, lon)

        # A height error dh moves the surface by dh * up along its normal, so the hit
        # moves along the ray by dh * up / sin(grazing). The sensitivity is the
        # horizontal part of that. At a cell border, a small error of the hit can put
        # it on the next cell, which can face away from the ray.
        up = normal[:, 2]
        sin_grazing = -np.einsum("ij,ij->i", ray, normal)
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
        """Geolocate the flat rays ``o + t d``, and give the result the batch ``shape``.

        ``d`` has unit rows. ``o`` has one row for each ray, or one row for all.
        """
        # The kernel gives the ray parameter where each ray stops, the geodetic
        # coordinates of each hit, and the status. Only a hit has a range.
        t_hit, lat, lon, alt, state = self._trace(o, d)
        status = state.astype(np.uint8)
        hit = status == RayStatus.HIT
        t_hit[~hit] = np.nan

        # Rays that miss the terrain can hit the fallback ellipsoid. A hit
        # behind the camera (t <= 0) does not count.
        if fallback_height is not None and not hit.all():
            miss = np.flatnonzero(~hit)
            o_miss = np.broadcast_to(o, d.shape)[miss]
            height = float(fallback_height)
            if self.refraction:
                t_hit[miss], points = bent_ray_ellipsoid_intersection(
                    o_miss, d[miss], height, self.refraction
                )
            else:
                t_near, _ = ray_ellipsoid_intersection(o_miss, d[miss], height)
                t_hit[miss] = np.where(t_near > 0, t_near, np.nan)
                points = o_miss + t_hit[miss, None] * d[miss]
            lat[miss], lon[miss], alt[miss] = ecef_to_geodetic(points)

        return GeoResult(
            lat=lat.reshape(shape),
            lon=lon.reshape(shape),
            alt=alt.reshape(shape),
            range=t_hit.reshape(shape),
            status=status.reshape(shape),
            geoid=self.terrain.geoid,
        )

    def _trace(self, o: FloatArray, d: FloatArray) -> FloatArray:
        """The ``(5, n)`` output of :meth:`~pix2geo.backends.Backend.trace_rays`."""
        # Batches limit the memory of each backend call. An empty batch also
        # makes one call, so the result always comes from the backend.
        batches = [
            self.backend.trace_rays(
                self.terrain,
                o if len(o) == 1 else o[start : start + self.batch_size],
                d[start : start + self.batch_size],
                max_range=self.max_range,
                max_segment_length=self.max_segment_length,
                refraction=self.refraction,
            )
            for start in range(0, max(len(d), 1), self.batch_size)
        ]

        return batches[0] if len(batches) == 1 else np.concatenate(batches, axis=1)


def pixel_to_geo(
    pixels: ArrayLike,
    camera: CameraModel,
    pose: CameraPose,
    terrain: Terrain,
    *,
    backend: str | Backend = "auto",
    fallback_height: float | None = None,
    **kwargs: Any,
) -> GeoResult:
    """One-call form of :meth:`Geolocator.pixel_to_geo`.

    A single pixel ``(u, v)`` gives 0-d result arrays. Use ``float()`` on them.
    ``kwargs`` go to :class:`Geolocator`.
    """
    geo = Geolocator(terrain, backend=backend, **kwargs)
    return geo.pixel_to_geo(camera, pose, pixels, fallback_height=fallback_height)
