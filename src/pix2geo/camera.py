"""Camera models: pixel <-> ray conversion in the camera optical frame.

:class:`CameraModel` is the protocol that the geolocator needs, and
:class:`CameraIntrinsics` is the pinhole model with OpenCV lens distortion.

The camera optical frame follows the OpenCV convention:

* +X points to the right of the image
* +Y points down the image
* +Z points forward along the optical axis

Pixel coordinates have their origin at the top-left of the image. Integer
coordinates are the centers of pixels, as in OpenCV. The top-left pixel center
is ``(0, 0)`` and the top-left image corner is ``(-0.5, -0.5)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Protocol, runtime_checkable

import numpy as np

from ._typing import ArrayLike, BoolArray, FloatArray

__all__ = ["CameraIntrinsics", "CameraModel"]


@runtime_checkable
class CameraModel(Protocol):
    """The protocol for a camera given to the geolocator.

    :class:`CameraIntrinsics` is this library's pinhole camera model. A custom
    class can implement another lens, such as a fisheye. Rays are in the camera
    optical frame, and pixels follow the pixel-center convention (see the module
    doc).

    :meth:`~pix2geo.Geolocator.image_to_geo` caches a camera's rays if the camera
    class hashes by value (e.g. a frozen dataclass), for the next frame. Other
    types have their rays computed again on each call.
    """

    @property
    def width(self) -> int:
        """Image width in pixels."""
        ...

    @property
    def height(self) -> int:
        """Image height in pixels."""
        ...

    def pixel_to_ray(self, u: FloatArray, v: FloatArray) -> FloatArray:
        """Unit ray directions of the pixels, shape ``(..., 3)``.

        ``u`` and ``v`` have the same shape ``(...)``. A pixel without a ray gives NaN.
        """
        ...

    def ray_to_pixel(self, rays: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The pixel coordinates ``(u, v)`` of directions of any length, shape ``(..., 3)``.

        A direction that the lens cannot see gives NaN. For a pinhole camera, this
        is each direction behind the camera.
        """
        ...


def in_image(camera: CameraModel, u: ArrayLike, v: ArrayLike) -> BoolArray:
    """True where a pixel coordinate is inside the image area. NaN is outside."""
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)

    return (u >= -0.5) & (u <= camera.width - 0.5) & (v >= -0.5) & (v <= camera.height - 0.5)


def _as_dist(dist: Sequence[float] | None) -> tuple[float, ...]:
    if dist is None:
        return ()

    d = tuple(float(x) for x in np.asarray(dist, dtype=float).ravel())
    if len(d) not in (0, 4, 5, 8):
        raise ValueError(
            "distortion must have 4, 5 or 8 OpenCV coefficients "
            "(k1, k2, p1, p2[, k3[, k4, k5, k6]])"
        )
    if not any(d):
        return ()

    return d


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics with optional OpenCV lens distortion.

    Parameters
    ----------
    width, height:
        Image size in pixels.
    fx, fy:
        Focal lengths in pixels.
    cx, cy:
        Principal point in pixels (pixel-center convention, see module doc).
    skew:
        Axis skew term ``K[0, 1]``. Usually zero.
    dist:
        OpenCV distortion coefficients ``(k1, k2, p1, p2[, k3[, k4, k5, k6]])``.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    skew: float = 0.0
    dist: tuple[float, ...] = field(default=())

    def __post_init__(self) -> None:
        object.__setattr__(self, "dist", _as_dist(self.dist))

        if self.width < 1 or self.height < 1:
            raise ValueError("the image size must be positive")
        if not np.all(np.isfinite([self.fx, self.fy, self.cx, self.cy, self.skew, *self.dist])):
            raise ValueError("the intrinsics must be finite")
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("focal lengths must be positive")

    # ---- Constructors -------------------------------------------------------

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov: float | None = None,
        vfov: float | None = None,
        dfov: float | None = None,
        degrees: bool = True,
        dist: Sequence[float] | None = None,
    ) -> CameraIntrinsics:
        """Make intrinsics from the image resolution and the field of view.

        Give one of ``hfov``, ``vfov`` or ``dfov`` (diagonal) for square
        pixels. Give ``hfov`` and ``vfov`` together for non-square pixels.
        The field of view spans the full image, edge to edge. The principal
        point is the image center.
        """

        def focal(size: float, fov: float) -> float:
            # Focal length in pixels for a field of view that spans `size` pixels.
            # A pinhole camera cannot see 180 degrees or more. NaN also fails here.
            angle = np.radians(fov) if degrees else fov
            if not 0.0 < angle < np.pi:
                raise ValueError("the field of view must be more than 0 and less than 180 degrees")
            return float((size / 2.0) / np.tan(angle / 2.0))

        # One field of view gives square pixels.
        if dfov is not None:
            if hfov is not None or vfov is not None:
                raise ValueError("dfov cannot be combined with hfov or vfov")
            fx = fy = focal(float(np.hypot(width, height)), dfov)
        elif hfov is not None and vfov is not None:
            fx, fy = focal(width, hfov), focal(height, vfov)
        elif hfov is not None:
            fx = fy = focal(width, hfov)
        elif vfov is not None:
            fx = fy = focal(height, vfov)
        else:
            raise ValueError("give at least one of hfov, vfov or dfov")

        return cls(
            width=int(width),
            height=int(height),
            fx=fx,
            fy=fy,
            cx=(width - 1) / 2.0,
            cy=(height - 1) / 2.0,
            dist=_as_dist(dist),
        )

    @classmethod
    def from_matrix(
        cls,
        K: ArrayLike,
        width: int,
        height: int,
        dist: Sequence[float] | None = None,
    ) -> CameraIntrinsics:
        """Make intrinsics from a 3x3 camera matrix (OpenCV layout).

        ``K`` must have the form ``[[fx, s, cx], [0, fy, cy], [0, 0, 1]]``, up
        to a scale factor.
        """
        m = np.asarray(K, dtype=float)
        if m.shape != (3, 3) or not np.all(np.isfinite(m)) or m[2, 2] == 0:
            raise ValueError("K must be a finite 3x3 matrix with K[2, 2] != 0")

        # K is upper triangular. This check finds a transposed K, which would
        # otherwise give a principal point of (0, 0).
        m = m / m[2, 2]
        lower = np.abs([m[1, 0], m[2, 0], m[2, 1]])
        if lower.max() > 1e-9 * np.abs(m).max():
            raise ValueError("K must have the form [[fx, s, cx], [0, fy, cy], [0, 0, 1]]")

        return cls(
            width=int(width),
            height=int(height),
            fx=float(m[0, 0]),
            fy=float(m[1, 1]),
            cx=float(m[0, 2]),
            cy=float(m[1, 2]),
            skew=float(m[0, 1]),
            dist=_as_dist(dist),
        )

    # ---- Properties ---------------------------------------------------------

    @property
    def K(self) -> np.ndarray:
        """The 3x3 camera matrix."""
        return np.array(
            [
                [self.fx, self.skew, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ]
        )

    @property
    def hfov(self) -> float:
        """Horizontal field of view in degrees (no distortion)."""
        return float(np.degrees(2 * np.arctan2(self.width / 2.0, self.fx)))

    @property
    def vfov(self) -> float:
        """Vertical field of view in degrees (no distortion)."""
        return float(np.degrees(2 * np.arctan2(self.height / 2.0, self.fy)))

    # ---- Distortion Models --------------------------------------------------

    @cached_property
    def _fold_r2(self) -> float:
        """The squared undistorted radius where the radial distortion folds back.

        The model's polynomials  fit the lens only inside its field of view.
        Farther out, the distorted radius can stop to grow and fall again. The
        model then puts points far outside the view back into the image. Infinity
        when the distorted radius always grows.
        """
        k1, k2, _, _, k3, k4, k5, k6 = self.dist + (0.0,) * (8 - len(self.dist))

        # The distorted radius is r N(s) / D(s) with s = r^2. Its derivative has
        # the sign of N D + 2 s (N' D - N D'). The fold is at the first positive
        # root of this polynomial, or at the first pole of the model.
        num = np.array([k3, k2, k1, 1.0])
        den = np.array([k6, k5, k4, 1.0])
        wronskian: FloatArray = np.polysub(
            np.polymul(np.polyder(num), den),
            np.polymul(num, np.polyder(den)),
        )
        slope = np.polyadd(np.polymul(num, den), np.polymul([2.0, 0.0], wronskian))
        roots = np.concatenate([np.roots(slope), np.roots(den)])
        real = roots.real[(np.abs(roots.imag) <= 1e-9 * np.abs(roots)) & (roots.real > 0)]

        return float(real.min()) if real.size else math.inf

    @cached_property
    def _hidden_folds(self) -> tuple[FloatArray, FloatArray] | None:
        """Where the tangential terms fold the image inside the radial fold.

        Let ``P = (p2, p1)``, and let ``c`` be the part of ``P`` along the
        direction from the center to a point at the radius ``r``. With the radial
        factor ``R`` and ``g = d(r R)/dr``, the determinant of the Jacobian is

            (g + 6 c r) (R + 2 c r) - 4 r^2 (|P|^2 - c^2)

        It is positive at the center. On the way out, it falls to zero where ``c``
        is equal to the larger root of this quadratic, ``c0(r)``. Thus a point is
        behind a fold when ``c`` is less than ``c0`` at any smaller radius.

        Returns radii and the largest ``c0`` up to each radius. None for a lens
        where the sign of the determinant alone finds each point behind a fold.
        """
        k1, k2, p1, p2, k3, k4, k5, k6 = self.dist + (0.0,) * (8 - len(self.dist))
        p = math.hypot(p1, p2)
        if p == 0:
            return None

        r = self._start_radii[1]
        s = r * r
        den = 1 + s * (k4 + s * (k5 + s * k6))
        radial = (1 + s * (k1 + s * (k2 + s * k3))) / den
        d_num = k1 + s * (2 * k2 + 3 * k3 * s)
        d_den = k4 + s * (2 * k5 + 3 * k6 * s)
        g = radial + 2 * s * (d_num - radial * d_den) / den

        # This form of the root prevents cancellation. Without a real root, the
        # determinant is positive in each direction. No c is less than -p, so the
        # value -2 p means "no fold".
        b = g + 3 * radial
        disc = b * b - 16 * (g * radial - 4 * p * p * s)
        with np.errstate(divide="ignore", invalid="ignore"):
            c0 = (4 * p * p * s - g * radial) / (r * (b + np.sqrt(disc)))
        c0 = np.where(disc >= 0, np.maximum(c0, -2 * p), -2 * p)
        limit = np.maximum.accumulate(c0)

        # A fold hides points only where the determinant becomes positive again.
        hides = (limit > -p) & (np.maximum(c0, -p) < limit)

        return (r, limit) if np.any(hides) else None

    def _in_lens(self, x: FloatArray, y: FloatArray, det: FloatArray) -> BoolArray:
        """True where the distortion model is valid: from the center to the first fold.

        ``det`` is the determinant of the Jacobian at ``(x, y)``. It adds the
        effect of the tangential terms, which move the fold a little.
        """
        ok = (x * x + y * y < self._fold_r2) & (det > 0)
        if self._hidden_folds is not None:
            radii, limit = self._hidden_folds
            p1, p2 = self.dist[2:4]
            r = np.hypot(x, y)
            k = np.searchsorted(radii, r, side="right") - 1
            ok = ok & (p2 * x + p1 * y >= r * limit[k])

        return ok

    def _distort(self, x: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Undistorted to distorted normalized image coordinates.

        Points outside the valid area of the lens model give NaN.
        """
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            xd, yd, j11, j12, j22 = self._distort_with_jacobian(x, y)
            ok = self._in_lens(x, y, j11 * j22 - j12 * j12)

        return np.where(ok, xd, np.nan), np.where(ok, yd, np.nan)

    def _distort_with_jacobian(
        self,
        x: FloatArray,
        y: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        """The distortion polynomials and their Jacobian ``[[j11, j12], [j12, j22]]``."""
        # Missing coefficients are zero.
        d = self.dist + (0.0,) * (8 - len(self.dist))
        k1, k2, p1, p2, k3, k4, k5, k6 = d

        # The radial factor num / den is a ratio of polynomials in r^2 (k1 to k6).
        # d_radial is its derivative with respect to r^2.
        r2 = x * x + y * y
        num = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
        den = 1 + r2 * (k4 + r2 * (k5 + r2 * k6))
        radial = num / den
        d_num = k1 + r2 * (2 * k2 + 3 * k3 * r2)
        d_den = k4 + r2 * (2 * k5 + 3 * k6 * r2)
        d_radial = (d_num - radial * d_den) / den

        # The tangential terms (p1, p2) model a lens that is not parallel to the sensor.
        xy = x * y
        xd = x * radial + 2 * p1 * xy + p2 * (r2 + 2 * x * x)
        yd = y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * xy

        # The partial derivatives. d(r^2)/dx = 2 x and d(r^2)/dy = 2 y.
        j11 = radial + 2 * x * x * d_radial + 2 * p1 * y + 6 * p2 * x
        j12 = 2 * xy * d_radial + 2 * p1 * x + 2 * p2 * y
        j22 = radial + 2 * y * y * d_radial + 6 * p1 * y + 2 * p2 * x

        return xd, yd, j11, j12, j22

    @cached_property
    def _start_radii(self) -> tuple[FloatArray, FloatArray]:
        """A table of distorted radii and the undistorted radii where their inverse starts.

        The distorted radius always grows up to the fold, so the table can invert
        it. The tangential terms move a point by at most ``3 |p| r^2``. The table
        adds this to the distorted radius, so the start is not farther from the
        center than the solution, and Newton steps do not begin near the fold.
        """
        k1, k2, p1, p2, k3, k4, k5, k6 = self.dist + (0.0,) * (8 - len(self.dist))

        # Even steps of the view angle, up to the fold or to almost 90 degrees.
        end = min(math.sqrt(self._fold_r2) * (1.0 - 1e-9), 1e6)
        r = np.tan(np.linspace(0.0, math.atan(end), 2048))
        s = r * r
        num = 1 + s * (k1 + s * (k2 + s * k3))
        den = 1 + s * (k4 + s * (k5 + s * k6))
        rd = r * num / den + 3 * math.hypot(p1, p2) * s

        return np.maximum.accumulate(rd), r

    def _undistort(self, xd: FloatArray, yd: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Invert the distortion model.

        Points where the model has no inverse (outside the valid area of the
        lens model) give NaN.
        """
        # The number of points that the inverse of the distortion model solves at a time.
        _block = 16384

        # Small blocks give better cache performance.
        xd, yd = np.broadcast_arrays(xd, yd)
        flat_x, flat_y = xd.ravel(), yd.ravel()
        out = np.empty((2, flat_x.size))
        for i in range(0, flat_x.size, _block):
            block = slice(i, i + _block)
            out[:, block] = self._undistort_block(flat_x[block], flat_y[block])

        return out[0].reshape(xd.shape), out[1].reshape(xd.shape)

    def _undistort_block(
        self,
        xd: FloatArray,
        yd: FloatArray,
    ) -> tuple[FloatArray, FloatArray]:
        """Invert the distortion model with Newton iterations, for 1D arrays."""
        # Points at the edge of a hidden fold need many short steps.
        iterations = 20 if self._hidden_folds is None else 40

        # The start has the direction of the distorted point. A distorted radius
        # past the end of the table has no inverse, and its NaN stays.
        rd = np.hypot(xd, yd)
        start = np.interp(rd, *self._start_radii, right=np.nan)
        scale = np.divide(start, rd, out=np.ones_like(rd), where=rd > 0)
        x, y = xd * scale, yd * scale

        # The best point so far, its error, and the step from it to the next point.
        err = np.where(np.isnan(x), np.nan, np.inf)
        step_x = step_y = np.zeros_like(x)

        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for _ in range(iterations + 1):
                xt, yt = x - step_x, y - step_y
                fx_, fy_, j11, j12, j22 = self._distort_with_jacobian(xt, yt)
                ex = fx_ - xd
                ey = fy_ - yd
                err_t = np.hypot(ex, ey)
                det = j11 * j22 - j12 * j12

                # Keep a point that is better and inside the lens area.
                better = (err_t < err) & self._in_lens(xt, yt, det)
                x = np.where(better, xt, x)
                y = np.where(better, yt, y)
                err = np.where(better, err_t, err)
                if not np.any(err > 1e-14):
                    break

                # Newton step: solve J (step_x, step_y) = (ex, ey) with the 2x2 inverse.
                # A step that went too far becomes shorter.
                step_x = np.where(better, (j22 * ex - j12 * ey) / det, 0.5 * step_x)
                step_y = np.where(better, (j11 * ey - j12 * ex) / det, 0.5 * step_y)

        # Points that did not converge have no inverse in the lens area. The limit
        # follows the size of the point, because the rounding error does.
        ok = err <= 1e-9 * np.maximum(rd, 1.0)

        return np.where(ok, x, np.nan), np.where(ok, y, np.nan)

    # ---- Pixel <-> Ray ------------------------------------------------------

    def pixel_to_normalized(self, u: ArrayLike, v: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Pixel coordinates to undistorted normalized image coordinates."""
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)

        # Invert K. Solve the row first, because the column has the skew term.
        yn = (v - self.cy) / self.fy
        xn = (u - self.cx - self.skew * yn) / self.fx
        if self.dist:
            xn, yn = self._undistort(xn, yn)

        return xn, yn

    def pixel_to_ray(self, u: ArrayLike, v: ArrayLike) -> FloatArray:
        """Pixel coordinates to unit ray directions in the camera frame.

        Returns an array of shape ``(..., 3)``.
        """
        # The point (xn, yn, 1) on the z = 1 plane gives the ray direction.
        # Divide it by its length, and write it into the output in place.
        xn, yn = self.pixel_to_normalized(u, v)
        inv = 1.0 / np.sqrt(xn * xn + yn * yn + 1.0)
        rays = np.empty((*inv.shape, 3))
        np.multiply(xn, inv, out=rays[..., 0])
        np.multiply(yn, inv, out=rays[..., 1])
        rays[..., 2] = inv

        return rays

    def ray_to_pixel(self, rays: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Camera-frame directions (or points) to pixel coordinates.

        Directions with ``z <= 0`` point behind the camera and give NaN. So do
        directions outside the valid area of the lens model, which the distortion
        polynomials would put at a wrong place in the image.
        """
        rays = np.asarray(rays, dtype=float)
        # Project onto the z = 1 plane: the normalized image coordinates.
        z = rays[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(z > 0, rays[..., 0] / z, np.nan)
            y = np.where(z > 0, rays[..., 1] / z, np.nan)
        if self.dist:
            x, y = self._distort(x, y)

        # Apply K.
        u = self.fx * x + self.skew * y + self.cx
        v = self.fy * y + self.cy

        return u, v

    def contains(self, u: ArrayLike, v: ArrayLike) -> BoolArray:
        """True where a pixel coordinate is inside the image area."""
        return in_image(self, u, v)
