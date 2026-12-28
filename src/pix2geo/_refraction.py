"""Model atmospheric refraction for projection and fallback intersections.

Ray curvature
-------------
At sea level, k measures horizontal ray curvature relative to Earth's
curvature. Over a short horizontal path of length L, the drop below a
straight line is approximately ``k L^2 / (2R)``, about 1 m at 10 km for
``k = 0.13``.

The model assumes the density gradient decreases exponentially with
height. At ``k = 0.17``, the predicted bend is within about 10% of the
standard atmosphere below 20 km and about 25% too large from space.

Ray parameter
-------------
The direction changes at a rate of ``-(k / R) exp(-h / AIR_SCALE) w``,
where w is the component of local up perpendicular to the initial
direction. The parameter t measures distance along that initial direction.
It differs from the range by less than 3 mm at 30 km.

Keep this model in sync with :mod:`pix2geo.backends._kernel`.
"""

from __future__ import annotations

import numpy as np

from ._geodesy import WGS84_B, WGS84_E2, WGS84_EP2, ray_ellipsoid_intersection
from ._typing import FloatArray

#: The mean earth radius in meters, for the definition of ``k``.
EARTH_RADIUS = 6_371_008.8

#: The height in meters over which the bend falls by the factor e. With
#: ``k = 0.17``, this gives the refractive index of the standard atmosphere at sea
#: level.
AIR_SCALE = 10_400.0

#: A ray is straight above this height in meters.
AIR_TOP = 80_000.0

#: Integration steps for the part of a ray in the air.
AIR_STEPS = 8

# The rays go through the integration in chunks that fit in the CPU cache.
_CHUNK = 8192


def bend_rays(
    o: FloatArray, d: FloatArray, t: FloatArray, k: float, steps: int = AIR_STEPS
) -> tuple[FloatArray, FloatArray]:
    """Return the position and direction corrections to the straight ray at t.

    Each row of ``d`` is a unit direction. Supply one shared origin or one
    per ray in ``o``, and one distance per ray in ``t``. Both corrections
    have shape ``(n, 3)``.
    """
    offset, turn = np.empty_like(d), np.empty_like(d)
    for start in range(0, len(d), _CHUNK):
        part = slice(start, start + _CHUNK)
        origin = o if len(o) == 1 else o[part]
        offset[part], turn[part] = _bend(origin, d[part], t[part], k, steps)

    return offset, turn


def _bend(
    o: FloatArray, d: FloatArray, t: FloatArray, k: float, steps: int
) -> tuple[FloatArray, FloatArray]:
    # The ray is straight until it enters the air. A ray that does not enter it
    # gets steps of length zero.
    near, far = ray_ellipsoid_intersection(o, d, AIR_TOP)
    t_air = np.minimum(np.where(near > 0, near, np.where(far > 0, 0.0, np.inf)), t)
    step = ((t - t_air) / steps)[:, None]

    # The Runge-Kutta-Nystrom method of order 4. The last rate of a step is also
    # the first rate of the next one. p is the point on the straight ray.
    p = o + t_air[:, None] * d
    offset, turn = np.zeros_like(d), np.zeros_like(d)
    r0 = _turn_rate(p, d, k)
    for _ in range(steps):
        middle = p + 0.5 * step * d + offset + 0.5 * step * (turn + 0.25 * step * r0)
        r1 = _turn_rate(middle, d, k)
        p = p + step * d
        r2 = _turn_rate(p + offset + step * (turn + 0.5 * step * r1), d, k)
        offset = offset + step * (turn + step / 6.0 * (r0 + 2.0 * r1))
        turn = turn + step / 6.0 * (r0 + 4.0 * r1 + r2)
        r0 = r2

    return offset, turn


def _turn_rate(p: FloatArray, d: FloatArray, k: float) -> FloatArray:
    """The change of the ray direction for each meter at the points ``p``."""
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    q = x * x + y * y
    r2 = q + z * z

    # The height above the ellipsoid along the line to the earth center.
    h = np.sqrt(r2) - WGS84_B / np.sqrt(1.0 - WGS84_E2 * q / r2)
    rate = (k / EARTH_RADIUS) * np.exp(np.maximum(h, 0.0) / -AIR_SCALE)

    # The up vector is the ellipsoid normal. Remove its part along the ray.
    zn = z * (1.0 + WGS84_EP2)
    inv = 1.0 / np.sqrt(q + zn * zn)
    up = np.stack([x * inv, y * inv, zn * inv], axis=-1)
    along = np.einsum("ij,ij->i", up, d)

    return rate[:, None] * (along[:, None] * d - up)


def aim_rays(
    o: FloatArray, vec: FloatArray, k: float, steps: int = AIR_STEPS, passes: int = 8
) -> tuple[FloatArray, FloatArray]:
    """Find the departure and arrival directions for rays from o to o + vec.

    Uses the departure direction to project a point into the camera. It
    points slightly above the straight line. The inputs follow the shapes
    of ``o`` and ``d`` in :func:`bend_rays`. Limit the iterations with ``passes``.
    """
    # Bend the ray to the point, then aim higher by the offset. Each pass makes
	# the error much smaller. A long ray with a strong bend needs more passes.
	# When a pass changes the direction by less than 1e-7 rad, the error left
	# is at least 10 times smaller, which is 1 mm at 100 km.
    start = vec / np.linalg.norm(vec, axis=1, keepdims=True)
    for _ in range(passes):
        t = np.einsum("ij,ij->i", vec, start)
        offset, turn = bend_rays(o, start, t, k, steps)
        last = start
        start = vec - offset
        start /= np.linalg.norm(start, axis=1, keepdims=True)
        if not (np.abs(start - last) > 1e-7).any():
            break
    end = start + turn

    return start, end / np.linalg.norm(end, axis=1, keepdims=True)


def bent_ray_ellipsoid_intersection(
    o: FloatArray, d: FloatArray, height: float, k: float
) -> tuple[FloatArray, FloatArray]:
    """Find the first intersection with the ellipsoid expanded by ``height`` meters.

    Returns the ray parameter and ECEF position. Rays that miss or start
    below the ellipsoid give NaN. See :func:`bend_rays` for input shapes.
    """
    # Start at the hit of the straight ray. A straight ray that passes above the
    # ellipsoid starts at its lowest point, because the bend can still bring it down.
    near, _ = ray_ellipsoid_intersection(o, d, height)
    lowest = -np.einsum("ij,ij->i", np.broadcast_to(o, d.shape), d)
    t = np.where(np.isnan(near), lowest, near)
    t[~(t > 0)] = np.nan
    points = np.full(d.shape, np.nan)

    # Follow the bent ray to t, then go straight on, or back, to the ellipsoid. The
    # error of a pass is the square of its last distance, over the earth radius.
    todo = np.flatnonzero(np.isfinite(t))
    d = d[todo]
    o = o if len(o) == 1 else o[todo]
    for _ in range(5):
        offset, turn = bend_rays(o, d, t[todo], k)
        p, along = o + t[todo, None] * d + offset, d + turn
        near, _ = ray_ellipsoid_intersection(p, along, height)
        lowest = -np.einsum("ij,ij->i", p, along)
        t[todo] += np.where(np.isnan(near), lowest, near)
    t[todo[np.isnan(near)]] = np.nan
    points[todo] = p + near[:, None] * along

    return t, points
