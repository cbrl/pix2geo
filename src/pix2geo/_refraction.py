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

from ._geodesy import WGS84_A, WGS84_B, WGS84_E2, WGS84_EP2, ray_ellipsoid_intersection
from ._typing import FloatArray

#: The mean earth radius in meters, for the definition of ``k``.
EARTH_RADIUS = 6_371_008.8

#: The height in meters over which the bend falls by the factor e. With
#: ``k = 0.17``, this gives the refractive index of the standard atmosphere at sea
#: level.
AIR_SCALE = 10_400.0

#: A ray is straight above this height in meters.
AIR_TOP = 80_000.0

#: Use a short fixed loop for local rays. Double the number of steps for
#: longer paths in the atmosphere, up to the length of a grazing pass.
AIR_STEPS = 8
AIR_STEP_LENGTH = 8_000.0
AIR_MAX_STEPS = 256

#: Maximum transverse miss in meters for inverse projection.
_AIM_TOLERANCE = 1e-5

# The rays go through the integration in chunks that fit in the CPU cache.
_CHUNK = 8192


def bend_rays(
    o: FloatArray, d: FloatArray, t: FloatArray, k: float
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
        near, far = ray_ellipsoid_intersection(origin, d[part], AIR_TOP)
        entry = np.where(near > 0, near, np.where(far > 0, 0.0, np.inf))
        t_air = np.minimum(entry, t[part])
        length = t[part] - t_air

        # Group by atmospheric path length. An orbital ray in a batch of
        # local rays should not change their step size or computation cost.
        steps = AIR_STEPS
        if not (length > steps * AIR_STEP_LENGTH).any():
            offset[part], turn[part] = _bend(origin, d[part], t[part], t_air, k, steps)
            continue

        pending = np.arange(len(length))
        while len(pending):
            longer = (steps < AIR_MAX_STEPS) & (length[pending] > steps * AIR_STEP_LENGTH)
            group, pending = pending[~longer], pending[longer]
            if len(group):
                rows = start + group
                origins = origin if len(o) == 1 else origin[group]
                offset[rows], turn[rows] = _bend(origins, d[rows], t[rows], t_air[group], k, steps)
            steps *= 2

    return offset, turn


def _bend(
    o: FloatArray, d: FloatArray, t: FloatArray, t_air: FloatArray, k: float, steps: int
) -> tuple[FloatArray, FloatArray]:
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
    along = np.vecdot(up, d)

    return rate[:, None] * (along[:, None] * d - up)


def aim_rays(
    o: FloatArray, vec: FloatArray, k: float, passes: int = 16
) -> tuple[FloatArray, FloatArray]:
    """Find departure and arrival directions for rays from o to o + vec.

    Return NaN for coincident points or rays that fail to converge. Each
    iteration works only on rays that still miss their target.
    """
    # Bound the memory for the per-ray iteration history on large frames.
    start, end = np.empty_like(vec), np.empty_like(vec)
    for i in range(0, len(vec), _CHUNK):
        part = slice(i, i + _CHUNK)
        origin = o if len(o) == 1 else o[part]
        start[part], end[part] = _aim(origin, vec[part], k, passes)
    return start, end


def _aim(o: FloatArray, vec: FloatArray, k: float, passes: int) -> tuple[FloatArray, FloatArray]:
    distance = np.linalg.norm(vec, axis=1)
    todo = np.flatnonzero((distance > 0) & np.isfinite(distance))
    start, end = np.full_like(vec, np.nan), np.full_like(vec, np.nan)
    direction = vec[todo] / distance[todo, None]
    previous = None
    for _ in range(passes):
        if not len(todo):
            break
        target = vec[todo]
        t = np.vecdot(target, direction)
        offset, turn = bend_rays(o if len(o) == 1 else o[todo], direction, t, k)
        error = target - t[:, None] * direction - offset
        done = np.linalg.norm(error, axis=1) <= _AIM_TOLERANCE
        start[todo[done]] = direction[done]
        end[todo[done]] = direction[done] + turn[done]

        # Correct the transverse miss. At grazing incidence a small change
        # in aim also changes the bend substantially. Estimate that response
        # with a secant step along the last correction and bound its gain.
        todo = todo[~done]
        if not len(todo):
            break
        direction = direction[~done]
        miss = error[~done]
        if previous is not None:
            last_miss, last_step = previous
            change = miss - last_miss[~done]
            gain = -np.vecdot(last_step[~done], change) / np.maximum(
                np.vecdot(change, change), 1e-30
            )
            correction = miss * np.clip(gain, 0.5, 4.0)[:, None]
        else:
            correction = miss
        previous = miss, correction
        direction += correction / t[~done, None]
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)

    return start, end / np.linalg.norm(end, axis=1, keepdims=True)


def bent_ray_ellipsoid_intersection(
    o: FloatArray, d: FloatArray, height: float, k: float
) -> tuple[FloatArray, FloatArray]:
    """Find the first intersection with the ellipsoid expanded by ``height`` meters.

    Returns the ray parameter and ECEF position. Rays that miss or start
    below the ellipsoid give NaN. See :func:`bend_rays` for input shapes.
    """
    # Minimize the ellipsoid equation along the line. At mid-latitudes
    # closest approach to Earth's center can lie behind the camera.
    axes = np.array([WGS84_A + height, WGS84_A + height, WGS84_B + height])

    def closest(origin: FloatArray, direction: FloatArray) -> FloatArray:
        scaled = direction / axes
        return -np.vecdot(origin / axes, scaled) / np.vecdot(scaled, scaled)

    # Start at the straight hit, or at the minimum if bending is needed.
    near, _ = ray_ellipsoid_intersection(o, d, height)
    t = np.where(np.isnan(near), closest(o, d), near)
    t[~(t > 0)] = np.nan
    points = np.full(d.shape, np.nan)

    # Intersect the local tangent with the ellipsoid. While the tangent
    # still misses, advance to its minimum. Near grazing incidence it can
    # take many such steps before the tangent first reaches the surface.
    todo = np.flatnonzero(np.isfinite(t))
    for _ in range(32):
        if not len(todo):
            break
        origin = o if len(o) == 1 else o[todo]
        direction = d[todo]
        offset, turn = bend_rays(origin, direction, t[todo], k)
        p = origin + t[todo, None] * direction + offset
        along = direction + turn
        near, _ = ray_ellipsoid_intersection(p, along, height)
        delta = np.where(np.isnan(near), closest(p, along), near)
        t[todo] += delta

        # A stationary minimum above the surface is a genuine miss.
        # Accept only a converged intersection in front of the camera.
        done = (np.abs(near) <= 1e-4) & (t[todo] > 0)
        points[todo[done]] = p[done] + near[done, None] * along[done]
        todo = todo[(np.abs(delta) > 1e-4) & (t[todo] > 0)]

    t[~np.isfinite(points[:, 0])] = np.nan
    return t, points
