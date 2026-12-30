"""Find the first terrain crossing along each ECEF ray.

Backends
--------
All backends share the same Python source. Keep the kernel within the
subset that both Numba and CuPy can compile. :func:`build_kernels` applies
a different decorator for each backend.

* Python uses an identity decorator.
* Numba uses ``numba.njit``.
* CuPy uses ``cupyx.jit.rawkernel(device=True)``. :class:`KernelMath`
  supplies CuPy ufuncs because the CUDA compiler cannot translate
  Python's math module.

Algorithm
---------
1. **Clip the ray.** Restrict the search to the terrain's elevation band
   and bounding sphere. Divide the remaining path into equal segments
   (see :func:`make_ray_limits`).
2. **Map each segment to the grid.** Use two Bowring iterations to convert
   each endpoint from ECEF to geodetic coordinates. Map longitude and
   latitude to column and row. Interpolate both linearly within the segment.
   A parabola approximates ellipsoidal height as Earth curves away.
3. **Search the quadtree.** Start at the finest level where the segment
   fits in a block of at most 2 x 2 nodes. Visit nodes depth first,
   nearest first.

   a. Clip the segment to the node's footprint with a slab test.
   b. Skip the entire subtree if the clipped segment stays above the
      node's maximum elevation.
   c. At a leaf, read the four corner posts and solve a quadratic for
      the intersection with the bilinear surface.

4. **Return the nearest crossing from above.** For a segment along a cell
   edge, compare stops on both sides. Evaluate the ECEF ray at the hit and
   convert the point to latitude, longitude, and height.

If a ray enters a cell below the surface, the crossing location is
unknown. Stop and report whether the ray started underground, crossed
a hole, or entered from outside the raster.

Step 3 uses coordinates relative to a grid point near the segment start.
This keeps the values small enough for single precision on the GPU.

Refraction
----------
The ray parameter measures distance along the initial direction even
when the path bends. Expand the clipping limits to include possible
curved paths. :func:`bend_to` computes the offset up to the first
segment. Each subsequent segment adds a parabolic correction that
partly offsets Earth's curvature.

Grid mapping
------------
:func:`make_grid_params` packs the mapping into a float64 vector.

* ``params[P_AFFINE:P_AFFINE + 6]``: affine ``(A, B, C, D, E, F)`` from
  (lon, lat) in degrees to fractional indices ``u = A*lon + B*lat + C`` and
  ``v = D*lon + E*lat + F``.
* ``params[P_WRAP]``: center longitude for wrap-around, or NaN for no wrap.
* ``params[P_MODE]``: ``MODE_AFFINE`` when ``(u, v)`` are grid coordinates.
  ``MODE_LUT`` when ``(u, v)`` address the lookup tables ``lut_x`` and
  ``lut_y``, which hold grid coordinates on a regular lon/lat lattice (for
  projected CRSs). The tables end a little beyond the raster. The kernel cuts a
  segment that crosses their border, and walks only the inner part.
* ``params[P_POLE]``: 0 when the lookup table lattice is regular in lon/lat. 1
  or -1 when it is regular in the polar plane of the north or south pole (see
  :func:`~pix2geo._geodesy.polar_plane`), which has no singularity at the pole.
  The affine then maps from polar plane coordinates in place of (lon, lat).
* ``params[P_A]``, ``params[P_B]``, ``params[P_E2]``, ``params[P_EP2]``:
  ellipsoid semi-major and semi-minor axes, and first and second
  eccentricity squared. Precompute all four to avoid deriving ``b``
  and ``ep2`` at every point.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from types import FunctionType
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypeVar

import numpy as np

from .._geodesy import WGS84_A, WGS84_B, WGS84_E2, WGS84_EP2
from .._refraction import (
    AIR_MAX_STEPS,
    AIR_SCALE,
    AIR_STEP_LENGTH,
    AIR_STEPS,
    AIR_TOP,
    EARTH_RADIUS,
)
from .._typing import (
    FloatArray,
    GridLut,
    GridParams,
    HeightGrid,
    LevelOffsets,
    LevelShapes,
    NodeStack,
    PyramidData,
    RayLimits,
)
from ..status import RayStatus

if TYPE_CHECKING:
    from ..terrain import Terrain

_F = TypeVar("_F", bound=Callable[..., Any])


class Decorator(Protocol):
    """A function decorator that keeps the signature, such as ``numba.njit(...)``."""

    def __call__(self, func: _F, /) -> _F: ...


class KernelMath(Protocol):
    """The math functions that the kernel calls. The ``math`` module has all of them."""

    @property
    def nan(self) -> float: ...

    def sqrt(self, x: float, /) -> float: ...

    def sin(self, x: float, /) -> float: ...

    def cos(self, x: float, /) -> float: ...

    def exp(self, x: float, /) -> float: ...

    def atan2(self, y: float, x: float, /) -> float: ...

    def degrees(self, x: float, /) -> float: ...

    def floor(self, x: float, /) -> float: ...

    def ceil(self, x: float, /) -> float: ...

    def isfinite(self, x: float, /) -> bool: ...


#: Signature of the ``trace_rays`` kernel: terrain arrays, the ray limits,
#: the ray batch, then the ``(N_OUT, n)`` output array.
TraceRaysKernel = Callable[
    [
        HeightGrid,
        PyramidData,
        LevelOffsets,
        LevelShapes,
        GridParams,
        GridLut,
        GridLut,
        RayLimits,
        FloatArray,
        FloatArray,
        FloatArray,
    ],
    None,
]


class Kernels(NamedTuple):
    """The kernel functions that :func:`build_kernels` makes."""

    bilinear_hit: Callable[..., float]
    clip_slab: Callable[..., tuple[float, float]]
    trace_segment: Callable[..., tuple[float, int]]
    ecef_to_geodetic: Callable[..., tuple[float, float, float]]
    ecef_to_table: Callable[..., tuple[float, float, float, float]]
    table_to_grid: Callable[..., tuple[float, float]]
    ecef_to_grid: Callable[..., tuple[float, float, float]]
    cut_at_table: Callable[..., tuple[float, ...]]
    ellipsoid_hits: Callable[..., tuple[float, float]]
    clip_ray: Callable[..., tuple[float, float, float]]
    turn_rate: Callable[..., tuple[float, float, float, float]]
    bend_to: Callable[..., tuple[float, ...]]
    trace_one: Callable[..., tuple[float, int, float, float, float]]
    trace_ray: Callable[..., None]
    trace_rays: TraceRaysKernel


# Layout of the ``params`` vector.
P_AFFINE = 0
P_WRAP = 6
P_MODE = 7
P_A = 8
P_B = 9
P_E2 = 10
P_EP2 = 11
P_POLE = 12
N_PARAMS = 13

MODE_AFFINE = 0.0
MODE_LUT = 1.0

# Layout of the ``limits`` vector.
L_H_MIN = 0
L_H_MAX = 1
L_T_MAX = 2
L_SEGMENT = 3
L_CENTER = 4
L_RADIUS = 7
L_BEND = 8
L_OCCLUSION = 9
N_LIMITS = 10  # For occlusion only, limits[N_LIMITS + r] holds the distance to target r.

#: Variables that start with this value are float64 on the GPU. A literal is not.
ZERO: float = np.float64(0.0)

# Layout of the rows of the output array.
O_T = 0
O_LAT = 1
O_LON = 2
O_H = 3
O_STATUS = 4
N_OUT = 5

# The ray states as plain integers, because cupyx.jit cannot compile an enum.
S_INVALID = int(RayStatus.INVALID)
S_HIT = int(RayStatus.HIT)
S_SKY = int(RayStatus.SKY)
S_OUTSIDE = int(RayStatus.OUTSIDE)
S_HOLE = int(RayStatus.HOLE)
S_UNDERGROUND = int(RayStatus.UNDERGROUND)
S_MAX_RANGE = int(RayStatus.MAX_RANGE)

#: The state of a segment that ends above the surface. The ray continues.
S_CONTINUE = -1

# The results of bilinear_hit that are not a segment parameter.
NO_HIT = -1.0
BELOW = -2.0

#: Treat small negative clearances at cell entry as surface contact.
#: Roundoff increases with local relief, especially in float32. The
#: tolerance combines a fixed distance in meters with a fraction of
#: the cell's elevation range.
SURFACE_TOL = 0.01
SURFACE_TOL_RELIEF = 1e-3

#: The height band of the terrain grows by this margin (meters) on each side.
#: It covers the difference between a grown ellipsoid and a surface of
#: constant height (less than 3 cm below 20 km).
BAND_MARGIN = 1.0


def make_grid_params(
    affine: Sequence[float],
    wrap_center: float | None = None,
    use_lut: bool = False,
    pole: int = 0,
) -> GridParams:
    """Pack the (lon, lat) to grid mapping into the ``params`` vector."""
    params = np.empty(N_PARAMS)
    params[P_AFFINE : P_AFFINE + 6] = affine
    params[P_WRAP] = np.nan if wrap_center is None else wrap_center
    params[P_MODE] = MODE_LUT if use_lut else MODE_AFFINE
    params[P_A] = WGS84_A
    params[P_B] = WGS84_B
    params[P_E2] = WGS84_E2
    params[P_EP2] = WGS84_EP2
    params[P_POLE] = pole
    return params


def make_ray_limits(
    terrain: Terrain,
    max_range: float | None,
    max_segment_length: float,
    refraction: float = 0.0,
    occlusion_distances: FloatArray | None = None,
) -> RayLimits:
    """Pack the ray clip settings into the ``limits`` vector.

    * ``limits[L_H_MIN]``, ``limits[L_H_MAX]``: the height band of the
      terrain, with :data:`BAND_MARGIN`. The kernel clips each ray to it.
    * ``limits[L_T_MAX]``: the largest ray parameter (``max_range``), or
      infinity for no limit.
    * ``limits[L_SEGMENT]``: the longest segment (``max_segment_length``).
    * ``limits[L_CENTER:L_CENTER + 3]``, ``limits[L_RADIUS]``: the sphere around
      the terrain (:meth:`~pix2geo.terrain.Terrain.bounding_sphere`), with
      :data:`BAND_MARGIN`. No point outside it is over the raster and in the
      height band.
    * ``limits[L_BEND]``: the curvature (1/m) of a horizontal ray at sea level, from
      the coefficient ``refraction``. 0 for straight rays.
    * ``limits[L_OCCLUSION]``: 1 for visibility checks. In this mode the
      distances after the fixed fields replace ``L_T_MAX`` for each ray.
    """
    center, radius = terrain.bounding_sphere()
    limits = np.empty(N_LIMITS + (0 if occlusion_distances is None else len(occlusion_distances)))
    limits[L_H_MIN] = terrain.h_min - BAND_MARGIN
    limits[L_H_MAX] = terrain.h_max + BAND_MARGIN
    limits[L_T_MAX] = math.inf if max_range is None else max_range
    limits[L_SEGMENT] = max_segment_length
    limits[L_CENTER : L_CENTER + 3] = center
    limits[L_RADIUS] = radius + BAND_MARGIN
    limits[L_BEND] = refraction / EARTH_RADIUS
    limits[L_OCCLUSION] = occlusion_distances is not None
    if occlusion_distances is not None:
        limits[N_LIMITS:] = occlusion_distances

    return limits


def stack_size(num_levels: int) -> int:
    """Bound the number of stack entries for depth-first traversal.

    The root occupies one slot. Replacing a node with up to four children
    adds at most three slots per level. The same bound covers starting
    with up to four nodes below the root.
    """
    return 4 * num_levels + 4


def run_cpu_kernel(
    trace_rays: TraceRaysKernel,
    terrain: Terrain,
    orig: FloatArray,
    dirs: FloatArray,
    limits: RayLimits,
) -> FloatArray:
    """Call a CPU ``trace_rays`` kernel for one ray batch and return its ``(N_OUT, n)`` output."""
    params, lut_x, lut_y = terrain.grid_mapping()
    pyr = terrain.pyramid
    out = np.empty((N_OUT, len(dirs)))
    trace_rays(
        terrain.heights, pyr.data, pyr.offsets, pyr.shapes, params, lut_x, lut_y,
        limits, orig, dirs, out,
    )  # fmt: skip

    return out


# ---- Kernel functions -------------------------------------------------------


# The kernel functions use these aliases. build_kernels makes copies of the
# functions using different values for the alias depending on the backend.
prange = range
real = float
index = int


def bilinear_hit(
    h00: float,
    h10: float,
    h01: float,
    h11: float,
    u0: float,
    v0: float,
    z0: float,
    dx: float,
    dy: float,
    dz: float,
    curve: float,
    ta: float,
    tb: float,
) -> float:
    # Smallest t in [ta, tb] where the segment (u0, v0, z0) + t (dx, dy, dz)
    # goes through the bilinear patch of a cell from above. The height of
    # the segment is less than this line by curve t (1 - t). (u0, v0) is the
    # segment start relative to the cell corner. Returns NO_HIT if there is
    # none, and BELOW if the segment is already below the patch at ta.

    # The four corner posts of the cell are h00 at (0, 0), h10 at (1, 0), h01 at
    # (0, 1) and h11 at (1, 1). The patch is H(u, v) = h00 + b u + c v + d u v, where (u, v) is the
    # position in the cell.
    b = h10 - h00
    c = h01 - h00
    d = h00 - h10 - h01 + h11

    # The position in the cell at ta. The equation below starts at this point,
    # not at the segment start. The segment start can be hundreds of cells
    # away, where the products below lose their precision in float32.
    ua = u0 + ta * dx
    va = v0 + ta * dy
    length = tb - ta

    # The height of the segment above the patch is a quadratic in s = t - ta:
    # f(s) = z(s) - H(u(s), v(s)) = qa s^2 + qb s + fa
    qa = curve - d * dx * dy
    qb = dz - curve * (1.0 - 2.0 * ta) - b * dx - c * dy - d * (ua * dy + va * dx)
    fa = z0 - h00 + ta * (dz - curve * (1.0 - ta)) - b * ua - c * va - d * ua * va

    if fa <= 0.0:
        # The segment is on or below the patch at ta. Only round-off can put a
        # segment that comes from a neighbor cell with data a little below.
        top = max(max(h00, h10), max(h01, h11))
        bottom = min(min(h00, h10), min(h01, h11))
        if fa < -(SURFACE_TOL + SURFACE_TOL_RELIEF * (top - bottom)):
            return BELOW

        # On the surface: a hit when the segment goes down. A segment that
        # rises from the surface, as from a camera on the ground, continues.
        if qb < 0.0:
            return ta

    # Find the root of f where f falls. For fa > 0, it is the smallest
    # positive root.
    if qa == 0.0:
        # f is linear: the terms of the earth curvature and of the patch cancel.
        if qb < 0.0:
            s = -fa / qb
            if s >= 0.0 and s <= length:
                return ta + s
    else:
        # f falls at the root (-qb - sqrt(disc)) / (2 qa). The two forms of
        # this root prevent cancellation.
        disc = qb * qb - 4.0 * qa * fa
        if disc >= 0.0:
            sq = math.sqrt(disc)
            s = -0.5 * (qb + sq) / qa if qb >= 0.0 else fa / (-0.5 * (qb - sq))
            if s >= 0.0 and s <= length:
                return ta + s

    # Round-off can hide a root at tb, so test the end point too.
    if fa > 0.0 and (qa * length + qb) * length + fa <= 0.0:
        return tb

    return NO_HIT


def clip_slab(
    p0: float, dp: float, lo: float, hi: float, ta: float, tb: float
) -> tuple[float, float]:
    # Clip the parameter interval [ta, tb] of one coordinate p0 + t * dp to
    # the slab lo <= p <= hi. An empty result has ta > tb.
    if dp != 0.0:
        # The parameters where the line crosses lo and hi, in increasing order.
        t0 = (lo - p0) / dp
        t1 = (hi - p0) / dp
        if t0 > t1:
            t0, t1 = t1, t0

        # Keep the part of [ta, tb] between the two crossings.
        if t0 > ta:
            ta = t0
        if t1 < tb:
            tb = t1
    elif p0 < lo or p0 > hi:
        # The line is parallel to the slab and outside it.
        return ta + 1.0, ta

    return ta, tb


def trace_segment(
    hgt: HeightGrid,
    pyr: PyramidData,
    offs: LevelOffsets,
    shp: LevelShapes,
    row0: int,
    col0: int,
    x0: float,
    y0: float,
    z0: float,
    x1: float,
    y1: float,
    z1: float,
    curve: float,
    stack: NodeStack,
) -> tuple[float, int]:
    # Walk the grid-space segment from (x0, y0, z0) to (x1, y1, z1). Returns
    # the parameter t in [0, 1] where the ray stops, and its state: S_HIT at
    # the first hit, or S_OUTSIDE, S_HOLE or S_UNDERGROUND where the segment
    # is first known to be below the surface. A segment that stays above the
    # surface gives S_CONTINUE. The caller owns the stack.
    # x and y are linear in t. The height is the parabola
    # z0 + t (z1 - z0) - curve t (1 - t), with curve >= 0.
    # (x, y) are grid coordinates relative to the grid point (col0, row0).
    # An origin near the segment keeps them small, so float32 keeps its
    # precision on large rasters.
    dx = x1 - x0
    dy = y1 - y0
    dz = z1 - z0

    # Level 0 has one node for each cell. Edge node footprints clip to this size.
    rows = shp[0, 0]
    cols = shp[0, 1]

    # Row and column offset of the child that the segment enters first.
    near_i = 0 if dy >= 0.0 else 1
    near_j = 0 if dx >= 0.0 else 1

    # The cells that the segment can touch: the rows i0 to i1 and the columns j0
    # to j1. A segment end on the border of two cells touches both.
    i0 = min(max(index(math.ceil(min(y0, y1))) - 1 + row0, 0), rows - 1)
    i1 = min(max(index(math.floor(max(y0, y1))) + row0, 0), rows - 1)
    j0 = min(max(index(math.ceil(min(x0, x1))) - 1 + col0, 0), cols - 1)
    j1 = min(max(index(math.floor(max(x0, x1))) + col0, 0), cols - 1)

    # Along a shared edge the two sides overlap in t. A hole on one
    # side can expose an earlier crossing on the side visited second.
    shared_edge = (dx == 0.0 and j0 != j1) or (dy == 0.0 and i0 != i1)
    best_t = real(1.0)
    best_state = S_CONTINUE

    # The lowest level where these cells are in at most 2 x 2 nodes. The root
    # level has one node, so the loop always ends.
    level = 0
    while (i1 >> level) - (i0 >> level) > 1 or (j1 >> level) - (j0 >> level) > 1:
        level += 1
    i0 = i0 >> level
    i1 = i1 >> level
    j0 = j0 >> level
    j1 = j1 >> level

    # Start with these nodes, far-to-near, as for the children below. A start at
    # the root would cost one step for each level above them.
    sp = 0
    for n in range(4):
        if (n >= 2 or i0 != i1) and (n % 2 == 1 or j0 != j1):
            stack[sp, 0] = level
            stack[sp, 1] = i0 if (n >= 2) == (near_i == 0) else i1
            stack[sp, 2] = j0 if (n % 2 == 1) == (near_j == 0) else j1
            sp += 1

    while sp > 0:
        # Pop the next node: level k, row i, column j.
        sp -= 1
        k = stack[sp, 0]
        i = stack[sp, 1]
        j = stack[sp, 2]

        # The footprint of the node: 2^k x 2^k cells, relative to the origin.
        # The integer subtraction is exact.
        xlo = real((j << k) - col0)
        xhi = real(min((j + 1) << k, cols) - col0)
        ylo = real((i << k) - row0)
        yhi = real(min((i + 1) << k, rows) - row0)

        # Clip the segment to the footprint. Skip the node if the segment misses it.
        ta, tb = clip_slab(x0, dx, xlo, xhi, 0.0, best_t)
        ta, tb = clip_slab(y0, dy, ylo, yhi, ta, tb)
        if ta > tb:
            continue

        # The height at both ends. Between them, the parabola is at most
        # curve (tb - ta)^2 / 4 below the straight line. zmin is this lower limit.
        za = z0 + ta * (dz - curve * (1.0 - ta))
        zb = z0 + tb * (dz - curve * (1.0 - tb))
        zmin = (za if za < zb else zb) - 0.25 * curve * (tb - ta) * (tb - ta)

        # A leaf is one cell. Its four corner posts give its highest terrain.
        if k == 0:
            h00 = real(hgt[i, j])
            h10 = real(hgt[i, j + 1])
            h01 = real(hgt[i + 1, j])
            h11 = real(hgt[i + 1, j + 1])

            # Skip a hole, which has a NaN post, and a cell below the segment.
            if not math.isfinite(h00 + h10 + h01 + h11):
                continue
            if zmin > max(max(h00, h10), max(h01, h11)):
                continue

            # Do the exact test on the bilinear patch. The footprint corner
            # (xlo, ylo) is the cell corner.
            t = bilinear_hit(h00, h10, h01, h11, x0 - xlo, y0 - ylo, z0, dx, dy, dz, curve, ta, tb)
            if t == NO_HIT:
                continue
            state = S_HIT
            if t == BELOW:
                # The parameter tr where the segment comes into the raster.
                # The steps are the same as for a node, so tr is exactly ta
                # when this cell is the first one on the segment.
                tr, _ = clip_slab(x0, dx, real(0 - col0), real(cols - col0), 0.0, 1.0)
                tr, _ = clip_slab(y0, dy, real(0 - row0), real(rows - row0), tr, 1.0)
                t = ta
                if ta > tr:
                    state = S_HOLE  # the cell before this one has no data
                elif ta > 0.0:
                    state = S_OUTSIDE  # it came in through the raster edge
                else:
                    state = S_UNDERGROUND  # the segment starts here

            if not shared_edge:
                return t, state
            # Subsequent nodes are clipped to best_t. Prefer a known hit
            # over a below-surface report at the same parameter.
            if t < best_t or best_state != S_HIT:
                best_t = t
                best_state = state
            continue

        # Skip the node if the segment is above its highest terrain.
        if zmin > pyr[offs[k] + i * shp[k, 1] + j]:
            continue

        # Push the children far-to-near, so the near child pops first. n = 3
        # is the near child and n = 0 is the far child. Only a segment
        # along a shared edge can traverse both of the other two.
        child_rows = shp[k - 1, 0]
        child_cols = shp[k - 1, 1]
        for n in range(4):
            ci = 2 * i + (near_i if n >= 2 else 1 - near_i)
            cj = 2 * j + (near_j if n % 2 == 1 else 1 - near_j)
            if ci < child_rows and cj < child_cols:
                stack[sp, 0] = k - 1
                stack[sp, 1] = ci
                stack[sp, 2] = cj
                sp += 1

    if best_state != S_CONTINUE:
        return best_t, best_state
    return real(0.0), S_CONTINUE


def ecef_to_geodetic(
    x: float,
    y: float,
    z: float,
    a: float,
    b: float,
    e2: float,
    ep2: float,
) -> tuple[float, float, float]:
    # Bowring's method with two iterations. Returns the latitude and the
    # longitude in radians and the height in meters. The ellipsoid has the
    # semi-axes a and b, and the first and second eccentricity squared e2
    # and ep2. Each angle comes from its tangent, as a sine and cosine pair.
    # Only the final angles need atan2, so the method uses no sin or cos.
    # Those are slow in float64 on GPUs.

    # The distance from the polar axis.
    p = math.sqrt(x * x + y * y)

    # The first guess of the reduced latitude beta comes from the point as if
    # it were on the ellipsoid: tan(beta) = (a z) / (b p).
    sn = a * z
    cs = b * p
    inv = 1.0 / math.sqrt(sn * sn + cs * cs)
    sb = sn * inv
    cb = cs * inv

    # Iteration 1: the latitude from beta, as tan(lat) = num / den. Then
    # beta from the latitude, as tan(beta) = (b / a) tan(lat).
    num = z + ep2 * b * sb * sb * sb
    den = p - e2 * a * cb * cb * cb
    sn = b * num
    cs = a * den
    inv = 1.0 / math.sqrt(sn * sn + cs * cs)
    sb = sn * inv
    cb = cs * inv

    # Iteration 2: the final latitude, with its sine and cosine.
    num = z + ep2 * b * sb * sb * sb
    den = p - e2 * a * cb * cb * cb
    inv = 1.0 / math.sqrt(num * num + den * den)
    sl = num * inv
    cl = den * inv

    # The longitude is exact. The height is along the ellipsoid normal. This
    # form is stable at all latitudes, also near the poles.
    lat = math.atan2(num, den)
    lon = math.atan2(y, x)
    h = p * cl + z * sl - a * math.sqrt(1.0 - e2 * sl * sl)

    return lat, lon, h


def ecef_to_table(
    x: float,
    y: float,
    z: float,
    params: GridParams,
) -> tuple[float, float, float, float]:
    # ECEF point to the fractional indices (u, v) of the lookup tables and the
    # ellipsoidal height. In affine mode, (u, v) are the grid coordinates. They
    # are exact for each point, also far outside the raster and the tables.

    lat, lon, h = ecef_to_geodetic(x, y, z, params[P_A], params[P_B], params[P_E2], params[P_EP2])

    pole = params[P_POLE]
    if pole != 0.0:
        # Polar plane coordinates. The limit is for the opposite pole, which
        # is infinitely far away in this plane.
        den = 1.0 + pole * math.sin(lat)
        if den < 1e-9:
            den = 1e-9
        q = math.cos(lat) / den
        p1 = q * math.cos(lon)
        p2 = q * math.sin(lon)
    else:
        # Longitude and latitude in degrees.
        p1 = math.degrees(lon)
        p2 = math.degrees(lat)
        c = params[P_WRAP]
        if c == c:  # not NaN: wrap longitude to within 180 deg of c
            p1 = c + (p1 - c + 180.0) % 360.0 - 180.0

    # The affine map to (u, v).
    u = params[P_AFFINE] * p1 + params[P_AFFINE + 1] * p2 + params[P_AFFINE + 2]
    v = params[P_AFFINE + 3] * p1 + params[P_AFFINE + 4] * p2 + params[P_AFFINE + 5]

    # Keep the wrapped longitude to detect discontinuities before interpolation.
    return u, v, h, p1 if pole == 0.0 else ZERO


def table_to_grid(
    u: float,
    v: float,
    params: GridParams,
    lut_x: GridLut,
    lut_y: GridLut,
) -> tuple[float, float]:
    # The (u, v) of ecef_to_table to grid coordinates (x, y).
    if params[P_MODE] == MODE_AFFINE:
        return u, v

    # A point more than one cell outside the tables has no grid coordinates.
    # Closer points use the cell at the border. They come from a segment that
    # ends at the border, where round-off can put them a little outside.
    rows = lut_x.shape[0]
    cols = lut_x.shape[1]
    if not (u >= -1.0 and u <= cols and v >= -1.0 and v <= rows):
        return math.nan, math.nan

    # The table cell (i, j) that holds (u, v), and the position in it.
    j = max(min(int(u), cols - 2), 0)
    i = max(min(int(v), rows - 2), 0)
    fu = u - j
    fv = v - i

    # Bilinear interpolation: along u on the top and bottom rows, then along v.
    top = lut_x[i, j] * (1.0 - fu) + lut_x[i, j + 1] * fu
    bottom = lut_x[i + 1, j] * (1.0 - fu) + lut_x[i + 1, j + 1] * fu
    gx = top * (1.0 - fv) + bottom * fv
    top = lut_y[i, j] * (1.0 - fu) + lut_y[i, j + 1] * fu
    bottom = lut_y[i + 1, j] * (1.0 - fu) + lut_y[i + 1, j + 1] * fu
    gy = top * (1.0 - fv) + bottom * fv

    return gx, gy


def ecef_to_grid(
    x: float,
    y: float,
    z: float,
    params: GridParams,
    lut_x: GridLut,
    lut_y: GridLut,
) -> tuple[float, float, float]:
    # ECEF point to grid coordinates (x, y) and ellipsoidal height.
    u, v, h, _ = ecef_to_table(x, y, z, params)
    gx, gy = table_to_grid(u, v, params, lut_x, lut_y)

    return gx, gy, h


def cut_at_table(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    ta: float,
    tb: float,
    au: float,
    av: float,
    bu: float,
    bv: float,
    params: GridParams,
    lut_x: GridLut,
    lut_y: GridLut,
) -> tuple[float, float, float, float, float, float, float, float]:
    # The part of a segment of the ray (ox, oy, oz) + t (dx, dy, dz) that is inside
    # the lookup tables. The segment goes from ta to tb, where its table
    # coordinates are (au, av) and (bu, bv). Returns the ray parameter and the
    # grid coordinates (x, y, z) of the start, then the same for the end. The
    # coordinates are NaN when the segment misses the tables.

    # (u, v) is almost linear along the segment, so clip it to the table size.
    zero = np.float64(0.0)
    last_u = np.float64(lut_x.shape[1] - 1)
    last_v = np.float64(lut_x.shape[0] - 1)
    s0, s1 = clip_slab(au, bu - au, zero, last_u, zero, np.float64(1.0))
    s0, s1 = clip_slab(av, bv - av, zero, last_v, s0, s1)
    if s0 > s1:
        return ta, math.nan, math.nan, math.nan, tb, math.nan, math.nan, math.nan

    # Convert the points at the ends of this part exactly.
    tp = ta + s0 * (tb - ta)
    tq = ta + s1 * (tb - ta)
    px, py, pz = ecef_to_grid(ox + tp * dx, oy + tp * dy, oz + tp * dz, params, lut_x, lut_y)
    qx, qy, qz = ecef_to_grid(ox + tq * dx, oy + tq * dy, oz + tq * dz, params, lut_x, lut_y)

    return tp, px, py, pz, tq, qx, qy, qz


def ellipsoid_hits(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    a: float,
    b: float,
    k: float,
) -> tuple[float, float]:
    # The ray parameters (t_near, t_far) where the line (ox, oy, oz) + t (dx, dy, dz)
    # meets the ellipsoid with the semi-axes (a, a, b). NaN when it misses.
    # For k > 0, the ray bends down by k t^2 / 2a from the line.

    # Scale each axis so that the ellipsoid becomes the unit sphere. Then
    # |o + t d|^2 = 1 gives the quadratic qa t^2 + qb t + qc = 0. The bend
    # makes the left side smaller by k t^2 / a^2.
    ia = 1.0 / (a * a)
    ib = 1.0 / (b * b)
    qa = ((dx * dx + dy * dy) * ia + dz * dz * ib) * (1.0 - k)
    qb = 2.0 * ((ox * dx + oy * dy) * ia + oz * dz * ib)
    qc = (ox * ox + oy * oy) * ia + oz * oz * ib - 1.0
    disc = qb * qb - 4.0 * qa * qc
    if not disc >= 0.0:
        return math.nan, math.nan

    # This form of the quadratic formula prevents cancellation.
    # The roots are q / qa and qc / q.
    sq = math.sqrt(disc)
    q = -0.5 * (qb + sq) if qb >= 0.0 else -0.5 * (qb - sq)
    r1 = q / qa
    r2 = qc / q if q != 0.0 else r1
    if r1 > r2:
        r1, r2 = r2, r1

    return r1, r2


def clip_ray(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    params: GridParams,
    limits: RayLimits,
    bend: float,
    t_air: float,
    t_max: float,
) -> tuple[float, float, float]:
    # Clip to the elevation band, bounding sphere, and range limit.
    # The interval is empty unless t1 > t0. Return the endpoint before
    # sphere clipping as well. If it exceeds t1, the ray ends outside
    # the raster. From t_air onward, allow for any bend between zero
    # and the maximum curvature correction.

    # The band is the shell between two grown ellipsoids.
    a = params[P_A]
    b = params[P_B]
    h_min = limits[L_H_MIN]
    h_max = limits[L_H_MAX]
    bottom_in, bottom_out = ellipsoid_hits(ox, oy, oz, dx, dy, dz, a + h_min, b + h_min, ZERO)

    # The largest bend gives the first point and the last point in the top
    # ellipsoid. The factor covers the flattening of the earth.
    top_in, top_out = ellipsoid_hits(
        ox + t_air * dx, oy + t_air * dy, oz + t_air * dz, dx, dy, dz,
        a + h_max, b + h_max, 1.01 * bend * EARTH_RADIUS,
    )  # fmt: skip
    top_in = top_in + t_air
    top_out = top_out + t_air

    # Start where the ray enters the top ellipsoid, or at the camera when the
    # camera is already inside it.
    t0 = top_in if top_in > 0.0 else 0.0

    # End where the ray leaves the top ellipsoid, or earlier where it enters
    # the bottom ellipsoid in front of the camera. NaN (a miss) compares False.
    t1 = top_out
    if t_max < t1:
        t1 = t_max

    # A sightline can cross the bottom in a hole or outside the map and
    # later enter a valid cell underground. The sphere encloses only the
    # height band. Neither bound is safe below it.
    if limits[L_OCCLUSION] != 0.0:
        if bend > 0.0 or (bottom_in < t1 and bottom_out > t0):
            return t0, t1, t1
    elif bottom_in > 0.0 and bottom_in < t1:
        t1 = bottom_in

    if not t1 > t0:
        return t0, t1, t1

    # The sphere around the terrain. The camera position is relative to its center.
    r = limits[L_RADIUS]
    ox = ox - limits[L_CENTER]
    oy = oy - limits[L_CENTER + 1]
    oz = oz - limits[L_CENTER + 2]
    if bottom_in <= 0.0 and bottom_out >= 0.0:
        # A camera below the band can lie under the raster but outside
        # its bounding sphere. Include the camera so clipping preserves
        # the initial underground status.
        r = r + math.sqrt(ox * ox + oy * oy + oz * oz)

    # Clip the rest to the sphere. The sphere grows by the largest offset of the
    # bent ray from the straight one.
    r = r + 0.5 * bend * (t1 - t_air) * (t1 - t_air)
    near, far = ellipsoid_hits(ox, oy, oz, dx, dy, dz, r, r, ZERO)
    if not far > t0 or near >= t1:
        return t0, t0, t1
    t_band = t1
    if near > t0:
        t0 = near
    if far < t1:
        t1 = far

    return t0, t1, t_band


def turn_rate(
    x: float,
    y: float,
    z: float,
    dx: float,
    dy: float,
    dz: float,
    bend: float,
    params: GridParams,
) -> tuple[float, float, float, float]:
    # The change of the ray direction for each meter at the point (x, y, z). The ray
    # starts in the direction (dx, dy, dz). The last value is the part of this change
    # that points down. See pix2geo._refraction.
    q = x * x + y * y
    r2 = q + z * z

    # The height above the ellipsoid along the line to the earth center. The error is
    # less than 1 m, which has no effect on the density of the air.
    h = math.sqrt(r2) - params[P_B] / math.sqrt(1.0 - params[P_E2] * q / r2)
    rate = bend * math.exp(-h / AIR_SCALE) if h > 0.0 else bend

    # The up vector is the ellipsoid normal. Remove its part along the ray.
    zn = z * (1.0 + params[P_EP2])
    inv = 1.0 / math.sqrt(q + zn * zn)
    ux = x * inv
    uy = y * inv
    uz = zn * inv
    along = ux * dx + uy * dy + uz * dz

    wx = rate * (along * dx - ux)
    wy = rate * (along * dy - uy)
    wz = rate * (along * dz - uz)

    return wx, wy, wz, rate * (1.0 - along * along)


def bend_to(
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    ta: float,
    tb: float,
    bend: float,
    params: GridParams,
) -> tuple[float, float, float, float, float, float]:
    # How far the air bends the ray (ox, oy, oz) + t (dx, dy, dz) from ta to tb. Returns
    # the offset from the straight ray at tb, and the change of the direction.
    # This is the Runge-Kutta-Nystrom method of order 4, as in pix2geo._refraction.
    ex = ZERO
    ey = ZERO
    ez = ZERO
    gx = ZERO
    gy = ZERO
    gz = ZERO
    # Match the atmospheric path length buckets in bend_rays.
    steps = AIR_STEPS
    while steps < AIR_MAX_STEPS and tb - ta > steps * AIR_STEP_LENGTH:
        steps = steps * 2
    s = (tb - ta) / steps
    ax, ay, az, _ = turn_rate(ox + ta * dx, oy + ta * dy, oz + ta * dz, dx, dy, dz, bend, params)

    for n in range(steps):
        # The rate in the middle of the step, and at its end.
        t = ta + (n + 0.5) * s
        bx, by, bz, _ = turn_rate(
            ox + t * dx + ex + 0.5 * s * (gx + 0.25 * s * ax),
            oy + t * dy + ey + 0.5 * s * (gy + 0.25 * s * ay),
            oz + t * dz + ez + 0.5 * s * (gz + 0.25 * s * az),
            dx, dy, dz, bend, params,
        )  # fmt: skip
        t = ta + (n + 1) * s
        cx, cy, cz, _ = turn_rate(
            ox + t * dx + ex + s * (gx + 0.5 * s * bx),
            oy + t * dy + ey + s * (gy + 0.5 * s * by),
            oz + t * dz + ez + s * (gz + 0.5 * s * bz),
            dx, dy, dz, bend, params,
        )  # fmt: skip

        ex = ex + s * (gx + s / 6.0 * (ax + 2.0 * bx))
        ey = ey + s * (gy + s / 6.0 * (ay + 2.0 * by))
        ez = ez + s * (gz + s / 6.0 * (az + 2.0 * bz))
        gx = gx + s / 6.0 * (ax + 4.0 * bx + cx)
        gy = gy + s / 6.0 * (ay + 4.0 * by + cy)
        gz = gz + s / 6.0 * (az + 4.0 * bz + cz)
        ax = cx
        ay = cy
        az = cz

    return ex, ey, ez, gx, gy, gz


def trace_one(
    hgt: HeightGrid,
    pyr: PyramidData,
    offs: LevelOffsets,
    shp: LevelShapes,
    params: GridParams,
    lut_x: GridLut,
    lut_y: GridLut,
    limits: RayLimits,
    t_max: float,
    ox: float,
    oy: float,
    oz: float,
    dx: float,
    dy: float,
    dz: float,
    stack: NodeStack,
) -> tuple[float, int, float, float, float]:
    # Trace the ECEF ray (ox, oy, oz) + t (dx, dy, dz), t >= 0. Returns the ray
    # parameter of the first hit, the state of the ray, and the offset (x, y, z) of
    # the bent ray from the straight one there. A ray that stops below the
    # surface gives the parameter where it is first known to be below. A ray that
    # stays above the surface gives NaN.

    # The offset (ex, ey, ez) of the bent ray from the straight one, and its slope
    # (gx, gy, gz) for each meter. They stay zero for a straight ray.
    ex = ZERO
    ey = ZERO
    ez = ZERO
    gx = ZERO
    gy = ZERO
    gz = ZERO

    # A NaN or an infinity in the ray makes the sum not finite.
    if not math.isfinite(ox + oy + oz + dx + dy + dz):
        return math.nan, S_INVALID, ex, ey, ez

    # The air bends the ray from t_air on. For a camera in space, this is where the
    # ray enters the air. A ray that does not enter it is straight.
    bend = limits[L_BEND]
    t_air = ZERO
    if bend > 0.0:
        near, far = ellipsoid_hits(
            ox, oy, oz, dx, dy, dz, params[P_A] + AIR_TOP, params[P_B] + AIR_TOP, ZERO
        )
        if near > 0.0:
            t_air = near
        elif not far > 0.0:
            bend = ZERO

    # Clip the ray to the space of the terrain. Cut the rest into the fewest
    # equal segments that are each at most limits[L_SEGMENT] long.
    t_start, t_end, t_band = clip_ray(ox, oy, oz, dx, dy, dz, params, limits, bend, t_air, t_max)
    if not t_end > t_start:
        # The ray reaches the elevation band outside the raster.
        if t_end < t_band:
            return math.nan, S_OUTSIDE, ex, ey, ez
        # The range limit or the ray's altitude keeps it above the band.
        if t_end == t_max:
            return math.nan, S_MAX_RANGE, ex, ey, ez
        return math.nan, S_SKY, ex, ey, ez
    nseg = int((t_end - t_start) / limits[L_SEGMENT]) + 1

    # The raster size in cells, and the mean radius of the ellipsoid.
    rows = shp[0, 0]
    cols = shp[0, 1]
    radius = 0.5 * (params[P_A] + params[P_B])

    # Table and grid coordinates of the start of the first segment. Each segment
    # end is the start of the next segment, so each point converts only once.
    step = (t_end - t_start) / nseg
    ta = t_start
    if bend > 0.0 and ta > t_air:
        ex, ey, ez, gx, gy, gz = bend_to(ox, oy, oz, dx, dy, dz, t_air, ta, bend, params)
    x = ox + ta * dx + ex
    y = oy + ta * dy + ey
    z = oz + ta * dz + ez
    au, av, az, alon = ecef_to_table(x, y, z, params)
    ax, ay = table_to_grid(au, av, params, lut_x, lut_y)

    # The turn rate in the segment, and its part that points down.
    wx = ZERO
    wy = ZERO
    wz = ZERO
    sink = ZERO

    for k in range(nseg):
        if bend > 0.0:
            # Use the same Runge-Kutta-Nystrom weights as bend_to. Split
            # the velocity update around the chord slope (gx, gy, gz),
            # which also interpolates the offset at a hit. Finish the
            # previous step with the rate at this shared endpoint.
            rx, ry, rz, _ = turn_rate(x, y, z, dx, dy, dz, bend, params)
            if k > 0:
                gx = gx + step / 6.0 * (2.0 * wx + rx)
                gy = gy + step / 6.0 * (2.0 * wy + ry)
                gz = gz + step / 6.0 * (2.0 * wz + rz)
            wx, wy, wz, sink = turn_rate(
                x + 0.5 * step * (dx + gx + 0.25 * step * rx),
                y + 0.5 * step * (dy + gy + 0.25 * step * ry),
                z + 0.5 * step * (dz + gz + 0.25 * step * rz),
                dx, dy, dz, bend, params,
            )  # fmt: skip
            gx = gx + step / 6.0 * (rx + 2.0 * wx)
            gy = gy + step / 6.0 * (ry + 2.0 * wy)
            gz = gz + step / 6.0 * (rz + 2.0 * wz)
        ex = ex + step * gx
        ey = ey + step * gy
        ez = ez + step * gz

        # The last segment ends exactly at t_end, with no round-off.
        tb = t_end if k == nseg - 1 else t_start + (k + 1) * step
        x = ox + tb * dx + ex
        y = oy + tb * dy + ey
        z = oz + tb * dz + ez
        bu, bv, bz, blon = ecef_to_table(x, y, z, params)
        bx, by = table_to_grid(bu, bv, params, lut_x, lut_y)

        # A jump in wrapped longitude crosses the meridian opposite the
        # raster center. Walk to that edge, then resume at the other edge.
        # Unwrap in table space so rotated grids shift along both axes.
        parts = 1
        seam_t = ZERO
        seam_u = ZERO
        seam_v = ZERO
        seam_z = ZERO
        du = ZERO
        dv = ZERO
        if blon - alon > 180.0 or alon - blon > 180.0:
            parts = 2
            shift = np.float64(360.0) if blon < alon else np.float64(-360.0)
            edge = params[P_WRAP] + 0.5 * shift
            span = blon - alon + shift
            f = (edge - alon) / span if span != 0.0 else ZERO
            f = min(max(f, ZERO), np.float64(1.0))
            du = params[P_AFFINE] * shift
            dv = params[P_AFFINE + 3] * shift
            seam_t = ta + f * (tb - ta)
            seam_u = au + f * (bu - au + du)
            seam_v = av + f * (bv - av + dv)
            # Evaluate the bent ray at the split to preserve its height.
            s = seam_t - tb
            c = 0.5 * s * (seam_t - ta)
            _, _, seam_z, _ = ecef_to_table(
                x + s * (dx + gx) + c * wx,
                y + s * (dy + gy) + c * wy,
                z + s * (dz + gz) + c * wz,
                params,
            )

        for part in range(parts):
            tp, pu, pv, px, py, pz = ta, au, av, ax, ay, az
            tq, qu, qv, qx, qy, qz = tb, bu, bv, bx, by, bz
            if parts == 2:
                if part == 0:
                    tq, qu, qv, qz = seam_t, seam_u, seam_v, seam_z
                    qx, qy = table_to_grid(qu, qv, params, lut_x, lut_y)
                else:
                    tp, pu, pv, pz = seam_t, seam_u - du, seam_v - dv, seam_z
                    px, py = table_to_grid(pu, pv, params, lut_x, lut_y)
                if tp >= tq:
                    continue

            if not (math.isfinite(px + py) and math.isfinite(qx + qy)):
                # Clip only this continuous piece to the lookup tables.
                tp, px, py, pz, tq, qx, qy, qz = cut_at_table(
                    ox + ex - tb * gx, oy + ey - tb * gy, oz + ez - tb * gz,
                    dx + gx, dy + gy, dz + gz,
                    tp, tq, pu, pv, qu, qv, params, lut_x, lut_y,
                )  # fmt: skip

            # Reject segments outside the lookup table or entirely beyond
            # one raster edge. This keeps traversal indices within int32.
            finite = math.isfinite(px + py) and math.isfinite(qx + qy)
            overlaps = (
                (px >= 0.0 or qx >= 0.0) and (px <= cols or qx <= cols)
                and (py >= 0.0 or qy >= 0.0) and (py <= rows or qy <= rows)
            )  # fmt: skip
            if finite and overlaps:
                # The walk uses grid coordinates relative to the grid point next
                # to the segment start, in the number types of the walk.
                col0 = index(px)
                row0 = index(py)

                # The height of a straight line above a sphere of radius R is
                # almost a parabola. Its second derivative is the square of the
                # horizontal speed, divided by the distance from the center. The
                # air makes it smaller.
                length = tq - tp
                rise = qz - pz
                curve = 0.5 * (length * length - rise * rise) / (radius + pz)
                curve = curve - 0.5 * length * length * sink
                t, state = trace_segment(
                    hgt, pyr, offs, shp, row0, col0,
                    real(px - col0), real(py - row0), real(pz),
                    real(qx - col0), real(qy - row0), real(qz),
                    real(curve), stack,
                )  # fmt: skip

                # Convert the segment fraction to the ray parameter. Only the
                # first segment can start underground at the camera. A later
                # segment that starts below terrain has just left a hole.
                if state != S_CONTINUE:
                    if state == S_UNDERGROUND and (k > 0 or part > 0):
                        state = S_HOLE
                    t_stop = tp + t * (tq - tp)
                    s = t_stop - tb
                    c = 0.5 * s * (t_stop - ta)
                    return (
                        t_stop, state,
                        ex + s * gx + c * wx, ey + s * gy + c * wy, ez + s * gz + c * wz,
                    )  # fmt: skip

        ta = tb
        au = bu
        alon = blon
        av = bv
        ax = bx
        ay = by
        az = bz

    # Classify the miss from the endpoint. Leaving the sphere implies
    # leaving the raster. NaN coordinates also fail the bounds check.
    if t_end < t_band or not (ax >= 0.0 and ax <= cols and ay >= 0.0 and ay <= rows):
        return math.nan, S_OUTSIDE, ex, ey, ez
    if t_end == t_max:
        return math.nan, S_MAX_RANGE, ex, ey, ez
    if az > 0.5 * (limits[L_H_MIN] + limits[L_H_MAX]):
        return math.nan, S_SKY, ex, ey, ez

    # The ray left the band at the bottom, below the lowest terrain. A cell
    # with data would stop it, so it went down through a hole.
    return math.nan, S_HOLE, ex, ey, ez


def trace_ray(
    hgt: HeightGrid,
    pyr: PyramidData,
    offs: LevelOffsets,
    shp: LevelShapes,
    params: GridParams,
    lut_x: GridLut,
    lut_y: GridLut,
    limits: RayLimits,
    orig: FloatArray,
    dirs: FloatArray,
    r: int | np.int64,
    stack: NodeStack,
    out: FloatArray,
) -> None:
    # Trace ray r of the batch, and write its column of the output: the ray
    # parameter where it stops, the latitude, longitude (degrees) and height
    # of a hit (else NaN), and the state.

    # orig has one row for each ray, or one row for all the rays.
    i = min(r, orig.shape[0] - 1)
    ox = orig[i, 0]
    oy = orig[i, 1]
    oz = orig[i, 2]
    dx = dirs[r, 0]
    dy = dirs[r, 1]
    dz = dirs[r, 2]
    t_max = limits[L_T_MAX]
    if limits[L_OCCLUSION] != 0.0:
        t_max = limits[N_LIMITS + r]
    t, state, ex, ey, ez = trace_one(
        hgt, pyr, offs, shp, params, lut_x, lut_y, limits, t_max, ox, oy, oz, dx, dy, dz, stack
    )

    # The geodetic coordinates of the hit point.
    lat = math.nan
    lon = math.nan
    h = math.nan
    if state == S_HIT:
        lat, lon, h = ecef_to_geodetic(
            ox + t * dx + ex, oy + t * dy + ey, oz + t * dz + ez,
            params[P_A], params[P_B], params[P_E2], params[P_EP2],
        )  # fmt: skip
        lat = math.degrees(lat)
        lon = math.degrees(lon)

    out[O_T, r] = t
    out[O_LAT, r] = lat
    out[O_LON, r] = lon
    out[O_H, r] = h
    out[O_STATUS, r] = state


def trace_rays(
    hgt: HeightGrid,
    pyr: PyramidData,
    offs: LevelOffsets,
    shp: LevelShapes,
    params: GridParams,
    lut_x: GridLut,
    lut_y: GridLut,
    limits: RayLimits,
    orig: FloatArray,
    dirs: FloatArray,
    out: FloatArray,
) -> None:
    # Ray r is orig[r] + t * dirs[r] for t >= 0. Its output goes to out[:, r].
    n = dirs.shape[0]
    size = 4 * shp.shape[0] + 4  # stack_size(num_levels)

    # Give each ray a private stack. Cast Numba's unsigned prange index
    # to int64 before mixing it with signed indices to avoid float64 promotion.
    for r in prange(n):
        stack = np.empty((size, 3), np.int64)
        ray = np.int64(r)
        trace_ray(hgt, pyr, offs, shp, params, lut_x, lut_y, limits, orig, dirs, ray, stack, out)


# ---- Backend copies ---------------------------------------------------------


def build_kernels(
    jit: Decorator,
    jit_parallel: Decorator,
    prange: Callable[[int], Iterable[int]],
    math: KernelMath = math,
    real: Callable[[Any], float] = float,
    index: Callable[[Any], int] = int,
) -> Kernels:
    """Make a copy of the kernel functions with the given decorators and parallel range.

    ``jit`` compiles the per-ray functions. ``jit_parallel`` compiles
    ``trace_rays``, whose ray loop uses ``prange``. ``math`` gives the math
    functions.

    ``real`` and ``index`` are the float and integer types of the quadtree
    walk (``trace_segment`` and ``bilinear_hit``). GPU backends use different
    types due to speed constraints.
    """
    names = {**globals(), "math": math, "prange": prange, "real": real, "index": index}
    for name in Kernels._fields:
        func = FunctionType(globals()[name].__code__, names, name)
        if name == "trace_rays":
            names[name] = jit_parallel(func)
        else:
            names[name] = jit(func)

    # Function names must match the field names in Kernels
    return Kernels(*(names[name] for name in Kernels._fields))
