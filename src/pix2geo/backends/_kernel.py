"""Find the first terrain crossing along each ECEF ray.

All backends share these functions. :func:`build_kernels` binds them to
plain Python, Numba on the CPU, or Numba CUDA MLIR on the GPU. Fixed-size
tuples group points and vectors without allocating arrays in the ray loop.

Algorithm
---------
1. **Clip the ray.** Restrict the search to the terrain's elevation band
   and bounding sphere. Divide the remaining path into equal segments
   (see :func:`~pix2geo._kernel_data.make_ray_limits`).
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

See :mod:`pix2geo._kernel_data` for the kernel inputs and output rows.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from types import FunctionType
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol, TypeVar

import numpy as np

from .._geodesy import WGS84_A, WGS84_B, WGS84_E2, WGS84_EP2
from .._kernel_data import (
    GridMapping,
    GridParams,
    RayLimits,
    RayOutput,
    Surface,
    TerrainData,
)
from .._refraction import (
    AIR_MAX_STEPS,
    AIR_SCALE,
    AIR_STEP_LENGTH,
    AIR_STEPS,
    AIR_TOP,
    EARTH_RADIUS,
)
from .._typing import FloatArray, GridLut, NodeStack
from ..status import RayStatus

if TYPE_CHECKING:
    from ..terrain import Terrain

_F = TypeVar("_F", bound=Callable[..., Any])


class Decorator(Protocol):
    """A function decorator that keeps the signature, such as ``numba.njit(...)``."""

    def __call__(self, func: _F, /) -> _F: ...


Vec2 = tuple[float, float]
Vec3 = tuple[float, float, float]
TraceRaysKernel = Callable[
    [Surface, GridParams, GridLut, GridLut, RayLimits, FloatArray, FloatArray, RayOutput], None
]


class Kernels(NamedTuple):
    """The kernel functions that :func:`build_kernels` makes."""

    add: Callable[[Vec3, Vec3], Vec3]
    subtract: Callable[[Vec3, Vec3], Vec3]
    add_scaled: Callable[[Vec3, float, Vec3], Vec3]
    dot: Callable[[Vec3, Vec3], float]
    bilinear_hit: Callable[..., float]
    clip_slab: Callable[..., tuple[float, float]]
    trace_segment: Callable[..., tuple[float, int]]
    ecef_to_geodetic: Callable[..., Vec3]
    ecef_to_table: Callable[..., tuple[Vec2, float, float]]
    table_to_grid: Callable[..., Vec3]
    ecef_to_grid: Callable[..., Vec3]
    cut_at_table: Callable[..., tuple[float, Vec3, float, Vec3]]
    ellipsoid_hits: Callable[..., tuple[float, float]]
    clip_ray: Callable[..., tuple[float, float, float]]
    turn_rate: Callable[..., tuple[Vec3, float]]
    bend_to: Callable[..., tuple[Vec3, Vec3]]
    bend_step: Callable[..., tuple[Vec3, Vec3, float]]
    split_at_wrap: Callable[..., tuple[float, Vec2, Vec2]]
    trace_piece: Callable[..., tuple[float, int]]
    trace_one: Callable[..., tuple[float, int, Vec3]]
    write_ray: Callable[..., None]
    trace_ray: Callable[..., None]
    trace_rays: TraceRaysKernel


ZERO_VECTOR = (0.0, 0.0, 0.0)

# Keep state codes as plain integers in compiled functions.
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
) -> RayOutput:
    """Run a CPU kernel for one batch of rays."""
    arrays = TerrainData.from_terrain(terrain)
    out = RayOutput.empty(len(dirs))
    # CPU Numba's prange wrapper accepts only flat tuples as inputs.
    mapping = arrays.mapping
    trace_rays(
        arrays.surface, mapping.params, mapping.lut_x, mapping.lut_y, limits, orig, dirs, out
    )
    return out


# ---- Kernel functions -------------------------------------------------------


# The kernel functions use these aliases. build_kernels makes copies of the
# functions using different values for the alias depending on the backend.
prange = range
real = float
index = int


def add(a: Vec3, b: Vec3) -> Vec3:
    return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def subtract(a: Vec3, b: Vec3) -> Vec3:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def add_scaled(a: Vec3, scale: float, b: Vec3) -> Vec3:
    """Return a + scale * b, for example a point along a ray."""
    return a[0] + scale * b[0], a[1] + scale * b[1], a[2] + scale * b[2]


def dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def bilinear_hit(
    posts: tuple[float, float, float, float],
    start: Vec3,
    delta: Vec3,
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
    h00, h10, h01, h11 = posts
    u0, v0, z0 = start
    dx, dy, dz = delta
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
    # Keep the GPU walk in float32. Ordinary float literals promote it to float64.
    one = real(1.0)
    qb = dz - curve * (one - real(2.0) * ta) - b * dx - c * dy - d * (ua * dy + va * dx)
    fa = z0 - h00 + ta * (dz - curve * (one - ta)) - b * ua - c * va - d * ua * va

    if fa <= 0.0:
        # The segment is on or below the patch at ta. Only round-off can put a
        # segment that comes from a neighbor cell with data a little below.
        top = max(max(h00, h10), max(h01, h11))
        bottom = min(min(h00, h10), min(h01, h11))
        if fa < -(real(SURFACE_TOL) + real(SURFACE_TOL_RELIEF) * (top - bottom)):
            return real(BELOW)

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
        disc = qb * qb - real(4.0) * qa * fa
        if disc >= 0.0:
            sq = math.sqrt(disc)
            s = real(-0.5) * (qb + sq) / qa if qb >= 0.0 else fa / (real(-0.5) * (qb - sq))
            if s >= 0.0 and s <= length:
                return ta + s

    # Round-off can hide a root at tb, so test the end point too.
    if fa > 0.0 and (qa * length + qb) * length + fa <= 0.0:
        return tb

    return real(NO_HIT)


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
        return ta + real(1.0), ta

    return ta, tb


def trace_segment(
    surface: Surface,
    row0: int,
    col0: int,
    start: Vec3,
    end: Vec3,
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
    heights = surface.heights
    shapes = surface.shapes
    x0, y0, z0 = start
    x1, y1, _ = end
    delta = subtract(end, start)
    dx, dy, dz = delta

    # Level 0 has one node for each cell. Edge node footprints clip to this size.
    rows = shapes[0, 0]
    cols = shapes[0, 1]

    # Row and column offset of the child that the segment enters first.
    near_i = index(0 if dy >= 0.0 else 1)
    near_j = index(0 if dx >= 0.0 else 1)

    # The cells that the segment can touch: the rows i0 to i1 and the columns j0
    # to j1. A segment end on the border of two cells touches both.
    i0 = min(max(index(math.ceil(min(y0, y1))) - 1 + row0, 0), rows - 1)
    i1 = min(max(index(math.floor(max(y0, y1))) + row0, 0), rows - 1)
    j0 = min(max(index(math.ceil(min(x0, x1))) - 1 + col0, 0), cols - 1)
    j1 = min(max(index(math.floor(max(x0, x1))) + col0, 0), cols - 1)

    # Along a shared edge the two sides overlap in t. A hole on one
    # side can expose an earlier crossing on the side visited second.
    shared_edge = (dx == 0.0 and j0 != j1) or (dy == 0.0 and i0 != i1)
    zero = real(0.0)
    one = real(1.0)
    best_t = one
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
    sp = index(0)
    for n in range(4):
        if (n >= 2 or i0 != i1) and (n % 2 == 1 or j0 != j1):
            stack[sp, 0] = level
            stack[sp, 1] = i0 if (n >= 2) == (near_i == 0) else i1
            stack[sp, 2] = j0 if (n % 2 == 1) == (near_j == 0) else j1
            sp = index(sp + 1)

    while sp > 0:
        # Pop the next node: level k, row i, column j.
        sp = index(sp - 1)
        k = stack[sp, 0]
        i = stack[sp, 1]
        j = stack[sp, 2]

        # The footprint of the node: 2^k x 2^k cells, relative to the origin.
        # Subtract in integer space before converting to the traversal precision.
        xlo = real(index((j << k) - col0))
        xhi = real(index(min((j + 1) << k, cols) - col0))
        ylo = real(index((i << k) - row0))
        yhi = real(index(min((i + 1) << k, rows) - row0))

        # Clip the segment to the footprint. Skip the node if the segment misses it.
        ta, tb = clip_slab(x0, dx, xlo, xhi, zero, best_t)
        ta, tb = clip_slab(y0, dy, ylo, yhi, ta, tb)
        if ta > tb:
            continue

        # The height at both ends. Between them, the parabola is at most
        # curve (tb - ta)^2 / 4 below the straight line. zmin is this lower limit.
        za = z0 + ta * (dz - curve * (one - ta))
        zb = z0 + tb * (dz - curve * (one - tb))
        zmin = (za if za < zb else zb) - real(0.25) * curve * (tb - ta) * (tb - ta)

        # A leaf is one cell. Its four corner posts give its highest terrain.
        if k == 0:
            h00 = real(heights[i, j])
            h10 = real(heights[i, j + 1])
            h01 = real(heights[i + 1, j])
            h11 = real(heights[i + 1, j + 1])

            # Skip a hole, which has a NaN post, and a cell below the segment.
            if not math.isfinite(h00 + h10 + h01 + h11):
                continue
            if zmin > max(max(h00, h10), max(h01, h11)):
                continue

            # Do the exact test on the bilinear patch. The footprint corner
            # (xlo, ylo) is the cell corner.
            cell_start = (x0 - xlo, y0 - ylo, z0)
            t = bilinear_hit((h00, h10, h01, h11), cell_start, delta, curve, ta, tb)
            if t == NO_HIT:
                continue
            state = S_HIT
            if t == BELOW:
                # The parameter tr where the segment comes into the raster.
                # The steps are the same as for a node, so tr is exactly ta
                # when this cell is the first one on the segment.
                tr, _ = clip_slab(x0, dx, real(0 - col0), real(cols - col0), zero, one)
                tr, _ = clip_slab(y0, dy, real(0 - row0), real(rows - row0), tr, one)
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
        node = surface.offsets[k] + i * shapes[k, 1] + j
        if zmin > surface.pyramid[node]:
            continue

        # Push the children far-to-near, so the near child pops first. n = 3
        # is the near child and n = 0 is the far child. Only a segment
        # along a shared edge can traverse both of the other two.
        child_rows = shapes[k - 1, 0]
        child_cols = shapes[k - 1, 1]
        for n in range(4):
            ci = index(2 * i + (near_i if n >= 2 else 1 - near_i))
            cj = index(2 * j + (near_j if n % 2 == 1 else 1 - near_j))
            if ci < child_rows and cj < child_cols:
                stack[sp, 0] = k - 1
                stack[sp, 1] = ci
                stack[sp, 2] = cj
                sp = index(sp + 1)

    if best_state != S_CONTINUE:
        return best_t, best_state
    return real(0.0), S_CONTINUE


def ecef_to_geodetic(point: Vec3) -> Vec3:
    # Bowring's method with two iterations. Returns the latitude and the
    # longitude in radians and the height in meters. The ellipsoid has the
    # semi-axes a and b, and the first and second eccentricity squared e2
    # and ep2. Each angle comes from its tangent, as a sine and cosine pair.
    # Only the final angles need atan2, so the method uses no sin or cos.
    # Those are slow in float64 on GPUs.

    x, y, z = point
    a, b = WGS84_A, WGS84_B
    e2, ep2 = WGS84_E2, WGS84_EP2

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


def ecef_to_table(point: Vec3, params: GridParams) -> tuple[Vec2, float, float]:
    # ECEF point to the fractional indices (u, v) of the lookup tables and the
    # ellipsoidal height. In affine mode, (u, v) are the grid coordinates. They
    # are exact for each point, also far outside the raster and the tables.

    lat, lon, h = ecef_to_geodetic(point)

    pole = params.pole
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
        c = params.wrap_center
        if c == c:  # not NaN: wrap longitude to within 180 deg of c
            p1 = c + (p1 - c + 180.0) % 360.0 - 180.0

    # The affine map to (u, v).
    u = params.a * p1 + params.b * p2 + params.c
    v = params.d * p1 + params.e * p2 + params.f

    # Keep the wrapped longitude to detect discontinuities before interpolation.
    return (u, v), h, p1 if pole == 0.0 else 0.0


def table_to_grid(uv: Vec2, height: float, mapping: GridMapping) -> Vec3:
    # Preserve height when converting a point from table to grid coordinates.
    u, v = uv
    if not mapping.params.use_lut:
        return u, v, height

    # A point more than one cell outside the tables has no grid coordinates.
    # Closer points use the cell at the border. They come from a segment that
    # ends at the border, where round-off can put them a little outside.
    lut_x, lut_y = mapping.lut_x, mapping.lut_y
    rows = lut_x.shape[0]
    cols = lut_x.shape[1]
    if not (u >= -1.0 and u <= cols and v >= -1.0 and v <= rows):
        return math.nan, math.nan, height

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

    return gx, gy, height


def ecef_to_grid(point: Vec3, mapping: GridMapping) -> Vec3:
    uv, height, _ = ecef_to_table(point, mapping.params)
    return table_to_grid(uv, height, mapping)


def cut_at_table(
    origin: Vec3,
    direction: Vec3,
    ta: float,
    tb: float,
    start: Vec2,
    end: Vec2,
    mapping: GridMapping,
) -> tuple[float, Vec3, float, Vec3]:
    # Clip the ECEF chord to the lookup tables, returning a distance and
    # grid position for each endpoint. NaN positions indicate a miss.
    au, av = start
    bu, bv = end
    # (u, v) is almost linear along the segment, so clip it to the table size.
    last_u = float(mapping.lut_x.shape[1] - 1)
    last_v = float(mapping.lut_x.shape[0] - 1)
    s0, s1 = clip_slab(au, bu - au, 0.0, last_u, 0.0, 1.0)
    s0, s1 = clip_slab(av, bv - av, 0.0, last_v, s0, s1)
    if s0 > s1:
        missing = (math.nan, math.nan, math.nan)
        return ta, missing, tb, missing

    # Convert the points at the ends of this part exactly.
    tp = ta + s0 * (tb - ta)
    tq = ta + s1 * (tb - ta)
    p = ecef_to_grid(add_scaled(origin, tp, direction), mapping)
    q = ecef_to_grid(add_scaled(origin, tq, direction), mapping)
    return tp, p, tq, q


def ellipsoid_hits(
    origin: Vec3,
    direction: Vec3,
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
    ox, oy, oz = origin
    dx, dy, dz = direction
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
    origin: Vec3,
    direction: Vec3,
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
    a, b = WGS84_A, WGS84_B
    h_min = limits.h_min
    h_max = limits.h_max
    bottom_in, bottom_out = ellipsoid_hits(origin, direction, a + h_min, b + h_min, 0.0)

    # The largest bend gives the first point and the last point in the top
    # ellipsoid. The factor covers the flattening of the earth.
    top_in, top_out = ellipsoid_hits(
        add_scaled(origin, t_air, direction), direction,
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
    if limits.occlusion_distances.shape[0] > 0:
        if bend > 0.0 or (bottom_in < t1 and bottom_out > t0):
            return t0, t1, t1
    elif bottom_in > 0.0 and bottom_in < t1:
        t1 = bottom_in

    if not t1 > t0:
        return t0, t1, t1

    # The sphere around the terrain. The camera position is relative to its center.
    r = limits.radius
    center = (limits.center_x, limits.center_y, limits.center_z)
    relative = subtract(origin, center)
    if bottom_in <= 0.0 and bottom_out >= 0.0:
        # A camera below the band can lie under the raster but outside
        # its bounding sphere. Include the camera so clipping preserves
        # the initial underground status.
        r = r + math.sqrt(dot(relative, relative))

    # Clip the rest to the sphere. The sphere grows by the largest offset of the
    # bent ray from the straight one.
    r = r + 0.5 * bend * (t1 - t_air) * (t1 - t_air)
    near, far = ellipsoid_hits(relative, direction, r, r, 0.0)
    if not far > t0 or near >= t1:
        return t0, t0, t1
    t_band = t1
    if near > t0:
        t0 = near
    if far < t1:
        t1 = far

    return t0, t1, t_band


def turn_rate(position: Vec3, direction: Vec3, bend: float) -> tuple[Vec3, float]:
    x, y, z = position
    # Change in direction per meter and its downward component.
    # See pix2geo._refraction.
    q = x * x + y * y
    r2 = q + z * z

    # The height above the ellipsoid along the line to the earth center. The error is
    # less than 1 m, which has no effect on the density of the air.
    h = math.sqrt(r2) - WGS84_B / math.sqrt(1.0 - WGS84_E2 * q / r2)
    rate = bend * math.exp(-h / AIR_SCALE) if h > 0.0 else bend

    # The up vector is the ellipsoid normal. Remove its part along the ray.
    zn = z * (1.0 + WGS84_EP2)
    inv = 1.0 / math.sqrt(q + zn * zn)
    up = (x * inv, y * inv, zn * inv)
    along = dot(up, direction)
    normal = add_scaled(up, -along, direction)
    return (-rate * normal[0], -rate * normal[1], -rate * normal[2]), rate * (1.0 - along * along)


def bend_to(
    origin: Vec3,
    direction: Vec3,
    ta: float,
    tb: float,
    bend: float,
) -> tuple[Vec3, Vec3]:
    # Integrate from atmospheric entry to the first terrain segment with
    # the fourth-order Runge-Kutta-Nystrom method used in _refraction.
    offset = ZERO_VECTOR
    slope = ZERO_VECTOR
    steps = AIR_STEPS
    while steps < AIR_MAX_STEPS and tb - ta > steps * AIR_STEP_LENGTH:
        steps *= 2
    step = (tb - ta) / steps
    start_rate, _ = turn_rate(add_scaled(origin, ta, direction), direction, bend)

    for n in range(steps):
        t = ta + (n + 0.5) * step
        base = add(add_scaled(origin, t, direction), offset)
        mid = add_scaled(base, 0.5 * step, add_scaled(slope, 0.25 * step, start_rate))
        mid_rate, _ = turn_rate(mid, direction, bend)

        t = ta + (n + 1) * step
        base = add(add_scaled(origin, t, direction), offset)
        end = add_scaled(base, step, add_scaled(slope, 0.5 * step, mid_rate))
        end_rate, _ = turn_rate(end, direction, bend)

        chord = add_scaled(slope, step / 6.0, add_scaled(start_rate, 2.0, mid_rate))
        offset = add_scaled(offset, step, chord)
        weighted = add(add_scaled(start_rate, 4.0, mid_rate), end_rate)
        slope = add_scaled(slope, step / 6.0, weighted)
        start_rate = end_rate

    return offset, slope


def bend_step(
    position: Vec3,
    direction: Vec3,
    slope: Vec3,
    last_rate: Vec3,
    step: float,
    first: bool,
    bend: float,
) -> tuple[Vec3, Vec3, float]:
    # Split the velocity update around the chord slope. This lets us
    # interpolate a hit before we know the rate at the next endpoint.
    # Finish the previous step with the rate at the shared endpoint.
    start_rate, _ = turn_rate(position, direction, bend)
    if not first:
        slope = add_scaled(slope, step / 6.0, add_scaled(start_rate, 2.0, last_rate))

    velocity = add(direction, slope)
    midpoint = add_scaled(position, 0.5 * step, add_scaled(velocity, 0.25 * step, start_rate))
    mid_rate, sink = turn_rate(midpoint, direction, bend)
    chord = add_scaled(slope, step / 6.0, add_scaled(start_rate, 2.0, mid_rate))
    return chord, mid_rate, sink


def split_at_wrap(
    ta: float, start: Vec2, alon: float, tb: float, end: Vec2, blon: float, params: GridParams
) -> tuple[float, Vec2, Vec2]:
    # Subtract the shift from the seam point for the start of the second
    # piece. Rotated rasters can shift along both axes.
    shift = 360.0 if blon < alon else -360.0
    edge = params.wrap_center + 0.5 * shift
    span = blon - alon + shift
    f = (edge - alon) / span if span != 0.0 else 0.0
    f = min(max(f, 0.0), 1.0)
    du = params.a * shift
    dv = params.d * shift
    u = start[0] + f * (end[0] - start[0] + du)
    v = start[1] + f * (end[1] - start[1] + dv)
    return ta + f * (tb - ta), (u, v), (u - du, v - dv)


def trace_piece(
    surface: Surface,
    tp: float,
    p: Vec3,
    tq: float,
    q: Vec3,
    radius: float,
    sink: float,
    stack: NodeStack,
) -> tuple[float, int]:
    # Trace a continuous piece after clipping to the lookup tables.
    # Convert the local fraction back to the original ray parameter.
    # Reject pieces outside the tables or entirely beyond one raster
    # edge before converting traversal indices to int32 on the GPU.
    px, py, pz = p
    qx, qy, qz = q
    shapes = surface.shapes
    rows = shapes[0, 0]
    cols = shapes[0, 1]
    if not (
        math.isfinite(px + py) and math.isfinite(qx + qy)
        and (px >= 0.0 or qx >= 0.0) and (px <= cols or qx <= cols)
        and (py >= 0.0 or qy >= 0.0) and (py <= rows or qy <= rows)
    ):  # fmt: skip
        return 0.0, S_CONTINUE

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
    start = (real(px - col0), real(py - row0), real(pz))
    end = (real(qx - col0), real(qy - row0), real(qz))
    t, state = trace_segment(surface, row0, col0, start, end, real(curve), stack)

    if state == S_CONTINUE:
        return 0.0, S_CONTINUE
    return tp + t * length, state


def trace_one(
    surface: Surface,
    mapping: GridMapping,
    limits: RayLimits,
    t_max: float,
    origin: Vec3,
    direction: Vec3,
    stack: NodeStack,
) -> tuple[float, int, Vec3]:
    # Return the first stop distance, the state and the offset of the bent
    # ray from the straight one. A miss has no distance or offset.
    params = mapping.params
    if not math.isfinite(
        origin[0] + origin[1] + origin[2] + direction[0] + direction[1] + direction[2]
    ):
        return math.nan, S_INVALID, ZERO_VECTOR

    # A camera in space can have a straight path before entering the air.
    bend = limits.bend
    t_air = 0.0
    if bend > 0.0:
        near, far = ellipsoid_hits(origin, direction, WGS84_A + AIR_TOP, WGS84_B + AIR_TOP, 0.0)
        if near > 0.0:
            t_air = near
        elif not far > 0.0:
            bend = 0.0

    t_start, t_end, t_band = clip_ray(origin, direction, limits, bend, t_air, t_max)
    if not t_end > t_start:
        if t_end < t_band:
            return math.nan, S_OUTSIDE, ZERO_VECTOR
        if t_end == t_max:
            return math.nan, S_MAX_RANGE, ZERO_VECTOR
        return math.nan, S_SKY, ZERO_VECTOR

    # Split the search interval into equal segments. Each endpoint becomes
    # the next start, so it only needs one conversion to grid coordinates.
    nseg = int((t_end - t_start) / limits.max_segment_length) + 1
    radius = 0.5 * (WGS84_A + WGS84_B)
    step = (t_end - t_start) / nseg
    ta = t_start
    offset = ZERO_VECTOR
    slope = ZERO_VECTOR
    if bend > 0.0 and ta > t_air:
        offset, slope = bend_to(origin, direction, t_air, ta, bend)
    position = add(add_scaled(origin, ta, direction), offset)
    uv_a, height_a, lon_a = ecef_to_table(position, params)
    a = table_to_grid(uv_a, height_a, mapping)

    mid_rate = ZERO_VECTOR
    sink = 0.0
    for k in range(nseg):
        if bend > 0.0:
            slope, mid_rate, sink = bend_step(
                position, direction, slope, mid_rate, step, k == 0, bend
            )
            offset = add_scaled(offset, step, slope)

        # The last segment ends exactly at t_end, with no round-off.
        tb = t_end if k == nseg - 1 else t_start + (k + 1) * step
        position = add(add_scaled(origin, tb, direction), offset)
        uv_b, height_b, lon_b = ecef_to_table(position, params)
        b = table_to_grid(uv_b, height_b, mapping)

        # A jump in wrapped longitude crosses the meridian opposite the
        # raster center. Walk to that edge, then resume at the other edge.
        parts = 1
        seam_t = seam_height = 0.0
        before = after = (0.0, 0.0)
        if abs(lon_b - lon_a) > 180.0:
            parts = 2
            seam_t, before, after = split_at_wrap(ta, uv_a, lon_a, tb, uv_b, lon_b, params)
            s = seam_t - tb
            c = 0.5 * s * (seam_t - ta)
            seam = add_scaled(position, s, add(direction, slope))
            _, seam_height, _ = ecef_to_table(add_scaled(seam, c, mid_rate), params)

        for part in range(parts):
            tp, uv_p, p = ta, uv_a, a
            tq, uv_q, q = tb, uv_b, b
            if parts == 2:
                if part == 0:
                    tq, uv_q = seam_t, before
                    q = table_to_grid(before, seam_height, mapping)
                else:
                    tp, uv_p = seam_t, after
                    p = table_to_grid(after, seam_height, mapping)
                if tp >= tq:
                    continue

            if not (math.isfinite(p[0] + p[1]) and math.isfinite(q[0] + q[1])):
                # Only a piece with an unmapped endpoint needs the ECEF chord.
                chord_origin = add_scaled(add(origin, offset), -tb, slope)
                tp, p, tq, q = cut_at_table(
                    chord_origin, add(direction, slope), tp, tq, uv_p, uv_q, mapping
                )

            t_stop, state = trace_piece(surface, tp, p, tq, q, radius, sink, stack)
            if state != S_CONTINUE:
                # Only the first piece can start underground at the camera.
                if state == S_UNDERGROUND and (k > 0 or part > 0):
                    state = S_HOLE
                s = t_stop - tb
                c = 0.5 * s * (t_stop - ta)
                return t_stop, state, add_scaled(add_scaled(offset, s, slope), c, mid_rate)

        ta, uv_a, lon_a, a = tb, uv_b, lon_b, b

    # Leaving the sphere implies leaving the raster. NaN coordinates also
    # fail the bounds check.
    shapes = surface.shapes
    rows, cols = shapes[0, 0], shapes[0, 1]
    if t_end < t_band or not (0.0 <= a[0] <= cols and 0.0 <= a[1] <= rows):
        return math.nan, S_OUTSIDE, ZERO_VECTOR
    if t_end == t_max:
        return math.nan, S_MAX_RANGE, ZERO_VECTOR
    if a[2] > 0.5 * (limits.h_min + limits.h_max):
        return math.nan, S_SKY, ZERO_VECTOR

    # The ray left the band below the lowest terrain without hitting a cell.
    return math.nan, S_HOLE, ZERO_VECTOR


def write_ray(out: RayOutput, r: int | np.int64, t: float, point: Vec3, state: int) -> None:
    # Keep the writes together in a separate function. CPU Numba can discard
    # stores through tuple fields when they appear directly inside prange.
    lat, lon, height = point
    out.t[r] = t
    out.lat[r] = lat
    out.lon[r] = lon
    out.height[r] = height
    out.status[r] = state


def trace_ray(
    surface: Surface,
    mapping: GridMapping,
    limits: RayLimits,
    orig: FloatArray,
    dirs: FloatArray,
    r: int | np.int64,
    stack: NodeStack,
    out: RayOutput,
) -> None:
    # orig has either a common origin or one origin per ray.
    i = min(r, orig.shape[0] - 1)
    origin = (orig[i, 0], orig[i, 1], orig[i, 2])
    direction = (dirs[r, 0], dirs[r, 1], dirs[r, 2])
    t_max = limits.max_range
    if limits.occlusion_distances.shape[0] > 0:
        t_max = limits.occlusion_distances[r]
    t, state, offset = trace_one(surface, mapping, limits, t_max, origin, direction, stack)

    lat, lon, height = math.nan, math.nan, math.nan
    if state == S_HIT:
        point = add(add_scaled(origin, t, direction), offset)
        lat, lon, height = ecef_to_geodetic(point)
        lat = math.degrees(lat)
        lon = math.degrees(lon)

    write_ray(out, r, t, (lat, lon, height), state)


def trace_rays(
    surface: Surface,
    params: GridParams,
    lut_x: GridLut,
    lut_y: GridLut,
    limits: RayLimits,
    orig: FloatArray,
    dirs: FloatArray,
    out: RayOutput,
) -> None:
    # Give each CPU ray a private stack. Cast Numba's unsigned prange index
    # to int64 before mixing it with signed indices to avoid float64 promotion.
    size = 4 * surface.shapes.shape[0] + 4  # stack_size(num_levels)
    for r in prange(dirs.shape[0]):
        mapping = GridMapping(params, lut_x, lut_y)
        stack = np.empty((size, 3), np.int64)
        trace_ray(surface, mapping, limits, orig, dirs, np.int64(r), stack, out)


# ---- Backend copies ---------------------------------------------------------


def _identity(func: _F) -> _F:
    return func


def build_kernels(
    jit: Decorator = _identity,
    jit_parallel: Decorator = _identity,
    prange: Callable[[int], Iterable[int]] = range,
    *,
    real: Callable[[Any], float | np.float32] = float,
    index: Callable[[Any], int | np.int32] = int,
) -> Kernels:
    """Bind each function to the backend's decorators and traversal types.

    The CPU batch loop uses ``jit_parallel`` and ``prange``. CUDA supplies
    its own entry point and compiles only the per-ray functions with ``jit``.
    """
    names = {**globals(), "prange": prange, "real": real, "index": index}
    for name in Kernels._fields:
        func = FunctionType(globals()[name].__code__, names, name)
        names[name] = jit_parallel(func) if name == "trace_rays" else jit(func)
    return Kernels(*(names[name] for name in Kernels._fields))
