"""Named inputs and output rows shared by the ray tracing backends.

Build the records on the host. CUDA MLIR can read named fields in the
kernel, but cannot compile named tuple constructors. Keep GridParams
and RayLimits flat so CPU Numba can pass them through a parallel loop.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ._refraction import EARTH_RADIUS
from ._typing import (
    FloatArray,
    GridLut,
    HeightGrid,
    LevelOffsets,
    LevelShapes,
    PyramidData,
)

if TYPE_CHECKING:
    from .terrain import Terrain


class Surface(NamedTuple):
    """Elevation posts and the quadtree used to traverse them."""

    heights: HeightGrid
    pyramid: PyramidData
    offsets: LevelOffsets
    shapes: LevelShapes


class GridParams(NamedTuple):
    """Affine transform and coordinate system of the mapping.

    The affine maps (p1, p2) to u = a*p1 + b*p2 + c and v = d*p1 + e*p2 + f.
    With a lookup table, (u, v) are fractional table indices. Otherwise
    they are final grid coordinates.

    Normally (p1, p2) are longitude and latitude in degrees. A finite
    wrap_center keeps longitude within 180 degrees of the raster center.
    A pole of +1 or -1 selects north or south polar plane coordinates.
    """

    a: float
    b: float
    c: float
    d: float
    e: float
    f: float
    wrap_center: float = math.nan
    use_lut: bool = False
    pole: int = 0


class GridMapping(NamedTuple):
    """Affine parameters and lookup tables for converting points to grid coordinates."""

    params: GridParams
    lut_x: GridLut
    lut_y: GridLut


class TerrainData(NamedTuple):
    """Read-only terrain inputs shared by all batches."""

    surface: Surface
    mapping: GridMapping

    @classmethod
    def from_terrain(cls, terrain: Terrain) -> TerrainData:
        pyramid = terrain.pyramid
        surface = Surface(terrain.heights, pyramid.data, pyramid.offsets, pyramid.shapes)
        return cls(surface, terrain.grid_mapping())


class RayLimits(NamedTuple):
    """Search bounds in meters and the sea-level curvature in inverse meters.

    The elevation band and bounding sphere include BAND_MARGIN. For visibility
    checks, occlusion_distances holds one range per ray and overrides max_range.
    An empty array selects ordinary ray tracing.
    """

    h_min: float
    h_max: float
    max_range: float
    max_segment_length: float
    center_x: float
    center_y: float
    center_z: float
    radius: float
    bend: float
    occlusion_distances: FloatArray


class RayOutput(NamedTuple):
    """Results of :meth:`pix2geo.Backend.trace_rays` in input ray order.

    Each field is a writable float64 array of shape ``(n,)``.

    * ``t`` is the ray parameter in meters at the first hit or the first point
      known to be below the surface. It is NaN if the ray stays above the surface.
    * ``lat`` and ``lon`` are in degrees and ``height`` is ellipsoidal height in
      meters. All three are NaN for rays without a hit.
    * ``status`` contains :class:`~pix2geo.RayStatus` codes.
    """

    t: FloatArray
    lat: FloatArray
    lon: FloatArray
    height: FloatArray
    status: FloatArray

    @classmethod
    def empty(cls, n: int) -> RayOutput:
        """Allocate uninitialized fields for ``n`` rays in one contiguous buffer."""
        return cls(*np.empty((len(cls._fields), n), dtype=np.float64))

    @classmethod
    def concatenate(cls, batches: Sequence[RayOutput]) -> RayOutput:
        """Join batches in order, returning a single batch unchanged."""
        if len(batches) == 1:
            return batches[0]

        out = cls.empty(sum(batch.t.size for batch in batches))
        for dest, parts in zip(out, zip(*batches)):
            np.concatenate(parts, out=dest)
        return out


#: The height band of the terrain grows by this margin (meters) on each side.
#: It covers the difference between a grown ellipsoid and a surface of
#: constant height (less than 3 cm below 20 km).
BAND_MARGIN = 1.0


def make_ray_limits(
    terrain: Terrain,
    max_range: float | None,
    max_segment_length: float,
    refraction: float = 0.0,
    occlusion_distances: FloatArray | None = None,
) -> RayLimits:
    """Prepare one batch, keeping the scalar types stable for the JIT compilers."""
    center, radius = terrain.bounding_sphere()
    return RayLimits(
        h_min=terrain.h_min - BAND_MARGIN,
        h_max=terrain.h_max + BAND_MARGIN,
        max_range=math.inf if max_range is None else float(max_range),
        max_segment_length=float(max_segment_length),
        center_x=float(center[0]),
        center_y=float(center[1]),
        center_z=float(center[2]),
        radius=float(radius) + BAND_MARGIN,
        bend=float(refraction) / EARTH_RADIUS,
        occlusion_distances=(
            np.empty(0)
            if occlusion_distances is None
            else np.ascontiguousarray(occlusion_distances)
        ),
    )
