"""Array layouts shared by terrain preparation and the ray tracing backends.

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
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ._geodesy import WGS84_A, WGS84_B, WGS84_E2, WGS84_EP2
from ._refraction import EARTH_RADIUS
from ._typing import (
    FloatArray,
    GridLut,
    GridParams,
    HeightGrid,
    LevelOffsets,
    LevelShapes,
    PyramidData,
    RayLimits,
)

if TYPE_CHECKING:
    from .terrain import Terrain


class TerrainArrays(NamedTuple):
    """Read-only arrays in kernel argument order, shared by all batches."""

    heights: HeightGrid
    pyramid: PyramidData
    offsets: LevelOffsets
    shapes: LevelShapes
    params: GridParams
    lut_x: GridLut
    lut_y: GridLut

    @classmethod
    def from_terrain(cls, terrain: Terrain) -> TerrainArrays:
        pyramid = terrain.pyramid
        return cls(
            terrain.heights, pyramid.data, pyramid.offsets, pyramid.shapes, *terrain.grid_mapping()
        )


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

# Layout of the rows of the output array.
O_T = 0
O_LAT = 1
O_LON = 2
O_H = 3
O_STATUS = 4
N_OUT = 5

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
