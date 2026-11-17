"""The outcome of a ray cast."""

from __future__ import annotations

from enum import IntEnum

__all__ = ["RayStatus"]


class RayStatus(IntEnum):
    """The status of a ray intersection.

    A valid terrain point is present only when the status is ``HIT``. Other
    values indicate why a ray has no terrain point.
    """

    #: The pixel has no ray, for example outside the valid area of the lens model.
    INVALID = 0

    #: The ray met the terrain surface from above.
    HIT = 1

    #: The ray went above the highest terrain of the DEM.
    SKY = 2

    #: The ray ended outside the DEM, or it came into the DEM below the surface.
    OUTSIDE = 3

    #: The ray went below the surface in an area without data.
    HOLE = 4

    #: The ray started below the terrain surface.
    UNDERGROUND = 5

    #: The ray reached the largest range above the DEM, before it hit anything.
    MAX_RANGE = 6
