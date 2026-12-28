"""Outcomes of terrain intersection tests."""

from __future__ import annotations

from enum import IntEnum

__all__ = ["RayStatus"]


class RayStatus(IntEnum):
    """The status of a ray intersection.

    A valid terrain point is present only when the status is ``HIT``. Other
    values indicate why a ray has no terrain point.
    """

    #: The lens model cannot map this pixel to a ray.
    INVALID = 0

    #: The ray intersected the terrain from above.
    HIT = 1

    #: The ray rose above the highest elevation in the DEM.
    SKY = 2

    #: The ray ended outside the DEM or entered it below the surface.
    OUTSIDE = 3

    #: The ray emerged from a gap in the data below the surface.
    HOLE = 4

    #: The ray started below the terrain surface.
    UNDERGROUND = 5

    #: The ray reached the range limit while still above the DEM.
    MAX_RANGE = 6
