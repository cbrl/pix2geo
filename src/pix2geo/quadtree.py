"""Group terrain cells by maximum elevation so rays can skip entire blocks."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._typing import LevelOffsets, LevelShapes, PyramidData

__all__ = ["HeightPyramid"]


class HeightPyramid:
    """Store the maximum elevation of each block in a quadtree.

    Level 0 consists of individual cells. A cell with a missing corner
    has maximum ``-inf``, so the search skips it. Each higher level takes
    the maximum of 2x2 nodes below it until one node covers the raster.

    To avoid storing an array nearly as large as the DEM, level 0 is not
    computed. The kernel instead reads the four posts of each level 0 cell
    directly. Higher levels share one flat buffer. For level ``k >= 1``, node
    ``(i, j)`` occupies ``data[offsets[k] + i * shapes[k, 1] + j]``. Both
    metadata arrays include level 0, whose offset is unused. The 2-D views
    start with ``levels[0]`` at level 1.
    """

    def __init__(self, heights: ArrayLike) -> None:
        h = np.asarray(heights, dtype=np.float32)
        if h.ndim != 2 or h.shape[0] < 2 or h.shape[1] < 2:
            raise ValueError("the elevation grid must be 2-D with at least 2x2 posts")

        # Each level halves both axes of the level below, until one node remains.
        # The cell level is temporary.
        level = _cell_maximum(h)
        shapes = [level.shape]
        stored = []
        while level.shape != (1, 1):
            level = _reduce_2x2(level)
            shapes.append(level.shape)
            stored.append(level.ravel())

        # Store the levels one after the other. offsets[k] is the start of level k.
        # A raster with only one cell has no stored level.
        self.shapes: LevelShapes = np.array(shapes, dtype=np.int64)
        sizes = self.shapes[:, 0] * self.shapes[:, 1]
        sizes[0] = 0
        self.offsets: LevelOffsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int64)
        self.data: PyramidData = np.concatenate([np.empty(0, np.float32), *stored])

        # The GPU backends copy these arrays once, so they must not change. The
        # level views below get the read-only flag from the data.
        for array in (self.shapes, self.offsets, self.data):
            array.flags.writeable = False

        self.levels: list[NDArray[np.float32]] = [
            self.data[o : o + n].reshape(shape)
            for o, n, shape in zip(self.offsets[1:], sizes[1:], self.shapes[1:])
        ]

    @property
    def num_levels(self) -> int:
        """The number of levels, with the cell level."""
        return len(self.shapes)

    @property
    def nbytes(self) -> int:
        """The size of the stored levels."""
        return self.data.nbytes


def _cell_maximum(h: NDArray[np.float32]) -> NDArray[np.float32]:
    """The maximum of the four corner posts of each cell. A NaN corner gives ``-inf``."""
    # The four slices are the top-left, top-right, bottom-left and bottom-right
    # corners of every cell. np.maximum propagates NaN.
    cell = np.maximum(h[:-1, :-1], h[:-1, 1:])
    np.maximum(cell, h[1:, :-1], out=cell)
    np.maximum(cell, h[1:, 1:], out=cell)
    cell[np.isnan(cell)] = -np.inf

    return cell


def _reduce_2x2(a: NDArray[np.float32]) -> NDArray[np.float32]:
    """The maximum of each 2x2 block. An odd edge is padded with ``-inf``."""
    pad_r, pad_c = a.shape[0] % 2, a.shape[1] % 2
    if pad_r or pad_c:
        a = np.pad(a, ((0, pad_r), (0, pad_c)), constant_values=-np.inf)

    # The reshape puts the rows of each 2x2 block on axis 1 and its columns on axis 3.
    return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).max(axis=(1, 3))
