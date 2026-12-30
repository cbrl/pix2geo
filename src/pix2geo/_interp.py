"""Small grid interpolation helpers."""

from __future__ import annotations

import numpy as np
from numpy.typing import DTypeLike, NDArray

from ._typing import ArrayLike, BoolArray, FloatArray, IntArray


def _find_cells(
    grid: NDArray[np.floating], x: FloatArray, y: FloatArray
) -> tuple[BoolArray, IntArray, IntArray, FloatArray, FloatArray]:
    """Locate each point within a grid cell.

    Return ``(ok, i, j, u, v)``. The mask ``ok`` identifies points on the grid.
    Only those points have entries in the remaining arrays. Indices i and j
    select the row and column. Fractions u and v run from 0 to 1 along x and y.
    """
    rows, cols = grid.shape
    ok = np.asarray((x >= 0) & (x <= cols - 1) & (y >= 0) & (y <= rows - 1))
    xs, ys = x[ok], y[ok]

    # A point on the last row or column goes into the last cell, so the clamp
    # keeps i + 1 and j + 1 in the grid.
    j = np.minimum(np.floor(xs).astype(np.int64), max(cols - 2, 0))
    i = np.minimum(np.floor(ys).astype(np.int64), max(rows - 2, 0))

    # Prefer the cell below and to the right. On an internal edge or
    # corner a neighboring cell can still cover the point if this one
    # has a missing post. Keep the same choice for heights and slopes.
    left = (xs == j) & (j > 0)
    above = (ys == i) & (i > 0)
    edge = np.flatnonzero(left | above)
    if edge.size and rows > 1 and cols > 1:
        missing = edge[~_complete_cells(grid, i[edge], j[edge])]
        for di, dj in ((0, 1), (1, 0), (1, 1)):
            if not missing.size:
                break
            r = i[missing] - di * above[missing]
            c = j[missing] - dj * left[missing]
            take = _complete_cells(grid, r, c)
            i[missing[take]], j[missing[take]] = r[take], c[take]
            missing = missing[~take]

    return ok, i, j, xs - j, ys - i


def _complete_cells(grid: NDArray[np.floating], i: IntArray, j: IntArray) -> BoolArray:
    """Whether all four posts of each cell are present."""
    return (
        np.isfinite(grid[i, j])
        & np.isfinite(grid[i, j + 1])
        & np.isfinite(grid[i + 1, j])
        & np.isfinite(grid[i + 1, j + 1])
    )


def bilinear_sample(grid: NDArray[np.floating], x: ArrayLike, y: ArrayLike) -> FloatArray:
    """Bilinear interpolation of ``grid`` at pixel-center coordinates.

    ``x`` is the column and ``y`` is the row, with integer values at pixel
    centers. Points outside ``[0, cols-1] x [0, rows-1]`` give NaN. On a
    shared boundary any complete cell can supply the height.
    """
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    out = np.full(x.shape, np.nan)
    ok, i, j, u, v = _find_cells(grid, x, y)
    if not ok.any():
        return out

    # The far corner of the cell. The clamp is for a grid with one row or column.
    rows, cols = grid.shape
    j1 = np.minimum(j + 1, cols - 1)
    i1 = np.minimum(i + 1, rows - 1)

    # Interpolate along x on the top and bottom edges, then along y.
    top = grid[i, j] * (1 - u) + grid[i, j1] * u
    bottom = grid[i1, j] * (1 - u) + grid[i1, j1] * u
    out[ok] = top * (1 - v) + bottom * v

    return out


def bilinear_gradient(
    grid: NDArray[np.floating], x: ArrayLike, y: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """The change of the bilinear surface for one grid step along x, and along y.

    These are the exact derivatives in each point's cell. The derivatives jump
    at the border between two cells. Prefer the cell below and to the right
    when it has data. ``grid`` needs at least 2 x 2 posts. The coordinates
    and the NaN results are the same as in :func:`bilinear_sample`.
    """
    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    along_x = np.full(x.shape, np.nan)
    along_y = np.full(x.shape, np.nan)
    ok, i, j, u, v = _find_cells(grid, x, y)

    # The posts of the cell. The names are for a raster with north at the top.
    nw, ne = grid[i, j].astype(float), grid[i, j + 1].astype(float)
    sw, se = grid[i + 1, j].astype(float), grid[i + 1, j + 1].astype(float)

    # The slope along each axis changes linearly between the two edges of the cell.
    along_x[ok] = (ne - nw) * (1 - v) + (se - sw) * v
    along_y[ok] = (sw - nw) * (1 - u) + (se - ne) * u

    return along_x, along_y


def smooth_gradient(
    grid: NDArray[np.floating], x: ArrayLike, y: ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """The mean change for one grid step, from one step before to one step after each point.

    This has no jumps at the cell borders, unlike :func:`bilinear_gradient`. A point
    without data one step away uses the gradient of its cell.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    along_x = (bilinear_sample(grid, x + 1.0, y) - bilinear_sample(grid, x - 1.0, y)) / 2.0
    along_y = (bilinear_sample(grid, x, y + 1.0) - bilinear_sample(grid, x, y - 1.0)) / 2.0

    cell_x, cell_y = bilinear_gradient(grid, x, y)
    along_x = np.where(np.isnan(along_x), cell_x, along_x)
    along_y = np.where(np.isnan(along_y), cell_y, along_y)

    return along_x, along_y


def upsample_bilinear(
    coarse: ArrayLike,
    rows: ArrayLike,
    cols: ArrayLike,
    shape: tuple[int, int],
    dtype: DTypeLike = np.float32,
) -> NDArray[np.floating]:
    """Expand values on a sparse grid to a full grid with separable linear interpolation.

    ``coarse[a, b]`` is the value at full-grid position ``(rows[a], cols[b])``.
    ``rows`` and ``cols`` must be increasing and must cover the full grid.
    """
    full_r = np.arange(shape[0], dtype=float)
    full_c = np.arange(shape[1], dtype=float)

    def weights(src: FloatArray, dst: FloatArray) -> tuple[IntArray, IntArray, FloatArray]:
        # For each dst position: the two src neighbours and the weight of the second.
        if len(src) == 1:
            # One sample: every position takes it with the full weight.
            z = np.zeros(len(dst), dtype=np.int64)
            return z, z, np.zeros(len(dst))

        # The src interval [k, k + 1] that holds each dst position.
        k = np.clip(np.searchsorted(src, dst, side="right") - 1, 0, len(src) - 2)
        w = (dst - src[k]) / (src[k + 1] - src[k])
        return k, k + 1, w

    # Interpolate along the columns first, then along the rows.
    values = np.asarray(coarse, dtype=dtype)
    c0, c1, wc = weights(np.asarray(cols, float), full_c)
    tmp = values[:, c0] * (1 - wc.astype(dtype)) + values[:, c1] * wc.astype(dtype)

    r0, r1, wr = weights(np.asarray(rows, float), full_r)
    wr_col = wr.astype(dtype)[:, None]

    return tmp[r0, :] * (1 - wr_col) + tmp[r1, :] * wr_col


def _resample_weights(pos: FloatArray, n: int) -> tuple[IntArray, IntArray, NDArray[np.float32]]:
    """Return the two neighboring posts of each position and the second post's weight."""
    k = np.clip(np.floor(pos), 0, max(n - 2, 0)).astype(np.int64)
    w = pos - k if n > 1 else np.zeros(len(pos))

    # A position on a post uses only that post. Then a NaN neighbor has no
    # effect. The tolerance covers the round-off of the raster transforms.
    w = np.where(np.abs(w - np.round(w)) < 1e-4, np.round(w), w)
    first = k + (w == 1.0)
    second = np.minimum(k + (w != 0.0), n - 1)
    w[(pos < -0.5 - 1e-4) | (pos > n - 0.5 + 1e-4)] = np.nan

    return first, second, w.astype(np.float32)


def resample_max(grid: NDArray[np.int32], rows: FloatArray, cols: FloatArray) -> NDArray[np.int32]:
    """Maximum over just the posts contributing to each bilinear sample."""
    r0, r1, _ = _resample_weights(rows, grid.shape[0])
    c0, c1, _ = _resample_weights(cols, grid.shape[1])
    tmp = np.maximum(grid[:, c0], grid[:, c1])
    return np.maximum(tmp[r0], tmp[r1])


def resample_bilinear(grid: NDArray[np.float32], rows: ArrayLike, cols: ArrayLike) -> NDArray:
    """Bilinear interpolation of ``grid`` at each pair of a row and a column position.

    The positions are fractional indices with integer values at the posts, as in
    :func:`bilinear_sample`. The outer pixels reach half a pixel beyond the outer
    posts. There, the surface continues in a straight line. Positions farther out
    give NaN. NaN posts make their cells NaN, but not a position exactly on
    another post.
    """

    r0, r1, wr = _resample_weights(np.asarray(rows, float), grid.shape[0])
    c0, c1, wc = _resample_weights(np.asarray(cols, float), grid.shape[1])

    # Interpolate along the columns first, then along the rows.
    tmp = grid[:, c0] * (1 - wc) + grid[:, c1] * wc

    return tmp[r0] * (1 - wr[:, None]) + tmp[r1] * wr[:, None]
