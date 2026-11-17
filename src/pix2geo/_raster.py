"""rasterio helpers used by the terrain and geoid loaders."""

from __future__ import annotations

import math
import os
import warnings
from collections.abc import Generator, Iterable, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from affine import Affine
from numpy.typing import DTypeLike, NDArray

from ._interp import resample_bilinear
from ._typing import Bounds, CRSLike, RasterSource

if TYPE_CHECKING:
    from rasterio.io import DatasetReader
    from rasterio.windows import Window


@contextmanager
def opened(source: RasterSource) -> Generator[DatasetReader, None, None]:
    """Provides ``source`` (a path or dataset) as an open dataset.

    A path opens here and closes after use. An open dataset belongs to the
    caller, so it stays open.
    """
    if not isinstance(source, (str, os.PathLike)):
        yield source
        return

    import rasterio

    with rasterio.open(source) as ds:
        yield ds


def wgs84_bounds_to_crs(bounds: Sequence[float], crs: CRSLike, margin: float = 0.0) -> Bounds:
    """Transform WGS84 ``(west, south, east, north)`` plus ``margin`` degrees into ``crs``."""
    from rasterio.warp import transform_bounds

    w, s, e, n = bounds

    return transform_bounds(
        "EPSG:4326",
        crs,
        w - margin,
        s - margin,
        e + margin,
        n + margin,
        densify_pts=21,
    )


def padded_window(ds: DatasetReader, bounds: Sequence[float], pad: int) -> Window:
    """The window of ``ds`` that covers ``bounds``, grown by ``pad`` pixels.

    ``bounds`` is ``(left, bottom, right, top)`` in the CRS of the dataset. The
    window is clipped to the raster, so it can be empty.
    """
    from rasterio.windows import Window, from_bounds

    win = from_bounds(*bounds, transform=ds.transform)

    # Round the fractional window out to whole pixels, grow it, and clip it to the raster.
    c0 = max(math.floor(win.col_off) - pad, 0)
    r0 = max(math.floor(win.row_off) - pad, 0)
    c1 = min(math.ceil(win.col_off + win.width) + pad, ds.width)
    r1 = min(math.ceil(win.row_off + win.height) + pad, ds.height)

    return Window(c0, r0, max(c1 - c0, 0), max(r1 - r0, 0))


def read_band(
    ds: DatasetReader,
    band: int = 1,
    window: Window | None = None,
    dtype: DTypeLike = np.float32,
) -> NDArray[np.floating]:
    """Read one band as floats, with NaN for nodata and the band scale and offset applied."""
    data = ds.read(band, window=window, out_dtype=dtype)
    data[ds.read_masks(band, window=window) == 0] = np.nan

    scale = ds.scales[band - 1] if ds.scales else None
    offset = ds.offsets[band - 1] if ds.offsets else None
    if scale not in (None, 1.0) or offset not in (None, 0.0):
        data = (data * (scale or 1.0) + (offset or 0.0)).astype(dtype, copy=False)

    return data


# ---- Mosaics ----------------------------------------------------------------

#: Two rasters are on one grid when their pixels line up to this part of a pixel.
_ALIGNED = 0.01


class _Axis(NamedTuple):
    """The pixels of a raster along one axis: pixel k starts at ``origin + k * step``."""

    origin: float
    step: float
    size: int

    def position(self, coord: float) -> float:
        """The fractional pixel edge index of a CRS coordinate."""
        return (coord - self.origin) / self.step

    def aligned(self, other: _Axis) -> bool:
        """True when the pixels of ``other`` line up with the pixels of this axis."""
        shift = self.position(other.origin)
        drift = (other.step - self.step) * other.size / self.step

        return abs(shift - round(shift)) < _ALIGNED and abs(drift) < _ALIGNED

    def span(self, other: _Axis) -> tuple[int, int]:
        """The range of this axis's pixels that covers ``other``, rounded outward."""
        start = self.position(other.origin)
        stop = self.position(other.origin + other.size * other.step)

        return math.floor(start + _ALIGNED), math.ceil(stop - _ALIGNED)


class _Tile(NamedTuple):
    """One raster of a mosaic, with its column and row axes."""

    ds: DatasetReader
    x: _Axis
    y: _Axis


def read_mosaic(
    datasets: Sequence[DatasetReader],
    band: int = 1,
    bounds: Sequence[float] | None = None,
) -> tuple[NDArray[np.float32], Affine]:
    """Read north-up rasters of the same CRS into one grid. Returns the heights and the transform.

    Rasters whose pixels line up are copied without a change. When the rasters
    have different pixel sizes or offsets, the mosaic gets the finest spacing on
    each axis, and the other rasters are interpolated bilinearly. The first raster
    with data at a post wins. Posts without data are NaN.

    ``bounds`` is an optional ``(left, bottom, right, top)`` in the CRS. Only this
    area is read, rounded out to whole pixels plus one, like :func:`padded_window`.
    """
    # Collect the rasters that share a grid. Their mosaic is continuous, so the
    # interpolation below has no seams between them.
    groups: list[list[_Tile]] = []
    for ds in datasets:
        t = ds.transform
        if t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
            raise ValueError(
                f"{ds.name} is not a north-up raster, so it cannot be in a mosaic. "
                "Open it as a rasterio WarpedVRT first."
            )
        tile = _Tile(ds, _Axis(t.c, t.a, ds.width), _Axis(t.f, t.e, ds.height))
        for group in groups:
            if group[0].x.aligned(tile.x) and group[0].y.aligned(tile.y):
                group.append(tile)
                break
        else:
            groups.append([tile])

    # The grid of the mosaic: the finest axes, over all the rasters.
    tiles = [tile for group in groups for tile in group]
    x = min((g[0].x for g in groups), key=lambda axis: abs(axis.step))
    y = min((g[0].y for g in groups), key=lambda axis: abs(axis.step))
    c0, c1 = _union([x.span(tile.x) for tile in tiles])
    r0, r1 = _union([y.span(tile.y) for tile in tiles])
    if bounds is not None:
        left, bottom, right, top = bounds
        c0 = max(math.floor(x.position(left)) - 1, c0)
        c1 = min(math.ceil(x.position(right)) + 1, c1)
        r0 = max(math.floor(y.position(top)) - 1, r0)
        r1 = min(math.ceil(y.position(bottom)) + 1, r1)
    if c1 - c0 < 2 or r1 - r0 < 2:
        raise ValueError("the bounds do not overlap the rasters")

    out = None
    for group in groups:
        layer = _read_group(group, band, x, y, (c0, c1), (r0, r1))
        if out is None:
            out = layer
        else:
            np.copyto(out, layer, where=np.isnan(out))
    assert out is not None

    corner = (x.origin + c0 * x.step, y.origin + r0 * y.step)
    return out, Affine(x.step, 0.0, corner[0], 0.0, y.step, corner[1])


def _union(spans: Sequence[tuple[int, int]]) -> tuple[int, int]:
    return min(lo for lo, _ in spans), max(hi for _, hi in spans)


def _read_group(
    group: Sequence[_Tile],
    band: int,
    x: _Axis,
    y: _Axis,
    cols: tuple[int, int],
    rows: tuple[int, int],
) -> NDArray[np.float32]:
    """The posts ``rows`` x ``cols`` of the grid ``(x, y)`` from rasters on one grid."""
    gx, gy = group[0].x, group[0].y
    if gx.aligned(x) and gy.aligned(y):
        dc, dr = round(gx.position(x.origin)), round(gy.position(y.origin))
        return _paste(group, band, (cols[0] + dc, cols[1] + dc), (rows[0] + dr, rows[1] + dr))

    # The posts of the mosaic, as fractional post indices of the group.
    def positions(axis: _Axis, own: _Axis, span: tuple[int, int]) -> NDArray[np.float64]:
        first = own.position(axis.origin + (span[0] + 0.5) * axis.step) - 0.5
        return first + np.arange(span[1] - span[0]) * (axis.step / own.step)

    px, py = positions(x, gx, cols), positions(y, gy, rows)

    # Read the posts around them, inside the extent of the group.
    c0, c1 = _union([gx.span(tile.x) for tile in group])
    r0, r1 = _union([gy.span(tile.y) for tile in group])
    c0, c1 = max(math.floor(px[0]) - 1, c0), min(math.ceil(px[-1]) + 2, c1)
    r0, r1 = max(math.floor(py[0]) - 1, r0), min(math.ceil(py[-1]) + 2, r1)
    if c1 <= c0 or r1 <= r0:
        return np.full((len(py), len(px)), np.nan, dtype=np.float32)

    return resample_bilinear(_paste(group, band, (c0, c1), (r0, r1)), py - r0, px - c0)


def _paste(
    group: Sequence[_Tile],
    band: int,
    cols: tuple[int, int],
    rows: tuple[int, int],
) -> NDArray[np.float32]:
    """The posts ``rows`` x ``cols`` of the grid of ``group``. The first data wins."""
    from rasterio.windows import Window

    out = np.full((rows[1] - rows[0], cols[1] - cols[0]), np.nan, dtype=np.float32)
    for tile in group:
        # The first pixel of the raster in the group grid, and the common area.
        tc = round(group[0].x.position(tile.x.origin))
        tr = round(group[0].y.position(tile.y.origin))
        c0, c1 = max(cols[0], tc), min(cols[1], tc + tile.x.size)
        r0, r1 = max(rows[0], tr), min(rows[1], tr + tile.y.size)
        if c1 <= c0 or r1 <= r0:
            continue

        data = read_band(tile.ds, band, Window(c0 - tc, r0 - tr, c1 - c0, r1 - r0))
        view = out[r0 - rows[0] : r1 - rows[0], c0 - cols[0] : c1 - cols[0]]
        np.copyto(view, data, where=np.isnan(view))

    return out


def warn_if_msl_without_geoid(datasets: Iterable[DatasetReader], geoid: object) -> None:
    """Warn when a dataset says that its heights are MSL but no geoid is given."""
    if geoid is not None:
        return

    for ds in datasets:
        if ds.tags().get("DTED_VerticalDatum", "").strip().upper() == "MSL":
            warnings.warn(
                f"{ds.name} has MSL heights, but no geoid was given. The terrain will be "
                "too low or too high by the geoid undulation (up to about 100 m). Pass "
                "geoid='egm96' (or a grid file), or geoid=0 to silence this warning.",
                UserWarning,
                stacklevel=3,
            )
            return
