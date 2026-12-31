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

from ._interp import resample_bilinear, resample_max
from ._typing import Bounds, CRSLike, RasterSource

if TYPE_CHECKING:
    from rasterio.io import DatasetReader
    from rasterio.windows import Window


@contextmanager
def opened(source: RasterSource) -> Generator[DatasetReader, None, None]:
    """Yield a rasterio dataset and close it only if we opened it from a path."""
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


def _pixel_span(start: float, stop: float, lo: int, hi: int, pad: int) -> tuple[int, int]:
    """Round a fractional pixel interval outward, pad it and clip it to the grid."""
    # Inverting the transform can put an exact pixel edge just across the
    # integer boundary. Use the same rounding for single files and mosaics.
    return max(math.floor(start + 1e-8) - pad, lo), min(math.ceil(stop - 1e-8) + pad, hi)


def padded_window(ds: DatasetReader, bounds: Sequence[float], pad: int) -> Window:
    """The window of ``ds`` that covers ``bounds``, grown by ``pad`` pixels.

    ``bounds`` is ``(left, bottom, right, top)`` in the CRS of the dataset. The
    window is clipped to the raster, so it can be empty.
    """
    from rasterio.windows import Window, from_bounds

    win = from_bounds(*bounds, transform=ds.transform)

    c0, c1 = _pixel_span(win.col_off, win.col_off + win.width, 0, ds.width, pad)
    r0, r1 = _pixel_span(win.row_off, win.row_off + win.height, 0, ds.height, pad)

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

    data[~np.isfinite(data)] = np.nan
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

    x: _Axis
    y: _Axis
    order: int


class _TileRead(NamedTuple):
    """Source window (column, row, width, height) and destination in its group."""

    order: int
    window: tuple[int, int, int, int]
    region: tuple[slice, slice]


class _GroupPlan(NamedTuple):
    """Source extent and tile reads on one grid, optionally resampled."""

    cols: tuple[int, int]
    rows: tuple[int, int]
    reads: list[_TileRead]
    priority: int | None  # None when interleaving requires per-post priorities.
    samples: tuple[_Axis, _Axis] | None


class _MosaicPlan(NamedTuple):
    transform: Affine
    shape: tuple[int, int]
    groups: list[_GroupPlan]


def read_mosaic(
    datasets: Sequence[DatasetReader],
    band: int = 1,
    bounds: Sequence[float] | None = None,
) -> tuple[NDArray[np.float32], Affine]:
    """Merge north-up rasters in a common CRS and return heights and transform.

    Copies aligned samples directly. For different resolutions or offsets,
    uses the finest spacing on each axis and resample bilinearly. At overlaps,
    keeps the first valid sample. Leaves uncovered posts as NaN.

    To restrict the read, pass ``(left, bottom, right, top)`` in raster
    coordinates. These are rounded outward to whole pixels and include one extra
    pixel, as in :func:`padded_window`.
    """
    tiles = []
    for order, ds in enumerate(datasets):
        t = ds.transform
        if t.b != 0 or t.d != 0 or t.a <= 0 or t.e >= 0:
            raise ValueError(
                f"{ds.name} is not a north-up raster, so it cannot be in a mosaic. "
                "Open it as a rasterio WarpedVRT first."
            )
        tiles.append(_Tile(_Axis(t.c, t.a, ds.width), _Axis(t.f, t.e, ds.height), order))

    plan = _plan_mosaic(tiles, bounds)
    return _execute_mosaic(plan, datasets, band), plan.transform


def _plan_mosaic(tiles: Sequence[_Tile], bounds: Sequence[float] | None) -> _MosaicPlan:
    """Choose the output grid and all source windows using only tile geometry."""
    # Merge tiles on the same grid before interpolation to avoid seams.
    groups: list[list[_Tile]] = []
    for tile in tiles:
        for group in groups:
            if group[0].x.aligned(tile.x) and group[0].y.aligned(tile.y):
                group.append(tile)
                break
        else:
            groups.append([tile])

    # The grid of the mosaic: the finest axes, over all the rasters.
    x = min((g[0].x for g in groups), key=lambda axis: abs(axis.step))
    y = min((g[0].y for g in groups), key=lambda axis: abs(axis.step))
    c0, c1 = _union([x.span(tile.x) for tile in tiles])
    r0, r1 = _union([y.span(tile.y) for tile in tiles])
    if bounds is not None:
        left, bottom, right, top = bounds
        c0, c1 = _pixel_span(x.position(left), x.position(right), c0, c1, pad=1)
        r0, r1 = _pixel_span(y.position(top), y.position(bottom), r0, r1, pad=1)
    if c1 - c0 < 2 or r1 - r0 < 2:
        raise ValueError("the bounds do not overlap the rasters")

    transform = Affine(x.step, 0.0, x.origin + c0 * x.step, 0.0, y.step, y.origin + r0 * y.step)
    plans = [_plan_group(group, x, y, (c0, c1), (r0, r1)) for group in groups]
    return _MosaicPlan(transform, (r1 - r0, c1 - c0), plans)


def _union(spans: Sequence[tuple[int, int]]) -> tuple[int, int]:
    return min(lo for lo, _ in spans), max(hi for _, hi in spans)


def _plan_group(
    group: Sequence[_Tile],
    x: _Axis,
    y: _Axis,
    cols: tuple[int, int],
    rows: tuple[int, int],
) -> _GroupPlan:
    """Clip the source grid to the mosaic, including posts needed for interpolation."""
    gx, gy = group[0].x, group[0].y
    samples = None
    if gx.aligned(x) and gy.aligned(y):
        dc, dr = round(gx.position(x.origin)), round(gy.position(y.origin))
        c0, c1 = cols[0] + dc, cols[1] + dc
        r0, r1 = rows[0] + dr, rows[1] + dr
    else:
        # Store the first fractional post and the stride. Materialize vectors
        # only while reading this group, even for very large output windows.
        def sampling(axis: _Axis, own: _Axis, span: tuple[int, int]) -> _Axis:
            first = own.position(axis.origin + (span[0] + 0.5) * axis.step) - 0.5
            return _Axis(first, axis.step / own.step, span[1] - span[0])

        px, py = sampling(x, gx, cols), sampling(y, gy, rows)
        samples = px, py
        c0, c1 = _source_span(px, _union([gx.span(tile.x) for tile in group]))
        r0, r1 = _source_span(py, _union([gy.span(tile.y) for tile in group]))

    reads = []
    for tile in group:
        # The first pixel of the raster in the group grid, and the common area.
        tc = round(gx.position(tile.x.origin))
        tr = round(gy.position(tile.y.origin))
        left, right = max(c0, tc), min(c1, tc + tile.x.size)
        top, bottom = max(r0, tr), min(r1, tr + tile.y.size)
        if right <= left or bottom <= top:
            continue
        window = (left - tc, top - tr, right - left, bottom - top)
        region = (slice(top - r0, bottom - r0), slice(left - c0, right - c0))
        reads.append(_TileRead(tile.order, window, region))

    # Consecutive sources all have the same priority relative to other grids.
    first = group[0].order
    priority = first if group[-1].order - first + 1 == len(group) else None
    return _GroupPlan((c0, c1), (r0, r1), reads, priority, samples)


def _source_span(samples: _Axis, extent: tuple[int, int]) -> tuple[int, int]:
    last = samples.origin + (samples.size - 1) * samples.step
    return max(math.floor(samples.origin) - 1, extent[0]), min(math.ceil(last) + 2, extent[1])


def _execute_mosaic(
    plan: _MosaicPlan, datasets: Sequence[DatasetReader], band: int
) -> NDArray[np.float32]:
    """Read each grid and keep the first available elevation in source order."""
    interleaved = any(g.priority is None for g in plan.groups)
    best = np.full(plan.shape, len(datasets), dtype=np.int32) if interleaved else None
    out = None
    for group in plan.groups:
        if not group.reads:
            continue
        layer, priority = _read_group(group, datasets, band)
        if out is None:
            out = layer
            if best is not None:
                np.copyto(best, priority, where=np.isfinite(layer))
        elif best is None:
            np.copyto(out, layer, where=np.isnan(out))
        else:
            take = np.isfinite(layer) & (priority < best)
            np.copyto(out, layer, where=take)
            np.copyto(best, priority, where=take)
    if out is None:
        return np.full(plan.shape, np.nan, dtype=np.float32)
    return out


def _read_group(
    group: _GroupPlan,
    datasets: Sequence[DatasetReader],
    band: int,
) -> tuple[NDArray[np.float32], int | NDArray[np.int32]]:
    """Paste the planned windows, then interpolate across tile boundaries."""
    from rasterio.windows import Window

    c0, c1 = group.cols
    r0, r1 = group.rows
    out = np.full((r1 - r0, c1 - c0), np.nan, dtype=np.float32)
    priority: int | NDArray[np.int32]
    if group.priority is None:
        priority = np.full(out.shape, len(datasets), dtype=np.int32)
    else:
        priority = group.priority
    for order, window, region in group.reads:
        data = read_band(datasets[order], band, Window(*window))
        missing = np.isnan(out[region])
        np.copyto(out[region], data, where=missing)
        if isinstance(priority, np.ndarray):
            np.copyto(priority[region], order, where=missing)

    if group.samples is None:
        return out, priority

    x, y = group.samples
    px = x.origin + np.arange(x.size, dtype=np.float64) * x.step - c0
    py = y.origin + np.arange(y.size, dtype=np.float64) * y.step - r0
    if isinstance(priority, np.ndarray):
        # A bilinear sample becomes available when the last required post arrives.
        priority = resample_max(priority, py, px)
    return resample_bilinear(out, py, px), priority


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
