"""Load elevation rasters and map between WGS84 coordinates and raster cells."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from typing import Any, Literal, Union

import numpy as np
from affine import Affine
from numpy.typing import NDArray
from pyproj import CRS

from . import _raster
from ._geodesy import geodetic_to_ecef, rotate_to_enu
from ._grid import _GridGeometry
from ._interp import bilinear_gradient, bilinear_sample, smooth_gradient, upsample_bilinear
from ._kernel_data import GridMapping
from ._typing import (
    ArrayLike,
    Bounds,
    CRSLike,
    FloatArray,
    HeightGrid,
    RasterSource,
)
from .geoid import GeoidSpec, SupportsUndulation, resolve_geoid
from .quadtree import HeightPyramid

__all__ = ["FillNodata", "HeightPyramid", "Terrain"]

#: ``None`` (keep holes), a fill height, or ``"interpolate"``.
FillNodata = Union[None, float, Literal["interpolate"]]

#: The affine transform of a raster: an ``Affine`` or its first six coefficients.
TransformLike = Union[Affine, Sequence[float]]


class Terrain:
    """An elevation model in WGS84 ellipsoidal heights, ready for ray casting.

    Use :meth:`from_file`, :meth:`from_files` or :meth:`from_array` to make one.

    Parameters
    ----------
    heights:
        2-D elevation posts. NaN, infinity, masked entries (of a NumPy
        masked array) and the ``nodata`` value mark nodata.
    transform:
        The affine transform from (column, row) of the pixel *corner* to CRS
        coordinates, as in rasterio.
    crs:
        The horizontal CRS of the raster. Anything pyproj accepts.
    geoid:
        The geoid model of the source heights. ``None`` means the source
        heights are already WGS84 ellipsoidal heights. See
        :func:`pix2geo.geoid.resolve_geoid` for the accepted values.
    nodata:
        Optional sentinel height that marks nodata, for example ``-9999``.
    fill_nodata:
        ``None`` keeps holes. A number fills holes with that height (in the
        source vertical datum). ``"interpolate"`` fills holes with
        :func:`rasterio.fill.fillnodata`. Posts outside the search radius
        remain missing. Interpolation requires at least one valid post.
    geoid_max_grid:
        Maximum number of geoid samples per axis. Interpolating between
        samples reduces the cost of loading large rasters.

    Surface model
    -------------
    Each pixel center supplies one elevation sample (a post). Integer grid
    coordinates identify posts by column and row. Between posts, heights
    vary bilinearly. Four neighboring posts define one cell, so a raster
    with R rows and C columns has (R-1)x(C-1) cells. A missing post leaves
    a hole in every cell that touches it. Each complete cell includes
    its edges and corners, even next to a hole.

    The loader converts orthometric heights to WGS84 ellipsoidal heights
    by adding the geoid undulation.
    """

    #: Largest lookup table size on each axis (projected CRSs only).
    lut_max_size = 1024

    #: Target lookup table spacing in raster pixels (projected CRSs only).
    lut_step = 4

    def __init__(
        self,
        heights: ArrayLike,
        transform: TransformLike,
        crs: CRSLike,
        *,
        geoid: GeoidSpec = None,
        nodata: float | None = None,
        fill_nodata: FillNodata = None,
        geoid_max_grid: int = 512,
    ) -> None:
        h = _as_height_grid(heights, nodata)

        if fill_nodata is not None:
            h = _fill_nodata(h, fill_nodata)

        self.transform = transform if isinstance(transform, Affine) else Affine(*transform[:6])
        self.crs = CRS.from_user_input(crs.to_wkt() if hasattr(crs, "to_wkt") else crs)
        self.geoid: SupportsUndulation | None = resolve_geoid(geoid)

        self._geometry = _GridGeometry(h.shape, self.transform, self.crs)

        if self.geoid is not None:
            h += self._geoid_grid(self.geoid, h.shape, geoid_max_grid)

        # Ignore NaN posts without gathering a second copy of the grid.
        self.h_min = float(np.fmin.reduce(h, axis=None, initial=np.inf))
        self.h_max = float(np.fmax.reduce(h, axis=None, initial=-np.inf))
        if not (math.isfinite(self.h_min) and math.isfinite(self.h_max)):
            raise ValueError("the elevation model has no valid data")

        # The derived state below needs heights that do not change.
        h.flags.writeable = False
        self.heights: HeightGrid = h
        self.pyramid = HeightPyramid(h)
        self._grid_mapping: GridMapping | None = None
        self._bounding_sphere: tuple[FloatArray, float] | None = None

        # Device copies of the arrays, filled on demand by GPU backends.
        self._device_cache: dict[tuple[str, int], Any] = {}

    # ---- Constructors -------------------------------------------------------

    @classmethod
    def from_array(
        cls,
        heights: ArrayLike,
        transform: TransformLike,
        crs: CRSLike = "EPSG:4326",
        *,
        geoid: GeoidSpec = None,
        nodata: float | None = None,
        fill_nodata: FillNodata = None,
        geoid_max_grid: int = 512,
    ) -> Terrain:
        """Terrain from an in-memory array. See the class parameters."""
        return cls(
            heights,
            transform,
            crs,
            geoid=geoid,
            nodata=nodata,
            fill_nodata=fill_nodata,
            geoid_max_grid=geoid_max_grid,
        )

    @classmethod
    def from_file(
        cls,
        source: RasterSource,
        *,
        band: int = 1,
        bounds: Bounds | None = None,
        margin: float = 0.0,
        geoid: GeoidSpec = None,
        fill_nodata: FillNodata = None,
        geoid_max_grid: int = 512,
    ) -> Terrain:
        """Load a raster that rasterio can read (GeoTIFF, DTED, IMG, VRT, etc).

        Parameters
        ----------
        source:
            The raster file, or a rasterio dataset that is open for reading
            (for example a ``WarpedVRT``). The caller keeps ownership of an
            open dataset, so this method does not close it.
        band:
            The 1-based band index with the elevations.
        bounds:
            Optional ``(west, south, east, north)`` in WGS84 degrees. Only
            this area (plus ``margin`` degrees) is read.
        geoid, fill_nodata, geoid_max_grid:
            See the class parameters.
        """
        with _raster.opened(source) as ds:
            if ds.crs is None:
                raise ValueError(f"{ds.name} has no CRS")
            _raster.warn_if_msl_without_geoid([ds], geoid)

            window = None
            if bounds is not None:
                crs_bounds = _raster.wgs84_bounds_to_crs(bounds, ds.crs, margin)
                window = _raster.padded_window(ds, crs_bounds, pad=1)
                if window.width < 2 or window.height < 2:
                    raise ValueError("the bounds do not overlap the raster")

            heights = _raster.read_band(ds, band, window)
            transform = ds.window_transform(window) if window is not None else ds.transform
            crs = ds.crs

        return cls(
            heights,
            transform,
            crs,
            geoid=geoid,
            fill_nodata=fill_nodata,
            geoid_max_grid=geoid_max_grid,
        )

    @classmethod
    def from_files(
        cls,
        sources: Iterable[RasterSource],
        *,
        band: int = 1,
        bounds: Bounds | None = None,
        margin: float = 0.0,
        geoid: GeoidSpec = None,
        fill_nodata: FillNodata = None,
        geoid_max_grid: int = 512,
    ) -> Terrain:
        """Combine north-up rasters in a common CRS.

        Pass paths or open datasets as in :meth:`from_file`. Aligned tiles
        copy directly into the mosaic. If resolutions differ, the loader uses
        the finest spacing and resamples coarser tiles by bilinear interpolation.
        Where sources overlap, the first valid elevation in input order wins.
        """
        sources = list(sources)
        if not sources:
            raise ValueError("no files given")

        # Close only datasets opened here, even if a later tile fails to load.
        with ExitStack() as stack:
            datasets = [stack.enter_context(_raster.opened(s)) for s in sources]

            crs = datasets[0].crs
            if any(ds.crs != crs for ds in datasets[1:]):
                raise ValueError("all the rasters must use the same CRS")

            _raster.warn_if_msl_without_geoid(datasets, geoid)

            crs_bounds = None
            if bounds is not None:
                crs_bounds = _raster.wgs84_bounds_to_crs(bounds, crs, margin)

            heights, transform = _raster.read_mosaic(datasets, band, crs_bounds)

        return cls(
            heights,
            transform,
            crs,
            geoid=geoid,
            fill_nodata=fill_nodata,
            geoid_max_grid=geoid_max_grid,
        )

    # ---- Coordinate Conversion & Queries ------------------------------------

    @property
    def shape(self) -> tuple[int, int]:
        return self.heights.shape

    def lonlat_to_grid(self, lon: ArrayLike, lat: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """WGS84 longitude/latitude to grid coordinates (pixel-center origin)."""
        return self._geometry.lonlat_to_grid(lon, lat)

    def grid_to_lonlat(self, x: ArrayLike, y: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Grid coordinates (pixel-center origin) to WGS84 longitude/latitude."""
        return self._geometry.grid_to_lonlat(x, y)

    def height_at(self, lat: ArrayLike, lon: ArrayLike) -> FloatArray:
        """Bilinear terrain height (WGS84 ellipsoidal) at lat/lon. NaN outside the data."""
        x, y = self.lonlat_to_grid(lon, lat)
        return bilinear_sample(self.heights, x, y)

    def orthometric_height_at(self, lat: ArrayLike, lon: ArrayLike) -> FloatArray:
        """Terrain height in the source vertical datum (MSL when a geoid is set)."""
        h = self.height_at(lat, lon)
        if self.geoid is None:
            return h

        return h - self.geoid.undulation(lat, lon)

    def normal_at(self, lat: ArrayLike, lon: ArrayLike, *, smooth: bool = False) -> FloatArray:
        """Return unit normals in east, north, up order with shape ``(..., 3)``.

        By default the normal follows the bilinear surface exactly and can
        change abruptly at cell boundaries. Missing heights give NaN.

        For shading, ``smooth=True`` averages slopes over one post on each side.
        At raster edges and next to holes, it uses the local cell slope.
        """
        lat, lon = np.broadcast_arrays(np.asarray(lat, float), np.asarray(lon, float))
        x, y = self.lonlat_to_grid(lon, lat)
        h = bilinear_sample(self.heights, x, y)

        # The points without data are NaN or infinite here.
        with np.errstate(invalid="ignore", divide="ignore"):
            # The height change of one grid step along x and along y.
            gradient = smooth_gradient if smooth else bilinear_gradient
            dh_x, dh_y = gradient(self.heights, x, y)

            # The ground vectors of one grid step along x and along y. The up part
            # is only the earth curvature, so it has no use.
            here = geodetic_to_ecef(lat, lon, h)
            lon_x, lat_x = self.grid_to_lonlat(x + 1.0, y)
            lon_y, lat_y = self.grid_to_lonlat(x, y + 1.0)
            step_x = rotate_to_enu(geodetic_to_ecef(lat_x, lon_x, h) - here, lat, lon)
            step_y = rotate_to_enu(geodetic_to_ecef(lat_y, lon_y, h) - here, lat, lon)
            e_x, n_x = step_x[..., 0], step_x[..., 1]
            e_y, n_y = step_y[..., 0], step_y[..., 1]

            # The slopes to the east and to the north solve these two equations:
            # dh_x = e_x * east + n_x * north, and the same for y.
            det = e_x * n_y - e_y * n_x
            east = (dh_x * n_y - dh_y * n_x) / det
            north = (e_x * dh_y - e_y * dh_x) / det

        up = 1.0 / np.sqrt(1.0 + east * east + north * north)

        return np.stack([-east * up, -north * up, up], axis=-1)

    def bounds_wgs84(self) -> Bounds:
        """``(west, south, east, north)`` of the data area in WGS84 degrees.

        An area around a pole has all the longitudes, and the pole as one limit.
        """
        return self._geometry.bounds_wgs84()

    def grid_mapping(self) -> GridMapping:
        """The (lon, lat) to grid mapping for the compute kernels.

        Returns the named tuple ``(params, lut_x, lut_y)``. The affine coefficients,
        longitude wrap center, lookup mode and pole are named fields of
        :class:`~pix2geo._kernel_data.GridParams`. The lookup arrays are read-only.

        A WGS84 geographic raster maps with an exact affine transform. Other
        CRSs map through lookup tables that pyproj fills on a regular
        lon/lat lattice. The kernels interpolate the tables bilinearly. The
        lattice spacing is about ``lut_step`` raster pixels, so the
        interpolation error is far below one pixel. Longitude is singular at
        the poles, so a raster at a pole uses a lattice in the polar plane (see
        :func:`~pix2geo._geodesy.polar_plane`).
        """
        if self._grid_mapping is None:
            self._grid_mapping = self._geometry.grid_mapping(self.lut_step, self.lut_max_size)
        return self._grid_mapping

    def bounding_sphere(self) -> tuple[FloatArray, float]:
        """Return the read-only ECEF center and radius in meters of the clipping sphere.

        The sphere encloses the raster footprint at all elevations from
        ``h_min`` to ``h_max``. It need not be the smallest such sphere.
        """
        if self._bounding_sphere is None:
            center, radius = self._geometry.bounding_sphere(self.h_min, self.h_max)
            center.flags.writeable = False
            self._bounding_sphere = center, radius

        return self._bounding_sphere

    def __repr__(self) -> str:
        return (
            f"Terrain(shape={self.shape}, crs={self.crs.to_string()!r}, "
            f"h=[{self.h_min:.1f}, {self.h_max:.1f}] m, geoid={self.geoid!r})"
        )

    # ---- Internals ----------------------------------------------------------

    def _geoid_grid(
        self, geoid: SupportsUndulation, shape: tuple[int, int], max_grid: int
    ) -> NDArray[np.float32]:
        """Geoid undulation at every post, from a sparse grid of geoid samples."""
        rows, cols = shape

        # Sample every step-th post, and always the last row and column, so that
        # the samples cover the full grid.
        step = max(1, math.ceil(max(rows, cols) / max(int(max_grid), 2)))
        rr = np.unique(np.r_[np.arange(0, rows, step), rows - 1])
        cc = np.unique(np.r_[np.arange(0, cols, step), cols - 1])
        gc, gr = np.meshgrid(cc.astype(float), rr.astype(float))

        # Evaluate the geoid at the samples, then interpolate to every post.
        lon, lat = self.grid_to_lonlat(gc, gr)
        N = np.asarray(geoid.undulation(lat, lon), float)
        if not np.all(np.isfinite(N)):
            raise ValueError("the geoid model does not cover the elevation model")

        if step == 1:
            return N.astype(np.float32)

        return upsample_bilinear(N, rr, cc, shape)


def _as_height_grid(heights: ArrayLike, nodata: float | None) -> HeightGrid:
    """Copy elevations to float32 and mark missing posts with NaN.

    Missing posts include masked entries, nonfinite values, and matches
    for the supplied ``nodata`` sentinel.
    """
    # np.array drops the mask of a masked array, so fill the masked entries first.
    h = np.array(np.ma.asarray(heights, dtype=np.float32).filled(np.nan), dtype=np.float32)
    if h.ndim != 2:
        raise ValueError("heights must be a 2-D array")

    # An infinite post would put infinity in the quadtree and stop all pruning.
    holes = ~np.isfinite(h)
    if nodata is not None:
        holes |= h == np.float32(nodata)
    h[holes] = np.nan

    return h


def _fill_nodata(h: HeightGrid, fill: float | str) -> HeightGrid:
    """Fill the NaN posts of ``h`` with a number or by interpolation."""
    interpolate = isinstance(fill, str)
    if interpolate and fill != "interpolate":
        raise ValueError("fill_nodata must be None, a number or 'interpolate'")

    holes = np.isnan(h)
    if not holes.any():
        return h

    if not interpolate:
        h[holes] = float(fill)
        return h

    from rasterio.fill import fillnodata

    if holes.all():
        raise ValueError("the elevation model has no valid data to interpolate")

    # Rasterio leaves the input value where it finds no donor. Keep NaN there.
    filled = fillnodata(
        h,
        mask=(~holes).astype(np.uint8),
        max_search_distance=max(h.shape),
    )

    return filled.astype(np.float32)
