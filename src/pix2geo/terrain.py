"""Load elevation rasters and map between WGS84 coordinates and raster cells."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from typing import Any, Literal, Union

import numpy as np
from affine import Affine
from numpy.typing import NDArray
from pyproj import CRS, Transformer

from . import _raster
from ._geodesy import (
    WGS84_A,
    geodetic_to_ecef,
    polar_plane,
    polar_plane_inverse,
    rotate_to_enu,
    wrap_lon,
)
from ._interp import bilinear_gradient, bilinear_sample, smooth_gradient, upsample_bilinear
from ._typing import (
    ArrayLike,
    Bounds,
    CRSLike,
    FloatArray,
    GridLut,
    GridParams,
    HeightGrid,
    RasterSource,
)
from .backends._kernel import make_grid_params
from .geoid import GeoidSpec, SupportsUndulation, resolve_geoid
from .quadtree import HeightPyramid

__all__ = ["FillNodata", "HeightPyramid", "Terrain"]

#: ``None`` (keep holes), a fill height, or ``"interpolate"``.
FillNodata = Union[None, float, Literal["interpolate"]]

#: The affine transform of a raster: an ``Affine`` or its first six coefficients.
TransformLike = Union[Affine, Sequence[float]]

#: ``(params, lut_x, lut_y)``. See :meth:`Terrain.grid_mapping`.
GridMapping = tuple[GridParams, GridLut, GridLut]

#: A raster that comes nearer to a pole than this latitude (degrees) gets its
#: lookup tables in the polar plane. Meridians converge fast there, so a lon/lat
#: lattice bends too much between its points.
_POLAR_LATITUDE = 80.0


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

        self._inv = ~self.transform
        wgs84 = CRS.from_epsg(4326)
        self._is_wgs84 = self.crs.equals(wgs84, ignore_axis_order=True)
        self._to_crs = Transformer.from_crs(wgs84, self.crs, always_xy=True)
        self._to_lonlat = Transformer.from_crs(self.crs, wgs84, always_xy=True)

        # For a geographic raster, longitudes wrap to within 180 degrees of the
        # raster center. A ray that crosses the antimeridian then stays continuous.
        self._lon_center: float | None = None
        if self.crs.is_geographic:
            self._lon_center, _ = self.transform * (h.shape[1] / 2.0, h.shape[0] / 2.0)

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
        self._device_cache: dict[str, Any] = {}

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
        lon = np.asarray(lon, float)
        lat = np.asarray(lat, float)

        # (lon, lat) to raster CRS coordinates (X, Y).
        if self._is_wgs84:
            X, Y = lon, lat
        else:
            # PROJ expects paired coordinates, including for scalar/vector queries.
            lon, lat = np.broadcast_arrays(lon, lat)
            X, Y = (np.asarray(c, float) for c in self._to_crs.transform(lon, lat))
        if self._lon_center is not None:
            X = wrap_lon(X, self._lon_center)

        # The inverse transform gives (col, row) with the origin at the pixel
        # corner. The -0.5 moves the origin to the pixel center.
        inv = self._inv
        col = inv.a * X + inv.b * Y + inv.c
        row = inv.d * X + inv.e * Y + inv.f

        return col - 0.5, row - 0.5

    def grid_to_lonlat(self, x: ArrayLike, y: ArrayLike) -> tuple[FloatArray, FloatArray]:
        """Grid coordinates (pixel-center origin) to WGS84 longitude/latitude."""
        # The +0.5 moves the origin to the pixel corner, as the transform needs.
        t = self.transform
        c = np.asarray(x, float) + 0.5
        r = np.asarray(y, float) + 0.5
        X = t.a * c + t.b * r + t.c
        Y = t.d * c + t.e * r + t.f

        if self._is_wgs84:
            return X, Y

        lon, lat = self._to_lonlat.transform(X, Y)
        return np.asarray(lon, float), np.asarray(lat, float)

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
        lon, lat = self.grid_to_lonlat(*_outline(*self.shape, points_per_edge=33))
        south, north = float(lat.min()), float(lat.max())
        if self._holds_pole(1):
            return -180.0, south, 180.0, 90.0
        if self._holds_pole(-1):
            return -180.0, -90.0, 180.0, north

        return float(lon.min()), south, float(lon.max()), north

    def grid_mapping(self) -> GridMapping:
        """The (lon, lat) to grid mapping for the compute kernels.

        Returns ``(params, lut_x, lut_y)``. See :mod:`pix2geo.backends._kernel`.
        A WGS84 geographic raster maps with an exact affine transform. Other
        CRSs map through lookup tables that pyproj fills on a regular
        lon/lat lattice. The kernels interpolate the tables bilinearly. The
        lattice spacing is about ``lut_step`` raster pixels, so the
        interpolation error is far below one pixel. Longitude is singular at
        the poles, so a raster at a pole uses a lattice in the polar plane (see
        :func:`~pix2geo._geodesy.polar_plane`).
        """
        if self._grid_mapping is None:
            if self._is_wgs84:
                mapping = self._affine_grid_mapping()
            else:
                mapping = self._lut_grid_mapping()

            # The GPU backends copy these arrays once, so they must not change.
            for array in mapping:
                array.flags.writeable = False
            self._grid_mapping = mapping

        return self._grid_mapping

    def bounding_sphere(self) -> tuple[FloatArray, float]:
        """Return the ECEF center and radius in meters of the clipping sphere.

        The sphere encloses the raster footprint at all elevations from
        ``h_min`` to ``h_max``. It need not be the smallest such sphere.
        """
        if self._bounding_sphere is None:
            self._bounding_sphere = self._find_bounding_sphere()

        return self._bounding_sphere

    def __repr__(self) -> str:
        return (
            f"Terrain(shape={self.shape}, crs={self.crs.to_string()!r}, "
            f"h=[{self.h_min:.1f}, {self.h_max:.1f}] m, geoid={self.geoid!r})"
        )

    # ---- Internals ----------------------------------------------------------

    def _affine_grid_mapping(self) -> GridMapping:
        # The inverse transform, with the -0.5 pixel-center shift in its offsets.
        # The kernels do not read the lookup tables in this mode.
        inv = self._inv
        affine = (inv.a, inv.b, inv.c - 0.5, inv.d, inv.e, inv.f - 0.5)
        unused = np.zeros((2, 2))

        return make_grid_params(affine, self._lon_center), unused, unused

    def _find_bounding_sphere(self) -> tuple[FloatArray, float]:
        # Sample the raster on a coarse grid, one pixel beyond the outer posts.
        # The extra pixel covers the error of the lookup tables.
        rows, cols = self.shape
        x, y = np.meshgrid(np.linspace(-1, cols, 65), np.linspace(-1, rows, 65))
        lon, lat = self.grid_to_lonlat(x, y)

        # A sphere around the earth is always valid. It is the result for a very
        # large raster, and for one with points outside its projection.
        earth = np.zeros(3), WGS84_A + max(self.h_max, 0.0)
        if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
            return earth

        # The samples at the lowest and at the highest terrain. The distance from
        # a fixed point is largest at one of these heights.
        p = np.stack([geodetic_to_ecef(lat, lon, h) for h in (self.h_min, self.h_max)])
        center = 0.5 * (p.min(axis=(0, 1, 2)) + p.max(axis=(0, 1, 2)))
        radius = float(np.linalg.norm(p - center, axis=-1).max())

        # From a sample, each other point is at most half a step away along both
        # grid axes. The factor covers the curvature of a step.
        for axis in (1, 2):
            step = np.linalg.norm(np.diff(p, axis=axis), axis=-1).max()
            radius += 0.5 * 1.01 * float(step)

        return (center, radius) if radius < earth[1] else earth

    def _pole_position(self, pole: int) -> tuple[float, float] | None:
        """Grid coordinates of the north (1) or south (-1) pole.

        None when the pole is not one regular point of the CRS. It is a line in a
        geographic CRS and in a cylindrical projection, for example.
        """
        if self.crs.is_geographic:
            return None

        x, y = self.lonlat_to_grid([0.0, 90.0, 180.0, -90.0], [90.0 * pole] * 4)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            return None
        if np.ptp(x) > 1e-3 or np.ptp(y) > 1e-3:
            return None

        return float(x[0]), float(y[0])

    def _holds_pole(self, pole: int) -> bool:
        """True when the north (1) or south (-1) pole is inside the raster."""
        rows, cols = self.shape
        position = self._pole_position(pole)
        if position is None:
            return False
        x, y = position

        return 0 <= x <= cols - 1 and 0 <= y <= rows - 1

    def _lattice_pole(self, lat: FloatArray) -> int:
        """Choose a lookup plane from the raster outline latitudes.

        Use a polar plane near or across a pole (1 for north, -1 for south).
        Elsewhere use longitude and latitude (0).
        """
        for pole in (1, -1):
            if self._holds_pole(pole):
                return pole
            near = np.nanmax(pole * lat) > _POLAR_LATITUDE and np.nanmin(pole * lat) > 0
            if near and self._pole_position(pole) is not None:
                return pole

        return 0

    def _lut_grid_mapping(self) -> GridMapping:
        rows, cols = self.shape

        # The lattice covers the raster outline one pixel beyond the outer posts.
        # Its axes are p1 and p2: longitude and latitude, or polar plane coordinates.
        lon, lat = self.grid_to_lonlat(*_outline(rows, cols, points_per_edge=65, pad=1.0))
        ok = np.isfinite(lon) & np.isfinite(lat)
        lon, lat = lon[ok], lat[ok]
        pole = self._lattice_pole(lat)
        center = None
        if pole:
            p1, p2 = polar_plane(lat, lon, pole)
        else:
            center = float(self.grid_to_lonlat(cols / 2.0, rows / 2.0)[0])
            p1, p2 = wrap_lon(lon, center), lat

        # The box around the outline, plus a 1% margin.
        w, e = float(p1.min()), float(p1.max())
        s, n = float(p2.min()), float(p2.max())
        pad = 0.01 * max(e - w, n - s, 1e-9)

        # About one lattice point every lut_step raster pixels. Row 0 has the
        # largest p2, so it is north in a lon/lat lattice, as in the raster.
        n1 = int(np.clip(math.ceil(cols / self.lut_step) + 1, 2, self.lut_max_size))
        n2 = int(np.clip(math.ceil(rows / self.lut_step) + 1, 2, self.lut_max_size))
        a1 = np.linspace(w - pad, e + pad, n1)
        a2 = np.linspace(n + pad, s - pad, n2)

        # The exact grid coordinates at each lattice point. pyproj gives inf
        # where a projection fails. Store those as NaN.
        g1, g2 = np.meshgrid(a1, a2)
        lat, lon = polar_plane_inverse(g1, g2, pole) if pole else (g2, g1)
        gx, gy = self.lonlat_to_grid(lon, lat)
        gx = np.where(np.isfinite(gx), gx, np.nan)
        gy = np.where(np.isfinite(gy), gy, np.nan)

        # (p1, p2) to fractional lattice indices.
        d1 = a1[1] - a1[0]
        d2 = a2[1] - a2[0]
        affine = (1.0 / d1, 0.0, -a1[0] / d1, 0.0, 1.0 / d2, -a2[0] / d2)
        params = make_grid_params(affine, center, use_lut=True, pole=pole)

        return params, np.ascontiguousarray(gx), np.ascontiguousarray(gy)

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


def _outline(
    rows: int,
    cols: int,
    points_per_edge: int,
    pad: float = 0.0,
) -> tuple[FloatArray, FloatArray]:
    """Grid coordinates of points on the four edges of the raster.

    The edges pass through the outer posts, or ``pad`` pixels beyond them.
    """
    x0, x1 = -pad, cols - 1 + pad
    y0, y1 = -pad, rows - 1 + pad
    xs = np.linspace(x0, x1, points_per_edge)
    ys = np.linspace(y0, y1, points_per_edge)
    n = points_per_edge

    # The edges in order: top, right, bottom, left.
    x = np.concatenate([xs, np.full(n, x1), xs, np.full(n, x0)])
    y = np.concatenate([np.full(n, y0), ys, np.full(n, y1), ys])

    return x, y
