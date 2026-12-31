"""Exact raster coordinate transforms and their approximations for ray tracing."""

from __future__ import annotations

import math

import numpy as np
from affine import Affine
from pyproj import CRS, Transformer

from ._geodesy import WGS84_A, geodetic_to_ecef, polar_plane, polar_plane_inverse, wrap_lon
from ._kernel_data import GridMapping, GridParams
from ._typing import ArrayLike, Bounds, FloatArray

#: A raster that comes nearer to a pole than this latitude (degrees) gets its
#: lookup tables in the polar plane. Meridians converge fast there, so a lon/lat
#: lattice bends too much between its points.
_POLAR_LATITUDE = 80.0


class _GridGeometry:
    """Geometry of a raster of posts, independent of the elevation samples."""

    def __init__(self, shape: tuple[int, int], transform: Affine, crs: CRS) -> None:
        self.shape = shape
        self.transform = transform
        self.crs = crs
        self._inv = ~self.transform
        wgs84 = CRS.from_epsg(4326)
        self._is_wgs84 = self.crs.equals(wgs84, ignore_axis_order=True)
        self._to_crs = Transformer.from_crs(wgs84, self.crs, always_xy=True)
        self._to_lonlat = Transformer.from_crs(self.crs, wgs84, always_xy=True)

        # For a geographic raster, longitudes wrap to within 180 degrees of the
        # raster center. A ray that crosses the antimeridian then stays continuous.
        self._lon_center: float | None = None
        if self.crs.is_geographic:
            self._lon_center, _ = self.transform * (shape[1] / 2.0, shape[0] / 2.0)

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

    def grid_mapping(self, lut_step: int, lut_max_size: int) -> GridMapping:
        """Build an exact WGS84 affine or a sampled transform for the kernels."""
        if self._is_wgs84:
            mapping = self._affine_grid_mapping()
        else:
            mapping = self._lut_grid_mapping(lut_step, lut_max_size)

        mapping.lut_x.flags.writeable = False
        mapping.lut_y.flags.writeable = False
        return mapping

    def _affine_grid_mapping(self) -> GridMapping:
        # The inverse transform, with the -0.5 pixel-center shift in its offsets.
        # The kernels do not read the lookup tables in this mode.
        inv = self._inv
        params = GridParams(
            inv.a,
            inv.b,
            inv.c - 0.5,
            inv.d,
            inv.e,
            inv.f - 0.5,
            wrap_center=math.nan if self._lon_center is None else self._lon_center,
        )
        unused = np.zeros((2, 2))
        return GridMapping(params, unused, unused)

    def bounding_sphere(self, h_min: float, h_max: float) -> tuple[FloatArray, float]:
        """Enclose the footprint in ECEF over the supplied height interval."""
        # Sample the raster on a coarse grid, one pixel beyond the outer posts.
        # The extra pixel covers the error of the lookup tables.
        rows, cols = self.shape
        x, y = np.meshgrid(np.linspace(-1, cols, 65), np.linspace(-1, rows, 65))
        lon, lat = self.grid_to_lonlat(x, y)

        # A sphere around the earth is always valid. It is the result for a very
        # large raster, and for one with points outside its projection.
        earth = np.zeros(3), WGS84_A + max(h_max, 0.0)
        if not (np.isfinite(lon).all() and np.isfinite(lat).all()):
            return earth

        # The samples at the lowest and at the highest terrain. The distance from
        # a fixed point is largest at one of these heights.
        p = np.stack([geodetic_to_ecef(lat, lon, h) for h in (h_min, h_max)])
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

    def _lut_grid_mapping(self, lut_step: int, lut_max_size: int) -> GridMapping:
        rows, cols = self.shape

        # The lattice covers the raster outline one pixel beyond the outer posts.
        # Its axes are p1 and p2: longitude and latitude, or polar plane coordinates.
        lon, lat = self.grid_to_lonlat(*_outline(rows, cols, points_per_edge=65, pad=1.0))
        ok = np.isfinite(lon) & np.isfinite(lat)
        lon, lat = lon[ok], lat[ok]
        pole = self._lattice_pole(lat)
        center = math.nan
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
        n1 = int(np.clip(math.ceil(cols / lut_step) + 1, 2, lut_max_size))
        n2 = int(np.clip(math.ceil(rows / lut_step) + 1, 2, lut_max_size))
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
        params = GridParams(
            1.0 / d1,
            0.0,
            -a1[0] / d1,
            0.0,
            1.0 / d2,
            -a2[0] / d2,
            wrap_center=center,
            use_lut=True,
            pole=pole,
        )

        return GridMapping(params, np.ascontiguousarray(gx), np.ascontiguousarray(gy))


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
