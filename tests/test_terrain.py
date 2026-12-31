import numpy as np
import pytest
from affine import Affine
from pyproj import CRS, Transformer

from conftest import (
    LAT0,
    LON0,
    UTM,
    ecef_reference,
    enu_axes_reference,
    geodetic_reference,
    hills,
    polar_terrain,
    utm_terrain,
    utm_transform,
    write_geotiff,
)
from pix2geo import ConstantGeoid, HeightPyramid, RasterGeoid, Terrain
from pix2geo._grid import _GridGeometry
from pix2geo._kernel_data import P_POLE
from pix2geo._raster import _Axis, _plan_mosaic, _Tile


def test_pyramid_is_max_quadtree():
    rng = np.random.default_rng(3)
    h = rng.uniform(0, 100, size=(37, 53)).astype(np.float32)
    h[10, 10] = np.nan
    h[20:29, 4:13] = np.nan
    pyr = HeightPyramid(h)

    # The maximum of each cell. A cell with a nodata corner is a hole.
    cell = np.max(np.stack([h[:-1, :-1], h[:-1, 1:], h[1:, :-1], h[1:, 1:]]), axis=0)
    cell[np.isnan(cell)] = -np.inf

    # Each node of level k holds the maximum of its 2^k x 2^k cells. The levels
    # above the cells are stored.
    assert pyr.num_levels == len(pyr.shapes) == len(pyr.offsets) == len(pyr.levels) + 1
    assert tuple(pyr.shapes[0]) == cell.shape
    for k, lv in enumerate(pyr.levels, start=1):
        size = 2**k
        assert lv.shape == tuple(pyr.shapes[k]) == (-(-36 // size), -(-52 // size))
        for i, j in np.ndindex(lv.shape):
            assert lv[i, j] == cell[i * size : (i + 1) * size, j * size : (j + 1) * size].max()
    assert np.isneginf(pyr.levels[1][5, 1])  # a node that has only holes

    # The cells would need as much memory as the DEM.
    assert pyr.nbytes < 0.4 * h.nbytes
    assert pyr.levels[-1].shape == (1, 1)
    assert pyr.levels[-1][0, 0] == np.nanmax(h)
    # Flat storage matches the levels.
    for k, lv in enumerate(pyr.levels, start=1):
        o = pyr.offsets[k]
        np.testing.assert_array_equal(pyr.data[o : o + lv.size], lv.ravel())


def test_height_at_broadcasts_coordinates(hills_terrain):
    lat = np.array([LAT0, LAT0 + 0.0001])
    lon = np.array([LON0, LON0 + 0.0002, LON0 - 0.0001])
    for terrain in (hills_terrain, utm_terrain(20)):
        expected = np.array([[terrain.height_at(y, x) for x in lon] for y in lat])
        assert np.isfinite(expected).all()
        np.testing.assert_allclose(terrain.height_at(lat, LON0), expected[:, 0])
        np.testing.assert_allclose(terrain.height_at(LAT0, lon), expected[0])
        np.testing.assert_allclose(terrain.height_at(lat[:, None], lon), expected)


def test_height_at_matches_posts(hills_terrain):
    t = hills_terrain
    lon, lat = t.grid_to_lonlat(np.array([10.0, 250.0]), np.array([20.0, 300.0]))
    np.testing.assert_allclose(
        t.height_at(lat, lon), [t.heights[20, 10], t.heights[300, 250]], rtol=1e-6
    )
    # Half way between two posts is the mean.
    lon, lat = t.grid_to_lonlat(10.5, 20.0)
    assert t.height_at(lat, lon) == pytest.approx(t.heights[20, 10:12].mean(), rel=1e-6)
    assert np.isnan(t.height_at(LAT0 + 5, LON0))


def test_shared_edges_and_corners_use_a_complete_cell():
    # Only the upper left cell is complete. Its right and bottom edges
    # and their common corner belong to it, even next to holes.
    h = np.full((3, 3), np.nan)
    h[:2, :2] = 42
    terrain = Terrain.from_array(h, Affine(1, 0, -0.5, 0, -1, 0.5))
    lon, lat = terrain.grid_to_lonlat([1, 0.5, 1, 1.01, 1], [0.5, 1, 1, 1, 1.01])
    np.testing.assert_equal(terrain.height_at(lat, lon), [42, 42, 42, np.nan, np.nan])
    for smooth in (False, True):
        normals = terrain.normal_at(lat, lon, smooth=smooth)
        np.testing.assert_allclose(normals[:3], [[0, 0, 1]] * 3)
        assert np.isnan(normals[3:]).all()


def rough_terrain(kind, n=60):
    """Vary the posts randomly so neighboring cells have different slopes."""
    h = np.random.default_rng(5).uniform(1000.0, 1040.0, (n, n)).astype(np.float32)
    if kind == "wgs84":
        return Terrain.from_array(h, hills()[1])
    if kind == "polar":
        half = n * 100.0 / 2
        return Terrain.from_array(h, Affine(100.0, 0, -half, 0, -100.0, half), "EPSG:3413")

    # A turned raster in the zone west of the point. Its grid north is about 4
    # degrees away from true north there.
    x, y = Transformer.from_crs("EPSG:4326", "EPSG:32612", always_xy=True).transform(LON0, LAT0)
    turned = Affine.translation(x, y) * Affine.rotation(25.0) * Affine.scale(20.0, -30.0)
    return Terrain.from_array(h, turned, "EPSG:32612")


@pytest.mark.parametrize("kind", ["wgs84", "utm", "polar"])
def test_normal_matches_the_slope_of_the_surface(kind):
    # The middle of the polar raster is the pole itself, where longitude is singular.
    ter = rough_terrain(kind)
    x, y = np.random.default_rng(6).uniform(0, 58, (2, 12)) // 1 + 0.5
    x[0], y[0] = 29.5, 29.5
    lon, lat = ter.grid_to_lonlat(x, y)
    if kind == "polar":
        assert lat[0] == pytest.approx(90.0, abs=1e-9)

    # Measure the slopes with steps of 0.2 m to the east and to the north by PROJ.
    # They stay in the cell of the point.
    slopes = []
    for la, lo in zip(lat, lon):
        axes = enu_axes_reference(la, lo)[:2]
        here = ecef_reference(la, lo, float(ter.height_at(la, lo)))
        ends = [ter.height_at(*geodetic_reference(here + s * axes)[:2]) for s in (0.2, -0.2)]
        slopes.append((ends[0] - ends[1]) / 0.4)
    east, north = np.array(slopes).T
    want = np.stack([-east, -north, np.ones(len(x))], axis=-1)
    want /= np.linalg.norm(want, axis=-1, keepdims=True)

    assert np.degrees(np.arccos(want[:, 2])).max() > 10
    np.testing.assert_allclose(ter.normal_at(lat, lon), want, atol=1e-5)
    np.testing.assert_allclose(ter.normal_at(lat[1], lon[1]), want[1], atol=1e-5)


@pytest.mark.parametrize("smooth", [False, True])
def test_each_cell_with_data_has_a_normal(smooth):
    # One post without data makes four holes. The points are in all the other cells,
    # also in those at the raster edge.
    h, tr = hills(rows=12, cols=9)
    h[5, 4] = np.nan
    ter = Terrain.from_array(h, tr)
    y, x = np.mgrid[0:11, 0:8] + 0.25
    lon, lat = ter.grid_to_lonlat(x, y)
    normal = ter.normal_at(lat, lon, smooth=smooth)
    hole = np.zeros((11, 8), bool)
    hole[4:6, 3:5] = True
    np.testing.assert_array_equal(np.isnan(normal).any(axis=-1), hole)
    np.testing.assert_allclose(np.linalg.norm(normal[~hole], axis=-1), 1.0)

    assert np.isnan(ter.normal_at(LAT0 + 5, LON0, smooth=smooth)).all()


def test_smooth_normal_has_no_jump_between_cells(hills_terrain):
    ter = rough_terrain("wgs84")
    x = np.arange(5, 50) + np.array([[-1e-6], [1e-6]])
    lon, lat = ter.grid_to_lonlat(x, 20.3)
    jump = np.abs(np.diff(ter.normal_at(lat, lon), axis=0)).max()
    assert jump > 0.1
    assert np.abs(np.diff(ter.normal_at(lat, lon, smooth=True), axis=0)).max() < 1e-5 * jump

    # On smooth terrain, both normals are almost the same.
    lat, lon = LAT0 + np.linspace(-0.1, 0.1, 50), LON0 + np.linspace(-0.2, 0.2, 50)
    exact = hills_terrain.normal_at(lat, lon)
    np.testing.assert_allclose(hills_terrain.normal_at(lat, lon, smooth=True), exact, atol=0.02)


def test_from_file_and_bounds(tmp_path):
    h, tr = hills()
    path = write_geotiff(tmp_path / "dem.tif", h, tr)
    full = Terrain.from_file(path)
    np.testing.assert_array_equal(full.heights, h)
    part = Terrain.from_file(path, bounds=(LON0 - 0.05, LAT0 - 0.05, LON0 + 0.05, LAT0 + 0.05))
    assert part.shape[0] < h.shape[0] and part.shape[1] < h.shape[1]
    lat = np.linspace(LAT0 - 0.04, LAT0 + 0.04, 7)
    lon = np.linspace(LON0 - 0.04, LON0 + 0.04, 7)
    np.testing.assert_allclose(part.height_at(lat, lon), full.height_at(lat, lon), rtol=1e-6)


def test_nodata_and_fill(tmp_path):
    h, tr = hills(rows=50, cols=50)
    h[20:25, 20:25] = -9999
    path = write_geotiff(tmp_path / "holes.tif", h, tr, nodata=-9999)
    t = Terrain.from_file(path)
    assert np.isnan(t.heights[22, 22])
    t2 = Terrain.from_file(path, fill_nodata=1234.0)
    assert t2.heights[22, 22] == 1234.0
    t3 = Terrain.from_file(path, fill_nodata="interpolate")
    assert np.isfinite(t3.heights).all()


def test_interpolation_requires_a_donor():
    h = np.full((10, 10), np.nan, np.float32)
    tr = Affine(0.01, 0, 0, 0, -0.01, 1)
    with pytest.raises(ValueError, match="no valid data"):
        Terrain.from_array(h, tr)
    with pytest.raises(ValueError, match="no valid data"):
        Terrain.from_array(h, tr, fill_nodata="interpolate")
    assert Terrain.from_array(h, tr, fill_nodata=0).h_max == 0

    h[-1, -1] = 500
    t = Terrain.from_array(h, tr, fill_nodata="interpolate")
    assert t.h_min == t.h_max == 500
    assert t.heights[-1, -2] == 500
    assert np.isnan(t.heights[0, 0])


def test_from_files_mosaic(tmp_path):
    h, tr = hills(rows=200, cols=300)
    left = write_geotiff(tmp_path / "a.tif", h[:, :150].copy(), tr)
    right = write_geotiff(tmp_path / "b.tif", h[:, 150:].copy(), tr * Affine.translation(150, 0))
    t = Terrain.from_files([left, right])
    np.testing.assert_array_equal(t.heights, h)


def test_constant_geoid_shifts_heights(hills_terrain):
    h, tr = hills()
    t = Terrain.from_array(h, tr, "EPSG:4326", geoid=-17.0)
    assert isinstance(t.geoid, ConstantGeoid)
    np.testing.assert_allclose(t.heights, h - 17.0, atol=1e-3)
    assert t.orthometric_height_at(LAT0, LON0) == pytest.approx(
        hills_terrain.height_at(LAT0, LON0), abs=1e-3
    )


def test_raster_geoid(tmp_path):
    # A global 1-degree geoid grid with N = lat + lon / 10.
    lon_c = np.arange(-180, 180) + 0.5
    lat_c = 90 - (np.arange(180) + 0.5)
    N = (lat_c[:, None] + lon_c[None, :] / 10.0).astype(np.float32)
    path = write_geotiff(tmp_path / "geoid.tif", N, Affine(1, 0, -180, 0, -1, 90))
    g = RasterGeoid(path)
    assert g.undulation(10.5, 20.5) == pytest.approx(10.5 + 2.05)
    assert g.undulation(-30.25, 100.75) == pytest.approx(-30.25 + 10.075)
    # Longitude wraps across the antimeridian: between -179.5 and 179.5.
    assert np.isfinite(g.undulation(0.5, 179.9))
    t = Terrain.from_array(*hills(), "EPSG:4326", geoid=str(path))
    raw = hills()[0]
    lon, lat = t.grid_to_lonlat(5.0, 7.0)
    assert t.heights[7, 5] - raw[7, 5] == pytest.approx(g.undulation(lat, lon), abs=1e-3)


def test_projected_crs():
    # A ramp from 800 m in UTM zone 13N around (LAT0, LON0).
    h = np.full((400, 400), 800.0, np.float32) + np.arange(400, dtype=np.float32)[None, :] * 0.5
    t = Terrain.from_array(h, utm_transform(400, 400), UTM)
    x, y = t.lonlat_to_grid(LON0, LAT0)
    assert x == pytest.approx(199.5, abs=1e-6) and y == pytest.approx(199.5, abs=1e-6)
    assert t.height_at(LAT0, LON0) == pytest.approx(800 + 199.5 * 0.5, abs=1e-4)
    w, s, e, n = t.bounds_wgs84()
    assert w < LON0 < e and s < LAT0 < n


def test_dted_tile(tmp_path):
    import rasterio
    import rasterio.shutil

    res = 1.0 / 120  # DTED level 0 below 50 degrees latitude
    h = (1500 + 10 * np.arange(121)[None, :] + np.arange(121)[:, None]).astype(np.int16)
    tr = Affine(res, 0, -105 - res / 2, 0, -res, 41 + res / 2)
    src = write_geotiff(tmp_path / "src.tif", h, tr)
    dted = tmp_path / "n40w105.dt0"
    rasterio.shutil.copy(src, dted, driver="DTED")
    with pytest.warns(UserWarning, match="MSL"):
        Terrain.from_file(dted)
    t = Terrain.from_file(dted, geoid=-15.0)
    lon, lat = t.grid_to_lonlat(30.0, 60.0)
    assert lon == pytest.approx(-105 + 30 * res) and lat == pytest.approx(41 - 60 * res)
    assert t.orthometric_height_at(lat, lon) == pytest.approx(1500 + 300 + 60, abs=1e-3)
    assert t.height_at(lat, lon) == pytest.approx(1860 - 15, abs=1e-3)


def test_nodata_sources():
    h, tr = hills(rows=50, cols=50)

    # np.array drops the mask of a masked array. The masked -9999 must not leak.
    masked = np.ma.array(h.copy(), mask=np.zeros(h.shape, bool))
    masked.data[5, 5] = -9999
    masked.mask[5, 5] = True
    t = Terrain.from_array(masked, tr)
    assert np.isnan(t.heights[5, 5])
    assert t.h_min > 0

    # Infinity and the nodata value are nodata too.
    raw = h.copy()
    raw[6, 6] = np.inf
    raw[7, 7] = -9999
    t = Terrain.from_array(raw, tr, nodata=-9999)
    assert np.isnan(t.heights[6, 6]) and np.isnan(t.heights[7, 7])
    assert np.isfinite(t.h_max)
    assert t.pyramid.levels[-1][0, 0] == t.h_max


# ---- Mosaics and polar rasters ----------------------------------------------


@pytest.mark.parametrize("fraction", [0.0, 0.3, 0.5, 0.7])
def test_from_files_bounds_do_not_move_the_posts(tmp_path, fraction):
    h, tr = hills(rows=200, cols=300)
    left = write_geotiff(tmp_path / "a.tif", h[:, :150].copy(), tr)
    right = write_geotiff(tmp_path / "b.tif", h[:, 150:].copy(), tr * Affine.translation(150, 0))
    whole = write_geotiff(tmp_path / "c.tif", h, tr)
    w, n = tr * (100 + fraction, 50 + fraction)
    e, s = tr * (200 + fraction, 150 + fraction)
    one = Terrain.from_file(whole, bounds=(w, s, e, n))
    t = Terrain.from_files([left, right], bounds=(w, s, e, n))
    if fraction == 0.0:
        np.testing.assert_array_equal(t.heights, h[49:151, 99:201])
    assert t.transform.almost_equals(one.transform, 1e-9)
    np.testing.assert_array_equal(t.heights, one.heights)
    with pytest.raises(ValueError, match="overlap"):
        Terrain.from_files([left, right], bounds=(10.0, 10.0, 11.0, 11.0))


def slope_tile(path, west, south, cols, lon_width=0.1, rows=360):
    """A 0.1 degree high tile whose height is a plane in longitude and latitude."""
    dx, dy = lon_width / cols, 0.1 / rows
    lon = west + (np.arange(cols) + 0.5) * dx
    lat = south + 0.1 - (np.arange(rows) + 0.5) * dy
    h = (36000 * (lon[None, :] - 10) + 5000 * (lat[:, None] - 50)).astype(np.float32)
    return write_geotiff(path, h, Affine(dx, 0, west, 0, -dy, south + 0.1))


@pytest.mark.parametrize("order", [(0, 1, 2), (2, 1, 0), (1, 0, 2)])
def test_from_files_with_different_spacings(tmp_path, order):
    # Like Copernicus and DTED tiles at 50 degrees: the northern tiles have a
    # larger longitude spacing. The mosaic of a plane must be the same plane.
    paths = [
        slope_tile(tmp_path / "south.tif", 10.0, 49.9, cols=720, lon_width=0.2),
        slope_tile(tmp_path / "north_west.tif", 10.0, 50.0, cols=240),
        slope_tile(tmp_path / "north_east.tif", 10.1, 50.0, cols=240),
    ]
    t = Terrain.from_files([paths[k] for k in order])
    assert t.shape == (720, 720)  # the finest spacing
    rng = np.random.default_rng(1)
    lon, lat = rng.uniform(10.001, 10.199, 5000), rng.uniform(49.901, 50.099, 5000)
    expected = 36000 * (lon - 10) + 5000 * (lat - 50)
    np.testing.assert_allclose(t.height_at(lat, lon), expected, rtol=0, atol=0.01)


def test_mosaic_plan_without_datasets():
    # The fine tile sets the output resolution. Two coarse tiles meet
    # inside the requested window, with the fine tile between them in order.
    y = _Axis(10, -2, 5)
    tiles = [
        _Tile(_Axis(0, 2, 3), y, 0),
        _Tile(_Axis(0, 1, 10), _Axis(10, -1, 10), 1),
        _Tile(_Axis(6, 2, 2), y, 2),
    ]
    plan = _plan_mosaic(tiles, (3, 3, 7, 7))
    assert plan.shape == (6, 6)
    assert plan.transform == Affine(1, 0, 2, 0, -1, 8)
    coarse, fine = plan.groups
    assert fine.priority == 1 and fine.samples is None
    assert fine.reads[0].window == (2, 2, 6, 6)
    assert coarse.priority is None
    assert coarse.samples == (_Axis(0.75, 0.5, 6),) * 2
    assert [read.order for read in coarse.reads] == [0, 2]
    assert coarse.reads[1].window == (0, 0, 2, 5)
    assert coarse.reads[1].region == (slice(0, 5), slice(3, 5))


def test_mosaic_preserves_source_order(tmp_path):
    tr = Affine(0.01, 0, 0, 0, -0.01, 1)
    h = np.full((10, 10), 100, np.float32)
    h[3:7, 3:7] = np.nan
    first = write_geotiff(tmp_path / "first.tif", h, tr)
    coarse = np.full((5, 5), 200, np.float32)
    second = write_geotiff(tmp_path / "second.tif", coarse, tr * Affine.scale(2))
    third = write_geotiff(tmp_path / "third.tif", np.full_like(h, 300), tr)
    t = Terrain.from_files([first, second, third])
    np.testing.assert_array_equal(t.heights, np.where(np.isnan(h), 200, h))
    assert Terrain.from_files([first, third, second]).heights[5, 5] == 300


def test_mosaic_resampled_priority_uses_only_required_posts(tmp_path):
    # The first coarse tile has a hole. The fine tile must win anywhere
    # interpolation would need even one post from the last coarse tile.
    tr = Affine(0.01, 0, 0, 0, -0.01, 1)
    h = np.full((5, 5), 100, np.float32)
    h[2, 2] = np.nan
    first = write_geotiff(tmp_path / "a.tif", h, tr * Affine.scale(3))
    fine = write_geotiff(tmp_path / "b.tif", np.full((15, 15), 200, np.float32), tr)
    last = write_geotiff(tmp_path / "c.tif", np.full_like(h, 300), tr * Affine.scale(3))
    expected = Terrain.from_files([first, fine])
    actual = Terrain.from_files([first, fine, last])
    np.testing.assert_array_equal(actual.heights, expected.heights)
    assert actual.heights[7, 4] == 100  # exact post next to the hole
    assert actual.heights[7, 5] == 200  # interpolation would touch the hole


def test_mosaic_skips_nonfinite_posts(tmp_path):
    tr = Affine(0.01, 0, 0, 0, -0.01, 1)
    h = np.array([[100, np.inf], [-np.inf, np.nan]], np.float32)
    first = write_geotiff(tmp_path / "first.tif", h, tr)
    second = write_geotiff(tmp_path / "second.tif", np.full_like(h, 200), tr)
    t = Terrain.from_files([first, second])
    np.testing.assert_array_equal(t.heights, [[100, 200], [200, 200]])


def test_from_files_resampling_keeps_holes(tmp_path):
    # A coarse tile with one nodata post, in a mosaic with a finer tile.
    h = np.full((20, 20), 100.0, np.float32)
    h[10, 10] = -9999
    coarse = write_geotiff(tmp_path / "a.tif", h, Affine(0.02, 0, 0, 0, -0.01, 1), nodata=-9999)
    fine = write_geotiff(
        tmp_path / "b.tif", np.full((20, 40), 100.0, np.float32), Affine(0.01, 0, 0, 0, -0.01, 0.8)
    )
    one, t = Terrain.from_file(coarse), Terrain.from_files([fine, coarse])
    assert t.shape == (40, 40)
    # The cells around the post are holes, and only those.
    holes = np.isnan(t.heights)
    rows, cols = np.nonzero(holes)
    assert set(rows) == {10} and holes.sum() == 4
    lon, lat = t.grid_to_lonlat(cols, rows)
    assert np.isnan(one.height_at(lat, lon)).all()


def test_geometry_without_elevations():
    geometry = _GridGeometry((30, 50), utm_transform(30, 50, 10), CRS.from_epsg(32613))
    x, y = np.array([1, 25, 48]), np.array([1, 15, 28])
    lon, lat = geometry.grid_to_lonlat(x, y)
    np.testing.assert_allclose(geometry.lonlat_to_grid(lon, lat), (x, y), atol=1e-8)
    params, lut_x, lut_y = geometry.grid_mapping(lut_step=5, lut_max_size=9)
    assert lut_x.shape == lut_y.shape == (7, 9)
    assert all(not a.flags.writeable for a in (params, lut_x, lut_y))
    center, radius = geometry.bounding_sphere(-100, 1000)
    points = ecef_reference(lat, lon, [-100, 500, 1000])
    assert np.all(np.linalg.norm(points - center, axis=-1) <= radius)


def test_bounds_of_a_raster_that_holds_a_pole():
    w, s, e, n = polar_terrain(200).bounds_wgs84()
    assert (w, e, n) == (-180.0, 180.0, 90.0) and 89.8 < s < 89.9
    w, s, e, n = polar_terrain(200, crs="EPSG:3031").bounds_wgs84()
    assert (w, s, e) == (-180.0, -90.0, 180.0) and -89.9 < n < -89.8


def test_cylindrical_raster_at_a_pole_uses_the_lonlat_lattice():
    # The pole is a line in this CRS (EASE-Grid 2.0 Global), not a point.
    h = np.full((100, 100), 10.0, np.float32)
    t = Terrain.from_array(h, Affine(1000, 0, 0, 0, -1000, 7314540), "EPSG:6933")
    params, _, _ = t.grid_mapping()
    assert params[P_POLE] == 0


@pytest.mark.parametrize("make", ["wgs84", "utm", "pole", "near_pole", "antimeridian", "global"])
def test_bounding_sphere_holds_the_terrain(make, hills_terrain):
    def wgs84(rows, cols, res, west, north):
        h = np.random.default_rng(1).uniform(-400, 8000, (rows, cols)).astype(np.float32)
        return Terrain.from_array(h, Affine(res, 0, west, 0, -res, north))

    ter = {
        "wgs84": lambda: hills_terrain,
        "utm": lambda: utm_terrain(300),
        "pole": lambda: polar_terrain(200),
        "near_pole": lambda: polar_terrain(200, spacing=1000.0, center=(150e3, -60e3)),
        "antimeridian": lambda: wgs84(200, 300, 0.01, 178.5, -10.0),
        "global": lambda: wgs84(180, 360, 1.0, -180.0, 90.0),
    }[make]()
    center, radius = ter.bounding_sphere()
    assert not center.flags.writeable

    # Random points over the raster and its corners, at the lowest and highest terrain.
    rng = np.random.default_rng(2)
    rows, cols = ter.shape
    gx = np.r_[rng.uniform(0, cols - 1, 20000), 0, 0, cols - 1, cols - 1]
    gy = np.r_[rng.uniform(0, rows - 1, 20000), 0, rows - 1, 0, rows - 1]
    lon, lat = ter.grid_to_lonlat(gx, gy)
    points = np.stack([ecef_reference(lat, lon, h) for h in (ter.h_min, ter.h_max)])
    far = np.linalg.norm(points - center, axis=-1).max()
    assert far <= radius < 1.05 * far
