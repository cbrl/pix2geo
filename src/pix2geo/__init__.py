"""Find the point on a terrain model that a camera pixel sees.

Example
-------
>>> from pix2geo import CameraIntrinsics, CameraPose, Geolocator, Terrain
>>> cam = CameraIntrinsics.from_fov(1920, 1080, hfov=60)
>>> pose = CameraPose.from_euler(46.85, -121.76, 4500.0, yaw=45, pitch=-30, roll=0)
>>> terrain = Terrain.from_file("dem.tif", geoid="egm96")  # doctest: +SKIP
>>> geo = Geolocator(terrain)                              # doctest: +SKIP
>>> res = geo.pixel_to_geo(cam, pose, (960, 540))          # doctest: +SKIP
>>> if res.hit:                                            # doctest: +SKIP
...     print(float(res.lat), float(res.lon), float(res.alt))
"""

from ._geodesy import ray_ellipsoid_intersection
from .backends import Backend, BackendUnavailableError, RayOutput, available_backends, get_backend
from .camera import CameraIntrinsics, CameraModel
from .geoid import ConstantGeoid, GeoidModel, PyprojGeoid, RasterGeoid, resolve_geoid
from .geolocator import Geolocator, GeoResult, HitGeometry, pixel_to_geo
from .pose import CAMERA_TO_BODY, CameraPose, euler_rotation
from .quadtree import HeightPyramid
from .status import RayStatus
from .terrain import Terrain

__version__ = "0.1.0"

__all__ = [
    # Core pipeline
    "CameraIntrinsics",
    "CameraModel",
    "CameraPose",
    "GeoResult",
    "Geolocator",
    "HitGeometry",
    "RayStatus",
    "Terrain",
    "pixel_to_geo",
    # Orientation helpers
    "CAMERA_TO_BODY",
    "euler_rotation",
    # Geoid models
    "ConstantGeoid",
    "GeoidModel",
    "PyprojGeoid",
    "RasterGeoid",
    "resolve_geoid",
    # Backends
    "Backend",
    "BackendUnavailableError",
    "RayOutput",
    "available_backends",
    "get_backend",
    # Building blocks
    "HeightPyramid",
    "ray_ellipsoid_intersection",
]
