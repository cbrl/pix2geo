"""Run the shared ray tracer on an NVIDIA GPU using Numba CUDA MLIR.

Each thread reuses a private traversal stack across rays. Only the quadtree
walk uses single precision. ECEF coordinates and geodetic math stay in double
precision.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._geodesy import WGS84_A
from .._kernel_data import (
    GridMapping,
    RayLimits,
    RayOutput,
    Surface,
    TerrainData,
    make_ray_limits,
)
from .._typing import FloatArray
from ..status import RayStatus
from ..terrain import Terrain
from ._kernel import Decorator, build_kernels, stack_size

if TYPE_CHECKING:
    # The MLIR package exposes CUDA intrinsics and driver functions dynamically.
    cuda: Any
else:
    from numba_cuda_mlir import cuda

_LOCK = threading.Lock()
_BLOCK = 128
# A signed int32 dimension needs at most 31 halvings to reach one cell.
# Local arrays require a compile-time size, including the leaf level.
_STACK_SIZE = stack_size(32)

_trace_ray = build_kernels(
    cast(Decorator, cuda.jit(device=True, lto=True)),
    real=np.float32,
    index=np.int32,
).trace_ray


@cuda.jit(lto=True)
def _trace_rays(
    terrain: TerrainData, limits: RayLimits, orig: FloatArray, dirs: FloatArray, out: RayOutput
) -> None:
    stack = cuda.local.array((_STACK_SIZE, 3), np.int32)
    for r in range(cuda.grid(1), dirs.shape[0], cuda.gridsize(1)):
        _trace_ray(terrain.surface, terrain.mapping, limits, orig, dirs, r, stack, out)


def _upload(terrain: TerrainData) -> TerrainData:
    """Keep flat pyramid offsets in int64 and narrow only the level shapes."""
    surface = terrain.surface
    shapes = surface.shapes
    if shapes.max() > np.iinfo(np.int32).max or stack_size(len(shapes)) > _STACK_SIZE:
        raise ValueError("terrain exceeds the CUDA traversal limits")
    return TerrainData(
        Surface(
            heights=cuda.to_device(surface.heights),
            pyramid=cuda.to_device(surface.pyramid),
            offsets=cuda.to_device(surface.offsets),
            shapes=cuda.to_device(shapes.astype(np.int32)),
        ),
        GridMapping(
            params=terrain.mapping.params,
            lut_x=cuda.to_device(terrain.mapping.lut_x),
            lut_y=cuda.to_device(terrain.mapping.lut_y),
        ),
    )


def _device_terrain(terrain: Terrain, device_id: int) -> TerrainData:
    """Upload the read-only terrain arrays once per device."""
    key = ("cuda", device_id)
    cached = terrain._device_cache.get(key)
    if cached is None:
        cached = _upload(TerrainData.from_terrain(terrain))
        terrain._device_cache[key] = cached
    return cached


def _launch(
    terrain: TerrainData, orig: FloatArray, dirs: FloatArray, limits: RayLimits
) -> RayOutput:
    # A grid spanning the device is enough even for large batches. Excess
    # threads on smaller batches exit without touching the output.
    device = cuda.get_current_device()
    blocks = device.MULTIPROCESSOR_COUNT * device.MAX_THREADS_PER_MULTIPROCESSOR // _BLOCK
    # Keep all fields in one allocation for a single transfer to the host.
    out = cuda.device_array((len(RayOutput._fields), len(dirs)), dtype=np.float64)
    # Scalars travel by value. Only the variable-length target distances
    # need device storage, including an empty array for ordinary rays.
    targets = cuda.to_device(limits.occlusion_distances)
    device_limits = limits._replace(occlusion_distances=targets)
    _trace_rays[blocks, _BLOCK](
        terrain, device_limits, cuda.to_device(orig), cuda.to_device(dirs), RayOutput(*out)
    )
    return RayOutput(*out.copy_to_host())


def check_usable() -> None:
    """Exercise device allocation, compilation, linking and execution before selection."""
    if not cuda.is_available():
        raise RuntimeError("no usable CUDA device or driver")
    # Trace a nadir ray onto one flat cell at the equator. Use the same
    # named inputs and scalar types as a real batch.
    terrain = Terrain.from_array(np.zeros((2, 2)), (0.01, 0, -0.01, 0, -0.01, 0.01))
    limits = make_ray_limits(terrain, None, 500.0)
    origin = np.array([[WGS84_A + 1000.0, 0.0, 0.0]])
    direction = np.array([[-1.0, 0.0, 0.0]])
    result = trace_rays(terrain, origin, direction, limits)
    if result.status[0] != RayStatus.HIT:
        raise RuntimeError("CUDA probe ray missed the test terrain")


def trace_rays(
    terrain: Terrain, orig: FloatArray, dirs: FloatArray, limits: RayLimits
) -> RayOutput:
    """Run one batch and wait for the result before releasing the device lock."""
    if len(dirs) == 0:
        return RayOutput.empty(0)
    with _LOCK:
        arrays = _device_terrain(terrain, cuda.get_current_device().id)
        return _launch(arrays, orig, dirs, limits)
