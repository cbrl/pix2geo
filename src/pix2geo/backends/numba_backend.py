"""Compile the shared ray tracer for parallel execution on the CPU.

This module requires Numba. Its disk cache lets later runs reuse
compiled code.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, cast

import numba

from .._kernel_data import RayLimits, RayOutput
from .._typing import FloatArray
from ._kernel import _F, Decorator, build_kernels, run_cpu_kernel

if TYPE_CHECKING:
    from ..terrain import Terrain


def _compile(func: _F) -> _F:
    # Inline trace_ray to avoid passing all five output views through a
    # function call per ray. Keep write_ray separate for correct prange
    # stores. The other three helpers run in the inner segment loop.
    inline = func.__name__ in ("trace_ray", "bend_step", "split_at_wrap", "trace_piece")
    jit = cast(
        Decorator, numba.njit(cache=True, nogil=True, inline="always" if inline else "never")
    )
    return jit(func)


# Numba checks only the date and the size of _kernel.py before it uses the
# cache. Delete the .nbi and .nbc files when making outside changes that affect
# the kernel.
kernels = build_kernels(
    _compile,
    cast(Decorator, numba.njit(cache=True, nogil=True, parallel=True)),
    cast(Callable[[int], Iterable[int]], numba.prange),
)

# Rays near the horizon cost far more than steep rays. Small chunks balance
# this load between the threads.
CHUNK_SIZE = 64

_LOCK = threading.Lock()


def _kernel_lock() -> AbstractContextManager[Any]:
    """Serialize kernel calls when Numba uses its workqueue threading layer.

    Without TBB or OpenMP, Numba can fall back to workqueue. Overlapping
    parallel calls on that layer can abort the process. This lock covers
    only calls through pix2geo.
    """
    # Numba chooses the layer in the first parallel call. Before that, it can be
    # any of them.
    try:
        layer = numba.threading_layer()
    except ValueError:
        return _LOCK

    return _LOCK if layer == "workqueue" else nullcontext()


def trace_rays(
    terrain: Terrain,
    orig: FloatArray,
    dirs: FloatArray,
    limits: RayLimits,
) -> RayOutput:
    """Run the kernel. See :meth:`pix2geo.backends.Backend.trace_rays`."""
    with _kernel_lock(), numba.parallel_chunksize(CHUNK_SIZE):
        return run_cpu_kernel(kernels.trace_rays, terrain, orig, dirs, limits)
