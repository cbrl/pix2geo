"""Numba backend. Compiles the shared kernel to parallel machine code.

Importing this module raises ``ImportError`` when Numba is not installed.
The compiled code is cached on disk, so only the first run pays the
compile time.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterable
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Any, cast

import numba

from .._typing import FloatArray, RayLimits
from ._kernel import Decorator, build_kernels, run_cpu_kernel

if TYPE_CHECKING:
    from ..terrain import Terrain

# Numba checks only the date and the size of _kernel.py before it uses the
# cache. Delete the .nbi and .nbc files when making outside changes that affect
# the kernel.
kernels = build_kernels(
    cast(Decorator, numba.njit(cache=True, nogil=True)),
    cast(Decorator, numba.njit(cache=True, nogil=True, parallel=True)),
    cast(Callable[[int], Iterable[int]], numba.prange),
)

# Rays near the horizon cost far more than steep rays. Small chunks balance
# this load between the threads.
CHUNK_SIZE = 64

_LOCK = threading.Lock()


def _kernel_lock() -> AbstractContextManager[Any]:
    """The lock to hold during a kernel call, if needed.

    Numba's "workqueue" threading layer stops the whole process when two threads
    run parallel kernels at the same time. Numba uses it on systems without TBB
    and OpenMP. The other layers permit this.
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
) -> FloatArray:
    """Run the kernel. See :meth:`pix2geo.backends.Backend.trace_rays`."""
    with _kernel_lock(), numba.parallel_chunksize(CHUNK_SIZE):
        return run_cpu_kernel(kernels.trace_rays, terrain, orig, dirs, limits)
