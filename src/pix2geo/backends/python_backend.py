"""Run the shared kernel in plain Python.

This backend is always available. Use it for small batches or to check
the results of the compiled backends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._typing import FloatArray, RayLimits
from ._kernel import _F, build_kernels, run_cpu_kernel

if TYPE_CHECKING:
    from ..terrain import Terrain


def _identity(func: _F) -> _F:
    return func


kernels = build_kernels(_identity, _identity, range)


def trace_rays(
    terrain: Terrain,
    orig: FloatArray,
    dirs: FloatArray,
    limits: RayLimits,
) -> FloatArray:
    """Run the kernel. See :meth:`pix2geo.backends.Backend.trace_rays`."""
    return run_cpu_kernel(kernels.trace_rays, terrain, orig, dirs, limits)
