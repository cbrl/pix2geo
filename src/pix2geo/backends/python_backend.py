"""Run the shared kernel in plain Python.

This backend is always available. Use it for small batches or to check
the results of the compiled backends.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._kernel_data import RayLimits, RayOutput
from .._typing import FloatArray
from ._kernel import build_kernels, run_cpu_kernel

if TYPE_CHECKING:
    from ..terrain import Terrain

kernels = build_kernels()


def trace_rays(
    terrain: Terrain,
    orig: FloatArray,
    dirs: FloatArray,
    limits: RayLimits,
) -> RayOutput:
    """Run the kernel. See :meth:`pix2geo.backends.Backend.trace_rays`."""
    return run_cpu_kernel(kernels.trace_rays, terrain, orig, dirs, limits)
