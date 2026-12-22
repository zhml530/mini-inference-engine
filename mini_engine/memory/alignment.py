"""Byte alignment helpers shared by the static planner and the dynamic arena."""
import numpy as np

ALIGN = 64  # bytes; a typical cache-line / SIMD-friendly boundary


def align(n):
    """Round ``n`` up to a multiple of ALIGN (zero-sized tensors still take one slot)."""
    return (max(1, n) + ALIGN - 1) // ALIGN * ALIGN


def aligned_region(n):
    """A uint8 buffer of ``n`` bytes whose start address is ALIGN-aligned."""
    raw = np.empty(n + ALIGN - 1, dtype=np.uint8)
    shift = (-raw.ctypes.data) % ALIGN
    return raw[shift:shift + n]
