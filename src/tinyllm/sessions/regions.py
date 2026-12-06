"""Tensors whose memory is reserved as address space and backed as positions are written (docs/07, 13.2 and 14.5).

A session's attention caches and indexer keys are sized by the native context: 24.75 KiB a position on Qwen4, 26 GiB
at 1,048,576 positions. A `Region` holds such a tensor in address space reserved for all of it, and backs memory
(KFD's allocation at a fixed address, as tinygrad's own allocator does for every buffer) only for its first
positions. A cache's positions are not its outermost axis: `cache_kv` is (k and v, rows, KV heads, positions, head
dim). Each index of the axes before the positions is one contiguous range, so backing positions 0..n backs the start
of every range. Ranges and their backed parts start and end on 2 MiB.

Two rules come with this (13.2):
- no kernel reads or writes an unbacked position: the fault would be on the GPU that drives the display. Callers
  back positions before the calls that reach them (`tinyllm.sessions.Pool`).
- nothing touches a whole region: a region is never zeroed, copied or saved whole. Positions are zeroed as they are
  backed (`Region.back`), so that a session's caches hold what `Tensor.zeros` gives a new one.
"""

from __future__ import annotations

import math
import mmap
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tinygrad import Tensor

PIECE = 2 << 20  # the GPU's large page: reservations, ranges and their backed parts start and end on it


class Kfd:
    """Address space on tinygrad's AMD device under KFD, reserved, backed and released by hand."""

    def __init__(self, device: str) -> None:
        from tinygrad import Device
        from tinygrad.runtime.ops_amd import KFDIface

        self.device = device
        self.iface = Device[device].iface
        if not isinstance(self.iface, KFDIface):
            raise RuntimeError(f"memory backed on demand needs KFD (DEV=KFD+AMD), not {type(self.iface).__name__}")

    def reserve(self, size: int) -> int:
        """`size` bytes of address space, unbacked, starting on a PIECE."""
        from tinygrad.runtime.support.system import MAP_NORESERVE, FileIOInterface

        raw = FileIOInterface.anon_mmap(0, size + PIECE, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE, 0)
        base = -(-raw // PIECE) * PIECE
        if base > raw:
            FileIOInterface.munmap(raw, base - raw)
        if raw + PIECE > base:
            FileIOInterface.munmap(base + size, raw + PIECE - base)
        return int(base)

    def back(self, va: int, size: int) -> Any:
        """Memory for [va, va + size), mapped for the GPU (and the host, as tinygrad maps its buffers). Raises
        MemoryError when KFD has none."""
        import errno

        from tinygrad.runtime.autogen import kfd
        from tinygrad.runtime.support.system import MAP_FIXED

        flags = (
            kfd.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
            | kfd.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
            | kfd.KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
            | kfd.KFD_IOC_ALLOC_MEM_FLAGS_VRAM
        )  # as `KFDIface.alloc` for a device buffer
        iface = self.iface
        try:
            mem = kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(
                iface.kfd, va_addr=va, size=size, gpu_id=iface.gpu_id, flags=flags, mmap_offset=0
            )
        except OSError as e:
            if e.errno == errno.ENOMEM:
                raise MemoryError(f"KFD has no {size} bytes") from e
            raise
        got = iface.drm_fd.mmap(
            mem.va_addr, mem.size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, mem.mmap_offset
        )
        if not got == va == mem.va_addr:
            raise RuntimeError(f"KFD mapped {mem.va_addr:#x} (host {got:#x}) for {va:#x}")
        iface._map_handle(mem.handle)
        return mem

    def release(self, va: int, size: int, mem: Any) -> None:
        """Free what `back` gave; the range stays reserved. The GPU must be done with it."""
        from tinygrad.runtime.autogen import kfd
        from tinygrad.runtime.support.system import MAP_FIXED, MAP_NORESERVE, FileIOInterface

        self.iface._unmap_handle(mem.handle)
        kfd.AMDKFD_IOC_FREE_MEMORY_OF_GPU(self.iface.kfd, handle=mem.handle)
        flags = mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED
        again = FileIOInterface.anon_mmap(va, size, 0, flags, 0)
        if again != va:
            raise RuntimeError(f"the range at {va:#x} could not be reserved again")


class Region:
    """A tensor of `shape` and `dtype` in reserved address space, backed from position 0 along `axis`.

    `back(n)` backs positions [backed, n) of every range and zeroes them; `release()` frees them all. `grain` is the
    least count of positions whose bytes are a whole number of PIECEs; `back` takes multiples of it."""

    def __init__(self, kfd: Kfd, shape: tuple[int, ...], dtype: Any, axis: int) -> None:
        from tinygrad import Tensor
        from tinygrad.device import Buffer, BufferSpec, BufferStorage
        from tinygrad.uop.ops import UOp

        self.kfd, self.shape, self.dtype, self.axis = kfd, tuple(int(s) for s in shape), dtype, axis
        self.outer = math.prod(self.shape[:axis])  # contiguous ranges
        self.length = self.shape[axis]  # positions
        self.inner = math.prod(self.shape[axis + 1 :]) * dtype.itemsize  # bytes a position takes in each range
        self.stride = self.length * self.inner
        if self.stride % PIECE:
            raise ValueError(f"a range of {self.stride} bytes does not end on {PIECE}")
        self.grain = PIECE // math.gcd(PIECE, self.inner)
        self.nbytes = self.outer * self.stride
        self.base = kfd.reserve(self.nbytes)
        buf = Buffer(
            kfd.device, self.nbytes, opaque=BufferStorage(self.base), options=BufferSpec(external_ptr=self.base)
        )
        self.tensor: Tensor = Tensor(UOp.from_buffer(buf, dtype)).reshape(self.shape)
        self.backed = 0  # positions backed in every range
        self._mems: list[tuple[int, int, Any]] = []  # (address, bytes, KFD's memory), in the order backed
        self._zero: Any = None

    @property
    def bytes_per_position(self) -> int:
        return int(self.outer * self.inner)

    def back(self, n: int, zero_unit: int) -> None:
        """Back and zero positions [backed, n). `n` is a multiple of `grain` (or the length), and the new positions
        a multiple of `zero_unit`. On MemoryError the region is as it was."""
        if n <= self.backed:
            return
        if n > self.length or (n % self.grain and n != self.length) or (n - self.backed) % zero_unit:
            raise ValueError(f"cannot back {n} positions (grain {self.grain}, zeroed {zero_unit} at a time)")
        lo, hi = self.backed * self.inner, n * self.inner
        made: list[tuple[int, int, Any]] = []
        try:
            for o in range(self.outer):
                va = self.base + o * self.stride + lo
                made.append((va, hi - lo, self.kfd.back(va, hi - lo)))
        except MemoryError:
            for va, size, mem in reversed(made):
                self.kfd.release(va, size, mem)
            raise
        self._mems += made
        start, self.backed = self.backed, n
        for at in range(start, n, zero_unit):
            self._zero_at(at, zero_unit)

    def release(self) -> None:
        """Free every backed position (the GPU must be done with them)."""
        for va, size, mem in reversed(self._mems):
            self.kfd.release(va, size, mem)
        self._mems, self.backed = [], 0

    def _zero_at(self, at: int, unit: int) -> None:
        if self._zero is None or self._zero[0] != unit:
            from tinygrad.uop.ops import UOp

            self._zero = (unit, UOp.variable("region_at", 0, self.length - unit))
        zero(self.tensor, self.axis, at, unit, self._zero[1])


def zero(t: Tensor, axis: int, at: int, unit: int, variable: Any) -> None:
    """Zero positions [at, at + unit) of `t` along `axis`, in every range: one kernel, compiled once for the shape and
    `unit`, with the position bound to `variable` (a store into a view at a bound offset, as tinygrad's
    `_update_cache` writes a cache). It writes those positions only."""
    from tinygrad import Tensor

    bound = variable.bind(at)
    view = t.shrink(tuple((bound, bound + unit) if i == axis else None for i in range(t.ndim)))
    zeros = Tensor.zeros(*(unit if i == axis else s for i, s in enumerate(t.shape)), dtype=t.dtype, device=t.device)
    Tensor(t.uop.after(view.uop.store(zeros.uop))).realize()
