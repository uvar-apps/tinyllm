#!/usr/bin/env python3
"""Can one contiguous GPU buffer be backed by memory piece by piece, as it fills? (docs/07, C0, mechanism 1)

    DEV=KFD+AMD uv run python tools/ondemand_memory_probe.py [--reserve-gib 4] [--chunk-mib 256]

Gufo gives each session a full-context region of address space and maps memory into it as the session writes
(docs/07, section 3). tinygrad's KFD allocator reserves an address range with an anonymous PROT_NONE mapping and
asks KFD for memory at that address (`KFDIface.alloc`). This probe does the same by hand for pieces of one larger
reservation, and wraps the whole range in one tinygrad buffer:

1. Reserve --reserve-gib of address space; back its first two chunks.
2. Write both chunks with kernels and read them back, a kernel reading across the boundary included.
3. Back a third chunk later, write it, and check the first two are intact.
4. Release the middle chunk (its range stays reserved), check the others, back it again and use it.

Every kernel touches backed chunks only: a GPU access to an unmapped range faults on the GPU that drives the
display. GTT and VRAM use (amdgpu's sysfs counters) are printed after each step, with the time each backing and
release took. Run it with nothing else holding /dev/kfd.
"""

from __future__ import annotations

import argparse
import mmap
import sys
import time
from pathlib import Path

DRM = Path("/sys/class/drm/card0/device")


def used() -> str:
    def gib(name: str) -> float:
        try:
            return int((DRM / name).read_text()) / 2**30
        except OSError:
            return float("nan")

    return f"GTT {gib('mem_info_gtt_used'):.2f} GiB, VRAM {gib('mem_info_vram_used'):.2f} GiB"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reserve-gib", type=int, default=4)
    ap.add_argument("--chunk-mib", type=int, default=256)
    args = ap.parse_args()

    from tinyllm import device

    device.configure("amd")
    import numpy as np
    from tinygrad import Device, Tensor, dtypes
    from tinygrad.device import Buffer, BufferSpec, BufferStorage
    from tinygrad.runtime.autogen import kfd
    from tinygrad.runtime.ops_amd import KFDIface
    from tinygrad.runtime.support.system import MAP_FIXED, MAP_NORESERVE, FileIOInterface
    from tinygrad.uop.ops import UOp

    dev = Device[Device.DEFAULT]
    iface = dev.iface
    if not isinstance(iface, KFDIface):
        print(f"not on KFD ({type(iface).__name__}): run with DEV=KFD+AMD")
        return 2
    total, chunk = args.reserve_gib << 30, args.chunk_mib << 20
    n_chunks = total // chunk
    words = chunk // 4  # uint32 elements per chunk
    print(f"start: {used()}")

    t0 = time.perf_counter()
    base = FileIOInterface.anon_mmap(0, total, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE, 0)
    print(
        f"reserved {total >> 30} GiB of address space at {base:#x} "
        f"in {(time.perf_counter() - t0) * 1e3:.2f} ms: {used()}"
    )
    flags = (
        kfd.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
        | kfd.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
        | kfd.KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
        | kfd.KFD_IOC_ALLOC_MEM_FLAGS_VRAM
    )
    backed: dict[int, object] = {}

    def back(k: int) -> None:
        t = time.perf_counter()
        va = base + k * chunk
        mem = kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(
            iface.kfd, va_addr=va, size=chunk, gpu_id=iface.gpu_id, flags=flags, mmap_offset=0
        )
        got = iface.drm_fd.mmap(
            mem.va_addr, mem.size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, mem.mmap_offset
        )
        assert got == va == mem.va_addr, (hex(got), hex(va), hex(mem.va_addr))
        iface._map_handle(mem.handle)
        backed[k] = mem
        print(f"  backed chunk {k} in {(time.perf_counter() - t) * 1e3:.2f} ms: {used()}")

    def release(k: int) -> None:
        dev.synchronize()
        t = time.perf_counter()
        mem = backed.pop(k)
        iface._unmap_handle(mem.handle)  # type: ignore[attr-defined]
        kfd.AMDKFD_IOC_FREE_MEMORY_OF_GPU(iface.kfd, handle=mem.handle)  # type: ignore[attr-defined]
        # keep the range reserved: a PROT_NONE mapping over it again, as before it was backed
        va = base + k * chunk
        again = FileIOInterface.anon_mmap(
            va, chunk, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, 0
        )
        assert again == va, (hex(again), hex(va))
        print(f"  released chunk {k} in {(time.perf_counter() - t) * 1e3:.2f} ms (range still reserved): {used()}")

    # one tinygrad buffer over the whole reservation; tinygrad never frees memory it did not allocate
    buf = Buffer(Device.DEFAULT, total, options=BufferSpec(external_ptr=base), opaque=BufferStorage(base))
    whole = Tensor(UOp.from_buffer(buf, dtypes.uint32))

    def piece(k: int) -> Tensor:
        return whole[k * words : (k + 1) * words]

    def fill(k: int) -> None:
        piece(k).assign(Tensor.arange(words, dtype=dtypes.uint32) + k * words).realize()

    def check(k: int) -> bool:
        lo, hi = k * words, (k + 1) * words
        got = whole[lo:hi].sum(dtype=dtypes.uint64).item()
        want = sum(range(lo, hi)) % 2**64
        ends = whole[lo : lo + 4].numpy().tolist() + whole[hi - 4 : hi].numpy().tolist()
        ok = got == want and ends == [lo, lo + 1, lo + 2, lo + 3, hi - 4, hi - 3, hi - 2, hi - 1]
        print(f"  chunk {k}: sum {'ok' if got == want else f'WRONG {got} != {want}'}, ends {ends}")
        return ok

    ok = True
    print("1. back chunks 0 and 1")
    back(0)
    back(1)
    print("2. write both, read them back and across their boundary")
    fill(0)
    fill(1)
    ok &= check(0) and check(1)
    edge = whole[words - 8 : words + 8].numpy()
    want = np.arange(words - 8, words + 8, dtype=np.uint32)
    print(f"  across the boundary: {'ok' if np.array_equal(edge, want) else f'WRONG {edge.tolist()}'}")
    ok &= bool(np.array_equal(edge, want))
    print("3. back chunk 2 later, write it; chunks 0 and 1 intact")
    back(2)
    fill(2)
    ok &= check(2) and check(0) and check(1)
    print("4. release chunk 1, chunks 0 and 2 intact; back it again and use it")
    release(1)
    ok &= check(0) and check(2)
    back(1)
    fill(1)
    ok &= check(1)
    span = whole[words - 4 : 2 * words + 4].sum(dtype=dtypes.uint64).item()
    want_span = sum(range(words - 4, 2 * words + 4)) % 2**64
    print(f"  a kernel over chunks 0 to 2's boundaries: {'ok' if span == want_span else 'WRONG'}")
    ok &= span == want_span
    print(f"unbacked chunks left untouched: {n_chunks - len(backed)} of {n_chunks}")
    for k in sorted(backed):
        release(k)
    print(f"end: {used()}")
    print("RESULT:", "every check passed" if ok else "A CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
