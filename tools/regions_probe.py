#!/usr/bin/env python3
"""`tinyllm.sessions.regions` on the GPU, before a model uses it (docs/07, 14.5).

    DEV=KFD+AMD uv run python tools/regions_probe.py

1. The zero-fill writes its positions only: an ordinary tensor of cache_kv's shape at 65,536 positions, filled
   with ones, a slice zeroed at a bound offset; every position's sum is read back.
2. Regions of Qwen4's cache shapes at the native 1,048,576 positions (cache_kv: 4 ranges of 512 MiB; cache_kg: one
   of 256 MiB): back 32,768 positions, check they read zero, write a band of ones, back 65,536 more, check the band
   and the new positions, release, back again and check zeros; write past 32,768, give those positions back
   (`truncate`), back them again and check zeros. Every kernel reads backed positions only. New positions are
   zeroed as the pool zeroes them (`Zeroing`, one program a region here).
3. The cost of backing: one region backed by 16,384, 65,536 and 262,144 positions at a time (8, 32 and 128 MiB a
   range), each with its zeroing, and the GTT counter.
4. Reading a region against an ordinary buffer: a sum over 262,144 positions of cache_kv's shape, 5 times each.

Run it with nothing else holding /dev/kfd.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

DRM = Path("/sys/class/drm/card0/device")
MAX_CONTEXT = 1 << 20


def gtt() -> float:
    try:
        return int((DRM / "mem_info_gtt_used").read_text()) / 2**30
    except OSError:
        return float("nan")


def main() -> int:
    from tinyllm import device

    device.configure("amd")
    import numpy as np
    from tinygrad import Device, Tensor, dtypes
    from tinygrad.uop.ops import UOp

    from tinyllm.sessions import regions

    dev = Device.DEFAULT
    kfd = regions.Kfd(dev)
    ok = True
    zeroings: dict[tuple[int, int], regions.Zeroing] = {}

    def back(r: regions.Region, n: int, unit: int) -> None:
        """Back r to n positions and zero the new ones, as the pool does (one program a region and unit)."""
        start = r.backed
        r.back(n)
        zero = zeroings.setdefault((id(r), unit), regions.Zeroing([r], unit))
        for at in range(start, n, unit):
            zero(at)

    def per_position(t: Tensor, n: int, axis: int) -> np.ndarray:
        """Each of the first n positions' sum over the other axes (reads positions 0..n-1 only)."""
        view = t.shrink(tuple((0, n) if i == axis else None for i in range(t.ndim))).float()
        others = tuple(i for i in range(t.ndim) if i != axis)
        return view.sum(axis=others).numpy()

    print("1. the zero-fill writes its slice only")
    L, unit, at = 65536, 4096, 20480
    t = Tensor.ones(2, 1, 2, L, 256, dtype=dtypes.half).contiguous().realize()
    regions.zero(t, 3, at, unit, UOp.variable("probe_at", 0, L - unit))
    sums = per_position(t, L, 3)
    want = np.full(L, 2 * 2 * 256, dtype=np.float32)
    want[at : at + unit] = 0
    good = bool(np.array_equal(sums, want))
    print(f"  positions {at}..{at + unit - 1} zero, the other {L - unit} untouched: {'ok' if good else 'WRONG'}")
    ok &= good
    del t

    print(f"2. regions of Qwen4's shapes at {MAX_CONTEXT} positions; GTT {gtt():.2f} GiB")
    kv = regions.Region(kfd, (2, 1, 2, MAX_CONTEXT, 256), dtypes.half, 3)
    kg = regions.Region(kfd, (1, MAX_CONTEXT, 128), dtypes.half, 1)
    print(
        f"  reserved {kv.nbytes >> 20} + {kg.nbytes >> 20} MiB at {kv.base:#x}, {kg.base:#x}; grains {kv.grain}, "
        f"{kg.grain} positions; GTT {gtt():.2f} GiB"
    )
    step = 16384
    for r, axis, name in ((kv, 3, "cache_kv"), (kg, 1, "cache_kg")):
        t0 = time.perf_counter()
        back(r, 32768, step)
        Device[dev].synchronize()
        print(
            f"  {name}: backed and zeroed 32,768 positions in {(time.perf_counter() - t0) * 1e3:.1f} ms; "
            f"GTT {gtt():.2f} GiB"
        )
        s = per_position(r.tensor, 32768, axis)
        good = not s.any()
        print(f"    reads zero: {'ok' if good else 'WRONG'}")
        ok &= good
        # a band of ones at 30,000..30,099, written as the cache stores write
        band = Tensor.ones(*(100 if i == axis else d for i, d in enumerate(r.shape)), dtype=dtypes.half)
        view = r.tensor.shrink(tuple((30000, 30100) if i == axis else None for i in range(len(r.shape))))
        Tensor(r.tensor.uop.after(view.uop.store(band.uop))).realize()
        back(r, 98304, step)
        s = per_position(r.tensor, 98304, axis)
        per = int(np.prod(r.shape)) // r.length
        want = np.zeros(98304, dtype=np.float32)
        want[30000:30100] = per
        good = bool(np.array_equal(s, want))
        print(
            f"    a band written, 65,536 more backed: band kept, new positions zero: {'ok' if good else 'WRONG'}; "
            f"GTT {gtt():.2f} GiB"
        )
        ok &= good
        Device[dev].synchronize()
        t0 = time.perf_counter()
        r.release()
        print(f"    released in {(time.perf_counter() - t0) * 1e3:.1f} ms; GTT {gtt():.2f} GiB")
        back(r, 32768, step)
        s = per_position(r.tensor, 32768, axis)
        good = not s.any()
        print(f"    backed again, reads zero: {'ok' if good else 'WRONG'}")
        ok &= good
        # a band past 32,768 written, the positions past 32,768 given back (truncate) and backed again: zero
        back(r, 65536, step)
        far = r.tensor.shrink(tuple((40000, 40100) if i == axis else None for i in range(len(r.shape))))
        Tensor(r.tensor.uop.after(far.uop.store(band.uop))).realize()
        Device[dev].synchronize()
        r.truncate(32768)
        held = r.backed
        back(r, 65536, step)
        s = per_position(r.tensor, 65536, axis)
        good = held == 32768 and not s.any()
        print(f"    truncated to {held} and backed again: the band given back reads zero: {'ok' if good else 'WRONG'}")
        ok &= good
        Device[dev].synchronize()
        r.release()

    print("3. the cost of backing cache_kv's 4 ranges, by step")
    for size in (16384, 65536, 262144):
        times = []
        for _ in range(3):
            Device[dev].synchronize()
            t0 = time.perf_counter()
            back(kv, kv.backed + size, min(size, 65536))
            Device[dev].synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        print(
            f"  {size} positions ({size * kv.inner >> 20} MiB a range): "
            + ", ".join(f"{x:.1f}" for x in times)
            + f" ms; GTT {gtt():.2f} GiB"
        )
    n = kv.backed
    Device[dev].synchronize()
    t0 = time.perf_counter()
    kv.release()
    print(f"  released {n} positions in {(time.perf_counter() - t0) * 1e3:.1f} ms; GTT {gtt():.2f} GiB")

    print("4. reading a region against an ordinary buffer (262,144 positions of cache_kv's shape)")
    n = 262144
    back(kv, n, 65536)
    plain = Tensor.zeros(2, 1, 2, MAX_CONTEXT, 256, dtype=dtypes.half).contiguous().realize()
    for name, t in (("region", kv.tensor), ("ordinary", plain)):
        times = []
        for _ in range(6):
            Device[dev].synchronize()
            t0 = time.perf_counter()
            t.shrink((None, None, None, (0, n), None)).float().sum().realize()
            Device[dev].synchronize()
            times.append((time.perf_counter() - t0) * 1e3)
        print(f"  {name}: " + ", ".join(f"{x:.2f}" for x in times[1:]) + " ms")
    Device[dev].synchronize()
    kv.release()
    del plain
    print(f"end: GTT {gtt():.2f} GiB")
    print("RESULT:", "every check passed" if ok else "A CHECK FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
