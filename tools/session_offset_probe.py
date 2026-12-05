#!/usr/bin/env python3
"""A session index into a region of the real size: do the kernels' offsets go past 2^31 and 2^32 elements?
(docs/07, C0, probe 1 at full size)

    DEV=KFD+AMD uv run python tools/session_offset_probe.py --programs DIR   # builds and saves
    DEV=KFD+AMD uv run python tools/session_offset_probe.py --programs DIR   # again: restores in a new process

`session_index_probe.py` ran a region of 512 MiB, whose offsets all fit in 32 bits. A pool of sessions at Qwen4's
native context does not: 8 sessions x 1,048,576 positions x 1,216 half values (about one attention layer's keys and
values) is 10.2 billion elements, 20 GB. This reserves that much address space and backs only the 2 MiB pieces
around five runs of 8 positions: session 0's first positions, the last session's last, and the rows on either side
of 2^31, 2^32 and 2^33 elements (2^31 elements of half values are 2^32 bytes).

The program is session_index_probe.py's "index custom": a kernel writes a row at (session, position), a second
reads that session's last 4 rows, both given the whole region and the session and position as bound values. Its
first two calls (one run, one capture) are at session 0's first positions, where a 32-bit and a 64-bit offset are
the same address. Before any call reaches further, the compiled kernels' source must show the session's term of the
address computed in 64 bits (tinygrad commits an index to int32 only when its bounds fit); otherwise the probe stops:
a wrapped offset would land outside the region, on the GPU that drives the display. --source writes that source and
stops there.

Each row read back is checked twice: by the kernel's own read, and on the host, straight from the backed memory at
the address the row must have (the pieces are mapped into this process). A second run with the same --programs
restores the program into a new region at another address, partly backed in the same way.
"""

from __future__ import annotations

import argparse
import ctypes
import functools
import mmap
import re
import sys
from pathlib import Path
from typing import Any

WARP = 32


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--programs", type=Path, required=True, help="a scratch directory for the saved programs")
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--positions", type=int, default=1 << 20)
    ap.add_argument("--dim", type=int, default=1216)
    ap.add_argument("--piece-mib", type=int, default=2)
    ap.add_argument("--source", type=Path, default=None, help="write the kernels' source here, and stop there")
    args = ap.parse_args()

    from tinyllm import device

    device.configure("amd")
    import numpy as np
    from tinygrad import Device, Tensor, TinyJit, dtypes
    from tinygrad.device import Buffer, BufferSpec, BufferStorage
    from tinygrad.engine import realize as tg_realize
    from tinygrad.llm.kernels.amd import _unbind
    from tinygrad.runtime.autogen import kfd
    from tinygrad.runtime.ops_amd import KFDIface
    from tinygrad.runtime.support.system import MAP_FIXED, MAP_NORESERVE, FileIOInterface
    from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp

    from tinyllm.tg import synchronize
    from tinyllm.tg.programs import Programs

    dev = Device[Device.DEFAULT]
    iface = dev.iface
    if not isinstance(iface, KFDIface):
        print(f"not on KFD ({type(iface).__name__}): run with DEV=KFD+AMD")
        return 2
    S, P, D = args.sessions, args.positions, args.dim
    row_bytes, piece = D * 2, args.piece_mib << 20
    total = S * P * row_bytes
    elements = S * P * D

    # five runs of 8 positions: (session, first position), none crossing a session's end
    def run_at(element: int) -> tuple[int, int]:
        row = element // D - 4  # the run's rows 4 and 5 hold element `element`
        return row // P, row % P

    runs = [(0, 0), *(run_at(1 << b) for b in (31, 32, 33) if (1 << b) < elements), (S - 1, P - 8)]
    assert all(p + 8 <= P for _, p in runs)

    # ---- the region: reserved whole, backed only around the runs (and the 3 rows a read may reach before one) ----
    base = FileIOInterface.anon_mmap(0, total, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE, 0)
    flags = (
        kfd.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
        | kfd.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
        | kfd.KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
        | kfd.KFD_IOC_ALLOC_MEM_FLAGS_VRAM
    )
    pieces: set[int] = set()
    for s, p in runs:
        first, end = (s * P + max(p - 3, 0)) * row_bytes, (s * P + p + 8) * row_bytes
        pieces.update(range(first // piece, (end - 1) // piece + 1))
    for k in sorted(pieces):
        va, size = base + k * piece, min(piece, total - k * piece)
        mem = kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(
            iface.kfd, va_addr=va, size=size, gpu_id=iface.gpu_id, flags=flags, mmap_offset=0
        )
        got = iface.drm_fd.mmap(
            mem.va_addr, mem.size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, mem.mmap_offset
        )
        assert got == va == mem.va_addr
        iface._map_handle(mem.handle)
    print(
        f"region: {S} sessions x {P} positions x {D} half = {elements / 1e9:.2f} billion elements, "
        f"{total / 2**30:.1f} GiB of address space at {base:#x}; {len(pieces)} pieces of {args.piece_mib} MiB backed"
    )
    for s, p in runs:
        lo, hi = (s * P + p) * D, (s * P + p + 8) * D
        print(f"  run: session {s}, positions {p}-{p + 7}: elements {lo:,} to {hi - 1:,}")

    class Root:  # what a session holds, for the program cache to find its buffers by
        def __init__(self) -> None:
            buf = Buffer(Device.DEFAULT, total, options=BufferSpec(external_ptr=base), opaque=BufferStorage(base))
            self.cache = Tensor(UOp.from_buffer(buf, dtypes.half)).reshape(S, P, D)

    root = Root()
    programs = Programs(root, args.programs)
    programs.identify("session-offset-probe", [Path(__file__)], {"sessions": S, "positions": P, "dim": D})

    def _bound(t: Tensor, *values: Any) -> Tensor:
        symbolic = [v for v in values if isinstance(v, UOp)]
        return Tensor(t.uop.after(*symbolic)) if symbolic else t

    def _write(cache: UOp, x: UOp, sess: Any, pos: Any) -> UOp:
        sess, pos = _unbind(sess), _unbind(pos)
        g, lane = UOp.range(D // WARP, 0, AxisType.GLOBAL), UOp.range(WARP, 1, AxisType.LOCAL)
        d = g * WARP + lane
        store = cache[sess, pos, d].store(x[0, d].load())
        return store.end(lane, g).sink(arg=KernelInfo(name="probe_write", opts_to_apply=()))

    def _read(out: UOp, cache: UOp, sess: Any, pos: Any) -> UOp:
        sess, pos = _unbind(sess), _unbind(pos)
        k = UOp.range(4, 0, AxisType.GLOBAL)
        g, lane = UOp.range(D // WARP, 1, AxisType.GLOBAL), UOp.range(WARP, 2, AxisType.LOCAL)
        d = g * WARP + lane
        ok = k < pos + 1
        v = cache[sess, ok.where(pos - k, 0), d].load().cast(dtypes.float32)
        store = out[k, d].store(ok.where(v, v.const_like(0.0)))
        return store.end(lane, g, k).sink(arg=KernelInfo(name="probe_read4", opts_to_apply=()))

    def index_custom(x: Tensor, sess: Any, pos: Any) -> Tensor:
        fxn = functools.partial(_write, sess=sess, pos=pos)
        cache = Tensor.custom_kernel(root.cache, _bound(x, sess, pos), fxn=fxn)[0]
        out = Tensor.empty(4, D, dtype=dtypes.float32)
        return Tensor.custom_kernel(out, _bound(cache, sess, pos), fxn=functools.partial(_read, sess=sess, pos=pos))[0]

    program = programs.jit("index custom", index_custom)
    restored = programs.restore()
    print(f"programs: {f'restored {programs.loaded} from {programs.path}' if restored else programs.note}")

    sess_v, pos_v = UOp.variable("sess", 0, S - 1), UOp.variable("pos", 0, P - 1)
    rng = np.random.default_rng(1)
    written: dict[tuple[int, int], np.ndarray] = {}
    failures: list[str] = []

    def call(s: int, p: int, first: int, fn: Any = program) -> None:
        row = rng.integers(-8, 9, size=(1, D)).astype(np.float16)
        written[(s, p)] = row[0]
        out = fn(Tensor(row).realize(), sess_v.bind(s), pos_v.bind(p)).numpy()
        for k in range(4):
            if p - k >= first and not np.array_equal(out[k], written[(s, p - k)].astype(np.float32)):
                failures.append(f"kernel read: session {s} position {p - k} (call at {p})")
        synchronize()
        host = np.ctypeslib.as_array((ctypes.c_uint16 * D).from_address(base + (s * P + p) * row_bytes))
        if not np.array_equal(host.view(np.float16), row[0]):
            failures.append(f"host read: session {s} position {p} is not at its address")

    # ---- the offsets' width, from the kernels' source as tinygrad compiles them for a program ----
    sources: list[str] = []
    original = tg_realize.hcq_compile

    def hcq_compile(linear: UOp, input_uops: Any, profile: bool, cache: bool = False) -> UOp:
        if input_uops is not None and not cache:
            for c in linear.src:
                c = c.without_after
                if c.op is Ops.CALL:
                    sources.extend(u.arg for u in c.body.toposort() if u.op is Ops.SOURCE)
        return original(linear, input_uops, profile, cache=cache)

    tg_realize.hcq_compile = hcq_compile
    # the same function captured apart from the saved program (whose source a restored one does not keep): a run,
    # then the capture, at session 0's first positions, where 32- and 64-bit offsets are the same address
    check = TinyJit(index_custom)
    s0, p0 = runs[0]
    for p in (p0, p0 + 1):
        call(s0, p, p0, check)
    tg_realize.hcq_compile = original
    if args.source is not None:
        args.source.write_text("\n\n".join(sources))
        print(f"{len(sources)} kernel sources written to {args.source}")
        return 0
    checks = []
    for src in sources:
        name = re.search(r"probe_\w+", src)
        lines = [ln.strip() for ln in src.splitlines() if "long" in ln and "typedef" not in ln]
        # the session's term of the address widened before its multiply: ((long)(dataN_))*<elements a session>l
        checks.append(bool(re.search(rf"\(\(long\)\(data\d+_\)\)\*{P * D}l", src)))
        print(f"  {name.group(0) if name else 'kernel'}: session term in 64 bits {'yes' if checks[-1] else 'NO'}")
        for ln in lines[:8]:
            print(f"      {ln[:160]}")
    wide = len(checks) >= 2 and all(checks)
    if not wide:
        print(f"RESULT: stopped before any offset past 2^31: {len(sources)} kernel sources, 64-bit: {wide}")
        return 1

    for s, p in runs:  # the saved program's own first calls (a run, a capture) come first, at session 0
        start = p if (s, p) != (s0, p0) else p0 + 2
        for q in range(start, p + 8):
            call(s, q, p)
    print(f"saved program: {'restored' if 'index custom' in programs.loaded else 'captured'}")
    print(f"rows written and checked: {len(written)} in {len(runs)} runs")
    for f in failures[:10]:
        print("   ", f)
    if not restored:
        saved = programs.save()
        print(f"saved: {saved} {programs.note} ({programs.bytes >> 10} KiB)")
    print("RESULT:", "every check passed" if not failures else f"{len(failures)} CHECKS FAILED")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
