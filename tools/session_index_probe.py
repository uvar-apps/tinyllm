#!/usr/bin/env python3
"""Can a captured program reach one session's part of a buffer through an index bound per call, or take one
session's state as its arguments, and do both survive the program cache? (docs/07, C0, probe 1)

    DEV=KFD+AMD uv run python tools/session_index_probe.py --programs DIR   # builds and saves
    DEV=KFD+AMD uv run python tools/session_index_probe.py --programs DIR   # again: restores in a new process

A captured program addresses its buffers by fixed addresses, so sessions sharing programs need one of two things
(docs/07, section 6): a session index bound per call, as the position is now, into buffers that hold every
session; or each session's buffers passed as the program's arguments, as the state checkpoints' copies are now.
Three programs, run on --sessions sessions taking turns, each checked against a copy kept on the host:

1. "index custom": a custom kernel writes a row at (session, position) of one (sessions, positions, dim) half
   buffer, and a second reads that session's last 4 rows. The kernels get the whole buffer and the session and
   position as bound values (`_bound`, as `qsa` gets its first row), never a view of it.
2. "index shrink": the same write and read with tinygrad's own operations: a store into a view shrunk at the
   bound session and position (`_update_cache`'s way), and the sum of that session's rows 0 to the position.
3. "state args": every tensor of one session's state (61 tensors, 63 MiB, Qwen4's shapes) is an argument; the
   program updates each in place. The written state is read from the session's own tensors, and the program must
   not have made staging copies of its inputs (`CapturedJit._linears` holds only the key for no aliased input).

The (sessions, positions, dim) buffer is one demand-backed region (docs/07, section 5, mechanism 1): address space
reserved, then backed session by session, all of it before any kernel runs (a kernel reaching an unbacked page
faults on the GPU that drives the display). The programs are made through `tinyllm.tg.programs.Programs` with
--programs as its directory: the first run captures and saves them, a second run in a new process restores them
and must give the same results on a new region at another address. Calls touching a buffer as large as the
region would show as a copy in the list of each program's kernels and in its time per call.

Last, the host cost of tinygrad's argument handling (`_prepare_jit_inputs`) at 95 and 760 tensors (one Qwen4
session's state and caches; eight of them), idle and while the GPU has been busy for a while (the CPU clock drops
under sustained GPU load).
"""

from __future__ import annotations

import argparse
import functools
import mmap
import statistics
import sys
import time
from pathlib import Path
from typing import Any

WARP = 32
STATE_SHAPES = [(32, 128, 128)] * 30 + [(3, 8192)] * 31  # 61 tensors, about 63 MiB: Qwen4's per sequence


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--programs", type=Path, required=True, help="a scratch directory for the saved programs")
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--positions", type=int, default=131072)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--steps", type=int, default=32, help="calls per program while checking")
    ap.add_argument("--repeat", type=int, default=50, help="timed calls per program")
    ap.add_argument("--load-seconds", type=float, default=15.0, help="GPU load before the loaded host timing")
    args = ap.parse_args()

    from tinyllm import device

    device.configure("amd")
    import numpy as np
    from tinygrad import Device, Tensor, TinyJit, dtypes
    from tinygrad.device import Buffer, BufferSpec, BufferStorage
    from tinygrad.engine import realize as tg_realize
    from tinygrad.engine.jit import _prepare_jit_inputs
    from tinygrad.llm.kernels.amd import _unbind
    from tinygrad.runtime.autogen import kfd
    from tinygrad.runtime.ops_amd import KFDIface
    from tinygrad.runtime.support.hcq2 import unwrap_lane
    from tinygrad.runtime.support.system import MAP_FIXED, MAP_NORESERVE, FileIOInterface
    from tinygrad.uop.ops import AxisType, KernelInfo, Ops, UOp

    from tinyllm.tg import set_wait, synchronize
    from tinyllm.tg.programs import Programs

    dev = Device[Device.DEFAULT]
    iface = dev.iface
    if not isinstance(iface, KFDIface):
        print(f"not on KFD ({type(iface).__name__}): run with DEV=KFD+AMD")
        return 2
    S, P, D = args.sessions, args.positions, args.dim
    region = P * D * 2  # one session's part, half
    total = S * region

    # ---- what each captured program runs: its calls and the sizes of the buffers they get ----
    recorded: list[list[tuple[str, list[int]]]] = []
    original = tg_realize.hcq_compile

    def hcq_compile(linear: UOp, input_uops: Any, profile: bool, cache: bool = False) -> UOp:
        if input_uops is not None and not cache:  # a JIT's program
            calls = []
            for call in linear.src:
                call = call.without_after
                if call.op is not Ops.CALL:
                    continue
                body = call.body
                name = getattr(body.arg, "name", None) or str(body.op)
                sizes = []
                for a in call.src[1:]:
                    base = unwrap_lane(a)[0]
                    if base.op is Ops.BUFFER:
                        sizes.append(int(base.max_numel() * base.dtype.itemsize))
                calls.append((name, sizes))
            recorded.append(calls)
        return original(linear, input_uops, profile, cache=cache)

    tg_realize.hcq_compile = hcq_compile

    # ---- the region: reserved, then backed session by session ----
    base = FileIOInterface.anon_mmap(0, total, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | MAP_NORESERVE, 0)
    flags = (
        kfd.KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE
        | kfd.KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE
        | kfd.KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
        | kfd.KFD_IOC_ALLOC_MEM_FLAGS_VRAM
    )
    for s in range(S):
        va = base + s * region
        mem = kfd.AMDKFD_IOC_ALLOC_MEMORY_OF_GPU(
            iface.kfd, va_addr=va, size=region, gpu_id=iface.gpu_id, flags=flags, mmap_offset=0
        )
        got = iface.drm_fd.mmap(
            mem.va_addr, mem.size, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | MAP_FIXED, mem.mmap_offset
        )
        assert got == va == mem.va_addr
        iface._map_handle(mem.handle)
    print(f"region: {S} sessions x {P} positions x {D} half = {total >> 20} MiB at {base:#x}, every session backed")

    class Root:  # what a session holds, for the program cache to find its buffers by
        def __init__(self) -> None:
            buf = Buffer(Device.DEFAULT, total, options=BufferSpec(external_ptr=base), opaque=BufferStorage(base))
            self.cache = Tensor(UOp.from_buffer(buf, dtypes.half)).reshape(S, P, D)
            self.states = [
                [Tensor.empty(*shape, dtype=dtypes.float32).contiguous().realize() for shape in STATE_SHAPES]
                for _ in range(S)
            ]

    root = Root()
    rng = np.random.default_rng(0)
    root.cache.assign(Tensor.zeros(S, P, D, dtype=dtypes.half)).realize()
    host_cache = np.zeros((S, P, D), dtype=np.float32)  # what the region holds, as written
    host_states = []
    for s in range(S):
        mine = []
        for t in root.states[s]:
            v = rng.integers(-64, 64, size=t.shape).astype(np.float32)
            t.assign(Tensor(v)).realize()
            mine.append(v)
        host_states.append(mine)
    synchronize()

    programs = Programs(root, args.programs)
    settings = {"probe": "session index", "sessions": S, "positions": P, "dim": D, "states": len(STATE_SHAPES)}
    programs.identify("session-index-probe", [Path(__file__)], settings)

    # ---- 1. custom kernels: the whole buffer and bound values ----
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
        ok = k < pos + 1  # rows pos, pos - 1, ... that exist
        v = cache[sess, ok.where(pos - k, 0), d].load().cast(dtypes.float32)
        store = out[k, d].store(ok.where(v, v.const_like(0.0)))
        return store.end(lane, g, k).sink(arg=KernelInfo(name="probe_read4", opts_to_apply=()))

    def index_custom(x: Tensor, sess: Any, pos: Any) -> Tensor:
        cache = Tensor.custom_kernel(
            root.cache, _bound(x, sess, pos), fxn=functools.partial(_write, sess=sess, pos=pos)
        )[0]
        out = Tensor.empty(4, D, dtype=dtypes.float32)
        return Tensor.custom_kernel(out, _bound(cache, sess, pos), fxn=functools.partial(_read, sess=sess, pos=pos))[0]

    # ---- 2. tinygrad's operations on views shrunk at the bound values ----
    def index_shrink(x: Tensor, sess: Any, pos: Any) -> Tensor:
        c = root.cache
        store = c.shrink(((sess, sess + 1), (pos, pos + 1), None)).uop.store(x.reshape(1, 1, D).uop)
        written = Tensor(c.uop.after(store))
        return written.shrink(((sess, sess + 1), (0, pos + 1), None)).float().sum(axis=1)

    # ---- 3. a session's state as the program's arguments ----
    def state_args(x: Tensor, *state: Tensor) -> Tensor:
        writes = [t.assign(t * 0.5 + x[i]) for i, t in enumerate(state)]
        Tensor.realize(*writes)
        return writes[0]

    p_custom = programs.jit("index custom", index_custom)
    p_shrink = programs.jit("index shrink", index_shrink)
    p_state = programs.jit("state args", state_args)
    restored = programs.restore()  # after the programs exist: it puts back those it finds by name
    print(f"programs: {f'restored {programs.loaded} from {programs.path}' if restored else programs.note}")

    sess_v, pos_v = UOp.variable("sess", 0, S - 1), UOp.variable("pos", 0, P - 1)
    starts = [int(rng.integers(0, P - 4 * args.steps)) for _ in range(S)]
    starts[0] = 0  # one session from the start, one near the end
    starts[-1] = P - 2 * args.steps
    next_pos = list(starts)
    order = [0, S - 1, 1, 2, 0, S - 1, 3, 1] if S >= 4 else list(range(S)) * 2
    failures: list[str] = []

    def step(program: Any, kind: str, s: int) -> None:
        p = next_pos[s]
        next_pos[s] += 1
        row = rng.integers(-8, 9, size=(1, D)).astype(np.float16)
        host_cache[s, p] = row[0]
        out = program(Tensor(row).realize(), sess_v.bind(s), pos_v.bind(p)).numpy()
        if kind == "custom":
            want = np.stack([host_cache[s, p - k] if p - k >= 0 else np.zeros(D, np.float32) for k in range(4)])
        else:
            want = host_cache[s, : p + 1].sum(axis=0, keepdims=True)
        if not np.array_equal(out, want):
            failures.append(f"{kind}: session {s} position {p}: max error {np.abs(out - want).max()}")

    def state_step(s: int) -> None:
        x = rng.integers(-4, 5, size=len(STATE_SHAPES)).astype(np.float32)
        p_state(Tensor(x).realize(), *root.states[s])
        for i, v in enumerate(host_states[s]):
            v *= 0.5
            v += x[i]

    print("1-3. the programs, sessions taking turns")
    for n in range(args.steps):
        s = order[n % len(order)]
        step(p_custom, "custom", s)
        step(p_shrink, "shrink", s)
        state_step(s)
    synchronize()
    for s in range(S):
        for i, (t, v) in enumerate(zip(root.states[s], host_states[s], strict=True)):
            if not np.array_equal(t.numpy(), v):
                failures.append(f"state: session {s} tensor {i}")
                break
    whole = root.cache.numpy().astype(np.float32)
    if not np.array_equal(whole, host_cache):
        bad = np.argwhere(whole != host_cache)
        failures.append(f"region: {len(bad)} values differ from what was written, first at {bad[0].tolist()}")
    print(f"  sessions used {sorted(set(order))}; their rows, the other sessions' zeros and every state checked")
    print(f"  results: {'all as written' if not failures else f'{len(failures)} WRONG'}")
    for f in failures[:10]:
        print("   ", f)

    for name, program in (("index custom", p_custom), ("index shrink", p_shrink), ("state args", p_state)):
        captured = program.captured
        keys = list(captured._linears) if captured is not None else None
        print(f"  {name}: {'loaded' if name in programs.loaded else 'captured'}; staging copies for inputs: "
              f"{'none' if keys == [()] else keys}")  # fmt: skip
        if keys != [()]:
            failures.append(f"{name}: aliased inputs {keys}")
    if not restored:
        labels = ["index custom", "index shrink", "state args"]
        for label, calls in zip(labels, recorded, strict=False):
            big = [c for c in calls if any(size >= region for size in c[1])]
            shown = ", ".join(
                f"{n} ({'/'.join(f'{b >> 20}M' if b >= 1 << 20 else str(b) for b in sizes)})" for n, sizes in calls[:6]
            )
            more = f" and {len(calls) - 6} more" if len(calls) > 6 else ""
            print(f"  {label}: {len(calls)} calls: {shown}{more}")
            region_calls = [n for n, sizes in big if sum(1 for b in sizes if b >= region) > 1]
            if region_calls:
                failures.append(f"{label}: calls with two region-sized buffers (a copy?): {region_calls}")
        saved = programs.save()
        print(f"  saved: {saved} {programs.note} ({programs.bytes >> 10} KiB in {programs.seconds:.1f}s)")

    # ---- the time per call: a copy of the region would take about 2 x its bytes / 170 GB/s ----
    set_wait("poll")

    def timed(fn: Any) -> float:
        out = []
        for _ in range(args.repeat):
            synchronize()
            t0 = time.perf_counter()
            fn()
            synchronize()
            out.append((time.perf_counter() - t0) * 1e6)
        return statistics.median(out)

    row = Tensor(np.ones((1, D), np.float16)).realize()
    xs = Tensor(np.zeros(len(STATE_SHAPES), np.float32)).realize()
    hi = next_pos[S - 1]  # near the end of the last session
    t_custom = timed(lambda: p_custom(row, sess_v.bind(S - 1), pos_v.bind(hi)))
    t_shrink_lo = timed(lambda: p_shrink(row, sess_v.bind(0), pos_v.bind(next_pos[0])))
    t_shrink_hi = timed(lambda: p_shrink(row, sess_v.bind(S - 1), pos_v.bind(hi)))
    t_state = timed(lambda: p_state(xs, *root.states[1]))
    state_bytes = sum(int(np.prod(s)) * 4 for s in STATE_SHAPES)
    copy_us = 2 * total / 170e9 * 1e6
    print(f"time per call, median (a copy of the region would add about {copy_us:.0f} us)")
    print(f"  index custom: {t_custom:.0f} us (one row written, four read)")
    print(f"  index shrink: {t_shrink_lo:.0f} us at position {next_pos[0]}, {t_shrink_hi:.0f} us at {hi} "
          f"(reads {(hi + 1) * D * 2 >> 20} MiB there)")  # fmt: skip
    print(f"  state args: {t_state:.0f} us ({len(STATE_SHAPES)} tensors, {state_bytes >> 20} MiB read and written: "
          f"{2 * state_bytes / (t_state / 1e6) / 1e9:.0f} GB/s)")  # fmt: skip
    if t_custom > copy_us / 2:
        failures.append(f"index custom takes {t_custom:.0f} us, as long as half a copy of the region")

    # ---- tinygrad's argument handling: host time per call at 95 and 760 tensors ----
    pool = [Tensor.empty(64, dtype=dtypes.float32).contiguous().realize() for _ in range(760)]
    synchronize()

    def prepare_us(n: int, reps: int = 200) -> float:
        lst = tuple(pool[:n])
        out = []
        for _ in range(reps):
            t0 = time.perf_counter()
            _prepare_jit_inputs(lst, {})
            out.append((time.perf_counter() - t0) * 1e6)
        return statistics.median(out)

    idle = {n: prepare_us(n) for n in (95, 760)}
    print(f"argument handling, idle: {idle[95]:.0f} us at 95 tensors, {idle[760]:.0f} us at 760")
    a = Tensor.empty(4096, 4096, dtype=dtypes.half).contiguous().realize()

    @TinyJit
    def load(m: Tensor) -> Tensor:
        return (m @ m).realize()

    t_end = time.perf_counter() + args.load_seconds
    while time.perf_counter() < t_end:
        for _ in range(8):
            load(a)
        synchronize()
    busy: dict[int, list[float]] = {95: [], 760: []}
    for _ in range(20):  # the GPU kept busy while the host prepares arguments
        for _ in range(4):
            load(a)
        for n in busy:
            busy[n].append(prepare_us(n, reps=10))
        synchronize()
    loaded = {n: statistics.median(v) for n, v in busy.items()}
    print(f"argument handling, after {args.load_seconds:.0f}s of GPU load: {loaded[95]:.0f} us at 95 tensors, "
          f"{loaded[760]:.0f} us at 760")  # fmt: skip

    print("RESULT:", "every check passed" if not failures else f"{len(failures)} CHECKS FAILED")
    for f in failures[10:]:
        print("   ", f)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
