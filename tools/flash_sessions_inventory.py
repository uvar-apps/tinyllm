"""The buffers Qwen3.8-Flash-Next's programs hold, by their place in the session: what a second session needs.

    DEV=KFD+AMD uv run python tools/flash_sessions_inventory.py <first shard of Flash-Next> --programs DIR
        [--draft-model GGUF] [--ctx N --yarn MODE]

The Flash-Next copy of `tools/sessions_inventory.py` (Qwen4-35B-A3B's), for `tinyllm.sessions.flash`. The runner is
built as `tinyllm serve` builds it for Flash-Next (`tinyllm.server.serve.main`: its MTP file, or a DFlash2 drafter
with --draft-model, the architecture's defaults), so a saved program set loads: pass --programs a copy of one
(`tinyllm.tg.programs` keeps only a few sets in a directory). After the warm-up, the buffers each captured program
holds (`CapturedJit._jit_bufs`: a compiled program holds them, only its inputs are slots) are named by their place
among the session's objects. A buffer no object holds is the program's own.

Printed: the buffers no object holds and the programs that hold them; counts and sizes by the name of the attribute
that holds them; the places not named like weights, with block numbers folded and the programs that hold them; the
kernels that take the caches (`tinyllm.sessions.kernels`); and the session's and the runner's attributes, for review.
"""

from __future__ import annotations

import argparse
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

WEIGHTS = re.compile(r"(weight|bias|_tinyllm_(f16|q8r|dense|q4)|scale|\.packed|freqs|_rope|norm|table|output|embd)")
CACHES = re.compile(r"\.(cache_\w+)$")  # the places whose kernels are listed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="the first shard of Qwen3.8-Flash-Next")
    ap.add_argument("--programs", type=Path, default=None, help="a directory of saved programs (a copy)")
    ap.add_argument("--draft-model", type=Path, default=None, help="a DFlash2 drafter instead of the MTP block")
    ap.add_argument("--ctx", type=int, default=None, help="context tokens (default: the model's native)")
    ap.add_argument("--yarn", default=None, help="fixed or dynamic, for a context past the native one")
    args = ap.parse_args()

    from tinyllm import qwen4
    from tinyllm.server import serve

    if qwen4.handles(args.model):
        raise SystemExit(f"{args.model} is Qwen4-35B-A3B: tools/sessions_inventory.py")
    arch = serve.architecture(args.model)
    if arch != "qwen4exp":
        raise SystemExit(f"{args.model} is not Qwen3.8-Flash-Next ({arch})")
    beam = serve.ARCH_BEAM.get(arch, 0)
    if beam:
        os.environ.setdefault("JITBEAM", str(beam))  # as the server sets it, for the programs' key
    from tinyllm import device

    device.configure("amd")

    from tinyllm.runner.checkpoints import CHECKPOINTS
    from tinyllm.runner.upstream import UpstreamRunner
    from tinyllm.tg import programs as tl_programs
    from tinyllm.tg import yarn as tl_yarn
    from tinyllm.weights import gguf

    drafter = args.draft_model.expanduser() if args.draft_model else None
    mtp = None if drafter else serve.find_mtp(args.model)
    mtp_drafts, dflash_drafts = serve.ARCH_DRAFTS[arch]
    k = dflash_drafts if drafter else mtp_drafts
    context = args.ctx or serve.default_context(args.model)
    yarn = tl_yarn.check(gguf.read(args.model, header_only=True).kv, context, args.yarn)
    start = time.perf_counter()
    runner = UpstreamRunner(
        args.model,
        context,
        chunk=serve.ARCH_CHUNK[arch],
        speculative=k,
        drafter=drafter,
        checkpoints=CHECKPOINTS,
        mtp_path=mtp,
        copy=serve.ARCH_COPY[arch] if mtp else 0,
        programs=args.programs,
        extend=serve.ARCH_EXTEND[arch] if mtp else 0,
        yarn=yarn,
    )
    session = runner.session
    saved = session.programs
    print(f"loaded in {time.perf_counter() - start:.1f}s; programs: {'loaded' if saved.restored else saved.note}")
    print(f"drafting: {'DFlash2 ' + drafter.name if drafter else 'MTP ' + (mtp.name if mtp else '-')}, {k} drafts")
    runner.warmup()
    print(f"warm-up {runner.warmup_seconds:.1f}s")

    snapshot = tl_programs._Snapshot.of(session)
    place: dict[Any, str] = {}
    for u, (path, i) in snapshot.buffers.items():
        place[u] = tl_programs._show(path) + (f"#{i}" if i else "")

    # a captured program holds its buffers in the command buffers it was lowered into; only its inputs are slots
    touched: dict[Any, set[str]] = defaultdict(set)
    inputs: dict[str, int] = {}
    uncaptured = []
    for name, jit in saved.jits.items():
        captured = jit.captured
        if captured is None:
            uncaptured.append(name)
            continue
        inputs[name] = len(captured.expected_input_info)
        for u in captured._jit_bufs:
            if u.arg.buffer is not None:
                touched[u].add(name)

    def fold(text: str) -> str:
        return re.sub(r"(blk\.|\[)\d+(\]?)", r"\1N\2", text)

    def last(text: str) -> str:
        return re.split(r"[.\[]", text.split("#")[0])[-1].rstrip("]'")

    groups: dict[str, list[Any]] = defaultdict(list)
    names: dict[str, list[Any]] = defaultdict(list)
    own = [u for u in touched if u not in place]
    for u in touched:
        if u in place:
            groups[fold(place[u])].append(u)
            names[last(place[u])].append(u)

    def size(us: list[Any]) -> float:
        return sum(int(u.arg.buffer.nbytes) for u in us) / 2**20

    print(f"\nprograms: {len(inputs)}; inputs per program: {inputs}")
    print(f"not captured while warming up: {uncaptured}")
    print(
        f"buffers the programs hold: {len(touched)}; held by no object of the session: {len(own)} ({size(own):.1f} MiB)"
    )
    print("held by no object (a program's own unless more than one program holds it):")
    for u in sorted(own, key=lambda u: -int(u.arg.buffer.nbytes)):
        progs = sorted(touched[u])
        print(f"  {int(u.arg.buffer.nbytes) / 2**20:10.2f} MiB {u.arg.dtype}  in {len(progs)}: {', '.join(progs[:6])}")
    print("\nby the name of the attribute that holds them (count, MiB):")
    for key in sorted(names, key=lambda k: -size(names[k])):
        print(f"  {len(names[key]):5d} {size(names[key]):12.1f}  {key}")
    from tinyllm import sessions

    shape_of: dict[Any, tuple[int, ...]] = {}
    for _, tensor, _, _ in snapshot.tensors.values():
        for b in sessions.buffers(tensor):
            shape_of.setdefault(b, tuple(int(n) for n in tensor.shape))
    print("\nnot named like weights, by place:")
    for key in sorted(groups):
        if WEIGHTS.search(key):
            continue
        us = groups[key]
        progs = sorted(set().union(*(touched[u] for u in us)))
        shown = ", ".join(progs[:5]) + (f" and {len(progs) - 5} more" if len(progs) > 5 else "")
        shapes = sorted({str(shape_of.get(u, ())) for u in us})
        print(f"  {len(us):4d} {size(us):12.1f} MiB  {key}  {', '.join(shapes[:2])}  [{shown}]")

    watched = {u: fold(place[u]) for u in touched if u in place and CACHES.search(place[u].split("#")[0])}
    jits = [(name, jit.captured) for name, jit in saved.jits.items() if jit.captured is not None]
    print(f"\nthe kernels that take the caches ({len(watched)} buffers):")
    try:
        used = sessions.kernels(jits, watched)
    except ValueError as e:
        print(f"  could not be read: {e}")
        used = {}
    by_kernel: dict[tuple[str, str], set[str]] = defaultdict(set)
    for (name, kernel, access), _ in used.items():
        by_kernel[(kernel, access)].add(name)
    for (kernel, access), taking in sorted(by_kernel.items()):
        listed = sorted(taking)
        print(f"  {kernel:40s} {access:50s} in {len(listed)}: {', '.join(listed[:4])}")

    def short(value: Any) -> str:
        text = repr(value) if isinstance(value, (int, float, bool, str, type(None), tuple)) else type(value).__name__
        if isinstance(value, (list, dict, set)):
            text += f"[{len(value)}]"
        return text[:60]

    print("\nthe session object's attributes:")
    for name, value in sorted(vars(session).items()):
        print(f"  {name:28s} {short(value)}")
    print("\nthe runner's attributes:")
    for name, value in sorted(vars(runner).items()):
        print(f"  {name:28s} {short(value)}")
    for label, obj in (("drafter", getattr(session, "dflash", None)), ("MTP block", getattr(session, "mtp", None))):
        if obj is not None:
            print(f"\nthe {label}'s attributes ({type(obj).__name__}):")
            for name, value in sorted(vars(obj).items()):
                print(f"  {name:28s} {short(value)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
