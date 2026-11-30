#!/usr/bin/env python3
"""tinyllm's expert kernel for calls of a few rows (`tinyllm.tg.kernels.moe_rows`) against the per-pair kernels.

    DEV=KFD+AMD uv run python tools/moe_rows_check.py                  # every type, 2 to 15 rows, then timings
    DEV=KFD+AMD uv run python tools/moe_rows_check.py --types q4_k,q5_1 --rows 5 --iters 50
    DEV=KFD+AMD uv run python tools/moe_rows_check.py --quick              # every type, 2, 5 and 15 rows

For each expert type (tinygrad's packed kernels: Q4_K, Q5_K, Q8_0, IQ4_XS, IQ3_XXS, IQ2_S, IQ4_NL; `moe_small`'s:
Q5_1, Q5_0, Q2_0) and both layer shapes of Qwen3.8-Flash-Next (gate/up: 2,560 -> 640, one activation row per
token; down: 640 -> 2,560, one row per slot), random blocks are wrapped as tinygrad's GGUF loader wraps an expert
tensor. Each token chooses 10 experts, keeping each of the previous token's with probability --keep (so rows share
experts as consecutive tokens do: about a third of a 5-row call's pairs repeat an expert at the default). The layer
runs with `moe_rows.ENABLED` on and off: the outputs must be the same bit for bit (a difference is shown in units
in the last place of the row's largest output), or with `moe_rows.CHUNKS_IN_WAVE` (rows of more than 1,024 inputs
summed in one wave, another order) within 2e-6 of the row's largest output. Then, on 512 experts, both are timed
per layer call (TinyJit, synchronised, median), cycling through --copies copies of the layer so that the cache is
cold. Exits
non-zero on a difference or a call moe_rows does not take.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

import numpy as np

# ggml type, weights and bytes per block, byte offsets of fp16 scale fields (value range), as moe_mm_check.py
TYPES = {
    "q4_k": (12, 256, 144, ((0, 0.001, 0.01), (2, 0.001, 0.01))),
    "q5_k": (13, 256, 176, ((0, 0.001, 0.01), (2, 0.001, 0.01))),
    "q8_0": (8, 32, 34, ((0, 0.001, 0.01),)),
    "q5_1": (7, 32, 24, ((0, 0.001, 0.01), (2, -0.05, 0.05))),
    "q5_0": (6, 32, 22, ((0, 0.001, 0.01),)),
    "q2_0": (42, 64, 18, ((0, 0.001, 0.01),)),
    "iq4_xs": (23, 256, 136, ((0, 0.001, 0.01),)),
    "iq3_xxs": (18, 256, 98, ((0, 0.001, 0.01),)),
    "iq2_s": (22, 256, 82, ((0, 0.001, 0.01),)),
    "iq4_nl": (20, 32, 18, ((0, 0.001, 0.01),)),
}
LAYERS = [("gate/up", 640, 2560, True), ("down", 2560, 640, False)]  # name, out, in, one activation row per token
SLOTS = 10


def random_raw(rng: np.random.Generator, n: int, kind: str) -> np.ndarray:
    _, elems, nbytes, fields = TYPES[kind]
    blocks = rng.integers(0, 256, (n // elems, nbytes), dtype=np.uint8)
    for offset, lo, hi in fields:
        blocks[:, offset : offset + 2] = (
            rng.uniform(lo, hi, len(blocks)).astype(np.float16).view(np.uint8).reshape(-1, 2)
        )
    return blocks.reshape(-1)


def chained(rng: np.random.Generator, tokens: int, experts: int, keep: float) -> np.ndarray:
    """(tokens, SLOTS) distinct experts per token, each token keeping each of the previous one's with p = keep."""
    rows = [rng.choice(experts, SLOTS, replace=False)]
    for _ in range(tokens - 1):
        kept = [e for e in rows[-1] if rng.random() < keep]
        rest = rng.permutation(np.setdiff1d(np.arange(experts), kept))[: SLOTS - len(kept)]
        rows.append(rng.permutation(np.concatenate([np.array(kept, dtype=np.int64), rest]))[:SLOTS])
    return np.stack(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--types", default=",".join(TYPES))
    ap.add_argument("--rows", default="2,3,5,8,15", help="rows per call to check")
    ap.add_argument("--experts", type=int, default=32, help="experts of the layers checked bit for bit")
    ap.add_argument("--keep", type=float, default=0.45)
    ap.add_argument("--iters", type=int, default=30, help="timed calls on 512 experts (0: no timing)")
    ap.add_argument("--time-rows", type=int, default=5)
    ap.add_argument("--copies", type=int, default=6, help="copies of each timed layer, run in turn (cold cache)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="2, 5 and 15 rows, no timing")
    args = ap.parse_args()
    if args.quick:
        args.rows, args.iters = "2,5,15", 0

    from tinyllm import device

    device.configure("amd")
    import tinygrad as tg
    from tinygrad.llm import gguf as tg_gguf
    from tinygrad.llm.kernels.amd import ExpertWeights

    from tinyllm.tg import synchronize
    from tinyllm.tg.kernels import hook, moe_rows, moe_small

    moe_small.install_decoders()
    hook.install()
    rng = np.random.default_rng(args.seed)
    failed = False

    def layer_of(kind: str, experts: int, out_f: int, in_f: int) -> ExpertWeights:
        ggml_type = TYPES[kind][0]
        n = experts * out_f * in_f
        raw = tg.Tensor(random_raw(rng, n, kind)).realize()
        layer = ExpertWeights(experts, in_f, out_f)
        layer.weight = tg_gguf.ggml_data_to_tensor(raw, n, ggml_type).reshape(experts, out_f, in_f).cast("float16")
        return layer

    def run(layer: ExpertWeights, sel: tg.Tensor, x: tg.Tensor, on: bool) -> np.ndarray:
        moe_rows.ENABLED = on
        try:
            return layer(sel, x).realize().numpy()
        finally:
            moe_rows.ENABLED = True

    for kind in args.types.split(","):
        for name, out_f, in_f, shared in LAYERS:
            if in_f % TYPES[kind][1]:
                continue
            layer = layer_of(kind, args.experts, out_f, in_f)
            for rows in (int(r) for r in args.rows.split(",")):
                sel_np = chained(rng, rows, args.experts, args.keep)
                distinct = len(np.unique(sel_np)) / sel_np.size
                x_np = rng.standard_normal((1, rows, 1 if shared else SLOTS, in_f)).astype(np.float32)
                sel = tg.Tensor(sel_np.astype(np.int32).reshape(1, rows, SLOTS)).realize()
                x = tg.Tensor(x_np).realize()
                got, want = run(layer, sel, x, True), run(layer, sel, x, False)
                served = moe_rows.serves(layer, sel, layer.__dict__.get("_tinyllm_moe"))  # after the hook chose
                same = bool(np.array_equal(got.view(np.uint32), want.view(np.uint32)))
                largest = np.abs(want).max(axis=-1, keepdims=True)
                rel = float((np.abs(got - want) / largest).max())
                reordered = moe_rows.CHUNKS_IN_WAVE and in_f > 1024  # summed in another order: to rounding
                close = same or (reordered and rel <= 2e-6)
                ok = served and close
                failed |= not ok
                # a difference in units in the last place of each (token, slot) row's largest output
                scale = np.spacing(largest.astype(np.float32))
                ulp = float((np.abs(got - want) / scale).max())
                label = "within 2e-6" if close else "DIFFERENT"
                verdict = "bit for bit" if same else f"{label}: {ulp:.1f} ulp, {rel:.1e}"
                print(
                    f"{kind:8s} {name:8s} {rows:2d} rows, {100 * distinct:3.0f}% distinct: {verdict}"
                    f"{'' if ok else ' FAIL'}{'' if served else ', NOT SERVED by moe_rows'}",
                    flush=True,
                )
    if args.iters:
        rows = args.time_rows
        for kind in args.types.split(","):
            for name, out_f, in_f, shared in LAYERS:
                if in_f % TYPES[kind][1]:
                    continue
                # several copies of the layer, run one after the other: as in the model, each call reads weights the
                # cache does not hold (one layer's experts would stay in the 32 MB cache between calls)
                layers = [layer_of(kind, 512, out_f, in_f) for _ in range(args.copies)]
                sel_np = chained(rng, rows, 512, args.keep)
                sel = tg.Tensor(sel_np.astype(np.int32).reshape(1, rows, SLOTS)).realize()
                x = tg.Tensor(rng.standard_normal((1, rows, 1 if shared else SLOTS, in_f)).astype(np.float32)).realize()
                ms = {}
                for on in (False, True):
                    moe_rows.ENABLED = on
                    jit = tg.TinyJit(lambda s, t, layers=layers: tg.Tensor.realize(*[la(s, t) for la in layers]))
                    for _ in range(3):
                        jit(sel, x)
                    times = []
                    for _ in range(args.iters):
                        start = time.perf_counter()
                        jit(sel, x)
                        synchronize()
                        times.append(time.perf_counter() - start)
                    ms[on] = 1e3 * statistics.median(times) / args.copies
                moe_rows.ENABLED = True
                distinct = len(np.unique(sel_np)) / sel_np.size
                print(
                    f"{kind:8s} {name:8s} {rows} rows, {100 * distinct:.0f}% distinct, 512 experts, a layer: "
                    f"per pair {ms[False]:.3f} ms, output-major {ms[True]:.3f} ms",
                    flush=True,
                )
                del layers
    print(f"tinyllm moe_rows check: {'FAIL' if failed else 'all ok'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
