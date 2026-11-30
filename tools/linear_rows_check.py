#!/usr/bin/env python3
"""`tinyllm.tg.kernels.linear_rows` against tinygrad's decode kernel, on random Q8_0 weights of Qwen3.8-Flash-Next's
shapes, for calls of a few rows.

    DEV=KFD+AMD uv run python tools/linear_rows_check.py [--rows 2,5,8,15] [--no-timing]

For each shape and row count: the outputs of `linear_rows.rows_linear` against `amd_gguf.q8_linear` (the same
products summed in another order: within LIMIT of the row's largest output), then both timed cold, each call reading
its own copy of the weights (at least 256 MB in all, more than the 32 MB cache holds), on the GPU clock: the time a
call takes with its activations' quantizing (and, for tinygrad's kernel, the partial sums' kernel), and the linear
kernel alone. Exits non-zero when an output differs by more.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
from types import SimpleNamespace

import numpy as np

LIMIT = 1e-5
# (out_features, in_features, what): the layers with rows of 16 groups or fewer, the gated residual's up projection
SHAPES = ((10240, 320, "hc up"),)


def q8_weights(rng: np.random.Generator, out_features: int, in_features: int) -> np.ndarray:
    """Packed Q8_0 blocks (an fp16 scale and 32 int8 weights) as tinygrad's decode kernel reads them: uint16 words."""
    blocks = out_features * in_features // 32
    raw = np.empty((blocks, 34), dtype=np.uint8)
    raw[:, :2] = rng.uniform(0.002, 0.02, blocks).astype(np.float16).view(np.uint8).reshape(blocks, 2)
    raw[:, 2:] = rng.integers(-127, 128, (blocks, 32), dtype=np.int8).view(np.uint8)
    return raw.reshape(-1).view(np.uint16)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="2,5,8,15")
    ap.add_argument("--no-timing", action="store_true")
    args = ap.parse_args()
    if not args.no_timing:  # the GPU clock's kernel times (before tinygrad is imported)
        os.environ.setdefault("PROFILE", "1")
        os.environ.setdefault("VIZ", "0")

    from tinyllm import device

    device.configure("amd")
    from tinygrad import Device, Tensor, TinyJit
    from tinygrad.device import Compiled, ProfileGraphEvent
    from tinygrad.llm.kernels import amd_gguf

    from tinyllm.tg import synchronize
    from tinyllm.tg.kernels import linear_rows

    rng = np.random.default_rng(0)
    dev = Device[Device.DEFAULT]
    failures = 0
    for out_features, in_features, what in SHAPES:
        rows_a_wave = linear_rows.rows_a_wave(in_features // 32)
        size = out_features * in_features // 32 * 34
        copies = 1 if args.no_timing else max(4, math.ceil(256e6 / size))
        weights = [Tensor(q8_weights(rng, out_features, in_features)).realize() for _ in range(copies)]
        layers = [
            SimpleNamespace(ggml_type=amd_gguf.Q8_0, groups=1, in_features=in_features, out_features=out_features,
                            shard_axis=None, weight=w, bias=None)
            for w in weights
        ]  # fmt: skip
        print(f"{what}: {out_features} x {in_features} ({size / 1e6:.2f} MB), a wave {rows_a_wave} rows", flush=True)
        for T in (int(r) for r in args.rows.split(",")):
            x = Tensor(rng.standard_normal((1, T, in_features)).astype(np.float32)).realize()
            assert linear_rows.serves(layers[0], x), "linear_rows does not take this call"
            want = amd_gguf.q8_linear(layers[0], x).numpy()
            got = linear_rows.rows_linear(layers[0], x).numpy()
            err = float(np.abs(got - want).max() / max(float(np.abs(want).max()), 1e-30))
            ok = err <= LIMIT
            failures += not ok
            line = f"  {'ok  ' if ok else 'FAIL'} {T:2d} rows: outputs within {err:.2e} of the largest"
            if not args.no_timing:
                timed = {}
                for label, linear in (("tinygrad", amd_gguf.q8_linear), ("rows", linear_rows.rows_linear)):
                    jit = TinyJit(lambda f=linear, x=x, ls=layers: Tensor.realize(*[f(layer, x) for layer in ls]))
                    for _ in range(3):
                        jit()
                    synchronize()
                    calls, kernels = [], []
                    for _ in range(5):
                        dev.collect_prof()
                        Compiled.profile_events.clear()
                        jit()
                        synchronize()
                        dev.collect_prof()
                        graphs = [e for e in Compiled.profile_events if isinstance(e, ProfileGraphEvent)]
                        ks = [(float(g.sigs[e.st_id]), float(g.sigs[e.en_id]), str(e.name)) for g in graphs
                              for e in g.ents]  # fmt: skip
                        calls.append((max(b for _, b, _ in ks) - min(a for a, _, _ in ks)) / copies)
                        kernels.append(sum(b - a for a, b, n in ks if "linear" in n) / copies)
                    timed[label] = (statistics.median(calls), statistics.median(kernels))
                (tc, tk), (rc, rk) = timed["tinygrad"], timed["rows"]
                line += (f"; a call {tc:5.1f} -> {rc:5.1f} us, the linear kernel {tk:5.1f} -> {rk:5.1f} us "
                         f"({size / rk / 1e3:.0f} GB/s)")  # fmt: skip
            print(line, flush=True)
    print(f"tinyllm linear rows check: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
