#!/usr/bin/env python3
"""`tinyllm.tg.kernels.q8r` (Q8_0 decode on weights repacked into aligned arrays) against tinygrad's decode kernel on
the GGUF's 34-byte blocks, on random weights of Qwen3.8-Flash-Next's shapes.

    DEV=KFD+AMD uv run python tools/q8_repack_check.py [--rows 1,2,5,8] [--no-timing]

For each shape and row count the outputs must be the same bit for bit (tinygrad's grid or, for short rows,
`linear_rows`', tinygrad's products and sums); then both are timed cold, each call reading its own copy of the
weights (at least 256 MB in all), on the GPU clock: the linear kernel alone. Exits non-zero on a difference.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
from types import SimpleNamespace

import numpy as np

SHAPES = (
    (12288, 2560, "attention q"),
    (10240, 2560, "DeltaNet qkv"),
    (2560, 6144, "attention / DeltaNet output"),
    (320, 10240, "hc down"),
    (640, 2560, "shared expert gate/up"),
    (10240, 320, "hc up (linear_rows' grid from 2 rows)"),
)


def q8_blocks(rng: np.random.Generator, out_features: int, in_features: int) -> np.ndarray:
    blocks = out_features * in_features // 32
    raw = np.empty((blocks, 34), dtype=np.uint8)
    raw[:, :2] = rng.uniform(0.002, 0.02, blocks).astype(np.float16).view(np.uint8).reshape(blocks, 2)
    raw[:, 2:] = rng.integers(-127, 128, (blocks, 32), dtype=np.int8).view(np.uint8)
    return raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,2,5,8")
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
    from tinyllm.tg.kernels import q8r

    rng = np.random.default_rng(0)
    dev = Device[Device.DEFAULT]
    failures = 0
    for out_features, in_features, what in SHAPES:
        size = out_features * in_features // 32 * 34
        copies = 1 if args.no_timing else max(4, math.ceil(256e6 / size))
        layers = []
        for _ in range(copies):
            packed = Tensor(q8_blocks(rng, out_features, in_features).reshape(-1).view(np.uint16)).realize()
            layer = SimpleNamespace(ggml_type=amd_gguf.Q8_0, groups=1, in_features=in_features,
                                    out_features=out_features, shard_axis=None, bias=None, weight=packed)  # fmt: skip
            layer._tinyllm_q8r = q8r.repack(packed, out_features, in_features)
            layers.append(layer)
        print(f"{what}: {out_features} x {in_features} ({size / 1e6:.2f} MB)", flush=True)
        for T in (int(r) for r in args.rows.split(",")):
            x = Tensor(rng.standard_normal((1, T, in_features)).astype(np.float32)).realize()
            assert q8r.serves(layers[0], x)
            want = amd_gguf.q8_linear(layers[0], x).numpy().reshape(T, out_features)
            got = q8r.q8r_linear(layers[0], x).numpy().reshape(T, out_features)
            ok = bool(np.array_equal(got, want))
            failures += not ok
            line = f"  {'ok  ' if ok else 'FAIL'} {T} rows: {'same bit for bit' if ok else 'DIFFERENT'}"
            if args.no_timing:
                print(line, flush=True)
                continue
            timed = {}
            for label, linear in (("tinygrad", amd_gguf.q8_linear), ("repacked", q8r.q8r_linear)):
                jit = TinyJit(lambda f=linear, x=x, ls=layers: Tensor.realize(*[f(layer, x) for layer in ls]))
                for _ in range(3):
                    jit()
                synchronize()
                kernels = []
                for _ in range(5):
                    dev.collect_prof()
                    Compiled.profile_events.clear()
                    jit()
                    synchronize()
                    dev.collect_prof()
                    graphs = [e for e in Compiled.profile_events if isinstance(e, ProfileGraphEvent)]
                    kernels.append(sum(float(g.sigs[e.en_id]) - float(g.sigs[e.st_id]) for g in graphs for e in g.ents
                                       if "linear" in str(e.name)) / copies)  # fmt: skip
                timed[label] = statistics.median(kernels)
            t, r = timed["tinygrad"], timed["repacked"]
            print(f"{line}; the linear kernel {t:6.1f} -> {r:6.1f} us ({size / t / 1e3:.0f} -> {size / r / 1e3:.0f} "
                  "GB/s)", flush=True)  # fmt: skip
    print(f"tinyllm q8 repack check: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
