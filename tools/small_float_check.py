#!/usr/bin/env python3
"""The small float layers that tinygrad's fp16 matrix-vector kernel takes (`tinyllm.tg.kernels.hook.keep_f16`):
their outputs do not depend on the calls made before, on the GPU.

    DEV=KFD+AMD uv run python tools/small_float_check.py [--quick]

At the pinned commit tinygrad's `Linear.__call__` sets `use_custom_quant = False` on such a layer at its first call
of a symbolic length above 32 rows, and every later call then took its generic product, which returns fp16 for fp16
activations (Flash-Next's DeltaNet alpha/beta: 2.4e-4 to 3.7e-4 of the largest value off). The hook runs those calls
as a float32 product instead (`hook._small_float`). Each layer here, F32 weights cast to fp16 as tinygrad's GGUF
loader casts them, gets a sequence of calls (fixed and symbolic lengths, one row, at and past 32 rows) with fp16
activations. Checks, exiting non-zero on a failure:
- `use_custom_quant` is never turned off;
- each call's output is float32 and equals bit for bit the same call on a fresh layer;
- each is within 2e-5 of its largest value of float64 with the fp16 weights: float32 sums (the kernel's tree of
  lanes gives about 2e-7, the generic product's longer sums up to 7e-6 at 128 rows), where fp16 output is 3.5e-4 off.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

# (out_features, in_features, bias): Flash-Next's alpha/beta, and a smaller layer with a bias
SHAPES = [(48, 2560, False), (64, 1024, True)]
# (rows, bound of a symbolic length or None for a fixed one), in the order they are called
CALLS = [(1, None), (72, 128), (1, None), (128, None), (32, None), (33, None), (5, 16), (40, 64), (1, None)]
TOLERANCE = 2e-5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="the first shape only")
    ap.add_argument("--baseline", action="store_true", help="tinygrad's own Linear.__call__ (fails: the old path)")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    from tinyllm import device

    device.configure("amd")  # before tinygrad is imported
    from tinygrad import Tensor, dtypes
    from tinygrad.device import Buffer
    from tinygrad.llm.kernels import amd
    from tinygrad.uop.ops import UOp

    from tinyllm.tg import kernels as tl_kernels
    from tinyllm.tg.kernels import hook

    tl_kernels.install()
    rng = np.random.default_rng(0)
    failures = 0
    print("small float layers through " + ("tinygrad's own Linear.__call__" if args.baseline else "tinyllm's hook"))

    def make(out: int, inp: int, bias: bool, w32: np.ndarray, b32: np.ndarray) -> object:
        layer = amd.Linear(inp, out, bias=bias)
        layer.weight = Tensor(w32).cast(dtypes.half)  # lazy, as the GGUF loader leaves an F32 tensor
        if bias:
            layer.bias = Tensor(b32).cast(dtypes.half)
        assert hook.keep_f16(layer) == 1, "the layer is not one keep_f16 takes"
        return layer

    def run(layer: object, x_big: Tensor, rows: int, bound: int | None) -> tuple[np.ndarray, str]:
        if bound is None:
            x = x_big[:, :rows].contiguous()
        else:
            x = x_big[:, : UOp.variable(f"rows_{bound}", 1, bound).bind(rows)]
        call = amd.Linear.__call__.__wrapped__ if args.baseline else amd.Linear.__call__  # type: ignore[attr-defined]
        out = call(layer, x).realize()
        buf = out.uop.base.buffer
        np_type = np.float32 if out.dtype == dtypes.float32 else np.float16
        host = np.empty(buf.nbytes // out.dtype.itemsize, dtype=np_type)
        Buffer("NPY", buf.nbytes, opaque=memoryview(host).cast("B")).copy_from(buf)
        return host[: rows * int(out.shape[-1])].reshape(rows, -1).astype(np.float32), str(out.dtype)

    for out_f, in_f, bias in SHAPES[:1] if args.quick else SHAPES:
        w32 = (rng.standard_normal((out_f, in_f)) * 0.05).astype(np.float32)
        b32 = (rng.standard_normal(out_f) * 0.1).astype(np.float32)
        w16 = w32.astype(np.float16).astype(np.float64)
        b16 = b32.astype(np.float16).astype(np.float64)
        x16 = rng.standard_normal((1, 128, in_f)).astype(np.float16)
        x_big = Tensor(x16).realize()
        layer = make(out_f, in_f, bias, w32, b32)
        for rows, bound in CALLS:
            got, dtype = run(layer, x_big, rows, bound)
            fresh, _ = run(make(out_f, in_f, bias, w32, b32), x_big, rows, bound)
            ref = x16[0, :rows].astype(np.float64) @ w16.T + (b16 if bias else 0.0)
            err = float(np.abs(got - ref).max() / np.abs(ref).max())
            flag = layer.__dict__.get("use_custom_quant", "unset")
            same = np.array_equal(got, fresh)
            ok = flag is not False and same and err <= TOLERANCE and dtype == str(dtypes.float32)
            failures += not ok
            length = f"symbolic {rows} of {bound}" if bound else f"fixed {rows}"
            print(
                f"{'ok  ' if ok else 'FAIL'} {out_f}x{in_f}{' +bias' if bias else ''}, {length:>18} rows: "
                f"{dtype} out, {err:.2e} of the largest value off float64, as on a fresh layer: {same}, "
                f"use_custom_quant {flag}"
            )
    print(f"{failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
