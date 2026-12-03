"""Routes linear and expert layers of tinygrad.llm models to tinyllm's kernels, and one-token attention to tinyllm's.

`install()` wraps `tinygrad.llm.kernels.amd.Linear.__call__` and `ExpertWeights.__call__` in this process. At a
layer's first call the wrapper checks whether the layer's weights are something a tinyllm kernel serves; if not,
or if that kernel is not enabled, the layer keeps tinygrad's own path. The decision is stored on the layer.
With "attention" enabled it also wraps the model's `flash_attention`, so one-token calls (decoding) run on
`tinyllm.tg.kernels.decode_mma`, which the speculative verify then uses too. With "moe", expert layers stored
as Q5_0, Q5_1 or Q2_0 (which tinygrad's MoE kernels do not cover) run on `tinyllm.tg.kernels.moe_small`, and
expert calls of 2 to 15 rows (the speculative verify) on `tinyllm.tg.kernels.moe_rows`, which reads each expert
once for all of them. With
"qsa", Qwen3.8-Flash-Next's sparse attention layers run on `tinyllm.tg.kernels.qsa`; with "moe_mm", expert layers
in prefill run grouped by expert on the matrix cores (`tinyllm.tg.kernels.moe_mm`); with "hc", Flash-Next's gated
residual normalises its streams and computes its gates in one kernel in prefill (`tinyllm.tg.kernels.hc`); with
"delta", the DeltaNet blocks' prefill calls run what surrounds their scan in three kernels
(`tinyllm.tg.kernels.deltafuse`).

`keep_f16` gives the small float layers that decode on tinygrad's fp16 matrix-vector kernel (Flash-Next's expert
routers, stored in F32, its inject gates and DeltaNet alpha/beta projections) the fp16 copy of their weights that
kernel reads, made once: tinygrad rebuilt it from the file's bytes on every call, 19 us a router, about 0.9 ms of
every decoding pass. The values are the same, so the outputs are.

Those layers' calls of more than 32 rows (`F16_ROWS`) run as a float32 product here (`_small_float`) instead of in
tinygrad. tinygrad takes a fixed row count or a symbolic one of at most 32 rows on its kernel; a symbolic count of
more than 32 falls through to its generic product, and on the way it sets `use_custom_quant = False` on the layer for
good, so every later call took the generic product as well (`Linear.__call__`, pinned commit). With fp16 activations,
as Flash-Next feeds its DeltaNet alpha/beta projections, that product returns fp16: alpha and beta rounded to half,
2.4e-4 to 3.7e-4 of their largest value off float64 against 1.4e-7 on the kernel. A session's first symbolic prefill
call switched the layers over, so a session's first prompt ran on the kernel and later ones did not (mean KL 1.7e-2
over a prompt and 16 tokens), and every served request ran on the rounded product: the warm-up's first stage makes
such a call before any program is captured, and the saved programs kept the setting
(docs/04-qwen3.8-flash-next.md, "A session's first prompt").
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable, Iterable
from typing import Any

from tinygrad import Tensor, dtypes
from tinygrad.helpers import prod
from tinygrad.llm import model as llm_model
from tinygrad.llm.kernels import amd

from tinyllm.tg.kernels import (
    decode_mma,
    deltafuse,
    dense,
    densemm,
    gemm,
    hc,
    iq4xs,
    moe_mm,
    moe_rows,
    moe_select,
    moe_small,
    q4,
    q6k,
    q8,
    q8r,
    q45k,
    qsa,
    wmma,
)

ENV = "TINYLLM_KERNELS"  # "all" (default), "none", or a comma-separated subset of KERNELS
KERNELS = ("dense", "dense_mm", "q4", "q45k", "iq4xs", "q6k", "q8", "attention", "moe", "moe_mm", "qsa", "hc", "delta")
Run = Callable[[Any, Tensor, Callable[[Any, Tensor], Tensor]], Tensor]  # (layer, x, tinygrad's own call)
# prefill-only kernels: they take over tinygrad's packed weights and hand the rows they do not serve back to it
_PREFILL: dict[str, tuple[Callable[[Any], Any], Run]] = {
    "q45k": (q45k.find_q45k, q45k.q45k_linear),
    "iq4xs": (iq4xs.find_iq4xs, iq4xs.iq4xs_linear),
    "q6k": (q6k.find_q6k, q6k.q6k_linear),
    "q8": (q8.find_q8, q8.q8_linear),
}
_enabled: set[str] = set()
# the most rows tinygrad's fp16 matrix-vector kernel takes in a call of symbolic length (`amd.Linear.__call__`);
# larger calls of the layers it serves run `_small_float`
F16_ROWS = 32


def _small_float(layer: Any, x: Tensor) -> Tensor:
    """A layer with an fp16 copy (`keep_f16`), more than F16_ROWS rows: the product of its fp16 weights with x in
    float32, float32 out, as the fp16 kernel computes it (the products are exact, the sums in another order)."""
    out = x.float().linear(layer._tinyllm_f16.float().transpose())
    return out if layer.bias is None else out + amd._view_back(layer.bias).float()


def _tinygrad(original: Callable[[Any, Tensor], Tensor]) -> Callable[[Any, Tensor], Tensor]:
    """tinygrad's `Linear.__call__` (`original`), with the calls of more than F16_ROWS rows of a layer that has an
    fp16 copy taken by `_small_float`: tinygrad would turn its fp16 kernel off for that layer for good."""

    def call(layer: Any, x: Tensor) -> Tensor:
        if "_tinyllm_f16" in layer.__dict__ and int(prod(x.max_shape[:-1])) > F16_ROWS:
            return _small_float(layer, x)
        return original(layer, x)

    return call


def _dense(layer: Any, x: Tensor, fallback: Callable[[Any, Tensor], Tensor]) -> Tensor:
    """BF16/F16 layers: matrix cores for the rows dense_mm serves, the decode kernel for the others."""
    tokens = int(prod(x.shape[:-1]))
    min_out = densemm.MIN_OUT_FEATURES_DENSE if tokens >= densemm.DENSE_ROWS else densemm.MIN_OUT_FEATURES
    if "dense_mm" in _enabled and densemm.serves(layer, x, min_out):
        return densemm.dense_mm_linear(layer, x)
    return dense.dense_linear(layer, x) if "dense" in _enabled else fallback(layer, x)


def _f32(layer: Any, x: Tensor, fallback: Callable[[Any, Tensor], Tensor]) -> Tensor:
    """F32 layers with many outputs (Flash-Next's expert router): large prefill calls on the tiled kernel, smaller
    ones on the per-wave loop; the rest (decoding) keeps tinygrad's kernel."""
    if densemm.GEMM and gemm.serves(layer, x, dense.GGML_F32):
        return gemm.gemm_linear(layer, layer._tinyllm_dense[1], dense.GGML_F32, x)
    return densemm.dense_mm_linear(layer, x) if densemm.serves(layer, x) else fallback(layer, x)


_RUN: dict[str, Run] = {
    "dense": _dense,
    "f32": _f32,
    "q4": lambda layer, x, fallback: q4.q4_linear(layer, x),
    **{name: run for name, (_, run) in _PREFILL.items()},
}
_UNSET = object()


def requested(environ: dict[str, str] | None = None) -> tuple[str, ...]:
    """The kernels TINYLLM_KERNELS asks for."""
    value = (os.environ if environ is None else environ).get(ENV, "all").strip().lower()
    if value in ("", "all", "1"):
        return KERNELS
    if value in ("none", "0"):
        return ()
    names = tuple(n.strip() for n in value.split(",") if n.strip())
    if unknown := [n for n in names if n not in KERNELS]:
        raise ValueError(f"{ENV}: unknown kernel(s) {unknown}; choose from {list(KERNELS)}, 'all' or 'none'")
    return names


def _eligible(layer: Any) -> bool:
    return bool(
        layer.ggml_type is None
        and layer.groups == 1
        and layer.weight_scale_inv is None
        and layer.in_features % 32 == 0
        and layer.weight.uop.axis is None
        and amd.amd_custom_kernels_supported(layer.weight.device)
    )


def kernel_of(layer: Any) -> str | None:
    """The kernel the hook runs `layer` on, chosen at its first call (here if it has not been called yet); "q8"
    means its weights are now tinygrad's packed Q8_0 words (`layer.weight`, `layer.ggml_type`)."""
    kernel = layer.__dict__.get("_tinyllm_kernel", _UNSET)
    if kernel is _UNSET:
        kernel = layer._tinyllm_kernel = _choose(layer)
    return kernel  # type: ignore[no-any-return]


def _choose(layer: Any) -> str | None:
    layer._tinyllm_dense = layer._tinyllm_q4 = None
    if not _eligible(layer):
        return None
    if _enabled & {"dense", "dense_mm"} and (found := dense.find_dense(layer.weight)) is not None:
        layer._tinyllm_dense = found
        return "dense"
    if (
        "dense_mm" in _enabled
        and layer.out_features >= densemm.MIN_OUT_FEATURES
        and (found := dense.find_f32(layer.weight)) is not None
    ):
        layer._tinyllm_dense = found  # prefill rows on the matrix cores; decoding keeps tinygrad's kernel
        return "f32"
    if "q4" in _enabled and (found := q4.find_q4(layer.weight, layer.in_features)) is not None:
        layer._tinyllm_q4 = found
        return "q4"
    for name, (find, _) in _PREFILL.items():
        if name in _enabled and (found := find(layer)) is not None:
            # take over tinygrad's own packing so its decode kernel still serves the rows this kernel does not
            layer.ggml_type, layer.weight, layer.shard_axis = found[0], found[1], None
            return name
    return None


def _choose_experts(layer: Any) -> tuple[int, Tensor] | None:
    if "moe" not in _enabled or not (
        layer.ggml_type is None
        and layer.weight_scale_inv is None
        and layer.use_custom_quant
        and not hasattr(layer, "bias")
        and layer.in_features % 32 == 0
        and layer.weight.uop.axis is None
        and amd.amd_custom_kernels_supported(layer.weight.device)
    ):
        return None
    return moe_small.find_small(layer.weight, layer.in_features)


def _install_experts() -> None:
    original = amd.ExpertWeights.__call__
    if getattr(original, "_tinyllm_hook", False):
        return

    def __call__(self: Any, sel: Tensor, x: Tensor) -> Tensor:
        grouped = self.__dict__.get("_tinyllm_moe_mm", _UNSET)
        if grouped is _UNSET:
            grouped = self._tinyllm_moe_mm = moe_mm.find(self) if "moe_mm" in _enabled else None
        if grouped is not None and moe_mm.serves(self, sel):
            return moe_mm.grouped_linear(self, grouped, sel, x)
        found = self.__dict__.get("_tinyllm_moe", _UNSET)
        if found is _UNSET:
            found = self._tinyllm_moe = _choose_experts(self)
        if "moe" in _enabled and moe_rows.serves(self, sel, found):  # a few rows: each expert read once
            return moe_rows.rows_linear(self, found, sel, x)
        return original(self, sel, x) if found is None else moe_small.moe_small_linear(self, found, sel, x)

    __call__._tinyllm_hook = True  # type: ignore[attr-defined]
    __call__.__wrapped__ = original  # type: ignore[attr-defined]
    amd.ExpertWeights.__call__ = __call__


def install(names: Iterable[str] = KERNELS) -> None:
    """Enable the named kernels (all by default) and install the hook once. Layers already called keep their choice."""
    names = tuple(names)
    if unknown := [n for n in names if n not in KERNELS]:
        raise ValueError(f"unknown kernel(s) {unknown}; choose from {list(KERNELS)}")
    _enabled.update(names)
    if "attention" in names and not hasattr(llm_model.flash_attention, "_tinyllm_original"):
        llm_model.flash_attention = decode_mma.decode_attention(llm_model.flash_attention)
    if "qsa" in names:
        qsa.install()
    if "moe_mm" in names:
        moe_mm.install()
    if "hc" in names:
        hc.install()
    if "delta" in names:
        deltafuse.install()
    if "moe" in names:
        moe_select.install()
    _install_experts()
    _install_f16()
    original = amd.Linear.__call__
    if getattr(original, "_tinyllm_hook", False):
        return
    tinygrad = _tinygrad(original)

    def __call__(self: Any, x: Tensor) -> Tensor:
        kernel = kernel_of(self)
        if kernel is None:
            return tinygrad(self, x)
        run = _RUN[kernel]  # rows a kernel does not serve go to tinygrad's own path (`tinygrad`)
        if isinstance(x.numel(), int):
            return run(self, x, tinygrad)
        # symbolic token count: run on the padded maximum and slice the garbage rows off; with one sequence the
        # valid rows come first, and the matrix-core kernels skip the token blocks past them
        rows = prod(x.shape[:-1]) if int(prod(x.max_shape[:-2])) == 1 else None
        with wmma.padded_rows(rows):
            out = run(self, x.pad_to(x.max_shape), tinygrad)
        return out.shrink(tuple((0, s) for s in (*x.shape[:-1], self.out_features)))

    __call__._tinyllm_hook = True  # type: ignore[attr-defined]
    __call__.__wrapped__ = original  # type: ignore[attr-defined]
    amd.Linear.__call__ = __call__


def _f16_eligible(layer: Any) -> bool:
    """Whether tinygrad's `Linear.__call__` (pinned commit) runs calls of a few rows of `layer` on its fp16
    matrix-vector kernel (`amd.f16_gemv`)."""
    w = layer.weight
    if layer.ggml_type is not None or layer.weight_scale_inv is not None or layer.groups != 1:
        return False
    if not (layer.use_custom_quant and amd.amd_custom_kernels_supported(w.device)) or w.uop.axis is not None:
        return False
    if w.dtype not in (dtypes.half, dtypes.float, dtypes.bfloat16) or layer.out_features > 2048:
        return False
    if layer.in_features % (amd.WARP_SIZE * 4):
        return False
    from tinygrad.llm.kernels.amd_gguf import find_packed

    return find_packed(w, layer.in_features) is None  # quantized weights take the quantized kernels


def keep_f16(*roots: Any) -> int:
    """Realize, once, the fp16 weights `amd.f16_gemv` reads for every eligible layer under `roots` (models,
    blocks, an MTP block), before any program is built or loaded; returns how many. With `install`, the kernel then
    reads them instead of converting the weights again on every call."""
    found = 0

    def keep(layer: Any) -> None:
        nonlocal found
        if "_tinyllm_f16" not in layer.__dict__ and _f16_eligible(layer):
            layer._tinyllm_f16 = amd._view_back(layer.weight).contiguous().realize()
            found += 1

    _visit_layers(roots, keep)
    return found


def keep_q8r(*roots: Any) -> int:
    """Repack, once, the weights of every Q8_0 layer under `roots` that the hook runs on its "q8" kernel into the
    aligned arrays `q8r` reads (`layer._tinyllm_q8r`), before any program is built or loaded; returns how many."""
    found = 0

    def keep(layer: Any) -> None:
        nonlocal found
        if "_tinyllm_q8r" in layer.__dict__ or not _eligible(layer) or q8.find_q8(layer) is None:
            return
        if kernel_of(layer) == "q8" and layer.groups == 1:
            layer._tinyllm_q8r = q8r.repack(layer.weight, int(layer.out_features), int(layer.in_features))
            found += 1

    _visit_layers(roots, keep)
    return found


def _visit_layers(roots: Iterable[Any], fn: Callable[[Any], None]) -> None:
    """`fn` on every `amd.Linear` under `roots` (models, blocks, an MTP block), each once."""
    seen: set[int] = set()

    def visit(obj: Any) -> None:
        if id(obj) in seen or isinstance(obj, Tensor) or obj is None:
            return
        seen.add(id(obj))
        if isinstance(obj, amd.Linear):
            fn(obj)
            return
        if isinstance(obj, (list, tuple)):
            for item in obj:
                visit(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                visit(item)
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(("tinygrad.llm", "tinyllm")):
            for item in vars(obj).values():
                visit(item)

    for root in roots:
        visit(root)


def _install_f16() -> None:
    original = amd.f16_gemv
    if getattr(original, "_tinyllm_hook", False):
        return

    def f16_gemv(layer: Any, x: Tensor) -> Tensor:
        weight = layer.__dict__.get("_tinyllm_f16")
        if weight is None:
            return original(layer, x)
        tokens = int(prod(x.shape[:-1]))
        x = x.contiguous()
        out = Tensor.empty(tokens, layer.out_features, dtype=dtypes.float32, device=x.device)
        fxn = functools.partial(
            amd._amd_f16_gemv_kernel, in_features=layer.in_features, out_features=layer.out_features, tokens=tokens
        )
        srcs: tuple[Any, ...] = (out, weight.reshape(-1), x.reshape(tokens, layer.in_features))
        if layer.bias is not None:
            srcs += (amd._view_back(layer.bias),)
        return Tensor.custom_kernel(*srcs, fxn=fxn)[0].reshape(*x.shape[:-1], layer.out_features)

    f16_gemv._tinyllm_hook = True  # type: ignore[attr-defined]
    f16_gemv.__wrapped__ = original  # type: ignore[attr-defined]
    amd.f16_gemv = f16_gemv


def installed() -> tuple[str, ...]:
    """The kernels enabled in this process, in a fixed order; empty when the hook is not installed."""
    if not getattr(amd.Linear.__call__, "_tinyllm_hook", False):
        return ()
    return tuple(k for k in KERNELS if k in _enabled)
