"""How Qwen4-35B-A3B's modules reach its own kernel paths, with nothing of `tinyllm.tg.kernels` edited.

`tinyllm.tg.kernels.hook` routes every model's layers and blocks through hooks it installs on tinygrad's classes
(`amd.Linear.__call__`, `amd.ExpertWeights.__call__`, `TransformerBlock._attention`, `GatedDeltaNetBlock._attention`,
`FFNBlock._feed_forward`, `GatedResidual.__call__`). Qwen4's session gives its own modules subclasses of those
classes (`adopt`, at load, before any call), whose methods take Qwen4's copies (tinyllm.qwen4.tg.kernels) for the calls
those copies change and hand every other call to the class they derive from, so to the same hook as before:

  Attention      the sparse attention's selection and output projection (`tinyllm.qwen4.tg.kernels.qsa`)
  Delta          the DeltaNet prefill's output projection (`tinyllm.qwen4.tg.kernels.deltafuse`)
  FFN            (both kinds of block) the grouped experts with Q6_K and the shared expert's tiled gemm
                 (`tinyllm.qwen4.tg.kernels.moe_mm`)
  GatedResidual  the down and up projections of the gated residual's prefill (`tinyllm.qwen4.tg.kernels.hc`)
  Experts        expert layers of a type only Qwen4's grouped kernel reads (Q6_K) (`moe_mm`)

and its BF16 and F16 linear layers run under the linear hook as kernel DENSE_KERNEL (`_dense`): whole blocks of
prefill rows on the tiled gemm (`tinyllm.qwen4.tg.kernels.gemm`), the other rows as the hook's "dense" kernel runs them.
That name is added to the hook's table of kernels; no other model's layer is given it.

A module of any other model keeps its class and never reaches this code. The subclasses keep each method in the
place the hooks have theirs: the mixins sit above the class tinyllm's hook patches, below tinyllm's own subclasses
(`tinyllm.qwen4.tg.speculative.SpecDelta`, `tinyllm.qwen4.tg.mtp.StreamMTP`).

`keep_f16` and `keep_q8r` are the hook's, realizing a model's tensors in one call: every `realize` walks all live
tensors' graphs (`tinyllm.qwen4.tg.shard`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from tinygrad import Tensor, UOp, dtypes
from tinygrad.llm import model as llm_model
from tinygrad.llm.kernels import amd

from tinyllm.qwen4.tg.kernels import deltafuse as q4_deltafuse
from tinyllm.qwen4.tg.kernels import gemm, moe_mm
from tinyllm.qwen4.tg.kernels import hc as q4_hc
from tinyllm.qwen4.tg.kernels import qsa as q4_qsa
from tinyllm.tg.kernels import deltafuse, dense, hc, hook, q8, qsa

DENSE_KERNEL = gemm.DENSE_KERNEL
_UNSET = object()


def _dense(layer: Any, x: Tensor, fallback: Callable[[Any, Tensor], Tensor]) -> Tensor:
    """A BF16/F16 layer: the tiled kernel for whole blocks of prefill rows, the rest as the hook's "dense" kernel."""
    ggml_type, words = layer._tinyllm_dense
    if (
        gemm.DENSE
        and "dense_mm" in hook._enabled
        and ggml_type in gemm.DENSE_TYPES
        and gemm.serves(layer, x, ggml_type)
    ):
        return gemm.gemm_linear(layer, words, ggml_type, x)
    return hook._dense(layer, x, fallback)


class FFN(llm_model.FFNBlock):  # type: ignore[misc]
    """A block's feed-forward: the grouped experts of Qwen4's `moe_mm` where its `fused_serves`."""

    def _feed_forward(self, x: Tensor, tokens: Tensor | None = None) -> Tensor:
        if moe_mm.fused_serves(self, x):
            return moe_mm.moe_forward(self, x)
        return super()._feed_forward(x, tokens)


class Attention(llm_model.TransformerBlock, FFN):  # type: ignore[misc]
    """A sparse attention block: Qwen4's `qsa._attention` where `tinyllm.tg.kernels.qsa.serves`."""

    def _attention(self, x: Tensor, start_pos: Any, idx_mask: Tensor | None = None) -> Tensor:
        if qsa.serves(self, x, start_pos):
            return q4_qsa._attention(self, x, start_pos)
        return super()._attention(x, start_pos, idx_mask)


class Delta(llm_model.GatedDeltaNetBlock, FFN):  # type: ignore[misc]
    """A DeltaNet block: Qwen4's `deltafuse.prefill` where `tinyllm.tg.kernels.deltafuse`'s hook takes the call."""

    def _attention(self, x: Tensor, start_pos: Any, idx_mask: Tensor | None = None) -> Tensor:
        if len(start_pos) == 1 and isinstance(start_pos[0], UOp) and deltafuse.serves(self, x):
            return q4_deltafuse.prefill(self, x, start_pos)
        return super()._attention(x, start_pos, idx_mask)


class GatedResidual(llm_model.GatedResidual):  # type: ignore[misc]
    """A gated residual: Qwen4's prefill path (`tinyllm.qwen4.tg.kernels.hc.call`) where `tinyllm.tg.kernels.hc`'s hook
    runs its own, the calls of a few rows and the others as there."""

    def __call__(self, xs: Tensor, sublayer: Any) -> tuple[Tensor, Tensor | None]:
        if hc.serves(self, xs) and not hc.serves(self, xs, small=True):
            return q4_hc.call(self, xs, sublayer)
        return super().__call__(xs, sublayer)  # type: ignore[no-any-return]


class Experts(amd.ExpertWeights):  # type: ignore[misc]
    """Expert layers: prefill calls on Qwen4's grouped kernel (`moe_mm`, Q6_K too), the others as the hook runs
    them (a few rows, the small types, tinygrad's kernels)."""

    def __call__(self, sel: Tensor, x: Tensor) -> Tensor:
        if "moe_mm" in hook._enabled:
            grouped = self.__dict__.get(moe_mm.FOUND, _UNSET)
            if grouped is _UNSET:
                grouped = self.__dict__[moe_mm.FOUND] = moe_mm.find(self)
            if grouped is not None and moe_mm.serves(self, sel):
                return moe_mm.grouped_linear(self, grouped, sel, x)
        return super().__call__(sel, x)


# tinygrad's classes and the subclasses Qwen4's modules take (`adopt`): the class must match exactly
CLASSES: dict[type, type] = {
    llm_model.TransformerBlock: Attention,
    llm_model.GatedDeltaNetBlock: Delta,
    llm_model.GatedResidual: GatedResidual,
    amd.ExpertWeights: Experts,
}


def _route_dense(layer: Any) -> bool:
    """Give a BF16 or F16 linear layer the kernel DENSE_KERNEL, as the hook would give it "dense" at its first call
    (`hook._choose`); other layers are left to that call."""
    if "_tinyllm_kernel" in layer.__dict__ or not (hook._enabled & {"dense", "dense_mm"}) or not hook._eligible(layer):
        return False
    found = dense.find_dense(layer.weight)
    if found is None:
        return False
    layer._tinyllm_dense, layer._tinyllm_q4 = found, None
    layer._tinyllm_kernel = DENSE_KERNEL
    return True


def adopt(*roots: Any) -> dict[str, int]:
    """Give the modules under `roots` (a model, an MTP block) Qwen4's classes (`CLASSES`) and its BF16 and F16 layers
    the kernel DENSE_KERNEL; returns how many of each. Run after the hook is installed and before any call."""
    hook._RUN[DENSE_KERNEL] = _dense
    seen: set[int] = set()
    counts: dict[str, int] = {}

    def visit(obj: Any) -> None:
        if id(obj) in seen or isinstance(obj, Tensor) or obj is None:
            return
        seen.add(id(obj))
        if isinstance(obj, (list, tuple)):
            for item in obj:
                visit(item)
        elif isinstance(obj, dict):
            for item in obj.values():
                visit(item)
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(("tinygrad.llm", "tinyllm")):
            cls = CLASSES.get(type(obj))
            if cls is not None:
                obj.__class__ = cls
                counts[cls.__name__] = counts.get(cls.__name__, 0) + 1
            elif type(obj) is amd.Linear and _route_dense(obj):
                counts[DENSE_KERNEL] = counts.get(DENSE_KERNEL, 0) + 1
            for item in list(vars(obj).values()):
                visit(item)

    for root in roots:
        visit(root)
    return counts


def keep_f16(*roots: Any) -> int:
    """`hook.keep_f16`, the fp16 weights realized in one call."""
    made: list[Tensor] = []

    def keep(layer: Any) -> None:
        if "_tinyllm_f16" not in layer.__dict__ and hook._f16_eligible(layer):
            layer._tinyllm_f16 = amd._view_back(layer.weight).contiguous()
            made.append(layer._tinyllm_f16)

    hook._visit_layers(roots, keep)
    _realize(made)
    return len(made)


def keep_q8r(*roots: Any) -> int:
    """`hook.keep_q8r`, the repacked arrays realized in one call."""
    made: list[Tensor] = []

    def keep(layer: Any) -> None:
        if "_tinyllm_q8r" in layer.__dict__ or not hook._eligible(layer) or q8.find_q8(layer) is None:
            return
        if hook.kernel_of(layer) == "q8" and layer.groups == 1:
            out_features, in_features = int(layer.out_features), int(layer.in_features)
            layer._tinyllm_q8r = repack(layer.weight, out_features, in_features)
            made.extend(layer._tinyllm_q8r)

    hook._visit_layers(roots, keep)
    _realize(made)
    return len(made) // 2


def repack(packed: Tensor, out_features: int, in_features: int) -> tuple[Tensor, Tensor]:
    """`tinyllm.tg.kernels.q8r.repack`, left unrealized (`keep_q8r` realizes a model's together)."""
    groups = in_features // 32
    words = packed.reshape(out_features, groups, 17)
    scales = words[:, :, 0].bitcast(dtypes.half).contiguous()
    pairs = words[:, :, 1:].reshape(out_features, groups, 8, 2).cast(dtypes.uint32)
    weights = (pairs[..., 0] | (pairs[..., 1] << 16)).contiguous()
    return weights, scales


def _realize(tensors: list[Tensor]) -> None:
    """`tensors` realized in one call (none: nothing)."""
    if tensors:
        tensors[0].realize(*tensors[1:])
