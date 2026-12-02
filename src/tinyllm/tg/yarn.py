"""YaRN: positions past the context a model was trained for (its file's `<arch>.context_length`, "native").

YaRN (Peng et al., 2023) stretches the rotary position encoding by a factor s. Rotary pairs that turn many times
over the native context keep their frequency, those that turn less than once are slowed down by s, and the ones
between blend linearly; beta_fast 32 and beta_slow 1 turns bound that ramp. cos and sin also grow by 0.1 ln s + 1.
tinygrad's `precompute_freqs_cis` computes that table from a `YaRNConfig` as Hugging Face's `rope_type: yarn` does,
and so do llama.cpp (`--rope-scaling yarn`) and Gufo (`--enable-yarn`). For Qwen3.8 (64 rotary dimensions, base
10,000,000, native 262,144) pairs 0-13 keep their frequency, 14-22 blend and 23-31 are divided by s.

Every rotation of a tinygrad model goes through that one table: attention's queries and keys, the sparse
attention's indexer (tinyllm.tg.kernels.qsa) and the MTP block, which is built from the model's config.

The GGUF files of Qwen3.8 carry no `rope.scaling` keys, and tinygrad's `Transformer.from_gguf` caps the context at
the file's. `loading` amends the keys as the file is read: the context raised to the session's and, for `fixed`,
YaRN at context / native with the original context pinned to the native one (left alone, tinygrad would take the
raised context for it and move the ramp).

- `fixed`: one factor, context / native, for every position of every request, as llama.cpp's
  `--rope-scaling yarn --rope-scale s --yarn-orig-ctx 262144`. Requests within the native context change too: Gufo
  measured 4 of 5 greedy 384-token answers changed at factor 1.5625 (its docs/internal/models/qwen3.8-flash-next/
  QUALITY.md, "Extended context (YaRN)").
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import tinygrad.llm.model as llm_model

MODES = ("fixed",)
BETA_FAST, BETA_SLOW = 32.0, 1.0  # Hugging Face's and llama.cpp's defaults, and tinygrad's when a file has none


@dataclass(frozen=True)
class Scaling:
    """YaRN for a session: the model's native context and how the factor is chosen."""

    native: int
    mode: str = "fixed"

    def largest(self, context: int) -> float:
        """The factor that covers `context` positions."""
        return context / self.native


def native_context(kv: Mapping[str, Any]) -> int | None:
    """The context the model was trained for, None if its file does not say."""
    native = kv.get(f"{kv.get('general.architecture', '')}.context_length")
    return int(native) if native else None


def check(kv: Mapping[str, Any], context: int, mode: str | None) -> Scaling | None:
    """The scaling a session of `context` positions takes with `--yarn mode` (None: off). Raises ValueError for a
    context the model cannot hold that way: above the native one without YaRN, or YaRN where it would do nothing."""
    arch = str(kv.get("general.architecture", ""))
    native = native_context(kv)
    if mode is None:
        if native is not None and context > native:
            raise ValueError(
                f"a context of {context} is above the {native} tokens the model was trained for: add --yarn fixed"
            )
        return None
    if mode not in MODES:
        raise ValueError(f"--yarn takes one of {', '.join(MODES)}, not {mode}")
    if native is None or f"{arch}.rope.freq_base" not in kv:
        raise ValueError("--yarn needs a model with rotary positions and a native context in its file")
    if kv.get(f"{arch}.rope.scaling.type") not in (None, "none"):
        raise ValueError(f"the model's file already scales its positions ({kv[f'{arch}.rope.scaling.type']})")
    if context <= native:
        raise ValueError(f"--yarn needs --ctx above the model's native {native} tokens, where it changes something")
    return Scaling(native, mode)


def amended(kv: Mapping[str, Any], scaling: Scaling, context: int) -> dict[str, Any]:
    """A file's keys as a session of `context` positions with `scaling` reads them."""
    arch = str(kv["general.architecture"])
    keys = {**kv, f"{arch}.context_length": context}
    if scaling.mode == "fixed":
        keys[f"{arch}.rope.scaling.type"] = "yarn"
        keys[f"{arch}.rope.scaling.factor"] = scaling.largest(context)
        keys[f"{arch}.rope.scaling.original_context_length"] = scaling.native
        keys[f"{arch}.rope.scaling.yarn_beta_fast"] = BETA_FAST
        keys[f"{arch}.rope.scaling.yarn_beta_slow"] = BETA_SLOW
    return keys


@contextlib.contextmanager
def loading(scaling: Scaling | None, context: int) -> Iterator[None]:
    """tinygrad's `Transformer.from_gguf` reading the file's keys `amended` while inside (nothing changes for
    None)."""
    if scaling is None:
        yield
        return
    parse = llm_model.gguf_parse

    def amended_parse(*args: Any, **kwargs: Any) -> Any:
        kv, entries = parse(*args, **kwargs)
        return amended(kv, scaling, context), entries

    llm_model.gguf_parse = amended_parse
    try:
        yield
    finally:
        llm_model.gguf_parse = parse
