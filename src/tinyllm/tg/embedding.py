"""Token embedding lookups that decode only the rows they read.

tinygrad keeps a GGUF table packed and decodes it lazily (`gguf_shard`); `nn.Embedding` is a masked sum over the
vocabulary of the decoded table. For the types whose decoder reads a codebook (the IQ types, MXFP4), the codebook
read is itself a masked sum, so the scheduler cannot fuse the decoding into the lookup: a program with more than one
lookup (any prefill call, a verify, the draft program's steps) writes the whole decoded table out as float32 first.
For Qwen3.8-Flash-Next `UD-IQ4_XS` (an IQ4_XS table of 248,320 x 2,560) that is 2.4 GiB in every such program, about
40 GiB over the programs a server builds, and 27 ms a call (tinygrad's lookup of 5 or 2,048 tokens) against 6 ms here.

`lookup` reads the packed rows of the tokens first and decodes only those, with tinygrad's own decoder, so the values
are the same bits. Tables of other types (Q8_0, F16, ...) keep tinygrad's lookup, which already fuses.
"""

from __future__ import annotations

from typing import Any, cast

from tinygrad import Tensor, dtypes
from tinygrad.helpers import prod
from tinygrad.llm.gguf import ggml_data_to_tensor
from tinygrad.nn import _embedding_fwd

# GGML type ids whose decoding in `ggml_data_to_tensor` reads a codebook: IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ4_NL,
# IQ3_S, IQ2_S, IQ4_XS, IQ1_M, MXFP4
CODEBOOK_TYPES = frozenset({16, 17, 18, 19, 20, 21, 22, 23, 29, 39})


def packed_table(emb: Any) -> tuple[int, Tensor] | None:
    """(ggml type, packed rows (vocab, words)) of an embedding whose table tinygrad decodes through a codebook, else
    None. Found once per embedding and kept on it."""
    if not hasattr(emb, "_tinyllm_packed"):
        from tinygrad.llm.kernels.amd_gguf import find_packed

        weight, found = emb.weight, None
        if weight.ndim == 2 and isinstance(weight.shape[0], int) and isinstance(weight.shape[1], int):
            vocab, dim = weight.shape
            words = find_packed(weight, dim)
            if words is not None and words[0] in CODEBOOK_TYPES and words[1].numel() % vocab == 0:
                found = (words[0], words[1].reshape(vocab, words[1].numel() // vocab))
        emb._tinyllm_packed = found
    return cast("tuple[int, Tensor] | None", emb._tinyllm_packed)


def lookup(emb: Any, tokens: Tensor) -> Tensor:
    """`emb(tokens)` (tokens (..., T), T may be symbolic): for a codebook table, the packed rows of the tokens and
    then their decoding; otherwise tinygrad's lookup."""
    found = packed_table(emb)
    if found is None:
        return emb(tokens)
    ggml_type, rows = found
    dim = emb.weight.shape[1]
    picked = _embedding_fwd(rows, tokens)  # (..., T, words): one packed row a token
    decoded = ggml_data_to_tensor(picked.bitcast(dtypes.uint8).flatten(), prod(tokens.shape) * dim, ggml_type)
    return decoded.reshape(*tokens.shape, dim).cast(emb.weight.dtype)
