"""Pieces of Qwen4-35B-A3B's speculative decoding that run on the CPU: its draft head (tinyllm.qwen4.tg.mtp), which
takes the rows of the most frequent tokens and a few more, quantized to Q4_0 as ggml does."""

from __future__ import annotations

import numpy as np
from test_speculative import _q4_0_reference  # ggml's quantize_row_q4_0_ref


def test_draft_head_takes_the_extra_rows_after_the_first() -> None:
    from tinyllm.qwen4.tg.mtp import _take, draft_head  # first: tinyllm.tg picks tinygrad's device
    from tinyllm.tg import Tensor

    rng = np.random.default_rng(1)
    w = rng.standard_normal((50, 64)).astype(np.float16)
    extra = (40, 41, 42, 45, 49, 49, 49)  # runs: 40-42, 45, 49 three times
    assert np.array_equal(_take(Tensor(w), extra).numpy(), w[list(extra)])

    class Output:
        weight, in_features = Tensor(w), 64

    head = draft_head(Output(), 16, extra)
    assert head.weight.numpy().tobytes() == _q4_0_reference(np.concatenate([w[:16], w[list(extra)]]))
    assert int(head.weight.shape[0]) * 2 == (16 + len(extra)) * 64 // 32 * 18
