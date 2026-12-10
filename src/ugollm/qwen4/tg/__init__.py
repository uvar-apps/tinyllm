"""Qwen4-35B-A3B's tinygrad-side code: its session, MTP block, tokenizer, loading and kernel paths.

`ugollm.tg` is imported first: it chooses tinygrad's device before tinygrad is imported (ugollm.device).
"""

import ugollm.tg  # noqa: F401
