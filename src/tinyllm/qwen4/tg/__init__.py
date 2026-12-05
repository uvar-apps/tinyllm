"""Qwen4-35B-A3B's tinygrad-side code: its session, MTP block, tokenizer, loading and kernel paths.

`tinyllm.tg` is imported first: it chooses tinygrad's device before tinygrad is imported (tinyllm.device).
"""

import tinyllm.tg  # noqa: F401
