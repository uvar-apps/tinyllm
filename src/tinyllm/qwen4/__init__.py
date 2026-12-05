"""Qwen4-35B-A3B (unsloth/Qwen4-35B-A3B-GGUF), on code of its own (docs/05-qwen4-35b-a3b.md).

Qwen4-35B-A3B has the architecture of Qwen3.8-Flash-Next (`qwen4exp`) at a smaller width, and runs on what tinyllm
built for that model, but where it needs something else it has its own copy in this package: its session, runner and
server entry, MTP block, tokenizer and chat encoder, and the kernel paths of its BF16 and F16 layers, Q6_K experts
and sparse attention selection (tinyllm.qwen4.tg.kernels). Nothing outside this package was changed for it, so every
other model runs the code it ran before Qwen4 was added. The one place that tells the two apart is `tinyllm serve`,
which hands a file `handles` accepts to `run`.

This module only reads a file's header; the rest of the package is imported when a Qwen4 file is served.
"""

from __future__ import annotations

import argparse
from pathlib import Path

ARCHITECTURE, WIDTH = "qwen4exp", 2048  # Qwen3.8-Flash-Next, the other `qwen4exp` model, is 2,560 wide


def handles(path: Path) -> bool:
    """Whether the GGUF at `path` is Qwen4-35B-A3B's: its architecture is `qwen4exp` and its width 2,048."""
    from tinyllm.weights import gguf

    kv = gguf.read(path, header_only=True).kv
    width = kv.get(f"{ARCHITECTURE}.embedding_length")
    return kv.get("general.architecture") == ARCHITECTURE and isinstance(width, (int, float)) and int(width) == WIDTH


def run(args: argparse.Namespace, path: Path) -> int:
    """`tinyllm serve` for a Qwen4-35B-A3B file (`tinyllm.qwen4.serve.main`)."""
    import tinyllm.qwen4.serve

    return tinyllm.qwen4.serve.main(args, path)
