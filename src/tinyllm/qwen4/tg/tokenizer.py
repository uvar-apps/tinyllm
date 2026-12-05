"""Qwen4-35B-A3B's tokenizer, and its chat encoder as the server's chat template.

`tokenizer.ggml.pre` is `qwen4`, which the pinned tinygrad does not know: it is Qwen3.5's split with
`ignore_merges` (llama.cpp 74e7f4465), where a piece that is a vocabulary entry stays one token, which tinygrad's
`_encode_word` always does. So tinygrad reads it as `qwen35` (`PRESETS`).

The server (`tinyllm.server.app`, unchanged) renders a chat prompt with its template's `render` and tokenizes the text
with the tokenizer's `encode`. Qwen4's prompts come from its official encoder (`tinyllm.qwen4.chat.Qwen4Chat`), which
tokenizes each segment on its own and message data as plain text, so the tokens are not those of the rendered text.
`Qwen4Template.render` returns the text as a `Prompt`, a `str` that carries the encoder's tokens, and
`Qwen4Tokenizer.encode` returns those tokens for it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from tinygrad.llm.tokenizer import SimpleTokenizer

from tinyllm.qwen4.chat import Qwen4Chat
from tinyllm.tg.tokenizer import GGUFTokenizer

# pre-tokenizers the pinned tinygrad does not know, by the one it splits the same way
PRESETS = {"qwen4": "qwen35"}


def tinygrad_kv(kv: Mapping[str, Any]) -> dict[str, Any]:
    """The GGUF metadata as tinygrad's tokenizer takes it: `tokenizer.ggml.pre` replaced per `PRESETS`."""
    out = dict(kv)
    if isinstance(pre := out.get("tokenizer.ggml.pre"), str) and pre in PRESETS:
        out["tokenizer.ggml.pre"] = PRESETS[pre]
    return out


def simple_tokenizer(kv: Mapping[str, Any]) -> SimpleTokenizer:
    """tinygrad's tokenizer for Qwen4's metadata."""
    return SimpleTokenizer.from_gguf_kv(tinygrad_kv(kv))


class Prompt(str):
    """A rendered prompt's text with the token ids its encoder made (`Qwen4Template`)."""

    ids: tuple[int, ...]

    def __new__(cls, text: str, ids: Sequence[int]) -> Prompt:
        prompt = super().__new__(cls, text)
        prompt.ids = tuple(ids)
        return prompt


class Qwen4Tokenizer(GGUFTokenizer):
    """`GGUFTokenizer` for Qwen4's pre-tokenizer, which also encodes plain text (`encode_ordinary`) and hands back a
    `Prompt`'s own tokens."""

    def __init__(self, kv: Mapping[str, Any]) -> None:
        super().__init__(tinygrad_kv(kv))

    def encode(self, text: str) -> list[int]:
        if isinstance(text, Prompt):
            return list(text.ids)
        return super().encode(text)

    def encode_ordinary(self, text: str) -> list[int]:
        """`text` as plain text, without looking for control tokens in it (a chat message's data)."""
        return list(self._piece(text))


class Qwen4Template:
    """Qwen4's encoder where the server takes a chat template: `render` gives a `Prompt`."""

    def __init__(self, tokenizer: Qwen4Tokenizer, chat: Qwen4Chat | None = None) -> None:
        self.tokenizer, self.chat = tokenizer, chat or Qwen4Chat()

    def render(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> Prompt:
        text, ids = self.chat.prompt(self.tokenizer, messages, **kwargs)
        return Prompt(text, ids)
