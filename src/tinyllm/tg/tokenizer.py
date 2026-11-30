"""tinygrad's GGUF tokenizer (tinygrad.llm.tokenizer.SimpleTokenizer) as a tinyllm.frontend.tokenizer.Tokenizer.

`SimpleTokenizer.encode` splits the text at special tokens and encodes each piece between them on its own, so a
chat prompt is encoded message by message (`<|im_start|>` and `<|im_end|>` delimit every message). An agent resends
its whole conversation with every request: pi's prompts of 17,000 to 30,000 tokens took 25 to 44 ms to encode at full
CPU clock, about three times that while the GPU decodes and the CPU clocks down, all of it before the first token.
`encode` here keeps the pieces it encoded (`CACHE` of them, the least recently used dropped) and encodes only pieces
it has not seen: the same function on the same pieces, so the same tokens.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

from tinygrad.llm.tokenizer import SimpleTokenizer

CACHE = 4096  # pieces of text between special tokens whose tokens `encode` keeps
SMALL = 64  # shorter pieces (a role name, a short tool result) are encoded again, cheaper than keeping them
# Qwen's generation config ends a turn on either token; the GGUF names only one of them as eos
EXTRA_END_TOKENS = ("<|im_end|>", "<|endoftext|>")


class GGUFTokenizer:
    def __init__(self, kv: Mapping[str, Any]) -> None:
        """`kv`: the GGUF metadata with the vocabulary arrays read in full."""
        self._tok = SimpleTokenizer.from_gguf_kv(dict(kv))
        tok = self._tok
        self.special_tokens: Mapping[str, int] = dict(tok._special_tokens)
        self.chat_template: str | None = tok.chat_template
        self.bos_token = tok.decode([tok.bos_id]) if tok.bos_id is not None else ""
        self.eos_token = tok.decode([tok.eos_id])
        ends = {tok.eos_id, tok.eot_id, tok.eom_id} | {tok._special_tokens.get(t) for t in EXTRA_END_TOKENS}
        self.end_tokens = frozenset(t for t in ends if t is not None)
        self.vocab_size = len(tok._tok2bytes)
        self._pieces: OrderedDict[str, tuple[int, ...]] = OrderedDict()

    def encode(self, text: str) -> list[int]:
        """`SimpleTokenizer.encode`, with the pieces between special tokens kept (module docstring)."""
        tok, pos = self._tok, 0
        tokens: list[int] = []
        for match in tok._split_to_sentence.finditer(text):
            tokens += self._piece(text[pos : match.start(0)])
            tokens.append(tok._special_tokens[match.group(0)])
            pos = match.end(0)
        return tokens + list(self._piece(text[pos:]))

    def _piece(self, text: str) -> tuple[int, ...] | list[int]:
        if len(text) < SMALL:
            return list(self._tok._encode_sentence(text))
        found = self._pieces.get(text)
        if found is None:
            found = self._pieces[text] = tuple(self._tok._encode_sentence(text))
            if len(self._pieces) > CACHE:
                self._pieces.popitem(last=False)
        else:
            self._pieces.move_to_end(text)
        return found

    def decode(self, tokens: list[int]) -> str:
        return str(self._tok.decode(tokens))

    def token_bytes(self, token: int) -> bytes:
        return bytes(self._tok._tok2bytes[token])

    def is_end(self, token: int) -> bool:
        return token in self.end_tokens
