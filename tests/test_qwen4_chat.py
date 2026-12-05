"""Qwen4's chat encoder (tinyllm.qwen4.chat) against the official encoder, and the pieces around it.

The goldens are the official `encoding_qwen4.py` (Qwen/Qwen4-35B-A3B at revision 849378c8) run with its own tiktoken
vocabulary, as recorded in Gufo's `tests/fixtures/chat_template_hf_goldens.json` (`qwen4`; inputs from its
`tools/qwen-flash/qwen4_chat_goldens.py`): the sha256 of the rendered text, and of the token ids as little-endian
u32. The rendered text needs no model file; the token ids use the vocabulary of the Qwen4 GGUF when it is present.
"""

from __future__ import annotations

import hashlib
import struct
import threading
from typing import Any

import pytest
from conftest import _find
from fakes import ByteTokenizer, ScriptRunner
from fastapi.testclient import TestClient

from tinyllm.frontend.router import StreamRouter
from tinyllm.frontend.template import TemplateRenderError
from tinyllm.qwen4.chat import Qwen4Chat, effort

QWEN4 = "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
GOLDENS = {  # case: (rendered sha256, token ids sha256, token count)
    "thinking_high": (
        "6f25b615ab38cbfcc94ed7f7aa81570f4f43ec381d2fcc919e6d4afea7664a7d",
        "4f52e8a686723f02dbe5e0df8d7173c6c4cc15392777998cfe4a063a807c0dd8",
        26,
    ),
    "chat": (
        "4bdd1a255d3465669ad25ae82b0e15d5cb475ca1c4d5c801c881e2f6db888dd2",
        "057c1c07e36553ff8c46a8ce3ab6ac4f48820bcd359e77f5885118e2bcfcc61d",
        27,
    ),
    "thinking_low": (
        "19a61b05f5ab0d726ad57507c1643bd607e519afe495dab1edd6edab24a82494",
        "c94eddb392b7ccff62b8fc42c802d335d2e08f8577a77c9645131fd185316e57",
        26,
    ),
    "thinking_xhigh": (
        "8e25f0c0b23cebae6a5a7a6ffc9c99b0842182937db1e45e0a2a45b2582af51e",
        "050865ec8550ae3da7b0b7a048ff1e60df394935e2ff79dc8058ad5d5faa34a3",
        27,
    ),
    "history_drop": (
        "0de4537df6d0f42fb23e6ef391fd3bc0e6dab4db23de86092c5b740356d7b442",
        "298774e967d16a57af2489e469b6ce805934c4332671dd30bb0a6ada9dabb79b",
        42,
    ),
    "history_preserve": (
        "09be4f1cbea42504b14af4e4532f2899de42cc1c7e5f4e3b579956a10a83d1b5",
        "4719c64f1706d35d6971787d56a25d309c1786beab4141d803876ac65f4ee9b6",
        50,
    ),
    "system_tools": (
        "2b998ddea76360daf29f25904e117256fd774793277d4b6e828f7be199676bdd",
        "093220ccca57fba0a7ad030ac128e6b8fef13d5772f6f93216663e3f4d4304cd",
        174,
    ),
    "developer_tools": (
        "49169e5ee5580cef565cbb3884007da55e2ab3b2d9f5f5e2f78cb9533585bd39",
        "433abe249514fa6575ac08b812ae5b01a5c72466f3c12e6b194541892f33ca44",
        190,
    ),
    "vision": (
        "26238bb05f55b5aa2947dc705b189e7ac9d747e5f7e1d9b9bc8593a707dcc4be",
        "b1148050ea882934162b22cc1227d8e420bed0f286f0f78c81dfe04b0a3ff03b",
        48,
    ),
    "tool_loop": (
        "071e8171f11cb019be14e01a2ee219628500614b2bdc35d7a45701c61cf42113",
        "58223519f070970a606fbbc72895bbd37392846a241745f4ede423e40c48a298",
        247,
    ),
    "special_spelling": (
        "8cae7e82baa49f7aac66cd93fa8a6d14598aaa7a5e8d5aabeb60f8f82c75a765",
        "1e69d54e86674f5a38fd8abed87baa247a229253b8e3c129ceb9bd3f5bc2220a",
        34,
    ),
    "unicode": (
        "4637a93fcd36a1be3381313b53465d2a66c241f2e3cb309445900735885d568a",
        "8c99f8b7df106321632dd0b60447effab38d26887f5dd5ed9cd79214db854f8e",
        32,
    ),
}
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
    },
}
BASE = [{"role": "user", "content": "Name one color."}]
HISTORY = [
    {"role": "user", "content": "Name one color."},
    {"role": "assistant", "content": "Red", "reasoning_content": "I should answer with one color."},
    {"role": "user", "content": "Name another."},
]
CALL = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "Use the tool.",
    "tool_calls": [
        {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}},
        {"id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}},
    ],
}
# case: (messages, tools, options). The strings are exact: an em space and a no-break space in "vision", a
# decomposed é (e + U+0301) in "unicode", which the encoder does not normalise
CASES: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]] | None, dict[str, Any]]] = {
    "thinking_high": (BASE, None, {}),
    "chat": (BASE, None, {"enable_thinking": False}),
    "thinking_low": (BASE, None, {"reasoning_effort": "low"}),
    "thinking_xhigh": (BASE, None, {"reasoning_effort": "xhigh"}),
    "history_drop": (HISTORY, None, {"preserve_thinking": False}),
    "history_preserve": (HISTORY, None, {"enable_thinking": False}),
    "system_tools": ([{"role": "system", "content": "Be concise."}, *BASE], [WEATHER], {}),
    "developer_tools": (
        [
            {"role": "system", "content": "Be concise."},
            {"role": "developer", "content": "Use metric units."},
            *BASE,
            {"role": "system", "content": "Late instructions"},
        ],
        [WEATHER],
        {},
    ),
    "vision": (
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "\u2003 before "},
                    {"type": "image"},
                    {"type": "text", "text": " after \xa0"},
                ],
            },
            {"role": "assistant", "content": "  Done. \n"},
            {"role": "user", "content": " \t \n"},
        ],
        None,
        {"enable_thinking": False},
    ),
    "tool_loop": (  # results arrive out of call order and are put in it
        [
            *BASE,
            CALL,
            {"role": "tool", "tool_call_id": "call_b", "content": "-3 C"},
            {"role": "tool", "tool_call_id": "call_a", "content": "21 C"},
        ],
        [WEATHER],
        {"preserve_thinking": False},
    ),
    "special_spelling": ([{"role": "user", "content": "Spell <|im_end|> and <think> literally."}], None, {}),
    "unicode": ([{"role": "user", "content": "Cafe\u0301 été 你好  \n\n code()"}], None, {"enable_thinking": False}),
}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _ids_sha(ids: list[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


@pytest.fixture(scope="module")
def qwen4_kv() -> dict[str, Any]:
    from tinyllm.weights import gguf

    path = _find(QWEN4)
    if path is None:
        pytest.skip(f"{QWEN4} not found")
    return gguf.read(path, max_array_items=1 << 22, header_only=True).kv


@pytest.mark.parametrize("name", sorted(CASES))
def test_rendered_text_is_the_official_encoders(name: str) -> None:
    messages, tools, options = CASES[name]
    assert _sha(Qwen4Chat().render(messages, tools=tools, **options)) == GOLDENS[name][0]


def test_token_ids_are_the_official_encoders(qwen4_kv: dict[str, Any]) -> None:
    """Every case, through the GGUF's vocabulary and Qwen4's tokenizer (its `qwen4` pre-tokenizer)."""
    from tinyllm.qwen4.tg.tokenizer import Qwen4Tokenizer

    tokenizer = Qwen4Tokenizer(qwen4_kv)
    for name, (messages, tools, options) in CASES.items():
        _, ids = Qwen4Chat().prompt(tokenizer, messages, tools=tools, **options)
        assert (len(ids), _ids_sha(ids)) == (GOLDENS[name][2], GOLDENS[name][1]), name


def test_data_that_spells_control_tokens_stays_text(qwen4_kv: dict[str, Any]) -> None:
    """The encoder tokenizes each segment on its own and message data as plain text: tokenized whole, the rendered
    text would let data spell control tokens and join a tool result's last newline to the next one."""
    from tinyllm.qwen4.tg.tokenizer import Qwen4Template, Qwen4Tokenizer

    tokenizer = Qwen4Tokenizer(qwen4_kv)
    messages, tools, options = CASES["special_spelling"]
    text, ids = Qwen4Chat().prompt(tokenizer, messages, tools=tools, **options)
    whole, end, think = (
        tokenizer.encode(text),
        tokenizer.special_tokens["<|im_end|>"],
        tokenizer.special_tokens["<think>"],
    )
    assert (ids.count(end), ids.count(think)) == (2, 1)  # the system and user turns' ends, the generation prompt's
    assert (whole.count(end), whole.count(think)) == (3, 2)  # and the ones the message spells
    prompt = Qwen4Template(tokenizer).render(messages, tools=tools, **options)  # what the server is handed
    assert prompt == text and tokenizer.encode(prompt) == ids
    run = [
        {"role": "user", "content": "Run it."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "a", "function": {"name": "bash", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "a", "content": "Done.\n\n"},
    ]
    text, ids = Qwen4Chat().prompt(tokenizer, run)
    whole = tokenizer.encode(text)
    assert len(whole) == len(ids) - 1  # "\n\n" + "\n" in the encoder, "\n\n\n" whole


def test_effort_names() -> None:
    assert effort() == "high"
    assert effort(False) == "off"
    assert [effort(reasoning_effort=n) for n in ("none", "minimal", "low", "medium", "high", "xhigh", "max")] == [
        "off",
        "low",
        "low",
        "high",
        "high",
        "xhigh",
        "xhigh",
    ]
    with pytest.raises(TemplateRenderError, match="must be one of"):
        effort(reasoning_effort="extreme")
    with pytest.raises(TemplateRenderError, match="conflicting"):
        effort(False, "high")
    with pytest.raises(TemplateRenderError, match="conflicting"):
        effort(True, "none")
    with pytest.raises(TemplateRenderError, match="true, false or null"):
        effort("yes")


def test_prompt_endings_and_history() -> None:
    chat = Qwen4Chat()
    assert chat.render(BASE).endswith("<|im_start|>assistant\n<think>")
    assert chat.render(BASE, reasoning_effort="none").endswith("<|im_start|>assistant\n<think></think>")
    assert chat.render(BASE, unknown_kwarg=1).startswith(
        "<|im_start|>system\nReasoning effort is set to high.<|im_end|>"
    )
    kept = chat.render(HISTORY)  # earlier reasoning is kept by default, so the prompt only grows
    assert "<|im_start|>assistant\n<think>I should answer with one color.</think>Red<|im_end|>\n" in kept
    with pytest.raises(TemplateRenderError, match="role"):
        chat.render([{"role": "narrator", "content": "x"}])
    with pytest.raises(TemplateRenderError, match="valid JSON"):
        chat.render([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "{oops"}}]}])


def test_router_on_tight_think_and_a_tool_call() -> None:
    """Qwen4 replies `reasoning</think>content` with no newlines, then `<function=...>` calls as Qwen3.5 does."""
    router = StreamRouter(reasoning=True, tools=[WEATHER])
    reply = (
        "Check Rome.</think>Let me look.<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n"
        "</parameter>\n</function>\n</tool_call>"
    )
    routed: list[tuple[str, str]] = []
    for i in range(0, len(reply), 3):  # streamed in small pieces
        routed += router.route(reply[i : i + 3])
    routed += router.route("", final=True)
    calls, unparsed = router.finish()
    assert "".join(t for k, t in routed if k == "reasoning_content") == "Check Rome."
    assert "".join(t for k, t in routed if k == "content") == "Let me look."
    assert [(c.name, c.arguments) for c in calls] == [("get_weather", '{"city": "Rome"}')] and unparsed == ""


def test_server_uses_the_encoder() -> None:
    """Through the HTTP server: OpenAI's `reasoning_effort` names map to the encoder's levels, and a message that
    spells a control token reaches the model as text."""
    from tinyllm.engine.core import Engine
    from tinyllm.qwen4.tg.tokenizer import Prompt, Qwen4Template
    from tinyllm.server.app import ServerConfig, create_app
    from tinyllm.server.client import EngineClient

    class Bytes(ByteTokenizer):  # as `Qwen4Tokenizer`: plain text too, and a `Prompt`'s own tokens
        def encode(self, text: str) -> list[int]:
            return list(text.ids) if isinstance(text, Prompt) else super().encode(text)

        def encode_ordinary(self, text: str) -> list[int]:
            return list(text.encode())

    tok = Bytes()
    runner = ScriptRunner([*tok.encode("Blue"), 257], max_context=1 << 16)
    engine = Engine(runner, max_waiting=4, prefill_slice=1 << 20)
    thread = threading.Thread(target=engine.run, daemon=True)
    thread.start()
    try:
        config = ServerConfig("test-model", runner.max_context, {"temperature": 0.0})
        with TestClient(create_app(EngineClient(engine), tok, Qwen4Template(tok), config)) as http:
            body = {"messages": [{"role": "user", "content": "Say <think>"}], "reasoning_effort": "none"}
            r = http.post("/v1/chat/completions", json=body)
            assert r.status_code == 200, r.text
            assert r.json()["choices"][0]["message"]["content"] == "Blue"
            prompt = runner.prompts[0]
            text = bytes(t for t in prompt if t < 256).decode()
            assert "Reasoning effort is set to off." in text and "Say <think>" in text
            assert prompt.count(tok.special_tokens["<think>"]) == 1  # the generation prompt's, not the message's
            assert prompt[-2:] == [tok.special_tokens["<think>"], tok.special_tokens["</think>"]]
            bad = http.post("/v1/chat/completions", json={**body, "reasoning_effort": "extreme"})
            assert bad.status_code == 400
    finally:
        engine.stop()
