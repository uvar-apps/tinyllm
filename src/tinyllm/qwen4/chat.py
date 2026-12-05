"""Qwen4's chat protocol: the official encoder, not the Jinja template in the GGUF.

Ported from `encoding_qwen4.py` of `Qwen/Qwen4-35B-A3B` (revision 849378c8, Apache-2.0; sha256 65b904c1...), which
the model was trained on. The model card calls the GGUF's Jinja template "for backward compatibility only": it
renders much the same text, but the encoder turns that text into tokens differently.

- **Segments.** A prompt is a list of segments: protocol scaffolding (`<|im_start|>user\\n`, `<think>`, ...) and
  message data (contents, reasoning, tool schemas, a tool call's body). Each segment is tokenized on its own, so
  no token spans two of them. A tool result ending in `}` gives `}` then `\\n<|im_end|>`, where tokenizing the whole
  rendered text gives one `}\\n` token.
- **No control tokens from data.** Only scaffolding may contain control tokens. A message that spells `<|im_end|>`
  or `<think>` is encoded as plain text.

Other rules, the same as the Jinja template's:
- Every prompt opens with a system turn stating the reasoning effort (`xhigh`, `high`, `low` or `off`). It also
  carries the tools, if any.
- An assistant turn is `<think>reasoning</think>content` with no newlines, then its tool calls. Its content's outer
  whitespace is trimmed.
- Tool results are `tool` turns, put in the order of the calls they answer when every result names its call.
- Earlier turns' reasoning is kept unless `preserve_thinking` is false.

What tinyllm adds: OpenAI's `reasoning_effort` names map to the four levels, as Gufo maps them (`EFFORT_NAMES`). Keys
of `chat_template_kwargs` other than the encoder's three are ignored, as a Jinja template ignores variables it
does not use. The server reaches it through `tinyllm.qwen4.tg.tokenizer.Qwen4Template`.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from tinyllm.frontend.template import TemplateRenderError


class Encoder(Protocol):
    """A tokenizer that can encode text as plain text too (`tinyllm.qwen4.tg.tokenizer.Qwen4Tokenizer`)."""

    def encode(self, text: str) -> list[int]:
        """Token ids for `text`; control tokens written in the text become their ids."""
        ...

    def encode_ordinary(self, text: str) -> list[int]:
        """Token ids for `text` as plain text: a control token written in it stays text (message data)."""
        ...


IM_START, IM_END = "<|im_start|>", "<|im_end|>"
TOOL_CALL_O, TOOL_CALL_C = "<tool_call>", "</tool_call>"
THINK_O, THINK_C = "<think>", "</think>"
VISION_START, VISION_END, IMAGE_PAD, VIDEO_PAD = "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"
AUDIO_START, AUDIO_END, AUDIO_PAD = "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"

ROLES = ("system", "user", "assistant", "tool")
EFFORTS = ("xhigh", "high", "low", "off")
# OpenAI's reasoning_effort values that are not levels of the encoder (Gufo maps them the same way)
EFFORT_NAMES = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}
# (enable_thinking, reasoning_effort) -> the effort the prompt states; missing pairs conflict
THINKING = {
    (None, None): "high",
    (None, "off"): "off",
    (None, "low"): "low",
    (None, "high"): "high",
    (None, "xhigh"): "xhigh",
    (False, None): "off",
    (False, "off"): "off",
    (True, None): "high",
    (True, "low"): "low",
    (True, "high"): "high",
    (True, "xhigh"): "xhigh",
}


@dataclass
class Segment:
    text: str
    special: bool  # scaffolding: control tokens written in the text become their ids; data: plain text


def effort(enable_thinking: Any = None, reasoning_effort: Any = None) -> str:
    """The reasoning effort a prompt states, from the request's two thinking controls."""
    if enable_thinking is not None and not isinstance(enable_thinking, bool):
        raise TemplateRenderError(f"enable_thinking must be true, false or null, not {enable_thinking!r}")
    reasoning_effort = EFFORT_NAMES.get(reasoning_effort, reasoning_effort)
    if reasoning_effort is not None and reasoning_effort not in EFFORTS:
        names = ", ".join((*EFFORTS, *EFFORT_NAMES))
        raise TemplateRenderError(f"reasoning_effort must be one of {names}, not {reasoning_effort!r}")
    found = THINKING.get((enable_thinking, reasoning_effort))
    if found is None:
        raise TemplateRenderError(f"conflicting thinking settings: {enable_thinking=} {reasoning_effort=}")
    return found


class Qwen4Chat:
    """The chat format of models whose tokenizer is `qwen4`: `prompt` gives the prompt's text and token ids."""

    def segments(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        add_generation_prompt: bool = True,
        enable_thinking: Any = None,
        reasoning_effort: Any = None,
        preserve_thinking: Any = True,
        **_: Any,
    ) -> list[Segment]:
        level = effort(enable_thinking, reasoning_effort)
        msgs = _normalize_messages(messages, preserve_thinking)
        tools_norm = _normalize_tools(tools)
        msgs.insert(0, {"role": "system", "content": f"Reasoning effort is set to {level}."})
        segs: list[Segment] = []
        for i, m in enumerate(msgs):
            role = m["role"]
            if role == "system":  # the tools go to the first system turn, which is the effort's
                _render_system(segs, m, tools_norm if i == 0 else [])
            elif role == "user":
                _sp(segs, f"{IM_START}user\n")
                _render_content(segs, m.get("content"))
                _sp(segs, f"{IM_END}\n")
            elif role == "assistant":
                _render_assistant(segs, m)
            else:  # tool; association ids and the old <tool_response> wrappers are not rendered
                _sp(segs, f"{IM_START}tool\n")
                _render_content(segs, m.get("content"))
                _sp(segs, f"\n{IM_END}\n")
        if add_generation_prompt:
            # the next token may be </think> (no reasoning) or reasoning; with thinking off the empty think block
            # is filled in. No newline after <think>.
            _sp(segs, f"{IM_START}assistant\n")
            _sp(segs, THINK_O)
            if level == "off":
                _sp(segs, THINK_C)
        return segs

    def render(self, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> str:
        return "".join(s.text for s in self.segments(messages, **kwargs))

    def prompt(self, tokenizer: Encoder, messages: Sequence[Mapping[str, Any]], **kwargs: Any) -> tuple[str, list[int]]:
        """The prompt's text and token ids: each segment tokenized on its own, control tokens only in scaffolding."""
        segs = self.segments(messages, **kwargs)
        ids: list[int] = []
        for s in segs:
            ids += tokenizer.encode(s.text) if s.special else tokenizer.encode_ordinary(s.text)
        return "".join(s.text for s in segs), ids


def _sp(segs: list[Segment], text: str) -> None:
    if text:
        segs.append(Segment(text, True))


def _dt(segs: list[Segment], text: str) -> None:
    if text:
        segs.append(Segment(text, False))


def _normalize_messages(messages: Sequence[Mapping[str, Any]], preserve_thinking: Any) -> list[dict[str, Any]]:
    if preserve_thinking is not None and not isinstance(preserve_thinking, bool):
        raise TemplateRenderError(f"preserve_thinking must be true, false or null, not {preserve_thinking!r}")
    msgs = [dict(m) for m in copy.deepcopy(list(messages))]
    for m in msgs:
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("role") not in ROLES:
            raise TemplateRenderError(f"unsupported message role {m.get('role')!r}; expected one of {ROLES}")
        if "reasoning_content" not in m and "reasoning" in m:
            m["reasoning_content"] = m.pop("reasoning")
    if preserve_thinking is False:
        # reasoning survives on and after the last user turn; with no user turn, all of it
        last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=0)
        for m in msgs[:last_user]:
            if m["role"] == "assistant":
                m["reasoning_content"] = []
    return _reorder_tool_results(msgs)


def _reorder_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each run of tool turns in the order of the preceding assistant's calls, matched by `tool_call_id` (or `id`)
    against the calls' ids. A run with a result that matches no call keeps its order."""
    out: list[dict[str, Any]] = []
    positions: dict[str, int] = {}
    i = 0
    while i < len(messages):
        m = messages[i]
        if m["role"] != "tool":
            if m["role"] == "assistant":  # every entry counts a position; the first of duplicate ids wins
                calls = m.get("tool_calls")
                positions = {}
                for pos, call in enumerate(calls if isinstance(calls, list) else [], start=1):
                    if isinstance(call, dict) and call.get("id") is not None:
                        positions.setdefault(str(call["id"]), pos)
            out.append(m)
            i += 1
            continue
        run: list[tuple[int | None, int, dict[str, Any]]] = []
        while i < len(messages) and messages[i]["role"] == "tool":
            t = messages[i]
            cid = t.get("tool_call_id", t.get("id"))
            run.append((positions.get(str(cid)) if cid is not None else None, len(run), t))
            i += 1
        if any(pos is None for pos, _, _ in run):
            out += [t for _, _, t in run]
        else:
            out += [t for _, _, t in sorted(run, key=lambda r: (r[0], r[1]))]
    return out


def _normalize_tools(tools: Sequence[Any] | None) -> list[dict[str, Any]]:
    out = []
    for t in tools or []:
        if isinstance(t, dict) and t.get("type") == "function" and "function" in t:
            out.append(t)
        elif isinstance(t, dict) and "function" in t:
            out.append({"type": "function", "function": t["function"]})
        elif isinstance(t, dict):  # a bare function schema
            out.append({"type": "function", "function": t})
        else:
            raise TemplateRenderError(f"unsupported tool spec {t!r}")
    return out


def _render_system(segs: list[Segment], m: Mapping[str, Any], tools: list[dict[str, Any]]) -> None:
    _sp(segs, f"{IM_START}system\n")
    content: list[Segment] = []
    _render_content(content, m.get("content"))
    segs += content
    if tools:
        if any(s.text for s in content):
            _sp(segs, "\n\n")
        _sp(
            segs,
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        )
        for t in tools:
            _dt(segs, json.dumps(t, ensure_ascii=False))
            _sp(segs, "\n")
        _sp(segs, "</tools>\n\nIf you choose to call a function, use exactly this format:\n")
        _sp(segs, f"{TOOL_CALL_O}\n")
        # one data segment, as the encoder has it
        _dt(
            segs,
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        )
        _sp(segs, TOOL_CALL_C)
    _sp(segs, f"{IM_END}\n")


def _render_assistant(segs: list[Segment], m: Mapping[str, Any]) -> None:
    _sp(segs, f"{IM_START}assistant\n")
    content: list[Segment] = []
    _render_content(content, m.get("content"))
    # trim the content's outer whitespace up to the first media part from each end, so a turn re-encodes to the
    # tokens the cache keyed on
    for seq in (content, list(reversed(content))):
        for s in seq:
            if not s.text:
                continue
            if s.special:
                break
            s.text = s.text.lstrip() if seq is content else s.text.rstrip()
            if s.text:
                break
    _sp(segs, THINK_O)
    _dt(segs, _reasoning_text(m.get("reasoning_content")).strip())
    _sp(segs, THINK_C)
    segs += [s for s in content if s.text]
    for call in m.get("tool_calls") or []:
        name, arguments = _call_fields(call)
        # the body between <tool_call> and </tool_call> is one data segment: its tokens are those of the
        # continuous text, as the model writes it
        body = ["<function=", str(name), ">\n"]
        for key, value in _arguments(arguments):
            body += ["<parameter=", _as_text(key), ">\n", _as_text(value), "\n</parameter>\n"]
        body.append("</function>\n")
        _sp(segs, f"{TOOL_CALL_O}\n")
        _dt(segs, "".join(body))
        _sp(segs, TOOL_CALL_C)
    _sp(segs, IM_END)
    _sp(segs, "\n")


def _call_fields(call: Any) -> tuple[Any, Any]:
    if isinstance(call, dict) and isinstance(call.get("function"), dict):
        return call["function"].get("name", ""), call["function"].get("arguments")
    if isinstance(call, dict):
        return call.get("name", ""), call.get("arguments")
    raise TemplateRenderError(f"unsupported tool call {call!r}")


def _arguments(arguments: Any) -> list[tuple[Any, Any]]:
    """(name, value) pairs from a JSON string (OpenAI), a dict, or a list of dicts."""
    if arguments is None:
        return []
    if isinstance(arguments, str):
        if not arguments.strip():
            return []
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            raise TemplateRenderError(f"tool arguments are not valid JSON: {arguments!r}") from None
    if isinstance(arguments, dict):
        return list(arguments.items())
    if isinstance(arguments, list):
        pairs: list[tuple[Any, Any]] = []
        for item in arguments:
            if not isinstance(item, dict):
                raise TemplateRenderError(f"a list of tool arguments must hold objects, not {item!r}")
            pairs += item.items()
        return pairs
    raise TemplateRenderError(f"unsupported tool arguments {arguments!r}")


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _reasoning_text(reasoning: Any) -> str:
    if reasoning is None:
        return ""
    if isinstance(reasoning, str):
        return reasoning
    if isinstance(reasoning, list):
        out = []
        for part in reasoning:
            if isinstance(part, str):
                out.append(part)
            elif isinstance(part, dict) and part.get("type") in (None, "text"):
                out.append(part.get("text", ""))
            else:
                out.append(_as_text(part))
        return "".join(out)
    return _as_text(reasoning)


def _render_content(segs: list[Segment], content: Any) -> None:
    if content is None:
        return
    if isinstance(content, str):
        _dt(segs, content)
        return
    if not isinstance(content, list):
        _dt(segs, _as_text(content))
        return
    for part in content:
        if isinstance(part, str):
            _dt(segs, part)
            continue
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            _dt(segs, part.get("text", ""))
        elif kind in ("image", "image_url"):
            _sp(segs, f"{VISION_START}{IMAGE_PAD}{VISION_END}")
        elif kind in ("video", "video_url"):
            _sp(segs, f"{VISION_START}{VIDEO_PAD}{VISION_END}")
        elif kind in ("audio", "audio_url"):
            _sp(segs, f"{AUDIO_START}{AUDIO_PAD}{AUDIO_END}")
        else:
            raise TemplateRenderError(f"unsupported content part type {kind!r}")
