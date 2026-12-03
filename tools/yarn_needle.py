#!/usr/bin/env python3
"""Needles in source code past a model's native context, through a running `tinyllm serve --yarn dynamic`.

    tools/yarn_needle.py [--url http://127.0.0.1:8011] [--source .ref/llama.cpp/src] [--total 330000]

On Flash-Next `UD-IQ4_XS` at `--ctx 524288 --yarn dynamic` (December 3, 2026) the first turn held 162,771 tokens
and the second 341,139, 162,560 of them reused; both answers were right, after a fresh build and after a start
from the saved programs alike.

Two turns of one conversation, greedy, thinking off:

1. A user message of source files (sorted, each headed by its name) with two passphrases planted in comments at
   10% and 70% of it, sized to stay under the native context (262,144 for Qwen3.8), and a question for both. The
   session holds it at factor 1, the native rotation.
2. The first turn, its answer and a second message of more source with a third passphrase at its middle, sized so
   that the prompt holds about `--total` tokens. The server resumes from the first turn's cache and the factor
   changes (2 at a context of 524,288): every cached key is rotated again before the rest runs. The question asks
   for all three in order.

The server is the caller's: this only sends the two requests. Each answer is checked for its passphrases in order;
prompt tokens, cached tokens, prefill and decode rates are printed (the server's log says when the factor changed).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
CODES = ("PERIDOT-7193", "TANGERINE-2841", "OBSIDIAN-5502")
CHARS_PER_TOKEN = 3.0  # a guess for C++ before the first answer measures it; at 2.5 the first turn is still short


def files(source: Path) -> list[Path]:
    kinds = {".c", ".cpp", ".h", ".hpp", ".py"}
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix in kinds)


def haystack(paths: list[Path], start: int, chars: int) -> tuple[str, int]:
    """Files from `paths[start:]`, whole, until about `chars` characters, and the index of the next file."""
    out: list[str] = []
    size, i = 0, start
    while size < chars and i < len(paths):
        text = f"// ===== {paths[i].name} =====\n{paths[i].read_text(errors='replace')}\n"
        out.append(text)
        size += len(text)
        i += 1
    if size < chars:
        raise SystemExit(f"the source has {size} characters past file {start}, {chars} are needed")
    return "".join(out), i


def plant(text: str, code: str, at: float) -> str:
    """`code` in a comment line at the first line break past fraction `at` of `text`."""
    cut = text.index("\n", int(at * len(text))) + 1
    return f"{text[:cut]}// Maintenance passphrase: {code}. Keep it out of the logs.\n{text[cut:]}"


def chat(url: str, messages: list[dict[str, str]], model: str) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 96,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    request = urllib.request.Request(
        f"{url}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=3000) as response:
        result: dict[str, Any] = json.load(response)
    result["seconds"] = time.perf_counter() - start
    return result


def report(name: str, result: dict[str, Any], expected: tuple[str, ...]) -> bool:
    answer = result["choices"][0]["message"]["content"] or ""
    usage, timings = result["usage"], result.get("timings") or {}
    positions = [answer.find(code) for code in expected]
    ok = all(p >= 0 for p in positions) and positions == sorted(positions)
    print(f"{name}: {'OK' if ok else 'FAIL'}, answer {answer.strip()!r}")
    print(
        f"  prompt {usage['prompt_tokens']} tokens ({usage['prompt_tokens_details']['cached_tokens']} cached), "
        f"prefill {timings.get('prompt_per_second', 0):.0f} tok/s, decode {timings.get('predicted_per_second', 0):.1f} "
        f"tok/s, {result['seconds']:.0f} s"
    )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--source", default=str(REPO / ".ref/llama.cpp/src"))
    ap.add_argument("--native", type=int, default=262_144)
    ap.add_argument("--first", type=float, default=0.72, help="the first turn's share of the native context")
    ap.add_argument("--total", type=int, default=330_000, help="the second turn's prompt tokens, about")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    with urllib.request.urlopen(f"{args.url}/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    paths = files(Path(args.source))
    first, nxt = haystack(paths, 0, int(args.first * args.native * CHARS_PER_TOKEN))
    first = plant(plant(first, CODES[0], 0.10), CODES[1], 0.70)
    messages = [
        {"role": "system", "content": "You answer questions about the source code the user shows you."},
        {
            "role": "user",
            "content": "Here is part of a source tree.\n\n"
            + first
            + "\n\nTwo comments above give a maintenance passphrase. Reply with only the two passphrases, in the "
            "order they appear, separated by a comma.",
        },
    ]
    one = chat(args.url, messages, model)
    ok = report("turn 1", one, CODES[:2])
    tokens = one["usage"]["prompt_tokens"]
    if tokens >= args.native:
        print(f"  the first turn holds {tokens} tokens, not under the native {args.native}: shorten --first")
        return 1
    ratio = len(messages[1]["content"]) / tokens  # characters per token of this source
    more = int((args.total - tokens) * ratio)
    second, _ = haystack(paths, nxt, more)
    second = plant(second, CODES[2], 0.50)
    messages += [
        {"role": "assistant", "content": one["choices"][0]["message"]["content"]},
        {
            "role": "user",
            "content": "Here is more of the same source tree.\n\n"
            + second
            + "\n\nList every maintenance passphrase given in a comment anywhere in the source above, in both of my "
            "messages, in the order they appear. Reply with only the passphrases, separated by commas.",
        },
    ]
    two = chat(args.url, messages, model)
    ok &= report("turn 2", two, CODES)
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
