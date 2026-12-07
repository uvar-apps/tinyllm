#!/usr/bin/env python3
"""A factor per session: `dynamic` YaRN through a running `tinyllm serve --sessions N --yarn dynamic` (C2).

    tools/flash_yarn_sessions.py long [--url http://127.0.0.1:8011] [--total 330000] [--out FILE]
    tools/flash_yarn_sessions.py side [--url ...] [--out FILE]

`long`, on a fresh server: the two turns of `tools/yarn_needle.py` (a conversation held at factor 1, then past
the native context, where its session takes factor 2), then a short side request on another session (factor 1:
the rotary tables follow it back to the model's own), then a third turn of the conversation, which must keep its
factor and keys (no change in the server's log) and still name every passphrase.

`side`, on another fresh server with the same settings: the side request alone. Its reply must be the one `long`
got after the conversation had taken factor 2: greedy, on an empty session at factor 1 both times.

The server is the caller's; this only sends requests. The server's log says when a session's factor changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import yarn_needle

SIDE_SOURCE = yarn_needle.REPO / "src" / "tinyllm" / "tg" / "yarn.py"


def side(url: str, model: str) -> dict[str, Any]:
    """The side request: a module of about 2,500 tokens and a question about it."""
    text = SIDE_SOURCE.read_text()[:9000]
    messages = [
        {"role": "system", "content": "You answer questions about the source code the user shows you."},
        {"role": "user", "content": f"{text}\n\nIn three sentences, what does this module do?"},
    ]
    result = yarn_needle.chat(url, messages, model)
    answer = result["choices"][0]["message"]["content"] or ""
    usage = result["usage"]
    print(
        f"side request: prompt {usage['prompt_tokens']} tokens ({usage['prompt_tokens_details']['cached_tokens']} "
        f"cached), {usage['completion_tokens']} out, sha256 {hashlib.sha256(answer.encode()).hexdigest()[:16]}"
    )
    print(f"  {answer.strip()!r}")
    return {"answer": answer, "usage": usage}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("long", "side"))
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--source", default=str(yarn_needle.REPO / ".ref/llama.cpp/src"))
    ap.add_argument("--native", type=int, default=262_144)
    ap.add_argument("--first", type=float, default=0.5, help="the first turn's share of the native context")
    ap.add_argument("--total", type=int, default=330_000, help="the second turn's prompt tokens, about")
    ap.add_argument("--out", type=Path, default=None, help="write the replies here, as JSON")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    with urllib.request.urlopen(f"{args.url}/v1/models", timeout=10) as response:
        model = json.load(response)["data"][0]["id"]
    out: dict[str, Any] = {"mode": args.mode}
    ok = True
    if args.mode == "side":
        out["side"] = side(args.url, model)
    else:
        codes = yarn_needle.CODES
        paths = yarn_needle.files(Path(args.source))
        first, nxt = yarn_needle.haystack(paths, 0, int(args.first * args.native * yarn_needle.CHARS_PER_TOKEN))
        first = yarn_needle.plant(yarn_needle.plant(first, codes[0], 0.10), codes[1], 0.70)
        messages = [
            {"role": "system", "content": "You answer questions about the source code the user shows you."},
            {
                "role": "user",
                "content": "Here is part of a source tree.\n\n"
                + first
                + "\n\nTwo comments above give a maintenance passphrase. Reply with only the two passphrases, in "
                "the order they appear, separated by a comma.",
            },
        ]
        one = yarn_needle.chat(args.url, messages, model)
        ok &= yarn_needle.report("turn 1", one, codes[:2])
        tokens = one["usage"]["prompt_tokens"]
        if tokens >= args.native:
            print(f"  the first turn holds {tokens} tokens, not under the native {args.native}: lower --first")
            return 1
        ratio = len(messages[1]["content"]) / tokens
        second, _ = yarn_needle.haystack(paths, nxt, int((args.total - tokens) * ratio))
        second = yarn_needle.plant(second, codes[2], 0.50)
        messages += [
            {"role": "assistant", "content": one["choices"][0]["message"]["content"]},
            {
                "role": "user",
                "content": "Here is more of the same source tree.\n\n"
                + second
                + "\n\nList every maintenance passphrase given in a comment anywhere in the source above, in both "
                "of my messages, in the order they appear. Reply with only the passphrases, separated by commas.",
            },
        ]
        two = yarn_needle.chat(args.url, messages, model)
        ok &= yarn_needle.report("turn 2", two, codes)
        out["side"] = side(args.url, model)
        messages += [
            {"role": "assistant", "content": two["choices"][0]["message"]["content"]},
            {"role": "user", "content": "Now the same passphrases in reverse order, separated by commas."},
        ]
        three = yarn_needle.chat(args.url, messages, model)
        ok &= yarn_needle.report("turn 3", three, tuple(reversed(codes)))
        out["turns"] = [r["choices"][0]["message"]["content"] for r in (one, two, three)]
    if args.out:
        args.out.write_text(json.dumps(out, indent=1))
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
