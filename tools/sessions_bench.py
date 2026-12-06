#!/usr/bin/env python3
"""A request alone, and a short request during a long prompt, against one server (docs/07, step C1's criteria).

    python3 tools/sessions_bench.py http://127.0.0.1:8011/v1 [--long 20000] [--requests 3] [--out FILE]

- alone: --requests requests one after another, each a prompt of about --long tokens of code (Rust and Python, as
  agent_bench.py writes it; each request's files differ from the first token on, so nothing is reused) and at most
  --max-tokens out. Per request: the first token (whose time is the prompt's), the prompt rate (prompt tokens over
  that time) and the decode rate.
- short during long: one more long prompt, and --delay seconds after it starts, a short one (about 500 tokens, at
  most 32 out). The short request's first token, against one prefill call (2,048 tokens at the long prompt's rate)
  plus its own prompt's time alone (a short request sent alone first, at the start).

Run it against `tinyllm serve` with `--sessions 1` and with `--sessions 2` to compare: alone, the rates should be
within 3%; with two sessions the short request starts after at most one call of the long prompt, with one it waits
for the whole prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_bench
from concurrent_bench import NAMES, request

CALL = 2048  # Qwen4's prefill call


def code(seed: int, tokens: int) -> str:
    """About `tokens` tokens of code (about 3.2 characters a token), starting differently for each seed."""
    parts, size, i = [f"# request {seed}\n"], 0, 0
    while size < tokens * 3.2:
        name = NAMES[(seed * 5 + i) % len(NAMES)]
        text = agent_bench.rust_file(name, 6 + seed % 3) if i % 2 else agent_bench.python_file(name, 7 + seed % 3)
        parts.append(f"\n// file {i}: {name}\n{text}")
        size += len(text)
        i += 1
    return "".join(parts)


def body(model: str, text: str, max_tokens: int) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": f"{text}\n\nSummarise what this code does, briefly."}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def show(label: str, r: dict[str, Any]) -> None:
    rate = r["prompt"] / r["ttft"] if r["ttft"] > 0 else 0.0
    print(
        f"  {label}: prompt {r['prompt']} (cached {r['cached']}), first token {r['ttft']:.2f} s ({rate:.0f} tok/s),"
        f" out {r['output']} at {r['decode']:.1f} tok/s",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--long", type=int, default=20000, help="tokens of a long prompt (about)")
    ap.add_argument("--requests", type=int, default=3, help="long requests alone")
    ap.add_argument("--max-tokens", type=int, default=256, help="tokens out of a long request")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds into the long prompt the short one arrives")
    ap.add_argument("--seed", type=int, default=0, help="first seed of the prompts (another run: other prompts)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    with urllib_open(args.url.rstrip("/") + "/models") as resp:
        model = json.load(resp)["data"][0]["id"]
    results: dict[str, Any] = {}
    s = args.seed

    short_text = code(1000 + s, 450)
    print("a short request alone:", flush=True)
    short_alone = request(args.url, body(model, short_text, 32))
    show("short", short_alone)
    results["short_alone"] = short_alone

    print("long requests alone:", flush=True)
    alone = []
    for i in range(args.requests):
        r = request(args.url, body(model, code(s + i, args.long), args.max_tokens))
        show(f"long {i}", r)
        alone.append(r)
    results["alone"] = alone
    rates = [r["prompt"] / r["ttft"] for r in alone]
    print(
        f"  medians: prompt {statistics.median(rates):.0f} tok/s, decode"
        f" {statistics.median(r['decode'] for r in alone):.1f} tok/s",
        flush=True,
    )

    print(f"a short request {args.delay:g} s into a long prompt:", flush=True)
    box: dict[str, Any] = {}
    long = threading.Thread(
        target=lambda: box.update(r=request(args.url, body(model, code(s + 100, args.long), 64))), daemon=True
    )
    long.start()
    time.sleep(args.delay)
    short = request(args.url, body(model, code(2000 + s, 450), 32))
    long.join()
    show("long", box["r"])
    show("short", short)
    call = CALL / statistics.median(rates)
    bound = call + short_alone["ttft"]
    print(
        f"  the short request's first token: {short['ttft']:.2f} s, against one call ({call:.2f} s) plus its own"
        f" prompt alone ({short_alone['ttft']:.2f} s) = {bound:.2f} s",
        flush=True,
    )
    results["during"] = {"long": box["r"], "short": short, "bound": bound}
    if args.out:
        for group in (results["alone"], [results["short_alone"]], results["during"].values()):
            for r in group:
                if isinstance(r, dict):  # the reply's hash, to compare runs (greedy: the same server gives the same)
                    reply = json.dumps([r.pop("reasoning", ""), r.pop("content", ""), r.pop("calls", None)])
                    r["sha"] = hashlib.sha256(reply.encode()).hexdigest()[:16]
        args.out.write_text(json.dumps(results, indent=1))
    return 0


def urllib_open(url: str) -> Any:
    import urllib.request

    return urllib.request.urlopen(urllib.request.Request(url, headers={"authorization": "Bearer bench"}), timeout=60)


if __name__ == "__main__":
    raise SystemExit(main())
