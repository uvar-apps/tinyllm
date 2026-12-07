#!/usr/bin/env python3
"""N requests decoding at once against one server, for minutes: the total and each request's decode rate while all
N decode (docs/07, step C3's criteria against C0's milliseconds-against-rows prediction, 13.5).

    python3 tools/batch_bench.py http://127.0.0.1:8011/v1 --clients 4 [--seconds 180] [--max-tokens 512]

Each client sends one request after another, for --seconds: a code prompt of its own (Rust and Python, as
agent_bench.py writes it, about --prompt tokens, each request's different from the first token on) asking for a
long answer, at most --max-tokens out, greedy, streamed. The clients' requests of one round start together and the
next round starts when all of the round's have ended, so every round has a stretch where all N decode: from the last
first token to the first end.

Per round: that stretch's total (every token streamed in it over its length) and each request's decode rate in it.
Then over all rounds: the stretches' total (their tokens over their summed length), the per-request median of the
decode rate in the stretches, and the wall-clock total (every token over the whole run, prompts included). Token
times are taken when each streamed chunk arrives; a chunk may carry more than one token (`--out` keeps them).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent_bench
from concurrent_bench import NAMES

ASK = (
    "Rewrite all of this code as one Rust crate with the same behaviour: every type, every function and a test "
    "for each. Write the whole crate out, file by file, with no explanation."
)


def code(seed: int, tokens: int) -> str:
    """About `tokens` tokens of code (about 3.2 characters a token), starting differently for each seed."""
    parts, size, i = [f"# request {seed}\n"], 0, 0
    while size < tokens * 3.2:
        name = NAMES[(seed * 7 + i) % len(NAMES)]
        text = agent_bench.rust_file(name, 6 + seed % 3) if i % 2 else agent_bench.python_file(name, 7 + seed % 3)
        parts.append(f"\n// file {i}: {name}\n{text}")
        size += len(text)
        i += 1
    return "".join(parts)


def stream(url: str, model: str, text: str, max_tokens: int) -> dict[str, Any]:
    """One streamed chat completion: when it started and ended, each chunk's arrival and tokens, the usage."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": f"{text}\n\n{ASK}"}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", "authorization": "Bearer bench"},
    )
    start, times, usage, finish = time.perf_counter(), [], {}, None
    with urllib.request.urlopen(req, timeout=3600) as resp:
        for raw in resp:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    times.append(time.perf_counter())
                finish = choice.get("finish_reason") or finish
    out = int(usage.get("completion_tokens", 0))
    return {
        "start": start,
        "end": time.perf_counter(),
        "prompt": int(usage.get("prompt_tokens", 0)),
        "output": out,
        "times": times,
        "finish": finish,
    }


def drafting(url: str) -> tuple[int, int, int]:
    """The server's speculative cycles, drafts and accepted drafts so far (`/metrics`)."""
    root = url.rstrip("/").removesuffix("/v1")
    with urllib.request.urlopen(root + "/metrics", timeout=60) as resp:
        text = resp.read().decode()
    found = {}
    for line in text.splitlines():
        for name in (
            "spec_decode_num_drafts_total",
            "spec_decode_num_draft_tokens_total",
            "spec_decode_num_accepted_tokens_total",
        ):
            if not line.startswith("#") and line.split(" ")[0].endswith(name):
                found[name] = int(float(line.split(" ")[1]))
    return (
        found.get("spec_decode_num_drafts_total", 0),
        found.get("spec_decode_num_draft_tokens_total", 0),
        found.get("spec_decode_num_accepted_tokens_total", 0),
    )


def tokens_at(r: dict[str, Any], a: float, b: float) -> int:
    """Tokens of request `r` streamed in [a, b): its chunks there, scaled to its token count (a chunk is about a
    token; the usage's count is exact)."""
    times = r["times"]
    if not times:
        return 0
    inside = sum(1 for t in times if a <= t < b)
    return round(inside * r["output"] / len(times))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("url")
    ap.add_argument("--clients", type=int, required=True, help="requests at once")
    ap.add_argument("--seconds", type=float, default=180.0, help="rounds start until this many seconds have passed")
    ap.add_argument("--prompt", type=int, default=1500, help="tokens of each prompt (about)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0, help="first seed of the prompts")
    ap.add_argument("--model", default=None)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", type=Path, default=None, help="write every request as JSON")
    args = ap.parse_args()
    model = args.model
    if model is None:
        with urllib.request.urlopen(args.url.rstrip("/") + "/models", timeout=60) as resp:
            model = json.load(resp)["data"][0]["id"]
    before = drafting(args.url)
    n, seed, rounds, began = args.clients, args.seed, [], time.perf_counter()
    while time.perf_counter() - began < args.seconds:
        results: list[dict[str, Any] | None] = [None] * n
        errors: list[str] = []

        def one(k: int, text: str, results: list[dict[str, Any] | None] = results, errors: list[str] = errors) -> None:
            try:
                results[k] = stream(args.url, model, text, args.max_tokens)
            except Exception as e:  # noted: the run ends
                errors.append(f"client {k}: {type(e).__name__}: {e}")

        texts = [code(seed + k, args.prompt) for k in range(n)]
        seed += n
        threads = [threading.Thread(target=one, args=(k, texts[k])) for k in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors or any(r is None or not r["times"] for r in results):
            print(f"round {len(rounds)}: failed: {errors or 'a request streamed nothing'}", flush=True)
            return 1
        done = [r for r in results if r is not None]
        a, b = max(r["times"][0] for r in done), min(r["times"][-1] for r in done)
        tokens = sum(tokens_at(r, a, b) for r in done) if b > a else 0
        rates = [tokens_at(r, a, b) / (b - a) if b > a else 0.0 for r in done]
        rounds.append({"stretch": (a, b), "tokens": tokens, "rates": rates, "requests": done})
        total = tokens / (b - a) if b > a else 0.0
        print(
            f"round {len(rounds) - 1}: all {n} decoding for {max(0.0, b - a):.1f}s: {total:.1f} tok/s total; "
            f"per request {', '.join(f'{x:.1f}' for x in rates)}; out "
            f"{', '.join(str(r['output']) for r in done)} ({', '.join(str(r['finish']) for r in done)}); prompts "
            f"{', '.join(str(r['prompt']) for r in done)}",
            flush=True,
        )
    wall = time.perf_counter() - began
    span = sum(max(0.0, r["stretch"][1] - r["stretch"][0]) for r in rounds)
    tokens = sum(r["tokens"] for r in rounds)
    rates = [x for r in rounds for x in r["rates"]]
    out = sum(q["output"] for r in rounds for q in r["requests"])
    print(
        f"{args.label}: {n} clients, {len(rounds)} rounds in {wall:.0f}s; all decoding {span:.0f}s: "
        f"{tokens / span if span else 0:.1f} tok/s total, per-request median {statistics.median(rates):.1f} "
        f"(range {min(rates):.1f}-{max(rates):.1f}); wall clock {out / wall:.1f} tok/s total"
    )
    cycles, drafts, accepted = (b - a for a, b in zip(before, drafting(args.url), strict=True))
    print(
        f"{args.label}: {cycles} draft-and-verify cycles, {accepted} of {drafts} drafts accepted"
        f"{f' ({accepted / drafts:.0%}), {(accepted + cycles) / cycles:.2f} tokens a cycle' if drafts else ''}"
    )
    if args.out:
        args.out.write_text(json.dumps({"label": args.label, "clients": n, "rounds": rounds}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
