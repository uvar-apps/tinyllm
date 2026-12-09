#!/usr/bin/env python3
"""Several users of one server at once: each request's decode rate and first token, and the totals (docs/07, C0).

    python3 tools/concurrent_bench.py http://127.0.0.1:8011/v1 --clients 4 --label tinyllm-c4 [--turns 6]
    python3 tools/concurrent_bench.py http://127.0.0.1:8011/v1 --clients 1 --clients 2 --clients 4 --clients 8

Each client is one user of a coding agent, or (one client in four, --prose) of a writing assistant, holding a
conversation that grows turn by turn at agent lengths:

- code: agent_bench.py's system prompt (about 4,000 tokens: rules, tools, the house style in Rust and Python), a
  task about the client's own modules, then each turn one more of them (Rust and Python, about 1,000 tokens each);
  tool calls are answered as agent_bench.py answers them;
- prose: a report written one section at a time (about 800 tokens a section), each turn asking for an edit.

Each reply goes back into the conversation without its reasoning, as the user's client sends it. After every turn
the client sends a side request, as that client does (a title for the conversation: about 480 prompt tokens, at
most 128 out), and the next turn 0.1 s later, so on a server with one session the turn waits behind it. Clients
start --stagger seconds apart. Greedy by default (--temperature).

Prints each request as it ends; then, per kind (the first turn, later turns, side requests), the per-request median
and range of the decode rate (tokens after the first over the time after the first) and of the time to the first
token, which includes any wait in the server's queue; each request's longest gap between two streamed pieces of
its reply (median, p90 and max: how long its decoding stood still, behind other requests' prompts); and the
totals: every token generated over the wall time.
With --clients given more than once the runs follow one another. --out writes every request as JSON.
"""

from __future__ import annotations

import argparse
import hashlib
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

NAMES = [
    "orders", "invoices", "shipping", "returns", "payments", "refunds", "catalog", "pricing", "customers",
    "suppliers", "stock", "audit", "billing", "coupons", "tickets", "reviews",
]  # fmt: skip
TOWNS = ["Varenna", "Oldmere", "Castelbruno", "Linfield", "Sorvano", "Kettlewick", "Montalba", "Ashby"]
SIDE_PROMPT = (
    "You are a helper that names conversations. Read the start of the conversation below and reply with a short "
    "title for it: at most eight words, no quotes, no punctuation at the end, nothing else."
)


def code_files(client: int) -> list[tuple[str, str]]:
    names = [NAMES[(3 * client + i) % len(NAMES)] for i in range(4)]
    files = []
    for name in names:
        files.append((f"crates/core/src/{name}.rs", agent_bench.rust_file(name, 6)))
        files.append((f"python/tools/{name}.py", agent_bench.python_file(name, 7)))
    return files


def prose_section(town: str, n: int) -> str:
    """About 800 tokens of a made-up local history, different for each town and section."""
    trades = ["wool", "salt", "timber", "glass", "leather", "paper", "grain", "copper"]
    trade, other = trades[(n + len(town)) % len(trades)], trades[(n * 3 + 1) % len(trades)]
    year = 1640 + 23 * n + len(town)
    return f"""## {n + 1}. {town} after {year}

In the decades after {year} the town of {town} changed more than it had in the previous two centuries. The {trade}
trade, which had kept the river quays busy since the first charter, began to move downstream to the larger ports,
and the families who had lived from it either followed the merchants or turned to {other}. The parish registers of
those years record fewer baptisms and more burials, and a visitor who came through in {year + 9} wrote that half the
warehouses along the water stood empty, their doors nailed shut against thieves and the spring floods alike.

Not everything declined. The town council, which until then had met only twice a year to settle disputes over
grazing rights, began to meet every month and to keep minutes. Those minutes survive almost complete, and they show
a small group of people trying, with limited money and less experience, to manage a place that no longer had a
single reason to exist. They argued about the bridge, which needed repairs every winter; about the school, which
had one teacher for ninety children; and about the market, which the larger town upriver wanted to close.

The bridge was the most expensive of these problems. Built of timber on stone piers, it carried the only road
between the hill farms and the valley, and every flood took part of it away. In {year + 14} the council borrowed a
sum equal to four years of its income to rebuild it in stone, a decision that divided the town for a generation.
Those who opposed it pointed out that the {trade} merchants who would have used it most had already gone; those who
supported it argued that a town without a sound bridge would never attract anyone to replace them.

The school fared better than anyone expected. A bequest from a widow whose husband had made his fortune in {other}
paid for a second teacher and a new roof, and within ten years the town could claim that most of its children could
read and write, something few places of its size could say. Several of those children later became clerks, surveyors
and engineers in the cities, and some of them sent money home, which paid in turn for the town's first library.

The market question was settled, in the end, by the market itself. When the upriver town obtained a royal order to
close it, the farmers simply kept coming on the same day of the week and sold their goods from carts in the square,
and after three years of fines that nobody paid the order was quietly forgotten. The square still holds a market on
that day, and the stone that marks where the old market cross once stood is the oldest object in {town} still in its
original place.

Historians have read this period in two ways. The older accounts describe it as a decline, measured by population,
by trade and by the number of ships that called at the quays. More recent work, drawing on the council minutes and
the school records, describes it instead as a transition: a town learning to live from its own farms, its own skills
and the money its emigrants sent back, rather than from a single trade controlled by outsiders. Both readings agree
that by {year + 40} {town} was smaller, poorer in coin and richer in institutions than it had been in {year}.
"""


class Client:
    def __init__(self, index: int, prose: bool) -> None:
        self.index, self.prose = index, prose
        if prose:
            town = TOWNS[index % len(TOWNS)]
            self.sections = [prose_section(town, n) for n in range(12)]
            self.messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": "You are an editor helping a local historian finish a report. Be specific: quote "
                    "the sentences you would change and give the new wording.",
                },
                {
                    "role": "user",
                    "content": f"Here is the first section of my report on {town}. Tighten the prose, point out "
                    f"anything unclear, and suggest a better heading.\n\n{self.sections[0]}",
                },
            ]
            self.next = 1
        else:
            self.files = code_files(index)
            mine = self.files[0][0]
            task = (
                f"The nightly job reports that parse_field_3 in {mine} accepts values above the column limit, and "
                "the matching Python loader silently drops rows it should reject. Find the bug in both, fix it, and "
                f"check the other parsers and loaders for the same mistake.\n\nHere is {mine}:\n\n{self.files[0][1]}"
            )
            self.messages = [
                {"role": "system", "content": agent_bench.system_prompt()},
                {"role": "user", "content": task},
            ]
            self.next = 1

    def advance(self, reply: dict[str, Any], turn: int) -> None:
        """Add the reply and what the user or the tools send next."""
        message: dict[str, Any] = {"role": "assistant", "content": reply["content"]}
        calls = [
            {"id": c["id"] or f"call_{self.index}_{turn}_{i}", "type": "function",
             "function": {"name": c["name"], "arguments": c["arguments"]}}
            for i, c in sorted(reply["calls"].items())
        ]  # fmt: skip
        if calls:
            message["tool_calls"] = calls
        self.messages.append(message)
        if self.prose:
            section = self.sections[self.next % len(self.sections)]
            self.next += 1
            self.messages.append(
                {"role": "user", "content": f"Thanks. Here is the next section; same again.\n\n{section}"}
            )
            return
        path, text = self.files[self.next % len(self.files)]
        self.next += 1
        if calls:
            for c in calls:
                content = "ok" if c["function"]["name"] == "write_file" else f"{path}:\n\n{text}"
                self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": content})
        else:
            self.messages.append({"role": "user", "content": f"Here is {path}; check it for the same bug.\n\n{text}"})

    def side_body(self) -> list[dict[str, Any]]:
        start = self.messages[1]["content"][:1500]
        return [{"role": "system", "content": SIDE_PROMPT}, {"role": "user", "content": start}]


def request(url: str, body: dict[str, Any]) -> dict[str, Any]:
    """Stream one chat completion; times and usage, and the reply as the client keeps it."""
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json", "authorization": "Bearer bench"},
    )
    start = time.perf_counter()
    first = last = None
    gap = 0.0  # the longest time between two streamed pieces of the reply
    usage: dict[str, Any] = {}
    finish = None
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, str]] = {}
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
                content.append(delta.get("content") or "")
                reasoning.append(delta.get("reasoning_content") or "")
                for tc in delta.get("tool_calls") or []:
                    entry = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                    entry["id"] = tc.get("id") or entry["id"]
                    fn = tc.get("function") or {}
                    entry["name"] += fn.get("name") or ""
                    entry["arguments"] += fn.get("arguments") or ""
                if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                    now = time.perf_counter()
                    first = first or now
                    gap = max(gap, now - (last or now))
                    last = now
                finish = choice.get("finish_reason") or finish
    end = time.perf_counter()
    out = int(usage.get("completion_tokens", 0))
    details = usage.get("prompt_tokens_details") or {}
    return {
        "start": start,
        "end": end,
        "prompt": int(usage.get("prompt_tokens", 0)),
        "cached": int(details.get("cached_tokens") or 0),
        "output": out,
        "ttft": (first or end) - start,
        "decode": (out - 1) / (last - first) if first and last and last > first and out > 1 else 0.0,
        "gap": gap,
        "finish": finish,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "calls": calls,
    }


def run(args: argparse.Namespace, url: str, model: str, clients: int) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    failed: list[str] = []  # requests that ended in an error (a 429 from a full queue, a timeout): never dropped
    lock = threading.Lock()
    t0 = time.perf_counter()

    def body(messages: list[dict[str, Any]], max_tokens: int, tools: bool) -> dict[str, Any]:
        out: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            out["tools"] = agent_bench.TOOLS
        if args.temperature is not None:
            out["temperature"] = args.temperature
        return out

    def record(client: int, kind: str, turn: int, r: dict[str, Any]) -> None:
        row = {k: v for k, v in r.items() if k not in ("content", "reasoning", "calls")}
        reply = json.dumps([r["reasoning"], r["content"], r["calls"]])  # a hash of it, to compare runs
        row["sha"] = hashlib.sha256(reply.encode()).hexdigest()[:16]
        row.update(client=client, kind=kind, turn=turn, start=r["start"] - t0, end=r["end"] - t0)
        with lock:
            rows.append(row)
            print(
                f"{row['end']:7.1f}s  client {client} {kind:5s} {turn:2d}  prompt {row['prompt']:6d} cached "
                f"{row['cached']:6d}  ttft {row['ttft']:6.2f} s  out {row['output']:4d} {row['finish'] or '':6s} "
                f"{row['decode']:5.1f} tok/s",
                flush=True,
            )

    def fail(client: int, kind: str, turn: int, e: Exception) -> None:
        with lock:
            failed.append(f"client {client} {kind} {turn}: {type(e).__name__}: {e}")
            print(f"FAILED: {failed[-1]}", flush=True)

    def user(index: int) -> None:
        time.sleep(index * args.stagger)
        c = Client(index, prose=args.prose > 0 and index % args.prose == args.prose - 1)
        sides: list[threading.Thread] = []
        for turn in range(args.turns):
            try:
                r = request(url, body(c.messages, args.max_tokens, tools=not c.prose))
            except Exception as e:  # the conversation cannot go on without its reply
                fail(index, "turn", turn, e)
                break
            record(index, "turn", turn, r)
            c.advance(r, turn)
            if args.side and turn < args.turns - 1:
                side = c.side_body()

                def send(side: list[dict[str, Any]] = side, turn: int = turn) -> None:
                    try:
                        record(index, "side", turn, request(url, body(side, 128, tools=False)))
                    except Exception as e:
                        fail(index, "side", turn, e)

                sides.append(threading.Thread(target=send))
                sides[-1].start()
                time.sleep(0.1)
        for s in sides:
            s.join()

    threads = [threading.Thread(target=user, args=(i,)) for i in range(clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return rows, failed


def summary(label: str, rows: list[dict[str, Any]]) -> None:
    def show(name: str, part: list[dict[str, Any]]) -> None:
        if not part:
            return
        rates = [r["decode"] for r in part if r["output"] > 1 and r["decode"]]
        ttfts = sorted(r["ttft"] for r in part)
        p90 = ttfts[min(len(ttfts) - 1, int(0.9 * len(ttfts)))]
        rate = (
            f"decode median {statistics.median(rates):5.1f} tok/s ({min(rates):.1f}-{max(rates):.1f})" if rates else ""
        )
        print(
            f"  {name:12s} {len(part):3d} requests  {rate}  first token median {statistics.median(ttfts):.2f} s, "
            f"p90 {p90:.2f}, max {ttfts[-1]:.2f}; prompt median {statistics.median(r['prompt'] for r in part):.0f}, "
            f"cached {sum(r['cached'] for r in part) / max(1, sum(r['prompt'] for r in part)):.0%}"
        )
        gaps = sorted(1e3 * r["gap"] for r in part if r["output"] > 1)
        if gaps:
            print(
                f"  {'':12s} longest gap between tokens: median {statistics.median(gaps):.0f} ms, "
                f"p90 {gaps[min(len(gaps) - 1, int(0.9 * len(gaps)))]:.0f}, max {gaps[-1]:.0f}"
            )

    if not rows:
        print(f"  {label}: no request completed")
        return
    turns = [r for r in rows if r["kind"] == "turn"]
    show("first turns", [r for r in turns if r["turn"] == 0])
    show("later turns", [r for r in turns if r["turn"] > 0])
    show("side", [r for r in rows if r["kind"] == "side"])
    wall = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    out = sum(r["output"] for r in rows)
    print(f"  {label}: {out} tokens generated in {wall:.1f} s: {out / wall:.1f} tok/s in total")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("url")
    ap.add_argument("--clients", type=int, action="append", help="users at once (repeat for several runs)")
    ap.add_argument("--turns", type=int, default=6, help="turns per user")
    ap.add_argument("--max-tokens", type=int, default=512, help="tokens per turn's reply")
    ap.add_argument("--prose", type=int, default=4, help="every Nth user writes prose (0: none)")
    ap.add_argument("--no-side", dest="side", action="store_false", help="no side request after each turn")
    ap.add_argument("--stagger", type=float, default=0.5, help="seconds between the users' starts")
    ap.add_argument("--temperature", type=float, default=0.0, help="sampling temperature (default: greedy)")
    ap.add_argument("--model", default=None, help="the model to ask for (default: the server's first)")
    ap.add_argument("--label", default="run")
    ap.add_argument("--out", type=Path, default=None, help="write every request here, as JSON")
    args = ap.parse_args()
    url = args.url
    model = args.model
    if model is None:
        with urllib.request.urlopen(url.rstrip("/") + "/models", timeout=60) as resp:
            model = json.load(resp)["data"][0]["id"]
    runs, failures = {}, {}
    for n in args.clients or [1]:
        print(f"{args.label}: {n} users, {args.turns} turns each, {model}")
        rows, failed = run(args, url, model, n)
        print(f"{args.label}, {n} users:")
        summary(f"{args.label} c{n}", rows)
        if failed:
            print(f"  {len(failed)} requests FAILED:")
            for f in failed:
                print(f"    {f}")
        runs[str(n)], failures[str(n)] = rows, failed
    if args.out:
        out = {"label": args.label, "model": model, "runs": runs, "failed": failures}
        args.out.write_text(json.dumps(out, indent=1))
    return 1 if any(failures.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
