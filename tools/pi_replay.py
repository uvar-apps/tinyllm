#!/usr/bin/env python3
"""Replay a recorded pi coding-agent session against a server: the user's workload as a benchmark.

    python3 tools/pi_replay.py extract ~/.pi/agent/sessions/<cwd>/<id>.jsonl <dir>    # pi's requests, rebuilt
    python3 tools/pi_replay.py run <dir> http://127.0.0.1:8011/v1 [--label tinyllm] [--first 0 --last 29]
    python3 tools/pi_replay.py run <dir> http://127.0.0.1:8080/v1 --model gufo-qwen3.8-flash-next --label gufo
    python3 tools/pi_replay.py run <dir> http://127.0.0.1:8011/v1 --label greedy --temperature 0 --texts

`extract` starts a recorder on a local port and runs tools/pi_requests.mjs (bun, pi-ai's own request code), which
sends the session's requests to it: <dir>/NNN.json holds each request body as pi sent it, and <dir>/replies.json
pi's recorded prompt and output tokens per reply. `run` sends the bodies in order to a server, each with its
original reply's output tokens as max_tokens and the sampling pi left to the server, streams the reply and prints
per request: prompt tokens (against pi's record), time to first token, output tokens and the decode rate (tokens
after the first over the time after the first). It ends with the per-request median, mean and range and the
token-weighted rate, and writes <dir>/run-<label>.json.

The history of every request is the recorded session's, not what the server answers in the replay, so each
request's prompt is the original one; a server that reuses the previous reply's state then computes that reply
again (the original's tokens), which costs first-token time, not decode speed. Replies are sampled: lengths and
texts differ from the session's, and from one run to the next.

--temperature T replaces the sampling pi asked for (0: greedy, whose replies two versions of a server share up to
the first near-tie, so their acceptance can be compared on the same text). --texts keeps each reply's text (its
reasoning, content and tool call arguments, in the order they streamed) in the run's file.
"""

from __future__ import annotations

import argparse
import http.server
import json
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def extract(session: Path, out: Path, port: int) -> int:
    out.mkdir(parents=True, exist_ok=True)
    count = [0]

    class Recorder(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers.get("content-length", 0)))
            (out / f"{count[0]:03d}.json").write_bytes(body)
            count[0] += 1
            chunk = {"id": "r", "object": "chat.completion.chunk", "created": 0, "model": "m",
                     "choices": [{"index": 0, "delta": {"content": ""}, "finish_reason": "stop"}]}  # fmt: skip
            usage = {**chunk, "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
            data = f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode()
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), Recorder)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    proc = subprocess.run(
        ["bun", str(REPO / "tools" / "pi_requests.mjs"), str(session), f"http://127.0.0.1:{port}/v1"],
        capture_output=True,
        text=True,
    )
    server.shutdown()
    if proc.returncode:
        print(proc.stdout[-2000:], proc.stderr[-3000:], file=sys.stderr)
        return 1
    replies = []
    for line in proc.stdout.splitlines():
        parts = line.split()
        replies.append({"index": int(parts[0]), "prompt": int(parts[2]), "output": int(parts[4]), "stop": parts[6]})
    (out / "replies.json").write_text(json.dumps(replies, indent=1))
    print(f"{count[0]} requests recorded in {out} ({len(replies)} replies in the session)")
    return 0 if count[0] == len(replies) else 1


def run(
    directory: Path,
    url: str,
    label: str,
    first: int,
    last: int | None,
    model: str | None = None,
    seed: int | None = None,
    temperature: float | None = None,
    texts: bool = False,
) -> int:
    replies = json.loads((directory / "replies.json").read_text())
    rows = []
    for reply in replies[first : None if last is None else last + 1]:
        body = json.loads((directory / f"{reply['index']:03d}.json").read_text())
        body.pop("max_completion_tokens", None)
        body["max_tokens"] = max(1, reply["output"])
        body["stream"], body["stream_options"] = True, {"include_usage": True}
        if model:  # the name a router (llama-swap) serves the model under
            body["model"] = model
        if seed is not None:  # each request its own fixed sampling stream: a run repeats while the numbers do
            body["seed"] = seed + reply["index"]
        if temperature is not None:
            body["temperature"] = temperature
        req = urllib.request.Request(
            url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json", "authorization": "Bearer replay"},
        )
        start = time.perf_counter()
        first_at = last_at = None
        usage: dict[str, int] = {}
        finish = None
        text: list[str] = []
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
                    if texts:
                        text.append(delta.get("reasoning_content") or "")
                        text.append(delta.get("content") or "")
                        text += [
                            (c.get("function") or {}).get("arguments") or "" for c in delta.get("tool_calls") or []
                        ]
                    if delta.get("content") or delta.get("reasoning_content") or delta.get("tool_calls"):
                        now = time.perf_counter()
                        first_at = first_at or now
                        last_at = now
                    finish = choice.get("finish_reason") or finish
        out_tokens = int(usage.get("completion_tokens", 0))
        ttft = (first_at or time.perf_counter()) - start
        decode = (out_tokens - 1) / (last_at - first_at) if first_at and last_at and last_at > first_at else 0.0
        row = {
            "index": reply["index"],
            "prompt": int(usage.get("prompt_tokens", 0)),
            "pi_prompt": reply["prompt"],
            "output": out_tokens,
            "pi_output": reply["output"],
            "ttft": ttft,
            "decode": decode,
            "finish": finish,
        }
        if texts:
            row["text"] = "".join(text)
        rows.append(row)
        print(
            f"{row['index']:3d} prompt {row['prompt']:6d} (pi {row['pi_prompt']:6d}) ttft {ttft:5.2f} s, "
            f"out {out_tokens:5d} (pi {reply['output']:5d}) {finish:6s} decode {decode:5.1f} tok/s",
            flush=True,
        )
    rates = [r["decode"] for r in rows if r["output"] > 1]
    total = sum(r["output"] - 1 for r in rows if r["output"] > 1)
    seconds = sum((r["output"] - 1) / r["decode"] for r in rows if r["output"] > 1 and r["decode"])
    print(
        f"{label}: {len(rates)} requests, per request median {statistics.median(rates):.1f} tok/s, mean "
        f"{statistics.mean(rates):.1f}, range {min(rates):.1f}-{max(rates):.1f}; token-weighted {total / seconds:.1f} "
        f"over {total} tokens; first token median {statistics.median(r['ttft'] for r in rows):.2f} s"
    )
    (directory / f"run-{label}.json").write_text(json.dumps(rows, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract")
    e.add_argument("session", type=Path)
    e.add_argument("dir", type=Path)
    e.add_argument("--port", type=int, default=8099)
    r = sub.add_parser("run")
    r.add_argument("dir", type=Path)
    r.add_argument("url")
    r.add_argument("--label", default="run")
    r.add_argument("--first", type=int, default=0)
    r.add_argument("--last", type=int, default=None)
    r.add_argument("--model", default=None, help="the model name to ask for (default: the one pi sent)")
    r.add_argument("--seed", type=int, default=None, help="sample request i with seed SEED + i (default: unseeded)")
    r.add_argument("--temperature", type=float, default=None, help="instead of the sampling pi asked for (0: greedy)")
    r.add_argument("--texts", action="store_true", help="keep each reply's text in the run's file")
    args = ap.parse_args()
    if args.cmd == "extract":
        return extract(args.session.expanduser(), args.dir, args.port)
    return run(
        args.dir, args.url, args.label, args.first, args.last, args.model, args.seed, args.temperature, args.texts
    )


if __name__ == "__main__":
    sys.exit(main())
