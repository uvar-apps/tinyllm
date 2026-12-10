"""Compare two servers' request lines: every logged count of each request (finish reason, prompt, cached, out, copied,
cycles, accepted, drafted), ignoring ids, sessions and times, then the per-request median prefill and decode rates.

This is how a change is shown not to touch a model's path: serve the model from main and from the change, replay
the same greedy requests (`tools/agent_bench.py`) against each, keep each server log's request lines
(`grep " chatcmpl-" serve.log > X.lines`) and require them IDENTICAL. Rates are printed only to report; they vary
between starts.

Usage: compare_lines.py A.lines B.lines   (exit 0 when identical)
"""

import re
import statistics
import sys

COUNTS = re.compile(
    r"chatcmpl-\S+ (\w+) (?:session \d+ )?prompt (\d+) \(cached (\d+)\) out (\d+)(?: \(copied (\d+)\))?"
    r"(?:\s+cycles (\d+) of [\d.]+ ms, accepted (\d+) of (\d+))?"
)
RATES = re.compile(r"prefill ([\d.]+) tok/s\s+decode ([\d.]+) tok/s")


def read(path: str) -> tuple[list[tuple[str | None, ...]], list[float], list[float]]:
    counts, prefill, decode = [], [], []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            m = COUNTS.search(line)
            if m is None:
                raise SystemExit(f"{path}: unread line: {line.strip()}")
            counts.append(m.groups())
            r = RATES.search(line)
            if r:
                prefill.append(float(r.group(1)))
                decode.append(float(r.group(2)))
    return counts, prefill, decode


def main() -> int:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a, b = read(sys.argv[1]), read(sys.argv[2])
    same = a[0] == b[0]
    for i, (x, y) in enumerate(zip(a[0], b[0], strict=False)):
        text = " ".join(str(v) for v in x if v is not None)
        other = " ".join(str(v) for v in y if v is not None)
        print(f"{i}: {text}  {'==' if x == y else '!= ' + other}")
    print(f"{len(a[0])} and {len(b[0])} requests: {'IDENTICAL' if same else 'DIFFERENT'}")
    for name, (_, p, d) in ((sys.argv[1], a), (sys.argv[2], b)):
        if p and d:
            prefill, decode = statistics.median(p), statistics.median(d)
            print(f"{name}: prefill median {prefill:.0f} tok/s, decode median {decode:.2f} tok/s")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
