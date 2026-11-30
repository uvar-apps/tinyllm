#!/usr/bin/env python3
"""Sampled requests' MTP drafts (Qwen3.8-Flash-Next): speculative sampling against the most likely tokens.

    DEV=KFD+AMD uv run python tools/draft_rule_check.py <...-00001-of-00004.gguf> [--temperatures off,1,0.7]

Runs the server's session (its context, K = 4, chains continued by 3, copied blocks of 15, and its saved
programs) over the prompts of tools/spec_check.py, sampled as pi asks (temperature 1, top-k 20, top-p 0.95), with
the drafts of each setting of `draft_temperature` in --temperatures:

- off: the draft head's most likely tokens, accepted when the model's own sample at their row equals them
  (seeded outputs are plain decoding's). A draft is then accepted with probability p(draft).
- F: drafts drawn from the draft head at F times the request's temperature, with its top-k, top-p and min-p, and
  accepted by speculative sampling: with probability min(1, p / q), Σ min(p, q) on average.

For each setting and kind of text (code, prose, thinking) it prints the tokens per cycle, the drafts verified per
cycle, the share of drafts accepted at each position of the chain and the speed. With the most likely tokens it
also estimates, on the same rows (each draft whose prefix the model kept), what speculative sampling would accept
at each F in --temperatures: the mean of Σ min(p, q) against the mean of p(draft). With sampled drafts it checks
the plumbing, and exits non-zero when a check fails: each draft is the token the host's copy of its distribution
gives for its uniform number, each verify row's own sample is the host's draw from that row's distribution, and
the share accepted is within noise of the mean of Σ min(p, q) over the drafts tested.
"""

from __future__ import annotations

import argparse
import collections
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from spec_check import PROMPTS, THINKING, chat

KINDS = {0: "code", 1: "code", 2: "prose", 3: "prose", 4: "prose", 5: "thinking"}
PI = (1.0, 20.0, 0.95, 0.0)  # temperature, top_k, top_p, min_p: the GGUF's defaults, which pi gets


def overlap(target: tuple[np.ndarray, np.ndarray], proposal: tuple[np.ndarray, np.ndarray]) -> float:
    """Σ min(p, q): the probability that speculative sampling accepts a draft drawn from `proposal`."""
    (ids, p), (q_ids, q) = target, proposal
    q_at = ((ids[:, None] == q_ids[None, :]) * q[None, :]).sum(1)
    return float(np.minimum(p, q_at).sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--tokens", type=int, default=512, help="tokens generated per prompt and seed")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--temperatures", default="off,1,0.7", help="draft temperatures (off: the most likely tokens)")
    ap.add_argument("--ctx", type=int, default=262144, help="the server's, so its saved programs serve here")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    from tinyllm.engine.sampling import Sampler, SamplingParams
    from tinyllm.runner.upstream import UpstreamRunner
    from tinyllm.server.serve import find_mtp
    from tinyllm.tg import programs as tl_programs
    from tinyllm.tg.sampler import CANDIDATES, OUTPUT, candidates
    from tinyllm.tg.tokenizer import GGUFTokenizer

    start = time.perf_counter()
    model = Path(args.model).expanduser()
    runner = UpstreamRunner(
        model, args.ctx, chunk=2048, speculative=4, mtp_path=find_mtp(model), copy=15,
        programs=tl_programs.directory(), extend=3,
    )  # fmt: skip
    runner.warmup()
    s, k = runner.session, runner.speculative
    tok = GGUFTokenizer(runner.kv)
    print(f"loaded and compiled in {time.perf_counter() - start:.0f} s")
    device_rows: dict[str, np.ndarray] = {}
    host_seconds: list[float] = []  # the host's acceptance step, per sampled cycle
    accept = s._accept_sampled

    def spy(chain, rows, settings, drafts, draws):  # type: ignore[no-untyped-def]
        device_rows["tokens"] = rows[:, 0].copy()  # the verify's own samples, before the host replaces them
        device_rows["drafts"] = np.asarray(drafts, dtype=np.float32).copy()
        t = time.perf_counter()
        n = accept(chain, rows, settings, drafts, draws)
        host_seconds.append(time.perf_counter() - t)
        return n

    s._accept_sampled = spy
    settings_by_name = [None if t == "off" else float(t) for t in args.temperatures.split(",")]
    sampled_scales = [f for f in settings_by_name if f is not None]
    failed = False
    for scale in settings_by_name:
        s.draft_temperature = scale
        name = "most likely" if scale is None else f"drawn at {scale:g}x"
        stats: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
        tested = collections.defaultdict(lambda: np.zeros((2, k)))  # per kind: drafts tested, accepted, by position
        # per kind and estimate: its sum and the drafts it was taken over, by position
        estimates = collections.defaultdict(lambda: collections.defaultdict(lambda: np.zeros((2, k))))
        host_seconds.clear()
        mismatches = collections.Counter()
        for i, text in enumerate(PROMPTS):
            kind = KINDS[i]
            ids = tok.encode(chat(text, i in THINKING))
            for seed in range(args.seeds):
                params = SamplingParams(temperature=PI[0], top_k=int(PI[1]), top_p=PI[2], seed=1000 * i + seed)
                at = runner.begin(ids)  # a checkpoint of the prompt's first tokens may hold them
                sampler = Sampler(params, ids)
                out = [sampler.sample(runner.feed(ids[at:])).token]
                t0 = time.perf_counter()
                while len(out) < args.tokens and out[-1] not in tok.end_tokens:
                    rows_settings, draws = sampler.speculative_rows(runner.speculative_rows)
                    rows, n = runner.feed_speculative(out[-1], rows_settings, draws=draws if scale else None)
                    m = runner.last_drafted
                    st = stats[kind]
                    st["cycles"] += 1
                    st["tokens"] += n + 1
                    if runner.last_copied:
                        st["copied"] += 1
                        st["copied_accepted"] += n
                    else:
                        st["drafted"] += m
                        st["sampled"] += int(s.last_sampled)
                        table = np.asarray(rows_settings, dtype=np.float32)
                        draft_rows = s._draft_rows_io[1].reshape(k, OUTPUT)
                        chain = [int(d) for d in s._drafts_io[1]]
                        for j in range(min(n, m - 1) + 1):  # the drafts whose prefix the model kept
                            if j >= k:
                                break
                            tested[kind][0, j] += 1
                            tested[kind][1, j] += j < n
                            target = candidates(rows[j], table[j])
                            if s.last_sampled:
                                own = device_rows["drafts"][j]
                                proposal = candidates(draft_rows[j], own)
                                estimates[kind]["predicted"][:, j] += (overlap(target, proposal), 1)
                                q_ids, q = proposal
                                pick = min(int((np.cumsum(q) <= own[4]).sum()), CANDIDATES - 1)
                                mismatches["draft"] += int(q_ids[pick]) != chain[j]
                                mismatches["drafts"] += 1
                            else:
                                p_ids, p = target
                                estimates[kind]["argmax"][:, j] += (float(p[p_ids == chain[j]].sum()), 1)
                                for f in sampled_scales:
                                    proposal = candidates(draft_rows[j], (PI[0] * f, *PI[1:]))
                                    estimates[kind][f"{f:g}"][:, j] += (overlap(target, proposal), 1)
                        if s.last_sampled:
                            for j in range(m + 1):  # the verify's own draws against the host's
                                p_ids, p = candidates(rows[j], table[j])
                                pick = min(int((np.cumsum(p) <= table[j, 4]).sum()), CANDIDATES - 1)
                                mismatches["row"] += int(p_ids[pick]) != int(device_rows["tokens"][j])
                                mismatches["rows"] += 1
                    for j in range(n + 1):
                        out.append(sampler.from_device(rows[j]).token)
                        if out[-1] in tok.end_tokens:
                            break
                stats[kind]["seconds"] += time.perf_counter() - t0
                stats[kind]["generated"] += len(out) - 1
        print(f"\n== drafts: {name}")
        for kind, st in stats.items():
            cycles = st["cycles"]
            mtp = cycles - st["copied"]
            t, a = tested[kind]
            share = " ".join(f"{a[j] / t[j]:.3f}" if t[j] else "  -  " for j in range(k))
            print(f"{kind:8s}: {st['generated'] / st['seconds']:5.1f} tok/s, {st['tokens'] / cycles:.2f} tokens/cycle, "
                  f"{st['drafted'] / max(mtp, 1):.2f} drafts verified, {st['copied']} copied blocks "
                  f"({st['copied_accepted']} accepted), {st['sampled']}/{mtp} cycles sampled; accepted by "
                  f"position {share}")  # fmt: skip
            for label, (sums, counts) in estimates[kind].items():
                est = " ".join(f"{sums[j] / counts[j]:.3f}" if counts[j] else "  -  " for j in range(k))
                what = {"argmax": "p(draft), the rule's own", "predicted": "Σ min(p, q), predicted"}.get(
                    label, f"Σ min(p, q) at {label}x"
                )
                print(f"          {what:28s}: {est}   ({int(counts[0])} cycles)")
            # with sampled drafts, the share accepted against its expectation, by position (nearly every cycle
            # is sampled: the few whose drafts confirmed a copied block's start are counted in the share too)
            if "predicted" in estimates[kind]:
                sums, counts = estimates[kind]["predicted"]
                for j in range(k):
                    if counts[j] >= 30 and counts[j] >= 0.95 * t[j]:
                        expected = sums[j] / counts[j]
                        spread = 4 * math.sqrt(max(expected * (1 - expected), 1e-4) / t[j])
                        if abs(a[j] / t[j] - expected) > spread:
                            print(f"FAIL {kind} position {j}: accepted {a[j] / t[j]:.3f}, expected {expected:.3f}")
                            failed = True
        if scale is not None:
            if host_seconds:
                print(f"host acceptance step: {1e6 * np.median(host_seconds):.0f} us median, "
                      f"{1e6 * np.percentile(host_seconds, 90):.0f} at the 90th percentile")  # fmt: skip
            for what, total in (("draft", "drafts"), ("row", "rows")):
                bad, count = mismatches[what], mismatches[total]
                print(f"{what}s against the host's draw: {bad} of {count} differ")
                failed = failed or bad > max(1, count // 1000)  # a draw at the edge of a rounded cumulative sum
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
