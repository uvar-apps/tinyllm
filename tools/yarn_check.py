#!/usr/bin/env python3
"""Dynamic YaRN (tinyllm.tg.yarn) in a real session, with the native context lowered so that small contexts cross it.

    DEV=KFD+AMD uv run python tools/yarn_check.py [model.gguf] [--native 1024] [--chunk 128]
    DEV=KFD+AMD uv run python tools/yarn_check.py <Flash-Next shard 1>

A prompt P of about three native contexts and a short prompt Q, greedy, in logits mode. Sessions:

- A: `fixed` YaRN at factor 3 (context 3 x native): every position of P at factor 3 (in a process of its own);
- B: `dynamic` YaRN at the same context, so the two differ in the rotation alone (the sparse attention's kernels of
  Flash-Next depend on the context).

Each session runs Q once first and compares only later runs: on Flash-Next a session's first run of a prompt differs
from its later ones (mean KL 1.7e-2 on Q, factor 1 throughout, December 3, 2026), with or without YaRN; on the 0.8B
it does not.

Checks, exiting non-zero on a failure:

1. B runs P in one go with `yarn_reach` set to its length: factor 3 from the first call, as A. The logits at the end
   of P and over 16 tokens fed after it (A's greedy tokens) match A's (the same most likely token, KL under 1e-3).
2. B runs P's first 7/8 of a native context alone (factor 1), then the rest with `yarn_reach`: the factor turns to
   3 and the cached keys are rotated again. The first attention layer's keys (its input comes from no attention,
   so it is the same at any factor) match those B wrote at factor 3 directly in 1, within two halves' last places
   per rotary pair; so do the sparse attention's block keys where the model has them. Its logits are closer to A's
   than the same run's without the rotation of the keys (the tables alone rewritten). Not by much on Flash-Next
   (mean KL 9.9e-3 against 1.4e-2; 1.1e-3 against 5.0e-3 on the 0.8B): what the first part computed at factor 1
   other than the keys' rotation stays (its values, the later layers' inputs, the recurrent state of the DeltaNet
   layers, three in four), as in Gufo.
3. B runs Q again after all that: the factor is back to 1 and the logits are those of Q run before, bit for bit.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

STEPS = 16
REPO = Path(__file__).resolve().parents[1]


def kl(p_logits: np.ndarray, q_logits: np.ndarray) -> float:
    """KL(p || q) of two logit rows."""
    p = p_logits.astype(np.float64) - p_logits.max()
    q = q_logits.astype(np.float64) - q_logits.max()
    lp, lq = p - np.log(np.exp(p).sum()), q - np.log(np.exp(q).sum())
    return float((np.exp(lp) * (lp - lq)).sum())


def run(session: Any, parts: list[list[int]], reach: int, fed: list[int]) -> list[np.ndarray]:
    """Logits at the end of `parts` (run one after the other, `yarn_reach` set before the last) and after each of
    `fed`."""
    session.reset()
    out: Any = None
    for i, part in enumerate(parts):
        if i == len(parts) - 1:
            session.yarn_reach = reach
        out = session.prefill(part)
    rows = [np.array(out[0], dtype=np.float32)]
    for t in fed:
        rows.append(np.array(session.step([t])[0], dtype=np.float32))
    return rows


def compare(name: str, ref: list[np.ndarray], got: list[np.ndarray]) -> tuple[int, float]:
    same = sum(int(np.argmax(a) == np.argmax(b)) for a, b in zip(ref, got, strict=True))
    divergence = float(np.mean([kl(a, b) for a, b in zip(ref, got, strict=True)]))
    worst = max(float(np.max(np.abs(a - b))) for a, b in zip(ref, got, strict=True))
    print(f"  {name}: same top token {same}/{len(ref)}, mean KL {divergence:.2e}, largest logit difference {worst:.4f}")
    return same, divergence


def pair_ulps(a: np.ndarray, b: np.ndarray, rope: int) -> float:
    """The largest difference of rotated values (..., rope), in last places of each rotary pair's length in b."""
    a32, b32 = a.astype(np.float32), b.astype(np.float32)
    half = rope // 2
    length = np.hypot(b32[..., :half], b32[..., half:rope])
    spacing = np.spacing(np.concatenate([length, length], axis=-1).astype(np.float16)).astype(np.float32)
    return float(np.max(np.abs(a32[..., :rope] - b32[..., :rope]) / np.maximum(spacing, 2.0**-24)))


def first_attention(session: Any) -> Any:
    return next(b for b in session.model.blk if hasattr(b, "cache_kv"))


def prompts(session: Any, native: int) -> tuple[list[int], list[int]]:
    """P (2.9 native contexts of tinyllm's own source) and Q (200 tokens of another file)."""
    tok = session.tokenizer()
    p = [int(t) for t in tok.encode((REPO / "src/tinyllm/tg/upstream.py").read_text())][: int(2.9 * native)]
    q = [int(t) for t in tok.encode((REPO / "src/tinyllm/tg/yarn.py").read_text())][:200]
    assert len(p) == int(2.9 * native) and len(q) == 200, "the source files are too short for the prompts"
    return p, q


def fixed_part(path: Path, native: int, chunk: int, out: Path) -> None:
    """Session A in a process of its own (two sessions of a large model would not fit together): P and A's greedy
    continuation, with the logits, into `out`."""
    from tinyllm.tg import yarn as tl_yarn
    from tinyllm.tg.upstream import UpstreamSession

    fixed = UpstreamSession(path, 3 * native, chunk=chunk, logits=True, yarn=tl_yarn.Scaling(native, "fixed"))
    p, q = prompts(fixed, native)
    run(fixed, [q], len(q), q[:STEPS])  # the first run (see the module's docstring)
    a = run(fixed, [p], len(p), [])
    fed: list[int] = []
    for _ in range(STEPS):
        fed.append(int(np.argmax(a[-1])))
        a.append(np.array(fixed.step([fed[-1]])[0], dtype=np.float32))
    np.savez(out, logits=np.stack(a), fed=np.asarray(fed), p=np.asarray(p), factor=fixed.yarn_factor)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=None, help="default: the dev model (tests/conftest.py)")
    ap.add_argument("--native", type=int, default=1024, help="the native context the check pretends (default: 1024)")
    ap.add_argument("--chunk", type=int, default=128)
    ap.add_argument("--fixed-out", default=None, help=argparse.SUPPRESS)  # run session A only, into this file
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    from tinyllm.weights.resolve import find_model

    path = find_model(args.model or "Qwen3.5-0.8B-Q8_0.gguf")
    native = args.native
    if args.fixed_out:
        fixed_part(path, native, args.chunk, Path(args.fixed_out))
        return 0
    start = time.perf_counter()
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "fixed.npz"
        cmd = [sys.executable, __file__, str(path), "--native", str(native), "--chunk", str(args.chunk)]
        subprocess.run([*cmd, "--fixed-out", str(out)], check=True)
        saved = np.load(out)
        a = list(saved["logits"])
        fed, p_fixed, factor = [int(t) for t in saved["fed"]], [int(t) for t in saved["p"]], float(saved["factor"])
    print(f"session A ran in {time.perf_counter() - start:.0f} s")

    from tinyllm.tg import yarn as tl_yarn
    from tinyllm.tg.upstream import UpstreamSession

    dynamic = UpstreamSession(path, 3 * native, chunk=args.chunk, logits=True, yarn=tl_yarn.Scaling(native, "dynamic"))
    p, q = prompts(dynamic, native)
    assert p == p_fixed
    rope = int(dynamic.model.config.rope_dim)
    ok = True
    run(dynamic, [q], len(q), q[:STEPS])  # the first run (see the module's docstring)
    q_first = run(dynamic, [q], len(q), q[:STEPS])
    assert dynamic.yarn_factor == 1.0
    print(f"P: {len(p)} tokens, Q: {len(q)}, native {native}; A at factor {factor:g}")

    print("1. B runs P in one go")
    one = run(dynamic, [p], len(p), fed)
    same, divergence = compare("B vs A", a, one)
    print(f"  factor {dynamic.yarn_factor:g}")
    ok &= dynamic.yarn_factor == 3.0 and same == len(a) and divergence < 1e-3
    block = first_attention(dynamic)
    direct_keys = block.cache_kv[0].numpy()[..., : len(p), :rope].copy()
    blk = getattr(getattr(block, "indexer", None), "cache_blk", None)
    kpool = int(block.indexer.idx.kpool) if blk is not None else 0
    direct_blk = blk.numpy()[:, :rope, : len(p) // kpool].copy() if blk is not None else None

    split = native * 7 // 8
    print(f"2. B runs {split} tokens of P, then the rest")
    two = run(dynamic, [p[:split], p[split:]], len(p), fed)
    _, div_two = compare("B (keys rotated again) vs A", a, two)
    turned_keys = block.cache_kv[0].numpy()[..., :split, :rope]
    ulps = pair_ulps(turned_keys, direct_keys[..., :split, :], rope)
    print(f"  first attention layer's keys of the {split}: {ulps:.2f} last places from those written at factor 3")
    ok &= ulps <= 2
    if direct_blk is not None and blk is not None:
        full = split // kpool  # the block keys of the complete blocks among them
        turned_blk = blk.numpy()[:, :rope, :full]
        scale = float(np.max(np.abs(direct_blk[..., :full])))
        err = float(np.max(np.abs(turned_blk - direct_blk[..., :full]))) / scale
        print(f"  its block keys: largest difference {err:.2e} of the largest value")
        ok &= err < 1e-4

    rerotated = tl_yarn.rerotated
    tl_yarn.rerotated = lambda x, old, new: x  # the tables rewritten, the cached keys left as they were
    try:
        bare = run(dynamic, [p[:split], p[split:]], len(p), fed)
    finally:
        tl_yarn.rerotated = rerotated
    _, div_bare = compare("B (keys not rotated) vs A", a, bare)
    print(f"  the rotation takes the mean KL from {div_bare:.2e} to {div_two:.2e}")
    ok &= div_two < div_bare

    print("3. B runs Q again")
    q_again = run(dynamic, [q], len(q), q[:STEPS])
    identical = all(np.array_equal(x, y) for x, y in zip(q_first, q_again, strict=True))
    print(f"  factor {dynamic.yarn_factor:g}, logits {'bit for bit' if identical else 'DIFFER'}")
    ok &= dynamic.yarn_factor == 1.0 and identical
    rotation = dynamic._rotation
    assert rotation is not None
    print(f"{rotation.changes} factor changes, {1000 * rotation.seconds / max(rotation.changes, 1):.0f} ms each")
    print("OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
