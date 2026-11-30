#!/usr/bin/env python3
"""The rollback of Qwen3.8-Flash-Next's DeltaNet verify by replay against a verify of the kept rows alone.

    DEV=KFD+AMD uv run python tools/delta_replay_check.py <...-00001-of-00004.gguf> [--mtp mtp.gguf]

A verify keeps no state after each row: it writes the state it started from and each row's operands, and a
rollback to row n replays rows 0..n from there (`tinyllm.tg.kernels.deltanet.replay_rows`). For a few DeltaNet
layers of the model, for verifies of 5, 8 and 16 rows (K + 1, K + extend + 1, a copied block's) on random inputs
after a prefill, and every n from 0 to T - 2: from n = 2 (a verify takes at least the convolution's 3 rows), the
recurrent and convolution states after `restore_from(n)` against those after a verify of the first n + 1 rows from
the same starting state (5 and 8 rows; at 16 the input projections run on the matrix cores, with other operands than
a shorter verify's). And at every size and every n, the states after the verify and after each `restore_from(n)`
against the gated delta rule replayed in float64 from the starting state and the operands the verify kept (n = 0
and 1, the rollbacks of a cycle whose first or second draft is rejected, only so). The replay compiles
the scan for its own row count, so it may differ from the verify in the last place: the largest difference must
stay under 1e-5 of the state's largest value. Exits non-zero otherwise.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

LIMIT = 1e-5


def rule(base: np.ndarray, keep: list[np.ndarray], count: int) -> np.ndarray:
    """The gated delta rule over the first `count` kept tokens from `base` (1, H, V, K), in float64, as the scan
    computes it (key head h % key heads for value head h): S <- S * decay + outer((v - decay * S k) * beta, k)."""
    _, k, v, beta, alpha, _ = (x[0].astype(np.float64) for x in keep)
    state = base[0].astype(np.float64).copy()
    heads, key_heads = state.shape[0], k.shape[0]
    for t in range(count):
        for h in range(heads):
            kt, decay = k[h % key_heads, t], alpha[h, t]
            delta = (v[h, t] - decay * state[h] @ kt) * beta[h, t]
            state[h] = state[h] * decay + np.outer(delta, kt)
    return state[None]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--mtp", default=None)
    args = ap.parse_args()

    from tinyllm import device

    device.configure("amd")
    from tinygrad import Tensor, UOp

    from tinyllm.server.serve import find_mtp
    from tinyllm.tg import speculative as spec
    from tinyllm.tg.upstream import UpstreamSession

    model = Path(args.model).expanduser()
    mtp = Path(args.mtp).expanduser() if args.mtp else find_mtp(model)
    s = UpstreamSession(model, 4096, rows=1, chunk=256, logits=True, speculative=4, mtp_path=mtp, extend=3, copy=15)
    s.prefill(list(range(1000, 1300)))
    pos = s.pos
    var = UOp.variable("check_pos", 1, s.max_context - 1)
    rng = np.random.default_rng(0)
    blocks = [b for b in s._recurrent if b.keep is not None]
    failures = 0
    for b in blocks[:: max(1, len(blocks) // 3)]:
        state0 = b.recurrent_state.numpy().copy()
        conv0 = b.conv_state.numpy().copy()
        scale = float(np.abs(state0).max()) or 1.0

        def reset(b: object = b, state0: np.ndarray = state0, conv0: np.ndarray = conv0) -> None:
            b.recurrent_state.assign(Tensor(state0)).realize()  # type: ignore[attr-defined]
            b.conv_state.assign(Tensor(conv0)).realize()  # type: ignore[attr-defined]

        def verify(x: np.ndarray, b: object = b) -> None:
            with spec.recording([b]):
                b._attention(Tensor(x), (var.bind(pos),)).realize()  # type: ignore[attr-defined]

        for T in (5, 8, 16):
            x = (rng.standard_normal((1, T, int(s.model.config.dim))) * 0.5).astype(np.float32)
            worst, worst_rule = 0.0, 0.0
            reset()
            verify(x)
            base, keep = b.base.numpy().copy(), [t.numpy().copy() for t in b.keep]
            after = b.recurrent_state.numpy().copy()
            worst_rule = float(np.abs(after - rule(base, keep, T)).max()) / scale
            for n in range(T - 1):
                if T < 16 and n >= 2:  # a verify of the first n + 1 rows from the same state
                    reset()
                    verify(x[:, : n + 1])
                    want, want_conv = b.recurrent_state.numpy().copy(), b.conv_state.numpy().copy()
                    reset()
                    verify(x)
                    Tensor.realize(*b.restore_from(n))
                    got, got_conv = b.recurrent_state.numpy(), b.conv_state.numpy()
                    conv_scale = max(float(np.abs(want_conv).max()), 1e-30)
                    worst = max(worst, float(np.abs(got - want).max()) / scale)
                    worst = max(worst, float(np.abs(got_conv - want_conv).max()) / conv_scale)
                else:
                    b.recurrent_state.assign(Tensor(after)).realize()
                    Tensor.realize(*b.restore_from(n))
                    got = b.recurrent_state.numpy()
                worst_rule = max(worst_rule, float(np.abs(got - rule(base, keep, n + 1)).max()) / scale)
            ok = worst <= LIMIT and worst_rule <= LIMIT
            failures += not ok
            against = f"a verify of n + 1 rows {worst:.2e}, " if T < 16 else ""
            print(f"{'ok  ' if ok else 'FAIL'} layer {s.model.blk.index(b)}, {T} rows, every n: restore(n) against "
                  f"{against}the rule in float64 {worst_rule:.2e} of the largest value", flush=True)  # fmt: skip
        reset()
    print(f"tinyllm delta replay check: {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
