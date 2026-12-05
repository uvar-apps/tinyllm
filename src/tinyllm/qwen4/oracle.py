"""Qwen4-35B-A3B's golden records: `python -m tinyllm.qwen4.oracle capture | check`.

`tinyllm oracle` runs a record on `tinyllm.tg.upstream.UpstreamSession`, every other model's session; Qwen4's
records run on its own (`tinyllm.qwen4.tg.session.Qwen4Session`), as `tinyllm serve` runs the model
(`tinyllm.qwen4.handles`). The records, the capture and the comparison are tinyllm's (`tinyllm.oracle`); only the
session differs. Qwen4's records are kept apart from the others' (tests/golden/qwen4), which `tinyllm oracle` checks.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from tinyllm.oracle.record import DEFAULT_PROMPTS, OracleRecord, compare
from tinyllm.weights.resolve import find_model


def capture(
    model: Path,
    prompts: list[dict[str, str]],
    decode: int = 16,
    max_context: int = 1024,
    chunk: int = 32,
    topk: int = 8,
    device: str | None = None,
    yarn: dict[str, Any] | None = None,
) -> OracleRecord:
    """`tinyllm.oracle.capture.capture` on a `Qwen4Session`."""
    from tinyllm import device as device_mod

    device_mod.configure(device)
    from tinyllm.oracle.capture import capture_session
    from tinyllm.qwen4.tg.session import Qwen4Session
    from tinyllm.tg import yarn as tl_yarn

    scaling = tl_yarn.Scaling(int(yarn["native"]), str(yarn["mode"])) if yarn else None
    session = Qwen4Session(model, max_context, rows=1, chunk=chunk, logits=True, yarn=scaling)
    return capture_session(session, model, prompts, decode, topk)


def _model(name: str | None, golden: OracleRecord | None = None) -> Path:
    from tinyllm import qwen4

    model = find_model(name or (golden.model["file"] if golden else ""))
    if not qwen4.handles(model):
        raise SystemExit(f"{model.name} is not a Qwen4-35B-A3B file: `tinyllm oracle` runs it")
    return model


def _capture(args: argparse.Namespace) -> int:
    """`tinyllm.oracle.commands._capture` with `capture`."""
    from tinyllm.tg import yarn as tl_yarn
    from tinyllm.weights import gguf

    prompts = json.loads(Path(args.prompts).read_text()) if args.prompts else DEFAULT_PROMPTS
    model = _model(args.model)
    try:  # a context past the model's native one only through YaRN
        scaling = tl_yarn.check(gguf.read(model, header_only=True).kv, args.ctx, args.yarn)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    yarn = {"mode": scaling.mode, "native": scaling.native} if scaling else None
    record = capture(model, prompts, args.decode, args.ctx, topk=args.topk, device=args.device, yarn=yarn)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(record.to_json())
    steps = sum(len(p.steps) for p in record.prompts)
    print(f"wrote {out}: {len(record.prompts)} prompts, {steps} steps, device {record.device_kind}")
    return 0


def _check(args: argparse.Namespace) -> int:
    """`tinyllm.oracle.commands._check` with `capture`."""
    golden = OracleRecord.load(args.golden)
    model = _model(args.model, golden)
    prompts = [{"id": p.id, "text": p.text} for p in golden.prompts]
    cfg = golden.config
    fresh = capture(
        model, prompts, cfg["decode"], cfg["max_context"], cfg["chunk"], cfg["topk"], args.device, cfg.get("yarn")
    )
    if fresh.model["fingerprint"] != golden.model["fingerprint"]:
        print(f"warning: {model.name} is not the file the record was captured from")
    if fresh.tinygrad_rev != golden.tinygrad_rev:
        print(
            f"note: record captured on tinygrad {str(golden.tinygrad_rev)[:12]}, running {str(fresh.tinygrad_rev)[:12]}"
        )
    result = compare(golden, fresh, args.atol)
    kind = (
        "same device kind"
        if golden.device_kind == fresh.device_kind
        else f"{golden.device_kind} record vs {fresh.device_kind} run"
    )
    print(f"{Path(args.golden).name} ({kind}): {'OK' if result.ok else 'MISMATCH'}")
    print(result.summary())
    return 0 if result.ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tinyllm.qwen4.oracle", description=__doc__)
    sub = p.add_subparsers(dest="oracle_command", required=True)

    def device_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--device", default=None, help="auto, amd, cpu, nv, cuda or a tinygrad DEV string (default: auto)"
        )

    op = sub.add_parser("capture", help="run Qwen4's session greedily and record tokens and top logits")
    op.add_argument("model")
    op.add_argument("--out", required=True, metavar="PATH")
    device_arg(op)
    op.add_argument("--prompts", metavar="PATH", help="JSON list of {id, text} (default: built-in set)")
    op.add_argument("--decode", type=int, default=16, help="tokens to generate per prompt (default: %(default)s)")
    op.add_argument("--ctx", type=int, default=1024)
    op.add_argument("--topk", type=int, default=8)
    op.add_argument(
        "--yarn", choices=("fixed", "dynamic"), default=None, help="a --ctx past the model's native one, by YaRN"
    )
    op = sub.add_parser("check", help="recapture and compare with a stored record")
    op.add_argument("golden")
    op.add_argument("--model", help="model path (default: located by the file name stored in the record)")
    device_arg(op)
    op.add_argument("--atol", type=float, default=None, help="allowed logit difference (default: by device)")
    args = p.parse_args(argv)
    return {"capture": _capture, "check": _check}[args.oracle_command](args)


if __name__ == "__main__":
    sys.exit(main())
