"""`tinyllm serve` for Qwen4-35B-A3B: `tinyllm.server.serve.main` hands a Qwen4 file here (`tinyllm.qwen4.handles`).

The same server, engine and options as every model's (`tinyllm.server.serve.add_parser`), run with Qwen4's runner
(`tinyllm.qwen4.runner.Qwen4Runner`), tokenizer and chat encoder (`tinyllm.qwen4.tg.tokenizer`) and settings:

- prefill calls of 2,048 tokens and tinygrad's generic kernels tuned by BEAM 2, as for Qwen3.8-Flash-Next, whose
  architecture (`qwen4exp`) and kernels Qwen4 shares;
- 2 MTP drafts a cycle. The block rarely gets a draft right past its first (in llama.cpp too), so a longer chain
  costs more than it brings: spec_check's six prompts had a per-prompt median of 82.5 tok/s at 2, 80.8 at 3 and
  70.4 at 4 (docs/05-qwen4-35b-a3b.md, Q4). Copied blocks of 15 drafts and chains continued by 3, as Flash-Next;
- its native context, 1,048,576 tokens (docs/05-qwen4-35b-a3b.md, section 4);
- prompts from Qwen4's official encoder, not the GGUF's Jinja template, which the model card calls "for backward
  compatibility only" (`tinyllm.qwen4.chat`);
- its compiled programs in a directory of their own (`program_directory`);
- no garbage collection while loading and warming up: tinygrad's graphs and programs are millions of objects, which
  each collection walked again (4.2 s of a 35 s start; loading the programs 3.5 -> 1.7 s, linking 2.9 -> 1.3 s).
  After the warm-up one collection, then what is left is kept out of later ones (`gc.freeze`).
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import signal
import threading
import time
from pathlib import Path

log = logging.getLogger("tinyllm.serve")

CHUNK, BEAM = 2048, 2
DRAFTS, COPY, EXTEND = 2, 15, 3
SUFFIX = "-qwen4"


def program_directory() -> Path | None:
    """Where Qwen4's programs are kept unless --program-cache says: beside the directory other models' are kept in
    (`tinyllm.tg.programs.directory`), its name with SUFFIX. That directory keeps the programs of the four sessions
    used last (`tinyllm.tg.programs.KEPT`), so Qwen4's two files would evict other models' there."""
    from tinyllm.tg import programs as tl_programs

    found = tl_programs.directory()
    return None if found is None else found.with_name(found.name + SUFFIX)


def main(args: argparse.Namespace, path: Path) -> int:
    from tinyllm.server.serve import DRAFT_TEMPERATURE, sampling_defaults

    if args.draft_model:
        raise SystemExit(f"{path.name}: Qwen4-35B-A3B drafts with its own MTP block, not a DFlash2 drafter")
    if args.mtp:
        raise SystemExit(f"{path.name}: Qwen4-35B-A3B's MTP block is in its own file")
    chunk = args.chunk or CHUNK
    beam = args.beam if args.beam is not None else BEAM
    if beam and "JITBEAM" not in os.environ:  # read by tinygrad when it compiles the programs
        os.environ["JITBEAM"] = str(beam)
    from tinyllm import device

    device.configure(args.device)
    import uvicorn

    from tinyllm.engine.core import Engine
    from tinyllm.qwen4.runner import Qwen4Runner
    from tinyllm.qwen4.tg.tokenizer import Qwen4Template, Qwen4Tokenizer
    from tinyllm.server.app import ServerConfig, create_app
    from tinyllm.server.client import EngineClient
    from tinyllm.tg import yarn as tl_yarn
    from tinyllm.weights import gguf

    gc.disable()  # until the warm-up is done (module docstring)
    start = time.perf_counter()
    kv = gguf.read(path, header_only=True).kv
    arch = str(kv.get("general.architecture", ""))
    k = args.speculative if args.speculative is not None else DRAFTS
    copy = args.copy if args.copy is not None else COPY
    extend = args.extend if args.extend is not None else EXTEND
    context = args.ctx or int(kv[f"{arch}.context_length"])
    try:  # a context past the model's native one only through YaRN (tinyllm.tg.yarn)
        yarn = tl_yarn.check(kv, context, args.yarn)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    runner = Qwen4Runner(
        path,
        context,
        chunk=chunk,
        speculative=k,
        checkpoints=args.state_checkpoints,
        copy=copy if k else 0,
        programs=None if args.program_cache == "0" else args.program_cache or program_directory(),
        extend=extend if k else 0,
        yarn=yarn,
    )
    session = runner.session
    if args.extend_gate is not None and runner.speculative:
        session.extend_gate = None if args.extend_gate == "off" else float(args.extend_gate)
    if args.spec_trace:
        runner.spec_trace = str(Path(args.spec_trace).expanduser())
    if runner.speculative:
        scale = args.draft_temperature if args.draft_temperature is not None else DRAFT_TEMPERATURE
        session.draft_temperature = None if scale == "off" else float(scale)
    tokenizer = Qwen4Tokenizer(runner.kv)
    template = None if args.no_chat_template else Qwen4Template(tokenizer)
    drafting = f", {runner.speculative} MTP drafts per step" if runner.speculative else ""
    rows = session.draft_head_rows if runner.speculative else None
    drafting += f" from the head's first {rows:,} tokens" if rows else ""
    more = int(session.extend) if runner.speculative else 0
    if more and session.extend_gate is not None:
        drafting += f", {more} more when each has p >= {session.extend_gate:g}"
    if runner.speculative and getattr(runner, "takes_draws", False):
        drafting += f", sampled requests' drafts drawn at {session.draft_temperature:g}x their temperature"
    drafting += f", copied blocks of {runner.copy}" if runner.copy else ""
    tuned = f", BEAM {os.environ['JITBEAM']} for tinygrad's kernels" if os.environ.get("JITBEAM") else ""
    saved = session.programs
    if saved.restored:
        doing = f"{len(saved.loaded)} programs loaded from {saved.path} ({saved.seconds:.1f}s), running each once"
    else:
        doing = f"compiling (programs {saved.note})" if saved.note else "compiling"
    log.info(
        "loaded %s in %.1fs (Qwen4-35B-A3B's own code, tinyllm.qwen4: %s)%s; %s (prefill chunks of %d%s)",
        path.name,
        time.perf_counter() - start,
        ", ".join(f"{n} {name}" for name, n in session.adopted.items()),
        drafting,
        doing,
        chunk,
        tuned,
    )
    runner.warmup()
    gc.collect()
    gc.freeze()
    gc.enable()
    log.info("%s in %.1fs", "ready" if saved.restored else "compiled", runner.warmup_seconds)
    log.info("  %s", ", ".join(f"{name} {seconds:.0f}s" for name, seconds in runner.warmup_stages.items()))
    if not saved.restored:
        early = [name for name, jit in saved.jits.items() if jit.early]
        again = [name for name, jit in saved.jits.items() if jit.again]
        if early or again:
            log.info("  %d programs captured by their first call%s", len(early), f"; twice: {again}" if again else "")
        # a program the warm-up never ran is built in the first request that needs it, and is not saved
        idle = [name for name, jit in saved.jits.items() if jit.captured is None]
        if session._ple is not None and "cycle" in idle:
            idle.remove("cycle")  # with an n-gram embedding a cycle is two programs, never the one-program cycle
        if idle:
            log.warning("  not run while warming up (built when first needed, not saved): %s", ", ".join(idle))
    if not saved.restored and saved.path is not None:
        if saved.note:
            log.warning("programs %s: the next start compiles them again", saved.note)
        else:
            log.info(
                "programs saved to %s (%.0f MB, %.1fs): the next start loads them",
                saved.path,
                saved.bytes / 1e6,
                saved.seconds,
            )
    if runner.checkpoints.slots:
        size = session.checkpoint_bytes / 2**20
        log.info("%d state checkpoints of %.0f MiB for prompt reuse", runner.checkpoints.slots, size)

    engine = Engine(runner, max_waiting=args.max_waiting, prefill_slice=chunk * args.prefill_chunks)
    name = args.name or str(runner.kv.get("general.name") or path.stem)
    config = ServerConfig(name, runner.max_context, sampling_defaults(runner.kv), args.api_key, args.queue_timeout)
    app = create_app(EngineClient(engine), tokenizer, template, config)  # type: ignore[arg-type]
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", lifespan="off"))
    http = threading.Thread(target=server.run, name="http", daemon=True)
    http.start()
    most = f"up to {yarn.largest(runner.max_context):g}" if yarn and yarn.mode == "dynamic" else ""
    stretch = (
        f", YaRN {yarn.mode} {most or f'at {yarn.largest(runner.max_context):g}'} over {yarn.native}" if yarn else ""
    )
    log.info("serving %s on http://%s:%d/v1 (context %d%s)", name, args.host, args.port, runner.max_context, stretch)
    signal.signal(signal.SIGTERM, lambda *_: engine.stop())  # what service managers send; Ctrl-C raises below
    try:
        engine.run()  # tinygrad's devices and JIT stay on this thread
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        server.should_exit = True
        http.join(timeout=10)
    return 0
