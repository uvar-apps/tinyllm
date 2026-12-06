"""`tinyllm serve --sessions N` for Qwen3.8-Flash-Next: `tinyllm.server.serve.main` with N sessions taking turns.

A copy of that function's path for Flash-Next (its settings from the architecture's defaults, its MTP file, the
runner, tokenizer, chat template and program directory), but for two changes: once the runner has warmed up, the
sessions are made over its session object (`tinyllm.sessions.flash.build`), and the engine runs a request on each
(`tinyllm.sessions.engine.Engine`), one prefill call per step. `--sessions 1` runs `tinyllm.server.serve.main`'s own
path; this module is reached for more.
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

ARCH = "qwen4exp"  # Qwen3.8-Flash-Next's architecture (Qwen4-35B-A3B's too: `tinyllm.qwen4.handles` tells them apart)


def main(args: argparse.Namespace, path: Path) -> int:
    from tinyllm import qwen4
    from tinyllm.server.serve import (
        ARCH_BEAM,
        ARCH_CHUNK,
        ARCH_COPY,
        ARCH_DRAFTS,
        ARCH_EXTEND,
        DRAFT_TEMPERATURE,
        architecture,
        default_context,
        find_mtp,
        has_mtp,
        sampling_defaults,
    )

    arch = architecture(path)
    if arch != ARCH or qwen4.handles(path):
        raise SystemExit(f"{path.name}: --sessions is for Qwen4-35B-A3B and Qwen3.8-Flash-Next only")
    if args.draft_model:
        raise SystemExit(f"{path.name}: --sessions with --draft-model: the drafter's cache is not a session's yet")
    if args.yarn == "dynamic":
        raise SystemExit(f"{path.name}: --sessions with --yarn dynamic: the factor is not a session's yet")
    chunk = args.chunk or ARCH_CHUNK[arch]
    beam = args.beam if args.beam is not None else ARCH_BEAM[arch]
    if beam and "JITBEAM" not in os.environ:  # read by tinygrad when it compiles the programs
        os.environ["JITBEAM"] = str(beam)
    from tinyllm import device

    device.configure(args.device)
    import uvicorn

    from tinyllm.frontend.template import ChatTemplate
    from tinyllm.runner.upstream import UpstreamRunner
    from tinyllm.server.app import ServerConfig, create_app
    from tinyllm.server.client import EngineClient
    from tinyllm.sessions import flash as s_flash
    from tinyllm.sessions.engine import Engine
    from tinyllm.tg import programs as tl_programs
    from tinyllm.tg import yarn as tl_yarn
    from tinyllm.tg.tokenizer import GGUFTokenizer
    from tinyllm.weights import gguf

    gc.disable()  # until the warm-up is done (as `tinyllm.sessions.serve`)
    start = time.perf_counter()
    mtp = None  # the MTP block's own GGUF, for a model that does not carry it
    if not has_mtp(path) and args.speculative != 0:
        mtp = Path(args.mtp).expanduser() if args.mtp else find_mtp(path)
        if mtp is not None and not has_mtp(mtp, arch):
            raise SystemExit(f"{mtp} has no MTP block for {path.name}")
    mtp_drafts, _ = ARCH_DRAFTS[arch]
    default = mtp_drafts if mtp or has_mtp(path) else 0
    k = args.speculative if args.speculative is not None else default
    copy = args.copy if args.copy is not None else ARCH_COPY[arch]
    extend = args.extend if args.extend is not None else ARCH_EXTEND[arch]
    context = args.ctx or default_context(path)
    try:  # a context past the model's native one only through YaRN (tinyllm.tg.yarn)
        yarn = tl_yarn.check(gguf.read(path, header_only=True).kv, context, args.yarn)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    runner = UpstreamRunner(
        path,
        context,
        chunk=chunk,
        speculative=k,
        drafter=None,
        checkpoints=args.state_checkpoints,
        mtp_path=mtp if k else None,
        copy=copy if k and mtp else 0,
        programs=None if args.program_cache == "0" else args.program_cache or tl_programs.directory(),
        extend=extend if k and mtp else 0,
        yarn=yarn,
    )
    session = runner.session
    if args.extend_gate is not None and hasattr(session, "extend_gate"):
        session.extend_gate = None if args.extend_gate == "off" else float(args.extend_gate)
    if args.spec_trace:
        runner.spec_trace = str(Path(args.spec_trace).expanduser())
    if hasattr(session, "draft_temperature"):
        scale = args.draft_temperature if args.draft_temperature is not None else DRAFT_TEMPERATURE
        session.draft_temperature = None if scale == "off" else float(scale)
    tokenizer = GGUFTokenizer(runner.kv)
    template = None
    if tokenizer.chat_template and not args.no_chat_template:
        template = ChatTemplate(tokenizer.chat_template, tokenizer.bos_token, tokenizer.eos_token)
    kind = f"MTP ({mtp.name})" if mtp else "MTP"
    drafting = f", {runner.speculative} {kind} drafts per step" if runner.speculative else ""
    rows = getattr(session, "draft_head_rows", None) if runner.speculative else None
    drafting += f" from the head's first {rows:,} tokens" if rows else ""
    more = int(getattr(session, "extend", 0)) if runner.speculative else 0
    if more and getattr(session, "extend_gate", None) is not None:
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
        "loaded %s in %.1fs%s; %s (prefill chunks of %d%s)",
        path.name,
        time.perf_counter() - start,
        drafting,
        doing,
        chunk,
        tuned,
    )
    runner.warmup()
    # the sessions before the collection below: what the first session's programs held before they were linked
    # again goes with it, not into the objects `gc.freeze` keeps
    t = time.perf_counter()
    contexts, runners = s_flash.build(runner, args.sessions)
    built = time.perf_counter() - t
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

    pool = contexts.pool
    assert pool is not None
    log.info(
        "%d sessions in %.1fs (%s): %d tensors each, %.1f GiB held and %d regions of %.1f GiB backed as positions "
        "are reached; %d programs copied, sharing arenas of %.1f GiB",
        args.sessions,
        built,
        ", ".join(f"{stage} {seconds:.1f}s" for stage, seconds in contexts.seconds.items()),
        len(contexts.places),
        contexts.bytes(0) / 2**30,
        len(contexts.regions[0]),
        contexts.bytes(0, regions=True) / 2**30,
        len(contexts.programs),
        contexts.arena_bytes / 2**30,
    )
    log.info(
        "the sessions' positions: %.1f GiB, %d positions at %.2f KiB each (the native context is %d), %d at a time",
        pool.budget / 2**30,
        pool.budget // pool.per_position,
        pool.per_position / 1024,
        runner.max_context,
        pool.step,
    )
    engine = Engine(runners, max_waiting=args.max_waiting, call=chunk, pool=pool)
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
