"""`tinyllm serve --sessions N --batch-verify` for Qwen4-35B-A3B: `tinyllm.sessions.serve.main` (N sessions) with
batched draft-and-verify cycles (docs/07, step C4).

A copy of `tinyllm.sessions.qwen4_batch_serve.main` (C3), with C4's programs and engine in place of C3's: once the
sessions are made, the draft and verify programs are loaded from disk or built on them
(`tinyllm.sessions.qwen4_verify_step.VerifyBatch`, a directory "verify" in Qwen4's program directory), and what they
take of the machine's memory is taken from the sessions' positions; the engine runs batched cycles when enough
requests decode at once (`tinyllm.sessions.qwen4_verify_engine.VerifyEngine`); and YaRN is refused (the batched
programs read the rotation table as the model holds it).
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

from tinyllm.qwen4.serve import BEAM, CHUNK, COPY, DRAFTS, EXTEND, program_directory

log = logging.getLogger("tinyllm.serve")


def main(args: argparse.Namespace, path: Path) -> int:
    from tinyllm.server.serve import DRAFT_TEMPERATURE, sampling_defaults

    if args.draft_model:
        raise SystemExit(f"{path.name}: Qwen4-35B-A3B drafts with its own MTP block, not a DFlash2 drafter")
    if args.mtp:
        raise SystemExit(f"{path.name}: Qwen4-35B-A3B's MTP block is in its own file")
    if args.yarn:
        raise SystemExit("--batch-verify: not with --yarn (the batched programs read the model's own rotation table)")
    chunk = args.chunk or CHUNK
    beam = args.beam if args.beam is not None else BEAM
    if beam and "JITBEAM" not in os.environ:  # read by tinygrad when it compiles the programs
        os.environ["JITBEAM"] = str(beam)
    from tinyllm import device

    device.configure(args.device)
    import uvicorn

    from tinyllm.qwen4.runner import Qwen4Runner
    from tinyllm.qwen4.tg.tokenizer import Qwen4Template, Qwen4Tokenizer
    from tinyllm.server.app import ServerConfig, create_app
    from tinyllm.server.client import EngineClient
    from tinyllm.sessions import qwen4 as s_qwen4
    from tinyllm.sessions.qwen4_verify_engine import VerifyEngine
    from tinyllm.sessions.qwen4_verify_step import FIRST, VerifyBatch

    if args.sessions < FIRST:
        raise SystemExit(f"--batch-verify: batched cycles start at {FIRST} requests; give --sessions {FIRST} or more")
    from tinyllm.tg import yarn as tl_yarn
    from tinyllm.weights import gguf

    gc.disable()  # until the warm-up is done (module docstring)
    start = time.perf_counter()
    kv = gguf.read(path, header_only=True).kv
    arch = str(kv.get("general.architecture", ""))
    k = args.speculative if args.speculative is not None else DRAFTS
    if not k:
        raise SystemExit("--batch-verify: batched cycles draft with the MTP block; not with --speculative 0")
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
    # the sessions before the collection below: what the first session's programs held before they were linked
    # again goes with it, not into the objects `gc.freeze` keeps
    t = time.perf_counter()
    contexts, runners = s_qwen4.build(runner, args.sessions)
    built = time.perf_counter() - t
    # the batched programs: loaded, or built on the sessions while they hold nothing; what they take of the memory
    # is taken from the sessions' positions (not what building them backed of the sessions' positions, which the
    # pool counts)
    from tinygrad import Device

    from tinyllm.tg import default_device, synchronize

    allocator = Device[default_device()].allocator
    synchronize()
    gc.collect()
    allocator.free_cache()
    pool = contexts.pool
    assert pool is not None
    free, backed, t = s_qwen4.available(), pool.used(), time.perf_counter()
    base = None if args.program_cache == "0" else args.program_cache or program_directory()
    batch = VerifyBatch(runner, contexts, runners, None if base is None else Path(base).expanduser() / "verify")
    made = batch.capture()
    stored = batch.programs.save() if made else False
    batch_seconds = time.perf_counter() - t
    synchronize()
    gc.collect()
    allocator.free_cache()
    taken = max(0, free - s_qwen4.available() - (pool.used() - backed))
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

    pool.budget = max(0, pool.budget - taken)
    note = batch.programs.note
    how = (
        f"loaded from {batch.programs.path}"
        if batch.programs.restored
        else f"built{f', saved to {batch.programs.path}' if stored else ''}{f' ({note})' if note else ''}"
    )
    log.info(
        "batched draft-and-verify cycles from %d requests at once: programs of %s sessions (drafts a session), %s in "
        "%.1fs, %.1f GiB",
        batch.first,
        ", ".join(f"{b} ({batch.K[b]})" for b in batch.counts) or "none",
        how,
        batch_seconds,
        taken / 2**30,
    )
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
    engine = VerifyEngine(runners, batch, max_waiting=args.max_waiting, call=chunk, pool=pool)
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
