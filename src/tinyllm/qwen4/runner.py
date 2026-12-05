"""Qwen4-35B-A3B's runner: `tinyllm.runner.upstream.UpstreamRunner` over a `Qwen4Session`, with a shorter warm-up.

The runner's methods are `UpstreamRunner`'s, reused as they are, but for two copies:

  __init__  the session is a `tinyllm.qwen4.tg.session.Qwen4Session` (no DFlash2 drafter, no MTP file of its own)
  warmup    programs loaded from disk for the other prefill lengths are linked instead of run (`link`): `first` has
            run their function, and their runs, a prefill call of each length, took 5 of the 9 s a start's warm-up
            took; the program for up to a whole chunk is linked under its session name, "prefill"
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from tinyllm.qwen4.tg.session import Qwen4Session
from tinyllm.runner.checkpoints import CHECKPOINT_EVERY, CHECKPOINTS, Checkpoint, Checkpoints, Ownership
from tinyllm.runner.upstream import DEFAULT_CHUNK, UpstreamRunner
from tinyllm.tg import default_device, set_wait, synchronize


def link(program: Any) -> bool:
    """Link a program loaded from disk (its kernels' addresses and its buffers, tinygrad's `hcq_link`) as its first
    call would, without running it; False when there is nothing to link. The link is keyed as that call keys it for
    inputs that are none of the program's own buffers (`CapturedJit.__call__`), as a session's are; a call with
    others links again."""
    from tinygrad.engine import realize as tg_realize  # after tinyllm.tg, which chooses tinygrad's device

    captured = program.captured
    if captured is None or () in captured._linears:
        return False
    captured._linears[()] = (tg_realize.link_linear(captured._linear), {})
    return True


class Qwen4Runner(UpstreamRunner):
    session: Qwen4Session

    def __init__(
        self,
        model_path: str | Path,
        max_context: int = 32768,
        chunk: int = DEFAULT_CHUNK,
        wait: str = "yield",
        speculative: int = 0,
        checkpoints: int = CHECKPOINTS,
        checkpoint_every: int = CHECKPOINT_EVERY,
        copy: int = 0,
        programs: str | Path | None = None,
        extend: int = 0,
        yarn: Any = None,
    ) -> None:
        # `programs`: a directory the compiled programs are kept in between starts (tinyllm.tg.programs); `extend`:
        # drafts a chain of the MTP block continues by when its drafts are sure (tinyllm.tg.upstream.EXTEND_GATE);
        # `yarn`: a tinyllm.tg.yarn.Scaling for a context past the model's native one
        self.spec_trace: str | None = None  # a file each draft-and-verify cycle appends a JSON line to
        self.session = Qwen4Session(
            model_path,
            max_context,
            rows=1,
            chunk=chunk,
            logits=True,
            speculative=speculative,
            checkpoints=checkpoints,
            copy=copy,
            programs=programs,
            extend=extend,
            yarn=yarn,
        )
        # where a new prompt that departs from the held tokens can resume (0 slots: only exact extensions)
        self.checkpoints = Checkpoints(self.session.checkpoints)
        self.checkpoint_every = checkpoint_every
        self._prompt_end = 0  # the length of the prompt `begin` was given: feeds up to it are prompt, past it decoding
        # drafts per cycle, from the model's MTP block (0 without one)
        self.speculative = self.session.speculative
        # rows of sampler settings a cycle takes, and drafts of a block copied from earlier text (0: none)
        self.speculative_rows = int(getattr(self.session, "speculative_rows", self.speculative + 1))
        self.copy = int(getattr(self.session, "copy", 0)) if self.speculative else 0
        set_wait(wait)  # the HTTP thread must get the interpreter while the GPU works (tinyllm.tg.set_wait)
        self.session.reuse_logits = True  # `feed`'s result is used before the next call
        # sampling inside the decode program needs the AMD top-k kernel and memory the host can map
        self.device_sampling = default_device().startswith("AMD")
        self.chunk = chunk
        self.max_context = self.session.max_context
        self.vocab_size = self.session.vocab_size
        self.kv: dict[str, Any] = self.session.kv  # the GGUF metadata, for the tokenizer and the chat template
        self.tokens: list[int] = []  # what the model state holds, in order
        self.reused = 0  # tokens of the prompt `begin` was given whose state is reused (the rest is run)
        self._prompt: list[int] | None = None  # that prompt
        self._fed = 0  # how many of its tokens `feed` has been handed
        self._jumps: list[tuple[int, Checkpoint]] = []  # (at, checkpoint): once `at` tokens are held, load it
        self._owned = Ownership()  # which sequence the caches of each position were computed from
        self._live: list[list[int]] = []  # [first, end) ranges of positions written with `tokens` since then
        self._epoch = 0  # counts requests, for the checkpoints' eviction order
        self._last_checkpoint = 0  # the newest checkpoint of the held sequence (0: none)
        # one past the last position written with entries of no sequence since the held one's were last recorded:
        # the padding rows of a padded prefill call, the rejected rows of a speculative verify
        self._written_end = 0
        self.warmup_seconds = 0.0
        self.warmup_stages: dict[str, float] = {}  # seconds `warmup` spent by program

    def warmup(self) -> None:
        """Compile the prefill programs (the full chunk's, those of the shorter fixed lengths and those for partial
        chunks), both decode programs (logits out, and sampled on the GPU) and, with speculative decoding, the
        cycle's and the restore programs (each runs at least twice, the second run captures it), then forget the
        state. Programs loaded from disk (`session.programs`) run once, but for the other prefill lengths' (linked,
        `others`); those built here are saved there."""
        start = time.perf_counter()
        programs = self.session.programs
        spent: dict[str, float] = {}  # seconds by stage, over both passes: which programs a start pays for

        def free_buffers() -> None:
            """Return the buffers tinygrad keeps for reuse after they are freed: its cache is emptied only when an
            allocation fails, which on an APU (memory shared with the host) comes after the kernel's OOM killer.
            The first prefill pass leaves 5.4 GiB there (Qwen3.8-Flash-Next) that no later stage reuses."""
            from tinygrad import Device

            Device[default_device()].allocator.free_cache()

        def stage(name: str, run: Any, *args: Any) -> None:
            t = time.perf_counter()
            run(*args)
            synchronize()
            spent[name] = spent.get(name, 0.0) + time.perf_counter() - t
            free_buffers()

        sampler = [1.0, 20, 0.95, 0.0, 0.5]
        rows, block = [sampler] * self.speculative_rows, [0] * self.copy

        def cycles(copy: list[int] | None = None, verify: int | None = None) -> None:
            for _ in range(3):
                self.feed_speculative(0, rows, copy, verify)

        # with chains continued past K drafts every size is forced: the warm-up's drafts may all look sure (then
        # the K-draft verify would first run, and be built, in a request) or none
        counts = tuple(getattr(self.session, "verify_counts", ()))

        def first() -> None:
            """The programs that are the first of their function."""
            self.begin([0])
            stage(f"prefill {self.chunk} and the smallest partial", self.feed, [0] * (self.chunk + 3))
            stage("decode", lambda: (self.feed([0]), self.feed([0])))
            if self.device_sampling:
                stage("decode", lambda: (self.feed_sampled(0, sampler), self.feed_sampled(0, sampler)))
            if self.speculative:  # draft-and-verify cycles, and the restore program for each rejected row
                stage("draft and verify", cycles, None, min(counts) if len(counts) > 1 else None)
                if len(counts) > 1:  # the continuation and its verify
                    stage("longer chains", cycles, None, max(counts))
                if self.copy:  # the verify of a copied block
                    stage("copied block", cycles, block)
                for n in range(self.speculative_rows - 1):
                    self.session._restore_row = n
                    stage("restores", self.session._settle)

        def others() -> None:
            """The prefill programs of the other lengths. Their function has been through a program by now, so one
            call captures each (tinyllm.tg.programs.Program); run in `first`'s pass they would each be built in two.
            Those loaded from disk are linked instead of run (`link`): `first` has run their function, and
            their runs, a prefill call of each length, took 5 of the 9 s a start's warm-up took (Qwen4-35B-A3B)."""
            self.begin([0])

            def call(name: str, n: int, program: str | None = None) -> None:
                program = program or name
                jit, linked = programs.jits.get(program), "the other lengths, linked"
                if programs.restored and program in programs.loaded and jit is not None:
                    t = time.perf_counter()
                    link(jit)
                    spent[linked] = spent.get(linked, 0.0) + time.perf_counter() - t
                else:
                    stage(name, self.feed, [0] * n)

            sizes = self.session.partial_sizes  # one token more than each takes runs the next program up
            for size, above in zip(sizes, [*sizes[1:], self.chunk], strict=False):  # none: nothing to run
                if len(self.tokens) + size + 8 + self.speculative_rows < self.max_context:
                    # the program for up to a whole chunk is the session's "prefill" (`UpstreamSession`)
                    call(f"prefill up to {above}", size + 1, "prefill" if above == self.chunk else None)
            for size in self.session.static_sizes:  # the fixed-length programs of calls on the checkpoint grid
                if len(self.tokens) + size + 8 + self.speculative_rows < self.max_context:
                    call(f"prefill {size}", size)

        def until_captured(group: Any) -> None:
            for again in range(2):  # a second pass captures what the first only ran; none when all were loaded
                if again and not programs.pending():
                    break
                group()

        until_captured(first)
        if self.checkpoints.slots:  # the second call captures each program, the third replays it with another slot
            other = min(1, self.checkpoints.slots - 1)
            for slot in (0, other, 0):
                self.session.save_state(slot)
            for slot in (0, other, 0):
                self.session.load_state(slot, self.session.pos)
            if self.session.pads:  # the copy of the state a padded prefill call keeps
                for slot in (0, other, 0):
                    self.session.save_mid_state(slot)
        if self.session.partial_sizes or self.session.static_sizes:
            until_captured(others)
        self.warmup_stages = spent
        self.forget()
        self.session.trace.clear()
        programs.save()
        self.warmup_seconds = time.perf_counter() - start
