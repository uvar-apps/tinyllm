# Rules for coding agents

ugollm serves Qwen3.8-Flash-Next and Qwen4-35B-A3B on tinygrad, tuned for one machine: AMD Strix Halo (`gfx1151`,
128 GB of memory shared by CPU and GPU). Read [HANDOFF.md](HANDOFF.md) before your first task: it covers the
project's state, setting up a machine, how to validate a change, and the open items. These rules are binding. Each
one exists because breaking it cost hours, ruined measurements or broke the maintainer's machine.

1. **One job at a time, GPU or CPU alike.** CPU and GPU share one memory pool and its bandwidth. A "CPU-only" test
   run slows a GPU job, competes with a 60–90 GB model for memory, and makes timings meaningless.
   - Run every test, check, build, benchmark, download and server through `tools/guard.sh LOG -- command`.
   - The one exception is a client of a guarded server, such as a benchmark against it: the server holds the lock,
     so its client runs outside the guard, and nothing else runs meanwhile.
   - While a job runs, only read, edit and think.
   - Never run jobs in parallel sessions, subagents or background shells.
2. **The GPU:** always `DEV=KFD+AMD`, never tinygrad's userspace PCI driver. The integrated GPU drives the display,
   and that driver would unbind it.
   - Don't change GPU clocks or power profiles without asking first. A thread trace (`SQTT=1`) sets one by itself.
   - Guard every first start of a model configuration with a memory floor (`FLOOR_GIB`). Out of memory, the kernel
     kills the desktop session before the server.
3. **Never change code that a working model runs** when adding a model or a feature, even for an output-neutral
   speedup, unless the maintainer approves that change on its own.
   - Reuse code, but copy what must differ into new files behind a switch, with one dispatch in `server/serve.py`.
     `src/ugollm/qwen4` and the `sessions/flash_*` files show the pattern.
   - Before editing a shared file, list which models execute it.
   - Prove a change leaves each existing model's path untouched: identical request lines on an agent replay against
     main (HANDOFF.md, section 3.3), plus the golden records.
   - Don't touch `runner/checkpoints.py` until the maintainer brings it up: its eviction fix was postponed.
4. **Mind the program cache key** (HANDOFF.md, section 4.2):
   - Any edit under `src/ugollm/tg` or `src/ugollm/qwen4`, even a comment, rebuilds saved programs at the next start,
     at 13 to 21 minutes each. Finish such edits before a build-then-load measurement, never make them while a server
     is running, and say when the maintainer's next start will be slow.
   - Never use an environment variable starting `UGOLLM_`, `BEAM`, `JITBEAM`, `AMD`, `HCQ` or `KFD` as an experiment
     switch: every run would rebuild.
   - Every server you start for a test gets a scratch program directory, through `--program-cache DIR` or
     `UGOLLM_PROGRAM_CACHE` (with the variable, Qwen4 uses that directory plus `-qwen4`).
5. **Hands off the maintainer's services.**
   - Never send requests to a server the maintainer is testing; read its log instead.
   - Never edit, restart or disable their service units (llama-swap, for instance), their saved program sets or
     their shared caches unasked.
   - Look before deleting or overwriting anything.
6. **Validate locally; there is no CI.** Lint, types and the CPU suite run before every commit. The GPU suite and
   the replay proof run when the change touches what they cover.
   - Commit each validated change locally, one change per commit. Keep an unvalidated or suspect change in its own
     commit.
   - Merge into main, push, tag or publish only when the maintainer says so.
   - Before any tag or push, the README must cover every model or feature the commits add.
   - The version equals the release tag: `tests/test_version.py`.
   - Never commit secrets; read the diff first.
7. **Report what was measured, honestly.**
   - Speed is decided by whole-server wall clock on the maintainer's workload: a coding agent in Python and Rust
     (`tools/agent_bench.py`, `tools/concurrent_bench.py`). Profiles and isolated kernel checks only shortlist.
   - Give per-request medians beside any token-weighted total, with dates and sources.
   - Say what is inferred rather than measured.
   - Check every timed run's output: finite logits, a sane top token.
   - Report failures and skipped steps as such.
8. **Scope:** Qwen3.8-Flash-Next (`UD-IQ4_XS`, `UD-Q4_K_XL`) and Qwen4-35B-A3B (`UD-Q4_K_XL`, `UD-Q8_K_XL`).
   - All four files must keep working, and a serving change is done only when each has passed its checks.
   - Qwen3.8-27B is out of scope: no work on it, no proofs for it, and no deleting it.
   - No artificial limits: size buffers by the work, not the configured context, and serve models at their native
     context. A size-dependent fallback is a defect to remove, not a reason to propose a smaller setting.
9. **Ask, one decision at a time,** in the conversation with the maintainer. Ask before anything outside the agreed
   task, anything hard to undo, and before re-opening a decision HANDOFF.md section 7 records.
10. **No silent stalls.** Never gate progress on a shell condition you have not run once on its own: a `grep -c` or a
    `pgrep -f` that matches its own command never becomes true. Give long jobs a time limit and read their output
    early.

Validate:

```bash
tools/guard.sh out/cpu.log -- bash -c "uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest"
```

GPU suite in four parts, about 2 h 20 min: HANDOFF.md, section 3.2.
