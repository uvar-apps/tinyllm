# Handoff

For a coding agent, or a person, taking over ugollm, possibly on another machine. Read it whole once, in this order:

1. this file: where the project stands, setting up a machine, how to validate a change, open items;
2. [AGENTS.md](AGENTS.md): the working rules. They are binding, and each one exists because breaking it cost hours
   or broke the maintainer's machine;
3. [README.md](README.md): what ugollm does, its flags and its measured numbers;
4. the design notes in `docs/`, as a task needs them (section 9 says which are current).

Written on 2026-12-10, at version 2.1. The paths, flags, variables, commands and tests named here were checked
against the tree at that date. The lessons in sections 5 to 7 come from the project's history and are not all
written up in `docs/`. Numbers carry their date and source: re-measure before relying on one.

## 1. Where the project stands

ugollm is an OpenAI-compatible server for quantized GGUF models, built on tinygrad (pinned to one commit) and tuned
for one machine: AMD Strix Halo (Ryzen AI Max+ 395, Radeon 8060S, `gfx1151`, 128 GB unified memory) under Linux.

**In scope:** two models, four files.

| Model | Files | Native context | Drafting |
|---|---|---|---|
| Qwen3.8-Flash-Next (`qwen4exp`) | `UD-IQ4_XS`, `UD-Q4_K_XL` | 262,144 | MTP block from a separate GGUF, 4 drafts, copied blocks, chains continued to 7 |
| Qwen4-35B-A3B (`qwen4exp`, half the width) | `UD-Q4_K_XL`, `UD-Q8_K_XL` | 1,048,576 | MTP block inside the file, 2 drafts, copied blocks, chains continued |

All four files must keep working; a change that serves a model is not done until each of that model's files has
started and passed its checks. Qwen3.8-27B (and its DFlash2 drafter) still serves, but is out of scope:
Qwen4-35B-A3B superseded it. Do no work on it and don't spend time proving it unchanged, but don't delete its code,
records or baselines. Other quantizations (Q4_K_M, Q6_K, BF16 and so on) keep their kernels but get no new work.

**Built:**
- **Phase 1:** the single-stream server: chat and completions APIs, streaming, reasoning, tool calls, stop strings,
  seeds, logprobs, `/metrics`.
- **Phase 2, concurrent requests:** steps C0 to C7 of `docs/07-concurrent-requests.md`, on all four files.
  - `--sessions N`: requests take turns, one conversation's state per session.
  - `--batch`: Qwen4 only, batched decoding.
  - `--batch-verify`: both models, batched draft and verify.
  - C6 (prompts beside decoders) was tried and shelved.
- **Phase 3, speculative decoding:**
  - the MTP blocks;
  - copied blocks (`--copy`), and chains continued when sure (`--extend`);
  - speculative sampling for sampled requests;
  - the DFlash2 drafter for Flash-Next (`--draft-model`), slower than MTP here.
- **Long context:**
  - Flash-Next's sparse attention (`qsa` kernels);
  - YaRN past 262,144 (`--yarn dynamic|fixed`);
  - Qwen4 at 1M positions.
- **Start-up:** compiled programs are saved after the first start and loaded at later ones (`ugollm.tg.programs`).
- **Qwen4-35B-A3B:** on code of its own (`src/ugollm/qwen4`), so that nothing Flash-Next runs changed for it.
- **Reliability:**
  - a clean exit when a service manager stops the whole process group (`ugollm.server.shutdown`);
  - a retry of KFD ioctls that fail with EAGAIN (`ugollm.kfd_retry`).
- **The website:** `site/`, live at <https://uvar-apps.github.io/ugollm/>.

**Not built:** phase 5's platform features in `docs/03-implementation-plan.md`:
- structured output;
- `/v1/responses`, `n > 1`;
- vision input;
- several models in one process.

The phase 2 plan items 2a to 2c there were replaced by docs/07's route and are history.

**Releases:** the version equals the release tag. `phase-2.1` is version 2.1: the rename from tinyllm, the MIT
license, the README's numbers for all four files, the website and the clean stops. `phase-2` is concurrent requests.
`phase-4i` is Qwen4. This handoff (this file, AGENTS.md, CLAUDE.md, `tools/guard.sh`, `tools/compare_lines.py`)
came after `phase-2.1`. ugollm is not on PyPI: see section 7.

**Speed:** the README's tables are current (2026-12-10). Single stream on an agent replay: Qwen4 `UD-Q4_K_XL` 80.1
tok/s decode, 2,135 tok/s prefill; Flash-Next about 57 tok/s on both files. With 8 requests at once, Qwen4
`UD-Q4_K_XL` decodes 170 tok/s in total.

**Against Gufo** (github.com/gufo-org/gufo), a native engine for Strix Halo and the speed reference. Per-request
medians, from the docs named:
- **Qwen4 `UD-Q4_K_XL`, one request:** 83.0 tok/s decode on the agent replay at the first port (docs/05 section 11;
  80.1 in the README's 2026-12-10 run), against 82.1 that Gufo 0.40.0 publishes with MTP, from its own benchmark,
  not the same replay.
- **Qwen4, several agent users:** behind on the total and on later turns' first token (66.1/82.8/88.2 tok/s at
  2/4/8 users against Gufo's 83.0/98.7/122.1, docs/07 section 17). Prompts are the gap.
- **Flash-Next decode:** behind Gufo 0.38.1 on a replayed pi agent session, 58.8 against 61.2 tok/s per-request
  median (seed 1000, 2026-12-01; docs/04 section 15).
- **Flash-Next prefill:** about 16% behind on code: a 2,048-row call at 16k takes about 1,544 ms against Gufo's
  estimated 1,300 (docs/04 section 15, 2026-12-02).
- **Flash-Next first token:** on the same replay, median 0.83 s against 0.63 s (docs/04 section 15).

## 2. Setting up a machine

### 2.1 Hardware and system

Only one machine was ever validated: Strix Halo `gfx1151` with 128 GB, kernel 7.2 (CachyOS), Python 3.13 in the
venv.
- **Other machines:**
  - Another Strix Halo with 128 GB should behave the same.
  - Less memory will not hold the larger files: Flash-Next `UD-Q4_K_XL` with `--batch-verify` already runs close to
    the limit at 128 GB.
  - Other AMD GPUs (`gfx9`, `gfx11`, `gfx12`) are accepted by the device check but untested; expect kernel and
    golden-record failures.
  - CPU and NVIDIA paths are test scaffolding only.
- **GPU memory the kernel allows:** the GPU must be allowed to map most of RAM. This machine boots with
  `ttm.pages_limit=31719424 ttm.page_pool_size=31719424 amdttm.pages_limit=31719424
  amdttm.page_pool_size=31719424 amd_iommu=off iommu=off`: 4 KiB pages, about 121 GiB of GTT. Its modprobe config
  also sets `options amdgpu gttsize=124928`. Without such settings, large models fail to allocate.
- **Driver:** the `amdgpu` kernel driver with `/dev/kfd`, readable and writable by the user (here `crw-rw-rw-
  root:render`). ugollm always uses the kernel-driver interface (`DEV=KFD+AMD`), never tinygrad's userspace PCI
  driver: on an iGPU that drives the display, that driver would unbind the GPU and take the desktop down.
- **Software:**
  - ROCm's `libamd_comgr` (tinygrad's AMD compiler; here from `/opt/rocm`);
  - `clang` (tinygrad's CPU backend, used by the CPU tests);
  - [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer;
  - git, curl;
  - for the optional reference llama.cpp: cmake and a C++ compiler.
- **Disk:** about 290 GiB for the four model files plus the MTP GGUF, more if you keep the 27B.

### 2.2 Install

```bash
git clone https://github.com/uvar-apps/ugollm && cd ugollm && uv sync
```

`uv sync` installs tinygrad at the pinned commit (`pyproject.toml` `[tool.uv.sources]`, `ugollm.pin.TINYGRAD_REV`)
and the dev tools: pytest, ruff, mypy, the OpenAI SDK. `uv run ugollm device` shows the device chosen.

### 2.3 Model files

Models are looked up under `~/.cache/models` (or `UGOLLM_MODEL_DIR`). A bare file name is found anywhere below it,
so keep names unique. Pass the first shard of a multi-part file. The layout used so far:

| Local directory under `~/.cache/models` | Files | From (Hugging Face) | Size |
|---|---|---|---|
| `Qwen3.8-Flash-Next/UD-IQ4_XS/` | `Qwen3.8-Flash-Next-UD-IQ4_XS-0000{1..4}-of-00004.gguf` | `unsloth/Qwen3.8-Flash-Next-GGUF`, folder `UD-IQ4_XS` | 88 GiB |
| `Qwen3.8-Flash-Next/UD-Q4_K_XL/` | `Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1..4}-of-00004.gguf` | same repository, folder `UD-Q4_K_XL` | 104 GiB |
| `Qwen3.8-Flash-Next/MTP/` | `mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf` | same repository, folder `MTP` | 2.6 GiB |
| `Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/` | `Qwen4-35B-A3B-UD-Q4_K_XL-0000{1,2}-of-00002.gguf` | `unsloth/Qwen4-35B-A3B-GGUF`, folder `UD-Q4_K_XL` | 34 GiB |
| `Qwen4-35B-A3B-GGUF/UD-Q8_K_XL/` | `Qwen4-35B-A3B-UD-Q8_K_XL-0000{1,2}-of-00002.gguf` | same repository, folder `UD-Q8_K_XL` | 59 GiB |
| `Qwen3.5-0.8B-GGUF/` | the development model, Q8_0 and UD-Q4_K_XL | `tools/fetch_dev_models.sh` | 1.4 GB |

`ugollm serve` finds Flash-Next's MTP file next to the model, in the directory above it, or in an `MTP` directory
of either (`--mtp` names one). Qwen4's MTP block is inside its main file. The DFlash2 drafter for Flash-Next
(`incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`) is optional and slower than MTP.

One way to download, with Hugging Face's own command-line tool: one `--include` per pattern, and `--dry-run` lists
the files first. On 2026-12-10 these came to 207.8 GB and 98.5 GB.

```bash
uvx --from huggingface_hub hf download unsloth/Qwen3.8-Flash-Next-GGUF --include "UD-Q4_K_XL/*" --include "UD-IQ4_XS/*" --include "MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf" --local-dir ~/.cache/models/Qwen3.8-Flash-Next
```

```bash
uvx --from huggingface_hub hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-Q4_K_XL/*" --include "UD-Q8_K_XL/*" --local-dir ~/.cache/models/Qwen4-35B-A3B-GGUF
```

Check each shard's sha256 against the repository's file list: an interrupted download once left stale
`.incomplete` files in the `UD-Q8_K_XL` folder. The files can change upstream. The current four-shard `UD-IQ4_XS`
has Q2_0 tensors, which need llama.cpp b12675 or newer for the reference.

### 2.4 Reference llama.cpp (optional)

The correctness oracle, run on the CPU; it is never a speed reference. Two builds:

```bash
tools/build_ref_llamacpp.sh
```

```bash
UGOLLM_REF_DIR=.ref/v1.1.1 LLAMACPP_TAG=v1.1.1 tools/build_ref_llamacpp.sh
```

- The first builds b12675 into `.ref/llama.cpp`, for the development model and Flash-Next.
- The second is for Qwen4, whose `qwen4` pre-tokenizer b12675 refuses.
- Don't run a reference while timing the GPU: the CPU and GPU share memory bandwidth.

### 2.5 First checks, in order, one at a time

Run every job through `tools/guard.sh` (AGENTS.md, rule 1). The guard:
- runs one job at a time, by a machine-wide lock;
- refuses while anything holds `/dev/kfd` or a container runs (`GUARD_IGNORE_CONTAINERS=1` where containers never
  use the GPU);
- kills the job's process group when free memory falls under `FLOOR_GIB`;
- prints the job's pid, for `kill -TERM` to stop a server.

A server holds the guard's lock for its whole run, so a client of it, such as a benchmark, runs outside the guard
while nothing else runs.

```bash
tools/guard.sh out/cpu.log -- bash -c "uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest"
```

Then the GPU suite (section 3.2). Then one server start per model file (2.6).

### 2.6 First server starts

The first start of each configuration compiles and tunes its programs, then saves them:
- times with the README's quickstart flags: about 25 to 30 minutes for Qwen4, 25 to 45 for Flash-Next;
- later starts load the saved programs in 1 to 4 minutes, most of it reading the model file;
- tinygrad's kernel-search results go to `~/.cache/tinygrad/cache.db`, so a new machine also searches again.

Guard every first start: building programs takes several GiB more than serving. One unguarded first start of
Flash-Next `UD-IQ4_XS` ran the machine out of memory, and the kernel killed the desktop session before the server.
Watch these:
- **Flash-Next `UD-Q4_K_XL` with `--batch-verify`:**
  - start it once without `--sessions` and `--batch-verify`, so the base set builds alone;
  - then start it with `--sessions 4 --batch-verify`. 8 sessions don't fit;
  - its build has gone down to 8.4 GiB free, so pass `FLOOR_GIB=5` to the guard.
- **Qwen4 `UD-Q8_K_XL`:** about 93 GiB in use at its full context.
- **llama-swap:** its default health-check timeout (120 s) is shorter than a first start. Build the programs by hand
  first, and use `healthCheckTimeout: 600` (example in `site/guide.html`).

For any server started for a test, set `UGOLLM_PROGRAM_CACHE` to a scratch directory. A program directory keeps only
the 4 most recently used sets (`KEPT` in `ugollm.tg.programs`) and silently deletes the rest, so a test server can
push out the sets the maintainer's own servers load.

### 2.7 What does not carry over from the old machine

- **Saved program sets:** `~/.cache/ugollm/programs`, `programs-qwen4`, and the batched sets in their `verify/`
  folders.
- **The BEAM cache:** `~/.cache/tinygrad/cache.db`.
- **The reference builds:** in `.ref/`.
- **The local Gufo build.**
- **The maintainer's llama-swap configuration.**
- **Any scratch scripts:** the replay and GPU-suite scripts of earlier sessions are rewritten in section 3 and in
  `tools/`.

## 3. Validating a change

### 3.1 CPU suite

`uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest`, through the guard. It covers:
- unit tests;
- the development model through tinygrad's engine and against llama.cpp, when those are present;
- the server through the OpenAI SDK with a scripted model;
- the website (`tests/test_site.py`) and the version (`tests/test_version.py`).

Nothing runs on GitHub: everything is validated locally before a push.

### 3.2 GPU suite

`pytest -m gpu` re-checks the stored GPU records, checks the kernels, and serves the development model through the
SDK. The whole suite took about 2 h 20 min. If your tool limits a command to an hour, run it in four parts, one after
another, each through the guard. Pass `-o addopts=` with `-m gpu -v -rfE`: the project's `-q` hides test names.

| Part | Command | Time |
|---|---|---|
| 1 | `uv run pytest -o addopts= -m gpu -v -rfE tests/test_kernels.py --deselect tests/test_kernels.py::test_flash_next_resumes_from_a_checkpoint_taken_inside_a_padded_call` | about 1 h |
| 2 | `uv run pytest -o addopts= -m gpu -v -rfE tests/test_kernels.py::test_flash_next_resumes_from_a_checkpoint_taken_inside_a_padded_call` | about 15 min |
| 3 | `uv run pytest -o addopts= -m gpu -v -rfE tests/test_model.py tests/test_programs.py tests/test_serve_gpu.py -k "not qwen3.8-27b"` | about 40 min |
| 4 | `uv run pytest -o addopts= -m gpu -v -rfE tests/test_qwen4_gpu.py` | about 26 min |

- **The 27B's records:** `tests/test_model.py::test_amd_golden` runs every `tests/golden/*.amd.json`, the 27B's
  included, and fails, not skips, when a model file is missing. `-k "not qwen3.8-27b"` leaves them out.
- **Missing Flash-Next or Qwen4 files:** their records fail the same way. `tests/test_qwen4_gpu.py` has no skips,
  and its route test and records need both Qwen4 files. Only the Flash-Next tests in `tests/test_kernels.py` skip.
  Download the four files before the suite.
- **The records are per device:** captured on this `gfx1151` and checked to 0.02 in the logits.
- **When records move:** on another GPU, or after a kernel change that sums in another order (prefill kernels taking
  32-row calls, which the records use), all of a model's records can move at once without a wrong token. Then:
  1. capture each again with its own prompts and settings (`ugollm.oracle.capture`, as `_check` in
     `src/ugollm/oracle/commands.py` does);
  2. run `ugollm oracle reference` on both the stored and the new record;
  3. replace the stored record only if agreement with llama.cpp is unchanged, and put the before-and-after table
     in the docs.
- **Qwen4's records:** checked with `python -m ugollm.qwen4.oracle check`, not `ugollm oracle check`.

### 3.3 Proving a change leaves a model's path untouched

Required whenever shared code changes (AGENTS.md, rule 3). The proof:
1. Serve the model from main's tree and from the change's tree, one after the other, with the same flags and the
   same scratch program directory.
2. Replay the same greedy agent session against each (`tools/agent_bench.py`: 8 steps, prompts of 4k to 23k
   tokens).
3. Require the request lines in the two server logs to be identical.

Both servers use one scratch program directory, passed with `--program-cache`, holding a copy of main's saved sets.
Copy the whole directory: `programs-qwen4` for Qwen4, `programs` for the other models. The batched sets in its
`verify/` folder come along.

```bash
cp -r ~/.cache/ugollm/programs-qwen4 $SCRATCH/programs
```

Use `--program-cache`, not `UGOLLM_PROGRAM_CACHE`: with the variable, Qwen4 looks in the variable's directory plus
`-qwen4` and would not find the copy. If main's saved set is missing, main's server builds it there first.

Check the change out in a second worktree, and run it with main's venv and the worktree's sources first on the
path. Here `$MAIN` is main's checkout, `$CHANGE` the worktree and `$SCRATCH` a scratch directory:

```bash
cd $CHANGE && PYTHONPATH=$CHANGE/src DEV=KFD+AMD $MAIN/tools/guard.sh $SCRATCH/serve-change.log -- $MAIN/.venv/bin/python -m ugollm.cli serve Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --sessions 8 --batch-verify --port 8011 --program-cache $SCRATCH/programs
```

The guard's second line gives the server's pid. Once `/health` answers, from another shell (outside the guard):

```bash
$MAIN/.venv/bin/python $MAIN/tools/agent_bench.py --base-url http://127.0.0.1:8011/v1 --json $SCRATCH/bench-change.json
```

Stop the server with `kill -TERM PID` (it exits in under a second) and keep its request lines. Then do the same for
main (from `$MAIN`, without `PYTHONPATH`) and compare:

```bash
grep " chatcmpl-" $SCRATCH/serve-change.log > $SCRATCH/change.lines
```

```bash
$MAIN/.venv/bin/python $MAIN/tools/compare_lines.py $SCRATCH/main.lines $SCRATCH/change.lines
```

This procedure was run as written on 2026-12-10, main against a worktree of the same commit, on Qwen4
`UD-Q4_K_XL`. Both servers loaded the copied sets and were ready about a minute after launch, and the 8 request lines
were identical.

- **Who runs what:** the guard's lock is held for the server's whole run. Run the bench from a shell that is not
  under the guard, and run nothing else meanwhile.
- **How to read the result:**
  - Identical lines (prompt, cached, out, copied, cycles, accepted, drafted for every request) mean the path is
    unchanged.
  - Rates vary between starts and prove nothing.
  - A replay of the same code can, rarely, differ between server starts (about 3 in 45 replays, cause unknown). If
    the lines differ, replay main twice before blaming the change.
- **Also check:** both logs must say `programs loaded from` the scratch directory. A change whose server builds its
  programs instead has touched keyed sources (section 4.2). Read the log's `not loaded:` note to tell which.

### 3.4 Speed claims

Decide by whole-server wall clock on the maintainer's workload, an agent writing Python and Rust:
- `tools/agent_bench.py`: one conversation;
- `tools/concurrent_bench.py`: N agent users, with a chat client's side requests;
- `tools/batch_bench.py`: N requests decoding at once;
- `tools/pi_replay.py`: a recorded pi coding-agent session.

Report per-request medians next to any token-weighted total, and never call two servers level on the total alone.
Section 5 lists the traps.

## 4. Code map

### 4.1 Where things are

- `src/ugollm/cli.py`: the `ugollm` command (`serve`, `bench`, `inspect`, `oracle`, `device`).
- `server/`:
  - `serve.py`: the arguments and the dispatch for every model and switch;
  - `shutdown.py`: the exit path;
  - the FastAPI app.
- `frontend/`: chat templates, tool-call parsing.
- `engine/core.py`: the one-request engine loop and its request log line.
- `runner/`: the single-session runner and its recurrent-state checkpoints (`checkpoints.py`).
- `tg/`: the single-stream code that touches tinygrad, for Flash-Next and the 27B.
  - `upstream.py`: the session;
  - `mtp.py`, `ngram.py`, `programs.py`;
  - `kernels/`: ugollm's own GPU kernels.
- `qwen4/`: Qwen4-35B-A3B's own runner, serve, oracle, chat encoder and kernel copies (`qwen4/tg/kernels`).
  - `server/serve.py` hands a Qwen4 file to it, and it never changes what other models run.
  - docs/06 gives the layout and the proof.
- `sessions/`: concurrent requests. `engine.py`, `regions.py`, `serve.py` and `qwen4*.py` serve Qwen4; `flash*.py`
  are Flash-Next's copies.
  - Flash-Next's code imports the shared files as they are and copies what must differ. No `flash_*` file imports a
    `qwen4_*` one.
  - Each switch (`--sessions`, `--batch`, `--batch-verify`) adds new files plus one dispatch in `server/serve.py`.
- `kfd_retry.py`: retries KFD ioctls on EAGAIN, installed outside `tg/` so that it moves no program key.
- `oracle/`: reference records and the llama.cpp comparison.
- `bench/`: the benchmark harness. `weights/`: GGUF lookup. `device.py`: device choice, set before tinygrad is
  imported.
- Outside `src/`:
  - `tools/`: GPU checks for each kernel (`*_check.py`), probes, benches, fetch and build scripts, and the site
    tools;
  - `tests/`: with `tests/golden` and `tests/golden/qwen4`;
  - `bench/baselines/`: the 27B's recorded baselines;
  - `site/`: the website.

### 4.2 The program cache key, and why edits cost 15 minutes

A saved program set is keyed by a hash of:
- the sources under `src/ugollm/tg`, and for Qwen4 also `src/ugollm/qwen4`;
- for the batched sets (`--batch`, `--batch-verify`), also the code of the `sessions` files they are made from,
  without docstrings (`sources_hash` in each `*_step.py`);
- tinygrad's sources;
- the session settings: context, chunk, drafts, copy, checkpoints;
- every environment variable starting `UGOLLM_`, `BEAM`, `JITBEAM`, `AMD`, `HCQ` or `KFD`, plus `DEV` and `HALF`,
  even when set to an empty string;
- tinygrad's context variables;
- the model files.

What follows:
- **Any edit under those trees rebuilds every affected set at the next start.** That includes a comment or a
  reformat. It costs about 15 minutes per Flash-Next set and about 13 per Qwen4 set, and up to 21 more for batched
  sets.
  - Finish all edits there (lint and docstrings included) before a build-then-load measurement.
  - Never edit there while a server that saves or loads programs is running.
  - After the last such edit, tell the maintainer their next start is slow.
- **Never use an environment variable with those prefixes as an experiment switch.** Every run would rebuild. Use a
  tool flag or a module attribute.
- **Fixes that must not rebuild anything go outside `tg/` and `qwen4/`,** as `kfd_retry.py` and
  `server/shutdown.py` do.
- **The warm-up must run every program the server can choose.** A start that loads programs never saves new ones, so
  a program first chosen by data would be built again at every start.
- **When a start rebuilds unexpectedly,** read the `not loaded:` note in its log before suspecting the sources.

### 4.3 tinygrad

Pinned to commit `cdabdcba0747eae78b136cb79db1e12492441eda` (2026-11-22). Its `tinygrad/llm` changes daily, and its
custom-kernel API is marked alpha (design decision D2).

Moving the pin is its own change:
1. Update `pyproject.toml`'s source and `ugollm.pin.TINYGRAD_REV`.
2. Rerun the oracle, kernel and benchmark suites.
3. Expect every program set to rebuild.

Facts about this tinygrad that cost debugging time:
- **Timing waits:** its default GPU wait rounds steps over 200 ms to about 208 ms ticks. Time with polling:
  `ugollm.tg.set_polling_wait()`, which `ugollm bench` and the session already call.
- **Ranges used through `//` and `%`:** a `LOCAL` range used that way becomes two hardware dimensions. Declare a
  wave's lane as its own `AxisType.WARP` range, as `gemm.py` does.
- **Live tensors:** a Tensor still referenced when tinygrad schedules a block is written out instead of fused.
  Never keep intermediates in module state. `hc._remember` keys by `id()` with `weakref.finalize`.
- **`@function` bodies cannot read values** (no `.numpy()` inside them): they run with device use disabled.
- **The small-float layer flag:** a first symbolic call of more than 32 rows used to turn the fp16 gemv off for a
  layer permanently. A hook keeps it on (`tools/first_run_check.py`, `tools/small_float_check.py`).

## 5. Measuring on this hardware

- **One job at a time, nothing else on the machine** (AGENTS.md, rule 1). Downloads and CPU tests cost 1 to 4%;
  anything on the GPU ruins a measurement.
- **Use wall clock, not profiles.**
  - `DEBUG=2` profiles sync after every kernel, and isolated kernel checks run with weights partly in the 32 MB
    cache. Both have ranked options in the wrong order.
  - Use them to shortlist (`tools/profile_step.py`, `*_check.py`), then decide with `ugollm bench` or the server.
  - Profiles warmed up on one token understate the experts. A GPU-clock trace (`PROFILE=1`) shows a call's real
    composition.
- **Check every timed run's output.** A NaN once made prefill look faster by routing every row to the same few
  experts, and a wrong kernel once timed like a clean gain.
- **Decode slows under sustained load.** After seconds of GPU load the CPU drops from 4.7 to about 1.5 GHz, so host
  work costs about 3 times its idle cost. Measure decode over minutes; `ugollm bench` times 32 steps, before the
  drop.
- **Sampled replays resample every reply after any rounding change.** One long reply can then swing a run's
  acceptance and token-weighted rate by several points.
  - Compare servers over the same seeds, more than one, with paired per-request differences.
  - To clear a change that claims identical values, require token-for-token identity.
- **Prefill on Flash-Next is memory-bound:** each stage's time follows its bytes at about 140–185 GB/s, against a
  241 GB/s peak. Rank prefill targets by bytes moved. The expert kernels are already near Gufo's on code.
- **Before tuning how requests share the GPU,** run the agent pattern (`tools/concurrent_bench.py`, 2 and 4 users)
  against main within the first hour. C6 met its own criteria for 8 hours while making later turns slower for 2 and
  4 users, and was shelved.
- **A cycle-cost simulator predicted gains for draft policies that measured as losses,** 2 to 8 points too
  optimistic. Decide draft policies by alternating both versions in end-to-end runs.

## 6. Open items and known issues

Each is listed with where its details are.

1. **Checkpoint eviction in the one-session runner** (`runner/checkpoints.py`, docs/07 decision 6). A side request
   (a chat title, say) can evict a conversation's newest decoding checkpoints, so the next turn re-runs the previous
   reply. `--sessions N` avoids it in practice.
   - The maintainer postponed the fix: don't change `runner/checkpoints.py` unless asked.
2. **Concurrent agent users are behind Gufo** on later turns' first token and on the total (docs/07 sections 17
   and 18). Long prompts block decoders; C6's layer groups traded that for slower later turns (section 19).
   - Any new attempt starts with the agent-pattern check of section 5.
3. **Flash-Next against Gufo:** decode round cost and draft acceptance, prefill, and first token (section 1).
   docs/04 sections 14 and 15 hold the measurements, what is left per part, and what was already tried and dropped.
4. **Qwen4 `UD-Q8_K_XL`:** prompts 5–10% slower at 16 sessions (docs/07 section 20).
5. **Rows not alike:** one untraced difference between sessions in about 7,950 checked cycles at 3 sessions on
   Flash-Next `--batch-verify` (docs/07 section 18.4). Two drafts at 3 rows failed Qwen4's rows check, so they are
   not served (section 17).
6. **Untraced slowdowns:**
   - a lone request ran 7% slower after decoding load on 2 of 9 `--batch` starts (docs/07 section 16);
   - with 16 sessions and 8 users on `UD-IQ4_XS`, prompts were reused 21% against 31% in an earlier run
     (section 21);
   - n-gram rows once took 36 s for 7.9k tokens right after a rebuild.
7. **Greedy replies can differ between server starts** on unchanged code (Qwen4 more often). Cause unknown.
8. **Upstream compatibility:**
   - The Qwen4 GGUFs' fused weights are split by a parse hook, because the pinned tinygrad lacks them (docs/05).
   - Its `qwen4` pre-tokenizer needs llama.cpp v1.1.1 for the reference.
9. **PyPI** waits for tinygrad's next release (section 7).
10. **The website's social preview image** (`site/img/og.png`) must be uploaded by hand: GitHub repository Settings,
    General, Social preview. There is no API for it.
11. **Phase 5** (structured output, vision and so on) is not started. Ask the maintainer before starting a new
    phase.

## 7. Decisions already made: don't re-propose these

- **Each model separate, copy-on-write.** A new model or feature reuses code but never changes code a working model
  runs. That includes output-neutral speedups, unless the maintainer approves that change on its own.
- **Exactness with several requests:** with `--sessions` above 1, a request's text may depend on how many requests
  decode beside it, not on their content (docs/07, decision 3 (a)). Drafts are exact.
- **Prompt checkpoints stay on the 256-row grid.** Resuming a few tokens before the previous prompt's end, as Gufo
  does, was declined.
- **Speculative sampling is the default** for sampled requests, giving up seed-identical outputs.
  `--draft-temperature off` restores them.
- **Flash-Next's draft head** is the first 98,304 vocabulary rows plus the special tokens. `UGOLLM_DRAFT_HEAD=q4`
  gives the whole head.
- **Flash-Next has no plain `--batch`;** `--batch-verify` covers it.
- **C6 (prompts beside decoders) is shelved,** for both models.
- **No artificial limits.** Size buffers by the work, not the configured context. Models default to their native
  context. A size-dependent fallback is a defect to remove, not a reason to choose a smaller setting.
- **PyPI waits for tinygrad's next release.** No bundled tinygrad, no snapshot package. When it comes:
  1. check that it has what ugollm imports: `tinygrad/llm/kernels/amd.py`, `amd_gguf.py`, `tinygrad/llm/tokenizer.py`
     and the `qwen4exp` architecture;
  2. move the pin (4.3), and make `ugollm.pin.check` accept a PyPI install, which records no commit;
  3. add the PyPI metadata, make the README's links absolute, and trial on TestPyPI;
  4. publish with `uv publish` from the machine, with a token. A PyPI version can never be reused.
- **No CI on GitHub.** The one workflow (`pages.yml`) publishes the website, started by hand, and checks nothing.
- **Free-threaded Python** is allowed only if measurements show the GIL limits host threads. Measure the
  single-threaded host cost first.

## 8. Releases, the website and GitHub

- **Repository:** `uvar-apps/ugollm` (the old `uvar-apps/tinyllm` redirects), branch `main`. Commit each validated
  change locally. Merge into main and push only when the maintainer says so (AGENTS.md).
- **Tags and versions:**
  - a release tag `phase-X` is version `X`: `pyproject.toml`, `ugollm.__version__`, `uv.lock`, the README's
    `@phase-X` install line and every site page's version must agree, which `tests/test_version.py` checks;
  - a tag's GitHub release has notes written by hand;
  - before any tag or push, check the README covers everything the commits add.
- **The website:**
  - plain HTML in `site/`, checked by `tests/test_site.py`; its numbers come from the README, so change both
    together;
  - after a push to main that changes `site/`, publish with
    `gh workflow run pages.yml --repo uvar-apps/ugollm --ref main` and read the live pages back;
  - previews and screenshots: `tools/site/README.md`.

## 9. Documents

- **Current:** README.md (user documentation and current numbers); this file; AGENTS.md; `tools/site/README.md`.
- **Dated logs:** docs/04 (Flash-Next), docs/05 (Qwen4), docs/06 (Qwen4's own code) and docs/07 (concurrent
  requests).
  - Each step's section is dated, and later sections supersede earlier numbers.
  - Their "decisions wanted" and "open questions" sections record what was asked at the time; section 7 above says
    what was decided.
- **History:**
  - docs/01 (research, 27B-centred);
  - docs/02 (design: its decisions table still explains the architecture);
  - docs/03 (the phase plan: its phase status lines are current to their dates, its "Immediate next steps" and
    "Decisions wanted" are not).
