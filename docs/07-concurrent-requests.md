# Concurrent requests

Status: plan, 2026-12-05. Sections 1–8 are the research, section 9 the steps (C0–C7), section 11 the decisions
wanted. If it is accepted, it replaces the route of docs/03's phase 2 (decision 1). Step C0 is done (section 13).
Step C1, Qwen4's `--sessions`, is built (section 14).
Step C2, Flash-Next's `--sessions`, is built (section 15).
Step C3, Qwen4's batched decoding (`--batch`), is built (section 16).
Step C4, Qwen4's batched draft and verify (`--batch-verify`), is built (section 17).
Step C5, Flash-Next's batched draft and verify (`--batch-verify`), is built (section 18).
Step C6, prompts beside decoders, was tried on Flash-Next and shelved by the user (section 19).
The last pass checked C1, C3 and C4 on Qwen4 `UD-Q8_K_XL` (section 20) and C5 on Flash-Next `UD-Q4_K_XL`, at 4
sessions, with two changes to C5's start (section 21); merged into main on 2026-12-09 (b65acf9).
Step C7, the documents: the README covers the switches and their numbers, and docs/03's phase 2 points here. The
user then had the flags added to the four tinyllm entries of their llama-swap configuration, outside this repository
(2026-12-09): `--sessions 4 --batch-verify` on Flash-Next `UD-Q4_K_XL`, `--sessions 8 --batch-verify` on the other
three. Each entry's command started from saved programs within llama-swap's 600 s (64 to 230 s) and ran two requests
at once in batched cycles.

Scope: Qwen3.8-Flash-Next and Qwen4-35B-A3B only. Qwen3.8-27B is out of scope since 2026-12-05 (the user: Qwen4
supersedes it in everything), so no step is planned for it. Its figures in section 4 are kept for comparison.

Gufo figures here are read from its documents on branch `gufo-org` (816c2f8a, 2026-12-04), not measured on this
machine by tinyllm, except section 13.4's. Each one carries its date, context and prompt set.

## 1. Summary

- **Today tinyllm computes one request at a time.** Others wait in a queue and get a 429 past 16. A request runs to
  its end before the next one starts. A side request (a chat title, say) overwrites the conversation's first
  positions and can push out its newest checkpoints, so the next turn runs that part again.
- **Gufo computes several at once with `--sessions N`.** The default is 1. Each session has its own caches and
  recurrent state. The decode rows of all sessions go through one pass over the weights, and a long prompt yields
  to the decoders between groups of layers.
- **What batching buys depends on the model and on drafting** (section 4):
  - plain decoding: about 4.4 times the throughput at 8 users on Flash-Next;
  - with drafting, much less: 1.4–1.5 times for Flash-Next at 8 users on chat prompts.

  At 4 users on a 30k context, each Flash-Next request runs at 24–28 tok/s against 62 alone.
- **For one agent with side requests the gain is mostly latency.** A side request no longer waits behind a turn,
  and no longer overwrites the conversation's positions. Throughput gains come only when several long generations
  overlap.
- **Not all of the side-request cost is concurrency.** The user's 6.9 s follow-up turns (2026-11-28) came mostly
  from a checkpoint-eviction defect that a single-stream fix removes (section 2, decision 6). Gufo's 2.7 s came from
  an entry that passes no `--sessions`.
- **The plan:**
  - C0: probes and baselines;
  - C1 and C2: sessions that keep their own state but take turns on the GPU, Qwen4 then Flash-Next;
  - C3 to C5: batched decode, then batched draft and verify, Qwen4 then Flash-Next;
  - C6: prompts that yield to decoders;
  - C7: the README.
- **What stays as it is.** With `--sessions 1`, the default, every model runs today's code. New code goes in new
  modules, with their own program directory, as Qwen4's did (docs/06). Each step proves that Flash-Next's and
  Qwen4's single-stream output is unchanged.

## 2. What tinyllm does today

**The engine** (`tinyllm.engine.core`):
- It holds one `_active` request and a FIFO of waiting ones: `--max-waiting` 16, then 429.
- `--queue-timeout` is off by default.
- A prompt runs in calls of the model's chunk (2,048 tokens on Flash-Next and Qwen4), with a cancellation check
  every `--prefill-chunks` calls (4).
- The next request starts when the active one finishes.

**The session** (`tinyllm.tg.upstream.UpstreamSession`; Qwen4's `Qwen4Session` subclasses it):
- It holds one sequence: one set of attention caches sized by the context, and one recurrent state.
- It "runs one batch of rows that all sit at the same position" (its docstring).
- A model with an n-gram embedding refuses several rows outright: "a model with an n-gram embedding runs one row".
  That covers Flash-Next and Qwen4.

**Prompt reuse across requests** (docs/04, section 12; `tinyllm.runner.checkpoints`):
- Up to eight copies of the recurrent state, each remembering the tokens it stands for.
- `Ownership` records which sequence wrote each cache position.
- After a side request, the next turn runs again the positions the side request overwrote (about 580), then loads
  the conversation's deepest checkpoint.
- On Flash-Next, a 23,700-token turn took 3.4 s to its first token after a side request, against 2.0 s without
  one.
- The user's own agent test (2026-11-28, after that change) still had a median of 6.9 s on follow-up turns,
  against Gufo's 2.7 s. The side request's checkpoints evicted the conversation's newest decoding checkpoints
  (`Checkpoints._rank`), so each turn ran the whole previous reply again. No commit to `src/tinyllm/runner` has
  changed the eviction since (`git log --since=2026-11-28`).
- That eviction is a single-stream defect, fixable without sessions. The fix edits `runner/checkpoints.py`, which
  every model runs, so it is decision 6.

**What already takes several rows:**
- the speculative verify (K + 1 rows of one sequence) and prefill calls;
- the linear and `q8` kernels;
- the expert kernels for 2–15 rows (grid by output).

**What assumes one sequence:**
- the decode and verify attention (`decode_mma`): a block reads each cache tile once for up to 4 rows of the same
  sequence;
- the sparse attention (`qsa`): a call of a few rows shares one sequence's block keys and selection;
- the fused DeltaNet verify;
- the hyper-connection state (`hc`);
- the n-gram rows the host writes per position, and the n-gram convolution state;
- the MTP block's cache, and the DFlash2 drafter's (Flash-Next, `--draft-model`).

## 3. How Gufo serves several requests

**Sessions** (`docs/cli.md`, `docs/internal/server.md`, "HIP execution"):
- `--sessions N` (`-j`) sets the "requests that compute at the same time, 1 by default". The llama-swap entry
  `gufo-qwen3.8-flash-next` passes no `--sessions`. If its container (0.38.1) has the same default, it also runs
  one request at a time.
- Each request leases a preallocated executor: "independent KV, recurrent, graph, activation, and logit state".
- **Memory:**
  - "Each session reserves memory for a full context."
  - On Flash-Next and the 27B, "more sessions than fit at full context share the memory of those that do: a
    request runs when its prompt and the first 8,192 generated tokens fit, and waits otherwise".
  - The mechanism is demand-mapped regions (#1258, 2026-11-17). A session's state is contiguous in its address
    space, pages are mapped as the session writes, and an idle session's pages are trimmed when another needs
    them. The configuration is accepted when the sessions' fixed state fits with room for one session at full
    context.

**Batched decode** (`src/models/qwen38_flash_next/kernels/rocm/batch.cpp`, `docs/internal/server.md`):
- **Shape:** up to 8 sessions, 8 rows each.
- **Shared:** the dense and expert projections over all rows.
- **Per session:** attention, the DeltaNet recurrence, the n-gram rows and their convolution.
- **Cancellation:** a cancelled row keeps its place, so a peer's arithmetic and order do not change.
- **Repeatability:** a seeded request "repeats its text ... whatever else decodes beside it" (Flash-Next doc).
- **Flash-Next at C8** (2026-12-01): a pass of 23.8 rows takes 147 ms:
  - routed experts 95 ms, "at the distinct-expert byte floor";
  - dense projections and head 40 ms;
  - recurrent layers 8.6 ms;
  - attention 3.4 ms.

**Drafting with several sessions** (Flash-Next, 2026-12-01):
- Eight sessions share one 5.6 ms DFlash2 draft pass.
- A verification of n sessions costs 31.6 ms (1 session) to 95.5 ms (8), plus about 4.2 ms per extra row.
- A width policy, calibrated per request, decides how many drafts each session verifies.

**Prompts beside decoders** (`src/runtime/sched/policy.hpp`, `profile.hpp`):
- Each runner declares a scheduling profile:
  - the pass width;
  - how many layer groups a pass may be split into;
  - how many sessions one decode step between groups may batch.
- A pass is split into layer groups with a decode round for the other sessions between them. Outputs stay
  bit-identical to an unsplit pass.
- **The policy's unit is 512 tokens** and its target decoder wait 250 ms; a pass gets at most one layer group per
  unit (after arXiv 2510.08055, section 4.4):
  - a prompt within one unit runs unsplit;
  - a long prompt alone stops after each unit while a short one waits;
  - a lone request keeps the full pass width while a session is free.

## 4. What batching buys

Gufo's own tables ("throughput sums individual request decode rates", greedy):

| Model, mode | Prompts, context | 1 user | 8 users | Ratio |
|---|---|---|---|---|
| 27B Q4, plain (out of scope, for comparison) | context 4,096 per user, 128 out (2026-10-19) | 12.42 | 74.95 | 6.0× |
| 27B Q4, DFlash2 (same) | mixed prompts, same | 37.19 | 91.27 | 2.5× |
| 27B Q4, DFlash2 (same) | repetitive output, same | 71.55 | 128.42 | 1.8× |
| 27B Q8, plain (same) | as Q4 | 7.21 | 51.63 | 7.2× |
| Flash-Next Q4, plain | prose, 2,048-token prompt, 4,096 per user, 128 out (2026-10-18, the date of the model doc's table that quotes 245.81) | 28.24 | 125.48 | 4.4× |
| Flash-Next Q4, MTP | mixed prompts, same | 35.74 | 127.02 | 3.6× |
| Flash-Next Q4, MTP | repetitive output, same | 116.50 | 245.81 | 2.1× |
| Flash-Next Q4, MTP | eight chat prompts, thinking on, `--sessions 8 --context 65536` (2026-12-01); 1 user: per-request geometric mean; 8 users: the wave's total | 63.11 | 90.3 | 1.4× |
| Flash-Next Q4, DFlash2 | same | 66.55 | 102.7 | 1.5× |

At 4 sessions on a 30k shared context (same date), Flash-Next with DFlash2 ran 86.0 tok/s in total. The per-request
geometric mean was 28.0 (MTP: 83.1 and 24.3), against about 62 for one request alone.

**tinyllm's own probe** (docs/01, section 5.2), on the 27B (out of scope; the only rows-per-step probe tinyllm has):
plain decoding, all rows at the same position.

| Rows | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| ms a step | 79.8 | 83.3 | 90.2 | 105.9 | 178.6 (the matrix-core kernels take over) |

That is 76 ms plus 3.7 ms a row, the same 6× at 8 rows as Gufo's plain table.

**Conclusions:**
- **A dense model gains most** (the 27B: a row costs 5% of a step).
- **On the mixture-of-experts models in scope each row brings its own experts,** so a pass's expert bytes grow with the rows
  until most experts are read. That is Gufo's 95 of 147 ms.
- **Drafting already fills a pass with rows.** With drafting on, batching sessions adds 1.4–3.6 times in these
  tables, not 4–7. It adds 1.4–1.5 on the chat prompts with thinking, the rows closest to the user's work. The
  3.6 is Flash-Next's MTP on mixed prompts, where one user alone ran only 35.74.
- **Taking turns with drafting can beat batched plain decoding.** Sessions taking turns with drafting total about
  one stream's rate: on Flash-Next medians of 47–54 tok/s on the user's pi replays (2026-11-29 and 2026-11-30), on
  Qwen4 `UD-Q4_K_XL` a median of 83.0 on the agent bench (README). Gufo's batched plain decoding on Flash-Next totals 50.66 tok/s at 2 users
  and 86.01 at 4, though with one prose prompt for every user ("Same pp2048 prose prompt"), whose rows may share
  their experts. So below a few sessions turns with drafting win; C0 measures the crossover for each model
  (Qwen4: from 4 sessions, section 13.5).
- **Each request runs slower than alone.** The plan reports per-request medians beside every total.
- **docs/03's phase 2 targets do not carry over.** Its 40 and 68 tok/s at 4 and 8 streams came from the probe
  above (plain decoding, same position, before drafting existed). Step C0 measures milliseconds against rows for
  each model, rows from different sequences at different positions. The exit criteria of C3–C5 are set from that
  measurement.

## 5. Memory

| Model, file | Cache per position | State per sequence | In use, one session at the native context | Left for more sessions, above the 8 GiB floor |
|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | about 30.5 KiB (43.6 KiB of GPU memory measured, with buffers the programs size by the context) | 113 MiB | 99.4 GiB after its build, 11.7 GiB left (docs/04, section 4) | 3.7 GiB: about 127,000 positions |
| Flash-Next `UD-IQ4_XS` | the same | 113 MiB | 82.5 GiB, 32.5 left | 24.5 GiB: about 840,000 positions |
| Qwen4 `UD-Q4_K_XL` | 24,320 bytes (10 layers; the MTP block's adds about 2.4 KiB) | 63 MiB | about 76 GiB; 46.6 GiB available at the lowest (docs/05, section 11) | 38.6 GiB: about 1.7 million positions |
| Qwen4 `UD-Q8_K_XL` | the same | 63 MiB | about 93 GiB; 30.9 available at the lowest (docs/05, section 14) | 22.9 GiB: about 1.0 million positions |

The last column comes before the programs that batching adds: 0.2–0.8 GiB each (docs/04), and a bucket of rows
means a decode program and a verify program per draft count. On Flash-Next `UD-Q4_K_XL` a handful of them takes
what is left.

**Fixed slots do not fit.** Sessions with a full native context each would allow:
- Flash-Next `UD-Q4_K_XL`: none beyond the first;
- Qwen4 `UD-Q8_K_XL`: none;
- Qwen4 `UD-Q4_K_XL`: one more.

A smaller context per session (Gufo's own benchmark runs `--sessions 8 --context 65536`) is the kind of limit the
design adds, not the hardware.

**Proposal: one pool of positions,** as Gufo's rule for sessions that do not all fit.
- The pool is everything left after the weights, the programs and the 8 GiB floor, the first session's native
  context included. A session alone reaches the native context, as today.
- Sessions take positions as their prompts and replies grow.
- A request is admitted when its prompt and a reserve of generated tokens fit (Gufo: 8,192). Otherwise it waits.
- The oldest session has priority. When it needs positions, idle sessions give theirs up first (a checkpoint keeps
  their recurrent state); younger sessions that cannot grow wait.

On Flash-Next `UD-Q4_K_XL` the batch programs alone would take the 3.7 GiB above. There, sessions share the first
session's positions (two at about 130,000 each, say), or that file gets sessions but no batching, which adds no
programs. Decision 4 asks which.

How a kernel reaches a session's positions decides the cost. C0 settles which mechanism works under tinygrad on
KFD, in this order of preference (the first works: section 13):
1. **Demand-backed regions, as Gufo:** one virtual buffer per layer holding every session's full context, with
   physical memory mapped as positions are written and released when a session ends. Kernels change only by a
   session index. It needs tinygrad's KFD allocator to back one virtual range with memory on demand. Unknown.
2. **Extents:** each session holds a contiguous run of a shared buffer, from a base position. Kernels add the base
   to their offsets. A session that outgrows its extent is copied to a larger free one, rarely: reading and
   writing 1 GiB at the 170 GB/s prefill reaches (docs/04) takes about 13 ms.
3. **Pages:** kernels read through a page table. It is the most general, and every attention kernel changes.

## 6. What has to change

**Engine and scheduler** (new code, section 7):
- N sessions, each with its request, position, sampler, checkpoints and speculative state.
- Admission from the pool, and the queue as today.
- Each round, the scheduler picks the work: one session's prompt call, or a decode round for the sessions that are
  decoding.

**Session state addressed by a session index:**
- attention caches;
- recurrent and convolution states;
- the sparse attention's indexer keys;
- the n-gram convolution state;
- the MTP block's cache, and the DFlash2 drafter's window and features.

A captured program addresses its buffers by fixed addresses. The index must therefore be an input bound per call,
as the position is now, or the state must be passed as the program's arguments, as the checkpoint copies do now
(`_save_jit`, `_load_jit`). C0 probes both against the program cache's save and load.

The position also serves two purposes today: it is the cache index and the rotary position. The n-gram host table
and `Ownership` are keyed by it too. With extents (mechanism 2) the cache index becomes base plus position, and
the rotary position stays the session's own.

**Host state per session:**
- the n-gram host table (a slot per position) and its writer thread;
- `Ownership` and the checkpoint records;
- the copy source and history;
- the YaRN factor, with `--yarn`: the server holds one conversation, so it has one factor (docs/04, "One factor at
  a time").

**Kernels:**
- **Projections and experts:** they take any rows already. Rows from several sessions need only the right row
  count programs.
- **Per session:** attention (`decode_mma`, `qsa`, the indexer), the DeltaNet step and fused verify, the
  hyper-connection mixer state, and the n-gram rows. Either one launch per session per layer, or one launch with a
  session dimension in its grid.

**Speculative decoding:**
- each session drafts from its own state;
- one verify pass covers every session's chain;
- the draft count follows the occupancy (docs/02, Gufo's width policy).

**Program cache:**
- one set per bucket of rows;
- the build time grows with the buckets. Flash-Next's build already takes 15 minutes (22 for `UD-IQ4_XS`) and
  Qwen4's 13, against llama-swap's `healthCheckTimeout` of 600 s.

**Server:** per-request metrics (queue, prefill, decode, first token) in the log, and a `/slots`-like status.

## 7. Keeping the existing models as they are

The rule (docs/06):
- code that a working model runs does not change;
- new behaviour goes in new paths behind a switch;
- the old path is proven unchanged against main.

For this work:
- **The switch is `tinyllm serve --sessions N`.** At 1, the default, the server runs today's engine and sessions.
- **Edits to existing files: two, both in `server/serve.py`.**
  - The `--sessions` argument in its parser. Qwen4's serve takes the same parsed arguments.
  - One dispatch: with more than one session, hand over to the new package, ahead of the Qwen4 dispatch.

  No program key hashes `server/serve.py`: main's key hashes `src/tinyllm/tg`, Qwen4's also `src/tinyllm/qwen4`
  (`_sources_hash`).
- **The dispatch imports the new package only when `--sessions` is above 1.** The key also covers every tinygrad
  `ContextVar` that imports have created, so an import at `--sessions 1` could move every model's key.
- **The new engine and scheduler** live in a new package, `tinyllm.sessions`, outside `src/tinyllm/tg` and
  `src/tinyllm/qwen4`.
- **Each model's multi-session code is new files in that package:** `tinyllm.sessions.qwen4` (Qwen4) and
  `tinyllm.sessions.flash` (Flash-Next). They import what exists and copy
  what has to change: the attention and n-gram kernels that take a session index are copies. Qwen4's goes there,
  not into its own tree, because a file under `src/tinyllm/qwen4` changes Qwen4's key. Both of its llama-swap sets
  would then rebuild, for about 13 minutes each, past the 600 s health timeout.
- **The server pieces are reused unchanged.**
  - `server/app.py` and `server/client.py` call only the engine's `submit`, `cancel`, `load` and `metrics`. The
    new engine offers the same.
  - `engine/metrics.py` and `engine/sampling.py` are imported as they are.
  - New routes (`/slots`) and per-request metrics are added by the new package, on the app `create_app` returns.
- **Its own program directory** (`<programs dir>-sessions`) and key, which hashes the new package, as Qwen4's
  does.
- **Once a model serves through the new engine,** a later change to the engine for another model is either proven
  on the first (its request lines replay exactly) or goes into a copy.
- **The proof at every step,** as in docs/06, on Flash-Next and Qwen4 (the 27B, out of scope, needs none):
  - with `--sessions 1`, each replays main's agent-bench request lines exactly;
  - it loads main's program sets;
  - its goldens pass unchanged.

**docs/03's phase 2, 2a to 2c,** planned a model graph of tinyllm's own, written against `ops` and running on
`generic` and `amd_rdna` packs. That route is not taken here. This plan extends the sessions the models run today,
per model. Decision 1 asks to confirm it.

## 8. Exactness

docs/03's criterion was that a request decoded beside others is token-identical (greedy) to the same request
alone. Gufo states the same for seeded requests: one "repeats its text ... whatever else decodes beside it". Only
the 27B, now out of scope, could be held to it as tinyllm stands: its verify is bit-exact with one-token decoding.

**Flash-Next and Qwen4 are not exact across row counts** (`tools/verify_rows_check.py`):
- the mixers and the sparse attention round differently for one row and for several (1e-7);
- the expert kernels for several rows sum each row's chunks in another order;
- decoding's 8-bit activations can turn one flipped rounding into 1e-3.

So if the row count follows the occupancy, a request's greedy output depends on what else runs. Three ways:
- **(a)** accept it and document it, as MTP's output already differs from plain decoding's on these models;
- **(b)** fix the kernel family by `--sessions`: with more than one session, a session's rows always take the
  several-row kernels, even alone. Its output no longer depends on its neighbours, provided the several-row
  kernels give the same row for any count from 2 up (C0 checks). It differs from `--sessions 1`, and a lone
  plain-decoding request may be slower;
- **(c)** write kernels that give a row the same result for any count. The cost is unknown.

Decision 3 asks which one. It is needed before the first batched step, C3. C0's answers are in sections 13.5 and
13.6: no family is exact across counts on either model. At a fixed count, a row's shared part (projections and
experts) does not depend on the rows beside it or on its slot. The per-session kernels for several sessions are
C3's to check.

## 9. Plan

| Step | Work | Done when |
|---|---|---|
| C0. Probes and baselines | Tools only; nothing that serves changes. (1) A session index in a captured program: an index bound per call into caches with a session dimension, and state passed as program arguments, each through the program cache's save and load. (2) Whether tinygrad's KFD allocator can back a virtual range on demand (section 5, mechanism 1). (3) Milliseconds against rows for each model. Rows from different sequences cannot go through `decode_mma`, `qsa`, `hc` or the fused DeltaNet verify before C3, so the probe measures two parts: the shared part (projections, experts, head) at B rows, with activations taken from B different prompts so that the experts differ as they would; and the per-session parts as B one-row launches, each at its own sequence's depth, an upper bound for C3's kernels. (4) Whether each model's kernels give a row the same result for every row count from 2 to 64, and for 1. (5) `tools/concurrent_bench.py`: N clients, code and prose at agent lengths, and the side request the user's client sends after each turn (a 479-token prompt and at most 128 tokens, 0.1 s before the next turn). It reports per-request medians of decode rate and first token, plus totals. Baselines: tinyllm today, and Gufo with `--sessions N` in its own container on the test port (0.40.0 or later for Qwen4; the llama-swap entry's 0.38.1 runs Flash-Next). | The mechanism for sections 5 and 6 is chosen, with the probe's numbers. There is a milliseconds-against-rows table per model, from which C3–C5's criteria are set. The invariance answers are in. Baselines are in for Qwen4 `UD-Q4_K_XL` and Flash-Next `UD-Q4_K_XL` at 1, 2, 4 and 8 clients. |
| C1. Sessions on Qwen4, taking turns | `tinyllm.sessions` and `tinyllm.sessions.qwen4`: N sessions with their own state, checkpoints, n-gram host table and convolution state, indexer keys and MTP cache, and the position pool with admission. The engine runs one session's call at a time: decode rounds in turn, and a short prompt before the next call of a long one. `--sessions N` dispatch. | With `--sessions 1`, the proof in section 7; Qwen4's saved sets keep their keys. With 2 sessions, a side request between turns leaves the conversation's state intact: the next turn runs only its new tokens. One request alone runs within 3% of `--sessions 1`. A short request arriving during another's 20,000-token prompt gets its first token after at most one prefill call plus its own prompt. The oldest session reaches 1,048,576. The user's agent pattern (C0's bench with side requests): follow-up turns' median first token at or below Gufo's on the same bench. |
| C2. Sessions on Flash-Next, taking turns | C1's work copied to `tinyllm.sessions.flash`, plus the YaRN factor per session (`--yarn`) and the DFlash2 drafter's state (`--draft-model`). The pool on `UD-Q4_K_XL` by decision 4. | C1's criteria, the oldest session reaching 262,144; against Gufo's 2.7 s on the 2026-11-28 test as well. Flash-Next's goldens unchanged. |
| C3. Batched decode, Qwen4 | One call decodes every decoding session: shared projections and experts, attention, DeltaNet, mixers and n-gram rows per session. Row buckets from C0. The scheduler picks, per occupancy, batched plain decoding or C1's turns with drafting, whichever C0's tables give the larger total. The exactness rule of decision 3. | Totals and per-request medians at 2, 4 and 8 sessions within 90% of C0's milliseconds-against-rows prediction, and never below C1's total at the same occupancy. Outputs as decision 3 says. One session within 3% of `--sessions 1`. |
| C4. Batched draft and verify, Qwen4 | Each session's MTP chain (and copied blocks) verified in one call. The draft count by occupancy. | Per-request medians and totals against C0's Gufo baseline on Qwen4 at 2, 4 and 8 users (Gufo publishes no concurrent Qwen4 figures), and against C0's prediction. Never below C3's total at the same occupancy. One session within 3% of today. |
| C5. Batched decode and verify, Flash-Next | C3 and C4 copied to Flash-Next, if decision 4 leaves `UD-Q4_K_XL` room for the programs (`UD-IQ4_XS` has it). | Per-request medians and totals against Gufo's chat-prompt rows (2026-12-01: 90.3 MTP and 102.7 DFlash2 at 8 greedy sessions) and C0's Gufo baseline, or against C0's prediction, whichever is lower. Never below C2's total at the same occupancy. One session within 3% of today. |
| C6. Prompts beside decoders (tried on Flash-Next, shelved: section 19) | A long prompt's call split into layer groups, with a decode round between them (Gufo: 512-token units, 250 ms decoder wait). Per model, in its own code. | While a 20,000-token prompt runs, no decoding session waits more than the target. A short request's first token within 1.5 s (docs/03). A lone prompt's rate unchanged. |
| C7. Documents | README: `--sessions`, memory, the numbers; docs/03's phase 2 pointing here; the llama-swap entries, if the user wants sessions there. | README covers it before any tag or push. |

**The files each step is checked on** (the user, 2026-12-07). Every step must serve all four required files:
Flash-Next `UD-IQ4_XS` and `UD-Q4_K_XL`, Qwen4 `UD-Q4_K_XL` and `UD-Q8_K_XL`. C0 to C3 were checked on one file per
model (Qwen4 `UD-Q4_K_XL`, Flash-Next mostly `UD-Q4_K_XL`), and Qwen4 `UD-Q8_K_XL` has not run `--sessions` or
`--batch`. In the user's order:
- C4 to C7 are built and checked on Flash-Next `UD-IQ4_XS` and Qwen4 `UD-Q4_K_XL`. A Flash-Next criterion set
  against a `UD-Q4_K_XL` figure (C0's table and baselines, C2's numbers) is measured again on `UD-IQ4_XS`.
- Then a last pass brings in Flash-Next `UD-Q4_K_XL` and Qwen4 `UD-Q8_K_XL` for every step. Each step's criteria
  are checked on those two as well.

## 10. Order and reasons

- **C0 first.** The mechanism (section 5) and the targets (section 4) both depend on numbers that do not exist yet.
  No GPU work is wasted on a mechanism tinygrad cannot capture.
- **Sessions that take turns (C1, C2) before batching.** Most of the user's need is there: an agent's side request
  stops waiting behind a turn and stops overwriting its positions. They also build everything batching needs
  except the batched kernels: state per session, the pool, the scheduler and the per-session host state.
- **Qwen4 first** (decision 2):
  - its memory leaves the most room: 38.6 GiB above the floor on `UD-Q4_K_XL`, against 3.7 on Flash-Next's;
  - it is about half Flash-Next's size (width 2,048 against 2,560, 256 experts against 512), so a row costs less;
  - it is the newer model, and it superseded the 27B;
  - the two share the `qwen4exp` architecture, so Flash-Next takes C1's and C3–C4's work by copy.
- **Batched decode (C3) before batched verify (C4).** Plain rows from several sessions are the simpler shape, and
  they are what the occupancy policy falls back to.
- **C6 last.** Taking turns (C1) already keeps a short request from waiting a whole prompt. Splitting calls by
  layers only shortens the wait from one call (0.8–1.7 s) to the target.

## 11. Decisions wanted

1. **Route.** Replace docs/03's phase 2, 2a to 2c (a graph of tinyllm's own on `ops` packs, `SlotRunner`), with
   this plan's route: today's sessions, extended per model in new modules.
2. **First model.** Qwen4 (recommended, section 10) or Flash-Next.
3. **Exactness on Flash-Next and Qwen4** (section 8): (a) document it, (b) fixed kernel family when `--sessions`
   is above 1, or (c) kernels exact for any row count. C0 (sections 13.5, 13.6): (b) holds only as a fixed,
   padded row count, so far for the shared part (the per-session kernels are C3's to check).
   **Decided on 2026-12-07: (a).** With more than one session, a request's text may depend on how many requests
   decode beside it. The scheduler picks the faster path for each occupancy, and a request decoding alone runs
   C1's path. The user chose it after (b)'s costs were set out: a lone request would decode plain in an N-row
   step (no drafting, at most 37.9 ms a step at 8 rows against 18.8), turns with drafting would be ruled out,
   and C3's own criteria would fail.
4. **Memory.** One pool, the first session's native context included, the oldest session first (recommended,
   section 5), or Gufo's equal sessions with a smaller `--context` each. On Flash-Next `UD-Q4_K_XL`: sessions
   sharing the first session's positions, or sessions without batching.
5. **Defaults.** `--sessions` stays 1 by default. Whether the llama-swap entries get more is the user's choice
   once C2 is in.
6. **The checkpoint eviction, now and single-stream** (section 2). Postponed by the user on 2026-12-05. A side
   request's checkpoints should not push out the conversation's newest ones. The fix is in `runner/checkpoints.py`,
   which every model runs, so it needs your approval. It changes which tokens a turn runs again, so outputs can move
   by the rounding of other call lengths (docs/04, section 12). It is independent of C0–C7.

## 12. Risks and open questions

- **tinygrad.** A session index bound per call works in captured programs and survives the program cache
  (section 13.3). The upstream attention takes per-row positions only on its generic path; the AMD flash attention
  runs only when `len(start_pos) == 1`.
- **Buffers of 2 GiB and more.** A shared pool makes them common: a Qwen4 layer's K for 2 million positions is
  2 GiB. Int32 offsets were already a risk at 1M (docs/05, section 10).
- **Host cost per session.** Sampling, acceptance, n-gram hashing and the copy source run on the host for each
  session in each round. The CPU drops from 4.7 to 1.5 GHz after seconds of GPU load, which makes host work cost
  about 3 times as much. Measure at 8 sessions; a free-threaded Python is allowed if the GIL limits it.
- **Program memory and build time** grow with the buckets (section 6). Fewer buckets, padding rows up to the next
  one, may be the better trade.
- **Prompt reuse across sessions.** A prompt whose prefix sits in another session's state could start from it.
  That is the host-side state store of docs/03's 2e, and it waits until after C2.
- **Cancellation** mid-batch must leave the other rows' arithmetic unchanged, as Gufo keeps a cancelled row's
  place.
- **Testing.** One job at a time on this machine still holds. A concurrency test is one server and N clients.

## 13. Step C0's results

Measured on this machine, one job at a time, with the tools named. Each run's log is summarised; the tools print
everything quoted here.

### 13.1 A session's state copied out and back (Qwen4)

`tools/state_swap_bench.py` builds Qwen4 `UD-Q4_K_XL` as `tinyllm serve` does (programs restored from a copy of the
saved set), runs a 3,000-token prompt, then times the existing checkpoint copies (`save_state`, `load_state`), 20
times each with polling waits:

- the state: 61 tensors, 63.1 MiB (30 DeltaNet recurrent and convolution states, and the n-gram convolution);
- save 1.59 ms, load 1.61 ms (median): about 3.2 ms to switch from one sequence to another, at 42 GB/s, because
  the copies are 61 small kernels.

Turns that copy the state in and out are cheap between a long prompt's calls, but 3.2 ms at every decode round of
sessions that alternate is too much. The attention caches cannot be copied at all at these sizes.

### 13.2 Memory backed on demand under KFD

`tools/ondemand_memory_probe.py` reserves 4 GiB of address space as tinygrad's KFD allocator does (an anonymous
`PROT_NONE` mapping), backs 256 MiB pieces of it with `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` at fixed addresses, and wraps
the whole range in one tinygrad buffer (an external pointer, which tinygrad never frees). Every check passed:

- backing a piece took 3.1–3.4 ms, and the GTT counter rose by 0.25 GiB each time;
- releasing one took 0.5–1.9 ms: the counter fell back, and the range stayed reserved for the next backing;
- kernels writing and reading across the pieces' boundaries gave the right values, before and after a piece in the
  middle was released and backed again;
- 13 of the 16 pieces were never backed and never touched.

This is Gufo's mechanism (section 5, mechanism 1). Two rules come with it:
- no kernel may reach an unbacked page: the fault is on the GPU that drives the display;
- nothing may touch a whole region. That rules out `Tensor.zeros(...).realize()` at creation, and the program
  cache's treatment of buffers made after construction, which come back zeroed. A region the session holds from
  construction is bound by its place instead (13.3).

### 13.3 A session index bound per call, and state as arguments

`tools/session_index_probe.py` makes one demand-backed region of 8 sessions × 131,072 positions × 256 half values
(512 MiB, every session backed), held by the session object, and 61 state tensors per session in Qwen4's shapes
(63 MiB). Three programs run with five sessions taking turns, at positions from 0 to 131,024, each result checked
against a copy kept on the host:

| Program | What it does | Results | Kernels | Time per call |
|---|---|---|---|---|
| index, custom kernels | writes a row at (session, position) and reads that session's last 4 rows; the kernels get the whole region and the bound session and position, as `qsa` gets its first row | right | 2, no copy of the region | 124 µs |
| index, tinygrad's operations | the same write into a view shrunk at the bound values (`_update_cache`'s way), then the sum of the session's rows up to the position | right | 2, no copy | 124 µs at position 16; 41–44 ms at 131,024 |
| state as arguments | one session's 61 state tensors as the program's arguments, each updated in place | right, read from the session's own tensors; no staging copies (`CapturedJit._linears` holds only `()`) | 61 | 1.57 ms (84 GB/s) |

- **Through the program cache:** the first run saved the three programs (530 KiB). A second run, in a new process
  whose region lay at another address, restored all three and gave the same results.
- **124 µs** is the floor of a program call here (launch, completion and the polling wait). Nothing in the
  index programs scales with the region: a copy of it would add about 6.3 ms.
- **tinygrad's generic sum over a bound length** read 63 MiB in 41–44 ms (1.5 GB/s). A view of fixed size at a
  bound offset costs nothing, but session rows of a bound length must be read by tinyllm's kernels, as attention
  already is.
- **Host time of tinygrad's argument handling** (`_prepare_jit_inputs`): 0.51 ms at 95 tensors, 4.0 ms at 760
  (5.3 µs a tensor). 95 is about one Qwen4 session's state and caches; 760 is eight sessions. After 15 s of
  matrix products it was unchanged, but nothing showed that load had lowered the CPU clock (not checked), so the
  figure under a server's sustained load may be about 3 times as high.

**At the real size** (`tools/session_offset_probe.py`). The region above is 512 MiB, so every offset fits in 32
bits. A pool at Qwen4's native context does not: 8 sessions × 1,048,576 positions × 1,216 half values (about one
attention layer's keys and values a position) is 10.2 billion elements. The probe reserves that, 19 GiB of address
space, and backs only eight 2 MiB pieces around five runs of 8 positions: session 0's first, rows on either side of
2^31, 2^32 and 2^33 elements, and the last session's last.
- The compiled source was read before any call went past session 0's first positions. tinygrad commits an index
  to int32 only when its bounds fit (`commit_int`), so the session's term of the address is computed in 64 bits:
  `((long)(data2_))*1275068416l`. The position's term, at most 1.3 billion, stays in 32.
- All 40 rows came back right through the kernel, and each one sat at its exact address when read from the host.
- The program saved (35 KiB) and restored in a new process ran the same, on a new, partly backed region.
- An index that tinygrad cannot prove non-negative gets a Python-style wrap: a 64-bit modulo by the buffer's size
  on every address. The probe's read, `where(k <= pos, pos - k, 0)`, has one. Real kernels should clamp the index
  instead (`maximum(0)`) or use a gated index (`valid`), as `qsa` does.

**Chosen: mechanism 1 with a session index.**
- Each kind of per-session buffer is one demand-backed region, held by the session from construction.
- Programs get the region whole, with the session index bound per call as the position is.
- State as arguments would do for C1's turns (0.5 ms of host time per call), but not for batched calls (4 ms at
  eight sessions).

### 13.4 Baselines: several users today

`tools/concurrent_bench.py` runs N users of one server at once:
- each user holds a conversation that grows turn by turn at agent lengths: a coding agent (agent_bench.py's 4,000
  token system prompt and tools, one Rust or Python module a turn), or, one user in four, a writer editing a
  report one section at a time;
- after every turn the user's client sends its side request (a title: 472–473 prompt tokens here against the
  client's 479, at most 128 out), and the next turn 0.1 s later;
- greedy, replies of at most 512 tokens, 6 turns per user, users starting 0.5 s apart.

It reports per-request medians of the decode rate and of the first token (queue included), and every token
generated over the wall time. Runs: one server start each, programs restored from a copy, port 8011.

**tinyllm, Qwen4 `UD-Q4_K_XL`** (2026-12-06, main at 95e74e0's code, `tinyllm serve` defaults: 2 MTP drafts,
copied blocks of 15, chains continued by 3, the native 1,048,576 context):

| Users | Later turns: decode median | Later turns: first token median (p90) | Their prompts reused | Side requests: first token median | Total tok/s |
|---|---|---|---|---|---|
| 1 | 81.9 | 2.73 s (2.85) | 78% | 0.25 s | 52.0 |
| 2 | 76.1 | 18.67 s (25.84) | 3% | 10.27 s | 33.3 |
| 4 | 79.0 | 36.74 s (46.87) | 0% | 29.76 s | 40.8 |
| 8 | 79.2 | 73.54 s (101.09) | 0% | 67.28 s | 40.8 |

- Every request ran at the single-stream rate once it started (77–87 tok/s): the cost of more users is all in the
  wait.
- From 2 users on, nothing is reused: each turn finds another conversation's tokens in the one session and runs its
  whole prompt again (11,000–15,000 tokens a turn). That, not decoding, holds the total near 41 tok/s.
- Even alone, a later turn reuses only 78%: the side request between turns takes the one session, and the turn
  resumes from a state checkpoint before the end of what it held (section 2).


**tinyllm, Flash-Next `UD-Q4_K_XL`** (same day, same code, the llama-swap entry's settings: 4 MTP drafts from the
block's own Q8_0 file, chains continued by 3, copied blocks of 15, `--draft-temperature 1`, the native 262,144
context):

| Users | Later turns: decode median | Later turns: first token median (p90) | Their prompts reused | Side requests: first token median | Total tok/s |
|---|---|---|---|---|---|
| 1 | 50.1 | 6.16 s (6.41) | 76% | 0.55 s | 35.9 |
| 2 | 46.8 | 30.07 s (43.33) | 0% | 17.26 s | 22.6 |
| 4 | 47.9 | 63.50 s (88.06) | 0% | 53.44 s | 26.9 |
| 8 | 47.3 | 129.92 s (173.69) | 0% | 117.74 s | 27.4 |

The same pattern as Qwen4's, slower: each turn's whole prompt runs again from 2 users on, at about 1,300 tok/s.

**Gufo 0.38.1, Flash-Next `UD-Q4_K_XL`** (the llama-swap entry's container and MTP file, with `--sessions 8`).
At the native context it refused to load: "8 sessions at 262144-token context need ... 9.6 GiB each, but only ...
36.7 GiB of device memory is available; at most 3 sessions fit". That is section 3's rule (`mem::FitSessions`,
the same in 0.38.1 and the branch read there). More sessions than fit at full context share memory only if all of
their fixed state, the part not demand-mapped, fits with room for one full context. For 8 sessions here that
allows about 2.7 GiB of fixed state each, and Flash-Next's is more. It ran with `--context 65536`, as its own benchmark does (section 5); the bench's conversations stay under
21,000 tokens. Each user count had a server start of its own, so no count found an earlier one's conversations in
its cache. A first run of all four counts on one start found them (the same greedy conversations again) and
overstated Gufo by up to 21% in total and 5.7 times in a turn's first token.

| Users | Later turns: decode median | Later turns: first token median (p90) | Their prompts reused | Side requests: first token median | Total tok/s |
|---|---|---|---|---|---|
| 1 | 42.3 | 2.50 s (2.80) | 80% | 0.01 s | 44.9 |
| 2 | 22.1 | 2.42 s (2.76) | 81% | 0.07 s | 54.0 |
| 4 | 15.7 | 2.64 s (3.12) | 80% | 0.10 s | 62.4 |
| 8 | 9.8 | 13.20 s (18.24) | 79% | 8.28 s | 69.7 |

- **Each session keeps its conversation:** about 80% of a later turn's prompt is reused at every user count. Up to
  4 users a turn starts within about 3 s. At 8 users the side requests find fewer sessions to reuse (39% of their
  prompts) and the turns wait 13 s.
- **The rate is shared:** each request decodes at 22.1 tok/s with 2 users, 15.7 with 4 and 9.8 with 8. The total
  grows from 44.9 to 69.7 tok/s.
- **Against tinyllm at 8 users:** Gufo's total is 2.5 times tinyllm's (69.7 against 27.4). A turn's first token
  comes 10 times sooner (13 s against 130 s). tinyllm's requests decode 4.8 times faster once they start (47.3
  against 9.8).
- **Alone:** Gufo's turns start sooner (2.5 s against 6.2 s; its side requests start at once, their prompts
  cached), but decode slower (42.3 against 50.1).
- tinyllm's four counts ran on one start. Its later turns reuse nothing from 2 users on, so their figures do not
  depend on that.

**Gufo at 616aafff, Qwen4 `UD-Q4_K_XL`** (2026-12-06):
- **The build.** Of the published images only 0.40.0 serves Qwen4. The user's checkout was 26 commits past it,
  with Qwen4 changes among them:
  - one engine shared with Flash-Next;
  - faster prefill;
  - memory-fit fixes.

  So this is Gufo built from that checkout, run on the host (not in a container) on port 8011.
  - The build used the machine's own toolchain (`release` preset, gfx1151, GCC 16.2.1, ROCm's clang 24), not Gufo's
    release toolchain, and reports its version as `development`.
  - Its XRT library came from Arch's `xrt` 2.25.0 package, unpacked in a private folder.
  - Alone it decodes at 81–84 tok/s, in line with the 82.1 its documents give for 0.40.0, on other prompts.
- **The settings:**
  - MTP drafting with the head inside the weights (`--speculative mtp`, `--mtp-model` set to the first shard, its
    documents' recommended setting);
  - `--sessions 8` at the native 1,048,576 context.
- **The load.** It loaded in 7.9 s. The 8 sessions share state (3 at full context), with 61 GiB reserved and 5.7
  GiB mapped at the start.
  - Flash-Next is still refused at its native context on this build (below).
- **The runs:** one server start per user count, as for Flash-Next.

Flash-Next was rerun on this build too (below).

| Users | Later turns: decode median | Later turns: first token median (p90) | Their prompts reused | Side requests: first token median | Total tok/s |
|---|---|---|---|---|---|
| 1 | 81.2 | 1.14 s (1.30) | 83% | 0.01 s | 67.5 |
| 2 | 41.9 | 0.98 s (1.37) | 83% | 0.04 s | 83.0 |
| 4 | 25.0 | 1.29 s (2.30) | 82% | 0.05 s | 98.7 |
| 8 | 17.9 | 5.48 s (8.82) | 81% | 3.23 s | 122.1 |

- **The same pattern as on Flash-Next:**
  - Each session keeps its conversation: 81–83% of a later turn's prompt is reused at every user count.
  - A turn starts within about 1.3 s up to 4 users, and 5.5 s at 8.
  - The rate is shared: each request decodes at 41.9 tok/s with 2 users, 25.0 with 4 and 17.9 with 8.
  - The total grows from 67.5 to 122.1 tok/s.
- **Against tinyllm at 8 users:**
  - Gufo's total is 3.0 times tinyllm's (122.1 against 40.8).
  - A turn's first token comes 13 times sooner (5.5 s against 73.5 s).
  - tinyllm's requests decode 4.4 times faster once they start (79.2 against 17.9).
- **Alone:**
  - Both servers ran the same work: per turn, the prompts were within 1% and the finishes the same.
  - Both decode at the same rate (81.2 against 81.9).
  - Gufo's turns start sooner (1.14 s against 2.73 s), and its side requests at once, from cache.
  - So its total is higher (67.5 against 52.0).
- **One request failed, at 8 users:** a user's fifth turn got HTTP 400 (`invalid_messages`).
  - Gufo rejects a past tool call whose arguments are not a JSON object.
  - That user's turn before had stopped at the bench's 512-token cap.
  - So the likely cause is a tool call cut off there, which the bench sends back as it came. The bench keeps no
    replies, so this is not confirmed.
  - That user's last two turns did not run, so the 8-user figures cover 38 later turns, not 40.

**Gufo at 616aafff, Flash-Next `UD-Q4_K_XL`** (2026-12-06, the build above):
- **Settings:** the same as 0.38.1's runs, with the same MTP file.
- **The native context:** still refused, with the same figures (9.6 GiB each, 36.7 GiB available, at most 3
  sessions). So the runs used `--context 65536` again.
- **The runs:** one server start per user count.

| Users | Later turns: decode median | Later turns: first token median (p90) | Their prompts reused | Side requests: first token median | Total tok/s |
|---|---|---|---|---|---|
| 1 | 42.6 | 2.48 s (2.73) | 80% | 0.01 s | 45.4 |
| 2 | 22.3 | 2.35 s (2.83) | 81% | 0.07 s | 54.6 |
| 4 | 16.1 | 2.62 s (3.18) | 80% | 0.10 s | 64.5 |
| 8 | 10.1 | 12.23 s (19.35) | 79% | 7.18 s | 71.7 |

- **The same as 0.38.1, within 3%:**
  - At 1 and 2 users the work was the same as 0.38.1's: every reply had the same length and every prompt the same
    size. The drafting differed by a few tokens a request.
  - At 4 and 8 users the totals are 3% higher (64.5 and 71.7 against 62.4 and 69.7).
  - The 8-user first token comes 1 s sooner (12.2 s against 13.2 s).
- **Against tinyllm at 8 users:**
  - Gufo's total is 2.6 times tinyllm's (71.7 against 27.4).
  - A turn's first token comes 11 times sooner (12.2 s against 129.9 s).
  - tinyllm's requests decode 4.7 times faster once they start (47.3 against 10.1).
- **The 1- and 2-user rows are a second run, minutes after the first.**
  - In the first run, those counts' later turns slowed from about 40 s in: turns 4 and 5 took 1.7 times as long a
    round, with draft rounds within 2% of 0.38.1's.
  - That run's medians and totals: 1 user, 39.7 and 37.4 tok/s; 2 users, 19.7 and 42.7.
  - Nothing else had the GPU open when the runs started, and the user's llama-swap logged nothing then. The cause
    is unknown.
  - The 4- and 8-user counts ran after that window and show no such slowdown.

### 13.5 Milliseconds against rows, and invariance (Qwen4)

`tools/rows_probe.py` builds Qwen4 `UD-Q4_K_XL` as `tinyllm serve` does and splits a decode step in two:
- **The shared part,** which batched decoding (C3) would run once for B rows, one row per session. It covers the
  455 projections that one decode step makes through its layers' calls (recorded from an uncaptured step; the head
  is one of them) and the 40 feed-forwards, as two captured programs at each row count.
  - The inputs are random-normal values.
  - The experts are not random: row i takes the choices that the last token of snippet i made in a real prefill
    (64 snippets of Python, Rust and prose).
  - The first 24 snippets are all Python from tinyllm's own sources. So up to 24 rows are one codebase's tokens,
    which may share more experts than users mixing code and prose would. The small counts' feed-forward times
    may be low.
- **The rest, per session:** the decode step (one session, plain, greedy) at three depths, minus the shared part at
  one row.

Each time is the median of 100 calls with polling waits, after 3 s of running the program (the shared part) or 20
s of decoding (the steps). The decode step at 4,096 positions took 18.84 ms, 53 tok/s, the README's plain-decoding
rate, so the session ran normally after the recording.

| Rows | 1 | 2 | 4 | 8 | 15 | 16 | 32 | 33 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| Experts read per block (of 256) | 8 | 15 | 24 | 45 | 63 | 65 | 84 | 84 | 96 |
| Projections, ms | 10.22 | 10.34 | 10.83 | 11.59 | 135.54 | 11.61 | 12.53 | 299.60 | 15.80 |
| Feed-forwards, ms | 4.25 | 7.11 | 11.45 | 21.91 | 40.32 | 30.51 | 40.04 | 56.20 | 47.32 |
| Shared part, ms | 14.47 | 17.46 | 22.28 | 33.50 | 175.86 | 42.12 | 52.57 | 355.80 | 63.12 |

- **The projections hardly grow** (10.2 to 15.8 ms from 1 to 64 rows): their weights are read once for all the rows.
- **The experts grow with the experts read** (8 to 96 per block, 4.3 to 47.3 ms). They are the cost of batching on
  this model.
- **15 and 33 rows are off the fast paths:** the projections take 136 and 300 ms.
  - At 33 rows most give one-row decoding's values (81 of 455 differ, by 2e-6), so most seem to run tinygrad's own
    kernel.
  - At 15 rows they give 8 rows' values; the cause is not identified.
  - Only these two counts were tried outside 1, 2, 4, 8, 16, 32 and 64, so batched programs should pad to one of
    those.

**The rest of a step,** per session:

| Depth | 4,096 | 32,768 | 131,072 |
|---|---|---|---|
| Decode step, ms | 18.84 | 19.59 | 20.28 |
| Minus the shared part at one row, ms | 4.37 | 5.12 | 5.81 |

The rest includes what a step runs once however many rows it has (launches, the sampler's fixed work). Attention
for B sessions is counted as B times one session's, not measured. So B × the rest over-counts: the step times below
are upper bounds, and the totals lower bounds.

| Sessions | Step at 4k, ms | Total tok/s | Step at 32k | Total | Step at 128k | Total |
|---|---|---|---|---|---|---|
| 1 | 18.8 | 53.1 | 19.6 | 51.0 | 20.3 | 49.3 |
| 2 | 26.2 | 76.4 | 27.7 | 72.2 | 29.1 | 68.8 |
| 4 | 39.8 | 100.6 | 42.8 | 93.5 | 45.5 | 87.9 |
| 8 | 68.4 | 116.9 | 74.5 | 107.4 | 80.0 | 100.0 |
| 16 | 112.0 | 142.9 | 124.1 | 128.9 | 135.1 | 118.5 |
| 32 | 192.3 | 166.4 | 216.5 | 147.8 | 238.4 | 134.2 |
| 64 | 342.6 | 186.8 | 391.0 | 163.7 | 434.9 | 147.2 |

- **The crossover with taking turns.** Sessions taking turns with drafting total about one session's rate: 81.9
  tok/s, 13.4's decode median. Even at this bound, batched plain decoding beats that from 4 sessions (100.6 at 4k
  positions, 87.9 at 128k), but not at 2 (76.4).
- **Each request runs slower:** about 25 tok/s each at 4 sessions at this bound, against 81.9 alone. Drafting
  inside batched steps (C4) is what lifts that.
- C3's criterion ("within 90% of C0's prediction") is set against these bounds.
- **Gufo's measured totals (13.4)** are 98.7 tok/s at 4 users and 122.1 at 8. Those include drafting, and the
  prefills inside the wall time.
  - This bound, for plain batched decoding with no prefill, gives 93.5–100.6 at 4 sessions and 107.4–116.9 at 8.
  - Those are at 4k–32k positions, the bench's depths.

**Invariance** (section 8). Row 0's outputs, from the same inputs and experts, were compared between every pair of
row counts. At 2, 8, 16 and 64 rows, the same captured programs were also run again with their inputs rewritten in
place:
- **At a fixed count, the neighbours and the slot do not matter.** With every other row and its experts changed,
  row 0's 455 projections and 40 feed-forwards came back bit-identical at 2, 8, 16 and 64 rows. They also came
  back bit-identical with row 0's data moved to the last slot.
- **The controls show the rewrites reached the programs:**
  - row 1 changed in all 455 projections and all 40 feed-forwards;
  - row 0 with another snippet's experts changed in all 40 feed-forwards (and in no projection);
  - every block took the forced choices.
- **Across counts, nothing is exact:**
  - **1 to 15 rows:** the projections are bit-identical at 1, 2, 4 and 8 rows; one differs at 15, by 1.3e-7. The
    feed-forwards differ from one row's at every count, and among 2 to 15 rows in 13–24 of 40, by up to 3.1e-7 of
    the row's largest value in this draw of inputs.
  - **16 to 64 rows (matrix cores, fp16 activations):** 16 and 32 give the same projections. 64 changes 90 of them
    by 2.3e-3, because the BF16 and F16 layers take matrix cores from 64 rows (`densemm.DENSE_ROWS`). The
    feed-forwards differ in 14–17 of 40, by up to 1.4e-7 in this draw.
  - **Between the two families:** 365 of 455 projections differ by 1.1e-2, and every feed-forward by 1.9e-2.
- The inputs are random-normal, not a model's activations, so these magnitudes are only indicative. They also
  depend on the values: a later check at 1 and 2 rows, whose inputs are drawn at 2 rows, found the two counts'
  feed-forwards 4.7e-4 apart, not 3.1e-7. One rounding that flips, probably in decoding's 8-bit activations
  (section 8), moves a row much further than the figures above.

**For decision 3,** option (b) as section 8 words it fails: no family gives a row the same result for every count
from 2 up. One form of it holds: **a fixed row count, padded whatever the occupancy.**
- A request's shared part is then the same whatever runs beside it, though not `--sessions 1`'s. The per-session
  kernels for several sessions do not exist yet: C3 checks them the same way.
- The cost is a step of that count with one session in it. At 8 rows a lone session's step is at most 33.5 + 4.4 =
  37.9 ms, against 18.8.
- Most of that is the padded rows' experts: the projections cost 11.6 ms at 8 rows against 10.2 at one. Padded
  rows that skip their experts would bring the step close to one row's. Whether skipping them leaves row 0 the same
  is not measured. The neighbour check suggests so.

### 13.6 Milliseconds against rows, and invariance (Flash-Next)

The same probe on Flash-Next `UD-Q4_K_XL`, built as `tinyllm serve` builds it (MTP block from its own file, the
native 262,144 context):
- A decode step makes 545 projections through its layers' calls (a prefill call, 209) and 48 feed-forwards.
- Rows 15 and 33 were left out. A first run measured 15 rows at 365.8 ms (projections 265.9). That run was stopped
  by the memory watchdog while building the 32-row programs. The second run releases each row count's buffers
  before the next, and its lowest available memory was 11.2 GiB.
- The decode step at 4,096 positions took 34.23 ms (29.2 tok/s), within docs/04's 26–28 for plain decoding.

| Rows | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| Experts read per block (of 512) | 10 | 19 | 31 | 62 | 96 | 127 | 144 |
| Projections, ms | 19.32 | 19.75 | 20.46 | 22.47 | 21.12 | 22.70 | 31.21 |
| Feed-forwards, ms | 9.03 | 15.79 | 24.54 | 51.07 | 75.23 | 100.54 | 119.22 |
| Shared part, ms | 28.35 | 35.54 | 45.00 | 73.55 | 96.34 | 123.24 | 150.43 |

| Depth | 4,096 | 32,768 | 131,072 |
|---|---|---|---|
| Decode step, ms | 34.23 | 35.10 | 38.25 |
| Minus the shared part at one row, ms | 5.88 | 6.75 | 9.90 |

| Sessions | Step at 4k, ms | Total tok/s | Step at 32k | Total | Step at 128k | Total |
|---|---|---|---|---|---|---|
| 1 | 34.2 | 29.2 | 35.1 | 28.5 | 38.2 | 26.1 |
| 2 | 47.3 | 42.3 | 49.0 | 40.8 | 55.3 | 36.1 |
| 4 | 68.5 | 58.4 | 72.0 | 55.5 | 84.6 | 47.3 |
| 8 | 120.6 | 66.4 | 127.6 | 62.7 | 152.7 | 52.4 |
| 16 | 190.4 | 84.0 | 204.4 | 78.3 | 254.7 | 62.8 |
| 32 | 311.3 | 102.8 | 339.3 | 94.3 | 440.0 | 72.7 |
| 64 | 526.6 | 121.5 | 582.6 | 109.9 | 784.0 | 81.6 |

As for Qwen4, the step times are upper bounds and the totals lower bounds.
- **The crossover with taking turns.** Turns with drafting total 50.1 tok/s (13.4). Batched plain decoding beats
  that from 4 sessions at 4k and 32k positions (58.4, 55.5), and from 8 at 128k (52.4).
- **The experts cost more here than on Qwen4.** They grow from 9.0 ms to 51.1 at 8 rows, against 4.3 to 21.9:
  there are twice as many experts per block (512), 10 chosen per token instead of 8, in 48 blocks.
- **Gufo's plain table is no measure of these rows.** Its 125.48 tok/s summed over 8 users (section 4) would mean
  about 64 ms a step, less than this shared part alone (73.6 ms). But every user there runs the same prose prompt,
  so its rows may share most of their experts. A comparison needs Gufo at 8 rows with different experts, which
  nothing here measured.
- The crossover at 4 sessions is thin (58.4 and 55.5 against 50.1), and the small counts' rows are one codebase's
  Python (13.5): rows of mixed users may cost more there.
- Against Gufo's measured baseline (13.4): with drafting, Gufo totals 62.4 tok/s at 4 users and 69.7 at 8 (0.38.1),
  or 64.5 and 71.7 (built at 616aafff).

**Invariance,** the same checks as 13.5:
- **At a fixed count, the neighbours and the slot do not matter.** At 2, 8, 16 and 64 rows, row 0 came back
  bit-identical with other rows and experts beside it, and from the last slot.
- **The controls passed:** row 1 changed in all 545 projections and all 48 feed-forwards. Row 0 with another
  snippet's experts changed in all 48 feed-forwards. Every block took the forced choices.
- **1 to 8 rows:** the projections are bit-identical at 1, 2 and 8 rows. At 4 rows, 48 of 545 differ, by 1.7e-7.
  The feed-forwards differ from one row's at every count (all 48, by up to 7.0e-7 in this draw), and among 2 to 8
  rows in 14–20 of 48, by up to 2.0e-7.
- **16 to 64 rows:** the projections are the same at 16 and 32 rows. At 64 rows 180 of them differ, by 1.8e-3. The
  feed-forwards are the same at 32 and 64 rows, and differ from 16 rows' in 18 of 48, by 1.5e-7.
- **Between the two families:** 365 projections differ by 1.3e-2 (all 545 at 64 rows), and every feed-forward by
  2.8e-2 to 2.9e-2.
- As on Qwen4, other input values can put the small differences much higher (13.5).

So decision 3 reads the same on both models. Only a fixed, padded row count makes a request's output independent
of its neighbours.

### 13.7 What the next steps take from C0

- **Sessions first.** From 2 users on, every turn today runs its whole prompt again (13.4). That, not decoding,
  costs the users their time: later turns wait 18–130 s for a first token, against Gufo's 1.0–5.5 s on Qwen4 and
  2.4–13 s on Flash-Next. C1 and C2 remove it without batching.
- **Memory:** demand-backed regions with a session index bound per call (13.2, 13.3).
- **Row buckets:** 1, 2, 4, 8, 16, 32 and 64. Both models fall off their fast paths at 15 rows, and Qwen4 at 33
  rows (13.5, 13.6).
- **Batching or turns:** batched plain decoding beats turns with drafting from 4 sessions on Qwen4, and from 4 to 8
  on Flash-Next, even at the bounds. At 4 sessions the margins are thin: 87.9 against 81.9 on Qwen4 at 128k, 55.5
  against 50.1 on Flash-Next at 32k. The small counts' rows are one codebase's Python (13.5), so mixed users may
  cost more. C3's scheduler chooses by measured rates, these tables first.
- **Exactness (decision 3):** only a fixed, padded row count makes a request's shared part independent of its
  neighbours and its slot. Its cost depends on padded rows skipping their experts, which C3 has to measure, with
  the per-session kernels.

## 14. Step C1: sessions on Qwen4, taking turns

Status: built and measured on branch `c1-sessions` (14.1–14.5): sessions taking turns, their engine, and caches
backed with memory as positions grow, so that a session per stream fits at the native context. The criteria are in
14.7; section 7's replay of `--sessions 1` and the GPU tests are in 14.6.

### 14.1 The mechanism: each session's own copy of the programs

**A change from 13.3.** C0 chose demand-backed regions with a session index bound per call. For C1's turns, the
programs are copied per session instead.
- **A copy is enough for turns.** A captured program holds every buffer it reads and writes as a node of its
  compiled graph. Only its inputs are slots. Addresses are bound when the graph is linked (tinygrad's
  `hcq_link`), not when it is compiled. So a copy of the graph with a session's buffers put in place of the first
  session's, linked again, is that session's program: the same compiled kernels on other buffers
  (`tinyllm.sessions.relink`).
- **What the index would have cost here.** Every kernel that reads a session's buffers would take the index:
  - the attention and its indexer;
  - the fused DeltaNet kernels;
  - the n-gram rows;
  - the MTP block;
  - tinygrad's own cache updates.

  Each one is a copy in the new package (section 7). The state as arguments would add 0.5 ms of host time a call
  (13.3).
- **What the copies cost:**
  - no time per call;
  - no new kernels;
  - no new program key: the copies are made in memory from the set Qwen4 already loads, so `--sessions N` starts
    from the saved programs as `--sessions 1` does.
- **Batched calls (C3) still need the index and the regions**, because one call then serves several sessions. The
  copies do not stand in its way. Step 3 (14.5) gives each session regions of its own; C3's index addresses one
  region per kind, each session a slice of it, which the same mechanism can reserve.

**What a session owns.** `tools/sessions_inventory.py` lists every buffer Qwen4's 38 programs hold, by its place
among the session's objects. Of 2,564 buffers, 95 are a session's own:
- the attention caches and the indexer's keys and block summaries, the model's 10 attention blocks and the MTP
  block's;
- the 30 DeltaNet blocks' recurrent and convolution state;
- the n-gram layer's convolution state;
- what the MTP block reads of the last verify (`_vh`).

That is 26.2 GiB at the native 1,048,576 positions, 26.1 GiB of it the attention caches and indexer keys. The rest is shared:
- **read only:** the weights and tables;
- **written within one call or one cycle:** a verify's rollback buffers (read by the restore after it), a padded
  call's copy of the state (read by the checkpoint copy inside the same prefill), the MTP block's hidden at the
  last draft;
- **written by the host before each call:** the n-gram rows, one host slot per position;
- **a program's own output:** read before the next call.

`tinyllm.sessions.qwen4.places` refuses a start where any buffer is neither a session's nor one of those. It also
refuses one where a program was not captured while warming up: a program captured later would hold the buffers of
whichever session ran it.

**The host's state.** A switch moves 19 of the session object's attributes between sessions:
- the position, the n-gram history and the text copied blocks are taken from;
- the drafting state;
- the checkpoint slots, which are allocated per session on first use;
- the trace.

Before it leaves a session, the switch runs any restore a partly rejected verify deferred, and waits for n-gram
rows written ahead (then drops them, so the next session writes its own). A test parses the session classes and
fails if a method changes an attribute that is neither one of those nor known scratch. Each session has its own
runner, with its own held tokens, checkpoints and record of which positions its caches hold.

**Each program's arena is shared.** tinygrad gives each captured program an arena for its intermediates, bound
at link. Qwen4's 38 arenas take 15.2 GiB, mostly the prefill programs'. Linked as they are, the copies would each
get their own arena. Instead every copy is linked to the first session's arena. One call runs at a time, and the
GPU runs them in order.

The first probe was stopped by the memory watchdog: relinking the first session's programs freed their old arenas
into tinygrad's cache of freed buffers, which it empties only when an allocation fails. The cache is now emptied
after each program.

### 14.2 Measured: two sessions (`tools/sessions_probe.py`, Qwen4 `UD-Q4_K_XL`)

**Costs:**
- relinking the first session's 38 programs to the shared arenas: 6.3 s;
- a second session: 0.5 s for its tensors and 5.2 s for its copies;
- a switch between sessions: 7 µs;
- memory: 46.1 GiB available after the warm-up, 19.6 GiB with the second session.

**The tokens.** Two conversations of three turns, run as the new engine runs them:
- A greedy, B sampled with a seed;
- turns: the first, a follow-up after the whole reply, and one that departs 40 tokens into the first reply;
- one prefill call per step, then draft-and-verify cycles.

The runs were:
- each conversation alone on the first session;
- then both taking turns step by step on the two sessions, so that the two prompts' calls alternate;
- then A alone on the second session.

Results:
- Every turn taking turns gave the same tokens as alone. The follow-ups reused 5,018 of 5,029 and 2,911 of 2,923
  tokens. The departing turns resumed from checkpoints at 4,864 and 2,560, as they did alone.
- A alone on the second session matched A on the first.
- A on today's runner, fed as today's engine feeds it (slices of four calls), matched A on the sessions' runner
  fed one call per step.
- While the sessions took turns, nothing outside their own state changed but the n-gram reader's counters.

### 14.3 Measured: a request alone, and a short one during a long prompt (`tools/sessions_bench.py`)

Qwen4 `UD-Q4_K_XL`, `tinyllm serve` on port 8011 with programs restored from a copy, greedy. Each server start ran:
- a short request alone (1,482 prompt tokens, 32 out);
- three long requests one after another (prompts of 18,984–19,461 tokens of agent_bench's Rust and Python, each
  different from its first token on; 256 out);
- one more long request, with a short one (1,655 tokens, 32 out) sent 4 s into its prompt.

**A request alone.** Four pairs of server starts, `--sessions 1` and `--sessions 2` alternating. The prompt rate is
the median of the three long requests, measured by the client from each request's start to its first token:

| Pair | `--sessions 1` | `--sessions 2` | Gap |
|---|---|---|---|
| 1 (1 first) | 2,279 tok/s | 2,231 tok/s | 2.1% |
| 2 (2 first) | 2,295 tok/s | 2,221 tok/s | 3.2% |
| 3 (1 first) | 2,291 tok/s | 2,272 tok/s | 0.8% |
| 4 (1 first) | 2,288 tok/s | 2,270 tok/s | 0.8% |

- Decoding is the same: 76.8–77.9 tok/s at both.
- **In one process the cost is 0.4%:**
  - The same three prompts through the engines without HTTP: today's engine 2,361–2,364 tok/s, the sessions'
    engine 2,353 tok/s.
  - The difference is the step size. The sessions' engine feeds one prefill call per step, and each `feed` ends
    by reading its logits back, so the host prepares the next call while the GPU waits. With steps of four calls
    the sessions' engine runs at 2,361 tok/s.
  - The copies of the programs cost nothing. On a 16,384-token prompt fed one call at a time: 2,369 tok/s on the
    loaded programs, 2,370 relinked to the shared arenas, 2,363–2,366 on either session once a second exists.
  - Writing the next call's n-gram rows ahead, from the prompt the runner holds, took back 0.3 of the 0.7% that
    one-call feeds lose there. It is not in C1.
- So the gap beyond 0.4% between servers is variation between starts. The first two pairs ran one after the other;
  pairs 3 and 4 ran later.

**The same tokens.** In pairs 3 and 4 every reply was hashed (its reasoning, text and tool calls). All seven
requests, the overlapping pair included, gave the same reply at 1 and at 2 sessions.

**A short request during a long prompt:**

| | `--sessions 1` | `--sessions 2` |
|---|---|---|
| The short request's first token | 5.83–5.89 s (queued 5.1 s) | 1.10–1.13 s |
| The bound: one call plus its own prompt alone | | 1.51–1.61 s |
| The long request's first token | 8.30–8.36 s | 9.27–9.32 s |
| The short request's decode | 86.6–87.7 tok/s | 6.6–6.7 tok/s |

- With one session the short request waits for the whole prompt. With two it starts after the call in flight.
- The long prompt pays about 1 s: the short prompt (0.6 s) and the short request's decode cycles between its calls.
- **A request decoding beside a long prompt gets one draft-and-verify cycle per prefill call**, about 2.3 tokens
  every 0.9 s. Its 32 tokens took 4.7 s. Section 9 gives this to C6: a prompt's calls split into layer groups,
  with a decode round between them, so that no decoder waits more than a target (Gufo's: 250 ms). Until then,
  the engine could run several cycles per call, which slows the prompt by about 30 ms per cycle.

### 14.4 Measured: the agent pattern (`tools/concurrent_bench.py`, as in 13.4)

The same bench as C0's baselines (13.4): users of a coding agent, 6 turns each, a side request after every turn
and the next turn 0.1 s later, greedy, at most 512 tokens a reply. One server start per run, Qwen4 `UD-Q4_K_XL`.

**1 user:**

| | `--sessions 2` | `--sessions 1`, same day | `--sessions 1`, C0 (13.4) | Gufo at 616aafff (13.4) |
|---|---|---|---|---|
| Later turns: decode median | 69.1 | 81.2 | 81.9 | 81.2 |
| Later turns: first token median (p90) | 1.52 s (1.71) | 2.75 s (2.89) | 2.73 s (2.85) | 1.14 s (1.30) |
| Their prompts reused | 81% | 78% | 78% | 83% |
| Side requests: first token median | 0.22 s | 0.26 s | 0.25 s | 0.01 s |
| Total tok/s | 55.0 | 51.6 | 52.0 | 67.5 |

- **Each stream keeps its session.** Every side request ran on session 1 and every turn on session 0. Each turn
  resumed from the checkpoint before the last call of the turn before (on the 256-token grid; the reply comes back
  without its reasoning, so the state after it is not the conversation's).
- **A later turn's 1.52 s:**
  - 0.09–0.19 s in the queue: the side request's prompt call was in flight when the turn arrived;
  - about 1.2 s for its own 1,600–3,300 new tokens;
  - one or two of the side request's draft-and-verify cycles between its calls.
- **Against Gufo's 1.14 s:**
  - Gufo reuses 2% more of each prompt (about 280 tokens, 0.12 s here).
  - Its side requests start from its cache and take almost nothing from the turn.
  - Without those two, tinyllm's turn would take about 1.2 s, its own prefill.
- **The turns decode at 69.1 tok/s, not 81:** the side request decodes beside the turn, one cycle each per round,
  and takes 47 tokens at about 19 tok/s.

**2 users:**

| | `--sessions 2` | `--sessions 1`, C0 (13.4) | Gufo at 616aafff (13.4) |
|---|---|---|---|
| Later turns: decode median | 22.7 | 76.1 | 41.9 |
| Later turns: first token median (p90) | 6.21 s (18.05) | 18.67 s (25.84) | 0.98 s (1.37) |
| Their prompts reused | 48% | 3% | 83% |
| Side requests: first token median | 0.31 s | 10.27 s | 0.04 s |
| Total tok/s | 33.3 | 33.3 | 83.0 |

- **Two sessions are too few here.** Two users make four streams: two conversations and their side requests.
  - A side request that finds no free session of its own takes the session idle longest, often a conversation's.
    That turn then runs its whole prompt again: 4 of 10 later turns reused nothing.
  - Requests wait for a free session: up to 12.3 s in the queue.
  - The total is C0's.
- At the native context a session's tensors take 26.2 GiB. After two there are 19 GiB left, so a third does not
  fit. More sessions need the memory backed on demand (14.5).

**The C1 criteria so far** (before step 3; 14.7 has them after it):

| Criterion (section 9) | Status |
|---|---|
| `--sessions 1`: section 7's proof | its programs load from Qwen4's saved set (38 programs, same key); the replay of main's request lines is still to run |
| A side request leaves the conversation's state intact | met: 1 user above, and the probe (14.2) |
| One request alone within 3% of `--sessions 1` | met: 0.4% in one process; 0.8–3.2% between server starts (14.3) |
| A short request during a 20,000-token prompt: at most one call plus its own prompt | met: 1.10–1.13 s against 1.51–1.61 s (14.3) |
| The oldest session reaches 1,048,576 | each of the two sessions has its full native context; a third does not fit (14.5) |
| Later turns' first token at or below Gufo's | not met: 1.52 s against 1.14 s at 1 user; 6.21 s against 0.98 s at 2 users |

### 14.5 Memory backed on demand: more sessions at the native context

At the native context a session's tensors take 26.2 GiB, so two sessions fit (14.4). The attention caches and the
indexer's keys are 26.1 GiB of that, and an agent's conversation reaches a few thousand to a few tens of thousands of
positions. Step 3 backs those caches with memory as a session's positions grow (13.2's mechanism).

**Regions** (`tinyllm.sessions.regions`):
- Each session's `cache_kv` and `cache_kg` (22 tensors: the 10 attention blocks' and the MTP block's) is a region:
  address space reserved for all 1,048,576 positions, wrapped in one tinygrad buffer.
- A cache's positions are not its outermost axis. `cache_kv` is (keys and values, rows, KV heads, positions, head
  dim), so each index of the axes before the positions is one contiguous range: 4 ranges of 512 MiB a cache, one
  of 256 MiB for the indexer's keys. Backing positions 0 to n backs the start of every range, with KFD's allocation
  at a fixed address, in 2 MiB pieces.
- New positions are zeroed as they are backed, so a session's caches hold what a new session's zeros hold. One
  program per session zeroes its 22 regions at a bound position (a TinyJit, captured when the sessions are made).
  Zeroing the regions one by one cost a tinygrad schedule each: 200–250 ms a step in the server. The program takes
  about 12 ms, 5.5 ms of it on the host, and 6–14 ms a step in the server.
- The indexer's block keys (`cache_blk`) have their positions on the last axis, in ranges of 1 MiB, and are held
  whole. With the DeltaNet state, a session holds 1.44 GiB besides its regions.
- The first session's caches become regions too: making the sessions frees the runner's own 24.2 GiB.
- `tools/regions_probe.py`, at Qwen4's shapes: a zeroing writes its positions only; positions written, given back
  and backed again read zero; backing 16,384 positions of a `cache_kv` region takes 1.1 ms with its zeroing and
  262,144 take 14.7 ms; releasing a million positions takes 5 ms. A region reads as fast as an ordinary buffer: a
  sum over 262,144 positions took 34.6–39.4 ms against 32.1–36.0 ms.

**No kernel reaches an unbacked position.** The kernels that take these caches, from the sources:

| Kernel | Does | Reaches |
|---|---|---|
| tinygrad's cache stores (2 to 4 a program) | write keys, values and indexer keys | the call's rows, a padded call's padding rows too |
| `qsa_block_keys` | reads the indexer's keys | the end of the last block of 4 positions the call fills |
| `qsa_attention`, `qsa_attention_group` | read keys and values | positions up to the row's own, or 0 |

- Before every call a session is backed to its position (or its held tokens, if further), plus the call, plus two
  calls more (`SessionRunner.reach`). A call past what is backed is refused (`SessionRunner._guard`).
- **The check at start.** A captured program is encoded already: its calls are command buffers. Each kernel's
  arguments are a slice of its batch's `kernargs` buffer, and the kernel's dispatch points at that slice. Its
  buffers' addresses are 8-byte words in argument order. Kernels with the same arguments share a slice: Qwen4's
  prefill program has 2,960 kernels and 1,719 slices. `tinyllm.sessions.kernels` reads this for every program.
  - In Qwen4's 38 programs only `qsa_attention`, `qsa_attention_group` and `qsa_block_keys` read the 22 caches.
  - The stores write them.
  - No copy takes them.

  `places` refuses a start where any other kernel reads them or a copy takes them. The check fails closed: a word
  of a program that reaches one of the caches and is not a kernel's argument (a copy's address, an address with an
  offset added) refuses the start, as does a cache the program holds that no word reaches, or a program the reading
  does not fit (not one dispatch a kernel). It takes 0.7–0.9 s.

**The pool** (`tinyllm.sessions.Pool`; the engine decides who gives positions up):
- **The budget** is the memory available once the sessions are made, less 8 GiB left free (as the start guard
  leaves it), the checkpoint slots the sessions have yet to make, and the n-gram layer's host slots (one a position
  up to the native context, shared by the sessions: 1.13 GiB, committed as positions are first reached). With 4
  sessions it is 55.4 GiB, 2.35 million positions at 24.75 KiB each.
- Positions are backed in steps of 16,384 (396 MiB). Every backing also checks that the machine's free memory, which
  other programs share, stays above the 8 GiB.
- **A request starts** when its session can back its prompt, its `max_tokens` up to 8,192, and two calls. Before
  each step, its session is backed as far as that step can reach.
- **When the pool is short:**
  - Idle sessions give their positions up, the one idle longest first, and forget their conversations.
  - A waiting request, or a running one that is not the oldest, waits for that. It does not take from a running
    request.
  - **The oldest running request takes the positions of younger running requests, the youngest first. They end
    with an error** (finish reason `error`, "its session's memory went to an older request"). If the oldest is still
    short (the machine's own memory), it ends with an error too.
  - A waiting request that cannot fit with nothing running ends with an error.

  These rules are tested with fake regions (`tests/test_sessions.py`), and on the GPU by `tools/pool_probe.py`:
  two sessions, greedy requests of code, the budget lowered to three steps (1.16 GiB) after each request ran alone.
  - A (28,508 tokens, 400 out) started, then B (6,000 tokens, 2,000 out) on the other session. When A's decoding
    reached a third step, B ended with the error after 160 tokens, the first 160 of its own alone. A gave its
    tokens alone.
  - D (20,000 tokens) then took the idle session that held A: it gave its 49,152 positions up, and D gave its
    tokens alone.
  - A again started from nothing (0 reused) on the session D left idle, and gave its tokens alone.

  None of the runs below ran short.

**Measured, Qwen4 `UD-Q4_K_XL`:**
- **`tools/sessions_probe.py` on regions:** the same results as 14.2. Every turn taking turns gave the tokens it gave
  alone, with the same reuse (5,018 of 5,029 and 2,911 of 2,923; resumes at 4,864 and 2,560), and A matched on
  both sessions and on today's runner. Making the first session freed 24.2 GiB (45.9 to 70.1 GiB available).
- **Prefill in one process**, three code prompts of about 19,000 tokens from scratch, medians of six:

  | | tok/s |
  |---|---|
  | today's engine, the runner's own buffers | 2,374 |
  | today's engine on session 0 (regions) | 2,365 (−0.4%) |
  | the sessions' engine with the pool, a call a step (4 sessions) | 2,352 (−0.9%) |

- **`tools/sessions_bench.py` through `tinyllm serve --sessions 4`** (14.3's run, on regions): every reply hashes
  as with `--sessions 1` and 2. Alone, the long prompts' first token median is 8.44 s (8.36 s with one session,
  +1.0%) and decode 77.1 tok/s (77.5, −0.5%). The short request 4 s into a long prompt got its first token in
  1.08 s, against the bound of 1.51 s.
- **The agent bench** (13.4's, one server start per run):

  | Users | Sessions | Later turns: first token median (p90) | Their prompts reused | Side requests: first token median | Later turns: decode median | Total tok/s |
  |---|---|---|---|---|---|---|
  | 2 | 2 (14.4) | 6.21 s (18.05) | 48% | 0.31 s | 22.7 | 33.3 |
  | 2 | 4 | 1.74 s (1.97) | 81% | 0.27 s | 26.8 | 54.7 |
  | 2 | 8 | 1.66 s (1.83) | 81% | 0.27 s | 26.9 | 55.6 |
  | 4 | 4 | 9.57 s (19.80) | 28% | 0.93 s | 13.7 | 45.1 |
  | 4 | 8 | 1.84 s (3.72) | 80% | 0.34 s | 16.2 | 62.2 |
  | 8 | 8 | 15.43 s (27.82) | 25% | 8.13 s | 5.8 | 44.2 |
  | 8 | 16 | 2.29 s (4.95) | 80% | 0.47 s | 6.6 | 58.9 |

  C0 (`--sessions 1`, 13.4): 18.67, 36.74 and 73.54 s at 2, 4 and 8 users, nothing reused, 33.3–40.8 tok/s in total.
  Gufo at 616aafff (13.4): 0.98, 1.29 and 5.48 s, 81–83% reused, 83.0, 98.7 and 122.1 tok/s in total.

  - **A session per stream.** A user makes two streams, the conversation and its side requests. With a session for
    each, every later turn finds its conversation: 80–81% reused, as Gufo. With fewer (4 users on 4 sessions, 8 on 8),
    side requests take conversations' sessions and the turns run their prompts again.
  - **Why Gufo reuses with fewer sessions than streams.** Gufo keeps checkpoints of conversations in a cache in host
    RAM (by default half the RAM available when the model loads, up to 32 GiB; its `docs/cache.md`) and restores
    one into any session. Here a session's caches are the only copy of its conversation: a stream that takes another
    stream's session ends that conversation's reuse, whichever session the engine picks. More sessions are the
    remedy here, and with regions an idle one costs its 1.44 GiB and the positions it holds.
  - **16 sessions for 8 users** (budget 31.5 GiB, 1.34 million positions; made in 48.9 s, 40 s of it relinking the
    programs): 80% reused, and the later turns' first token median is 2.29 s, against Gufo's 5.48 s at 8 users
    on its 8 sessions (one run each). The first turns' median is 6.43 s: eight 5,751-token prompts at once.
  - **A later turn's first token** is 1.66 s at 2 users and 1.84 s at 4, against Gufo's 0.98 and 1.29. Its own new
    tokens prefill at a median 2,130 tok/s here (the engine's own count, over 1,600–3,300 new tokens). Gufo prefills
    this model at about 3,300 tok/s (docs/05, `gufo bench` at depth 0). And while a turn prefills, the other streams'
    decode cycles take turns with its calls.
  - **The total is one stream's rate, shared:** 55–62 tok/s, about as much as one request alone. Gufo runs its
    requests' rows together, and its total grows with the users. That is C3's batching.
  - The 4-session runs ran before the zeroing program (200–250 ms a backing step, 5 and 7 steps a run).

**The oldest session at 1,048,576.** `tools/yarn_needle.py` through `tinyllm serve --sessions 4`, as in docs/05
(section 14: `--native 1048576 --first 0.5 --total 1000000`). Two turns of one greedy conversation of llama.cpp's
sources, with passphrases planted in comments:
- **Turn 1:** 485,563 tokens. Before it started, its session backed 491,520 positions (11.9 GiB) in 324 ms. Prefill
  ran at 1,512 tok/s, and both passphrases came back right.
- **Turn 2:** 1,036,178 tokens, 485,376 of them reused. Its session backed all 1,048,576 positions in 380 ms (the
  prompt, 96 tokens and two calls, in whole steps; 25.9 GiB held by the four sessions). Prefill ran at 811 tok/s
  over the 550,802 new tokens, about main's rate at that depth (825 tok/s from 524,288 to 1,046,528 positions,
  docs/05's depth bench). All three passphrases came back right, in order.
- The lowest available memory was 36.8 GiB, about 2 GiB below what the regions, the checkpoint slots and the n-gram
  layer's host slots account for (38.9 GiB). Nothing else grows with a session's positions: one 244,830-token
  request through the sessions' engine in one process, its text tokenized beforehand, lowered the available memory
  by 6.03 GiB, of which 5.80 GiB were the regions it backed and 0.26 GiB shared pages, the n-gram slots of those
  positions. The 2 GiB are not traced; the server's handling of a 4 MB request is the part that run left out. The
  budget counts the n-gram slots since, and every backing checks the machine's free memory, so the pool never backs
  positions into the last 8 GiB.

### 14.6 Section 7's proof: `--sessions 1` replays main

`tools/agent_bench.py` (8 greedy requests, prompts of 4.3k–22.8k tokens) through `tinyllm serve` with its default
arguments, from main (bba8ff8) and from this branch, one server start each, with a copy of main's saved programs:

| Model | Request lines | Programs | Prefill, per-request median | Decode, per-request median |
|---|---|---|---|---|
| Qwen4 `UD-Q4_K_XL` | identical in every logged count | main's set loaded by both (ready 4.5 s) | 2,169 tok/s (main 2,167) | 82.45 tok/s (main 81.20) |
| Flash-Next `UD-Q4_K_XL` | identical in every logged count | main's set loaded by both (ready 19.5 s, the branch 18.0 s) | 1,143 tok/s (main 1,136) | 57.25 tok/s (main 57.05) |

The counts compared are each request's finish, prompt, reused, output and copied tokens, cycles and accepted
drafts.

- **Flash-Next starts that did not load, on main too.** Some starts log "programs not loaded: BlockingIOError:
  [Errno 11] Resource temporarily unavailable" and compile the programs instead (15 minutes). The branch's first two
  replays did; their request lines were identical too. 18 starts in all, each with a copy of main's set:

  | Started | Main's code | The branch |
  |---|---|---|
  | within 75 s of a run that took the free memory down to 10–16 GiB | 0 of 1 loaded | 2 of 4 loaded |
  | otherwise | 6 of 6 loaded | 7 of 7 loaded |

  The control: a full replay from main (lowest 15.9 GiB), then a plain start of the branch, which loaded; another
  such replay, then a plain start of main, which did not.
- So it is main's behaviour, not the branch's. Traced since (a session of its own, on main): while the loader
  zero-fills buffers, tinygrad maps a 64 MiB host buffer for the GPU (`Allocator.map`), and KFD's
  `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` for that user-pointer memory returns EAGAIN. The driver does that when the memory
  range changed while it was being mapped, and frees what it allocated. ROCm's library retries such ioctls;
  tinygrad does not. One retry 14 ms later succeeded, and all 38 programs loaded.
- The trigger is not the heavy run alone: in 10 more traced starts from main, none of the 5 straight after a heavy
  replay hit it; the one that did came straight after a CPU test run. What changed the memory range is not traced.
- The loader turns such an error into a rebuild and saves the rebuilt set over the one it could not load
  (`tinyllm.tg.programs`). For a server started by llama-swap straight after another model's heavy run, that is
  a 15-minute start, past its 600 s health timeout.
- **Fixed on main since 137d02e** (`tinyllm.kfd_retry`, installed by `tinyllm.device.configure`, outside the trees
  the program keys hash): a KFD call the driver answers with EAGAIN or EINTR is made again, with pauses of 1 ms
  doubling to 50 ms, for up to 2 s, then raises as before; each retry logs a `tinyllm.kfd` line. With two EAGAINs
  injected into each of three host-memory allocations, Flash-Next loaded all 38 programs; Flash-Next's and Qwen4's
  saved sets load unchanged.
- The two failing kernel tests below were fixed on main too (4576790).

**The GPU tests on this branch** (`pytest -m gpu`, the README's two runs, tinyllm's cache directory moved aside):
- Without Qwen4's file: 64 of 66 pass, among them every golden (Flash-Next `UD-IQ4_XS` and `UD-Q4_K_XL`, the
  development models, the 27B's), the Flash-Next checkpoint and padded-call tests and the program-cache tests.
- The two that fail, `test_kernel_on_the_gpu[linear-rows]` and `[q8-repack]`, fail on main too, before reaching the
  GPU: the test passes `--quick` to `tools/linear_rows_check.py` and `tools/q8_repack_check.py`, which do not take
  it. Run without it, both tools report 0 failures.
- Qwen4's file: 8 of 8, its kernels, both goldens and `test_qwen4_runs_its_own_paths`.

### 14.7 The C1 criteria after step 3

| Criterion (section 9) | Status |
|---|---|
| `--sessions 1`: section 7's proof | met: main's request lines replayed exactly on Qwen4 and Flash-Next, main's sets loaded, every golden passes (14.6) |
| A side request leaves the conversation's state intact | met: the probe on regions (14.5), and every bench above |
| One request alone within 3% of `--sessions 1` | met: in one process 0.4% (14.3); on regions 0.4% (today's engine) and 0.9% (the sessions' engine) below the runner's own buffers; through the server with 4 sessions, prompts 1.0% and decode 0.5% below one session's, every reply the same (14.5) |
| A short request during a 20,000-token prompt: at most one call plus its own prompt | met: 1.10–1.13 s against 1.51–1.61 s (14.3); 1.08 s against 1.51 s with 4 sessions on regions (14.5) |
| The oldest session reaches 1,048,576 | met: 1,036,178 tokens with 4 sessions, all 1,048,576 positions backed, every passphrase right (14.5) |
| Later turns' first token at or below Gufo's | not met at 2 and 4 users: with a session per stream 1.66 s against 0.98 s and 1.84 s against 1.29 s, mostly Gufo's faster prefill; met at 8, one run each: 2.29 s on 16 sessions against Gufo's 5.48 s on 8 (14.5). Gufo's total is twice tinyllm's at 8 users (122.1 against 58.9 tok/s): C3's batching |

## 15. Step C2: sessions on Flash-Next, taking turns

Status: built and measured on branch `c2-sessions`, merged into main on 2026-12-07 (83ebaa5).
`tinyllm serve --sessions N` now serves Qwen3.8-Flash-Next as it serves Qwen4 (section 14), with MTP or the
DFlash2 drafter, and with `dynamic` YaRN a factor per session. The criteria are in 15.9.

### 15.1 What was copied, and what was not touched

- **New files only.** C1's Qwen4 modules were copied for Flash-Next's runner (`UpstreamRunner` over
  `UpstreamSession`), not shared with them, so that a change for one model never moves the other:
  - `tinyllm.sessions.flash`: what a session owns, the check at start, a runner per session, and `build`
    (a copy of `tinyllm.sessions.qwen4`);
  - `tinyllm.sessions.flash_yarn`: a YaRN factor per session (15.3);
  - `tinyllm.sessions.flash_serve`: `tinyllm.server.serve.main`'s Flash-Next path, with the sessions;
  - `tools/flash_sessions_inventory.py`, `tools/flash_sessions_probe.py`, `tools/flash_yarn_sessions.py` and
    `tests/test_sessions_flash.py`.
- **The one change to an existing file** is the dispatch in `tinyllm.server.serve`: more than one session on a
  model that is not Qwen4 goes to `flash_serve`, which refuses everything but Flash-Next. `--sessions 1`, the
  default, runs main's code (15.8). Nothing under `tinyllm.sessions`' C1 modules, `tinyllm.qwen4`, `tinyllm.tg` or
  `tinyllm.runner` changed, so no program key moved: `--sessions N` loads the set `--sessions 1` saved.
- The mechanism is C1's (14.1): each session's own copy of the 38 captured programs, relinked to its buffers and to
  the first session's arenas; the host attributes swapped at a switch; the caches as regions backed as positions
  grow (14.5); the pool and its rules; the engine's one prefill call or one draft-and-verify cycle per step.

**What a session owns** (`tools/flash_sessions_inventory.py`, `UD-Q4_K_XL` with its MTP file). Of 2,950 buffers the
programs hold, 113 tensors are a session's own, 7.8 GiB at the native 262,144 positions:
- the attention caches, indexer keys and block keys of the 12 attention blocks and the MTP block (6.5, 0.81 and
  0.41 GiB);
- the 36 DeltaNet blocks' recurrent state (108 MiB) and the convolution state of those and of the n-gram layer;
- what the MTP block reads of the last verify (`_vh`).

The shared scratch is Qwen4's kind: the verify's rollback buffers, a padded call's copy of the state, the MTP
block's hidden at the last draft, the n-gram rows. The same three kernels read the caches (`qsa_attention`,
`qsa_attention_group`, `qsa_block_keys`), and the check at start (14.5) finds no other. The caches and indexer keys
are 26 regions, 29.25 KiB a position, backed 16,384 positions (468 MiB) at a time. Besides them a session holds
0.5 GiB, and its 8 checkpoint slots (113 MiB each).

**Checkpoint slots made at the start.** The session object makes its slots on first use, one realize per tensor:
584 realizes, about 6 s. A new session's first request waited for them (a side request's first token: 7.8 s in
15.3's first run). `build` now makes every session's slots in one realize: 0.6–1.7 s at the start.

**Memory on `UD-Q4_K_XL`.** After the warm-up, 15.7 GiB are available (the arenas take 5.9 GiB). Making the
sessions frees the first session's caches. With 2 sessions the pool's budget is 13.0 GiB (466,641 positions), and
each further session takes about 1.5 GiB of it (its 0.5 GiB, its slots and its programs' copies): 4.2 GiB with 8
sessions (150,510 positions). 16 do not fit. Gufo refuses more than 3 sessions at this context (13.4).

**The zeroing program's own memory.** The first run with 8 sessions was stopped by the memory watchdog, 40 s into
the agent bench, right after a session's first backing. Available memory logged at each stage of the start showed
each session's first step taking 0.91 GiB, not the 0.46 GiB the pool counts. The rest is C1's zeroing program
(`tinyllm.sessions.regions.Zeroing`):
- each store's source is a zeros tensor of the unit's size, and tinygrad makes it real: one kernel writes the zeros
  to a new buffer, a second copies them into the region;
- the captured program keeps those buffers as its scratch, one step's worth (0.46 GiB on Flash-Next), and its first
  call, before the capture, leaves as much in tinygrad's cache of freed buffers;
- the pool checks the machine's memory before a backing, and the zeroing runs after the check.

Flash-Next's sessions have a zeroing of their own (`flash.Zeroing`): each store reads a zero row one position long,
realized once per shape (a few KiB a session), broadcast along the positions. A store is one kernel; the program and
its first call take no memory (measured on the GPU: 0.000 GiB against 0.133 GiB for the original's two calls at the
test's shapes), and both zero exactly their positions. Qwen4's sessions keep the original, untouched: its 396 MiB a
session are the 2 GiB that 14.5 could not trace with 4 sessions (4 × 396 MiB, and the cache's).

### 15.2 Measured: two sessions (`tools/flash_sessions_probe.py`)

The probe of 14.2: conversations A (greedy) and B (sampled, top-k 20) of three turns each, alone on the first
session, then taking turns call by call on two sessions, then A alone on the second; and A on today's runner fed in
slices of four calls.

| Model, drafting | Result | A second session | A switch | Pool (2 sessions) |
|---|---|---|---|---|
| `UD-Q4_K_XL`, MTP | PASS: every turn the same tokens and reuse as alone (4,865 of 5,029; 2,818 of 2,923; resumes at 4,865 and 2,560) | 0.52 GiB, slots 1.7 s | 26 µs | 14.3 GiB |
| `UD-IQ4_XS`, MTP, 524,288 with `dynamic` YaRN | PASS | 0.92 GiB | 25 µs | 25.4 GiB |
| `UD-IQ4_XS`, DFlash2 drafter | PASS (reuse 5,017 of 5,029 with the drafter) | 5.52 GiB, slots 0.6 s | 24 µs | 27.0 GiB |

In each run nothing outside the sessions' own state changed while they took turns, or only the n-gram reader's
counters.
- The figures are from runs on the committed code, after step 4's zeroing (15.1). Each probe passed before steps 3
  and 4 too, with the same results.
- The YaRN probe's first run had 5.0 GiB less pool (20.4 GiB). That run built its programs in the process (warm-up
  1,105 s against 18.8 s loaded).

### 15.3 YaRN: a factor per session

With `--yarn dynamic` past the native context (docs/04), the factor follows the conversation's length: when a
prompt goes past 262,144 positions, every cached key is rotated again for the new factor
(`tinyllm.tg.yarn.Rotation`). One factor on the session object would let one conversation's length change another's
keys. So each session holds a rotation of its own (`flash_yarn.SessionRotation`, a host attribute swapped at a
switch):
- a change rotates the session's keys at the positions its regions have backed only (past them nothing is backed);
- the rotary tables stay one shared set, and follow the session held (`Tables.follow` after each switch), written
  from a copy kept per factor, the model's own for factor 1.

A CPU test checks that a change rotates the backed positions only, as `rerotated` gives, and that the tables follow
another session back to the model's own bit for bit.

**Through the server** (`tools/flash_yarn_sessions.py`, `UD-IQ4_XS` at `--ctx 524288 --yarn dynamic --sessions 3`,
greedy; on `UD-Q4_K_XL` the warm-up holds whole caches twice the native ones, 7.8 GiB more than at 262,144, where
15.7 GiB are left):
- Turn 1: 137,295 tokens at factor 1, both passphrases right.
- Turn 2: 335,508 tokens, 137,216 of them reused. Its session took factor 2: "the keys of 13 attention layers at
  344,064 positions rotated again in 770 ms" (696 ms in the first run). All three passphrases right; prefill 882
  tok/s.
- A side request on another session (2,490 tokens, 96 out) at factor 1: the same reply, by hash, as the same request
  alone on a fresh server.
- Turn 3 on the first session: no factor change in the log, 335,360 tokens reused, the passphrases right in reverse
  order; first token in 0.71 s.
- All of it ran on the committed code, after step 4. A run before steps 3 and 4 gave the same answers, reuse and
  side-request hash.

### 15.4 The DFlash2 drafter

With `--draft-model`, a session's own are the drafter's cache too: a tensor per drafter layer, in a list
(`session.dflash.cache`; `_Item` makes each a place). It holds position p at index p plus the drafter's window and
block, so its positions axis is not the native context's and its ranges do not end on the 2 MiB a region's must:
it is held whole, 5.04 GiB a session at 262,144 positions. The drafter has no `_vh`, no extended chains and no
copied blocks, and no padded prefill calls (they need the MTP block), so the program that copies a padded call's
state never runs and is not required to be captured.
- On `UD-IQ4_XS` the probe passed (15.2): 5.52 GiB a session.
- On `UD-Q4_K_XL` the drafter's warm-up goes below the 8 GiB floor, on main as on the branch, so it was not run
  there.
- The drafter is slower than MTP on Flash-Next (docs/04), and each session holds its 5 GiB whole: MTP stays the
  default.

### 15.5 Measured: a request alone, and a short one during a long prompt (`tools/sessions_bench.py`)

14.3's run on Flash-Next `UD-Q4_K_XL` (MTP, the server's defaults), port 8011, programs restored from a copy of
main's set, greedy: a short request alone (1,512 prompt tokens), three long ones (19,014–19,491 tokens, 256 out), and
one more long one with a short one (1,685 tokens) sent 4 s into its prompt.

**A request alone.** Two pairs of server starts; the prompt rate is the median of the three long requests, measured
by the client from each request's start to its first token:

| Pair | `--sessions 1` | `--sessions 2` | Gap |
|---|---|---|---|
| 1 (1 first) | 1,286 tok/s | 1,271 tok/s | 1.2% |
| 2 (2 first) | 1,296 tok/s | 1,272 tok/s | 1.9% |
| after 15.1's zeroing | | 1,272 tok/s | |

- Decoding: 47.7 and 49.6 tok/s at 1 session, 48.1, 47.4 and 47.6 at 2 (medians of the three).
- **The same tokens:** every reply was hashed (reasoning, text and tool calls). All six, the overlapping pair's
  included, are the same at 1 and at 2 sessions, in every run.

**A short request during a long prompt:**

| | `--sessions 1` | `--sessions 2` |
|---|---|---|
| The short request's first token | 13.19–13.39 s (queued 11.8–12.1 s) | 1.94–1.95 s |
| The bound: one call plus its own prompt alone | | 2.86 s |
| The long request's first token | 14.69–14.89 s | 16.63–16.70 s |
| The short request's decode | 60.2–60.4 tok/s | 2.8–2.9 tok/s |

- The long prompt pays 1.8 s: the short prompt (1.25 s alone) and the short request's draft-and-verify cycles
  between its calls.
- The short request decodes one cycle per prefill call of the long prompt (1.35 s each), as on Qwen4 (14.3): C6's.

### 15.6 Measured: the agent pattern (`tools/concurrent_bench.py`, as in 13.4)

C0's bench (13.4): users of a coding agent, 6 turns each, a side request after every turn and the next turn 0.1 s
later, greedy, at most 512 tokens a reply. One server start per run, Flash-Next `UD-Q4_K_XL`, the server's defaults
(4 MTP drafts, chains continued by 3, copied blocks of 15, the native 262,144 context).

| Users | Sessions | Later turns: first token median (p90) | Their prompts reused | Side requests: first token median | Later turns: decode median | Total tok/s |
|---|---|---|---|---|---|---|
| 1 | 2 | 3.06 s (3.24) | 81% | 0.48 s | 34.9 | 39.0 |
| 2 | 4 | 3.38 s (6.70) | 81% | 0.60 s | 16.5 | 39.0 |
| 4 | 8 | 3.92 s (22.63) | 59% | 0.86 s | 8.4 | 35.2 |
| 8 | 8 | 48.81 s (95.52) | 9% | 31.63 s | 4.8 | 27.5 |

C0 (`--sessions 1`, 13.4): 6.16, 30.07, 63.50 and 129.92 s at 1, 2, 4 and 8 users; 76% reused alone, nothing from
2 users on; 22.6–35.9 tok/s in total. Gufo at 616aafff (13.4, at `--context 65536`: it refuses more than 3 sessions
at the native context): 2.48, 2.35, 2.62 and 12.23 s, 79–81% reused, 45.4, 54.6, 64.5 and 71.7 tok/s in total.

- **1 user: 3.06 s, against Gufo's 2.48 s on this bench and its 2.7 s on the user's test of 2026-11-28** (tinyllm's
  was 6.9 s there, 6.16 s here in C0). Each later turn ran on session 0 and each side request on session 1. A later
  turn's first token is:
  - 0.39–0.57 s in the queue: the side request's prompt call is in flight when the turn arrives. That call runs 243
    of its 499 tokens: the side session resumes from its checkpoint at 256, on the 256-token grid, because the state
    after the last side request holds that request's reply too;
  - its own 1,452–3,233 new tokens at 1,094–1,209 tok/s (the engine's count), 2.5–2.7 s for the usual 2,700–3,200;
  - the side request's draft-and-verify cycles between its calls.

  Gufo reuses the same share of each turn's prompt (80%). Its side requests start from its cache (0.01 s), so
  nothing waits for them.
- **2 users on 4 sessions:** a session per stream, every turn finds its conversation (81%), 3.38 s against Gufo's
  2.35 s.
- **4 users on 8 sessions:** the budget, 4.1 GiB, is 9 steps of 16,384 positions for 8 sessions. Idle sessions gave
  their positions up 16 times (no request ended with an error), so some turns ran their prompts again: 59% reused,
  p90 22.6 s. The median, 3.92 s, against Gufo's 2.62 s.
- **8 users on 8 sessions:** 16 streams on 8 sessions, as 14.4's 2 users on 2 sessions: side requests take
  conversations' sessions, 45 give-ups, 9% reused, the queue's median 30 s. 48.8 s against C0's 129.9 s and Gufo's
  12.2 s (8 sessions too, but its host-RAM cache restores conversations into any of them, 14.5). 16 sessions do not
  fit on `UD-Q4_K_XL` (15.1).
- **The totals are one stream's, shared** (27.5–39.0 tok/s, Gufo 45.4–71.7): C3–C5's batching.

### 15.7 The oldest session at 262,144

`tools/yarn_needle.py` through `tinyllm serve --sessions 4` on `UD-Q4_K_XL` at the native context (`--native 262144
--first 0.5 --total 246000`): two turns of one greedy conversation of llama.cpp's sources, with passphrases in
comments.
- **Turn 1:** 137,295 tokens, prefill 1,165 tok/s; both passphrases right.
- **Turn 2:** 247,576 tokens, 137,216 of them reused. Its session backed all 262,144 positions in 204 ms (the
  prompt, its 96 tokens out and two calls, in whole steps; 8.7 GiB held by the four sessions). Prefill 967 tok/s over
  the 110,360 new tokens; all three passphrases right, in order.
- The lowest available memory was 9.4 GiB.

### 15.8 Section 7's proof: `--sessions 1` replays main

- **The code.** Against main (1a35e84), the branch adds new files and changes one existing one,
  `tinyllm.server.serve`: the refusal of `--sessions` for models other than Qwen4 becomes the dispatch to
  `flash_serve` (which refuses every model but Flash-Next), and the help text names Flash-Next. With one session,
  both models run main's code: Qwen4 returns before the changed lines, and Flash-Next passes them. Nothing under
  `tinyllm.qwen4`, `tinyllm.tg`, `tinyllm.runner` or C1's `tinyllm.sessions` modules changed, so the program keys
  are main's.
- **The replay.** `tools/agent_bench.py` (8 greedy requests, prompts of 4.3k–22.8k tokens) went through `tinyllm
  serve` with its default arguments, one server start each, from main and from the branch, with copies of main's
  saved programs. The counts compared are each request's finish, prompt, reused, output and copied tokens, cycles
  and accepted drafts.

| Model | Request lines | Programs | Prefill, per-request median | Decode, per-request median |
|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | identical in every logged count, and to C1's four replays (14.6) | main's set loaded by both (ready 17.9 s, the branch 18.2 s) | 1,138 tok/s (main 1,114) | 57.30 tok/s (main 56.45) |
| Qwen4 `UD-Q4_K_XL` | identical to C1's replays of main and of C1's branch (14.6); main's own runs differ from start to start (below) | main's set loaded by both (ready 4.5 s) | 2,156 tok/s (main 2,126) | 82.60 tok/s (main 79.55) |

**Qwen4's replies vary from start to start, on main.** Main's code gave three different sets of request lines in
three starts today: C1's lines once, and lines that differ from the second request on in one start and from the
sixth in another. The branch gave C1's lines in one start; in another, its last request took one cycle more. In all,
4 of 7 Qwen4 replays give C1's lines.
- The programs were loaded from the same saved set each time, greedy, on the same prompts. Flash-Next's six replays
  (C1's four and these two) are all identical.
- So a computation in Qwen4's single-stream path does not give the same result from one start to the next. That is
  main's code, which C2 does not touch; it is not traced here.

**The GPU tests on this branch** (`pytest -m gpu` in five runs, one after another, tinyllm's cache directory moved
aside): all 74 pass.
- The 51 kernel tests, in three runs: 30 in 4 min, 20 in under an hour, and the checkpoint inside a padded call
  alone in 14 min 49 s.
- The 11 AMD goldens (Flash-Next's `UD-IQ4_XS` and `UD-Q4_K_XL` among them, unchanged), the fixed-length chunks,
  the two program tests and the server's SDK checks: 15 in 39 min 34 s.
- Qwen4's 8 (its kernels, its own paths, and its `UD-Q4_K_XL` and `UD-Q8_K_XL` goldens): 25 min 6 s.

### 15.9 The C2 criteria

| Criterion (section 9) | Status |
|---|---|
| `--sessions 1`: section 7's proof | met: main's request lines replayed exactly on Flash-Next, and on Qwen4 as C1 recorded them (main's own Qwen4 replies vary between starts, 15.8); main's sets loaded; Flash-Next's and Qwen4's goldens unchanged, with the rest of the GPU tests (15.8) |
| A side request leaves the conversation's state intact | met: the probe with MTP, with `dynamic` YaRN and with the drafter (15.2); every later turn at 1 and 2 users reused 81% (15.6) |
| One request alone within 3% of `--sessions 1` | met: 1.2% and 1.9% between server starts, every reply the same (15.5) |
| A short request during a 20,000-token prompt: at most one call plus its own prompt | met: 1.94–1.95 s against 2.86 s (15.5) |
| The oldest session reaches 262,144 | met: 247,576 tokens with 4 sessions, all 262,144 positions backed, every passphrase right (15.7) |
| YaRN factor per session (`--yarn`) | met: a conversation took factor 2 on its session; a side request at factor 1 gave the reply it gives alone (15.3) |
| The DFlash2 drafter's state (`--draft-model`) | met on `UD-IQ4_XS` (15.2, 15.4); on `UD-Q4_K_XL` the drafter's warm-up goes below the floor, on main too |
| Later turns' first token at or below Gufo's, and its 2.7 s on the 2026-11-28 test | not met: 3.06 s at 1 user against 2.48 s (and 2.7 s), 3.38 s at 2 users against 2.35 s, 3.92 s at 4 against 2.62 s; at 8 users on the 8 sessions that fit, 48.8 s against 12.2 s (15.6). Halved from C0's 6.16 s at 1 user |

**What stands between the later turns and Gufo's** (15.6), in order of size:
- the turn's own prefill, about 2.5 s for its 2,700–3,200 new tokens at about 1,200 tok/s;
- 0.4 s behind the side request's prompt call, which runs 243 tokens again because the side session resumes from
  the checkpoint on the 256-token grid;
- at 4 and 8 users, the pool: on `UD-Q4_K_XL` 8 sessions are what fits, and a session per stream would need 16.

## 16. Step C3: batched decode on Qwen4

Status: built and measured on branch `c3-batched`, merged into main on 2026-12-07 (4e0fdb2).
`tinyllm serve --sessions N --batch` decodes Qwen4's requests in one call when 3 or more decode at once; fewer take
C1's turns with drafting. The criteria are in 16.8.

### 16.1 What was added, and what was not touched

- **New files only, behind a new switch.**
  - `tinyllm.sessions.qwen4_batch`: the forward of B rows, each row one token of its own session at its own
    position (16.2).
  - `tinyllm.sessions.qwen4_delta`: the DeltaNet blocks of those rows, on kernels of fixed code (16.2).
  - `tinyllm.sessions.qwen4_batch_step`: the programs of 3 to 8 rows with the sampler inside, kept on disk, and a
    step that does each session's host work as a decode step does.
  - `tinyllm.sessions.qwen4_batch_engine`: C1's engine with batched rounds (16.3).
  - `tinyllm.sessions.qwen4_batch_serve`: `tinyllm.sessions.serve`'s Qwen4 server with those programs and that
    engine.
  - `tools/batch_probe.py`, `tools/batch_rows_check.py`, `tools/batch_bench.py`, `tests/test_sessions_batch.py`.
- **The one change to an existing file** is `--batch` and its dispatch in `tinyllm.server.serve`. Without it,
  every path is main's (16.7). Nothing under `tinyllm.qwen4`, `tinyllm.tg`, `tinyllm.runner` or C1's and C2's
  `tinyllm.sessions` modules changed, so the program keys are main's. `--batch` refuses fewer than 3 sessions,
  other models and `--yarn`.

### 16.2 One call for B sessions

**What runs once for all rows, and what runs per session.**
- The B rows go through the model as one sequence of B tokens wherever a row's result depends on that row alone:
  the embedding, the gated residuals, the norms, every projection, the experts and the head. Their weights are read
  once for all the rows (13.5). They take the kernels a verify of B rows takes.
- What reads or writes a session's state runs a row at a time, on that session's tensors at that row's position:
  - the n-gram layer's convolution, its rows hashed on the host and written to the host table's batch slots (past
    the context, one per row);
  - the attention blocks' caches, indexer keys, block keys, selection and attention: the kernels a one-row decode
    runs (`qsa`);
  - each DeltaNet block's convolution state and recurrent step.
- **A session's tensors are the program's inputs** (94 a session): one program of B rows serves any B sessions,
  given their buffers at each call. C1's way, a copy of each program relinked to a session's buffers, takes 0.16 to
  2.1 s for each change of the set of decoding sessions. Passing inputs costs 0.3 ms of host time at 1 row and 2.3
  ms at 8 (752 inputs).
- **The sampler is in the program:** each row's logits and settings are copied out first and sampled by
  `sample_row`, as `decode_sampled` samples one row. The tokens and settings go in, and the samples come out,
  through GPU memory the host maps.

**A program's first two calls never run on a request.** A TinyJit's first call runs its kernels one by one, and its
second records them. Both write the sessions' state with other bits than the replays: the probe's first runs showed
differences of 3e-2 to 1.2e-1 from one-row decoding at one row, all from these calls; replayed, a batched program of
one row gives one-row decoding's logits bit for bit. So the
programs are built at the start on sessions that hold nothing yet, two calls each at position 0, which a prompt's
first call overwrites. They are kept on disk beside Qwen4's own (`tinyllm.tg.programs.Programs`, a directory
"batch"), under Qwen4's key and a hash of their own sources. A start that loads them runs each once on the empty
sessions, so that their memory is allocated before the sessions' positions are counted.

**A row must not depend on its place in the call.** C0 (13.5) found the shared part row-independent at a fixed row
count. The per-session parts were C3's to check, and two faults turned up:
- Each row's own small kernels (rotary, convolutions, norms, gates) had their own ASTs (other offsets, other
  position variables), so BEAM searched each separately. The searches chose other code (FMA contraction), and rows
  rounded apart by 1 ulp. That math now runs once over all the rows, and each row keeps only its copies and the
  custom kernels.
- BEAM may vectorize a kernel over the rows. The rows of one vector then round apart: rows 1 to 3 of a 4-wide
  vector differed from row 0 in the DeltaNet values at 8 rows, and a key head's queries at 2 rows. DeltaNet's
  convolution, norms, gates and step now run on kernels of fixed code (`opts_to_apply=()`, no search) that take the
  rows as a grid dimension (`qwen4_delta`), in float32 as deltafuse's prefill kernels.
- What stays on searched kernels kept the rows alike in every set built so far. A new search could differ, so the
  property belongs to a built set, not to the sources: `tools/batch_rows_check.py` checks a saved set.

**Checked** (`tools/batch_probe.py`, 8 sessions on 8 of tinyllm's sources, prompts of 2.3k–2.9k tokens, fed the text
that follows each, every row count from 2 to 8; `tools/batch_rows_check.py` on the set the server saved):
- a session gives the same logits bit for bit in any row and beside any neighbours;
- two rows of one prompt stay equal at every step, and so do their sessions' 94 tensors;
- the sessions outside a call keep every bit;
- on the served set, all B rows on one prompt for 300 steps of each program from 3 to 8 rows, greedy and sampled
  steps in turn (one uniform number for all rows): every row's samples equal row 0's at every step, and the
  sessions' state is equal afterwards;
- a session going from batched steps to C1's draft-and-verify cycles and back keeps its position, tokens, n-gram
  history and text in order. One-row plain decoding fed the same 1,116 tokens agrees with the next token at 1,113 of
  1,115 steps.

**Against one-row decoding** (decision 3: a batched row may round apart from one row): the largest difference is
3e-2 to 1.9e-1 of the step's largest logit. Greedy tokens agree at 15–16 of 16 steps (7–8 of 8 in the second run),
and the mean negative log-likelihood of the text is level:

| Rows | Greedy agrees (per row) | Mean NLL of the text, batched / one row |
|---|---|---|
| 2 | 15, 16 of 16 | 2.156/2.157, 0.798/0.809 |
| 4 | 15, 15, 16, 16 of 16 | 2.129/2.157, 0.799/0.809, 0.005/0.005, 0.223/0.221 |
| 8 | 15 and 16 × 7 of 16 | 2.191/2.157, 0.798/0.809, 0.006/0.005, 0.226/0.221, 0.781/0.797, 0.421/0.407, 0.005/0.005, 2.775/2.697 |
| 3, 5, 6, 7 | 7–8 of 8 | level likewise (1.686/1.679, 0.900/0.926, ...) |

**A step's time** (the probe, each step waited for; positions 2.3k–2.9k; medians of 40 steps):

| Rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Step, ms | 21.00 | 27.43 | 34.34 | 38.21 | 43.20 | 48.84 | 54.83 | 61.60 |
| Total tok/s | 47.6 | 72.9 | 87.4 | 104.7 | 115.7 | 122.9 | 127.7 | 129.9 |
| Host before the call, ms | 1.81 | 0.85 | 2.43 | 2.67 | 3.12 | 3.49 | 3.60 | 6.82 |
| C0's bound (13.5, at 4k), ms | 18.8 | 26.2 | | 39.8 | | | | 68.4 |

Every count from 3 to 8 is on the fast paths: C0 saw 15 and 33 rows fall off them, but no count up to 8 does.

### 16.3 The scheduler

- **Batched from 3 decoding requests.** Two requests taking turns with drafting total 80 tok/s on the decode bench
  (16.4), more than a batched call of 2 rows (72.9). Three batched total 87–89, more than turns. So a request
  decoding alone, or beside one other, runs C1's path, with its drafts.
- **A round** runs one prefill call, as C1's does, then one batched step of the decoding requests. After a prefill
  call it runs 3 batched steps: in such a round C1 gives each request one draft-and-verify cycle, 2.27 tokens on
  this bench, in about the time 3 batched steps of 4 rows take.
- **More than 8 decoding** take several calls of as even sizes as can be (9: 5 and 4; 16: 8 and 8).
- Requests whose sampling needs the whole row on the host (penalties, logit biases, more candidates than the device
  sampler keeps) take C1's steps beside the batched call. A batched call that fails ends every request in it with an
  error.
- **Drafting after a batched stretch.** A batched step leaves a session as a plain decode step does: its next cycle
  drafts from a hidden that is some steps old, and the MTP block's cache holds no entries for the batched positions.
  The output is unaffected. Cycles beside batched stretches accept 41–46% of their drafts, against 55% in C1's
  turns (16.4); there are few of them.

**Memory and the start.** The six programs take 5.5–5.9 GiB when built and 2.9 GiB when loaded (tinygrad keeps
some of a build's buffers), taken from the sessions' positions: 41.2 GiB with 8 sessions instead of 46.6.
Building them takes 229–325 s at the first start; later starts load them in under a second and run each once.

### 16.4 Measured: N requests decoding at once (`tools/batch_bench.py`)

Each of N clients sends one request after another for 180 s: a code prompt of its own (1.5k–2.8k tokens) asking for
a whole crate back, at most 512 tokens out, greedy. A round's requests start together and the next round starts when
all have ended, so each round has a stretch where all N decode. The stretch total (its tokens over its length) is
what C0's milliseconds against rows predict (13.5, at 4k positions). The wall-clock total also counts the prompts.
One server start per row of runs, Qwen4 `UD-Q4_K_XL`, 8 sessions (C1 at 3 clients: 16 sessions). The batched run
is A2 below, on the committed code; run A, before the last change (16.3's 3 steps after a prefill call), gave 80.1,
101.3 and 132.6 at 2, 4 and 8.

| Clients | `--batch`: stretch total | per-request median | wall clock | C1 (`--sessions N`): stretch total | per-request median | wall clock | C0's prediction | 90% of it |
|---|---|---|---|---|---|---|---|---|
| 2 | 80.7 | 40.5 | 71.1 | 79.4 | 40.0 | 69.9 | 76.4 (38.2) | 68.8 (34.4) |
| 3 | 89.0 | 29.6 | 77.2 | 78.8 | 26.4 | 65.5 | | |
| 4 | 100.9 | 25.2 | 85.9 | 79.6 | 19.8 | 70.3 | 100.6 (25.2) | 90.5 (22.6) |
| 8 | 132.0 | 16.5 | 107.0 | 78.9 | 9.9 | 69.9 | 116.9 (14.6) | 105.2 (13.2) |

- **Two requests take C1's turns** on both servers: 80 tok/s, with drafting (2.27 tokens a cycle, 55% of drafts
  accepted).
- **From 3, one call decodes them all:** the total grows with the rows, as the probe's step times say (16.2), and
  passes C0's prediction at 8 (C0's bound counted attention for 8 sessions as 8 one-row launches, and the rest of a
  step once a session).
- **C1's total stays at one request's rate**, about 79 tok/s at every count: taking turns shares it.
- Every request in a batched stretch decodes at the same rate (16.4–16.6 at 8 clients): the rows advance together.
- The few draft-and-verify cycles beside batched stretches (a round's first or last requests) accept 41–46% of
  their drafts, 1.89–2.05 tokens a cycle (16.3).

### 16.5 Measured: the agent pattern (`tools/concurrent_bench.py`, as in 13.4 and 14.4)

Users of a coding agent, 6 turns each, a side request after every turn and the next turn 0.1 s later, greedy, at
most 512 tokens a reply; 16 sessions, a session per stream. One server start per pair of runs.

| | 4 users, `--batch` | 4 users, C1 | 8 users, `--batch` | 8 users, C1 |
|---|---|---|---|---|
| Later turns: decode median | 18.2 | 16.6 | 8.1 | 6.9 |
| Later turns: first token median (p90) | 1.84 s (2.32) | 1.84 s (3.90) | 2.24 s (3.84) | 2.39 s (4.89) |
| Their prompts reused | 80% | 80% | 79% | 80% |
| Side requests: first token median | 0.28 s | 0.32 s | 0.32 s | 0.45 s |
| Total tok/s | 75.6 | 61.6 | 75.1 | 60.4 |

- **The totals are 23–24% above C1's.** Less than on the decode bench: here the prompts dominate (later turns'
  prompts of 11.5k tokens, 80% reused, the rest fed at about 2,200 tok/s), and while one is fed the decoding requests
  get 3 batched steps a round (16.3).
- **Reuse is unchanged:** a session that decoded in batched steps resumes its conversation as before. Batched steps
  keep each session's tokens, n-gram history and checkpoints as a decode step does (16.2).
- The first turns' first tokens (3.9 s and 6.9 s medians) are their whole prompts behind the other users' prompt
  calls, on both servers.

### 16.6 Measured: a request alone (`tools/sessions_bench.py`)

Three requests one after another, each a 19k-token prompt and 256 tokens out, as in 14.3, the first thing each
server ran after its start. Starts of `--sessions 1` (main's path) and of `--sessions 8 --batch` alternated, the
same afternoon. Each request made the same cycles and accepted the same drafts on every server: a request alone takes
C1's path, the single-stream path in its session.

| Server | Starts | Decode, per-request median | Prompt, per-request median | Cycle, ms (the three requests) |
|---|---|---|---|---|
| `--sessions 1` | 3 | 77.5–77.6 tok/s | 2,281–2,288 tok/s | 28.7, 29.7, 28.7 |
| `--sessions 1`, an earlier start | 1 | 75.9 | 2,260 | 30.0, 30.3, 29.8 |
| `--sessions 8 --batch` | 3 | 75.9–76.3 tok/s | 2,242–2,248 tok/s | 29.2, 30.2, 29.3 |

- **Within 3%:** 1.7% below `--sessions 1` in decode and in the prompt, 0.5 ms a cycle. That is C1's sessions path
  (14.3: 0.8–3.2% between starts); one start of `--sessions 1` itself was 2% slower than its other three.
- A short request 4 s into a long prompt got its first token after 1.11 s on the batch server (the bound, one call
  plus its own prompt: 1.52 s), against 6.05 s with one session.

**After load.** The same three requests after decoding load: 16.4's decode bench on 2 starts, 8 clients decoding for
150–180 s on the others. Starts of `--sessions 8 --batch` and of C1's `--sessions 8` (no batched programs), the last
six interleaved. Again every request made the same cycles and accepted the same drafts.

| After load | Starts | Decode, per-request median | Prompt, per-request median | Cycle, ms (the three requests) |
|---|---|---|---|---|
| `--sessions 8 --batch` | 7 | 76.6–77.1 tok/s | 2,234–2,248 tok/s | 28.9–29.3, 29.9–30.5, 28.8–29.5 |
| `--sessions 8 --batch` | 2 | 71.8–72.0 tok/s | 2,191–2,202 tok/s | 30.8, 32.2, 30.9 |
| C1, `--sessions 8` | 4 | 76.6–77.0 tok/s | 2,222–2,233 tok/s | 28.8–29.7, 30.0–30.3, 28.8–29.0 |
| C1, `--sessions 8` | 1 | 74.4 tok/s | 2,202 tok/s | 30.6, 30.9, 30.4 |

- On 7 of the 9 `--batch` starts a request alone ran as fast as on a fresh start, or slightly faster: within 1.2% of
  `--sessions 1`.
- **On 2 of them every cycle took 1.5–2.5 ms more, and decode was 7% below `--sessions 1`.** The time is the cycles'
  own: the same cycles and drafts, prompts 2% slower too.
- **C1's path shows a slower state too:** 1 of its 5 starts after the same load ran its cycles 0.9–1.7 ms longer than
  its other starts, its prompts at the slow `--batch` starts' 2,200 tok/s, and decoded 3.4% below them. Without
  `--batch` no batched program is loaded or called. So the state is not `--batch`'s. Like `--sessions 1`'s own spread
  between starts (75.9 against 77.5 tok/s), it comes on code main runs.
- The four `--batch` starts measured with the GPU's and CPU's sensors read during the run were all fast: the GPU at
  73–77 °C and 2,519–2,539 MHz, the CPU at about 2.0 GHz during the requests. So were 3 of the 5 without. The
  cause is not traced.

### 16.7 Section 7's proof: the paths without `--batch` are main's

- **The code.** Against main (badd186), the branch's sources, tests and tools add 1,978 lines and remove none.
  Under `tinyllm.qwen4`, `tinyllm.tg`, `tinyllm.runner` and C1's and C2's `tinyllm.sessions` modules the diff is
  empty. The one existing source file changed is `tinyllm.server.serve`: the `--batch` option, its dispatch to
  `qwen4_batch_serve` before C1's, and its refusal for other models. Without `--batch`, every model takes the path
  it took on main. The program keys are main's: every replay below loaded main's saved sets.
- **The replays.** `tools/agent_bench.py` (8 greedy requests, prompts of 4.3k–22.8k tokens) through `tinyllm serve`,
  one server start each, with copies of main's saved programs. The counts compared are each request's finish,
  prompt, reused, output and copied tokens, cycles and accepted drafts.

| Model and sessions | Request lines | Decode, per-request median |
|---|---|---|
| Flash-Next `UD-Q4_K_XL`, one session | identical to main's and C2's (15.8) | 57.05 tok/s (main 56.45, C2 57.30) |
| Flash-Next `UD-Q4_K_XL`, `--sessions 2` | identical to main's, run the same day | 58.30 tok/s (main 57.10) |
| Qwen4 `UD-Q4_K_XL`, `--sessions 2` | identical to main's, run the same day, and to C1's and C2's | 82.50 tok/s (main 82.45) |
| Qwen4 `UD-Q4_K_XL`, one session | C1's and C2's lines but the last request's: 2 copied tokens and 168 cycles, against 7 and 163 | 80.40 tok/s (C2 82.60) |

Qwen4's one-session replies vary from start to start on main (15.8: 4 of 7 replays gave C1's lines, one differed in
its last request by a cycle). This one differs in its last request too. That path's code is main's, untouched here.

**The GPU tests on this branch** (`pytest -m gpu` in runs one after another, tinyllm's cache directory moved aside,
as in 15.8): all 74 pass.
- The 51 kernel tests: 30 in 4 min; the checkpoint inside a padded call alone in 14 min 48 s; the other 20 in a run
  whose list held that test again, which the run's hour cut off after the 20 had passed.
- The 11 AMD goldens (Flash-Next's `UD-IQ4_XS` and `UD-Q4_K_XL` among them, unchanged), the fixed-length chunks,
  the two program tests and the server's SDK checks: 15 in 41 min 47 s.
- Qwen4's 8 (its kernels, its own paths, and its `UD-Q4_K_XL` and `UD-Q8_K_XL` goldens): 25 min 36 s.
- The CPU tests (302 pass, one is skipped), `ruff` and `mypy` pass.

### 16.8 The C3 criteria

| Criterion (section 9) | Status |
|---|---|
| Totals and per-request medians at 2, 4 and 8 sessions within 90% of C0's prediction | met: 80.7 and 40.5 at 2 (targets 68.8 and 34.4), 100.9 and 25.2 at 4 (90.5 and 22.6), 132.0 and 16.5 at 8 (105.2 and 13.2); at 2 by C1's turns, which the scheduler keeps there (16.3, 16.4) |
| Never below C1's total at the same occupancy | met: on the decode bench 80.7, 89.0, 100.9 and 132.0 against 79.4, 78.8, 79.6 and 78.9 at 2, 3, 4 and 8 (wall clock 71.1, 77.2, 85.9 and 107.0 against 69.9, 65.5, 70.3 and 69.9); on the agent pattern 75.6 and 75.1 against 61.6 and 60.4 at 4 and 8 users (16.4, 16.5) |
| The scheduler picks batched decoding or C1's turns, whichever gives the larger total | met: turns for 1 and 2 decoding (80 tok/s against 72.9 batched at 2), one call from 3 (87–89 against 79) (16.2–16.4) |
| Outputs as decision 3 says | met, as decided (a): a request's text may depend on how many requests decode beside it, not on its row or its neighbours (bit for bit at every row count, on the served set too); against one row, greedy tokens agree at 15–16 of 16 steps and the text's NLL is level (16.2) |
| One session within 3% of `--sessions 1` | met: 1.7% below on fresh starts; after decoding load, 7 of 9 starts within 1.2%, while 2 ran 7% below, each cycle 1.5–2.5 ms longer. C1's path without `--batch` slowed likewise on 1 of 5 starts after the same load (3.4%), so the slow state is not `--batch`'s; its cause is not traced (16.6) |
| Without `--batch`: section 7's proof | met: no change under the models', `tg`'s, `runner`'s or C1's and C2's modules; main's request lines replayed on Flash-Next and on Qwen4 with 2 sessions; main's sets loaded; the 74 GPU tests pass, the goldens among them (16.7) |

**Left as they were** (C1 and C2 reported them): Qwen4's `regions.Zeroing` holds 396 MiB the pool does not count,
and Qwen4's one-session replies vary from start to start on main (16.7).

## 17. Step C4: batched draft and verify on Qwen4

Status: built and measured on branch `c4-batched-verify`, merged into main on 2026-12-08 (36c1032). `tinyllm serve
--sessions N --batch-verify` runs Qwen4's decoding requests in batched draft-and-verify cycles when 2 or more decode
at once; a request alone takes C1's cycles. Checked on Qwen4 `UD-Q4_K_XL`; `UD-Q8_K_XL` comes in the last pass
(section 9). The criteria are in 17.9.

### 17.1 What was added, and what was not touched

- **New files only, behind a new switch.**
  - `tinyllm.sessions.qwen4_verify`: R rows of each of B sessions through the model (the verify), and the MTP
    block's drafts for B sessions (17.2).
  - `tinyllm.sessions.qwen4_verify_step`: the draft and verify programs of 2 to 8 sessions, kept on disk, and a
    cycle that does each session's host work as a one-session cycle does.
  - `tinyllm.sessions.qwen4_verify_engine`: C1's engine with batched cycles (17.3).
  - `tinyllm.sessions.qwen4_verify_serve`: C3's server with these programs and this engine.
  - `tinyllm.sessions.rows_alike`: the search restriction the programs are built under (17.4).
  - `tools/verify_probe.py`, `tools/verify_batch_rows_check.py`, `tests/test_sessions_verify.py`.
- **C3's modules are used as they are:** `qwen4_batch` (the per-session state, the n-gram slots, the head) and
  `qwen4_delta` (the DeltaNet kernels of fixed code). Nothing in them changed.
- **The one change to an existing file** is `--batch-verify` and its dispatch in `tinyllm.server.serve`; it and
  `--batch` exclude each other. Without it every path is main's (17.8).

### 17.2 One cycle for B sessions

A cycle of B sessions runs two programs, as a one-session cycle with the n-gram layer does
(`UpstreamSession.speculate`):
- **The draft program:** the MTP block's catch-up over each session's previous verify rows (its cache written for
  all of them, the feed-forward for the last accepted row), then K - 1 steps of one row a session. Each draft is
  the draft head's most likely token; the head is read once for all the sessions.
- **The host,** between the two: each session's verify rows (its last token and its K drafts) go into its n-gram
  history, and their n-gram rows into the host table's slots.
- **The verify program:** each session's K + 1 rows through the model, sampled in the program with each row's own
  settings, the accepted drafts counted, and each session's state written as after its accepted rows:
  - DeltaNet's recurrent states replayed over the accepted rows only, on C3's kernels of fixed code;
  - the convolution windows (DeltaNet and n-gram) after the accepted rows;
  - what the MTP block reads of the verify (`_vh`).
  Nothing is restored later and no buffer outlives the call, so a session can leave the batch after any cycle.

What runs once for all the rows and what runs per session is as in C3 (16.2): the embedding, gated residuals,
norms, projections, experts and head for all B(K + 1) rows; the caches, indexer, attention, DeltaNet and n-gram
convolutions per session on that session's tensors. A session's tensors are the programs' inputs, so one program
serves any B sessions.

**Drafts are exact, not speculative sampling.** A sampled request accepts a draft when its own sample at the row
before is that token. Its text has the distribution it would have alone, with fewer drafts accepted than C1's
speculative sampling.

**Not in batched cycles:** copied blocks, and chains continued when the draft head is sure (`--extend`). Section 9
listed copied blocks for C4; a request takes both only while it decodes alone, on C1's cycles.

**Padding to the matrix-core kernels.** Over 8 rows, a row count that is not a multiple of 16 sends every quantized
projection and the head to tinygrad's decode kernel with one row a wave, each row reading the weights again (C0
found 15 and 33 rows slow, 13.5). So the shared part runs on the next multiple of 16, the extra rows copies of the
last real row (a copy routes to the same experts), and what touches a session reads its real rows only. With two
drafts (`tools/verify_probe.py`, prompts of 2.3k–2.8k tokens):

| Sessions | Verify rows | Verify, ms (before) | Verify, ms (padded) | Total tok/s (before) | Total tok/s (padded) |
|---|---|---|---|---|---|
| 4 | 12 | 162.65 | 65.34 | 52.0 | 118.4 |
| 8 | 24 | 304.56 | 100.92 | 57.9 | 158.4 |

**Memory and the start.** The 14 programs take 12.2 GiB when built and 5.3 GiB when loaded, taken from the
sessions' positions: 41.4 GiB with 8 sessions. Building them takes 445–588 s at the first start; later starts load
them in about 9 s and run each once on the empty sessions. Their key is Qwen4's program key and a hash of the
code they are made from (`qwen4_batch`, `qwen4_delta`, `qwen4_verify`, `rows_alike`): their syntax trees, so that
an edited note does not rebuild them.

### 17.3 The draft count by occupancy, and the scheduler

Each draft adds B rows to the verify and B rows to the draft program. The verify's cost grows with its rows (the
experts read, 13.5), so the draft count that gives the largest total falls as sessions are added. Measured with
`tools/verify_probe.py` (prompts of 2.3k–2.8k tokens, then the text that follows each, greedy), total tok/s:

| Sessions | 1 draft | 2 drafts | 3 drafts |
|---|---|---|---|
| 2 | 93.8 | 92.3 | 81.5 |
| 3 | 106.2 | 98.1 | |
| 4 | 127.2 | 118.4 | 109.1 |
| 5 | 124.8 | 131.7 | |
| 6 | 142.0 | 139.4 | |
| 7 | 148.9 | 145.5 | |
| 8 | 159.6 | 158.4 | 145.0 |

- **`DRAFTS`:** one draft a session at 2–4 and 6–8 sessions, two at 5. At 5, two drafts make 15 verify rows,
  padded to 16; one makes 10, padded to 16 too, so the second draft costs almost nothing there.
- C3's batched plain decoding on the same probe: 72.9, 87.4, 104.7, 115.7, 122.9, 127.7 and 129.9 at 2 to 8 rows.
  One draft beats it at every count, so the batched cycles start at 2 requests (C3: 3).
- **A round** runs one prefill call, as C1's does, then one batched cycle of the decoding requests; more than 8
  decoding take several cycles of as even sizes as can be. A request alone, requests whose sampling needs the whole
  row on the host, and a request near the end of the context take C1's cycles. A cycle that fails ends every request
  in it with an error.

### 17.4 Rows alike

Decision 3 (a): a request's text may depend on how many requests decode beside it, not on its place in the call or
on its neighbours. Two checks, on the set the server loads:
- **`tools/verify_probe.py`:** a session moved to another place, beside sessions on other prompts, must give the same
  samples bit for bit at every call; sessions outside a call keep every bit.
- **`tools/verify_batch_rows_check.py`:** for each count, all sessions on one prompt, 150 cycles, greedy and sampled
  in turn (one uniform number a row): every session's samples and accepted count must equal session 0's at every
  cycle, and the sessions' state must be equal afterwards. Then a session goes between batched cycles and C1's and
  back, its position, history and text in order.

What they found, and what was changed:
- **The sampler.** With `sample_row` on each row, the first row's log-sum-exp came out 1 ulp apart from the other
  rows' at 6 sessions. The verify now takes the log-sum-exp and the draw of all its rows in one kernel each
  (`_sample_rows`); only the top-k, a custom kernel and exact, runs a row at a time. The cycles became slightly
  faster (60.8 against 63.4 ms at 8 sessions).
- **What a verify leaves.** The catch-up reads all 6 rows of a session's `_vh` (as C1's does); a verify of R rows
  rewrites R of them, and the rest is what the session's earlier cycles left. So what a session's MTP block holds
  depends on its own history (allowed), and the rows check runs its counts from the most sessions down, so that the
  sessions of a count share their history.
- **The search.** C3 found BEAM vectorizing a kernel over its rows (16.2). The sets are built inside `rows_alike()`,
  which keeps no candidate that vectorizes an output axis. A set built with it ran its cycles no slower than one built
  without (34.2 and 34.1 ms at 2 sessions, 62.9 and 65.3 at 8), and no finding above changed with it. Kernels left
  to tinygrad's heuristics are not filtered: a set's rows being alike is a property of the set, checked on it.

**On the served set** (one draft at 2–4 and 6–8 sessions, two at 5): both checks pass at every count. The probe
moved sessions at 2 to 8; the rows check ran 150 cycles of each count; the back and forth kept session 0's
position, history and text in order over 1,290 tokens, and one-row plain decoding fed the same tokens agrees with
the next token at 1,288 of 1,289 steps.

**Open: two drafts at 3 sessions,** which `DRAFTS` does not use. It fails both checks from the first cycle: in the
rows check the draft rows of sessions 1 and 2 differ from session 0's by up to 3.4e-3 in their logits (the first
row is equal); in the probe a moved session's log-sum-exp and candidates differ, its tokens do not. The cause is
not found. Two drafts pass at 4 to 8 sessions (the probe) and at 5 (both checks); three pass at 2, 4 and 8 (the
probe).

### 17.5 Measured: N requests decoding at once (`tools/batch_bench.py`, as in 16.4)

The same bench as 16.4: each of N clients sends one request after another for 180 s, a code prompt of its own
(1.5k–2.8k tokens), at most 512 tokens out, greedy. One server start, `--sessions 8 --batch-verify`, Qwen4
`UD-Q4_K_XL`, on a set the rows check had passed. C3's and C1's columns are 16.4's.

| Clients | `--batch-verify`: stretch total | per-request median | wall clock | C3 (`--batch`): stretch total | per-request median | wall clock | C1: stretch total | C0's prediction |
|---|---|---|---|---|---|---|---|---|
| 2 | 94.8 | 47.3 | 81.1 | 80.7 | 40.5 | 71.1 | 79.4 | 76.4 (38.2) |
| 3 | 115.0 | 38.3 | 96.1 | 89.0 | 29.6 | 77.2 | 78.8 | |
| 4 | 131.8 | 33.0 | 107.3 | 100.9 | 25.2 | 85.9 | 79.6 | 100.6 (25.2) |
| 8 | 169.9 | 21.3 | 131.4 | 132.0 | 16.5 | 107.0 | 78.9 | 116.9 (14.6) |

- **Above C3 at every count:** by 17% at 2 (C3 takes C1's turns there), 29% at 3, 31% at 4 and 29% at 8; the wall
  clock, which counts the prompts too, by 14–25%.
- **Above C0's prediction** for plain batched decoding by 24%, 31% and 45% at 2, 4 and 8: the drafts are where the
  rest comes from.
- 84–85% of the drafts are accepted, 1.84–1.86 tokens a cycle (one draft a session; two at 5 sessions, which this
  bench did not run).
- Every request in a stretch decodes at about the same rate (20.1–22.2 tok/s at 8 clients): the sessions advance
  together.

### 17.6 Measured: the agent pattern (`tools/concurrent_bench.py`, as in 13.4, 14.5 and 16.5)

Users of a coding agent, 6 turns each, a side request after every turn and the next turn 0.1 s later, greedy, at
most 512 tokens a reply; 16 sessions, a session per stream. One server start for the three runs, on a set the rows
check had passed.

| | 2 users | 4 users | 8 users |
|---|---|---|---|
| Later turns: decode median | 34.2 | 20.6 | 11.6 |
| Later turns: first token median (p90) | 1.74 s (2.10) | 1.70 s (2.30) | 1.89 s (3.07) |
| Their prompts reused | 79% | 79% | 80% |
| Side requests: first token median | 0.29 s | 0.31 s | 0.35 s |
| Total tok/s | 66.1 | 82.8 | 88.2 |
| C3 (16.5): decode median, first token, total | | 18.2, 1.84 s, 75.6 | 8.1, 2.24 s, 75.1 |
| C1 (14.5): decode median, first token, total | 26.9, 1.66 s, 55.6 | 16.2, 1.84 s, 62.2 | 6.6, 2.29 s, 58.9 |
| Gufo at 616aafff (13.4): decode median, first token, total | 41.9, 0.98 s, 83.0 | 25.0, 1.29 s, 98.7 | 17.9, 5.48 s, 122.1 |

An earlier start at 2 and 4 users, on a set built at that start from the same code (not rows-checked), gave 62.1
and 79.2 tok/s in total, 33.5 and 20.3 tok/s decode medians, 1.99 and 1.78 s first tokens.

- **Above C3:** 10% at 4 users and 17% at 8 in total, and the later turns decode 13% and 43% faster.
- **Below Gufo in total** (80%, 84% and 72% of its 83.0, 98.7 and 122.1), and in the later turns' decode medians.
  The turns start later than Gufo's up to 4 users (1.70–1.74 s against 0.98–1.29 s) and sooner at 8 (1.89 s against
  5.48 s), and the side requests at 8 users start in 0.35 s against 3.23 s.
- **Why the gap is smaller here than on the decode bench:** the prompts dominate. A later turn brings 11.5k tokens,
  80% reused, and the rest is fed at about 2,200 tok/s, a call at a time; a round that runs a prefill call gives the
  decoding requests one batched cycle, about 1.9 tokens each, in the time of the call. Gufo feeds this model's prompts
  at about 3,300 tok/s (14.5) and runs its decoders between 512-token units of a prompt: that is C6's step here.

### 17.7 Measured: a request alone (`tools/sessions_bench.py`, as in 16.6)

Three requests one after another, each a 19k-token prompt and 256 tokens out, the first thing each server ran after
its start; then a short request 4 s into a long prompt. Starts of `--sessions 1` (main's path) and of
`--sessions 8 --batch-verify` alternated, the same night. Each request made the same cycles and accepted the same
drafts on every server: a request alone takes C1's cycles in its session.

| Server | Decode, per-request median | Prompt, per-request median | Cycle, ms (the three requests) |
|---|---|---|---|
| `--sessions 1`, first start | 76.0 tok/s | 2,251 tok/s | 30.1, 30.3, 29.8 |
| `--sessions 8 --batch-verify`, first start | 76.2 tok/s | 2,244 tok/s | 29.2, 30.2, 29.3 |
| `--sessions 1`, second start | 77.5 tok/s | 2,285 tok/s | 28.7, 29.7, 28.7 |
| `--sessions 8 --batch-verify`, second start | 76.0 tok/s | 2,241 tok/s | 29.1, 30.3, 29.3 |
| `--sessions 8 --batch-verify`, the decode bench's start (17.5) | 76.9 tok/s | 2,210 tok/s | |

- **Within 3%:** decode 0–1.9% below `--sessions 1`'s starts, prompts 0.3–3.3% below (the 3.3% against the faster
  start, from the decode bench's start; the alternated starts are within 1.9%).
- **A short request 4 s into a long prompt** got its first token after 1.12–1.17 s on `--batch-verify` (the bound,
  one call plus its own prompt alone: 1.52–1.59 s), against 5.86–5.97 s with one session.

### 17.8 Section 7's proof: the paths without `--batch-verify` are main's

- **The code.** Against main (0d230db), the branch's sources, tests and tools add 2,375 lines and remove none.
  Under `tinyllm.qwen4`, `tinyllm.tg`, `tinyllm.runner` and C1's to C3's `tinyllm.sessions` modules the diff is
  empty. The one existing source file changed is `tinyllm.server.serve` (14 lines): the `--batch-verify` option, its
  dispatch to `qwen4_verify_serve` before C3's and C1's, its exclusion with `--batch`, and its refusal for other
  models. Without it, every model takes the path it took on main. The program keys are main's: main's tree and the
  branch loaded the same saved sets in every replay below.
- **The replays.** `tools/agent_bench.py` (8 greedy requests, prompts of 4.3k–22.8k tokens) through `tinyllm serve`,
  one server start each, with copies of main's saved programs, main's tree and the branch's started in turn. The
  counts compared are each request's finish, prompt, reused, output and copied tokens, cycles and accepted drafts.
  Flash-Next ran `UD-IQ4_XS` (section 9), so its lines are not C3's, which ran `UD-Q4_K_XL`.

| Model and sessions | Request lines | Decode, per-request median |
|---|---|---|
| Flash-Next `UD-IQ4_XS`, one session | identical on both of the branch's starts and on main's second; main's first differed in its last request (no copied tokens, 120 cycles and 282 accepted drafts, against 30, 109 and 292) | 58.35 and 58.75 tok/s (main 55.55 and 58.80) |
| Flash-Next `UD-IQ4_XS`, `--sessions 2` | identical to main's, and to the one-session lines above | 58.70 tok/s (main 58.80) |
| Qwen4 `UD-Q4_K_XL`, `--sessions 2` | identical on main's two starts, on the branch's second and third, and to C3's lines (16.7); the branch's first start differed from the third request on | 82.85 and 82.75 tok/s (first start 80.50; main 80.65 and 82.75) |
| Qwen4 `UD-Q4_K_XL`, `--sessions 8 --batch` (C3) | identical to main's, and to the `--sessions 2` lines | 82.95 tok/s (main 82.90) |
| Qwen4 `UD-Q4_K_XL`, one session | identical to main's on both of the branch's starts, and to the `--sessions 2` lines | 82.80 tok/s on the second start, 46.00 on the first (main 82.90) |

The lines that differ are start-to-start variation, as on Qwen4's one session in 15.8 and 16.7: main's own tree gave
it on Flash-Next, and five of the branch's six starts gave main's lines on Qwen4. The two first starts with
`--sessions 2` on Qwen4 (main's and the branch's) were also the slow ones, prompts at 2,061–2,084 tok/s against
2,167–2,177. That path's code is main's, untouched here; its cause is not traced.

**One of the branch's two one-session starts on Qwen4 slowed mid-run:** its cycles took 30 ms over the first two
requests, then 40–60 ms (decode median 46.0 tok/s against 82.9), and its prompts slowed too (1,516–2,027 tok/s),
with every count main's. It ran right after three hours of GPU tests. Main's start just after it, and the branch's
second start, held 27.7–31.2 ms a cycle throughout, request for request within 0.1 ms of each other. The path is
main's code; the cause is not traced. 17.7's measurement of a request alone is separate and unaffected.

**The GPU tests on this branch** (`pytest -m gpu` in runs one after another, tinyllm's cache directory moved aside,
as in 16.7): 73 of the 74 pass in the runs, and the one that failed passes alone, on main's tree and on the branch.
- The 51 kernel tests: 30 in 4 min 12 s; the checkpoint inside a padded call alone in 15 min 14 s; the other 20 in
  53 min 36 s.
- Qwen4's 8 (its kernels, its own paths, and its `UD-Q4_K_XL` and `UD-Q8_K_XL` goldens): 26 min.
- The 11 AMD goldens (Flash-Next's `UD-IQ4_XS` and `UD-Q4_K_XL` among them, unchanged), the fixed-length chunks, the
  two program tests and the server's SDK checks: 14 of 15 in 40 min 50 s.
- **The one that failed,** `test_flash_next_loads_its_programs_and_computes_the_same` (Flash-Next `UD-Q4_K_XL`,
  `tools/program_cache_check.py`): the process that loaded the programs matched the one that built them on the
  prompts and plain decoding, but their draft-and-verify cycles differed in length (a chain continued in one and
  not in the other), and every stage after differed until the second prompt, which matched again. Run alone it
  passed on main's tree (9 min 41 s) and on the branch (9 min 17 s), with the same prompt on both. The path is
  main's code, which the branch does not change; like the replays' variation, its cause is not traced.
- The CPU tests (311 pass, one is skipped), `ruff` and `mypy` pass.

### 17.9 The C4 criteria

Checked on Qwen4 `UD-Q4_K_XL`; `UD-Q8_K_XL` comes in the last pass (section 9).

| Criterion (section 9) | Status |
|---|---|
| Per-request medians and totals against C0's Gufo baseline at 2, 4 and 8 users | below Gufo: totals 66.1, 82.8 and 88.2 against 83.0, 98.7 and 122.1 (80%, 84% and 72%); the later turns' decode medians 34.2, 20.6 and 11.6 against 41.9, 25.0 and 17.9. The later turns start after Gufo's up to 4 users (1.70–1.74 s against 0.98–1.29 s) and before at 8 (1.89 s against 5.48 s); the side requests at 8 users in 0.35 s against 3.23 s. What is left is the prompts, which C6 takes up (17.6) |
| Against C0's prediction | above it: on the decode bench 94.8, 131.8 and 169.9 tok/s in total against 76.4, 100.6 and 116.9 at 2, 4 and 8, per-request medians 47.3, 33.0 and 21.3 against 38.2, 25.2 and 14.6 (17.5) |
| Never below C3's total at the same occupancy | met: on the decode bench 94.8, 115.0, 131.8 and 169.9 against 80.7, 89.0, 100.9 and 132.0 at 2, 3, 4 and 8 (wall clock 81.1, 96.1, 107.3 and 131.4 against 71.1, 77.2, 85.9 and 107.0); on the agent pattern 66.1, 82.8 and 88.2 against 55.6 (C1's turns, which C3 takes at 2), 75.6 and 75.1 (17.5, 17.6) |
| The draft count by occupancy | one draft a session at 2–4 and 6–8 sessions, two at 5, the largest totals on the probe (17.3) |
| Each session's chain and copied blocks verified in one call | the chains: one draft-and-verify cycle for 2 to 8 sessions. Copied blocks and continued chains (`--extend`) are not in batched cycles; a request takes them while it decodes alone (17.2) |
| Outputs as decision 3 says | met on the served set at every count: a session's samples do not depend on its place or its neighbours; between batched and one-session cycles a session keeps its position, history and text (17.4). Open: two drafts at 3 sessions fail both checks, a count `DRAFTS` does not use |
| One session within 3% of today | met: on alternated starts, decode 0–1.9% and prompts 0.3–1.9% below `--sessions 1`, with the same cycles and accepted drafts; a short request during a long prompt gets its first token in 1.12–1.17 s against 5.86–5.97 s (17.7) |
| Without `--batch-verify`: section 7's proof | met: no change under the models', `tg`'s, `runner`'s or C1's to C3's modules; main's request lines replayed on Flash-Next `UD-IQ4_XS` (one session and 2) and on Qwen4 (one session, 2, and `--batch`), the lines that differed being start-to-start variation that main's tree shows too; main's sets loaded; 73 of the 74 GPU tests pass in the runs, and the one that failed (Flash-Next's program load) passes alone on main's tree and on the branch (17.8) |

**Left as they were:** Qwen4's `regions.Zeroing` (396 MiB the pool does not count) and the start-to-start variation
of request lines on main's paths (17.8), as C1 to C3 reported them; and, found here, Flash-Next's program-load test
failing once in a run and passing alone on main's tree (17.8).

## 18. Step C5: batched draft and verify on Flash-Next

Status: built and measured on branch `c5-flash-batched`, merged into main on 2026-12-08 (e3d25af).
`tinyllm serve --sessions N --batch-verify` on Qwen3.8-Flash-Next runs its decoding requests in batched
draft-and-verify cycles when 2 or more decode at once, as C4 does on Qwen4; a request alone takes C1's cycles.
Checked on Flash-Next `UD-IQ4_XS`; `UD-Q4_K_XL` comes in the last pass (section 9). The criteria are in 18.9.

### 18.1 What was added, and what was not touched

- **New files only, behind the switch C4 added.** Flash-Next's own copies of C3's and C4's modules, in
  `tinyllm.sessions`:
  - `flash_batch` and `flash_delta` (C3's `qwen4_batch` and `qwen4_delta`: the per-session state, the n-gram slots,
    the head, the DeltaNet kernels of fixed code);
  - `flash_verify`, `flash_verify_step`, `flash_verify_engine` and `flash_rows_alike` (C4's `qwen4_verify`,
    `qwen4_verify_step`, `qwen4_verify_engine` and `rows_alike`);
  - `flash_verify_serve`: C2's `flash_serve` with C4's additions.
  - `tools/flash_verify_probe.py`, `tools/flash_verify_rows_check.py`, `tests/test_sessions_flash_verify.py`.
- **What the copies change.** Without their notes, the copies' code differs from Qwen4's in the imports, the
  sparse attention's block selection (Flash-Next's own, `tinyllm.tg.kernels.qsa.select`, where Qwen4's code calls
  `tinyllm.qwen4.tg.kernels.qsa.select`), an assertion's message, the draft table (18.3), and the names of the files
  the set's key hashes; `chunks` is copied into the engine. Nothing imports a `qwen4_*` module, so Qwen4's code and
  sets are untouched: C4's set kept its key (18.8).
- **The one change to an existing file** is in `tinyllm.server.serve` (7 lines added, 4 removed): `--batch-verify` on
  Flash-Next now goes to `flash_verify_serve` where it was refused, and the option's help names both models. Every
  other path is main's (18.8).
- **The server** builds the runner and the sessions as C2's does, then the batched programs. It refuses
  `--draft-model` (batched cycles draft with the MTP block), `--yarn` (the programs read the model's own rotation
  table) and `--speculative 0`.
- **Not added: C3's batched decoding alone (`--batch`) on Flash-Next.** Section 9 lists C3 and C4 copied; only the
  batched cycles are served, C3's modules being their parts. C0's prediction for decoding one token a session a
  call on this file is 46.5, 61.4 and 70.2 tok/s at 2, 4 and 8 sessions (18.2). On Qwen4, C3 came out 0.3–13% above
  its prediction (16.4), which here would give about 49, 62 and 79, against the batched cycles' 62.4, 78.7 and 107.0
  (18.5). It is an estimate, not a measurement, and it rests on Qwen4's ratio: the shared part alone at 8 rows
  (66.3 ms, 18.2) would allow up to about 120 tok/s, so the bound does not rule `--batch` out. `--batch` on
  Flash-Next is still refused, as on main. Left out by the user's choice (2026-12-08).

### 18.2 One cycle for B sessions

As C4's (17.2): a draft program (the MTP block's catch-up over each session's previous verify rows, then K - 1 steps
of one row a session, the draft head read once for all), the host's n-gram rows, and a verify program (each session's
K + 1 rows, sampled in the program, the accepted drafts counted, each session's state written as after its accepted
rows). The projections, experts and head run once for all the rows; the caches, indexer, attention, DeltaNet and
n-gram convolutions per session, on that session's tensors.

- **Every tensor of a session goes through the programs.** A Flash-Next session has 113: per attention block (12) its
  `cache_kv`, `cache_kg` and `cache_blk`, per DeltaNet block (36) its `recurrent_state` and `conv_state`, the n-gram
  layer's `conv_state`, the MTP block's three caches, and `_vh`. The programs take all 113
  (`tools/flash_verify_rows_check.py` lists them).
- **Padding.** Over 8 rows, a row count that is not a multiple of 16 sends the projections to tinygrad's decode kernel
  with one row a wave, as on `UD-Q4_K_XL` (C0) and on Qwen4 (17.2). `tools/rows_probe.py` on `UD-IQ4_XS`:

| Rows | 1 | 2 | 4 | 8 | 9 | 12 | 15 | 16 | 20 | 24 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Shared part, ms | 24.8 | 31.1 | 41.4 | 66.3 | 156.8 | 204.5 | 253.4 | 95.0 | 313.0 | 365.4 | 122.4 |

  So the shared part runs on the next multiple of 16 (`flash_verify.padded`), as Qwen4's does. The per-session part
  is 5.95 ms at 4,096 positions and 6.88 at 32,768. C0's prediction on this file (13.5's method): 46.5, 61.4 and
  70.2 tok/s in total at 2, 4 and 8 sessions at 4,096 positions (on `UD-Q4_K_XL`, 13.6: 42.3, 58.4 and 66.4).
- **Memory and the start.** The 14 programs (2 to 8 sessions) are built at the first start in 1,263 s and take
  5.8 GiB then (the sessions' positions: 14.2 GiB with 8 sessions); later starts load them in about 7 s, 1.5 to
  2.2 GiB, taken from the positions: 17.8 to 18.0 GiB with 8 sessions against C2's 19.7 to 20.2, and 6.7 GiB with
  16 against C2's 8.0. Their key is Flash-Next's program key, the draft table and a hash of their sources'
  code (`flash_batch`, `flash_delta`, `flash_verify`, `flash_rows_alike`).

### 18.3 The draft count by occupancy

Flash-Next's draft head is right more often than Qwen4's past its first draft, so more drafts pay here than in
17.3. Measured with `tools/flash_verify_probe.py` (prompts of 2.3k–2.8k tokens of tinyllm's sources, then the text
that follows each, greedy, 30 timed cycles), total tok/s:

| Sessions | 1 draft | 2 drafts | 3 drafts | 4 drafts |
|---|---|---|---|---|
| 2 | 61.8 | 74.6 | 69.3 | 61.1 |
| 3 | 75.5 | 73.6 | 76.5 | 84.9 |
| 4 | 80.7 | 83.2 | 97.3 | 86.6 |
| 5 | 77.7 | 93.8 | 98.2 | 102.1 |
| 6 | 86.0 | | 107.4 | 104.3 |
| 7 | 90.4 | | 116.0 | 101.0 |
| 8 | 93.6 | 113.4 | 122.4 | 104.7 |

- **The drafts are accepted less often on `tools/batch_bench.py`'s prompts** (a code prompt and a request for a Rust
  crate, through the chat template). `--bench` runs the probe on them: at 8 sessions and 4 drafts, 100 cycles,
  a session's tokens a cycle with k drafts are 1.79, 2.36, 2.80 and 3.13 (on the sources: 1.87, 2.63, 3.16 and 3.47).
  A greedy cycle of k drafts accepts the first min(n, k) of a longer chain's drafts, so these give every count's rate
  from the cycle times above: 65.2 and 65.7 at 2 sessions (2 and 3 drafts), 70.1, 69.6 and 71.1 at 3 (1, 3 and 4),
  81.2 at 4 (3), 85.9, 86.0 and 87.3 at 5 (2, 3 and 4), 93.0 and 96.3 at 6 (3 and 4), 102.4 at 7 (3), 108.3 at 8 (3).
- **`DRAFTS`:** the fewest drafts within 3% of the most on the bench's prompts, as a sampled request accepts fewer:
  2, 1, 3, 2, 3, 3 and 3 at 2 to 8 sessions. At 6, three drafts are 3.4% under four on that estimate and were ahead
  on the sources. The verify then runs 6, 6, 16, 15, 24, 28 and 32 rows: at most 8, or near a multiple of 16.
- **Batched cycles start at 2 requests:** at 2 sessions every count gives more than C2's 45.8 tok/s.
- **A round** is C4's: one prefill call, then one batched cycle of the decoding requests; more than 8 take several
  cycles of as even sizes as can be. A request alone, requests whose sampling needs the whole row on the host, and a
  request near the end of the context take C1's cycles.

### 18.4 Rows alike, and the MTP block's rows past the accepted ones

- **`tools/flash_verify_probe.py`:** at every count and draft count probed, a session moved to another place, beside
  sessions on other prompts, gave the same results bit for bit; sessions outside a call kept every bit; the greedy
  tokens of the batched rows agreed with one-row decoding at 97–98% of the rows (decision 3); with 4 drafts, C1's
  drafts and accepted counts were the batched cycles' until the texts parted.
- **`tools/flash_verify_rows_check.py` on the served set:** for each count, all sessions on one prompt, 150 cycles,
  greedy and sampled in turn: every session's samples and accepted counts equal session 0's at every cycle, and the
  states equal at the accepted rows; then a session between batched and C1's cycles keeps its position, history and
  text.
- **The MTP block's rows past the accepted ones.** The first run failed at 4 and 7 sessions: the MTP block's caches
  differed between sessions below their position. The draft program's catch-up runs over all 8 rows of `_vh` and
  `_mtp_tokens` (`_chain_rows` + 1, from `--extend`) and writes all 8 into the MTP block's cache from the previous
  verify's first row on. A batched verify writes K + 1 of those rows; the others hold the session's own earlier
  work, and session 0 is the one the warm-up's cycles ran on. Their cache entries land past the accepted rows: past
  the position, or between the last verify's first row and the position. The next catch-up starts at that first row
  and rewrites them before reading; a prefill reads them, as it reads the rejected rows' entries after C1's cycles.
  They steer drafts, not outputs.
  - The check now compares the MTP block below the last verify's first row (the other tensors below the position),
    and up to the last catch-up's end it requires sessions that held the same rows for the catch-up to hold the
    same cache. At every count, session 0 alone held other rows, sessions 1 to B - 1 held the same ones, and nowhere
    did two of them differ; the differences from session 0 were all at or past the last verify's first row.
  - C4's `tools/verify_batch_rows_check.py` compares Qwen4's MTP caches below the position, so it can meet the same
    difference (Qwen4's `_vh` has 6 rows, 2 drafts and `--extend` 3); its runs passed (17.4), for a reason not
    traced. It is main's tool and is left as it is.
- **One difference between sessions, not reproduced.** In the third of four runs, at 3 sessions, cycle 145 (a sampled
  one), session 0's second verify row differed from sessions 1 and 2 in its log-sum-exp and candidates, with the
  same token and the same inputs; the same programs on the same prompts passed in the other three runs, and in 25
  more segments of 150 cycles (8, 3 and 2 sessions, 3,750 cycles, the last of them with the check as committed).
  In all, one difference in about 7,950 checked cycles. It came within one process, between the rows of one call,
  and the session that differed was session 0, the one whose `_vh` rows past the accepted ones hold the warm-up's
  work (above); whether that is the cause is not known. It is not traced.

### 18.5 Measured: N requests decoding at once (`tools/batch_bench.py`, as in 16.4)

Each client sends one request after another for 180 s, a code prompt of about 1,500 tokens asking for a long answer,
at most 512 tokens out, greedy; the total and per-request rates are taken while all N decode. One server start each,
8 sessions, `UD-IQ4_XS`.

| Clients | C5 total | C5 per-request median | C2 total | C2 per-request median | C0's prediction |
|---|---|---|---|---|---|
| 2 | 62.4 | 31.1 | 45.8 | 22.7 | 46.5 |
| 3 | 69.3 | 23.1 | 46.8 | 15.5 | |
| 4 | 78.7 | 19.4 | 47.3 | 11.7 | 61.4 |
| 8 | 107.0 | 13.4 | 47.0 | 5.8 | 70.2 |

- Wall clock (prompts included): 51.0, 56.1, 61.6 and 77.3 tok/s against C2's 39.4, 40.4, 40.6 and 40.8.
- Tokens a session a cycle: 2.29, 1.76, 2.57 and 2.64, against the probe's 2.36, 1.79, 2.80 and 2.80 on the same
  prompts; the rounds' ends mix in smaller counts and lone requests.
- Gufo (section 4, 2026-12-01, `UD-Q4_K_XL`, chat prompts, 8 greedy sessions): 90.3 tok/s with MTP and 102.7 with
  DFlash2. C0's Gufo baseline (13.4, `UD-Q4_K_XL`, the agent bench): 54.6, 64.5 and 71.7 at 2, 4 and 8 users. Gufo at
  616aafff does not read `UD-IQ4_XS`.

### 18.6 Measured: the agent pattern (`tools/concurrent_bench.py`, as in 17.6)

Users of a coding agent, 6 turns each, a side request after every turn and the next turn 0.1 s later, greedy, at
most 512 tokens a reply; 16 sessions, a session per stream. One server start for C5's three runs, on the set the
rows check passed, and one for C2's (`--sessions 16`, main's path), both on `UD-IQ4_XS` (C2's own runs in 15.6 were
on `UD-Q4_K_XL`, where 16 sessions do not fit).

| | 2 users | 4 users | 8 users |
|---|---|---|---|
| Later turns: decode median | 21.3 | 12.6 | 4.4 |
| Later turns: first token median (p90) | 3.24 s (6.43) | 3.35 s (5.18) | 9.50 s (44.39) |
| Their prompts reused | 81% | 80% | 31% |
| Side requests: first token median | 0.57 s | 0.64 s | 1.00 s |
| Total tok/s | 45.8 | 53.5 | 39.6 |
| C2 on `UD-IQ4_XS`: decode median, first token, reused, total | 15.7, 3.52 s, 80%, 36.3 | 9.0, 2.40 s, 83%, 35.8 | 3.4, 5.35 s, 59%, 33.0 |
| Gufo at 616aafff on `UD-Q4_K_XL` (13.4): total | 54.6 | 64.5 | 71.7 |

- **Above C2 in total** (26%, 49% and 20%) and in the later turns' decode medians (36%, 40% and 29%).
- **The later turns start later than C2's at 4 and 8 users.** Two things:
  - memory: with 16 sessions the batched programs leave 6.7 GiB for positions, against C2's 8.0, so idle sessions
    gave theirs up 73 times against 47, and at 8 users a later turn reused 31% of its prompt against 59%;
  - the prompts: a round runs one prefill call and then one batched cycle, which takes longer than one session's
    cycle, so a prompt gets its calls less often while others decode. Feeding prompts beside decoders is C6's step.
- **Copied blocks** run only while a request decodes alone: 5 of C5's requests copied (26 tokens), against 70 of
  C2's (1,347 tokens).
- **Below Gufo in total** (84%, 83% and 55% of 54.6, 64.5 and 71.7, on `UD-Q4_K_XL`, which Gufo needs).
- The free memory went down to 8.0 GiB, the pool's margin, at 8 users (C2: 8.8 GiB).

Sampled (temperature 0.7, the requests' drafts drawn at it), 2 and 4 users, 8 sessions; one start of
`--sessions 8` (C2, main's path) and then one of `--sessions 8 --batch-verify`, both on `UD-IQ4_XS`:

| | C5, 2 users | C2, 2 users | C5, 4 users | C2, 4 users |
|---|---|---|---|---|
| Later turns: decode median | 19.6 | 16.7 | 13.4 | 8.7 |
| Later turns: first token median (p90) | 3.28 s (6.57) | 3.45 s (3.86) | 2.17 s (3.84) | 3.52 s (4.38) |
| Their prompts reused | 79% | 80% | 81% | 80% |
| Side requests: first token median | 0.56 s | 0.60 s | 0.57 s | 0.72 s |
| Total tok/s | 42.0 | 37.2 | 55.1 | 43.2 |
| Wall clock of the run | 103.8 s | 127.1 s | 209.3 s | 259.4 s |

- **Above C2 when sampled too:** 13% and 28% in total, 17% and 54% in the later turns' decode medians. Sampled
  drafts are accepted less often than greedy ones, so a cycle carries fewer tokens. The batched cycle still costs
  less than the separate cycles it replaces.
- Batched cycles: 1,697, at 3.69 sessions a cycle. Copied blocks: 2 of C5's requests copied, against 33 of C2's.
- With 8 sessions memory was not short: positions 18.0 GiB against C2's 20.2, the free memory at least 20.4 GiB,
  no session gave its positions up.

### 18.7 Measured: a request alone (`tools/sessions_bench.py`, as in 17.7)

Three requests one after another, each a 19k-token prompt and 256 tokens out, the first thing each server ran after
its start; then a short request 4 s into a long prompt. Starts of `--sessions 1` (main's path) and of
`--sessions 8 --batch-verify` alternated. Each request made the same cycles and accepted the same drafts on every
server.

| Server | Decode, per-request median | Prompt, per-request median | Cycle, ms (the three requests) |
|---|---|---|---|
| `--sessions 1`, first start | 47.1 tok/s | 1,265 tok/s | 79.0, 65.3, 66.0 |
| `--sessions 8 --batch-verify`, first start | 54.0 tok/s | 1,264 tok/s | 65.4, 63.9, 64.1 |
| `--sessions 1`, second start | 49.3 tok/s | 1,280 tok/s | 76.9, 62.8, 63.2 |
| `--sessions 8 --batch-verify`, second start | 53.8 tok/s | 1,259 tok/s | 65.5, 64.1, 64.4 |
| `--sessions 8 --batch-verify`, the decode bench's start (18.5) | 52.2 tok/s | 1,242 tok/s | 69.0, 66.2, 68.3 |
| `--sessions 8`, C2's reference start (18.5) | 52.8 tok/s | 1,251 tok/s | 67.2, 65.4, 65.5 |

- **Within 3%:** the second and third requests' cycles are within 2% either way of `--sessions 1`'s, and the prompts
  within 1.6%; the first request ran slower on both of `--sessions 1`'s starts (77–79 ms a cycle).
- **The decode bench's start was slower:** 1.2–4.3% a cycle against C2's reference start, and 3.6–6.6% against the
  two alternated starts of the same path, which agree with each other within 0.5%. The code is the same; the two
  `--sessions 1` starts differ from each other by 4% too (65.3 and 62.8 ms, 66.0 and 63.2 ms). The cause is not
  traced.
- **A short request 4 s into a long prompt** got its first token after 2.06–2.07 s (the bound, one call plus its
  own prompt alone: 2.77–3.06 s), against 13.5–13.7 s with one session.

### 18.8 Section 7's proof: the paths without Flash-Next's `--batch-verify` are main's

- **The code.** Against main (6de45e0), the branch adds ten files (2,987 lines: seven modules in
  `tinyllm.sessions`, two tools, one test file) and changes one: `tinyllm.server.serve`, 7 lines added and 4
  removed, the dispatch of `--batch-verify` on Flash-Next and the option's help. Under `tinyllm.qwen4`, `tinyllm.tg`,
  `tinyllm.runner`, `tinyllm.sessions`'s existing modules, `tests` and `tools` the diff is empty. Without
  `--batch-verify`, and with it on Qwen4, every model takes the path it took on main. The program keys are main's:
  main's tree and the branch loaded the same saved sets in every replay below, Qwen4's C4 set among them.

- **The replays,** as in 17.8: `tools/agent_bench.py` (8 greedy requests, prompts of 4.3k–22.8k tokens) through
  `tinyllm serve`, one server start each, with copies of main's saved programs, the branch's tree and main's started
  in turn. The counts compared are each request's finish, prompt, reused, output and copied tokens, cycles and
  accepted drafts.

| Model and sessions | Request lines | Decode, per-request median |
|---|---|---|
| Flash-Next `UD-IQ4_XS`, one session | identical to main's, and to C4's lines (17.8) | 57.85 tok/s (main 58.85) |
| Flash-Next `UD-IQ4_XS`, `--sessions 2` | identical to the one-session lines and to main's second start; main's first start differed in one request (the second: 111 cycles and 291 accepted drafts, against 107 and 293) | 58.75 tok/s (main 58.40 and 58.70) |
| Qwen4 `UD-Q4_K_XL`, one session | identical to main's, and to C4's lines | 79.60 tok/s (main 82.65) |
| Qwen4 `UD-Q4_K_XL`, `--sessions 8 --batch-verify` (C4) | identical to main's, and to the one-session lines | 82.95 tok/s (main 82.85) |

The one request that differed is start-to-start variation of main's path: main's own second start gave the
branch's lines. The branch's one-session start on Qwen4, the first Qwen4 start after the Flash-Next replays, ran
its cycles 1–5% slower than main's, with every count equal; its path is main's code.

**The GPU tests on this branch** (`pytest -m gpu` in runs one after another, tinyllm's cache directory moved aside,
as in 17.8): all 74 pass.
- The 51 kernel tests: 30 in 4 min 5 s; the checkpoint inside a padded call alone in 15 min 3 s; 15 kernels in
  12 min 54 s; the five Flash-Next tests in 38 min 55 s.
- Qwen4's 8 (its kernels, its own paths, and its `UD-Q4_K_XL` and `UD-Q8_K_XL` goldens): 25 min 46 s.
- The 11 AMD goldens (Flash-Next's `UD-IQ4_XS` and `UD-Q4_K_XL` among them, unchanged), the fixed-length chunks, the
  two program tests (Flash-Next's program load among them, which failed once in 17.8's runs) and the server's SDK
  checks: 15 in 40 min 56 s.
- The CPU tests (321 pass, one is skipped), `ruff` and `mypy` pass.

### 18.9 The C5 criteria

Checked on Flash-Next `UD-IQ4_XS`; `UD-Q4_K_XL` comes in the last pass (section 9). Gufo's figures are on
`UD-Q4_K_XL`, which is all it reads.

| Criterion (section 9) | Status |
|---|---|
| Per-request medians and totals against Gufo's chat-prompt rows and C0's Gufo baseline, or against C0's prediction, whichever is lower | the lower is C0's prediction at every count (46.5, 61.4 and 70.2 at 2, 4 and 8 sessions, against Gufo's 54.6, 64.5 and 71.7 on the agent pattern and 90.3 and 102.7 on chat prompts at 8): **met**, on the decode bench 62.4, 78.7 and 107.0 tok/s in total, per-request medians 31.1, 19.4 and 13.4 (18.5). Against Gufo: above its chat-prompt rows at 8 (107.0 against 90.3 with MTP and 102.7 with DFlash2, on other prompts), below its agent-pattern baseline (45.8, 53.5 and 39.6 against 54.6, 64.5 and 71.7: 84%, 83% and 55%; the later turns' decode medians 21.3, 12.6 and 4.4 against 22.3, 16.1 and 10.1 (13.4); the later turns started after C2's at 4 and 8 users, the prompts being C6's step (18.6) |
| Never below C2's total at the same occupancy | **met**: on the decode bench 62.4, 69.3, 78.7 and 107.0 against 45.8, 46.8, 47.3 and 47.0 at 2, 3, 4 and 8 (wall clock 51.0, 56.1, 61.6 and 77.3 against 39.4, 40.4, 40.6 and 40.8); on the agent pattern 45.8, 53.5 and 39.6 against 36.3, 35.8 and 33.0 greedy, 42.0 and 55.1 against 37.2 and 43.2 sampled (18.5, 18.6) |
| The draft count by occupancy | 2, 1, 3, 2, 3, 3 and 3 drafts a session at 2 to 8 sessions: the fewest within 3% of the most on the bench's prompts (18.3) |
| Each session's chain and copied blocks verified in one call | the chains: one draft-and-verify cycle for 2 to 8 sessions. Copied blocks and continued chains (`--extend`) are not in batched cycles; a request takes them while it decodes alone (18.2, 18.3) |
| Outputs as decision 3 says | met on the served set at every count, with one exception: a session's samples do not depend on its place or its neighbours; between batched and one-session cycles a session keeps its position, history and text (18.4). The MTP block's cache past the last verify's first row may differ between sessions; it steers drafts only. **Open:** one difference between sessions at 3, in about 7,950 checked cycles, not reproduced and not traced (18.4) |
| One session within 3% of today | **met**: on alternated starts the second and third requests' cycles within 2% either way of `--sessions 1`'s and the prompts within 1.6%, with the same cycles and accepted drafts. The decode bench's start ran 1.2–4.3% slower a cycle than C2's reference start (68.3 against 65.5 ms on the third request) and 3.6–6.6% slower than the alternated starts of the same path; the two `--sessions 1` starts differ from each other by 4% (65.3 and 62.8 ms, 66.0 and 63.2 ms). A short request during a long prompt gets its first token in 2.06–2.07 s against 13.5–13.7 s (18.7) |
| Without `--batch-verify` on Flash-Next: section 7's proof | **met**: no change under the models', `tg`'s, `runner`'s or C1's to C4's modules; main's request lines replayed on Flash-Next `UD-IQ4_XS` (one session and 2) and on Qwen4 (one session and C4's `--sessions 8 --batch-verify`), the one line that differed being start-to-start variation that main's tree shows too; main's sets loaded, C4's batched set among them; all 74 GPU tests pass (18.8) |
| If decision 4 leaves `UD-Q4_K_XL` room for the programs | for the last pass: the programs take 1.5 to 2.2 GiB of the positions after the start that builds them (5.8 GiB there). With 8 sessions C2 left 4.2 GiB for positions on `UD-Q4_K_XL` (15.1) |
| C3's batched decoding alone on Flash-Next | not added, the user's choice (18.1): about 49, 62 and 79 tok/s at 2, 4 and 8 by an estimate from Qwen4's ratio, against the batched cycles' 62.4, 78.7 and 107.0; not measured, and the shared part's bound (about 120 at 8) does not rule it out |

**Left as they were:** main's `tools/verify_batch_rows_check.py` (18.4), and the start-to-start variation of request
lines on main's paths (18.8), as C1 to C4 reported it.

## 19. Step C6: prompts beside decoders, tried on Flash-Next and shelved

Status: built and measured on Flash-Next `UD-IQ4_XS` on branch `c6-prompts` (commit 18e7114, never merged or
pushed). Shelved by the user on 2026-12-09, for both models; the branch was deleted at the user's request on
2026-12-10. It met the criteria it was set (section 9), but on the user's agent pattern later turns got their first
token later (19.3).

### 19.1 What was built

`tinyllm serve --sessions N --batch-verify --prompt-groups`, new files only beside C5's
(`tinyllm.sessions.flash_groups`, `flash_groups_engine`, `flash_groups_serve`, `tools/flash_groups_probe.py`,
`tools/prompt_groups_bench.py`), with the switch's dispatch in `tinyllm.server.serve`:
- **A call in groups.** While requests decode, a prompt's fixed-length call (384 to 2,048 rows) runs as 3 to 9
  programs, each a group of consecutive layers, one group a round, then C5's decode round. What crosses a boundary
  (the residual streams, the last block's output and gates) is held in buffers of the server's own. The groups give
  the whole call's logits and every session tensor bit for bit, at all ten lengths, with other sessions' work run
  between them. Each group took 143–211 ms (the longest, 1,792 rows' at 18,432 positions), so a decoding request
  waited about 250 ms at most.
- **Around the groups.** The n-gram rows of a prompt's next pieces are read ahead from the file. A last piece of 256
  tokens or fewer is joined to the one before (2,048 + R runs as 1,792 and 256 + R). A prompt with 256 tokens or
  fewer left still runs as one call of about 0.5 s: grouping it needs programs of its own. A padded 384-row call
  keeps its checkpoint at row 256, past the real rows.
- **Cost.** 53 programs, built in about 15 minutes at the first start and loaded in 10 s after that. They take
  1.4 GiB, which comes out of the positions: 16.6 GiB against C5's 17.9 GiB at 8 sessions, and 5.3 against 6.7 GiB
  at 16.
- **Exactness.** `tools/agent_bench.py` replays gave main's request lines with and without the switch. On prompts
  whose last piece was joined, one of five lengths gave a different reply from C5's (decision 3 (a)).

### 19.2 Measured: its own bench (`tools/prompt_groups_bench.py`)

A 19,000-token prompt while 3 requests decode; a short request (500 tokens, or 1,300–1,700 of text) arriving
during it, with and without decoders; lone prompts. One start each of `--sessions 8 --batch-verify` with and without
`--prompt-groups`, fresh seeds, `UD-IQ4_XS`.

| | C5 | C6 |
|---|---|---|
| Decoders' longest gap between tokens while the prompt runs | 1,744–1,786 ms | 284–339 ms |
| The prompt beside 3 decoders | 1,078–1,139 tok/s | 789–856 tok/s |
| A short request beside them, first token: 500 tokens / text | 0.87–2.07 s / 1.29–2.62 s | 0.96–1.03 s / 2.11–2.27 s |
| No decoders, a short request during the prompt: 500 tokens / text | 1.66–2.10 s / 2.30–3.00 s | 0.61–0.65 s / 1.31–1.46 s |
| Lone prompts (alternated starts, per-request medians) | 1,254 and 1,260 tok/s | 1,263 and 1,267 tok/s |

### 19.3 Measured: the agent pattern (`tools/concurrent_bench.py`, as in 18.6)

8 sessions, 2 and 4 users, greedy; two starts of each path. The longest gap is each reply's longest time between two
streamed pieces, taken on replies without a tool call (a tool call is streamed when it is complete).

| | C5, 2 users | C6, 2 users | C5, 4 users | C6, 4 users |
|---|---|---|---|---|
| Later turns: first token median | 3.23 s, 3.21 s | 4.28 s, 4.37 s | 3.32 s, 3.32 s | 5.27 s, 4.90 s |
| Later turns: first token p90 | 6.41 s, 6.36 s | 7.18 s, 4.93 s | 4.80 s, 4.85 s | 11.45 s, 11.48 s |
| Side requests: first token median | 0.56 s, 0.57 s | 0.57 s, 0.57 s | 0.63 s, 0.62 s | 0.63 s, 0.60 s |
| Total tok/s | 45.8, 47.1 | 45.3, 42.1 | 54.0, 53.9 | 53.2, 54.3 |
| Side requests: longest gap, median (max) | 1,673 ms (1,724) | 300 ms (562) | 1,783 ms (1,989) | 505 ms (682) |

At 16 sessions C6's later turns started after 4.31, 5.07 and 62.3 s at 2, 4 and 8 users, against 18.6's 3.24,
3.35 and 9.50 s. At 8 users the smaller pool made idle sessions give their positions up 80 times, and later turns
reused 14% of their prompts.

### 19.4 Why it was shelved

With a 250 ms target, a prompt runs one group of about 180 ms, then every decoder takes a step. About nine decode
rounds then fall inside each 2,048-token call of a turn's prompt, where C5 runs one. That is the 1.1 s at 2 users
and 1.6–1.9 s at 4. In exchange, the decoders' stalls went from 1.4–2.3 s to 0.3–0.7 s. In the agent pattern the
replies decoding beside a turn are mostly side requests and the other users' replies, so the turn pays for them. The
user chose the turns' first token.

Not tried:
- a target of about 500 ms (roughly half the cost);
- splitting only very long prompts;
- grouping the calls of 256 tokens or fewer, which held decoders about 0.5 s each in the agent pattern.

Found on the way, left for the user: C5's start at 16 sessions on `UD-IQ4_XS` fell below the 8 GiB floor once
(7.9 GiB, 2026-12-09; 18.6's start bottomed at 8.0). The start backs each session's first positions, then loads the
batched programs on top. C6's start gave the idle sessions' first positions up before loading; main's C5 path is
unchanged. `tools/concurrent_bench.py` reports each request's longest gap between tokens since this step.

## 20. The last pass: Qwen4 `UD-Q8_K_XL`

Status: C1, C3 and C4 checked on Qwen4 `UD-Q8_K_XL` on branch `lastpass` (2026-12-09; merged into main, b65acf9),
each with its own criteria (section 9). One change to Qwen4's code, with the user's approval: its sessions zero new
positions as Flash-Next's do (20.1). Before it, 16 sessions on this file took the machine below the 8 GiB floor.
Flash-Next `UD-Q4_K_XL` is in section 21.

### 20.1 The one change: zeroing from rows

When a session backs a new step of positions, its zeroing program clears them. `tinyllm.sessions.regions.Zeroing`
stores a zeros tensor of the whole step. tinygrad makes that tensor real, so the captured program keeps one per
region as scratch: 396 MiB a session on Qwen4, which the pool does not count. C2 found it and gave Flash-Next's
sessions a zeroing of their own (15.1); 16.8 and 17.9 left Qwen4's as it was.
- **Where it broke.** With 16 sessions on `UD-Q8_K_XL` the pool had 10.3 GiB for positions. In the agent pattern's
  4-user run the free memory fell to 7.8 GiB with only 8.5 GiB of positions held, and the guard stopped the server.
  `UD-Q4_K_XL` leaves far more memory above the floor, which had hidden it.
- **The change.** `tinyllm.sessions.qwen4.Zeroing` stores a zero row of one position, broadcast along the step,
  realized once per shape: Flash-Next's `Zeroing`, copied, and nothing imported from Flash-Next's code. A session's
  rows take a few KiB. `tests/test_sessions.py` checks that it writes its positions only (on the CPU, as every
  test outside the GPU suite). On the GPU, at that test's kind of shapes in fp16, each zeroed exactly its positions;
  after three calls (run, capture, replay) the original held 3.02 MiB, one step of every region, and the new one
  0.02 MiB. `regions.Zeroing` is left as it was, for `tools/regions_probe.py`.
- **After it.** The same 16-session server ran the agent pattern at 2, 4 and 8 users with at least 11.2 GiB free
  (20.5).
- **Nothing else moved.** `tools/agent_bench.py` replays against main (8 greedy requests, as in 17.8) gave identical
  request lines on `UD-Q4_K_XL` with `--sessions 2` and with `--sessions 8 --batch-verify`, and on `UD-Q8_K_XL`
  with `--sessions 8 --batch-verify`. Decode medians were 82.50 against 79.25, 82.60 against 82.55, and 55.60
  against 55.20 tok/s. A backing took 6 ms on both sides. No program set's key covers the file, so every saved set
  loads as before.

### 20.2 Starts and memory

| Start | For positions | Lowest free | Programs |
|---|---|---|---|
| `--sessions 8 --batch-verify`, the first (builds the batched set) | 21.6 GiB | 25.1 GiB | Qwen4's own set loaded (38 programs, 1.7 s); the batched set (2 to 8 sessions) built in 15.4 minutes, 10.7 GiB during the build |
| `--sessions 8 --batch-verify`, later starts | 26.0 GiB | 26.3 GiB | the batched set loaded in 6.2 s, 6.5 GiB |
| `--sessions 8 --batch`, the first | 25.4 GiB | 26.6 GiB | C3's set (3 to 8 rows) built in about 6.7 minutes, 3.9 GiB |
| `--sessions 16 --batch-verify` | 9.8–10.3 GiB | 11.2 GiB (with 20.1's change) | |
| `--sessions 4` (20.7) | 40.0 GiB | 21.5 GiB | |

**The rows checks** passed on both new sets:
- `tools/verify_batch_rows_check.py` (C4's set): at every count from 2 to 8, the states were equal and the sessions
  agreed. Back and forth between batched and one-session cycles, one-row decoding agreed with the next token at
  1,168 of 1,168 steps.
- `tools/batch_rows_check.py` (C3's set): at every count from 3 to 8, the rows agreed and the states were equal;
  1,106 of 1,106 steps agreed.

### 20.3 Measured: N requests decoding at once (`tools/batch_bench.py`, as in 17.5)

One start of each path at 8 sessions, 180 s a count; C4's set had passed its rows check.

| Clients | C1 (`--sessions 8`): total | C3 (`--batch`): total | C4 (`--batch-verify`): total | C4: per-request median | C4 on `UD-Q4_K_XL` (17.5) |
|---|---|---|---|---|---|
| 2 | 54.6 | 53.7 | 73.0 | 36.5 | 94.8 |
| 3 | 55.7 | 67.9 | 86.1 | 28.6 | 115.0 |
| 4 | 55.1 | 79.2 | 99.5 | 24.9 | 131.8 |
| 8 | 55.1 | 104.7 | 123.0 | 15.3 | 169.9 |

- C4 is above C3 at every count, by 36%, 27%, 26% and 17%. C3 is above C1 from 3 requests.
- At 2, C3 runs C1's cycles (it batches from 3): 53.7 against 54.6 is start-to-start variation (16.4 had 80.7
  against 79.4 on `UD-Q4_K_XL`).
- Against `UD-Q4_K_XL`, C4 runs at 72–77%: the file's weights are larger, and a request alone decodes at 56 tok/s
  against 76.

### 20.4 The draft count (`tools/verify_probe.py`, as in 17.3)

Total tok/s at 2, 4, 5 and 8 sessions, one and two drafts a session:

| Sessions | 1 draft | 2 drafts | `DRAFTS` |
|---|---|---|---|
| 2 | 69.4 | 75.2 | 1 |
| 4 | 105.9 | 89.3 | 1 |
| 5 | 70.9 | 100.6 | 2 |
| 8 | 126.4 | 127.3 | 1 |

`DRAFTS` holds at 4, 5 and 8 sessions (at 8 the two are level). At 2 sessions, two drafts gave 8% more on this file;
on `UD-Q4_K_XL` the two were level (93.8 against 92.3). A table per file would change Qwen4's code and the batched
set's key: not changed, left to the user. The one-draft run at 5 sessions spent 33 ms a cycle on its rows before the
verify (about 1 ms elsewhere), a count `DRAFTS` does not use.

### 20.5 Measured: the agent pattern (`tools/concurrent_bench.py`, as in 17.6)

At 8 sessions, 2 and 4 users, one start each:

| | C1, 2 users | C3, 2 users | C4, 2 users | C1, 4 users | C3, 4 users | C4, 4 users |
|---|---|---|---|---|---|---|
| Later turns: first token median | 1.98 s | 2.03 s | 1.90 s | 2.17 s | 2.19 s | 2.01 s |
| Their prompts reused | 81% | 81% | 81% | 81% | 79% | 80% |
| Side requests: first token median | 0.35 s | 0.36 s | 0.36 s | 0.44 s | 0.37 s | 0.38 s |
| Total tok/s | 44.4 | 46.8 | 54.8 | 45.7 | 57.0 | 64.2 |

At 16 sessions, C4 with 20.1's change:

| | 2 users | 4 users | 8 users |
|---|---|---|---|
| Later turns: decode median | 25.2 | 16.1 | 7.4 |
| Later turns: first token median (p90) | 2.15 s (2.59) | 2.12 s (3.43) | 2.38 s (4.86) |
| Their prompts reused | 81% | 80% | 80% |
| Side requests: first token median | 0.35 s | 0.38 s | 0.43 s |
| Total tok/s | 53.3 | 59.7 | 65.9 |
| `UD-Q4_K_XL` (17.6): first token, total | 1.74 s, 66.1 | 1.70 s, 82.8 | 1.89 s, 88.2 |

Idle sessions gave their positions up 9 times. The start before the change completed the 2-user run (2.11 s, 50.1
tok/s) and was stopped in the 4-user run (20.1).

### 20.6 Measured: a request alone (`tools/sessions_bench.py`, as in 17.7)

Three 19k-token prompts and 256 tokens out each, the first thing each server ran; starts alternated.

| Server | Prompt, per-request median | Decode, per-request median | Cycle, ms (the three requests) |
|---|---|---|---|
| `--sessions 1`, first start | 2,038 tok/s | 57.0 tok/s | 42.2, 43.1, 41.1 |
| `--sessions 8 --batch-verify` | 2,032 tok/s | 56.4 tok/s | 42.6, 43.4, 41.5 |
| `--sessions 1`, second start | 2,064 tok/s | 57.0 tok/s | 42.2, 43.1, 41.1 |
| `--sessions 8 --batch-verify`, the decode bench's start | 2,005 tok/s | 55.9 tok/s | |
| `--sessions 8 --batch`, its first start | 2,043 tok/s | 56.5 tok/s | |
| `--sessions 8` | 2,004 tok/s | 56.4 tok/s | 42.6, 43.5, 41.6 |

- **Within 3%:** cycles within 1% of `--sessions 1`'s, prompts 0.3–1.6% below on the alternated starts, with the
  same cycle counts on every start. The start that built C4's set ran its prompts at 1,941 tok/s.
- **At 16 sessions, prompts are slower:** 1,739–1,819 tok/s per the bench; by the server's own count 1,803–1,927
  against 2,014–2,020 at 8 sessions, 5–10% below, before and after 20.1's change. Decoding was the same (55.4–56.1
  tok/s, the same cycles). A backing took 49–275 ms there against 6 ms at 8 sessions, at most 2.6% of a prompt's
  10.6 s; the rest is not traced.
- **A short request 4 s into a long prompt:**
  - it got its first token after 1.31–1.72 s on four starts, within the bound of one call plus its own prompt alone
    (1.70–2.11 s); with one session, after 7.14–7.25 s.
  - Two starts went over the bound. The one that built C4's set took 2.14 s against 1.86, its own prompt fed at half
    its rate. The 16-session start before 20.1's change took 2.08 s against 2.02. Neither cause is traced.

### 20.7 The oldest session at 1,048,576

`tools/yarn_needle.py` through `tinyllm serve --sessions 4`, as in 14.5:
- **Turn 1:** 485,563 tokens at 1,389 tok/s; both passphrases came back right.
- **Turn 2:** 1,036,178 tokens, 485,376 of them reused, the rest at 719 tok/s (14.5 on `UD-Q4_K_XL`: 1,512 and
  811); all three passphrases came back right, in order.
- The session backed all 1,048,576 positions in 670 ms (25.9 GiB held by the four sessions). The free memory went
  down to 21.5 GiB.

### 20.8 The criteria on `UD-Q8_K_XL`

| Step and criterion (section 9) | Status |
|---|---|
| C1: section 7's proof | met for 20.1's change: request lines identical to main's on `UD-Q4_K_XL` at `--sessions 2` and `--sessions 8 --batch-verify`, and on `UD-Q8_K_XL` at `--sessions 8 --batch-verify`; the CPU tests pass. The GPU suite was not rerun: none of its tests runs the sessions |
| C1: a side request between turns leaves the conversation's state intact | met: later turns reused 79–81% of their prompts at every count (20.5) |
| C1: one request alone within 3% of `--sessions 1` | met at 8 sessions: cycles within 1%, prompts 0.3–1.6%. At 16 sessions not met on prompts, 5–10% below, not traced (20.6) |
| C1: a short request during a 20,000-token prompt | met on four starts (1.31–1.72 s, within the bound); over it on two starts by 0.06 and 0.28 s, not traced (20.6) |
| C1: the oldest session reaches 1,048,576 | met: 1,036,178 tokens, all three passphrases (20.7) |
| C1, C4: against Gufo | not measured: Gufo's baseline (13.4) is on `UD-Q4_K_XL` only |
| C3, C4: against C0's prediction | not measured: C0's milliseconds-against-rows table (13.5) is on `UD-Q4_K_XL` only |
| C3: never below C1's total | met from 3 requests (67.9, 79.2 and 104.7 against 55.7, 55.1 and 55.1); at 2 C3 runs C1's cycles (53.7 against 54.6). On the agent pattern 46.8 and 57.0 against 44.4 and 45.7 (20.3, 20.5) |
| C4: never below C3's total | met: 73.0, 86.1, 99.5 and 123.0 against 53.7, 67.9, 79.2 and 104.7; on the agent pattern 54.8 and 64.2 against 46.8 and 57.0 (20.3, 20.5) |
| C4: the draft count by occupancy | holds at 4, 5 and 8; at 2 two drafts gave 8% more on this file, not changed (20.4) |
| C3, C4: outputs as decision 3 says | met: both sets passed their rows checks at every count (20.2) |
| C3, C4: one session within 3% of today | met at 8 sessions; at 16, prompts 5–10% below (20.6) |

## 21. The last pass: Flash-Next `UD-Q4_K_XL`, and C5's start

Status: C5 checked on Flash-Next `UD-Q4_K_XL` on branch `lastpass` (2026-12-09; merged into main, b65acf9), with C2
as its reference. Two changes to Flash-Next's `--batch-verify` start, both with the user's approval: idle sessions
give their first positions back before the batched programs (21.1), and the build frees tinygrad's cache of freed
buffers after each count (21.2). With `--batch-verify`, 8 sessions do not fit on this file. It was measured at
`--sessions 4`, the user's choice (21.3).

### 21.1 Idle sessions' first positions given back before the batched programs

- **The problem.** C5's start backs every session's first 16,384 positions (468 MiB), then builds or loads the
  batched programs on top. With 16 sessions on `UD-IQ4_XS` it once took the machine to 7.9 GiB (19).
- **The change** (`tinyllm.sessions.flash_verify_serve`). The start releases sessions 1 to N − 1 before
  `VerifyBatch.capture`, as C6's start did (19.1). The capture backs the sessions of each count again (0 to B − 1),
  so the gain is the sessions past the largest count: 8 × 468 MiB with 16 sessions.
- **After it,** the 16-session start on `UD-IQ4_XS` ran the agent pattern down to 8.9 GiB at its lowest. At 2 and 4
  users it ran as in 18.6:

| | 2 users | 4 users | 8 users |
|---|---|---|---|
| Later turns: first token median (18.6) | 3.27 s (3.24) | 3.33 s (3.35) | 21.63 s (9.50) |
| Their prompts reused (18.6) | 81% (81%) | 80% (80%) | 21% (31%) |
| Side requests: first token median (18.6) | 0.57 s (0.57) | 0.64 s (0.64) | 2.51 s (1.00) |
| Total tok/s (18.6) | 45.2 (45.8) | 53.5 (53.5) | 34.4 (39.6) |

  - **8 users ran worse,** and the cause is not established.
    - A second branch start gave later turns after 19.97 s (p90 49.75), 21% of their prompts reused, 37.8 tok/s in
      total, with 59 give-ups.
    - Main's 16-session start, tried the same night as a control, was stopped at its start at 7.8 GiB: the fault
      this change fixes. So main has no same-day run beside 18.6's.
    - The programs took 2.0 and 2.2 GiB of the positions at the branch's two starts, against 1.5 at 18.6's. Main's
      own starts range from 1.5 to 2.2 GiB, and at 8 sessions main and the branch both took 2.2 (17.8 GiB left for
      positions on both). That left 6.1–6.2 GiB for positions against 6.7: about one conversation fewer, at a load
      where 16 streams already give positions up all the time.
- **Replays** (`tools/agent_bench.py`, 8 greedy requests, `--sessions 8 --batch-verify`). Main's start, main's start
  again and the branch's second start gave identical request lines. The branch's first start was one token off from
  the first request (101 against 102 tokens out on the same prompt) and so diverged after it. Its second start shows
  this is start-to-start variation on the same tree, as in 18.8.

### 21.2 The build frees tinygrad's cache after each count

- **The problem.** On `UD-Q4_K_XL` the first `--sessions 8 --batch-verify` start was stopped by the guard at 7.9
  GiB, 77 s after the model loaded. Then `--sessions 4 --batch-verify` was stopped at 7.9 GiB, about 5.5 minutes
  into the build.
  - The estimate before them was wrong. It set the budget against what the programs keep (5.8 GiB in the start that
    built them on `UD-IQ4_XS`, 18.9), not against the build's peak. On `UD-IQ4_XS` that peak was about 10 GiB: 14.2
    GiB were left for positions after taking 5.8, and the free memory went down to 14.8.
- **Measured without a change** (a scratch driver doing what the start does, with an empty kernel cache and 4
  sessions). Each count's build left 1.76, 1.73 and 1.93 GiB in tinygrad's cache of freed buffers: its first call's
  buffers, and the kernel search's. The start freed that cache only after the last count. The build of 4 sessions
  rose 5.6 GiB above what it kept. With the first two counts' leftovers on top it went below the floor, which is
  where the server was stopped.
- **The change** (`VerifyBatch.capture`, `tinyllm.sessions.flash_verify_step`). After each count the capture waits
  for the GPU, collects and frees tinygrad's cache. No program changes, and no set's key covers the file.
  - In the driver, the free memory then went down to 8.44 GiB at its lowest.
  - The server's first start, also with an empty kernel cache (the worst case), built the set of 2 to 4 sessions in
    525.8 s and went down to 9.9 GiB.
  - A replay on `UD-IQ4_XS` (`--sessions 8 --batch-verify`, its set loaded) was identical to main's.
- **Kernel searches.** The two stopped starts had written their kernel searches into tinygrad's shared cache
  (`~/.cache/tinygrad/cache.db`), which would lighten a later build. So the build measurements ran with an empty one.

### 21.3 Starts and memory on `UD-Q4_K_XL`

| Start | For positions | Lowest free | Programs |
|---|---|---|---|
| `--sessions 8` | 4.1 GiB (146,700 positions) | 8.7 GiB | |
| `--sessions 8 --batch-verify`, the first | | stopped at 7.9 GiB | |
| `--sessions 4` | 10.2–10.4 GiB | 14.6–15.0 GiB | |
| `--sessions 4 --batch-verify`, the first (empty kernel cache) | 6.2 GiB | 9.9 GiB | the set of 2 to 4 sessions built in 525.8 s, 3.8 GiB |
| `--sessions 4 --batch-verify`, later starts | 9.2 GiB | 13.7–13.8 GiB | loaded in 6.6 s, 0.8 GiB |

- **8 sessions do not fit with `--batch-verify`.** `--sessions 8` alone leaves 0.7 GiB above the floor, and loaded
  programs take 0.8 GiB besides the build's peak. The user chose 4 sessions over a smaller pool of positions.
- **The rows check** (`tools/flash_verify_rows_check.py`, 4 sessions) passed:
  - at 4, 3 and 2 sessions the sessions agreed at every cycle, with their states equal at the accepted rows;
  - back and forth, one-row plain decoding agreed with the next token at 394 of 407 steps (`UD-IQ4_XS`, 18.4: 397
    of 403; decision 3 lets batched rows round apart from one row).

### 21.4 Measured: N requests decoding at once (`tools/batch_bench.py`, as in 18.5)

| Clients | C2 (`--sessions 8`): total | C5 (`--sessions 4 --batch-verify`): total | C5: per-request median | C5 on `UD-IQ4_XS` (18.5): total |
|---|---|---|---|---|
| 2 | 44.8 | 59.6 | 29.8 | 62.4 |
| 3 | 44.6 | 65.5 | 21.8 | 69.3 |
| 4 | 45.2 | 78.9 | 19.7 | 78.7 |

C5 is 33%, 47% and 75% above C2's total. Drafts were accepted 64%, 77% and 56% of the time, at 2.30, 1.79 and 2.63
tokens a cycle.

### 21.5 Measured: the agent pattern (`tools/concurrent_bench.py`, as in 18.6), 4 sessions

| | C5, 2 users | C2, 2 users | C5, 4 users | C2, 4 users |
|---|---|---|---|---|
| Later turns: decode median | 23.1 | 16.5 | 9.9 | 7.7 |
| Later turns: first token median (p90) | 3.10 s (3.42) | 3.38 s (6.76) | 21.14 s (41.72) | 24.70 s (38.63) |
| Their prompts reused | 81% | 81% | 13% | 13% |
| Side requests: first token median | 0.56 s | 0.60 s | 12.81 s | 3.50 s |
| Total tok/s | 44.6 | 38.9 | 32.2 | 26.8 |

- 4 users make 8 streams, more than 4 sessions hold, so on both paths a conversation's session goes to another
  stream between its turns. No session gave its positions up for memory.
- C5's side requests started later at 4 users than C2's (12.81 s against 3.50 s), with every stream queuing for the
  4 sessions.

### 21.6 Measured: a request alone (`tools/sessions_bench.py`, as in 18.7)

| Server | Prompt, per-request median | Decode, per-request median | Cycle, ms (the three requests) |
|---|---|---|---|
| `--sessions 1`, first start | 1,282 tok/s | 47.2 tok/s | 69.3, 69.7, 71.1 |
| `--sessions 4 --batch-verify` | 1,268 tok/s | 48.5 tok/s | 69.3, 68.7, 69.2 |
| `--sessions 1`, second start | 1,288 tok/s | 48.3 tok/s | 69.5, 68.8, 69.1 |
| `--sessions 4 --batch-verify`, its first start (empty kernel cache) | 1,246 tok/s | 47.7 tok/s | 70.4, 69.5, 70.2 |
| `--sessions 4` | 1,263 tok/s | 47.6 tok/s | |

- **Within 3%:**
  - **On alternated starts:** cycles within 1% of `--sessions 1`'s, the same cycle counts and accepted drafts on
    every start, and prompts 1.1–1.6% below.
  - **The start that built the set:** prompts 2.8–3.3% below.
- **A short request 4 s into a long prompt** got its first token after 1.97–2.06 s, within the bound (2.92–3.09 s).
  With one session it waited 13.31–13.39 s.

### 21.7 The draft count (`tools/flash_verify_probe.py`, as in 18.3)

Total tok/s at 4 sessions on tinyllm's sources, 30 timed cycles (2 and 3 sessions in one process, 4 in another,
so that no build sat on another's leftovers):

| Sessions | 1 draft | 2 drafts | 3 drafts | 4 drafts | `DRAFTS` | `UD-IQ4_XS` (18.3) |
|---|---|---|---|---|---|---|
| 2 | 57.8 | 68.4 | 67.1 | 70.8 | 2 | 61.8, 74.6, 69.3, 61.1 |
| 3 | 69.6 | 72.0 | 85.9 | 60.7 | 1 | 75.5, 73.6, 76.5, 84.9 |
| 4 | 74.1 | 87.9 | 99.8 | 101.0 | 3 | 80.7, 83.2, 97.3, 86.6 |

- **On the bench's prompts,** which accept fewer drafts, 18.3 set `DRAFTS` by a session's tokens a cycle with k
  drafts (1.79, 2.36, 2.80 and 3.13). With this file's cycle times those give:
  - at 2 sessions, 55.3, 60.1, 61.0 and 56.4: two drafts within 3% of the most, as `DRAFTS` says;
  - at 4 sessions, 70.7, 74.5, 80.7 and 77.6: three drafts are the most, as `DRAFTS` says;
  - at 3 sessions, 64.7, 62.9, 69.7 and 45.8: three drafts 8% above `DRAFTS`' one (on `UD-IQ4_XS` they were level:
    70.1 and 69.6).
- The decode bench's 65.5 tok/s at 3 clients (21.4) matches the one-draft estimate. A table per file would change
  Flash-Next's code and its set's key, as on Qwen4 `UD-Q8_K_XL` (20.4): not changed, left to the user.
- A session in another place beside others gave identical results at every count and draft count.

### 21.8 The criteria on `UD-Q4_K_XL`

| Criterion (section 9, 18.9) | Status |
|---|---|
| If decision 4 leaves `UD-Q4_K_XL` room for the programs | at 4 sessions, with 21.2's change: the build went down to 9.9 GiB, and loaded programs leave 9.2 GiB for positions. Not at 8 (21.3) |
| Per-request medians and totals against Gufo's chat-prompt rows and C0's Gufo baseline, or against C0's prediction, whichever is lower | met at 2 and 4, where the lower is C0's prediction on this file (13.6: 42.3 and 58.4 in total, 21.2 and 14.6 a request): 59.6 and 78.9 in total, 29.8 and 19.7 a request (21.4). Against Gufo, below its agent-pattern baseline at 2 users (44.6 against 54.6, 13.4, 8 sessions). Not measured at 8, which does not fit |
| Never below C2's total at the same occupancy | met: 59.6, 65.5 and 78.9 against 44.8, 44.6 and 45.2; on the agent pattern 44.6 and 32.2 against 38.9 and 26.8 (21.4, 21.5) |
| The draft count by occupancy | holds at 2 and 4; at 3 three drafts would give about 8% more on this file by 18.3's estimate, not changed (21.7) |
| Outputs as decision 3 says | met: the rows check passed at 2, 3 and 4 (21.3) |
| One session within 3% of today | met: cycles within 1% and prompts 1.1–1.6% below on alternated starts (21.6) |
| Section 7's proof for 21.1 and 21.2 | replays identical to main on `UD-IQ4_XS` (`--sessions 8 --batch-verify`): the branch's second and third starts; its first differed by one token, start-to-start variation (21.1). CPU tests pass |
