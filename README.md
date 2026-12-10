# ugollm

An OpenAI-compatible LLM server for quantized GGUF models, built on [tinygrad](https://github.com/tinygrad/tinygrad)
and tuned for AMD Strix Halo (Ryzen AI Max, `gfx1151`) under Linux. It serves Qwen3.8-Flash-Next and
Qwen4-35B-A3B at their native contexts (262,144 and 1,048,576 tokens), drafts with the models' own
multi-token-prediction (MTP) blocks, and runs several requests at once in batched draft-and-verify cycles.
Website: <https://uvar-apps.github.io/ugollm/>.

Formerly tinyllm (renamed on 2026-12-10, since many other projects use that name). The git history and the tags up
to `phase-2` keep the old name; GitHub redirects the old repository address here.

One request at a time: a coding agent's Python and Rust session replayed by `tools/agent_bench.py` (8 greedy steps,
prompts of 4k to 23k tokens, each step reusing the previous one's state), per-request medians on one Strix Halo machine
with 128 GB, measured on 2026-12-10 with `--sessions` and `--batch-verify` as in the quickstart below (4 sessions on
Qwen3.8-Flash-Next `UD-Q4_K_XL`, 8 on the others; a request alone runs as it would without them):

| Model file | Decode | Prefill | Time to first token (steps 2–8) |
|---|---|---|---|
| Qwen4-35B-A3B `UD-Q4_K_XL` | 80.1 tok/s | 2,135 tok/s | 1.25 s |
| Qwen4-35B-A3B `UD-Q8_K_XL` | 55.2 tok/s | 1,900 tok/s | 1.50 s |
| Qwen3.8-Flash-Next `UD-IQ4_XS` | 57.6 tok/s | 1,063 tok/s | 1.48 s |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | 57.1 tok/s | 1,122 tok/s | 1.50 s |

Prefill here is each step's new part, 1.3k to 4.8k tokens; a long prompt prefills faster on Qwen3.8-Flash-Next
(16,384 tokens of code at about 1,260 tok/s). Earlier runs of the same replay gave Qwen4-35B-A3B 83.0 and 55.6 tok/s
decode (docs/05-qwen4-35b-a3b.md, section 11).

Why `UD-IQ4_XS` is not faster than `UD-Q4_K_XL`, though smaller: one token at a time it is, reading about 5.4 GB
a token against 6.3 (its dense layers mostly Q6_K instead of Q8_0, its experts in IQ types) and decoding at 29.3
tok/s against 26.6. With MTP drafting the lead is gone:
- about 14 ms of a 75 ms cycle is drafting, from the same MTP file and draft head on both, and attention, the
  DeltaNet scan and host work are the same too;
- the verify reads each weight once for 5 tokens, so unpacking counts, and Q6_K and the IQ types (looked up in
  tables) cost more instructions per weight than Q8_0 and Q4_K;
- the verify's kernels were tuned on `UD-Q4_K_XL`'s types.

Prefill is slower on `UD-IQ4_XS` for the same reason: a 2,048-token pass took 2,549 ms against 2,406. The cycle was
profiled on `UD-Q4_K_XL` only, so the part played by unpacking is inferred, not measured
(docs/04-qwen3.8-flash-next.md, sections 1, 3, 5, 14 and 15).

One prompt from a chat client: "write a 0-1 BFS graph traversal algorithm in Rust", sent once to each model file
from the Jan client on 2026-12-10, with the same flags. Decode rate as Jan reports it; one run each, and Jan's side
requests (such as the chat's title) may have decoded beside it:

| Model file | Decode | Generated | Prompt (as Jan counts it) |
|---|---|---|---|
| Qwen4-35B-A3B `UD-Q4_K_XL` | 116 tok/s | 2,472 tokens | 30,735 tokens |
| Qwen4-35B-A3B `UD-Q8_K_XL` | 76 tok/s | 2,791 tokens | 17,368 tokens |
| Qwen3.8-Flash-Next `UD-IQ4_XS` | 69 tok/s | 2,668 tokens | 14,931 tokens |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | 79 tok/s | 4,145 tokens | 47,550 tokens |

A long code answer drafts well, and these models write the code twice, in their reasoning and then in the answer,
so the second copy is drafted in copied blocks (`--copy`). Each run's answer has its own length and content: the rows
are not a comparison between files.

Total decode rate with N requests decoding at once (`--batch-verify`), and in brackets each request's rate, on the same
machine (docs/07-concurrent-requests.md, sections 17, 18, 20 and 21). Without the flag the requests take turns, and the
total stays near one request's rate (last column):

| Model file | 2 at once | 4 at once | 8 at once | Taking turns |
|---|---|---|---|---|
| Qwen4-35B-A3B `UD-Q4_K_XL` | 94.8 tok/s (47.3) | 132 tok/s (33.0) | 170 tok/s (21.3) | about 79 tok/s |
| Qwen4-35B-A3B `UD-Q8_K_XL` | 73.0 tok/s (36.5) | 99.5 tok/s (24.9) | 123.0 tok/s (15.3) | about 55 tok/s |
| Qwen3.8-Flash-Next `UD-IQ4_XS` | 62.4 tok/s (31.1) | 78.7 tok/s (19.4) | 107.0 tok/s (13.4) | 45.8–47.3 tok/s |
| Qwen3.8-Flash-Next `UD-Q4_K_XL` | 59.6 tok/s (29.8) | 78.9 tok/s (19.7) | 4 sessions at most | about 45 tok/s |

Qwen3.8-27B still serves, but is no longer worked on.

```bash
git clone https://github.com/uvar-apps/ugollm
```

```bash
cd ugollm && uv sync
```

```bash
uv run ugollm serve Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --sessions 8 --batch-verify --port 8000
```

Or, without a checkout, install only the command with uv and run `ugollm serve` with the same arguments:

```bash
uv tool install git+https://github.com/uvar-apps/ugollm@phase-2.1
```

uv keeps tinygrad at the commit ugollm is pinned to, and takes the newest allowed versions of the other packages
rather than those in `uv.lock`; the same line with a newer tag and `--force` upgrades it. The tests, the `tools`
scripts and the recorded baselines in `bench` need the checkout.

Then point any OpenAI client at `http://127.0.0.1:8000/v1`. The first start with a model compiles its programs and
saves them (with these flags about 25 to 30 minutes for Qwen4-35B-A3B, 25 to 45 for Qwen3.8-Flash-Next); later
starts load them and are ready in 1 to 4 minutes, most of it reading the model file. Requirements and details are in
[Setup](#setup) and [Serving](#serving).

`ugollm serve` answers OpenAI's chat and completions APIs, with streaming, reasoning, tool calls, stop strings,
seeds and logprobs. Built so far: the single-stream server (phase 1), concurrent requests (phase 2,
docs/07-concurrent-requests.md) and MTP speculative decoding (from phase 3). Below it sit the tools every phase is
measured against: model inspection, a benchmark harness with recorded baselines, and an oracle harness that checks
outputs against tinygrad's own engine and against llama.cpp.

- [docs/01-research-findings.md](docs/01-research-findings.md): what was measured and why the design looks the way it does
- [docs/02-design.md](docs/02-design.md): architecture and decisions
- [docs/03-implementation-plan.md](docs/03-implementation-plan.md): phases, exit criteria and status
- [docs/04-qwen3.8-flash-next.md](docs/04-qwen3.8-flash-next.md): Qwen3.8-Flash-Next, research, plan and results
- [docs/05-qwen4-35b-a3b.md](docs/05-qwen4-35b-a3b.md): Qwen4-35B-A3B, research, plan and results
- [docs/06-qwen4-own-code.md](docs/06-qwen4-own-code.md): how Qwen4-35B-A3B runs on code of its own, and the proof
  that no other model changed
- [docs/07-concurrent-requests.md](docs/07-concurrent-requests.md): serving several requests at once, research and plan; step C0's probes and baselines in its section 13, step C1 (Qwen4's `--sessions`) in section 14, step C2 (Flash-Next's) in section 15, step C3 (Qwen4's batched decoding, `--batch`) in section 16, step C4 (Qwen4's batched draft and verify, `--batch-verify`) in section 17, step C5 (Flash-Next's, `--batch-verify`) in section 18, step C6 (prompts beside decoders, tried and shelved) in section 19, the last pass on Qwen4 `UD-Q8_K_XL` in section 20 and on Flash-Next `UD-Q4_K_XL` in section 21 (`tools/flash_verify_probe.py` and `tools/flash_verify_rows_check.py`: Flash-Next's own; `tools/verify_probe.py`: a batched cycle's cost and rows alike; `tools/verify_batch_rows_check.py`: a built set's rows alike; `tools/batch_bench.py`: N requests decoding at once; `tools/concurrent_bench.py`: N users of a server with an agent's side requests; `tools/rows_probe.py`: a decode step's cost against rows and invariance across row counts)
- [HANDOFF.md](HANDOFF.md): for whoever takes the project over: where it stands, setting up a machine, validating a
  change, the open items and the decisions already made; [AGENTS.md](AGENTS.md): the rules for coding agents

## Setup

Requires Python 3.11 or newer, [uv](https://docs.astral.sh/uv/), and `clang` on the path (tinygrad's CPU backend).
For the AMD GPU path: the `amdgpu` kernel driver with `/dev/kfd`, and ROCm's compiler library `libamd_comgr`.

```bash
uv sync
```

```bash
tools/fetch_dev_models.sh
```

```bash
tools/build_ref_llamacpp.sh
```

The first installs ugollm with tinygrad pinned to an exact commit (`uv tool install`, above, installs only the command).
The second downloads Qwen3.5-0.8B (same architecture as Qwen3.8-27B) in two quantizations, 1.4 GB together. The third
builds a CPU-only llama.cpp used as an independent reference; it is optional.

## Serving

```bash
uv run ugollm serve Qwen3.8-27B-UD-Q4_K_XL.gguf --ctx 32768 --port 8000
```

It loads the model, compiles its programs (about 95 s for the 27B), and listens on
`http://127.0.0.1:8000/v1` (`--host 0.0.0.0` to accept other machines, `--api-key` to require a bearer token).
Routes: `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics` (Prometheus).

`/metrics` (no API key) reports:
- **requests:** running, waiting, finished by reason;
- **tokens:** prompt, generated, reused from saved state;
- **speculative decoding:** steps, drafted and accepted tokens;
- **latency histograms:** queue time, time to first token, whole request, prompt prefill, decode, time per
  output token, and the time between streamed tokens.

Decode speed is `generation_tokens_total` over `request_decode_time_seconds_sum`. A speculative step streams its
tokens together, so the time between tokens is mostly under a millisecond, with one longer gap per step.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="none")
reply = client.chat.completions.create(
    model="Qwen3.8-27B",
    messages=[{"role": "user", "content": "What is 17 * 23?"}],
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},  # Qwen3.8 thinks unless told not to
)
print(reply.choices[0].message.content)
```

- Chat prompts go through the model's own Jinja template, rendered in a sandbox. `chat_template_kwargs` and
  `reasoning_effort` pass through to it.
- Reasoning comes back as `reasoning_content`; tool calls as OpenAI `tool_calls`, with argument types taken from the
  request's tool schemas.
- Sampling: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`,
  `logit_bias`, `seed`, `logprobs` and `top_logprobs`. Unset values default to the model file's recommendation
  (Qwen3.8: temperature 1.0, top-k 20, top-p 0.95).
- One request runs at a time (Qwen4 and Flash-Next can hold several, `--sessions` below). Others wait, at most `--max-waiting` of
  them (16 by default); beyond that the server answers 429. A client that disconnects cancels its request.
- Prompt reuse: a request that extends the previous conversation reuses its state. One that departs from it, as a
  coding agent's next step does when the chat template re-renders the last reply without its reasoning, resumes from
  the nearest of up to eight copies of the recurrent state (`--state-checkpoints N`, 157 MB each on the 27B, 0 to
  turn them off). Copies are taken before each prompt's last prefill chunk and every 256 generated tokens. Usage
  reports the reused tokens as `prompt_tokens_details.cached_tokens`. With Flash-Next and its MTP block the stretch
  that ends a prompt is one call, padded to a fixed length, and the prompt's copy is the state that call keeps 256
  rows before its end: 0.12 to 0.28 s less to the first token of an agent's step than with a call to the copy's
  position and a short one after it (docs/04-qwen3.8-flash-next.md, section 15).
- On Qwen3.8-27B `UD-Q4_K_XL`, decode runs at 12.5 tok/s and a long prompt prefills at about 317 tok/s. Greedy
  decoding, and top-k up to 32 with temperature, top-p and min-p (Qwen3.8's defaults), sample inside the decode
  program on the GPU; penalties, logit bias and other top-k values sample on the host, at about 12 tok/s.

- Speculative decoding (`--speculative K`, default 3 when the GGUF has an MTP block, 0 turns it off): each step
  drafts K tokens with Qwen3.8's built-in MTP block and verifies them in one pass of the main model, which samples
  every position itself. `--draft-model Qwen3.8-27B-DFlash2-Q4_K_M.gguf` drafts with DFlash2 instead, seven tokens
  per step from one pass of a 1.1 GB drafter: on the 27B about 50 tok/s on code and reasoning, 31 on average over
  mixed prompts, against 35 and 28 with the MTP block (research findings, sections 5.7 and 5.8). Output is the same as without speculation, token for token, greedy or seeded: the verify
  computes bit for bit what one-token decoding computes (`tools/rollback_check.py`). Drafts use a Q4_0 copy of the
  output head made at load; Qwen3.8-Flash-Next's copy keeps only its first 98,304 tokens, faster for English and
  code but poor for Chinese, Japanese and Russian, whose tokens mostly lie above (`UGOLLM_DRAFT_HEAD=q4` copies the
  whole head, `output` uses the model's own, `q4:<rows>` keeps the first rows). Qwen3.8-Flash-Next drafts 4 and
  continues the chain by 3 more when all 4 have a draft-head probability of 0.9 or more (`--extend N`, 0 turns it
  off): +14% on sampled long-context code, +4 to 5% greedy, prose level (docs/04-qwen3.8-flash-next.md, "Longer
  chains when the drafts are sure"). Sampled requests on Qwen3.8-Flash-Next draw their drafts from the draft head at
  their own temperature, top-k and top-p, and accept them by speculative sampling (with probability min(1, p / q),
  a rejected one replaced from what is left of p): the output is distributed as plain decoding's, but a seed no
  longer gives plain decoding's tokens. On the user's pi coding session +7 and +16% per request against drafting the
  most likely tokens; `--draft-temperature off` brings back seed-identical outputs (docs/04-qwen3.8-flash-next.md,
  "Speculative sampling for sampled requests"). Greedy requests are unchanged. Requests that sample on the host
  decode one token at a time. `/metrics` counts drafts and accepted drafts.
- Qwen3.8-Flash-Next (`UD-Q4_K_XL` and `UD-IQ4_XS`, pass the first of the four shards) serves with its chat template
  and tool calls, at its own 262,144-token context unless `--ctx` gives another (the full cache takes about 7 GiB
  more than 32,768). A `--ctx` past 262,144 takes `--yarn dynamic` (the native rotation while a conversation fits,
  then the smallest whole YaRN factor that covers it, as Gufo) or `--yarn fixed` (one factor for everything, as
  llama.cpp's `--rope-scaling yarn`): `UD-IQ4_XS` serves 524,288 with 20.7 GiB left, about 44 KiB a position
  (docs/04-qwen3.8-flash-next.md, section 17). Its sparse attention runs on ugollm's kernels (`qsa`): each token reads at most 2,051 positions,
  so decode does not slow with the context. In an agent's conversation on `UD-Q4_K_XL` (32k context, 4k to 20k
  tokens) it decodes at 25–27 tok/s. It prefilled at 560–650 tok/s there before the grouped sparse attention and the
  fused residual mix; 16,384 tokens of code now prefill at about 1,260 tok/s. Prefill runs in passes of 2,048 tokens, with
  expert layers grouped by expert (both files' expert types). The first start of the server spends about
  7 minutes tuning tinygrad's kernels (`--beam`), cached for later starts. Prompt reuse works as on the 27B (113 MiB per
  state checkpoint). Its 28.8 GB n-gram table stays in the file, and ugollm reads the 16 rows each token needs in
  parallel. See docs/04-qwen3.8-flash-next.md.
- Flash-Next's MTP block ships in a GGUF of its own (`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`). `ugollm serve`
  finds it next to the model, in the directory above, or in an `MTP` directory of either (`--mtp` names one), and
  then drafts 4 tokens a step: on `UD-Q4_K_XL` code decodes at 52–55 tok/s and prose at 34–35, against 26–28
  plain. The verify here computes what one-token decoding computes up to rounding, not bit for bit, so a greedy
  output can leave plain decoding's where two tokens are nearly tied (docs/04-qwen3.8-flash-next.md, section 15).
  `--draft-model Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` drafts with that model's DFlash2 drafter instead; on this
  machine it is slower than the MTP block.
- With the MTP block the server also drafts blocks copied from earlier text of the conversation (`--copy 15`, the
  default for Flash-Next; `--copy 0` turns it off): when the last 16 tokens occurred before and the MTP block
  drafts what followed there, the next 15 tokens are verified in one pass. A reply that repeats a file with a small
  change decodes at about 110 tok/s, against 62 with MTP drafts alone and 28 plain.
- Flash-Next can hold several requests at once too (`--sessions N`, default 1), as Qwen4 does (below), with its MTP
  block or the DFlash2 drafter. With `--yarn dynamic` each session has a YaRN factor of its own: a conversation that
  grows past 262,144 positions rotates only its own keys again. Memory is tight on `UD-Q4_K_XL`:
  - the caches are backed as a session's positions grow (29.25 KiB a position, 468 MiB at a time);
  - each session holds about 1.5 GiB besides (its own state, its 8 checkpoints, its programs' copies), and 5 GiB
    more with the drafter, whose cache is held whole;
  - 2 sessions leave 13.0 GiB for positions, 8 leave 4.2 GiB, and 16 do not fit (`UD-IQ4_XS` leaves more: 27 GiB
    with 2 sessions and the drafter).

  A request alone runs within 2% of one session's rate, with the same tokens. A short request that arrives during
  a 19,000-token prompt starts after 1.9 s, against 13 s with one session. With an agent's user and its side
  requests on 2 sessions, a later turn's first token came after 3.06 s and reused 81% of its prompt, against 6.16 s
  with one session (Gufo: 2.48 s). With 2 users on 4 sessions it came after 3.38 s, and with 4 users on 8 after
  3.92 s, though some turns lost their conversation to the small pool. Making the sessions adds 11 s to the start
  for 2, 35 s for 8 (docs/07-concurrent-requests.md, section 15).
- With `--batch-verify` (and `--sessions 2` or more), Flash-Next too runs its decoding requests in batched cycles
  when 2 or more decode at once: one call drafts for them all with the MTP block and one verifies their drafts, 1 to
  3 drafts a request by how many decode (2, 1, 3, 2, 3, 3 and 3 at 2 to 8). A request alone takes its own cycle,
  with 4 drafts, continued chains and copied blocks, as with `--sessions` alone: on alternated starts its cycles ran
  within 2% of `--sessions 1`'s.
  - With N requests decoding at once (`UD-IQ4_XS`), the total rate was 62.4 tok/s at 2, 69.3 at 3, 78.7 at 4 and
    107.0 at 8, against 45.8 to 47.3 with `--sessions` alone. Each request decoded at 31.1, 23.1, 19.4 and 13.4 tok/s
    (22.7, 15.5, 11.7 and 5.8).
  - With an agent's users (16 sessions, greedy), the total was 45.8 tok/s with 2 users, 53.5 with 4 and 39.6 with 8,
    against 36.3, 35.8 and 33.0 with `--sessions` alone; sampled (temperature 0.7, 8 sessions), 42.0 and 55.1 with
    2 and 4 users, against 37.2 and 43.2. Gufo gave 54.6, 64.5 and 71.7 on `UD-Q4_K_XL`. With 8 users on 16
    sessions, later turns started later (9.5 s against 5.4 s): the programs' memory leaves fewer positions, and the
    prompts are fed a call at a time (docs/07-concurrent-requests.md, section 18).
  - Drafts are exact, as on Qwen4. A request's text may depend on how many requests decode beside it, not on its
    place or its neighbours: `tools/flash_verify_rows_check.py` checks a built set. On the set served, one
    difference between sessions appeared in about 7,950 checked cycles and did not come back (section 18.4).
  - The programs (2 to 8 sessions) are built at the first start, which takes about 21 minutes more, and are kept
    beside Flash-Next's own. Later starts load them in about 7 s. They take about 2 GiB of the memory for positions
    (5.8 GiB in the start that builds them). `--batch-verify` refuses `--draft-model`, `--yarn` and
    `--speculative 0`.
  - On `UD-Q4_K_XL` (docs/07-concurrent-requests.md, section 21), 8 sessions leave no room for the programs: use
    `--sessions 4`. The programs of 2 to 4 sessions take about 9 minutes to build at the first start (free memory
    down to 8.4–9.9 GiB) and 0.8 GiB once loaded, leaving 9.2 GiB for positions. With N requests decoding at once, the
    total was 59.6 tok/s at 2, 65.5 at 3 and 78.9 at 4, against about 45 with `--sessions` alone; each request
    decoded at 29.8, 21.8 and 19.7 tok/s. With 2 agent users the total was 44.6 tok/s against 38.9, later turns
    starting after 3.10 s against 3.38 s. 4 users make 8 streams, more than 4 sessions hold, so their conversations
    push each other out.

- Qwen4-35B-A3B (`UD-Q4_K_XL` and `UD-Q8_K_XL` from `unsloth/Qwen4-35B-A3B-GGUF`, pass the first of the two shards)
  has Flash-Next's `qwen4exp` architecture at half its size, and runs on code of its own (`src/ugollm/qwen4`):
  `ugollm serve` hands a Qwen4 file to it, and apart from that one dispatch nothing other models run was changed for
  it (docs/06-qwen4-own-code.md). It serves at its native 1,048,576-token context unless `--ctx` gives another. On an
  agent's Python and Rust session (8 greedy steps, 4k to 21k tokens of prompt), per-request medians: `UD-Q4_K_XL`
  prefills at 2,164 tok/s and decodes at 83.0 tok/s (Gufo 0.40.0 with MTP: 82.1), `UD-Q8_K_XL` at 1,939 and 55.6.
  Measured on the first port and not re-run since (docs/05-qwen4-35b-a3b.md, section 11):
  plain decoding at about 53 and 36 tok/s; at 1M positions `UD-Q4_K_XL` decoding at 36.5 tok/s plain and 71.6 with
  drafts and prefilling at about 825 tok/s, and recalling all three passphrases planted in a 1,036,178-token prompt;
  at the full context, about 76 GiB in use with `UD-Q4_K_XL` and about 93 GiB with `UD-Q8_K_XL` (28 GiB left
  available). See docs/05-qwen4-35b-a3b.md, sections 11 to 16.
- Its chat prompts come from a port of the model's official encoder (`encoding_qwen4.py`), not from the GGUF's Jinja
  template, which gives other token ids where message text spells a control token (such as `<think>`) or a tool
  result ends in a newline. `reasoning_effort` takes `xhigh`, `high` (the default), `low` and `off`, with OpenAI's
  `none`, `minimal`, `medium` and `max` mapped to them; `chat_template_kwargs` `{"enable_thinking": false}` turns
  reasoning off as on Qwen3.8.
- It drafts with the MTP block inside its own file (`--mtp` and `--draft-model` are refused): 2 drafts a cycle
  (`--speculative`: 0 turns drafting off, 1 is refused), chains continued by 3 more when the drafts are sure
  (`--extend`), and copied blocks of 15 (`--copy`). Its block is right far less often past its first draft than Flash-Next's, in llama.cpp too, so
  more drafts are slower (docs/05-qwen4-35b-a3b.md, section 13). As on Flash-Next the verify computes what one-token
  decoding computes up to rounding, not bit for bit. `UD-Q8_K_XL`'s MTP block is BF16: its experts are re-encoded as
  Q8_0 at load, which changes only which drafts are kept.
- Qwen4 can hold several requests at once (`--sessions N`, default 1). Each session holds one conversation's state.
  The server runs one prefill call or one draft-and-verify cycle at a time, taking turns between the running
  requests:
  - a short request that arrives during a long prompt starts after the call in flight;
  - a conversation's next turn goes to the session that holds it, so an agent's side requests no longer push its
    conversation out.

  The attention caches are backed with memory as a session's positions grow (24.75 KiB a position, 396 MiB at a
  time), out of what is free at the start less 8 GiB. Each session holds 1.4 GiB besides. When memory runs short,
  idle sessions give theirs up, the one idle longest first, and the oldest running request takes the memory of
  younger running requests, which end with an error. One request decodes at a time, so the total rate is one
  request's, shared (but see `--batch` and `--batch-verify` below). Give a session per stream: an agent's user makes
  two, its conversation and its side requests. With 8 sessions and 4 such users, a later turn's first token came after
  1.84 s and reused 80% of its prompt, against 36.7 s and nothing reused with one session; with 16 sessions and 8
  users, after 2.29 s (docs/07-concurrent-requests.md, section 14). Making the sessions adds to the start: 15 s for
  4, 49 s for 16.
- With `--batch` (and `--sessions 3` or more), when 3 or more requests decode at once, one call decodes them all:
  the weights and experts are read once for every row, and each row keeps its own session's caches and state.
  Fewer take turns with drafting, as above, so a request alone ran 1.7% below `--sessions 1`. After decoding load
  it ran 7% below on 2 of 9 starts, and plain `--sessions 8` slowed too on 1 of 5 (the cause is not traced,
  docs/07-concurrent-requests.md, section 16).
  - With N requests decoding at once, the total rate was 89 tok/s at 3, 101 at 4 and 132 at 8, against about
    79 tok/s taking turns at each count. Each request decoded at 29.6, 25.2 and 16.5 tok/s.
  - With an agent's users (16 sessions), the total was 75.6 tok/s with 4 users and 75.1 with 8, against 61.6 and
    60.4 taking turns. Later turns started as soon, or sooner (docs/07-concurrent-requests.md, section 16).
  - With more than one session, a request's text may depend on how many requests decode beside it: a batched row
    rounds apart from one-row decoding, as the MTP verify does. A request's text does not depend on which row or
    neighbours it has: that held for every set built so far, and since a new kernel search could choose other
    code, `tools/batch_rows_check.py` checks a newly built set.
  - The batched programs (3 to 8 rows) are built at the first start, which takes about 4 to 5 minutes more, and
    are kept beside Qwen4's own. Later starts load them in seconds. They take 2.9 GiB of the memory for positions
    (5.5 GiB in the start that builds them). `--batch` refuses `--yarn`.
- With `--batch-verify` (and `--sessions 2` or more; not with `--batch`), when 2 or more requests decode at once,
  each cycle drafts for them all in one call and verifies their drafts in another: one draft a request (two when 5
  decode), the weights and experts read once for every row. A request alone takes its own draft-and-verify cycle,
  as with `--sessions` alone: on alternated starts it ran within 1.9% of `--sessions 1`.
  - With N requests decoding at once, the total rate was 94.8 tok/s at 2, 115 at 3, 132 at 4 and 170 at 8, against
    81, 89, 101 and 132 with `--batch`. Each request decoded at 47.3, 38.3, 33.0 and 21.3 tok/s.
  - With an agent's users (16 sessions), the total was 66.1 tok/s with 2 users, 82.8 with 4 and 88.2 with 8,
    against 55.6 taking turns, 75.6 and 75.1 with `--batch`; later turns started after 1.70 to 1.89 s. Gufo gave
    83.0, 98.7 and 122.1: what is left is the prompts, fed a call at a time (docs/07-concurrent-requests.md,
    section 17).
  - Drafts are exact: a sampled request keeps a draft when its own sample is that token, so its text has the
    distribution it would have alone. Copied blocks and continued chains (`--extend`) run only while a request
    decodes alone.
  - As with `--batch`, a request's text may depend on how many requests decode beside it, not on its place or its
    neighbours: that held for the set served, and `tools/verify_batch_rows_check.py` checks a newly built set.
  - The programs (2 to 8 sessions) are built at the first start, which takes about 7 to 10 minutes more, and are
    kept beside Qwen4's own. Later starts load them in about 9 s. They take 5.3 GiB of the memory for positions
    (12.2 GiB in the start that builds them). `--batch-verify` refuses `--yarn` and `--speculative 0`.
  - On `UD-Q8_K_XL` (docs/07-concurrent-requests.md, section 20), with N requests decoding at once, the total was
    73.0 tok/s at 2, 86.1 at 3, 99.5 at 4 and 123.0 at 8, against 53.7, 67.9, 79.2 and 104.7 with `--batch` and
    about 55 taking turns; each request decoded at 36.5, 28.6, 24.9 and 15.3 tok/s. With an agent's users (16
    sessions), the total was 53.3 tok/s with 2 users, 59.7 with 4 and 65.9 with 8; later turns started after 2.12
    to 2.38 s. Its programs took 15.4 minutes to build (10.7 GiB in that start) and load in 6.2 s, 6.5 GiB.
- `ugollm bench`, `ugollm inspect`, `ugollm oracle check`, and `tools/profile_step.py`, `context_bench.py`,
  `spec_check.py` and `verify_rows_check.py` run the other models' code: on a Qwen4 file they do not run Qwen4's.
  Measure it through its server, and check its records as in Commands below.

- Start-up: the server keeps its compiled programs between starts, for every model. The first start with a model,
  with other settings, or after a change to tinygrad or to ugollm's `tg` sources compiles them (about 15 minutes for
  Flash-Next, 2 to 3 for the 27B) and saves them; later starts load them and are ready about 65 s after launch on
  Flash-Next (40 s of it loading the model) and 24 to 29 s on the 27B, with outputs the same bit for bit
  (`tools/program_cache_check.py`). They live under `~/.cache/ugollm/programs` (`--program-cache DIR` or
  `UGOLLM_PROGRAM_CACHE`; `0` compiles at every start), about 55 MB for Flash-Next, the four most recently used
  sessions kept. See docs/04-qwen3.8-flash-next.md, section 16. A KFD call the kernel driver answers with EAGAIN or
  EINTR is made again for up to 2 s (`ugollm.kfd_retry`, logged as `ugollm.kfd`): on kernel 7.2, mapping host
  memory sometimes returns EAGAIN, and a load that failed on it used to rebuild the programs for 15 minutes.
- Stopping: on SIGTERM, also when a service manager sends it to the whole process group as llama-swap does, the
  server ends its running requests as cancelled, kills tinygrad's compile worker processes and ends at once
  (`ugollm.server.shutdown`). A signal to the group used to kill those workers while one held their pool's lock, and
  Python's exit then waited on that lock forever: the server stopped answering but kept its memory.
- Qwen4-35B-A3B keeps its programs apart, so they never evict other models': in a directory beside that one, its
  name with `-qwen4` (`~/.cache/ugollm/programs-qwen4` by default; `--program-cache DIR` names it directly), about
  44 MB a file. Its first start compiles them in
  about 13 minutes, also after a change under `src/ugollm/qwen4` (which recompiles only Qwen4's); later starts load
  them and serve about 25 s after launch.

`tools/openai_sdk_check.py --base-url ...` runs the phase 1 checks against a running server; `tools/spec_check.py`
compares speculative and plain decoding on a model.

## Commands

The examples use Qwen3.8-27B's files, which have recorded baselines in `bench/baselines`. `inspect`, `bench` and
`oracle check` take Qwen3.8-Flash-Next's files too; for Qwen4-35B-A3B they would run the other models' code, not
its own, so measure Qwen4 through its server.

Describe a model file and the memory a serving configuration needs. Reads only the header, opens no device:

```bash
uv run ugollm inspect Qwen3.8-27B-UD-Q4_K_XL.gguf --ctx 32768 --slots 4
```

Measure prefill and decode speed, one fresh process per configuration, and compare with the recorded baseline:

```bash
uv run ugollm bench Qwen3.8-27B-UD-Q4_K_XL.gguf --rows 1,4,8 --compare bench/baselines/strix-halo.qwen3.8-27b-ud-q4_k_xl.json
```

Re-run a stored reference record and check that tokens and logits still match:

```bash
uv run ugollm oracle check tests/golden/qwen35-0.8b-q8_0.amd.json
```

Compare a stored record with llama.cpp running the same file on the CPU:

```bash
uv run ugollm oracle reference tests/golden/qwen35-0.8b-q8_0.amd.json
```

Qwen4-35B-A3B's records are checked on its own code, not with `ugollm oracle check`:

```bash
uv run python -m ugollm.qwen4.oracle check tests/golden/qwen4/qwen4-35b-a3b-ud-q4_k_xl.amd.json --device amd
```

Its reference is a newer llama.cpp (v1.1.1), since the default build refuses its `qwen4` pre-tokenizer:

```bash
UGOLLM_REF_DIR=.ref/v1.1.1 LLAMACPP_TAG=v1.1.1 tools/build_ref_llamacpp.sh
```

```bash
uv run ugollm oracle reference tests/golden/qwen4/qwen4-35b-a3b-ud-q4_k_xl.amd.json --server .ref/v1.1.1/llama.cpp/build/bin/llama-server
```

A model argument is a path, or a bare file name searched for under `~/.cache/models`
(override with `UGOLLM_MODEL_DIR`).

## Devices

`--device auto` (the default) picks the AMD GPU when a supported one is present and the CPU otherwise;
`uv run ugollm device` shows the choice. On AMD, ugollm always uses the kernel-driver interface
(`DEV=KFD+AMD`). tinygrad's userspace PCI driver unbinds the GPU from the kernel, which takes the display
down on a machine whose GPU also drives the screen; ugollm refuses that configuration unless
`UGOLLM_ALLOW_AMD_USERSPACE=1` is set.

## Kernels

ugollm adds its own GPU kernels where tinygrad has no fast path (`src/ugollm/tg/kernels/`):

| Kernel | Weights | Qwen3.8-27B, tinygrad's path → ugollm's |
|--------|---------|--------------------------------------------------|
| `dense` | BF16, F16 | BF16 file decode: 0.47 → 4.23 tok/s |
| `dense_mm` | BF16, F16, prefill (multiples of 16 rows) | BF16 file prefill: 34.5 → 117.4 tok/s; UD-Q8_K_XL: 156 → 197 tok/s |
| `q4` | Q4_0, Q4_1 | Q4_0 file decode: 4.62 → 13.58 tok/s |
| `q45k` | Q4_K, Q5_K, prefill up to 32 rows | UD-Q4_K_XL: 20% less time in these layers, output bit-identical to tinygrad's |
| `iq4xs` | IQ4_XS, prefill up to 32 rows | UD-Q4_K_XL: 18% less time in these layers, output bit-identical to tinygrad's |
| `q6k` | Q6_K, prefill only | Q6_K file prefill: 123 → 162 tok/s (decode was already at the limit) |
| `q8` | Q8_0, prefill only | Q8_0 file prefill: 131 → 210 tok/s (with fixed-length chunks, below) |
| `attention` | one-token attention and the speculative verify, gfx11 | DFlash2 cycle at 32k: 309 → 154 ms; at 128k: 404 → 283 ms |
| `moe` | expert layers in Q5_0, Q5_1, Q2_0; expert calls of 2 to 15 rows (the speculative verify) with their grid ordered by output, so that rows sharing an expert read it together | Qwen3.8-Flash-Next (not the 27B): one token's expert down projection 0.85 → 0.11 ms; `UD-Q4_K_XL` decode 6.9 → 26.6 tok/s with the rest of F1; MTP decoding 44.5 → 48.9 tok/s on six prompts, bit for bit then (51.4 with the 98,304-token draft head, now the default); since each row's chunks are summed in one wave (`CHUNKS_IN_WAVE`, one more ms off a cycle) the rows round differently from decoding's |
| `moe_mm` | expert layers in prefill (Q4_K, Q5_K, Q5_1, Q8_0), grouped by expert, gate and up fused; the choice of experts and the routing tables for large calls | Flash-Next `UD-Q4_K_XL`: one 2,048-token Q4_K gate call 83.5 → 5.0 ms; choosing 10 of 512 experts for 2,048 tokens 0.61 → 0.07 ms, the routing tables 0.62 → 0.06 |
| `hc` | Flash-Next's gated residual in prefill: stream norm and inject gates in one kernel, which in large calls also takes the residual update of the sublayer before; the mix read from that kernel's fp16 tiles | 2,048-token pass 2,674 → 2,520 ms; later, 16,384 tokens of code 1,222–1,231 → 1,263 tok/s |
| `delta` | the DeltaNet block in prefill (fixed-length calls of 32 rows or more): convolution, norms and output gate in three kernels, its scan with a state row on four lanes | 128-token calls, UD-Q4_K_XL: 355–359 → 372–373 tok/s; Q8_0: 364–365 → 373–374. Flash-Next 2,048-token pass: the block 295 → 155 ms; 16,384 tokens of code 1,010 → 1,089 tok/s |
| `qsa` | Qwen3.8-Flash-Next's sparse attention above a 2,048 context, gfx11 | decode step at position 16,000: 196 → 40.5 ms; agent benchmark decode 5–12 → 25–27 tok/s |

They are on by default. `UGOLLM_KERNELS=none` (or a subset, such as `dense`) selects tinygrad's own paths for
comparison. `tools/dense_kernel_check.py`, `tools/q4_kernel_check.py`, `tools/prefill_kernel_check.py` and
`tools/moe_kernel_check.py`, `tools/moe_mm_check.py`, `tools/moe_route_check.py`, `tools/moe_rows_check.py`, `tools/qsa_check.py`,
`tools/delta_scan_check.py`, `tools/deltanet_check.py` and `tools/tile_layout_check.py` check them on the GPU; `tools/profile_step.py --set` compares kernel settings inside the model.

Qwen4-35B-A3B runs its own copies where it needs something else (`src/ugollm/qwen4/tg/kernels/`; the figures are
the first port's, docs/05-qwen4-35b-a3b.md, sections 12 to 15): the tiled kernel
with BF16 and F16 weights (its `UD-Q8_K_XL` prefills at 2,231 tok/s instead of 1,344), `moe_mm` with Q6_K experts
(`UD-Q4_K_XL` prefill 1,070 → 2,420 tok/s), and `qsa` with wider loads and a two-level selection for few-row
calls deep in its context (a decode step at 1M positions 50.1 → 27.4 ms). `tools/qwen4_prefill_kernel_check.py`,
`tools/qwen4_moe_mm_check.py` and `tools/qwen4_qsa_check.py` check them; `tools/qwen4_route_check.py` checks that the
model reaches the copies and never the originals.

Large prefill calls of Q8_0 and Q6_K layers run on a tiled kernel (`gemm.py`). For layers with many inputs and few
outputs, the kernels that produce the layer's activations write them tile by tile, as that kernel reads them:
Flash-Next's dense Q8_0 layers take 427 ms of a 2,048-token pass instead of 553 (docs/04-qwen3.8-flash-next.md,
section 14). Its F32 expert router runs there too.

The matrix-core kernels share one loop (`wmma.py`). `dense_mm` and `q8` reserve local memory they do not use, which
lowers the occupancy the compiler schedules for; it then issues each step's loads at once instead of in rounds, and
the BF16 kernel runs up to 3.4 times faster per layer (`densemm.py` has the details).

On AMD, full prefill chunks also run through a program compiled for exactly the chunk size
(`UGOLLM_STATIC_CHUNKS=0` turns this off). With a symbolic token count tinygrad runs some elementwise kernels, such as
the feed-forward gate, several times slower. Prefill at chunk 32 / 128, tok/s, before fixed-length chunks, with
them, and with the BF16 prefill kernel, the Q8_0 occupancy limit and a scheduling hint as well:

| File | Before | Fixed-length chunks | Now |
|------|--------|---------------------|-----|
| `UD-Q4_K_XL` | 196.5 / 290.1 | 261.9 / 370.0 | 261.9 / 370.0 |
| `UD-Q8_K_XL` | 141.9 / 204.7 | 156.4 / 237.4 | 196.3 / 348.6 |
| `Q8_0` | 175.1 / 273.8 | 195.7 / 338.6 | 209.9 / 361.7 |
| `BF16` | 34.5 / – | – | 117.4 / 233.2 |

The cost is a second compiled program: the first prompt whose length is not a multiple of the chunk compiles the
variable-length one on first use.

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest
```

```bash
uv run pytest -m gpu --ignore=tests/test_qwen4_gpu.py
```

```bash
uv run pytest -m gpu tests/test_qwen4_gpu.py
```

The first runs on the CPU: unit tests, plus the development model through tinygrad's engine and against
llama.cpp when those are installed (skipped otherwise); the server's tests drive it through the OpenAI SDK with a
scripted model. The second re-checks the stored GPU records, checks the kernels, and serves the development model
through the SDK; it needs the AMD GPU and the models the records were captured from. The third checks
Qwen4-35B-A3B in a run of its own: its kernels at full prefill size, its records on its own code, and that
`UD-Q4_K_XL`, through every program the server builds at 1M positions, reaches its copies and never the originals
(`tools/qwen4_route_check.py`, which takes the other file as an argument); it needs both Qwen4 files.

The GPU runs together take about 2 h 20 min, and the second fails on Qwen3.8-27B's records where its files are
missing (`-k "not qwen3.8-27b"` leaves them out). On this machine CPU and GPU share one memory pool, so every
test, check, build and server runs alone, through `tools/guard.sh LOG -- command`. See
[AGENTS.md](AGENTS.md) and [HANDOFF.md](HANDOFF.md), section 3.

Layout: `src/ugollm` (the package: `server`, `frontend`, `engine`, `runner`, `models`, `weights`, `tg`, where the
single-stream code of the other models meets tinygrad, `sessions`, concurrent requests (`qwen4*` and `flash*`
files for each model), and `qwen4`, Qwen4-35B-A3B's own code; `server/serve.py` dispatches to each), `tests` (with reference records in `tests/golden`, Qwen4's in `tests/golden/qwen4`),
`bench/baselines` (recorded performance), `tools` (checks, build, fetch and one-off measurement scripts, the job
guard `guard.sh`, `compare_lines.py` for replay proofs), `site` (the website).

The website is plain HTML in `site/`, checked by `tests/test_site.py` with the rest of the CPU suite and published
by `.github/workflows/pages.yml`, which runs only when started by hand after a push to `main` that changes `site/`
(`gh workflow run pages.yml --repo uvar-apps/ugollm --ref main`); nothing else runs on GitHub. Its numbers come
from this README, so a measurement changed here changes there too; `tests/test_version.py` keeps its version that
of the release. See [tools/site/README.md](tools/site/README.md).

## License

MIT, see [LICENSE](LICENSE).
