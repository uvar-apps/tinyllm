# Qwen4-35B-A3B: research and plan

Status: research 2026-12-04 (sections 1–10; the GPU was not used: the user was testing their own server). Steps Q0–Q7 built 2026-12-04 and 2026-12-05 on branch `qwen4`, results in sections 11–16. That branch changed code other models run; on main Qwen4's support is rebuilt on code of its own, `tinyllm.qwen4` (docs/06), and section 11 says how these results map to it.

Sources:
- the local GGUF files (unsloth `UD-Q4_K_XL` and `UD-Q8_K_XL`, revision `85a51187d937`), read with `tinyllm.weights.gguf`;
- the model card and `config.json` (`Qwen/Qwen4-35B-A3B`, `unsloth/Qwen4-35B-A3B-GGUF`);
- llama.cpp:
  - b12675, the reference build in `.ref/`;
  - upstream master: commit `74e7f4465`, "model: qwen4" (#33626), 2026-12-03;
- tinygrad:
  - the pinned commit `cdabdcba`;
  - upstream commit `77a5e1944`, "llm: qwen4 support" (#19722), 2026-12-04;
- Gufo 0.40.0 (`~/projects/gufo`, branch `gufo-org` at `816c2f8a`):
  - `src/models/qwen4_35b_a3b/`;
  - `docs/models/qwen4-35b-a3b.md`;
  - `docs/internal/models/qwen4-35b-a3b/`;
  - `tests/fixtures/chat_template_hf_goldens.json`.

## 1. Summary

**Same architecture as Flash-Next.** Qwen4-35B-A3B is a `qwen4exp` GGUF, the architecture Qwen3.8-Flash-Next previewed ("a preview of the Qwen4 architecture" in its own metadata). It has the same parts:
- Gated DeltaNet and QSA sparse attention in a 3:1 pattern;
- four gated residual streams;
- a routed and shared expert mixture;
- the hashed n-gram embedding at block 1;
- one MTP block.

It is about half of Flash-Next in every dimension: 40 blocks of width 2,048, 256 experts with 8 routed. Its native context is 1,048,576. tinyllm's Flash-Next work (sections 11 to 17 of doc 04) carries over: kernels, the sparse attention, prompt reuse, MTP drafting, copied blocks, the program cache.

**What does not carry over as is:**
- **Fused weights.** The final converter writes three pairs of weights as one tensor each: `attn_qkv_gate` = [qkv | gate], `ssm_beta_alpha` = [beta | alpha], `hc_*_down_inject` = [down | inject]. The pinned tinygrad has no names for them.
- **MTP block location.** The block is in the model's own file (`blk.40`), not a separate GGUF. tinyllm loads a residual-stream MTP block only from a separate file.
- **Tokenizer.** The pre-tokenizer is named `qwen4`: Qwen3.5's split with `ignore_merges`. The pinned tinygrad and llama.cpp b12675 both refuse it.
- **Chat format.** A new template:
  - a reasoning-effort system turn (`xhigh`, `high`, `low`, `off`);
  - tight `<think>…</think>` with no newlines;
  - a `tool` role;
  - a `{% generation %}` tag that tinyllm's Jinja environment cannot compile.
- **New type combinations:**
  - Q6_K expert down projections (the Q4 file);
  - BF16 nearly everywhere outside the experts (the Q8 file), including the MTP block's experts.
- **Context.** 1,048,576 native, four times Flash-Next's.

**Targets on this machine.** Gufo 0.40.0, `UD-Q4_K_XL` only:
- prefill 3,336 tok/s on 2,048 tokens;
- 58.2 tok/s plain decode;
- 82.1 tok/s with the built-in MTP block.

llama.cpp is at 1,282 tok/s prefill and 42.5 tok/s decode. Nothing on this machine runs `UD-Q8_K_XL` except llama.cpp.

## 2. Architecture

Checked against the GGUF metadata, llama.cpp's `qwen4exp.cpp` and Gufo's `Config::Profile()`. Indices are 0-based.

| | Qwen3.8-Flash-Next | Qwen4-35B-A3B |
|---|---|---|
| Blocks | 48; the MTP block in a separate GGUF | 40, plus the MTP block as `blk.40` of the same file (`nextn_predict_layers` 1, `block_count` 41) |
| Width (4 residual streams) | 2,560 (10,240) | 2,048 (8,192) |
| Gated residual rank | 320 | 256 |
| QSA attention | 24 query heads | 16 query heads |
| DeltaNet value heads | 48 | 32 |
| Experts | 512 × 640, 10 routed, shared 640 | 256 × 512, 8 routed, shared 512 |
| N-gram table | 320,001,536 × 160 (16 heads of about 20M rows) | 160,003,584 × 128 (16 heads of about 10M rows) |
| Native context | 262,144 | 1,048,576 |
| Layer pattern in the file | `full_attention_interval` 4 | `attention.recurrent_layers` (41 flags) as well; same pattern |
| Vision | `mmproj-BF16.gguf` | `mmproj-BF16.gguf`, 0.9 GB, not downloaded |

Unchanged between the two:
- **QSA:** 2 KV heads of 256, q/k norm, sigmoid output gate. The indexer has 4 heads of 128, keys pooled over 4 positions, and a budget of 2,048 positions.
- **DeltaNet:** 16 QK heads of 128, conv kernel 4, sigmoid gate.
- **Rotary:** 64 dimensions, θ 1e7, M-RoPE sections 11/11/10.
- **Experts and n-gram embedding:** softmax routing normalised over the top k, a sigmoid-gated shared expert; the n-gram embedding has the same hash multipliers and the same EOS rule.

**What the fused weights are.** llama.cpp b12675 already reads them ("try the merged [a | b] weight the converter writes, else the separate ones"). Each is the two weights' rows one after the other: the first rows are `a`, the rest `b`. For the gated residual both parts are divided by 4 before the split, as before.

**The vocabulary.** The vocabulary and merges are byte for byte Flash-Next's. Six tokens changed from user-defined to control: `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`. tinygrad's tokenizer treats both kinds as special, so prompts encode the same way.

## 3. The two files

Both are two shards. The HF metadata's sha256 for the Q4 shards matches Gufo's lock file, and so do the sizes on disk. The Q8 folder holds six stale `.incomplete` downloads from earlier attempts, 25 GB in all, so its shards' hashes must be checked before they are trusted.

| Role | `UD-Q4_K_XL` (36.2 GB) | `UD-Q8_K_XL` (62.3 GB) |
|---|---|---|
| Token embedding | IQ4_NL | Q8_0 |
| N-gram table (stays in the file) | IQ4_NL, 11.5 GB | Q8_0, 21.8 GB |
| DeltaNet `attn_qkv_gate`, `ssm_out` | Q8_0 | BF16 |
| DeltaNet `ssm_beta_alpha` | Q8_0 | Q8_0 |
| QSA q, k, v, output | Q8_0 | BF16 |
| QSA indexer | BF16 | BF16 |
| Gated residual up | Q8_0 | BF16 |
| Gated residual `down_inject` | Q8_0 | Q8_0 |
| Shared expert | Q8_0 | BF16 |
| Router | F32 | F32 |
| Expert gate/up | Q5_K (blocks 0–15), Q4_K (16–39) | Q8_0 |
| Expert down | Q5_K (blocks 0–15), **Q6_K** (16–39) | Q8_0 |
| Output head | Q6_K | Q8_0 |
| N-gram key/value projections | BF16 | BF16 |
| MTP block (`blk.40`) | Q5_K throughout, experts included | **BF16 throughout, experts included** |
| GPU part (without the n-gram table) | 24.7 GB | 40.5 GB |

**Beta and alpha.** Flash-Next stored them as F32 and Qwen4 as Q8_0, so the small-float path fixed in doc 04 section 15 ("A session's first prompt") does not apply here.

## 4. Memory on this machine

Per context token:
- **K/V:** 22 KiB = 11 QSA layers (10 plus the MTP block's) × 2 heads × 256 × K and V × F16.
- **Indexer keys:** 3 to 5 KiB, as for Flash-Next.
- **Total:** about 25–27 GiB at 1,048,576 positions.

The DeltaNet state is 30 layers × 32 heads × 128 × 128 × F32 = 63 MiB a sequence.

| Native 1,048,576 context | `UD-Q4_K_XL` | `UD-Q8_K_XL` |
|---|---|---|
| Weights on the GPU | 23 GiB | 38 GiB |
| Caches | about 27 GiB | about 27 GiB |
| Program buffers (doc 04: 0.2–0.8 GiB a program) | about 10–15 GiB | about 10–15 GiB |
| N-gram table in the page cache | 10.7 GiB | 20.3 GiB |
| Estimated total of the 123 GB | about 70–75 GiB | about 95–100 GiB |

These are estimates; Q2's first start measures them. `tinyllm inspect` says "State layout for 'qwen4exp' is not modelled yet": it has no memory plan for this architecture, Flash-Next included.

Two things are new at 1M:
- the per-layer K and V buffers reach 1 GiB each;
- the n-gram table of the Q8 file is twice the size of Flash-Next's table in RAM terms, at 20 GiB.

## 5. Cost of one decode token

Bytes read for one plain decode token, from the tensor sizes in the files:

| Part | `UD-Q4_K_XL` | `UD-Q8_K_XL` |
|---|---|---|
| DeltaNet projections, 30 layers | 1.07 GB | 2.02 GB |
| QSA projections and indexer, 10 layers | 0.32 GB | 0.57 GB |
| Gated residual mixers, 2 × 40 | 0.36 GB | 0.52 GB |
| Shared expert and router | 0.22 GB | 0.34 GB |
| Routed experts, 8 × 40 | 0.67 GB | 1.07 GB |
| Output head | 0.42 GB | 0.54 GB |
| N-gram projections | 0.04 GB | 0.04 GB |
| **Total** | **3.1 GB: 14.4 ms at 215 GB/s, about 69 tok/s** | **5.1 GB: 23.7 ms, about 42 tok/s** |

**Q4 file.** Gufo measures about 3.0 GB a step at 58 tok/s, about 170 GB/s. With half of Flash-Next's bytes and about as many kernels per token, launch and host time are a larger share of a step than on Flash-Next. That makes the kernel count and the host work matter more here.

**Q8 file.** The BF16 layers make it read 65% more than the Q4 file.

## 6. Reference engines on this machine

All on Strix Halo, as of 2026-12-04:

| Engine, file | Prefill, 2,048 tokens | Plain decode | Speculative decode |
|---|---|---|---|
| Gufo 0.40.0, `UD-Q4_K_XL` | 3,306–3,336 tok/s at depth 0; 3,010–3,123 at 32k | 58.2 → 56.2 at 32k | MTP 82.1 tok/s, 56% of drafts kept (built-in block, re-encoded to Q8_0 at load); 75.9 with the separate `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` |
| llama.cpp `59b71652` (Gufo's table) | 1,282 → 752 at 32k | 42.5 → 35.4 at 32k | — |
| tinyllm | — | — | — |

Gufo's notes that matter here:
- **Loading:** it slices the fused weights' rows at load, so its kernels see separate tensors.
- **Re-encoding:** it re-encodes the IQ4_NL embedding to Q8_0 (exact) and the Q6_K expert down projections to Q8_0 (not exact). It keeps the Q6_K head as stored.
- **Chat:** it follows the official encoder (`encoding_qwen4.py`), not the GGUF's Jinja template, which the model card calls "for backward compatibility only". The encoder tokenizes every data segment on its own, so a message's last characters never merge with the template's next newline. Its goldens pin the official encoder's rendered bytes and token ids for 10+ cases.
- **Quality:**
  - top-1 agreement with llama.cpp is 97.2% (mean KL 0.019) on 1,029 positions, and 88.5% at 7,493 tokens with the sparse indexer active;
  - a 190-token tool prompt with thinking off is an open outlier for both engines;
  - its MTP output is byte-identical to plain decoding.
- **Its experiments:**
  - a one-launch decode mixer at rank 256: +3.6–4.6% decode;
  - WMMA attention for 16 heads: +10–18% prefill;
  - Q5_K in its 128-row expert kernel: +15% prefill;
  - a 65,536-row draft head: rejected against 98,304.

## 7. Upstream code

**tinygrad.** `77a5e1944` (#19722, 2026-12-04, +32/−17 in `llm/model.py`) adds Qwen4:
- it keeps the fused weights as one `Linear` each and splits the output: one matmul instead of two;
- it reads `attention.recurrent_layers`;
- it maps the `qwen4` tokenizer preset to Qwen3.5's.

The pin `cdabdcba` is 184 commits behind it. tinyllm hooks into many of tinygrad's internals, so the plan ports this change rather than moving the pin.

**llama.cpp.** b12675 loads the fused weights and the in-file MTP block, but stops at `unknown pre-tokenizer type: 'qwen4'`. Upstream `74e7f4465` (#33626) adds:
- `qwen4` = the `qwen35` split with `ignore_merges`;
- the 35B model type;
- the tight think form and the `<|im_start|>tool` role in the tool-call parser;
- `reasoning_effort: "off"`.

The oracle needs a build at or after that commit (upstream now tags releases `v1.x`; the latest is v1.1.1, 2026-12-04). It goes in a separate directory (`TINYLLM_REF_DIR`), so Flash-Next keeps b12675.

## 8. What tinyllm needs

Checked on the CPU on 2026-12-04:
- `ChatTemplate` on the Qwen4 template fails: `TemplateSyntaxError: Encountered unknown tag 'generation'`.
- `GGUFTokenizer` on the Qwen4 file fails: `Invalid tokenizer preset 'qwen4'`.
- tinygrad's `_encode_word` already takes a whole pre-token that is in the vocabulary as one token, which is `ignore_merges`.

1. **Frontend:**
   - the `qwen4` preset (Qwen3.5's split);
   - a no-op `generation`/`endgeneration` Jinja extension, as Hugging Face's `apply_chat_template` provides;
   - `reasoning_effort` mapped to the template's levels, as Gufo does: `none` → `off`, `minimal` and `low` → `low`, `medium` and `high` → `high`, higher → `xhigh`. Today the server passes the field through, and the template raises on anything but its four values;
   - the reply router: tight `</think>` (it already strips newlines after it, so this is a check), the `<function=…>` tool calls (unchanged), and the tool role in history;
   - checks against Gufo's official-encoder goldens (rendered bytes and token ids). Where the Jinja path differs from the official encoder, a Qwen4 encoder of our own that tokenizes segment by segment, like Gufo's `kQwen4` dialect.
2. **Loader:** a `gguf_parse` hook, like `tinyllm.tg.yarn`'s:
   - split each fused tensor's rows into the names the pinned graph and tinyllm's kernels (`deltafuse`, `hc`) already use, as byte ranges of the mapped file with no copy;
   - give the 4 inject rows to the mixer kernel as a float32 matrix (`hc.norm_inject` reads `inject.weight` as one).
3. **MTP block from the model's own file:**
   - `tl_mtp.load` builds the 27B's kind of block, and only `load_streams` (separate files) builds the residual-stream kind with its renames. A stream block read from `blk.40` needs the same renames plus the fused splits.
   - `serve` turns copied blocks and chain extension off unless the block came from a separate file (`copy=copy if k and mtp`), so both would silently be off here.
4. **Kernels.** From the dispatch code, to be confirmed in a kernel profile:
   - **Q6_K experts** are missing from `moe_mm` (grouped prefill): the down projections of 24 blocks of the Q4 file would run on generic code.
   - **BF16 experts** (the Q8 file's MTP block) have no kernel in decode, the verify or prefill.
   - **The mixer's up projection** is fused into the mix only for Q8_0 and Q6_K (`hc.mix`). The Q8 file's BF16 up projections, and the Q4 file's MTP block in Q5_K, take the generic expression.
   - The rest have kernels from Flash-Next or the 27B:
     - BF16 dense layers: `dense`, `densemm`;
     - Q8_0 and Q6_K: `gemm`, `q8`;
     - Q4_K and Q5_K: `q45k`, `moe_mm`;
     - the IQ4_NL embedding: `embedding.lookup`;
     - n-gram rows of any type: `ngram.FileRows` works by row size.
5. **Per-model settings.** Every `ARCH_*` table in `serve.py` and `upstream.py` is keyed by `qwen4exp`, so this model inherits all of Flash-Next's measured settings:
   - chunk 2,048, BEAM 2;
   - 4 drafts, copy 15, extend 3;
   - the 98,304-row draft head;
   - the native context as the default.

   They need a key that tells the two models apart, and values measured on this one.
6. **Memory plan.** The `qwen4exp` state layout in `tinyllm.models.spec`, for both models. Then the first starts at 1,048,576 can be checked against an estimate.
7. **Oracle and tests:**
   - llama.cpp at or after `74e7f4465`;
   - goldens for both files;
   - the GPU tests that take a model (verify rows, MTP, checkpoints, QSA beyond 2,051 positions) run on this model too.

   Flash-Next's goldens must not move.
8. **Native 1,048,576 context.** The first time the sparse attention runs past 262,144 positions, with 1 GiB K and V buffers. Recall far into the context, as YaRN was checked with `tools/yarn_needle.py`.

## 9. Plan

| Step | Work | Done when |
|---|---|---|
| Q0. Ground | sha256 of the four shards against the HF metadata; the reference llama.cpp at or after `74e7f4465` in its own directory (a CPU build, while the machine is free); a worktree; `KEPT` for two more program sets | Hashes match; the reference loads both files and tokenizes like `tokenizer_check.py` expects |
| Q1. Frontend (CPU only) | Item 1 of section 8; tests | Gufo's 10+ official-encoder cases render and tokenize to their hashes (or a documented reason they cannot); server unit tests pass |
| Q2. Correct and served, `UD-Q4_K_XL` | Items 2, 5 and 6; plain decode; goldens; Flash-Next goldens unchanged | Top-1 agreement with llama.cpp in Flash-Next's range (93–96%; Gufo has 97.2%), also past 2,051 positions; `openai_sdk_check` functional checks pass; the server starts at 1,048,576 under the memory watchdog |
| Q3. Kernel gaps, `UD-Q4_K_XL` | Q6_K in `moe_mm`; a kernel profile of a prefill pass and a decode step with no generic kernels left of any size | Prefill of 2,048 tokens and plain decode measured against Gufo's 3,336 and 58.2 |
| Q4. MTP from the model's file | Item 3: the stream block from `blk.40`; copy and extend on; draft count and head measured for this model | Speculative decode measured against Gufo's 82.1 on the same kind of text; rollback checks pass (`verify_rows_check`, `mtp_check`) |
| Q5. `UD-Q8_K_XL` | BF16 experts (MTP block) in decode, verify and prefill; the mixer's BF16 up projection; goldens | Agreement with llama.cpp as in Q2; plain decode near its 42 tok/s ceiling |
| Q6. Long context | Item 8: correctness and speed at 262k–1M; recall at depth; prompt reuse at depth | Recall at about 1M positions; decode at 512k within Gufo's depth slope (−3% at 32k) or explained |
| Q7. Speed | Toward Gufo on both files: one-matmul fused projections (as upstream tinygrad), the one-launch decode mixer at rank 256, prefill tiles for 16 heads | Within Flash-Next's distance from Gufo or better: prefill ≥ 70% and decode ≥ 85% of Gufo's |

**Order and reasons:**
- **Q1 needs no GPU,** so it can go first while the machine is in use.
- **The Q4 file before the Q8 file:** Gufo runs it, so it has a full reference on this machine, and its gaps are the smaller ones (one expert type).
- **Q4, MTP, before Q5:** MTP doubled Flash-Next's decode, and Gufo gets +41% from it here.
- **Q6 stands apart from Q2:** the server serves the native context from Q2 on, but recall at depth is its own test.

## 10. Open questions and risks

- **Official encoder against the Jinja template.** If Gufo's goldens show differences, prompts rendered by the GGUF template are not the ones the model was trained on. llama.cpp uses the template too, so the oracle cannot show it. A Qwen4 encoder of our own fixes it, at the cost of one more path to keep.
  - **Answered in Q1 (2026-12-04):** the template renders the same text as the official encoder (`encoding_qwen4.py`, revision 849378c8) on all 12 of Gufo's cases, but its token ids differ in two ways:
    - message text that spells a control token (`<think>`, `<|im_end|>`) becomes that token, where the encoder keeps it as text;
    - a newline at the end of a tool result merges with the turn's own (`"Done.\n\n"` gives one `\n\n\n` token where the encoder gives `\n\n` and `\n`).
  - So Qwen4's server builds its prompts with `tinyllm.qwen4.chat.Qwen4Chat`, a port of the encoder, through its template (`tinyllm.qwen4.tg.tokenizer.Qwen4Template`). It tokenizes scaffolding and message data separately, and matches all 12 cases' rendered bytes and token ids (`tests/test_qwen4_chat.py`). It never uses the GGUF template. llama.cpp, the oracle, uses the template, so on such text its prompts differ from ours: comparisons with it should avoid it.
- **Program cache.** Two more models make six sets against `KEPT = 4`. At about 160 MB a set (641 MB for four today), raising `KEPT` to 6 costs about 0.3 GB of disk. Any edit under `src/tinyllm/tg` rebuilds every set, Flash-Next's included.
  - **On main (docs/06):** `KEPT` stays 4. Qwen4's sets are kept in a directory of their own, `<programs dir>-qwen4`, and their key also hashes `src/tinyllm/qwen4`, so an edit there rebuilds Qwen4's sets only.
- **Shared code with Flash-Next.** Most of this work runs through code Flash-Next uses: the loader hook, the MTP loader, the `qwen4exp` settings. Every step re-runs Flash-Next's goldens.
  - **What happened:** on branch `qwen4` this sharing moved Flash-Next's output, and its goldens, which do not reach those paths, did not show it (section 16). On main Qwen4 runs code of its own and nothing other models run was changed for it (docs/06).
- **1M context.** Never run in tinyllm. Possible problems: int32 offsets in buffers of 2 GiB and more, launch sizes over the live block count, and memory with the Q8 file (about 95–100 GiB estimated).
- **Not in scope:**
  - vision (`mmproj-BF16.gguf` is not downloaded);
  - the separate MTP file (Gufo: the built-in block drafts better);
  - a DFlash2 drafter (none exists for this model yet).

## 11. Q0 and Q2 results (2026-12-04)

**Where sections 11–16 come from.** They were measured on branch `qwen4`, where Qwen4's support changed code every model runs; "now" and "this branch" in them mean that branch. On main the same work is Qwen4's own code in `tinyllm.qwen4`, reached only for a Qwen4 file (docs/06), and these sections name main's places for it.
- **Re-run on main's layout** (docs/06 §4): both files through the server, whose agent-bench requests match the branch's in every logged count, with `tools/openai_sdk_check.py`'s speed request on both and all its checks on `UD-Q4_K_XL`; Qwen4's golden records, its kernel checks (pass or fail, not their timings) and the check that it runs its own code.
- **Everything else is the branch's measurement, not re-run:** among it the 1M recall (section 15), the depth tables (sections 15 and 16), the profiles and kernel timings, the start-up stage timings, and the `spec_check` and `verify_rows_check` runs. On main `tools/profile_step.py`, `context_bench.py`, `spec_check.py` and `verify_rows_check.py` run main's session: on a Qwen4 file they do not run Qwen4's code, so they do not reproduce these numbers (measure Qwen4 through its server). The options added to them on the branch are not on main: `profile_step --logits`, `context_bench --chunk` and its per-span prefill rates, `verify_rows_check --per-block` and `--noise` and its rotary-table check, and `spec_check`'s list of programs the warm-up left.
- **Golden records** were captured and checked with `tinyllm oracle` on the branch. On main Qwen4's are in `tests/golden/qwen4/`, checked on its own session (`python -m tinyllm.qwen4.oracle check`, `tests/test_qwen4_gpu.py`).
- **Flash-Next's goldens "unchanged"** (sections 11 and 12) is true but covers less than it seems: they are prefill calls of 32 tokens at a 4,096 context without drafts, so they never reach the tiled kernel's BF16 layers or the two-level selection, which Flash-Next did reach on the branch (section 16).
- **Branch `qwen4` was deleted on 2026-12-05** (last commit `411fff8`, never pushed). The commits these sections cite from it (`0ad395d`, `78da2f6`, `637a21e`, `674e7f7`, `cd28704` and others) are on no branch any more and go when git prunes unreachable commits, and what is marked as on the branch only is gone with it.

### Q0

- **Hashes.** Both `UD-Q8_K_XL` shards match the HF metadata (`fd55f4db…`, `537fac73…`), as the `UD-Q4_K_XL` shards did. The stale `.incomplete` files are not in the model folder.
- **Reference.** llama.cpp v1.1.1 (`1579b0254`, 8 commits after `74e7f4465`), CPU only, in `.ref/v1.1.1`:

  ```bash
  TINYLLM_REF_DIR=.ref/v1.1.1 LLAMACPP_TAG=v1.1.1 tools/build_ref_llamacpp.sh
  ```

  It loads both files, and `tools/tokenizer_check.py` finds 38 of 38 texts tokenized as tinyllm does on each. Flash-Next's stored `UD-Q4_K_XL` record scores the same against it as against b12675 (108/112 same top token, mean log-probability difference 0.0418), so the newer reference changes nothing for Flash-Next. Point `TINYLLM_REF_LLAMA_SERVER` (or `oracle reference --server`) at `.ref/v1.1.1/llama.cpp/build/bin/llama-server` for this model.
- **`KEPT`** became 6 on the branch. On main it stays 4, and Qwen4's sets are kept in `<programs dir>-qwen4` (docs/06 §2).

### Q2: what was built

- **The fused weights** (`tinyllm.qwen4.tg.fused`). `loading()` wraps tinygrad's `gguf_parse` as `tinyllm.tg.yarn` does, and replaces each fused tensor by the two Flash-Next has, as byte ranges of the mapped file in the file's type. The row counts come from the metadata (`ssm.inner_size`, `ssm.time_step_rank`, `hyper_connection.low_rank` and `count`). `inject` is decoded to float32, as Flash-Next's file stores it, because the mixer kernel reads it as a matrix; tinygrad then keeps it in fp16, as it keeps Flash-Next's. Nothing else changes for a file without fused tensors.
- **Settings.** On the branch, `tinyllm.models.spec.model_key` told the two models apart by architecture and width, and tables keyed by it held each model's MTP settings; Qwen4 drafted nothing by default until Q4. On main `tinyllm.qwen4.handles` tells them apart the same way (architecture `qwen4exp`, width 2,048), and Qwen4's server holds its own settings (`tinyllm.qwen4.serve`: chunk 2,048, BEAM 2, the native context, and from Q4 the MTP settings). Its MTP block is built by its own loader (section 13).
- **Memory plan** (branch only: on main `tinyllm.models.spec` has no `qwen4exp` layout, docs/06 §3). `qwen4exp` has a state layout in `tinyllm.models.spec`, for both models. Per position and sparse attention layer: K and V (2,048 bytes), the indexer's fp16 keys (256) and its float32 keys pooled over 4 positions (128). That is 24,320 bytes a position for Qwen4's 10 layers. The DeltaNet state is 63 MiB a sequence.

### Q2: correctness

Greedy records of the seven prompts of Flash-Next's golden records (the six standard ones and a 3,128-token source file, past the 2,051 positions where the sparse attention starts to select), at a 4,096 context in 32-token calls, against llama.cpp v1.1.1 on the CPU:

| Run | Same top token as llama.cpp | In llama.cpp's top 8 | Mean / max log-probability difference |
|---|---|---|---|
| `UD-Q4_K_XL`, tinyllm (`tests/golden/qwen4/qwen4-35b-a3b-ud-q4_k_xl.amd.json`) | 105 / 112 (93.8%) | 111 / 112 | 0.100 / 2.52 |
| `UD-Q4_K_XL`, tinygrad's own code (`TINYLLM_KERNELS=none`) | 105 / 112 (93.8%) | 112 / 112 | 0.118 / 2.64 |
| For comparison, Flash-Next `UD-Q4_K_XL`'s stored record | 108 / 112 (96.4%) | 112 / 112 | 0.042 / 0.76 |

- **The 3,128-token prompt:** 16 of 16 steps agree.
- **Most disagreements are near ties:** on `capital`, `json` and `long`, our top tokens and llama.cpp's are within 0.1–0.3 of each other in log probability.
- **The larger differences are on one prompt.** Mean difference per prompt: `count` 0.003, `code` 0.017, `long` 0.066, `capital` and `json` 0.072, `long-code` 0.104, `multilingual` 0.380; 0.056 without `multilingual`.
  - On `multilingual`, tinyllm's kernels and tinygrad's own code differ by 0.84 at step 6, the same order as either differs from llama.cpp: the log probability of `\n` there is −0.30, −1.14 and −0.71 in the three.
  - Two implementations of the same graph that disagree that much point to a sensitive prompt (probably an expert choice that flips), not to a fault in one of them.
  - The one token outside llama.cpp's top 8 is on that prompt.
- **The text is sound:** "The capital of France is" continues " Paris. The capital of Spain is Madrid. The capital of Italy is Rome."; the 3,128-token file continues " the order of the filters: top-k before top-p and min-p,".
- **Flash-Next's goldens are unchanged** on this branch (`test_amd_golden`, both files), and the new record reproduces.

At a 4,096 context the capture never brought available memory below 91 GiB.

### Q2: the server at its native context

`tinyllm serve` on the `UD-Q4_K_XL` file at its default, the native 1,048,576 positions (prefill chunks of 2,048, BEAM 2), under the memory watchdog:

- **Loading the weights** takes 27–28 s.
- **The first build** (no saved programs, nothing in tinygrad's search cache for these shapes) was ready after 1,564 s: 572 BEAM searches took 915 s, and compiling and capturing the 11 programs took the rest. Once the searches are cached, a build takes 606 s.
- **Memory.** Available memory never went under 46.6 GiB, and GTT reached 64.1 GiB: about 76 GiB in use, the top of section 4's estimate.
- **`tools/openai_sdk_check.py`: all pass.** It covers streaming, reasoning on and off, stop strings, seeds, a tool call, and two requests at once.
- **Speed, from the check's single request:** decode 52–53 tok/s; prefill 1,065–1,075 tok/s over 6,423 tokens (first token after 6.0 s). Gufo 0.40.0 on this machine: 58.2 tok/s plain, 82.1 with MTP, prefill 3,336. Q3 and Q7 measure this properly.
- **A first attempt stalled.** An earlier start with the same settings was not ready after 3,300 s, when the script stopped it. tinygrad's search cache got no new entry after the first two minutes. The rerun, with `BEAM_DEBUG=1` to see the searches, went through. The cause is not known; watch for it.

**Saved programs.** The first build saved nothing: "programs not saved: a buffer of 268959488 bytes on AMD is held by no object of the session", so every start would have built them again.
- That buffer is the rotary table: (1,048,576 + 2,047) positions × 64 values × 4 bytes. tinygrad makes it at an attention block's first call (`TransformerBlock._init_state`), through a cached function (`precompute_freqs_cis`).
- No object of the session holds it when the programs are saved. Such a buffer goes into the file by value only up to 256 MB (`tinyllm.tg.programs.MAX_VALUE_BYTES`). Flash-Next's table, at 262,144 positions, is 67 MB and went in by value.
- **Fix:** the session makes the table in its constructor, with the arguments of that first call (`Qwen4Session._rope_table`; on the branch `UpstreamSession`'s, for every model). tinygrad's cache then hands the blocks this tensor (on the branch, `tests/test_model.py::test_attention_blocks_use_the_sessions_rotary_table`; not carried over).
- The saved programs now find the table among the session's objects, and a start that loads them computes it again instead of reading it from the file. The 1M build saved 30 MB in 1.5 s. The next start loaded them and was ready after 49 s, 30 s of it loading the weights. All of `tools/openai_sdk_check.py` passes on the loaded programs, at the same speed.

## 12. Q3 results (2026-12-05)

### Q6_K experts in prefill

**The profile.** One 2,048-token prefill call of real code at positions 2,048–4,095 (`tools/profile_step.py --kind prefill --chunk 2048 --context 2048 --max-context 10240 --text`, DEBUG=2, kernel times summed): 1,835 ms. Of that, 1,037 ms (56.5%) was `moe_q6`: the down layers of blocks 16–39, stored as Q6_K, which `tinyllm.tg.kernels.moe_mm` did not take. They ran on tinygrad's one-row kernel, which reads a pair's expert weights once per (token, expert) pair. The next largest were the Q8_0 dense layers (`gemm_q8_0_256x128`, 180 ms).

**The kernel.** Qwen4's copy of `moe_mm` (`tinyllm.qwen4.tg.kernels.moe_mm`) decodes Q6_K, in both its block kernel and the per-wave one. The arithmetic is `tinyllm.tg.kernels.q6k`'s: the 6-bit code OR'd under 1024's exponent, minus 1,056, times d × scale rounded to fp16 once per 16 weights. A block is 210 bytes, so the kernels index it in halfwords. Groups that share low or high code words load them once per 256-weight block.
- `tools/qwen4_moe_mm_check.py` against float64 (`q6_k`, and `--qwen4` for this model's shapes, 256 experts and 8 slots): the largest relative error is 1.9e-4, as Q4_K's and Q5_K's. A down layer of 2,048 tokens takes 2.3 ms; Q5_K's takes 2.2.
- In the same profile, the Q6_K layers take 46 ms instead of 1,037, and the call 843 ms instead of 1,835.
- **The server** (1,048,576 positions, `tools/openai_sdk_check.py`'s speed request of 6,423 tokens): prefill 2,420 tok/s, was 1,070; first token after 2.65 s, was 6.0. Decode unchanged at 53.2 tok/s. Gufo 0.40.0: 3,336.
- **Golden record.** The new kernel rounds the Q6_K down layers' weights and inputs to fp16, so the record moved (two greedy flips at near-ties, on `capital` and `json`). Against llama.cpp v1.1.1, re-captured: 107/112 same top token (was 105), 111/112 in its top 8 (unchanged), mean difference 0.110 (was 0.100), max 2.61 (was 2.52). Flash-Next's records are unchanged: it has no Q6_K experts.

### The profiles as the server runs them

The profiles above ran without BEAM, in sample mode, while the server runs tinygrad's generic kernels BEAM-searched (`JITBEAM=2`) and its sessions in logits mode. That inflated two things:
- **The token embedding:** sample mode takes tinygrad's own lookup, which writes the whole IQ4_NL table out decoded (2 GB, 12 ms a call). The server's lookup (`tinyllm.tg.embedding`) decodes only the rows it reads.
- **The n-gram score** (`PLELayer`: `(norm_key(key(emb)) * norm_query(x)).sum(-1)`): 17.7 ms as a generic reduction at 8 GB/s, a fraction of a millisecond after the search.

On the branch, `tools/profile_step.py --logits` profiled a prefill call in logits mode (not on main). With `JITBEAM=2` and the server's 1,048,576 positions, the searches the server cached apply.

**Prefill**, 2,048 tokens of code at positions 2,048–4,095: 1,908 kernels, 800 ms summed, 5.9% of it generic.

| Part | ms | |
|---|---|---|
| Q8_0 dense layers (`gemm_q8_0_*`) | 258 | about 29 TFLOPS on 7.6 TFLOP |
| Experts (`moe_block_*`) | 203 | Q5_K 83, Q4_K 74, Q6_K 46 |
| Residual mixers (`hc_update_norm_inject`, 78 calls) | 80 | 128 MB of float32 streams a call at about 125 GB/s |
| Sparse attention (`qsa_*`) | 71 | |
| DeltaNet (`gated_delta_span4_shared`, `delta_*`) | 90 | |
| BF16 n-gram projections, router, the rest | about 98 | the largest generic kernel is the weighted sum over the 8 experts, 20 ms (0.49 ms a block) |

**Decode**, one sampled step at position 4,096: 3,053 kernels, 20.3 ms summed, 12.7% generic. The server measures 52–53 tok/s, 18.8 ms a step.

| Part | ms | |
|---|---|---|
| Q8_0 dense layers (`linear_q8_0_repacked`, 472 calls) | 9.07 | about 217 GB/s: at the bandwidth limit |
| Output head (Q6_K) | 1.88 | |
| Experts (`moe_q5_k`, `moe_q4_k`, `moe_q6`) | 3.47 | |
| Activation quantization (`q8_quantize`, 593 calls) | 0.78 | more calls than layers: layers that share an input quantize it again |
| About 2,000 generic kernels (mixers, norms, routing, DeltaNet glue) | about 2.6 | 1–5 µs each |

**Where the gap to Gufo is.**
- **Decode, 53 against 58.2:** the weights are read at the bandwidth limit, so what is left is the number of kernels and the work between them. That is Q7's "one-launch decode mixer at rank 256", plus one quantization per input instead of one per layer. MTP (Q4) is the larger step: Gufo gets +41% from it.
- **Prefill, 2,420 against 3,336:** the Q8_0 matmuls run at about half the matrix cores' peak, and the experts at about 20 TFLOPS. The mixers move float32 streams at 125 GB/s. These are Q7's targets, ranked by milliseconds in that order.

## 13. Q4 results (2026-12-05)

### The MTP block from the file

- **Loader.** `tinyllm.qwen4.tg.mtp.load` takes the entries of `blk.40` that `Transformer.from_gguf` leaves unused and builds the residual-stream MTP block from them (`_stream_block`), as main's `tinyllm.tg.mtp.load_streams` does from Flash-Next's separate file. The block's `nextn.hc_head_*` names become `nextn.hc_head.*`, and its inject weights are decoded to float32.
- **Rollback checks.** `tools/verify_rows_check.py` passes on `UD-Q4_K_XL`: rows are computed independently, every restore puts back the right row's state, and a continued chain is the long chain. On the branch it also checked that every attention block, the MTP block's included, uses the session's rotary table (section 11; not on main).
- **Serve defaults.** The draft head (`DRAFT_HEAD` in `tinyllm.qwen4.tg.session`) takes the head's first 98,304 rows, as Gufo does; copied blocks of 15 and chains continued by 3 are on. Drafts: 2 a cycle ("The draft count" below).

### The verify against one-token decoding

Flash-Next's verify is not bit-exact against one-token decoding (docs/04), and Qwen4's moves further: `verify_rows_check` on the same 28k tokens of code, at position 2,300:

| | Flash-Next, 5 rows | Flash-Next, 8 rows | Qwen4, 5 rows | Qwen4, 8 rows |
|---|---|---|---|---|
| Largest logit difference | 0.29–0.63 | 0.38–0.87 | 0.76–2.32 | 0.63–2.60 |
| KL(one-token ‖ verify), mean | 6.1e-4 | 3.8e-4 | 1.0e-3 | 3.2e-3 |
| State restored to row 0, against the next row's distance | 0.01 | 0.01 | 0.10 | 0.11 |

**Where the paths part** (`--per-block`: each DeltaNet block's state after the restore to row 0, against the one-token run's):
- Flash-Next: blocks 0 and 1 within 2e-7, block 2 at 3e-4, later blocks 1e-3 to 1e-2.
- Qwen4: blocks 0 to 2 within 6e-7, block 4 (after attention block 3) at 7e-4, later blocks 1e-2 to 8e-2.

The first block to part is wherever a rounding difference first tips one of decoding's 8-bit activations: a DeltaNet block in Flash-Next, an attention block in Qwen4. Every sublayer, fed the same input, gives the same row for one row and for several within 3e-7 (the check's first part).

**The noise floor** (`--noise 1e-7`): the same one-token steps, from the prompt's states with each value multiplied by 1 + 1e-7 × a normal draw, about float32 rounding:

| Qwen4 | Largest logit difference | KL mean | KL max |
|---|---|---|---|
| 5-row verify against one-token steps | 0.76–2.32 | 1.0e-3 | 3.1e-3 |
| one-token steps, nudged | 0.56–2.86 | 3.4e-3 | 1.3e-2 |
| 8-row verify against one-token steps | 0.63–2.60 | 3.2e-3 | 1.4e-2 |
| one-token steps, nudged | 0.56–2.26 | 1.9e-3 | 8.0e-3 |

So the verify is as far from one-token decoding as decoding is from itself after one rounding. This is how sensitive Qwen4's decoding is to its own rounding, not a defect of the verify. For scale: one-token decoding against llama.cpp is at KL 0.019 (section 11). A greedy speculative output may leave the plain one where the two best tokens are close, as with Flash-Next (`spec_check --tolerance`).

**Float `ssm_alpha` and `ssm_beta`, tried and reverted.** Gufo decodes these Q8_0 projections to float at load (`Stack(..., expand_q8)`), so decoding would read their input in fp16 as the verify does. KL per verify size went from 1.8e-3, 1.8e-3 and 3.4e-3 (5, 8 and 16 rows) to 1.0e-3, 3.2e-3 and 0.95e-3: no consistent change, as the noise floor predicts. The file's Q8_0 stays, as llama.cpp reads it.

### Warm-up left the verify programs to the first request

With copied blocks on, the warm-up's cycles never verified the MTP block's drafts. Its text is one token repeated, so `_copy_source` found a block to copy at every cycle, and the MTP block drafted that same token, which kept the copied block. The 18 warm-up cycles were all copied blocks, and the forced counts (`verify=` K, then K + extend) never ran.
- `verify`, `more drafts` and `verify more` were built inside the first requests that needed them: a cycle of 80 s or more with `JITBEAM=2`. `spec_check` showed 2.9 and 3.9 tok/s on the two prompts whose chains were first continued.
- They were not saved either, so every start built them again. A start that loads its programs does not log the programs it lacks.
- **Flash-Next does not have this gap.** The set main's server built and saved for Flash-Next's `UD-Q4_K_XL` file (38 programs) holds `verify`, `more drafts` and `verify more`. (An earlier version of this section inferred the opposite from program counts.)
- **Fix:** a forced count skips the copy lookup (`Qwen4Session.speculate`; on the branch `UpstreamSession.speculate`), so warm-up verifies the drafts at both sizes. Qwen4's server logs the programs a build did not run as a warning (main's server logs them as information); on the branch `spec_check` printed them too.
- **After the fix**, `spec_check` with the same settings plus `--repeat` (K 4, extend 3, copied blocks of 15, 256 tokens a prompt):
  - no program was left unbuilt;
  - the two prompts whose chains were continued ran at 81.7 and 68.2 tok/s;
  - speculative decoding had a per-prompt median of 70.4 tok/s over the six prompts, against 53.9 plain;
  - the prompt whose reply repeats a source file ran at 175 tok/s (180 of 180 copied drafts accepted, in 12 blocks).
- **Greedy tolerance.** Flash-Next's `--tolerance 0.5` is below Qwen4's noise floor: the refrigerator prompt left plain decoding at a top-2 margin of 0.80, and the run exited 1. Rounding alone moves Qwen4's logits by up to 2.9 (above), so its `spec_check` runs take `--tolerance 3`.

### Draft depth: the block itself

Past its first draft, Qwen4's block is right far less often than Flash-Next's. Over `spec_check`'s six prompts at K = 4, the share of cycles that kept draft 1, 2, 3 and 4 was 0.81, 0.37, 0.095 and 0.027 (666 cycles). Given the drafts before it were kept, that is 0.81, 0.46, 0.26 and 0.29. Flash-Next keeps 0.74, 0.70, 0.68 and 0.65 even in its unsure cycles (docs/04), and on the Python prompt at K = 5 kept all five in 35 of 49 cycles; Qwen4 kept all four in 2 of 97.

A chained step is the one call that runs this block over one row with its own streams, and its dense layers are Q5_K, where the main model's are Q8_0. Neither explains it:
- **The code paths agree** (`verify_rows_check`, part 4). The block's linear layers give the same row for 1 row and for 5 or 8 (bit for bit); its experts and mixers within 2e-7. One chained step from the same token and streams, as the chain computes it, with the feed-forward cut to the row, and as row 0 of a 7-row call: the same streams within 1.6e-6, the same draft.
- **llama.cpp drafts the same.** Its `graph_mtp` feeds the block's output residual to the next step at the next position, as tinyllm does. With 4 drafts a cycle and no confidence floor (v1.1.1, CPU build, `--spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-p-min 0`), greedy, on the same prompts:

| Prompt | llama.cpp: tokens a cycle | share of cycles keeping draft 1, 2, 3, 4 | tinyllm: tokens a cycle | share keeping draft 1, 2, 3, 4 |
|---|---|---|---|---|
| Python | 2.71 | 0.96, 0.52, 0.16, 0.07 | 2.63 | 0.92, 0.52, 0.19, 0.02 |
| Rust | 2.26 | 0.80, 0.35, 0.08, 0.03 | 2.32 | 0.92, 0.35, 0.06, 0.01 |
| Refrigerator | 2.05 | 0.67, 0.31, 0.07, 0.01 | 2.09 | 0.75, 0.30, 0.04, 0.01 |

So the in-file block is a one-step predictor: its later drafts are mostly wrong in either engine. Gufo's 56 of 100 drafts kept (82.1 tok/s) come from about 1.4 drafts a round: its policy ends a chain at the first draft the head is less than 0.85 sure of.

### The draft count

`spec_check --spec-only` (copied blocks of 15, chains continued by 3 when every draft has p >= 0.9, 256 tokens a prompt; programs built at 16,384 positions). Per-prompt tok/s over the six prompts, then the file-repeat prompt:

| K | Python | Rust | Refrigerator | TCP/UDP | Story | Train (thinking) | Median of six | Cycle | Repeat |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 83.0 | 74.4 | 82.0 | 85.1 | 69.5 | 89.6 | **82.5** | about 27 ms | 246 |
| 3 | 83.5 | 82.9 | 68.1 | 78.6 | 67.8 | 89.3 | 80.8 | about 29 ms | 235 |
| 4 | 81.7 | 72.5 | 65.4 | 68.2 | 62.2 | 80.9 | 70.4 | about 32 ms | 175 |

The K = 4 row comes from the run with the plain passes between the speculative ones, so its GPU was not loaded back to back. Plain decoding on the same prompts: 53.4 tok/s. Each draft past the second costs about 2 ms a cycle, the verify row it adds and its draft step, and is kept in under a fifth of cycles. K = 1 would save the second draft's 2 ms but lose its 0.37 tokens a cycle (about 4 ms of tokens), and it does not run: a 2-row verify is under the convolution's reach of the fused DeltaNet verify (3 rows), whose blocks keep no per-row states for the other path. Qwen4's session refuses it at construction. **Default: 2 drafts** (`tinyllm.qwen4.serve.DRAFTS`).

### Through the server

`tinyllm serve` at the native 1,048,576 positions with the defaults (2 drafts, chains continued by 3, copied blocks of 15), `JITBEAM=2`:
- **First start:** built every program, none left for the first request (no "not run while warming up" warning), and saved 44 MB of them. `tools/openai_sdk_check.py` passes all its checks. The speed request decoded 69.8 tok/s (plain: 53.2) after a prefill of 2,428 tok/s.
- **Second start:** loaded the programs, ready 12.5 s after loading the weights, and all checks pass again.
- **`tools/agent_bench.py`** (8 steps of a Python and Rust agent session, greedy, thinking on, 4,267 to 21,175 tokens of prompt) decoded:

| Step | Prompt | Decode tok/s | Cycle | Drafts kept |
|---|---|---|---|---|
| 0 | 4,267 | 79.9 | 31.6 ms | 42 of 85 |
| 1 | 7,095 | 80.3 | 29.3 ms | 193 of 336 |
| 2 | 11,664 | 79.2 | 30.0 ms | 151 of 286 |
| 3 | 15,567 | 80.7 | 28.6 ms | 227 of 401 |
| 4 | 17,073 | 82.2 | 27.8 ms | 224 of 377 |
| 5 | 18,362 | 86.6 | 28.8 ms | 240 of 387 |
| 6 | 19,877 | 83.9 | 28.3 ms | 231 of 385 |
| 7 | 21,175 | 80.6 | 29.3 ms | 231 of 427 |

The per-request median is 80.7 tok/s against Gufo's 82.1 (its bench text at depth 0, `-p 2048 -n 128`), with 57% of drafts kept against its 56%. The waits for the first token after the first step summed to 8.6 s.

### Loading with drafts on

With drafts on, the server loaded the model in 113 to 116 s, against 27 to 30 s with them off. Timed stage by stage (cProfile on Python 3.13 counts the compile pool's idle thread as its caller's time, so the stages were timed by hand), session construction took 112.1 s: 80.7 s of it making the draft head, 17.7 s loading the file, and 8.5 s repacking Q8_0 weights.

- **Cause.** The draft head is a Q4_0 copy of the head's first 98,304 rows plus the 36 rows of the special tokens past them (33 tokens, the last one repeated to a multiple of 4). On AMD the packed weights stay lazy decode graphs (`realize=False`), and the head took each special row as its own one-row slice. That put 37 copies of the Q6_K decode into one kernel, and building it took the time. The kernels then ran in milliseconds. Flash-Next's head is Q8_0, a much simpler decode.
- **Fix.** `tinyllm.qwen4.tg.mtp._take` takes the rows in runs: a slice for each run of consecutive ids, an expand for each repeated id. For Qwen4 that is one slice of 33 rows and one row three times. The first rows and the special rows are quantized apart and their blocks joined. The bytes match the old way's on the real head, and making the head now takes 4.1 s.
- **Result.** Session construction: 35.2 s, from 112.1. The server's two starts loaded the model in 34.4 and 37.9 s. The first built every program (793 s, needed only after a source change). The second loaded them and was ready 12.4 s later, 53 s after launch. `tools/openai_sdk_check.py` passes all its checks on both starts. Its speed request (a sampled story) decoded 69.2 and 61.8 tok/s, within the 61.8 to 69.8 of the last four starts; the head's bytes did not change.

## 14. Q5 results (2026-12-05)

### Correctness

Greedy record of the same seven prompts as Q2, at a 4,096 context in 32-token calls, against llama.cpp v1.1.1 on the CPU (`tests/golden/qwen4/qwen4-35b-a3b-ud-q8_k_xl.amd.json`):

| Run | Same top token as llama.cpp | In llama.cpp's top 8 | Mean / max log-probability difference |
|---|---|---|---|
| `UD-Q8_K_XL`, tinyllm | 108 / 112 (96.4%) | 111 / 112 | 0.055 / 0.53 |
| `UD-Q4_K_XL` (Q2) | 105 / 112 (93.8%) | 111 / 112 | 0.100 / 2.52 |
| Flash-Next `UD-Q4_K_XL`'s stored record | 108 / 112 (96.4%) | 112 / 112 | 0.042 / 0.76 |

- **The four disagreements are near ties.** At `capital@8`, " Lyon" and " London" are 0.012 apart in ours and 0.23 in llama.cpp's.
- **`multilingual` again differs most** (mean 0.110), as on the Q4 file. Without it the per-prompt means run from 0.005 (`count`) to 0.078 (`long`); the 3,128-token prompt is at 0.050.
- **Both Qwen4 records reproduce** on the GPU (`test_amd_golden` on the branch; on main `tests/test_qwen4_gpu.py::test_qwen4_amd_golden`). The capture never brought available memory below 76.4 GiB.

### The MTP block of the Q8 file

The block is BF16 throughout. Two things kept it from loading or running:
- **Its shared-expert gate is stored as (1, 2,048).** The main blocks', and the Q4 file's block 40, are (2,048,). `_stream_block` now gives a weight that differs from the block's shape only by axes of 1 the block's shape.
- **No expert kernel reads BF16** (decoding, the verify, prefill). `tinyllm.qwen4.tg.fused.loading` re-encodes an MTP block's BF16 or F16 experts as Q8_0 on the device at load (`mtp_experts_as_q8_0`), with ggml's reference rounding. Gufo does the same for the types its kernels lack, at upload. The block only drafts, so this changes which drafts are kept, never the output. Only blocks past `block_count - nextn_predict_layers` are touched; Flash-Next's files have no in-file block.

`tools/spec_check.py` on the Q8 file, 2 drafts, chains continued by 3, copied blocks of 15, at a 16,384 context:

| Prompt | Plain tok/s | With drafts tok/s | Tokens a cycle | First difference (plain top-2 margin) |
|---|---|---|---|---|
| Python ISO 8601 | 34.5 | 61.1 | 2.52 | token 93 (0.347) |
| Rust 0-1 BFS | 35.5 | 57.3 | 2.30 | token 19 (0.010) |
| Refrigerator | 35.7 | 54.2 | 2.07 | token 44 (0.185) |
| TCP vs UDP | 36.1 | 57.2 | 2.28 | token 45 (0.381) |
| Lighthouse story | 36.1 | 48.3 | 1.80 | token 29 (0.473) |
| Reasoning | 36.2 | 65.8 | 2.66 | token 4 (1.573) |
| Repeated source file | 36.0 | 159.3 | 12.14 | identical |

- **Plain decoding:** median 36.0 tok/s. At the 5.1 GB a token reads (section 5), that is about 182 GB/s, 86% of the 42 tok/s estimate; the Q4 file's 53.5 tok/s is 166 GB/s.
- **With drafts:** per-request median 57.3 tok/s (62.6 over all tokens). Each cycle keeps about as many drafts as on the Q4 file (2.07 to 2.66 tokens a cycle, against 2.09 to 2.63), so the Q8_0 experts draft as well as the Q4 file's Q5_K ones.
- **The first differences are near ties**, as on the Q4 file (margins 0.08 to 1.27 there): the verify's rounding against one-token decoding (section 13).

### Through the server

`tinyllm serve` on the `UD-Q8_K_XL` file at its native 1,048,576 positions, with the defaults (2 drafts, chains continued by 3, copied blocks of 15, `JITBEAM=2`), under the memory watchdog:
- **Loading the weights** took 28.6 s, the MTP block's re-encoded experts included.
- **The first build** was ready after 1,111 s (1,080 s building, with BEAM searches for this file's shapes). It saved 42 MB of programs and left none for the first request.
- **Memory.** Available memory never went under 30.9 GiB, and GTT reached 81.1 GiB: about 93 GiB in use, near section 4's estimate of 95–100.
- **`tools/openai_sdk_check.py`: all pass.**
- **Speed, from the check's single request:** decode 47.3 tok/s with drafts (its story is sampled); prefill 1,344 tok/s over 6,423 tokens (first token after 4.8 s), against 2,444 on the Q4 file.

### BF16 layers on the tiled kernel

**The profile.** One 2,048-token prefill call of code at positions 2,048–4,095, in logits mode with the server's BEAM searches and 1,048,576 positions: 2,017 kernels, 1,489 ms summed. 790 ms of it (53%) was `densemm`'s per-wave loop on the BF16 layers (DeltaNet and attention projections, the mixers, the shared experts), about 6.4 TFLOP at 8 TFLOPS. The Q4 file's Q8_0 versions of the same layers run on the tiled kernel (`gemm.py`) at about 29.

**The kernel.** Qwen4's copy of the tiled kernel (`tinyllm.qwen4.tg.kernels.gemm`) reads BF16 and F16 words (`dense.find_dense`), 16 weights in 8 words a thread. As it stages them it converts BF16 to fp16 toward zero (`densemm.bf16_pair_to_f16`), which is exact for magnitudes 2^-14 to 65504. Activations are fp16, as for the other types. Qwen4's linear hook sends these layers' calls of whole 128-row blocks there (`hook._dense` in `tinyllm.qwen4.tg.kernels.hook`). The kernels that write activations by tile do so for them too (`tiled_type`: the DeltaNet output, the attention output, the mixers' down projection), and the gated residual's mix is formed in its stores (`hc.mix`), all in Qwen4's copies.
- **On the branch every model's BF16 and F16 layers were sent to it:** this was main's `gemm.py` and hook, which route by tensor type. By that code and the files' tensor types, Flash-Next's BF16 indexer projections and the 27B `UD-Q8_K_XL`'s BF16 attention projections were sent there too (read, not measured). On main only Qwen4's layers are (docs/06 §1).

**Rows 4 KB apart.** At first the BF16 kernel ran at Q8_0's speed only without weight loads (2.68 ms for 8,192 × 2,048 at 2,048 rows either way); with them it took 5.8 ms against Q8_0's 2.9. The width decides it: 8,192 × 2,080 and × 2,016 take 2.5–2.6 ms, and 2,048 × 4,128 takes 1.66 ms against 3.04 for × 4,096. Rows of 2,048 or 4,096 BF16 weights are 4 or 8 KB apart, so a step's 128 rows load from the same memory channels; Q8_0 rows of 2,048 weights are 2,176 bytes apart. Two changes recover most of it:
- **Rotation** (`ROTATE`): output block n starts its inputs at step 4n, so the workgroups at work read different addresses.
- **Cached loads:** streamed (non-temporal) loads, which keep the Q8_0 weights from evicting the activations, cost BF16 more than they save. On the padded shape they took 3.6 ms against 2.5.

Q8_0 gains up to 16% from the rotation on some shapes in isolation, and Q6_K is mixed; their order is unchanged for now (Q7). `tools/qwen4_prefill_kernel_check.py`, 2,048 rows, `densemm` → tiled kernel:

| Layer | Out × in | `densemm` ms | Tiled ms | TFLOPS |
|---|---|---|---|---|
| DeltaNet qkv | 8,192 × 2,048 | 8.44 | 3.57 | 19.2 |
| DeltaNet gate | 4,096 × 2,048 | 4.23 | 1.74 | 19.8 |
| DeltaNet out, attention out | 2,048 × 4,096 | 4.61, 4.53 | 2.13, 2.12 | 16.2 |
| Attention q | 8,192 × 2,048 | 8.41 | 3.57 | 19.2 |
| Mixer up | 8,192 × 256 | 1.37 | 0.61 | 14.1 |
| Mixer down (plain activations; the model's are by tile) | 256 × 8,192 | 1.97 | 2.42 | 3.5 |
| Shared expert up, down | 512 × 2,048, 2,048 × 512 | 0.66, 0.44 | 0.44, 0.25 | 9.8, 17.4 |

The largest error is 3.2e-6 of a dot product's size, at 32 to 2,048 rows, for BF16 and F16. On the branch the other GPU kernel tests the change reached passed (`test_kernel_on_the_gpu`: the BF16, F16 and F32 prefill checks, the tile layout). On main Qwen4's own run the BF16 and F16 checks at full size (`tests/test_qwen4_gpu.py`: `bf16-prefill`, `f16-prefill`).

**The call.** The same 2,048-token profile: 1,907 kernels, 886 ms summed (from 1,489). The BF16 layers take 278 ms: 232 in the plain kernel, 40 in the mixers' fused mix, 6 split-K. The generic mix reductions they replace (about 60 ms) are gone. The experts are now the largest part, at 262 ms.

**Against llama.cpp.** Golden records prefill in 32-token calls, under the tiled kernel's 128 rows. So the golden set's 3,128-token code prompt and 3,176 tokens of prose were captured in 2,048-token calls, 32 tokens each, once on each kernel, and compared with llama.cpp v1.1.1 on the CPU:

| BF16 layers on | Same top token | Mean / max log-probability difference |
|---|---|---|
| The tiled kernel (fp16 activations) | 63 / 64 | 0.047 / 0.40 |
| `densemm` (bf16 activations) | 64 / 64 | 0.045 / 0.38 |

The one disagreement is a near tie: llama.cpp's top two (" 5" and " 9") are 0.002 apart.

**Through the server** at 1,048,576 positions: prefill 2,231 tok/s over 6,423 tokens (first token after 2.88 s), from 1,344. All of `tools/openai_sdk_check.py` passes. Available memory stayed above 31.1 GiB. `tools/agent_bench.py` decoded 62.0, 55.9, 54.9, 55.0, 57.9 and 56.6 tok/s on the six steps it can time, a per-request median of 56.3. Its two other steps report over 200,000 tok/s: they are tool calls with no streamed text, so their 60 tokens arrive in one chunk. The waits for the first token after the first step summed to 11.4 s (8.6 on the Q4 file).

**The Q4 file** after the change (its BF16 indexer and n-gram projections take the tiled kernel too): prefill 2,464 tok/s over the same 6,423 tokens (2,428–2,444 before), and all of `tools/openai_sdk_check.py` passes.

## 15. Q6 results (2026-12-05)

### Recall at about 1M positions

`tools/yarn_needle.py` through `tinyllm serve` on the `UD-Q4_K_XL` file at its native 1,048,576 positions, with the defaults (2 drafts, chains continued by 3, copied blocks of 15, `JITBEAM=2`), under the memory watchdog. It sends two turns of one greedy conversation of llama.cpp's sources, with passphrases planted in comments (`--native 1048576 --first 0.5 --total 1000000`). This model needs no YaRN: both turns run at the native rotation.

| Turn | Prompt tokens (reused) | Passphrases at about | Answer | Prefill tok/s | Decode tok/s (cycle) | Time |
|---|---|---|---|---|---|---|
| 1 | 485,563 (0) | 48k, 340k | both, in order | 1,338 | 40.4 (60.1 ms) | 364 s |
| 2 | 1,036,178 (485,376) | 48k, 340k, 760k | all three, in order | 675 | 29.3 (111.0 ms) | 818 s |

- **Both answers are right.** The second prompt is 12,398 positions short of the limit.
- **Starting** from the saved programs took about 50 s: 37.8 s loading, 12.1 s running each program once.
- **Memory.** Available memory went from 118.2 GiB before the start to 45.8 GiB at the end of the second turn, its lowest: about 72 GiB in use, GTT 67.5 GiB of it. Section 4 estimated 70–75 GiB.
- **`tools/openai_sdk_check.py`'s functional checks pass** on the same server, before the two turns.
- **Speed at depth**, before the selection change below. A cycle (2 drafts, the verify) took 25.6–29.8 ms on the short prompts of the checks, 60.1 ms at 485k and 111.0 ms at 1,036k. Prefill fell from 2,464 tok/s on short prompts to 1,338 over the first 485k and 675 over the next 550k. Attention reads at most 2,051 positions a query whatever the context; the indexer scores and ranks every complete block of 4 positions, so its work grows with the context (next section).

### Decode and prefill at depth

`tools/context_bench.py` on the `UD-Q4_K_XL` file. It fills one session with the agent bench's Python and Rust files up to each length, at a context of 1,048,576, with 2 drafts and `JITBEAM=2`, and in calls of 2,048 tokens as the server makes them (on the branch: `--chunk`, and the prefill rate of each span; neither is on main). Before the change below:

| Context | Decode ms (tok/s) | Cycle ms | Tokens a cycle | With drafts tok/s | Prefill tok/s from the length before |
|---|---|---|---|---|---|
| 4,096 | 19.4 (51.4) | 27.2 | 2.46 | 90.2 | |
| 32,768 | 20.2 (49.6) | 28.1 | 2.42 | 86.2 | |
| 131,072 | 22.7 (44.0) | 31.3 | 2.71 | 85.8 | |
| 262,144 | 26.5 (37.7) | 37.8 | 2.71 | 71.3 | 1,555 |
| 524,288 | 34.8 (28.8) | 53.4 | 2.79 | 51.4 | 1,071 |
| 1,046,528 | 50.1 (20.0) | 86.7 | 2.79 | 31.9 | 678 |

The first spans' prefill rates include program builds, so they are left out.

**Against Gufo.** `gufo bench` loses 3.8% of its plain decode at 32,768 positions (58.4 to 56.2 tok/s) and 9% of its prefill (3,306 to 3,010), and publishes nothing deeper. Here decode lost 3.5% at 32,768 and a cycle 3.3%. Past that, every 4,096 positions cost about 0.12 ms a step: a step at 1M took 2.6 times as long as at 4k.

**Why.** Attention reads at most 2,051 positions a query, but the indexer scores every complete block of 4 positions and selects each query's best 512. Timed apart per QSA layer at 1,046,528 positions (random data at this model's shapes):

| | Scores | Selection | Attention | Layer |
|---|---|---|---|---|
| 1 row (decode, a draft) | 0.716 ms | 2.298 ms | 0.094 ms | 3.11 ms |
| 3 rows (the verify) | 2.088 ms | 2.945 ms | 0.101 ms | 5.21 ms |

- **The selection** ran one workgroup a row: 10 passes over 262,144 scores, one 4-byte load at a time, on one of the 20 workgroup processors.
- **The scores** of a 3-row verify read every block key (128 MB of float32 at 1M) once for each row.

**The change** (Qwen4's copy, `tinyllm.qwen4.tg.kernels.qsa`; main's `qsa`, which Flash-Next runs, has none of it):
- **Wide loads.** The selection's loads are 16 bytes, and a thread issues four of them before it uses them (prefill rows too).
- **Scores for a few rows.** Calls of up to 8 rows (decode, drafts, the verify) score a block for every row in one thread, so a key is read once a call.
- **Two levels for a few rows.** Past 8,192 blocks, a selection of up to 16 rows runs in two levels. One workgroup to each run of 8,192 blocks keeps the run's best 512, ascending, with their scores (`_select_chunks`). Then one workgroup a row takes the best 512 of those (`_select_merge`), skipping the search when the row has a single run. Runs are in block order, so the candidates ascend. A block that fewer than 512 others beat in the row (ties to the lower block) beats no more in its run, so the result is the row's best 512, exactly.
  - **On the branch this was main's `qsa.select`,** chosen by the block-key buffer's size, which follows the configured context: Flash-Next's decode steps, drafts and verifies at its 262,144 positions (65,536 blocks) took the two levels too. On main only Qwen4's attention does (docs/06 §1).
- **Search settings.** The two levels search 4 ways in 16 passes rather than 16 in 8: a run's workgroup is bound by its compares at depth.

Per QSA layer in a cache of 1,048,576 positions, as the server has it (1 row / 3 rows):

| Position | Before | After |
|---|---|---|
| 4,096 | 0.088 / 0.110 ms | 0.109 / 0.140 ms |
| 32,768 | 0.125 / 0.164 ms | 0.105 / 0.149 ms |
| 131,072 | 0.334 / 0.441 ms | 0.159 / 0.268 ms |
| 1,046,528 | 3.121 / 5.541 ms | 0.845 / 1.049 ms |

Among the settings tried, 16 ways took 0.957 / 1.124 ms at 1M, 8 ways 0.872 / 1.077, and runs of 4,096 blocks were slower from 32k on. At 4,096 positions the change costs 0.02–0.03 ms a layer: one more launch, and the 3-row scores on a third of the threads.

**Exact.** `tools/qwen4_qsa_check.py` checks each list against numpy's top 512 of the kernel's own scores, ties to the lower block. It also covers calls of 3, 8 and 16 rows (and 3 of 6 symbolic), and block keys repeating 61 keys, so that many scores tie at the threshold. With `--set SPLIT_BLOCKS=1000` it covers the two levels at the default context (the GPU test `qsa-two-levels` in `tests/test_qwen4_gpu.py`). All of it passes at 8,192 and at 1,048,576 positions.

**In the models.** The GPU kernel tests `qsa` and `qsa-two-levels` pass, and so does Flash-Next's verify test. Qwen4's `verify_rows_check` at a 4,600-token prompt (2 drafts, chains continued by 3, copied blocks of 15, two levels forced with `SPLIT_BLOCKS` 600) reports two failures: a copied block's convolution states restored to row 12 at 0.675 of the next row's distance (limit 0.5), and one token of the 5-draft verify's first 3 rows different from the 2-draft verify's, with logits 0.83 apart (the rounding allowance is 5.4). The code before the change gives the same two failures with the same numbers, so they are Qwen4's rounding sensitivity at that prompt (section 13), not the selection.

**After the change**, the same bench:

| Context | Decode ms (tok/s) | Cycle ms | Tokens a cycle | With drafts tok/s | Prefill tok/s from the length before |
|---|---|---|---|---|---|
| 4,096 | 19.4 (51.4) | 27.5 | 2.50 | 91.2 | |
| 32,768 | 20.2 (49.5) | 28.2 | 2.50 | 88.5 | |
| 131,072 | 20.9 (47.9) | 29.1 | 2.71 | 93.1 | |
| 262,144 | 22.0 (45.4) | 30.6 | 2.71 | 88.3 | 1,793 |
| 524,288 | 23.7 (42.1) | 33.4 | 2.75 | 82.4 | 1,278 |
| 1,046,528 | 27.4 (36.5) | 38.4 | 2.75 | 71.6 | 825 |

- **Decode** at 524,288 positions is 18% slower than at 4,096 (it was 44%), and at 1M 29% (it was 61%). A cycle at 1M takes 38.4 ms (it was 86.7): 71.6 tok/s with drafts where it was 31.9.
- **What is left at depth** is mostly the scores: reading the float32 block keys, 128 MB a layer at 1M, at about 180 GB/s (0.72 ms a layer). Gufo stores its block keys in fp16, which would halve that but change the scores' rounding.
- **Prefill at depth** gained 15–22% from the wide loads alone. Its selection still makes 10 passes over each row's scores from memory, so it falls with depth: 825 tok/s over the span to 1M.

## 16. Q7 results (2026-12-05)

### Prefill against Gufo

A session as the server makes it on the `UD-Q4_K_XL` file (1,048,576 positions, logits, calls of 2,048 tokens). It is filled to each depth, then makes six calls of 2,048 tokens in a row, on code and on prose, in two rounds of alternating order. Every n-gram row the calls read is read once beforehand (next section). Medians of the six calls:

| Depth | Plain, ms a call | Plain tok/s | With 2 drafts, ms a call | Gufo `pp2048` tok/s | Plain against Gufo |
|---|---|---|---|---|---|
| 0 | 830–836 (first call 745–773) | 2,449–2,469 (first call 2,649–2,749) | 860–869 | 3,306 | 74–75% (first call 80–83%) |
| 8,192 | 856–865 | 2,368–2,393 | 887–899 | 3,166 | 75–76% |
| 32,768 | 905–908 | 2,255–2,263 | 940–943 | 3,010 | 75% |

- **Gufo's depth 0 is one call on an empty cache.** Here the k-th call at "depth 0" starts at 2,048 × (k - 1) positions, so the first call is the one to compare: 80–83% of Gufo's.
- **The host's share is small:** 4 ms a call writing the n-gram rows and 1 ms enqueueing the programs. The rest is the device.
- **Drafts on** (the server's default) cost 30–35 ms a call: the MTP block's own prefill, which drafting needs.
- **Depth.** Plain calls get 26–29 ms slower from 0 to 8,192 and 75 ms slower to 32,768. At Gufo's rates its calls get 27 and 61 ms slower. Most of the gap is already there at depth 0.

The plan's bar for Q7 (prefill at least 70% of Gufo's, decode at least 85%) is met. Plain decode was 51.4 tok/s at 4,096 positions (section 15; Gufo 58.4, 88%), and decode with drafts is level (next sections).

### Cold n-gram rows

A first timing at these depths gave inconsistent rates: code was slower at 8,192 (925 ms a call) than at 32,768 (901), and prose at depth 0 was slower than code (891 against 790). The n-gram embedding reads one row per token from the 10.7 GiB table in the file (`tl_ngram.FileRows`). Rows not in the page cache are read from the disk by a thread pool. The rows of a prompt's later calls are read while the earlier ones run, but its first call waits for its own. In that timing the calls at each depth were text the session had not read before. Those calls cost up to 60–65 ms more than the same calls with the rows already read. A prompt of new text pays this once; the server's agent steps, whose prompts repeat earlier text, mostly do not.

### Where a call's time goes

`DEBUG=2` profiles of one 2,048-token call of code at positions 2,048 and 8,192 (the server's settings and BEAM searches), summed by kernel family:

| Family | ms at 2,048 | ms at 8,192 |
|---|---|---|
| Q8_0 dense layers (the tiled kernel) | 258 | 256 |
| Experts | 208 | 204 |
| DeltaNet | 91 | 90 |
| Mixers | 81 | 81 |
| QSA attention | 59 | 86 |
| tinygrad's own kernels | 49 | 49 |
| F32 and BF16 dense layers | 24 | 23 |
| QSA selection, scores and the rest | 22 | 24 |
| All | 794 | 815 |

- **Families, not kernels.** `DEBUG=2` waits for each kernel and its times smear between neighbours: one 8,192 × 2,048 Q8_0 layer showed 70.7 TFLOPS, above the chip's fp16 peak, and several kernels showed 0.000 ms. A single kernel's rate from it is not evidence. An earlier lead on 8,192-wide Q8_0 layers came from this and is withdrawn.
- **The Q8_0 dense layers are the largest family.** On their own (`tools/prefill_kernel_check.py`, 2,048 rows) they run at 16 to 26 TFLOPS: 8,192 × 2,048 in 2.96 ms (23.2 TFLOPS), 12,288 × 2,048 in 3.97 ms (26.0). Gufo's notes put its fp16 WMMA kernel for wide Q8_0 layers at 35–37 TFLOPS. At that rate the family would take about 165 ms instead of 258.
- **Attention is the part that grows with depth** (+27 ms from 2,048 to 8,192), with the indexer's scores (+3 ms).

### Attention: what the gathers cost

`_attend_group` serves 4 rows of 8 heads per workgroup, 32-key tiles, from the union of the 4 rows' selected blocks. Timed apart at the model's shapes with synthetic lists whose unions are about the model's (594, 723 and 827 blocks at 2,048, 8,192 and 32,768), then with every tile gathering the union's first entry. The second run keeps the work and drops the scattered reads, so it bounds what the gathers cost:

| Position | ms a layer | Gathering one entry | Gathers' share |
|---|---|---|---|
| 2,048 | 5.65 | 4.43 | 22% |
| 8,192 | 7.03 | 5.28 | 25% |
| 32,768 | 7.83 | 5.98 | 24% |

The 10 layers at 5.65 ms match the profile's 59 ms. Loading the next tile's keys and values while the current one is computed, as Gufo's kernel does, can save at most these 1.2 to 1.9 ms a layer (12 to 19 ms a call). The results match numpy within 2.6e-3. Not done yet: an instruction-level trace (SQTT) should show where the kernel waits before it is rewritten.

### Barriers and the pipelined loop

tinygrad renders each workgroup barrier as a fence over all memory, which also waits for loads from global memory still in flight; `moe_mm`'s own code uses a fence over local memory only. Rendering every barrier of the tiled kernel as the local fence, with and without its pipelined loop (`gemm.PIPELINE`), on Q8_0 shapes at 2,048 rows:

| Layer | Fence over all memory | Local memory only | Pipelined, all memory | Pipelined, local only |
|---|---|---|---|---|
| 8,192 × 2,048 | 2.964 ms | 2.947 | 3.577 | 3.533 |
| 4,096 × 2,048 | 1.612 | 1.609 | 1.752 | 1.729 |
| 2,048 × 4,096 | 2.112 | 2.162 | 2.469 | 2.400 |

The fence makes no difference, and the pipelined loop stays slower with either. Both stay as they are.

### Through the server

The `UD-Q4_K_XL` file, `tinyllm serve` at 1,048,576 positions with the defaults (2 drafts, chains continued by 3, copied blocks of 15, `JITBEAM=2`):
- **First start:** built every program in 831 s; `tools/openai_sdk_check.py` passes all its checks.
- **Second start:** listening 50 s after launch: 37.6 s loading, 12.1 s running each saved program once.
- **The check's speed request** decoded 65.5 and 63.6 tok/s on the two starts, after prefills of 2,465 and 2,474 tok/s over 6,423 tokens. Its story is sampled: 34–36% of drafts kept, against 57% on the agent bench's greedy steps.
- **`tools/agent_bench.py`** decoded 78.0 to 84.5 tok/s, a per-request median of 81.8 against Gufo's 82.1 with MTP on its bench text. The waits for the first token after the first step summed to 9.1 s.

The `UD-Q8_K_XL` file, the same way (no Gufo figures for it):
- **First start:** built every program in 790 s; all checks pass. Available memory stayed above 28.5 GiB.
- **Second start:** listening 45 s after launch: 31.2 s loading, 12.4 s running each saved program once.
- **The speed request** decoded 44.2 and 44.6 tok/s, after prefills of 2,233 and 2,252 tok/s.
- **`tools/agent_bench.py`** decoded 54.5 to 60.8 tok/s on the six steps it can time, a per-request median of 55.8 (56.3 in section 14). The waits for the first token after the first step summed to 11.4 s.

### Starting

Gufo serves Flash-Next (78 GiB) 18 s after launch on this machine; tinyllm served this model's `UD-Q4_K_XL` file (34 GiB) after 50 s, and the `UD-Q8_K_XL` file (58 GiB) after 45.

**Where the load went.** Constructing the server's session on the Q4 file, timed by stage without a profiler: 32.9 s, of which 29.8 s were 2,584 calls of `Tensor.realize`. Every `realize` walks the graphs of all live tensors (`schedule_with_vars`, `_apply_map_to_tensors`), so each cost 8 to 15 ms with the model's tensors alive:

| Stage | Realizes | Seconds | In one call |
|---|---|---|---|
| The file's tensors (tinygrad's `gguf_shard`) | 1,053 | 15.5 | 8.7–12.1 |
| Q8_0 repacks (`hook.keep_q8r`) | 944 | 8.5 | 3.0 |
| fp16 copies of small float layers (`hook.keep_f16`) | 146 | 1.3 | 0.5 |
| Speculative buffers (DeltaNet verify and padded-call states) | 330 | 2.6 | |
| Draft head | 5 | 2.6 | 2.6 |

**The change.** Each stage now realizes its tensors in one call. On the branch these changes were in code every model loads with; on main they are Qwen4's own (docs/06 §3), and other models load as before:
- **`tinyllm.qwen4.tg.shard`:** tinygrad's `gguf_shard` with one `realize` for all packed tensors. Qwen4's session loads the file, its MTP block included, inside `shard.loading()` (on the branch, every model's loading did, the MTP and DFlash2 loaders' too). It looks tinygrad's decoder up at each call, because tinyllm replaces it for Q2_0 (`kernels.moe_small`); a first version imported it by name, and the IQ4_XS golden caught it.
- **`hook.keep_q8r` and `hook.keep_f16`** (Qwen4's copies, in `tinyllm.qwen4.tg.kernels.hook`) collect their tensors (`q8r.repack(..., realize=False)`) and realize them together.
- **`SpecDeltaNetBlock` and `SpecPLELayer`:** Qwen4's `allocate` and `allocate_mid` (`tinyllm.qwen4.tg.speculative`) make their buffers unrealized, and the session realizes all blocks' at once (`realize_all`). Zero buffers made together are still separate buffers (`tests/test_qwen4_shard.py`).

The buffers and their bytes are as before:
- **All 13 AMD golden records pass.**
- **`tools/agent_bench.py` decoded its 8 greedy requests as before:** each one's prompt and reply lengths, cycles, drafts verified and kept, and copied blocks, as the server logs them, are the same. Its per-request median was 82.0 tok/s.

**Result.** The server loads the Q4 file in 19.1–22.2 s (35.0–37.6 before) and serves 37 s after launch (50 before); all of `tools/openai_sdk_check.py` passes on both starts. The next largest stage is the warm-up: 12.3 s running each saved program once.

**The warm-up.** With saved programs, timed by stage (the Q4 file, the server's settings), and again right after, when every program has run once:

| Stage | First warm-up | Second |
|---|---|---|
| Prefill 2,048 and the smallest partial call | 4.76 s | 0.83 s |
| Decode, drafts and verifies, restores | 1.44 | 0.39 |
| Prefill 2,048 as a partial call | 0.83 | 0.65 |
| The other prefill lengths (1 partial, 9 fixed) | 5.06 | 3.85 |
| All | 12.1 | 5.7 |

- **The checkpoint slots.** The first prefill stage takes the session's first checkpoint, which allocated 8 slots of 61 state tensors with one `realize` each: 488 realizes, 2.8 s. They are now realized together (`Qwen4Session._slot`), and the stage takes 1.6 s.
- **The other lengths.** A program's first call links it (tinygrad's `hcq_link`: its kernels' addresses and buffers), about 0.28 s for a prefill program, then runs it. The 10 programs of other lengths are now linked without running (`link` in `tinyllm.qwen4.runner`, keyed as the first call keys its link) when they were loaded from disk; the programs that run first still run once, so a saved set that does not work fails at the start. Linking them takes 2.8 s, against 5.1 s linking and running them.

On the restored, linked programs, `tools/agent_bench.py`'s 8 requests again matched the first start's in every logged count (lengths, cycles, drafts verified and kept, copied blocks), at a per-request median of 83.0 tok/s. **The server serves the Q4 file 31 s after launch** (37 before; warm-up 6.9 s), and `tools/openai_sdk_check.py` passes.

**Garbage collection.** Python's collector walked tinygrad's graphs and programs (millions of objects) again at each collection: 4.2 s of the start, timed through `gc.callbacks`. Qwen4's server (`tinyllm.qwen4.serve`) now turns it off while it loads and warms up, then collects once and keeps what is left out of later collections (`gc.freeze`). With it off, restoring the programs took 1.7 s (3.5 before) and linking 1.3 s (2.9). The warm-up also linked the program for up to a whole chunk, which it had been running: the session names it "prefill", not "prefill up to 2048". On a second start the agent's 8 requests matched the first start's in every logged count, at a per-request median of 83.1 tok/s; `tools/openai_sdk_check.py` passes. **The server serves the Q4 file 27 s after launch** (31 before): loading 19.9 s, warm-up 4.5 s.

**UD-Q8_K_XL on the same code.**
- **Starts.** The first start loaded the file in 18.2 s (28.2 s before) and built its programs in 781 s. The second, on the saved programs, serves 29 s after launch: loading 20.4 s, warm-up 5.5 s. Before these changes its loading took 31.2 s and its warm-up 12.4 s.
- **Requests.** On both starts `tools/agent_bench.py`'s 8 requests matched those of the code before these changes in every logged count. The per-request median was 55.6 and 55.9 tok/s (55.8 before), not counting two requests whose 60 tokens came in one chunk.
- **Checks.** All of `tools/openai_sdk_check.py` passes. Available memory stayed at 28.2 GiB or more.

**Qwen3.8-Flash-Next `UD-Q4_K_XL` on branch `qwen4`** (native 262,144 context, its MTP file, default settings). On the branch the start changes above applied to every model; on main they are Qwen4's only, and applying them to other models waits for the user's approval (docs/06 §3). These are the branch's measurements:

| Sources | Loading the file | Programs | Serving after launch |
|---|---|---|---|
| main (f07a919) | 57.0 s | built, 890 s (a copy of main's saved set was refused, below) | — |
| the branch before the start changes (674e7f7) | 53.2 s (161 s on a first try, stopped by the memory watchdog at 9.9 GiB) | built, 924 s | — |
| the branch (cd28704), first start | 43.4 s | built, 911 s | — |
| the branch (cd28704), second start | 36.9 s | loaded; warm-up 6.8 s | 47 s |

- **Requests.** `tools/agent_bench.py`'s 8 greedy requests are the same on 674e7f7 and on both of the branch's starts, in every logged count. They differ from main's from the first request (70 tokens generated, against 94 on main). So the start changes left Flash-Next's output as it was, and earlier commits of the branch changed it.
  - **Its goldens did not show it:** they are prefill calls of 32 tokens at a 4,096 context without drafts.
  - **Paths Flash-Next runs that the branch had changed** past those calls: its BF16 indexer projections on the tiled kernel in long prefill calls (0ad395d, section 14); the two-level selection, which its decode steps, drafts and verifies took at 262,144 positions (78da2f6, section 15); the draft head's special rows (637a21e); and the MTP settings. Flash-Next's verify is not bit for bit with decoding (docs/04), so a change in what is drafted moves the output at near-ties.
  - **Which of them moved the output was not narrowed to one commit.** On main Flash-Next runs none of these changes: served from main with Qwen4's code, its 8 requests match main's before it in every logged count (docs/06 §4).
  - The per-request medians (57.2 tok/s on main, 55.1 on the branch) are of different replies.
- **Memory.** Building the programs leaves about 10 GiB available (10.3 on main, 10.2 on the branch, 9.6 on 674e7f7). Serving on loaded programs leaves 16.6 GiB.
- **Main's saved programs.** That day main refused its own saved set: a GPU allocation while restoring it failed with EAGAIN (`BlockingIOError`, from the KFD allocation ioctl), so the server built its programs again. The branch's second start loaded its set. On 2026-12-05 main's saved set for this file loaded (ready after 18.2 s, docs/06 §4).

**Left at the start** (the Q4 file, by stage, measured before the collector was turned off): reading the file's tensors 8.7 s, of which 3.2 s is building the program of the 1,053 copies (`hcq_compile`, cached only in the process; a second load in the same process took 4.8 s, 5.2 GB/s, and the disk reads 5.5 to 6.3 GB/s with `dd`); restoring the programs 3.4 s; the Q8_0 repacks 3.0 s; the draft head 2.6 s; linking the programs about 4.5 s of the warm-up.
