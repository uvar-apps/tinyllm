# Qwen4-35B-A3B: research and plan

Status: research 2026-12-04. Nothing built yet. The GPU was not used: the user was testing their own server.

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
- **Program cache.** Two more models make six sets against `KEPT = 4`. At about 160 MB a set (641 MB for four today), raising `KEPT` to 6 costs about 0.3 GB of disk. Any edit under `src/tinyllm/tg` rebuilds every set, Flash-Next's included.
- **Shared code with Flash-Next.** Most of this work runs through code Flash-Next uses: the loader hook, the MTP loader, the `qwen4exp` settings. Every step re-runs Flash-Next's goldens.
- **1M context.** Never run in tinyllm. Possible problems: int32 offsets in buffers of 2 GiB and more, launch sizes over the live block count, and memory with the Q8 file (about 95–100 GiB estimated).
- **Not in scope:**
  - vision (`mmproj-BF16.gguf` is not downloaded);
  - the separate MTP file (Gufo: the built-in block drafts better);
  - a DFlash2 drafter (none exists for this model yet).
