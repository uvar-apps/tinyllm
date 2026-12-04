# Qwen3.8-Flash-Next: research and plan

Status: research 2026-11-24; step F1 (correct and served) done the same day, with its results and what it found
in section 11. Step F5 (prompt reuse) done 2026-11-25, section 12. F2's sparse attention done the same day,
section 13. F3 (prefill) in progress since the same day, section 14: about 650–800 tok/s, against the 1,500 target.
F4 (speculative decoding: the MTP block, DFlash2, copied blocks) done 2026-11-27, section 15. The rest of F2 is
not started. Start-up: the compiled programs are kept between starts since 2026-11-27, section 16. Past the native
context with YaRN (`--yarn dynamic` or `fixed`) since 2026-12-03, section 17.

Sources:
- the local GGUF files (unsloth `UD-IQ4_XS` and `UD-Q4_K_XL`);
- the official model card and `config.json` (`Qwen/Qwen3.8-Flash-Next`);
- llama.cpp b12675 (`src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.cpp`);
- the pinned tinygrad (`tinygrad/llm/model.py`, `gguf.py`, `kernels/`);
- Gufo's model notes and benchmarks (`docs/internal/models/qwen3.8-flash-next/`);
- Strata (`docs/STRIX_HALO.md`, `HOW_IT_WORKS.md`, `MODELS.md`);
- Radiance (`arch/qwen4exp_fp8`, `arch/common/rad_qsa.h`, `rad_block_ple.h`);
- a probe of upstream tinygrad on this machine (section 7).

## 1. Summary

Qwen3.8-Flash-Next (GGUF architecture `qwen4exp`, "a preview of the Qwen4 architecture") has these parts:
- **Size:** 125B parameters with 6B active per token, plus a 51B hashed n-gram embedding table and a separate 4B MTP drafter.
- **Mixing layers:** the same Gated DeltaNet as the 27B, alternating with a block-sparse attention, QSA.
- **Experts:** a 512-expert mixture.
- **Residual:** four residual streams joined by low-rank gated mixers.
- **N-gram embedding:** one 28.8 GB table, read a few rows per token.

Two properties make it attractive on this machine:
- **Low bytes per token:** about 6 GB per decode token for `UD-Q4_K_XL`, against 17 for the 27B. The bandwidth floor is about 34 tok/s plain.
- **Near-flat attention cost:** attention reads at most 2,051 positions per token. Gufo decodes at 28.3 tok/s at depth 0 and 27.9 at 131k.

The pinned tinygrad already implements the architecture. On `UD-Q4_K_XL` it loads, fits in 76.9 GiB of GPU memory and writes correct text, but decodes at 6.9 tok/s, a quarter of Gufo's 28.3. It cannot load the current `UD-IQ4_XS`, which has Q2_0 tensors. The work is mostly kernels and session integration, not the model graph.

After F1 (section 11) both files run in tinyllm's session and server:
- **Decode:** 26.6 tok/s (`UD-Q4_K_XL`) and 29.3 (`UD-IQ4_XS`) with a 4,096-token context.
- **Agreement:** llama.cpp b12675 picks the same most likely token at 93–96% of positions.
- **What limits it now:** the sparse attention, which in tinygrad's generic path costs more as the context size and the position grow, and expert prefill.

After F5 (section 12) an agent's next step resumes from a checkpoint, as on the 27B. At an agent's positions, 4k to 17k tokens, decode fell to 5–12 tok/s and prefill to 35–60 tok/s: tinygrad's sparse attention read the whole history through generic code.

After F2's sparse attention (section 13) each query reads at most 2,051 positions through four kernels. In the agent benchmark decode holds 25–27 tok/s from 4k to 20k positions, and prefill runs at about 140 tok/s. The weights now take 77% of a decode step. What limits it next: expert prefill (F3), then the small kernels and host time of decode, then speculative decoding (F4).

After F4's MTP drafting (section 15) `UD-Q4_K_XL` decodes code at 52–55 tok/s and prose at 34–35, against 26–28 plain. The model's DFlash2 drafter runs too and is slower here. What is left of F4: output identical to plain decoding, and drafts copied from earlier text.

Past the native 262,144 positions (section 17), YaRN stretches the rotary positions, in Gufo's dynamic way or llama.cpp's fixed one. `UD-IQ4_XS` serves 524,288 with 20.7 GiB of memory left. It recalled three passphrases planted in source code across a 341,139-token conversation whose second turn moved the factor from 1 to 2. Turn 2 prefilled at 885 tok/s.

## 2. Architecture

Verified against `config.json`, the GGUF metadata and llama.cpp's implementation. Indices are 0-based.

| Part | What it is |
|---|---|
| Blocks | 48, width 2,560. Layout 12 × (3 × (Gated DeltaNet → MoE), 1 × (QSA → MoE)); QSA at blocks 3, 7, …, 47 |
| Residual (gated residual, "hyper-connections") | 4 streams of 2,560 (a 10,240-wide residual), initialised as 4 copies of the embedding. Before each mixer and each MoE: grouped RMSNorm over each stream, a rank-320 down projection (with 4 "inject" rows), SiLU, up projection, a sigmoid read gate, mean over the streams. After: each stream adds the branch output × 2·sigmoid(inject). The final mixer replaces the output norm (`output_hc_*`) |
| Gated DeltaNet | 16 QK heads and 48 V heads of 128, conv kernel 4, as on the 27B, but the output gate is a sigmoid (the 27B: SiLU) |
| QSA attention | 24 query heads, 2 KV heads, head size 256, output gate (sigmoid), q/k RMSNorm. Rotary on 64 dimensions (interleaved M-RoPE sections 11/11/10, θ 1e7). The cache holds the full K/V; the indexer picks what each query reads |
| QSA indexer | 4 query heads and 1 key head of 128 (`indexer.q_proj` 512 × 2,560, `k_proj` 128 × 2,560, BF16). Keys are pooled over blocks of 4 consecutive positions (mean of the raw keys → RMSNorm → RoPE at the block's first position). Score of a block = Σ over heads of relu(q_h · k) / √128. A token attends to the top 512 complete visible blocks plus its incomplete tail ((rank + 1) mod 4 positions, itself included): at most 2,051 keys. Up to 2,051 positions this is dense causal attention |
| MoE | 512 experts of width 640, 10 routed (softmax, normalised top-k) plus 1 shared expert with a sigmoid gate. Router weights are F32 (5.2 MB a layer) |
| N-gram embedding (PLE) | At block 1 (the model card's "layer 2"), before its mixer. 16 heads: 8 hash the bigram, 8 the trigram ending at the token, `(t0·m0) xor (t1·m1) [xor (t2·m2)]`, then `% vocab_h + offset_h` (vocabularies are primes of about 20M). An EOS in the window resets what lies before it, and a missing predecessor reads as EOS. Each head gathers one 160-value row of `per_layer_token_embd` (320,001,536 × 160, IQ4_NL, 28.8 GB). The 2,560-value result goes through a key projection (to 10,240) and a value projection (2,560), with grouped norms. The gate is sigmoid(sign(s)·√\|s\|) of each stream's key · query / √2,560. A depthwise causal convolution follows (kernel 4, dilation 3, over the 10,240 width, with its own state) |
| MTP | Separate GGUFs: one QSA block with its own experts, plus `nextn.*` (eh_proj over [enorm(e); hnorm(h)] per stream, head mixer). `shared` variants (`mtp-…-shared-Q8_0`, 2.8 GB; `Q4_K_M`, 1.9 GB) borrow the target's embedding and head (`nextn_shared_target_tensors`) |
| Vision | `mmproj-BF16.gguf` (27-block ViT, 1,152 wide, out 2,560); not in scope for the first steps |

## 3. The two files

| | `UD-Q4_K_XL` (4 shards) | `UD-IQ4_XS` (4 shards, the current upload) |
|---|---|---|
| Total | 111.3 GB | 93.7 GB |
| N-gram table | 28.8 GB IQ4_NL | 28.8 GB IQ4_NL (the same shard) |
| GPU part | 82.5 GB | 64.9 GB |
| Dense layers | Q8_0 | Q6_K (DeltaNet qkv/gate, attention q, head), Q8_0 (ssm_out, hyper-connections) |
| Expert gate/up | Q4_K (47 layers), Q5_K (1) | IQ3_XXS (28), IQ4_XS (17), IQ2_S (3) |
| Expert down | **Q5_1** (43 layers, 27.1 GB), Q8_0 (5) | **Q5_0** (33, 19.0 GB), IQ4_NL (13), **Q2_0** (2: blocks 8 and 10, 0.5 GB) |

The types in bold have no packed kernel in the pinned tinygrad (`kernels/amd_gguf.py`: Q8_0, Q2_K to Q6_K, the IQ types, MXFP4). Q2_0 is new: `d · (q − 1)` for 2-bit q, blocks of 64 with an F16 scale (18 bytes). Neither tinygrad's decoder nor llama.cpp before b12675 reads it, which is why this `UD-IQ4_XS` needs b12675. `tools/build_ref_llamacpp.sh` now builds that tag.

## 4. Memory on this machine

123 GB of RAM, a TTM limit of 122 GiB for the GPU, 2 GiB carved out as VRAM, NVMe storage.

- **GPU, `UD-Q4_K_XL`:** 76.9 GiB with upstream tinygrad, measured (section 7). The n-gram table stays in the mmap'd file. Gufo reports 88.8 GiB at a 133k context.
- **GPU, `UD-IQ4_XS`:** about 61 GiB.
- **Per context token:**
  - K/V: 24 KiB (12 layers × 2 heads × 256 × K and V × F16);
  - indexer keys: 3 to 6 KiB;
  - Gufo measured 27.5 KiB with its MTP drafter.
- **Recurrent state:** 36 DeltaNet layers × 3 MiB, plus the n-gram convolution state (9 × 10,240 floats).
- **Host, the n-gram table:** read through the page cache, 16 rows of 90 bytes per token.
  - With `UD-IQ4_XS` the table fits in RAM next to the weights (61 + 27 GiB).
  - With `UD-Q4_K_XL` it competes for the remaining 30 GiB, and cold rows come from the SSD. Strata ships it that way; Gufo measured cold rows costing 2 to 4% of decode in a first run.

**Servers at the native 262,144 context (2026-12-02).** Serving, `UD-IQ4_XS` holds 82.5 GiB of GPU memory (32.5 GiB of the 123 GB left); `UD-Q4_K_XL` holds 99.4 GiB at the end of its program build (11.7 GiB left). The first start of `UD-IQ4_XS` at this context ran the machine out of memory while building its programs: the kernel's OOM killer took the user's session services before tinyllm, whose GPU memory does not count as its own. Each program with more than one embedding lookup (any prefill call, a verify, the draft program's steps) held its own 2.4 GiB copy of the decoded IQ4_XS table: tinygrad decodes IQ4_XS through a codebook read, which its scheduler cannot fuse into the lookup's masked sum, so it writes the whole table out as float32 first. With the 25 programs that is about 40 GiB. Q8_0 tables (`UD-Q4_K_XL`) decode by arithmetic that fuses, so they never paid it. `tinyllm.tg.embedding.lookup` reads the tokens' packed rows first and decodes only those, with tinygrad's decoder: the same bits, and 6 ms rather than 27 ms for a lookup of 5 or 2,048 tokens outside a program. Each program now adds 0.2–0.8 GiB, in proportion to its rows. The warm-up also empties tinygrad's cache of freed buffers after each stage (5.4 GiB after the first prefill pass), which tinygrad itself empties only when an allocation fails, and on this APU that comes after the OOM killer.

## 5. Cost of one decode token

Bytes read, `UD-Q4_K_XL`:

| Part | Per token |
|---|---|
| DeltaNet projections, 36 layers (qkv 27.9 MB, gate 16.7, out 16.7, α/β F32 1.0) | 2.24 GB |
| QSA projections, 12 layers (q 33.4, k/v 2.8, out 16.7, indexer 3.3) | 0.67 GB |
| Gated residual mixers, 2 × 48 (4 × 3.5 MB each layer) | 0.67 GB |
| Routed experts, 10 × (Q4_K gate/up 1.84 MB + Q5_1 down 1.23 MB) × 48 | 1.47 GB |
| Shared expert and F32 router | 0.50 GB |
| Output head (Q8_0) | 0.68 GB |
| N-gram key/value projections | 0.03 GB |
| **Total** | **≈ 6.3 GB → 29 ms at 215 GB/s, about 34 tok/s** |

The dense layers, not the experts, are most of it. `UD-IQ4_XS` reads about 5.4 GB, about 40 tok/s at the same rate. Context adds little:
- attention reads at most 2,051 positions × 2 KB per layer;
- the indexer reads one 128-value key per 4 positions: 100 MB per token at 128k.

## 6. Reference engines on this machine

| Engine, file | Plain decode | Speculative decode | Prefill |
|---|---|---|---|
| Gufo, `UD-Q4_K_XL` (2026-10-18) | 28.3 tok/s at depth 0 → 27.9 at 131k | MTP: 36–40 mixed text; 117 repetitive (prompt lookup) | 1,801 tok/s (1,557 at 131k) |
| llama.cpp b11069, the same file (Gufo's table) | 22.2 → 8.0 at 131k | MTP: 31.7 mixed | 490 tok/s |
| Strata 0.1.40, `UD-IQ4_XS` | — | MTP and lookup, int8 KV: 53.8 at 8k, 51.4 at 128k | ~1,300 tok/s |
| Strata 0.1.40, `UD-Q4_K_XL` | — | 52.6 at 8k, 43.3 at 128k | ~1,170 tok/s |
| tinygrad (pinned, upstream code), `UD-Q4_K_XL` | 6.9 tok/s (4k context) | — | first token after 54 s, mostly compiling |
| tinyllm after F1, `UD-Q4_K_XL` | 26.6 tok/s (4k context), 17.8 in the server (32k context) | — | 82–108 tok/s |
| tinyllm after F1, `UD-IQ4_XS` | 31.6 tok/s (2k context) → 29.3 (4k) → 20.4 (32k) | — | — |

Radiance (checked 2026-11-25) is not in the table:
- **Different hardware:** its published Flash-Next numbers are on two Radeon AI PRO R9700 cards (gfx1201, about 5 times this machine's bandwidth together). One stream there takes 12.5 ms per decode step at about 2.4 accepted MTP tokens, 15.2 ms behind 178k of context. Prefill is about 6,700 tok/s on a 24k prompt. On one card, 4,096-token prefill steps run at 2,545 tok/s against 1,413 for 2,048-token steps.
- **Different files:** it reads only its own `.rad` containers, re-quantised from the BF16 checkpoint (113 to 175 GiB), not the GGUFs.
- **Strix Halo:** it has a gfx1151 kernel library (`libhalo`) with Flash-Next's kernels (`qsa_*`, `ple_*`, `ngram_ids`, `hc_*`, `moe_*`), but publishes no speeds on it.

Its `docs/QSA.md` is the most detailed description of the sparse attention, and the design reference for F2:
- **Skip the indexer below the bound.** While a query sees at most 2,051 positions, its selection is every block, so it skips the scoring and the top-k altogether. It decides by position, not by the configured context.
- **Cache each block key once,** when its fourth token arrives (64 bytes per token per QSA layer), plus a tail of up to 3 raw keys.
- **Score only the live history.** Scoring reads the block keys once per 4-row query tile. Both ops are narrowed to a host-side ceiling of the live context, never `max-model-len`.
- **Exact chunked top-k.** The selection splits the block list into chunks and takes a local top-k in each. It is exact and linear, with a fixed tie rule, so every form gives the same bytes.
- **Sparse attention is paged attention:** pages of 4 tokens and a 512-entry table.
- **In prefill, each query selects its own set.** Neighbouring queries share 53–73% of their pages, and tiles of 8 rows read the union of their pages once.
- **Serving settings:**
  - 2,048–4,096-token prefill steps;
  - recurrent-state checkpoints every 4,096 tokens;
  - an int8 KV cache.

Gufo's notes on how it gets there:
- custom HIP kernels for routed-expert prefill (Q5_1 down and Q4_K gate/up at 24–33 TFLOPS);
- one-launch decode mixers for the gated residual;
- 4,096-row prefill passes;
- host-side n-gram gathers with de-duplication;
- confidence-gated MTP chains;
- prompt lookup that copies up to 64 tokens per pass (code edits and tool output).

## 7. The pinned tinygrad today

`Transformer.from_gguf` handles `qwen4exp`:
- `GatedResidual` (low-rank hyper-connections);
- `Indexer(qsa=True)` with pooled keys;
- `PLELayer`: a `GGUFPackedTable` keeps the table's rows in the mmap'd file, `write_rows` hashes on the host and copies each call's rows into a staging buffer, and the device decodes them;
- `ExpertWeights` with `moe_<type>` kernels;
- DeltaNet with the sigmoid gate.

Probe (`UD-Q4_K_XL`, upstream code only, `generate`, greedy, 30-token prompt): loaded in 35.6 s, 76.9 GiB of GPU memory, first token after 54.4 s, then 6.89 tok/s. The text is a correct palindrome function.

llama.cpp b12675 on the CPU agrees:
- **The same file, the same prompt, greedy:** identical token ids for all 64 tokens (3 tok/s on the CPU).
- **The current `UD-IQ4_XS`:** b12675 loads it, Q2_0 included, and its first 16 tokens are the same.

So the model graph in the pinned tinygrad is right, at least where QSA equals dense attention.

One decode step, per-kernel times under `DEBUG=2`:

| Kernel | Time | Calls | Note |
|---|---|---|---|
| `r_5_40_2_16_4_20_2_2_2_2_2` | 34.3 ms (48%) | 43 | Q5_1 expert down projections on generic code: 0.8 ms a layer for 12 MB |
| `linear_q8_0` | 21.7 ms (31%) | 497 | the dense layers |
| `moe_q4_k` | 4.3 ms (6%) | 94 | expert gate/up, near bandwidth |
| the rest | 10.5 ms | 4,168 | |

That is 4,802 kernels and 70.8 ms of kernel time against 145 ms of wall time per token. The rest is host time: launches and the Python `generate` loop.

Two upstream limits beyond speed:
- **Attention reads the whole cache.** With an indexer mask, `TransformerBlock._attention` takes the generic attention path over the whole cache and masks the unselected positions. Decode cost then grows with context as for dense attention, and QSA's sparsity buys nothing.
- **The n-gram rows are written only by `generate`.** tinyllm's sessions call the compiled programs directly, so every call path (prefill, decode, sampled decode, verify) must write them itself.

## 8. What tinyllm needs

1. **Kernels for the missing expert types:** Q5_1 (`UD-Q4_K_XL`), Q5_0 and Q2_0 (`UD-IQ4_XS`). Expert down projections are 640 → 2,560, decode and prefill. Q2_0 also needs a decoder, since tinygrad has none.
2. **Session support:**
   - n-gram row writes before every call;
   - logits and the GPU sampler over the gated-residual head;
   - the n-gram convolution state and the indexer's pooled keys in state checkpoints (prompt reuse);
   - `tinyllm serve` picking the model up, including its chat template and tool calls.
3. **Sparse attention for decode:** gather each query's selected positions (at most 2,051) instead of masking the whole cache, and score the pooled keys with one kernel. This is what keeps decode flat with context. Done, for prefill too (section 13).
4. **Decode speed toward the 6.3 GB floor:**
   - the dense Q8_0/Q6_K projections at one row;
   - fused mixers (16 small projections a layer);
   - fewer kernels and less host time per token (4,802 now).
5. **Prefill:**
   - routed experts grouped by expert, on the matrix cores, for every expert type;
   - QSA prefill: dense up to 2,051 positions, block-sparse beyond;
   - n-gram gathers that de-duplicate rows and fetch cold pages in parallel. A 10k-token prompt needs 160k rows; read one at a time from the SSD that is about 13 s.
6. **Speculative decoding:**
   - the Flash-Next MTP drafter (`shared-Q8_0`): a gated-residual hidden state, its own QSA block and experts;
   - prompt lookup, the largest gain for code;
   - a bit-exact verify, which needs row-independent expert kernels and identical indexer selections per row.
7. **A reference oracle:** llama.cpp b12675 on the CPU for both files (6B active parameters run at usable speed there). Logit agreement goes in the GPU tests, as for the 27B. QSA's sparse selection must be checked beyond 2,051 tokens, where it departs from dense attention.

## 9. Plan

| Step | Work | Done when |
|---|---|---|
| F1. Correct and served (done, section 11) | Q5_1, Q5_0 and Q2_0 expert kernels (decode first, a correct prefill path); Q2_0 decoding; n-gram rows in every session call path; the model in `tinyllm serve` with its template; the llama.cpp b12675 oracle at short and long (> 2,051) contexts; goldens | Both files serve and agree with llama.cpp at the 27B's standard; `UD-Q4_K_XL` decodes at 20 tok/s or more |
| F2. Decode (the sparse attention done, section 13) | Experts at bandwidth; dense one-row projections; fused gated-residual mixers; the sparse decode attention; host overhead down | `UD-Q4_K_XL` 28 tok/s and `UD-IQ4_XS` 32 or more, within 5% from 4k to 128k |
| F3. Prefill (in progress, section 14) | Grouped expert prefill on the matrix cores in passes of 2,048 tokens or more (section 6), QSA prefill, n-gram gathers with prefetch | 1,500 tok/s or more on a 16k prompt (Gufo 1,801, Strata about 1,200–1,300) |
| F4. Speculative decoding (the MTP block and DFlash2 done, section 15) | Flash-Next MTP with a bit-exact verify; prompt lookup | Output identical to plain decoding (not met: equal up to rounding); 50 tok/s or more on code (met: 52–55; Strata 52.6 on `UD-Q4_K_XL`) |
| F5. Prompt reuse (done, section 12) | Checkpoints of the DeltaNet and n-gram state | The agent benchmark (`tools/agent_bench.py`) reuses as on the 27B |

Order:
- **`UD-Q4_K_XL` first:** upstream already runs it, so F1 is integration plus one kernel (Q5_1).
- **Then `UD-IQ4_XS`:** Q5_0 and Q2_0 kernels. It is the faster file, and the n-gram table fits in RAM next to it.

After F1, for agent-style coding (long prompts, many turns), the order is:
1. **Checkpoints with the n-gram convolution state (F5).** Done first, on 2026-11-25 (section 12): it was small, and without it every agent turn whose history the chat template re-renders prefilled the whole prompt again.
2. **The indexer's selection and the sparse attention (F2),** on Radiance's design (section 6). Done on 2026-11-25 (section 13): decode and prefill depend on neither the context size nor, past 2,051 positions, the position.
3. **Grouped expert prefill on the matrix cores (F3).** Expert layers are 82% of prefill time at short positions. Waiting for the first token is now the largest cost of an agent step (section 13).
4. **The rest of F2:** the small kernels and host time that remain between the weights' 31 ms and the step.
5. **Speculative decoding (F4).**

## 10. Open questions and risks

- **Memory with `UD-Q4_K_XL`.** 82.5 GB of weights plus caches leave about 30 GiB of RAM for the OS and the n-gram table's page cache. Cold rows come from the SSD. The first long prompt after start will pay for them unless gathers are parallel.
- **Bit-exact speculative verify.** On the 27B this depended on every kernel giving the same rows for one and several tokens. The expert kernels and the indexer's top-k (with its tie order) will need the same care.
- **QSA correctness beyond 2,051 tokens.** Checked since: the goldens include a 3,128-token prompt compared with llama.cpp (sections 11 and 13), and `tools/qsa_check.py` checks the kernels against float64 around the bound.
- **The `UD-IQ4_XS` upload changed recently.** Its 4-shard set with Q2_0 replaced a 3-shard set. Tests should record the shard hashes.

## 11. F1 results (2026-11-24)

### What was built

- **Expert kernels for Q5_1, Q5_0 and Q2_0** (`tinyllm.tg.kernels.moe_small`, kernel name `moe`):
  - Layout: tinygrad's decode-kernel layout (one wave per output and up to 1,024 inputs, one lane per group of 32 weights).
  - Arithmetic: each lane multiplies its 32 codes, as floats, by fp32 activations. A first version used tinygrad's int8 activations with `sudot4`. It ran at the same speed, so the version without activation rounding was kept: 1e-7 relative error against float64, where tinygrad's generic path, which rounds the weights to fp16, has 2–3e-7.
  - Speed: one token's down projection (10 experts of 2,560 × 640) takes 0.11 ms, against 0.85 ms on tinygrad's generic code. 32 tokens run at 211 GB/s (`tools/moe_kernel_check.py`).
  - Prefill goes through the same kernel, one row per token and expert, as tinygrad's own expert kernels do.
- **Q2_0 decoding:** `moe_small.install_decoders` adds type 42 to tinygrad's GGUF reader and decoder when the session module is imported. It matches ggml's `dequantize_row_q2_0` exactly (`tests/test_kernels.py`).
- **N-gram rows on every call path:** for this model only, the session keeps the ids it has fed and writes each call's rows before the call. This covers prefill chunks, decode with host-chosen tokens, decode with the GPU sampler, and sample mode, which uses the ids it read back. For now the model runs one row, without speculative decoding, and with state checkpoints off (F5).
- **N-gram rows read from the file** (`tinyllm.tg.ngram.FileRows`):
  - The problem: tinygrad copies rows out of its own mapping of the GGUF file, which `DiskDevice` sets up with `MADV_HUGEPAGE`. On this kernel and btrfs, a fault on a row not in the page cache then reads a large block of the file. A token's 16 rows of 90 bytes took 63–68 ms, twice a decode step.
  - The fix: `FileRows` reads from its own descriptor, opened with `POSIX_FADV_RANDOM`. A first pass of non-blocking reads (`preadv2` with `RWF_NOWAIT`, through ctypes) copies the cached rows in under a microsecond each. The rest go to 16 threads that read in parallel.
  - The result: 1.6 ms per token when the rows are cold (median under decode load), 0.03 ms when cached. On a file system without non-blocking reads (tmpfs) every row goes to the threads.

### Speed

Session decode (`UpstreamSession` driven directly), greedy, 30-token prompt:

| File | Context | Logits to the host | GPU sampler (as the server runs) |
|---|---|---|---|
| `UD-Q4_K_XL` | 4,096 | 21.5 tok/s | 26.6 tok/s |
| `UD-IQ4_XS` | 4,096 | 28.2 tok/s | 29.3 tok/s (27.6 with every n-gram row cold) |

One `UD-IQ4_XS` decode step at a 2,048 context runs 3,796 kernels with 34.0 ms summed under `DEBUG=2`:

| Kernel | Time | Share |
|---|---|---|
| `linear_q6` | 11.6 ms | 34% |
| `linear_q8_0` | 7.4 ms | 22% |
| `moe_iq3_xxs` | 2.1 ms | |
| `moe_q5_0` (33 layers) | 2.0 ms | |
| `moe_iq4_xs` | 1.4 ms | |
| generic code | | 15% |

**Decode follows the context size, not the position.** `UD-IQ4_XS`, GPU sampler, all at position 158:

| Context | Decode |
|---|---|
| 2,048 | 31.6 tok/s |
| 4,096 | 28.4 tok/s |
| 16,384 | 24.5 tok/s |
| 32,768 | 20.4 tok/s |

The cause is the indexer path:
- Above 2,048 positions of context, `_indexer_mask` runs the indexer at every call.
- Each QSA layer sorts max_context / 4 block scores with tinygrad's bitonic `sort`. Its index recovery compares all pairs (`mixin/op.py`), so it costs (max_context / 4)² per layer and token, at any position.
- Attention then takes the generic masked path over the cache instead of the decode kernel.
- At 131k this would be 16 times the 32k cost.

**Prefill:** one 128-token chunk of `UD-Q4_K_XL`, summed kernel time under `DEBUG=2`:
- **2,048 context:** 684 ms. 82% is the expert layers:
  - `moe_q4_k` 282 ms;
  - `moe_q5_1` 233 ms;
  - `moe_q8_0` 36 ms.

  They reread each expert's weights for every token routed to it.
- **32,768 context:** 1,098 ms. The extra 414 ms is the indexer's sort (three kernels of 233, 30 and 13 ms) and the masked attention (80 ms).

**Server:** `tinyllm serve` loads `UD-Q4_K_XL` in 32 s and then compiles for 266 s. `tools/openai_sdk_check.py`:
- **Pass:** streaming, reasoning on and off, stop sequences, seeds, a tool-call round trip and two clients at once.
- **Fail, the speed check:**
  - decode 17.8 tok/s at the default 32,768 context (the indexer's cost above; short requests showed 17.3–19.7);
  - prefill 82 tok/s on a 6,412-token prompt, 78 s to the first token.

### Correctness

Greedy records captured on the GPU (`tests/golden/qwen3.8-flash-next-*.amd.json`; the six standard prompts plus a 3,128-token source file, past the 2,051 positions where QSA becomes sparse) and compared with llama.cpp b12675 on the CPU (`tinyllm oracle reference`):

| Run | Same top token as llama.cpp | Mean / max log-probability difference |
|---|---|---|
| `UD-Q4_K_XL`, tinyllm | 104 / 112 (92.9%) | 0.060 / 0.93 |
| `UD-IQ4_XS`, tinyllm | 108 / 112 (96.4%) | 0.044 / 0.44 |
| `UD-IQ4_XS`, tinygrad's own code (`TINYLLM_KERNELS=none`) | 107 / 112 (95.5%) | 0.035 / 0.55 |
| `UD-IQ4_XS`, tinyllm without `moe` | 111 / 112 (99.1%) | 0.034 / 0.83 |
| For comparison, Qwen3.8-27B `UD-Q4_K_XL` (doc 01, section 5.5) | 95 / 96 | 0.012 / 0.15 |

In every run our token is in llama.cpp's top 8, and the tokenizers agree.

The spread between runs is mostly the method:
- Each record follows its own greedy path, so after one near-tie flip a prompt continues on different text and collects further disagreements. Four of the eight `UD-Q4_K_XL` disagreements and three of the four `UD-IQ4_XS` ones are in a single prompt.
- The router picks 10 of 512 experts, and small differences change that pick; the dense 27B has no such step.
- In isolation the `moe` kernels are closer to exact arithmetic than the generic path they replace.

Greedy decoding of the palindrome prompt gives llama.cpp's exact tokens on both files: 64 of 64 on `UD-Q4_K_XL`, 16 of 16 on `UD-IQ4_XS`.

### Against F1's done-when

- **Both files serve, tools work:** yes.
- **Agreement with llama.cpp:** top-1 agreement 93–96% against the 27B's 99%, never outside llama.cpp's top 8; log-probability differences four to five times the 27B's, for the reasons above.
- **`UD-Q4_K_XL` at 20 tok/s or more:** met in the session at a 4,096 context (26.6), not in the server at its default 32,768 (17.8). The fix is F2's first item, the indexer's selection.

## 12. F5 results (2026-11-25)

### What was built

- **State in the checkpoints.** A checkpoint now copies the n-gram embedding's convolution state (9 × 10,240 floats, 360 KiB) as well as the 36 DeltaNet blocks' recurrent and convolution states: 113 MiB in all (`UpstreamSession._state_tensors`). The other state is indexed by position and needs no copy: the attention cache, the indexer's raw keys (tinygrad pools and normalises them again on every call) and the staged n-gram rows.
- **N-gram history on resume.** `load_state` cuts the n-gram history back to the checkpoint. The next rows hash the two ids before them, and the runner only resumes from checkpoints that lie on the tokens it holds, so those ids are the checkpoint's.
- **Tests.**
  - The CPU suite checks which state is copied and the history cut, on stand-in blocks (`tests/test_checkpoints.py`).
  - The GPU suite runs `tools/checkpoint_check.py` on `UD-IQ4_XS` with 1,024-token chunks (`tests/test_kernels.py`).

### Correctness

`tools/checkpoint_check.py` on `UD-IQ4_XS`, greedy, sampling on the GPU. Each resumed request must give, bit for bit, the logits of running the same calls without the detour:

| Chunk | Resumed at | Logits | Tokens |
|---|---|---|---|
| 128 | 256 (before the prompt's last chunk) and 369 (while decoding) | identical | identical |
| 1,024 | 2,048, and 2,609 (past the bound, where the indexer selects) | identical | identical |

### The agent benchmark

`tools/agent_bench.py` against `tinyllm serve` on `UD-Q4_K_XL`:
- **Server:** 32,768 context, 8 checkpoints, 128-token chunks.
- **Session:** eight steps, greedy with thinking on, 400 tokens per reply, the client not sending reasoning back.

| Step | Prompt | Reused | Prefilled | First token after | Decode |
|---|---|---|---|---|---|
| 0 | 4,402 | 0 | 4,402 | 51.2 s | 11.6 tok/s |
| 1 | 7,220 | 4,352 | 2,868 | 46.1 s | 8.6 |
| 2 | 8,727 | 7,168 | 1,559 | 29.5 s | 8.0 |
| 3 | 10,017 | 8,704 | 1,313 | 27.0 s | 7.3 |
| 4 | 11,533 | 9,984 | 1,549 | 34.7 s | 6.7 |
| 5 | 13,074 | 11,520 | 1,554 | 38.4 s | 6.2 |
| 6 | 14,405 | 13,056 | 1,349 | 35.0 s | 5.8 |
| 7 | 17,445 | 14,336 | 3,109 | 89.4 s | 5.1 |

**Reuse works as on the 27B.** Each step prefills the tool output it adds plus at most one chunk: 13,301 tokens over steps 1 to 7, against 11,400 for the 27B's run (doc 01, section 5.9). Before F5 the server took no checkpoints for this model, so these steps would have prefilled all 82,421 prompt tokens. That is an estimated 17 to 30 minutes at this file's prefill rates, against 300 s.

**Speed at these positions is far below the 27B's.**
- **Waiting for the first token:** 27 to 89 s per step, against 5 to 6.5 s for the 27B.
- **Prefill:** the increments ran at 35 to 62 tok/s, 44 on average.
- **Decode:** it fell with the position, from 11.6 tok/s at 4.4k to 5.1 at 17k, 6.8 on average (2,522 tokens in 370 s, from the server's `/metrics`). The 27B ran at 20 to 34 tok/s with DFlash2 in the same benchmark.

F1 measured decode only at position 158, where QSA is still dense. Past 2,051 positions tinygrad's QSA path builds a mask over the whole history and runs generic attention over it, and it pools, normalises and ropes every block key again on each call (section 7). The decode step grew by about 110 ms between 4.4k and 17k positions. That is far more than the 0.3 GB of extra attention cache it reads, so the generic kernels themselves are slow.

A profile of one decode step at position 16,000 (`tools/profile_step.py --kind sampled --context 16000 --max-context 32768`, `UD-Q4_K_XL`) shows 5,305 kernels and 196 ms in all:

| Part | Time | Note |
|---|---|---|
| Attention in the 12 QSA layers (`r_3_4_8_16_4_(p4+1)`, `r_24_(p5+1)_16_16`, `r_2_3_4_(p3+1)`, `r_2_3_4_(p2+1)`, `E_(p3+1)`) | 138 ms (70%) | tinygrad's generic masked attention: with an indexer mask it leaves the flash-attention kernel (`TransformerBlock._attention`) and reads all 16,000 positions, about 11.5 ms a layer, where 2,051 positions of cache take about 0.02 ms to read at this machine's bandwidth |
| The indexer's scoring and selection | about 15 ms | follows the context size (the 32k session; section 11) |
| Dense Q8_0 layers (`linear_q8_0`, 497 calls) | 22.9 ms | 4.8 GB: at the bandwidth floor |
| Experts (`moe_q4_k`, `moe_q5_1`, `moe_q8_0`) | 7.9 ms | 1.5 GB: at the bandwidth floor |
| The rest (mixers, norms, router, n-gram, DeltaNet) | about 12 ms | thousands of small kernels |

So the weights, which a 6B-active model keeps small, cost what they should: about 31 ms, against about 80 ms for the 27B's 17 GB. The step is slow because attention runs through the generic path over the whole history: it is 70% of the step at 16k and grows with every token. With F2's sparse attention, attention and selection cost about 1 ms at any position, and the step would be about 45 ms (about 22 tok/s) at 16k as at 158. This is the first thing F2 must fix: the attention reads at most 2,051 positions whatever the position.

### Against F5's done-when

- **The agent benchmark reuses as on the 27B:** yes. The cached tokens follow the conversation and each step prefills only what it adds.
- **Not measured:** a run with `--state-checkpoints 0` for a measured before (estimated above), and the `UD-IQ4_XS` file in the benchmark.

### Other requests between the turns (2026-11-26)

A chat in Jan showed that reuse failed whenever a client sent another request between the turns. Jan asks for a chat title after every reply: a 454-token prompt that shares nothing with the conversation. The server log of a conversation that grew to 23,221 tokens:

| Turn's prompt | Reused | First token after |
|---|---|---|
| 1,336 | 0 | 8.4 s (6.3 s of it queued behind the title request) |
| 8,578 | 0 | 15.4 s |
| 14,570 | 0 | 20.7 s |
| 23,221 | 0 | 31.1 s |

The checkpoints only described the sequence the state held. The title request replaced that sequence, so every checkpoint was dropped, and the next turn prefilled the whole conversation.

What a side request really destroys is small: the recurrent state, which a checkpoint puts back, and the cache entries of its own positions (0 to about 580 here). The conversation's checkpoints and its cache entries past those positions are intact. So (`tinyllm.runner.checkpoints`):

- **A checkpoint remembers the tokens it stands for** and matches any prompt that starts with them, whatever the state holds now.
- **The runner records which token sequence wrote each cache position** (`Ownership`). A position serves a prompt only if that sequence agrees with the prompt up to it.
- **`plan` picks the cheapest way back.** It runs the positions another request overwrote again, then loads the conversation's deepest checkpoint, whose cache entries in between are valid, and runs the rest. For the 23,221-token turn above that is about 580 + 1,000 tokens instead of 23,221.
- **`feed` makes the jump.** The engine still hands the prompt over in slices from the position `begin` returns; a slice the jump already covers runs nothing. The log's `cached` is the number of tokens not run.
- **Eviction** goes by request: the oldest request's checkpoints first, a decoding checkpoint before a prompt one, a lower position before a higher. A title request cannot push out the conversation's last prompt checkpoint.

Cache entries a speculative verify writes past the accepted tokens belong to no one.

**Checks.**
- `tests/test_checkpoints.py` (CPU, the development model): a request of one chunk between two turns, with the prompt fed in one, two or three slices. The logits equal the uninterrupted conversation's bit for bit, because the positions run again are one call identical to the first one.
- `tools/checkpoint_check.py`, request 4, on the GPU: bit-identical on the development model and on `UD-IQ4_XS` with 1,024-token chunks (a 1,024-token request between the turns; 1,280 tokens reused).

**A chat with a side request after every reply**, `UD-Q4_K_XL`, 2,048-token chunks (a scratch script driving the runner as the engine does; the side request is 454 prompt tokens and 128 generated ones; replies are not sent back):

| Turn's prompt | Reused | Run | First token after |
|---|---|---|---|
| 1,200 | 0 | 1,200 | 2.3 s |
| 1,700 | 442 | 1,258 | 3.2 s |
| 8,000 | 954 | 7,046 | 8.4 s |
| 8,600 | 7,354 | 1,246 | 2.9 s |
| 14,500 | 7,866 | 6,634 | 8.3 s |
| 23,000 | 13,754 | 9,246 | 11.1 s |
| 23,700 | 22,202 | 1,498 | 3.4 s |
| 23,700, no side request before it | 22,784 | 916 | 2.0 s |

Each turn runs the 582 positions the side request overwrote plus what the conversation added since its last checkpoint. The last two rows are the same turn with and without the side request: their logits differ by at most 1.47 (mean 0.16), with the same top token. That is the rounding noise of running those 582 positions in a call of another length (section 14 measures 0.8 to 1.1 for a change of call length at 2,600 tokens).

What is left in those waits is the speed of short calls: the 1,498 tokens ran at 437 tok/s, against about 1,000 for full 2,048-token calls.

## 13. F2, the sparse attention (2026-11-25)

### What was built

`tinyllm.tg.kernels.qsa`, kernel name `qsa` (on by default). It takes over a QSA layer's attention (`TransformerBlock._attention` and `_indexer_mask`, and `Indexer._init_state` for one new cache) whenever the indexer selects, that is when the context exceeds 2,048, on gfx11. Below that tinygrad's own dense flash attention runs, as before. Four kernels, on Radiance's design (section 6):
- **Block keys.** Each call recomputes the keys of the blocks its tokens fall in (the mean of 4 raw keys, RMSNorm, rotary at the block's start) into a cache of block keys: 128 floats per block, 4 MiB per layer at a 32,768 context. A block's key is final when its fourth token arrives. The cache is indexed by position, so it needs no checkpoint.
- **Scores.** One thread per query and complete block of the live history, not of the configured context.
- **Selection.** One workgroup per query, exact and linear: a 16-way search over the scores' float bits finds the 512th largest score in 8 passes (scores are sums of relus, never negative, so their bits order like their values). Then each thread counts its run of blocks above it and equal to it, a prefix sum places the runs, and the list is written in ascending order. Equal scores at the threshold are taken lowest block first. A query that sees at most 512 blocks takes them all without reading a score. The list ends with the query's incomplete block.
- **Attention.** Paged attention over the list on the matrix cores: 8 list entries (32 keys) per tile, `decode_mma`'s tile loop with one query row per workgroup and the row a grid axis, so each prefill row gathers its own keys. A second kernel combines the splits (32 for decode, 4 for prefill).

Tests:
- `tools/qsa_check.py` in the GPU suite;
- the hook on the CPU (`tests/test_kernels.py`);
- both Flash-Next goldens re-captured on the new path.

### Correctness

**The kernels, against float64** (`tools/qsa_check.py`). Random data at Flash-Next's shapes, decode rows at positions 0 to 8,190 around the bound, and 100- and 128-row chunks across it, padded and symbolic:
- block keys within 1.3e-7 of the largest value;
- scores within 5e-7;
- every list exactly the top 512 of the kernel's own scores, ascending, then the tail block;
- attention within 4.7e-4, the precision of half-precision probabilities, as in decoding's kernel.

**The model, against llama.cpp b12675** (the golden prompts, the 3,128-token source file included):

| Run | Same top token as llama.cpp | Mean / max log-probability difference |
|---|---|---|
| `UD-Q4_K_XL`, F2 | 105 / 112 (93.8%) | 0.065 / 0.86 |
| `UD-Q4_K_XL`, F1 (section 11) | 104 / 112 (92.9%) | 0.060 / 0.93 |
| `UD-IQ4_XS`, F2 | 108 / 112 (96.4%) | 0.047 / 0.65 |
| `UD-IQ4_XS`, F1 | 108 / 112 (96.4%) | 0.044 / 0.44 |

The agreement is unchanged. One `UD-IQ4_XS` disagreement moved into the long prompt: at step 3 our two best tokens are 0.07 apart, where F1 had them 0.29 apart in llama.cpp's order.

**Against tinygrad's path,** the logits move by 0.2 to 0.6 even on short prompts, where QSA is dense attention. That comes from precision, not selection:
- tinygrad's QSA path computes attention in float32;
- the matrix-core kernels, ours and tinygrad's own flash attention, use half-precision queries and probabilities;
- tinygrad's flash attention, run at a 2,048 context on the same short prompts, moves the logits just as much (0.25 to 0.57, the mean of each step's largest difference).

With `qsa` disabled, the old records are reproduced exactly.

**Prompt reuse:** `tools/checkpoint_check.py` with 1,024-token chunks still resumes bit for bit, at 2,048 and 2,609.

### Speed

One decode step at position 16,000, the same profile as section 12:

| | F5 | F2 |
|---|---|---|
| Kernels | 5,305 | 3,884 |
| Kernel time | 196.0 ms | 40.5 ms |
| Attention, scoring and selection in the 12 QSA layers | about 153 ms | 1.1 ms (`qsa_select` 0.46, `qsa_attention` 0.36, `qsa_scores` 0.15, `qsa_attention_combine` 0.14) |
| Weights (`linear_q8_0`, `moe_*`) | 31 ms | 31 ms, now 77% of the step |

In `tools/qsa_check.py --context 32768 --time 16000` one layer takes 0.14 ms to decode and 1.85 ms for a 128-row prefill chunk. The server also compiles faster: 156 s against 275 s.

**At position 100,000** (a 131,072 context) the same profile gives 38.7 ms of kernel time: the step does not grow with the position. The part that does grow is the sparse attention's scoring and selection, which read every block's score: 4.5 ms of that step with the binary search as first written (`qsa_select` 3.1 ms, `qsa_scores` 1.0). A 16-way search, with 8 passes over the scores instead of 31, gives the same lists (the golden record is reproduced exactly). In `tools/qsa_check.py` at 100,000 positions one decode layer then takes 0.27 ms instead of 0.33: about 3.3 ms a step, against 1.7 ms at 16,000.

The agent benchmark, run as in section 12:

| Step | Prompt | Reused | Prefilled | First token after | Decode | Decode with F5 |
|---|---|---|---|---|---|---|
| 0 | 4,402 | 0 | 4,402 | 28.9 s | 27.3 tok/s | 11.6 tok/s |
| 1 | 7,220 | 4,352 | 2,868 | 19.4 s | 27.0 | 8.6 |
| 2 | 8,727 | 7,168 | 1,559 | 11.0 s | 25.8 | 8.0 |
| 3 | 10,017 | 8,704 | 1,313 | 9.4 s | 26.1 | 7.3 |
| 4 | 11,533 | 9,984 | 1,549 | 11.2 s | 25.6 | 6.7 |
| 5 | 12,832 | 11,520 | 1,312 | 9.5 s | 26.7 | 6.2 |
| 6 | 18,460 | 12,800 | 5,660 | 39.8 s | 25.1 | 5.8 |
| 7 | 19,968 | 18,432 | 1,536 | 10.7 s | 25.6 | 5.1 |

From step 5 the conversation differs from section 12's (the model read four files at once), as any change of arithmetic can make it.
- **Decode** no longer falls with the position: 25.1 to 27.0 tok/s on the 400-token replies from 7k to 20k, against 11.6 falling to 5.1.
- **Prefill** of the increments runs at about 140 tok/s, against 35 to 62.
- **Waiting for the first token** after the first step: 111 s in all, against 300 s, for 20,199 prefilled tokens against 17,703.

### Against F2's done-when

- **28 tok/s on `UD-Q4_K_XL`:** not yet, 25 to 27. The weights take 31 of the step's 40.5 ms of kernel time. The rest is thousands of small kernels (mixers, norms, router, n-gram, DeltaNet) plus host time, the remaining F2 items.
- **Within 5% from 4k to 128k:** decode is flat within the noise from 7k to 20k in the benchmark. The step's kernel time is 40.5 ms at 16k and 38.7 ms at 100k (the expert reads vary from token to token). The sparse attention adds about 1.6 ms between those positions, 4% of a step. Decode at 100k was not measured in the server.
- **`UD-IQ4_XS`:** not measured in the benchmark.

## 14. F3, prefill (in progress, 2026-11-25)

Target: 1,500 tok/s or more on long prompts, as Gufo (1,801) and Strata (about 1,200–1,300) reach on this machine.
Starting point (F2): about 140 tok/s in the agent benchmark, 128-token chunks.

### What was built

- **Grouped expert kernels** (`tinyllm.tg.kernels.moe_mm`, kernel name `moe_mm`): prefill calls of 32 tokens or more.
  - A route kernel sorts the (token, expert) pairs by expert.
  - Each expert's rows are cut into tiles of 64 rows plus one tile of 16, 32, 48 or 64 rows for the rest.
  - Each tile runs on the matrix cores with the expert's weights dequantized once for all its rows.
  - Gate and up are one kernel; the SwiGLU goes in its stores, in fp16, as the down projection's input.
  - Types: Q4_K, Q5_K, Q5_1, Q8_0 (all of `UD-Q4_K_XL`'s experts) and IQ3_XXS, IQ4_XS, IQ2_S, Q5_0, IQ4_NL, Q2_0 (all of `UD-IQ4_XS`'s). The IQ types decode through tinygrad's codebook tables and finish with one packed multiply per pair of weights. IQ4_XS loads its scales and codes as 8- and 16-byte vectors.
  - A workgroup past the routing's tiles runs no step. tinygrad's cost estimates cannot evaluate a loop count read from memory, so these kernels carry their own estimates.
  - A block's gate/up and down share one routing, and the route kernel reads 16 pairs per load: 57 → 24 ms per pass.
  - **Since 2026-11-26, one block kernel instead** (`_block_kernel`, kernel names `moe_block_*`). Each expert's rows are cut into tiles of up to 128 rows. A workgroup of 4 waves takes one tile and 64 outputs. Each wave computes 16 outputs of one weight matrix for all the tile's rows, 8 matrix tiles of 16 rows:
    - **The weights are the matrix instruction's A operand.** The instruction reads an even row from the low half-wave's lane and an odd row from the high half's (Gufo's finding; the kernel's results confirm it on this chip). So each lane decodes 8 of a fragment's 16 inputs and takes the other 8 from its partner lane with one `v_permlanex16` per word. Each weight is decoded once per tile.
    - **Weights load a block at a time.** Each lane loads its share of 256 inputs of its weight row in one go (4 groups of 32 for the 32-weight types when the inputs are not whole blocks of 256), a block ahead, and uses it over the block's steps. The step loop is unrolled over the block.
    - **Activations are staged in local memory** 32 inputs at a time. The local-memory writes, reads and barriers are C blocks whose barriers fence local memory only: tinygrad's own barrier waits for every global load in flight, which would wait for the prefetched weights.
    - **No instruction for matrix tiles a tile's rows don't reach.** A 16-row tile issues one matrix instruction per step where a full tile issues eight, so small experts take a 128-row kernel too: a matrix tile past the tile's rows issues nothing.
    - **Gate/up is two launches,** gate into an fp32 scratch buffer, then up with SwiGLU in its stores. A gate/up pair in one wave needs 128 accumulator registers and cannot also hold a block of weights.
- **The residual mixer's norm and gates** (`tinyllm.tg.kernels.hc`, `hc`): one kernel per token reads the 4 × 2,560 streams once and writes the fp16 normalised streams (the down projection's input), each stream's 1 / rms and the inject gates. The mix rebuilds the fp32 normalised streams from those, as tinygrad's computes them.
- **A tiled matrix-core kernel for Q8_0 and Q6_K** (`tinyllm.tg.kernels.gemm`): calls of whole 128-row blocks.
  - A workgroup of 8 waves computes 256 rows × 128 outputs, each wave a 64 × 64 tile.
  - Each step stages 32 inputs of activations and dequantized weights in local memory, shared by all waves.
  - Split-K for narrow layers.
  - Per layer at 2,048 rows: 29–30 TFLOPS against about 20 for the per-wave loop, on the 27B's shapes (`tools/prefill_kernel_check.py`).
  - It also takes the 27B's 128-token calls, where it is neutral (`tinyllm bench --chunk 128 --prefill 2048`, tiled against per-wave). Q8_0: 362.9 against 364.9 tok/s. `UD-Q4_K_XL`: 358.1 against 361.8. At 128 rows it needs split-K, and summing the splits costs 46 of the pass's 342 ms of kernel time.
- **Grouped sparse attention** (`qsa`, prefill calls of 64 rows or more). Groups of 4 consecutive rows share their keys. A union kernel merges the group's 4 lists and records, per block, which rows listed it. The attention kernel runs the group's 48 queries (4 rows × 12 query heads per KV head, three matrix tiles, no padding) over the union, gathering each 32-key tile once and masking each key by its row's mark and position. It normalises in place, so no combine kernel runs. The one-row kernel had all 4 waves compute the same scores: 160 matrix operations per row and tile where 64 are needed.
  - The union for any context (2026-11-28). As first written it kept one mark per 4-position block of the whole configured cache in local memory, capped at 60 KiB, so only contexts up to about 61,000 tokens took the grouped kernel; larger ones fell back to the one-row kernel, and section 13's claim that prefill does not depend on the context size no longer held. The lists are ascending and name each block once, so the union is now a merge of 4 sorted lists of at most 513 entries: a block belongs to the first list that holds it, and an entry's place is the number of distinct blocks below it, counted per list by a binary search and a prefix sum of owned entries. Its local memory (32 KiB) is set by the lists' length, and its work no longer grows with the position. No store is gated: tinygrad simplifies a gated store under its gate, and with the prefix sums in the addresses it copied the whole scan once per gate (positions past a list's end hold a sentinel instead, and write the union's length). `tools/qsa_check.py` checks the unions against numpy, `--context 262144` at the model's full context. 16,384 tokens of code (`UD-Q4_K_XL`, 2,048-token calls):
    - At a 32,768 context the old and new unions give bit-identical logits, at 1,270 tok/s both.
    - At 262,144 the old code's one-row fallback ran 1,156 tok/s and the merge runs 1,261.
    - With BEAM off, every call's logits at 262,144 are bit-identical to those at 32,768. With `JITBEAM=2` the last logits differ by up to 0.53 (same top token). The likely cause, not checked kernel by kernel: BEAM's choices are cached by kernel shape, so the kernels whose shapes hold the cache length are searched again and may sum in another order.
    - Prefill still slows with position, a cause not yet profiled: the 16,384-token calls climb from about 1,500 to 1,660 ms, and the server ran a 166,705-token prompt at 943 tok/s.
    - `tinyllm serve` now defaults this model to the context its file states, 262,144 (`serve.ARCH_NATIVE_CTX`; other models keep 32,768). The full cache takes about 7 GiB more than 32,768.
  - Each query tile has a pair of waves that split the 256 output dimensions. Since 2026-11-26 they also split each key tile's scores, 16 keys each, instead of both computing all 32. They exchange their rows' maxima through local memory (one more barrier per tile) and share one probability tile. Their partial row sums travel with it, at the barrier before the value product. That is a third fewer matrix operations. 16,384 tokens of code: 861 → 878 tok/s, the later calls about 60 ms faster.
- **The residual mix in the up projection's stores** (`gemm.mix_linear`). The tiled gemm gives each wave's four 16-output tiles the same 16 dimensions of the four streams. Its stores then form mean(sigmoid(up) × stream / rms × weight), and the 2,048 × 10,240 fp32 up-projection output is never written. Logits are bit-identical. 16,384 tokens of code: 780 → 795 tok/s.
- **fp16 expert outputs** (`moe_mm.HALF_DOWN`). The down projection writes its 2,048 × 10 × 2,560 outputs in fp16 instead of fp32, and the weighted sum over each token's experts reads them back in fp32. Calls are about 100 ms faster (16,384 tokens of code: 1,822–2,053 against 1,921–2,151 ms). On 2,600 tokens of code the last logits move by at most 0.80 (mean 0.11). A control that only changes the call size moves them by 0.93 (mean 0.13).
- **The n-gram rows off the critical path** (`tinyllm.tg.ngram`, `UpstreamSession._prefetch_ple`). Before each prefill call the host computes and copies 16 table rows per token. That took up to 3.7 s of a 16,384-token prompt. Three changes:
  - **Written ahead.** A background thread writes the next call's rows while the current call runs. The host table has a slot per position, so the running call's rows are not touched.
  - **Gathered from a mapping.** numpy gathers the rows from a mapping of the file (MADV_RANDOM, no huge pages), split over a thread pool so that page faults read from the NVMe in parallel. The old reader made one `preadv2` call per row from Python.
  - **Hashed in numpy** (`row_ids`). tinygrad's `write_rows` builds Python lists per position. Inside a model process the collector then walks millions of objects: 999 ms for 2,048 positions, against 4.7 ms in an empty process. The numpy version takes 0.2 ms and gives the same rows, checked against `write_rows`.

  Time outside the calls on 16,384 tokens of code went from 3.0–3.3 s to 0.02 s, with bit-identical logits. With the server's wait (`yield`, which releases the interpreter lock) the prompt runs at 1,016 tok/s.
- **The router** (F32 in the file, rounded to fp16 by tinygrad's loader) takes the matrix cores in prefill (`dense_mm`, F32 words): 0.94 ms at 2,048 rows against 4.2 ms on tinygrad's one-row kernel. Since 2026-11-28 its large calls run on the tiled kernel ("The expert router on kernels of its own", below).
- **Prefill passes of 2,048 tokens** (`tinyllm serve` default for this model).
  - A third program for calls of at most 256 tokens.
  - The prompt's last call starts at its last multiple of 256, so the checkpoint before it lies close to the prompt's end. The checkpoint is also on a grid every request shares: a request that resumes there makes the same calls as the one that took it. A first version that started the last call 256 tokens before the end made a replayed request diverge (`tools/checkpoint_check.py`).
  - In a symbolic chunk, the matrix-core kernels skip the blocks of padding rows (bit-identical logits with and without).
  - The sparse attention skips its padding rows.
- **BEAM search for tinygrad's generic kernels** (`--beam`, default 2 for this model). It runs at the first start (573 s against 156 s to compile) and is cached on disk after.
- **The DeltaNet block on kernels of its own** (2026-11-27; `tinyllm.tg.kernels.deltafuse` and `deltanet.gated_delta_rows`). Fixed-length calls of 32 rows or more, on any model with this block (the 27B too).
  - **Around the scan, three kernels** (`delta_qk`, `delta_v`, `delta_out`). tinygrad builds the convolution's window, sums its taps, applies SiLU, splits the result into queries, keys and values, normalises queries and keys, repeats them for the value heads that share them, transposes all three, and after the scan normalises and gates the outputs. That is about ten generic kernels, each a pass over the call's data: about 147 ms a call, as much as the scan. The three kernels read the projection's output once and write what the scan reads: 54 ms (output norm and gate 23, values 18, queries and keys 13).
  - **Queries and keys once per key head.** The scan reads head h modulo the key heads, where tinygrad wrote a copy per value head.
  - **The scan with a state row on four lanes** (`gated_delta_span4`). tinygrad's layout spreads a row over all 32 lanes, four values a lane. Each of a row's two dot products is then summed across the wave, five swizzles and five adds: 80 of the about 170 vector operations per token for a wave of four rows. With a row on four lanes, a lane sums 32 products itself and the row's sum takes two swizzles, and a wave holds eight rows. That is about 21 operations per row and token against 42: 150 → 101 ms a call.
  - **Padded calls** (section 15): the scan runs as two kernels, the first leaving the state at the kept row in its buffer; rows past the prompt's end have beta 0 and decay 1.
  - The lane index of that scan is tinygrad's `WARP` axis, the wave's own lane. A `LOCAL` range that a kernel uses through `// 4` and `% 4` is split by tinygrad into two hardware dimensions (8 by 4 here), and sums over a row's four lanes then mixed four rows. tinygrad's own scan uses its range whole and sums over all 32 lanes, so it is not affected. The same split broke the gated residual's norm kernel later (below).
- **Activations by tile for the tiled matrix kernel** (2026-11-28; `gemm.blocked_shape`, `gemm.blocked_linear`).
  - **What was slow.** A step of the tiled kernel copies 32 inputs of each of its block's 256 rows into local memory. In a (rows, inputs) array those are 256 pieces of 64 bytes, a row apart. With many inputs and few outputs, few workgroups share each piece and the kernel waits for memory: 12 TFLOPS for the gated residual's down projection (10,240 → 320), 25 for the DeltaNet and attention output projections (6,144 → 2,560), against 40 for the layers with many outputs. Diagnostics on the output projection's shape (`gemm.DIAG`): 19 TFLOPS as it was, 35 when every step reads the same 32 inputs (cached), 43 with no activation loads.
  - **The layout:** (row blocks, 32-input blocks, 256 rows, 32 inputs). A step's activations are 16 contiguous KB, and a workgroup's steps follow each other in memory. Under equal load the output projection takes 1.69 ms instead of 3.32 and the down projection 0.46 instead of 1.18, with the same bits.
  - **Who writes it.** The kernels that produce these activations write them in that layout: the gated residual's norm kernel (`hc`), the DeltaNet block's output kernel (`deltafuse`), and a new kernel for the attention's output times its gate (`qsa_gated_out`). A layer asks for it (`gemm.takes_blocked`) when its call has a fixed number of rows and goes to the tiled kernel; other calls keep rows.
  - **Fewer splits.** Calls of 256-row blocks are split along the inputs until they have 80 workgroups, not 320: the down projection in two splits instead of eight, the output projections and the shared expert's down projection unsplit, its gate and up in two. Most of the kernels that summed the splits are gone. Calls of 128-row blocks (the 27B's) keep 320.
  - **Per call** (profile): dense Q8_0 553 → 427 ms. The down projection 105 → 41, the two output projections 2.65 → 1.64 ms a layer, the shared expert's gate and up with the attention's key and value layers 29 → 17. The norm kernel pays 7 ms for its scattered stores (71 → 78).
  - **A range used through `//` and `%`.** The norm kernel had one range of 256 threads and took the wave as `tid // 32`. When its stores began to use `tid % 32` too, tinygrad split the range into two hardware dimensions, 8 by 32. A hardware wave was then 4 lanes of each of 8 of the kernel's "waves", and its sums across a wave mixed them: 1 / rms wrong by up to 0.3, logits by 17. The timed run with that bug looked like a clean result (1,159–1,168 tok/s); only the comparison of its logits showed it. The kernel now declares the lane as a `WARP` range and the wave as a `LOCAL` one, as the matrix kernels do.
- **The expert router on kernels of its own** (2026-11-28). Besides the experts themselves, an FFN block computes the router's matrix product (2,560 → 512, F32 weights), chooses 10 experts a token with their weights, and builds the tables that group the 20,480 token–expert pairs by expert. In the profile of a 2,048-token call these took 44, 31 and 19 ms.
  - **The matrix product on the tiled kernel** (`gemm`, type F32). A thread reads 16 fp32 weights and rounds them to fp16 as tinygrad's loader does. Calls of whole 128-row blocks go there; smaller ones keep the per-wave loop (`densemm`). It runs unsplit and gives the per-wave loop's logits bit for bit.
  - **Selection in one kernel** (`tinyllm.tg.kernels.moe_select`; calls of 128 rows or more with a fixed number of rows). tinygrad's `pairwise_topk` ranks every logit of a row against the 511 others, and the gather and softmax that follow are two more generic kernels. Here a wave takes a row. Each lane holds 16 logits as integer keys that order as the floats do, and ten rounds each take the wave's largest remaining key, the lowest index first among equal ones: `pairwise_topk`'s order. The kernel also writes the softmax over the selected logits. 0.07 ms against 0.61 (`tools/moe_route_check.py --time`).
  - **Routing tables in chunks** (`moe_mm.route`; calls of 2,048 pairs or more). The table kernel was one workgroup, so it ran on one compute unit: every expert's thread read all the pairs twice. Now a first kernel counts each chunk of 512 pairs per expert, a workgroup per chunk, and the table kernel runs a workgroup per chunk too, each placing its own pairs after those of the chunks before. 0.06 ms against 0.62, the same tables.
  - **One fp16 copy of the block's input.** By the kernel counts, the experts converted the block's fp32 input to fp16 for themselves, and the router and the shared expert shared a second conversion. All now read one copy (`moe_mm._shares_input`), handed to each reader in the shape it uses: asked for a contiguous tensor, tinygrad copies a reshaped one again even when it already is contiguous.
  - **Per call** (profile, complete kernel lists): 1,621 → 1,541 ms in 2,696 → 2,504 kernels. Selection 31.1 → 2.7 ms, routing tables 19.3 → 1.9, the elementwise kernels of the input's size (the conversions among them) 16.2 → 13.7 in 144 → 96 calls. The router's product with the shared expert's gate and up, which the profile now times together (next point): 58.6 → 33.4.
  - **What the profile's kernel times mean.** The GPU does not wait for a kernel to finish before it starts the next one when the next does not depend on it. The router's product (32 workgroups, 40% of the machine) and the shared expert's gate and up now run at the same time: the profile shows the two shared-expert kernels at 0.24 µs each and their time under the router's. The sum over a call is right; the split between neighbours that do not depend on each other is not. This is also why the unsplit product is the better choice although it looks worse alone (below).
- **The mixer on fewer bytes** (2026-11-28). Before each sublayer the gated residual read the 84 MB of fp32 streams three times, in the norm kernel, in the mix and in the residual update, and wrote them once.
  - **The mix from the norm kernel's fp16 tiles** (`hc.MIX_TILES`, `gemm.mix_linear(xn=...)`). The mix is formed in the up projection's stores from the normalised streams. It recomputed those from the fp32 streams, 1.3 million pieces of 64 bytes a row (41 KB) apart. It now reads the fp16 copy that the norm kernel writes by tile for the down projection: a workgroup's 256 rows of 32 dimensions of the four streams are four tiles of 16 KB. In the profile the mix takes 59 ms a call instead of 85; the wall clock went from 1,667–1,669 to 1,627–1,631 ms a call. The mix's inputs are then rounded to fp16, which its readers do to its output anyway.
  - **The residual update in the next norm kernel** (`hc.FUSE_UPDATE`). Where one gated residual follows another inside a block (attention or DeltaNet, then the FFN: 48 of the 96), the second one's norm kernel forms the streams itself, streams + output × gates as `GatedResidual` adds them, writes them and normalises them. The streams are read once for both. 1,637–1,642 → 1,622–1,623 ms a call. The update at the end of a block stays tinygrad's: the block is a compiled function and returns the streams.
  - **Which calls.** Both apply to calls of whole 128-row blocks with a fixed number of rows, the calls whose down projection reads tiles. Smaller calls, the stored golden records' among them, compute as before.
  - **A tensor that is still alive is written out.** tinygrad schedules a block's graph at the block's end, and an intermediate whose `Tensor` object is still referenced then gets a buffer of its own instead of being fused into its reader. My first version of the fused update kept the last sublayer's streams, output and gates in a module variable until the next call: with the fusion switched off and the logits unchanged bit for bit, that alone cost 35 to 50 ms a call, and with it on the fusion measured as a loss. (An attempt weeks earlier had failed the same way.) The parts are now remembered under the id of the tensor the model code carries and dropped when that tensor dies (`hc._remember`, `weakref.finalize`).
  - **Per call:** profile 1,541 → 1,505 ms in 2,507 → 2,363 kernels. The mixer's kernels together 288 → 235 ms: the mix 85 → 59, the norm kernels with the 48 updates they took over and the 48 updates left 162 → 145, the down projection 41 → 31.

### Correctness

- **Per kernel:**
  - grouped experts against tinygrad's decoding of random blocks: 1e-4 of each dot product's size;
  - fused gate/up against an fp16-input float64 reference: 4.7e-4 (the fp16 output) for Q8_0. Types whose block scale is a product (the K-quants, IQ4_XS, IQ3_XXS, IQ2_S) round it to fp16 and then each weight again, up to 2.4e-3;
  - tiled Q8_0: 2e-6;
  - the mixer kernel: fp16 rounding, gates to 1.5e-7.
- **The DeltaNet kernels:**
  - `tools/delta_scan_check.py` (no model) compares every layout of the scan with the recurrence in float64: outputs and state agree to 2e-7 of the largest value, with shared key heads or not, from position 0 and from a later one, and with the state kept at a row inside the call.
  - `tools/deltanet_check.py` compares the block's path on these kernels with tinygrad's, on the model's own blocks with random inputs and states: outputs to 1.6e-4 (they pass through fp16), the recurrent state to 1.5e-6, the convolution state bit for bit, the kept states of a padded call included.
  - In the model, the last logits of the 16,384-token prompt move by 0.80 with the three kernels and by 0.64 more with the scan, the top token unchanged. A control that only changes the call size moves them by 0.93.
  - **The stored records** (`tests/golden/*.amd.json`) prefill in 32-token calls, which these kernels take, so every record moved: by 0.04 logits on the 27B's BF16 file, 0.14 to 0.43 on its quantized files, 0.2 on the small model, against a tolerance of 0.02 between runs on one device. The quantized files move more, probably because decoding quantizes their activations to 8 bits, which turns a last-bit difference into a visible one (not checked further). No file of the 27B or the small model changed a token. Each record was captured again and both captures compared with llama.cpp (`tinyllm oracle reference`, 96 positions per file):

    | File | Same top token, before and after | Mean / max log-probability difference before | After |
    |---|---|---|---|
    | 27B `BF16` | 96 / 96 | 0.0010 / 0.0100 | 0.0010 / 0.0098 |
    | 27B `Q8_0` | 95 / 96 | 0.0047 / 0.0786 | 0.0049 / 0.0749 |
    | 27B `UD-Q8_K_XL` | 95 / 96 | 0.0042 / 0.0665 | 0.0040 / 0.0659 |
    | 27B `UD-Q4_K_XL` | 95 / 96 | 0.0114 / 0.1081 | 0.0115 / 0.1081 |
    | 27B `Q6_K` | 95 / 96 | 0.0106 / 0.1400 | 0.0107 / 0.1400 |
    | 27B `Q4_K_M` | 95 / 96 | 0.0097 / 0.1109 | 0.0099 / 0.1188 |
    | 27B `Q4_0` | 95 / 96 | 0.0080 / 0.0848 | 0.0081 / 0.0848 |
    | 0.8B `Q8_0` | 96 / 96 | 0.0155 / 0.1595 | 0.0144 / 0.1595 |
    | 0.8B `UD-Q4_K_XL` | 96 / 96 | 0.0160 / 0.1260 | 0.0170 / 0.1260 |

    The one disagreement of each quantized 27B file is the same near tie before and after.

    Flash-Next's two records moved by 1.4 and 1.6 logits, its usual noise (the 512-expert router amplifies small differences). `UD-IQ4_XS` kept its tokens; `UD-Q4_K_XL` changed one, at a near tie in the 3,128-token prompt. Both agree with llama.cpp a little better than before (the table below).
- **Activations by tile:**
  - `tools/tile_layout_check.py` (no model): the tiled kernel gives the same bits from rows and from tiles (Q8_0 and Q6_K, wide and narrow output blocks, 128- and 256-row blocks); the norm kernel and the DeltaNet output kernel write the same bits in both layouts; the attention's gated output kernel matches tinygrad's expression bit for bit.
  - In the model: with the row layout's splits, the last logits of the 16,384-token prompt are the same bit for bit as with rows, and rows give the bits they gave before this work. The new split choice moves them by 0.85, with the same top token (sums in another order).
- **The router's kernels:**
  - `tools/moe_route_check.py` (no model): the selection kernel picks exactly `pairwise_topk`'s experts, in its order, on logits with equal values, signed zeros and a wide range, at four sizes; its weights are tinygrad's bit for bit and within 1e-7 of float64; rows of NaN, infinities and random bits still select 10 distinct experts in range. The tables built in chunks are the one-workgroup kernel's, entry for entry (even, skewed and padded selections), and the pairs by expert are NumPy's stable sort. `tools/prefill_kernel_check.py --type f32` checks the tiled kernel's F32 path against NumPy. Both run in the GPU test suite (`moe-route`, `f32-prefill`).
  - In the model, 4,096 tokens of code, each change alone against none: the shared copy and the chunked tables give the same logits bit for bit; so does the selection kernel when tinygrad computes the weights from its experts (`moe_select.WEIGHTS = False`), so the experts are the old path's on real data. With the kernel's own weights the logits move by up to 1.4, and by 0.79 on the 16,384-token prompt, with the same top token: the weights are the same numbers to the last bit when computed alone, but the kernel that sums the experts' outputs is then built from another expression and sums in another order.
  - The router's product on the tiled kernel gives the per-wave loop's logits bit for bit on the 16,384-token prompt.
  - Against llama.cpp b12675, the `UD-Q4_K_XL` golden prompts captured with 2,048-token prefill calls (the stored records use 32-token calls, which none of these kernels take): 105 / 112 same top token before (mean / max log-probability difference 0.051 / 0.81), 106 / 112 now (0.051 / 0.81). The stored records are unchanged.
- **The mixer on fewer bytes:**
  - `tools/tile_layout_check.py` (no model): the mix from the fp32 streams and from the fp16 tiles both match NumPy to 3e-7 of the largest value, and differ from each other by 2.6e-4 of it (the streams' rounding to fp16). The norm kernel with the update writes tinygrad's own sum bit for bit; its normalised streams, gates and 1 / rms differ from the plain kernel's on those streams by one unit in the last place (the compiler fuses the two kernels' multiplies and adds differently).
  - In the model, the 16,384-token prompt: with both off, the logits are the router step's bit for bit. With both on they move by 0.64 with the same top token (the mix alone 0.80, the update alone 0.66).
  - Against llama.cpp b12675 with 2,048-token calls. The golden prompts hold one prompt long enough to reach these kernels: 106 / 112 same top token before, 105 / 112 with the mix from tiles (a near tie on that prompt, which has flipped both ways across earlier changes). Six longer prompts (four of code, two of prose, 2,120 to 3,346 tokens, 16 steps each):

| Run | Same top token as llama.cpp | In its top 8 | Mean / max log-probability difference |
|---|---|---|---|
| before | 88 / 96 | 95 / 96 | 0.131 / 2.60 |
| the mix from tiles | 90 / 96 | 96 / 96 | 0.115 / 2.60 |
| and the update in the norm kernel | 89 / 96 | 96 / 96 | 0.133 / 2.63 |

  - The stored golden records are unchanged (their calls are 32 tokens). The CPU suite (197) and the 61 GPU tests pass.
- **Rounding noise:** the mixer kernel moves the logits of a 2,600-token prompt by up to 1.4. A control that only changes the chunk size moves them as much (0.8–1.1).
- **The grouped attention and a key-less tile:** a union tile can hold no key of one of the group's rows. When that is a row's first tile, its running maximum is still −∞, and −∞ − (−∞) made the rescaling NaN. The checkpoint test's repetitive prompt (one code snippet repeated) hit it: NaN logits, garbage tokens. The maximum is now clamped at −1e30. `tools/qsa_check.py` has a case with hand-made disjoint lists that fails without the clamp. The check tools had let a NaN pass, because Python's `max(0.0, nan)` is 0.0; they now use `np.maximum`.
- **Determinism and prompt reuse:** the same prefill three times gives identical logits. `tools/checkpoint_check.py` with 1,024-token chunks (static, symbolic and short-call programs) resumes bit for bit, at 2,304 and at 2,609.
- **The model against llama.cpp b12675** (the golden prompts, re-captured):

| Run | Same top token as llama.cpp | Mean / max log-probability difference |
|---|---|---|
| `UD-Q4_K_XL`, and the DeltaNet kernels | 108 / 112 (96.4%) | 0.042 / 0.76 |
| `UD-Q4_K_XL`, and fp16 expert outputs | 107 / 112 (95.5%) | 0.045 / 0.76 |
| `UD-Q4_K_XL`, block experts and key-split attention | 107 / 112 (95.5%) | 0.047 / 0.79 |
| `UD-Q4_K_XL`, F3 so far | 108 / 112 (96.4%) | 0.046 / 0.65 |
| `UD-Q4_K_XL`, F2 | 105 / 112 (93.8%) | 0.065 / 0.86 |
| `UD-IQ4_XS`, and the DeltaNet kernels | 110 / 112 (98.2%) | 0.040 / 0.67 |
| `UD-IQ4_XS`, and fp16 expert outputs | 110 / 112 (98.2%) | 0.045 / 0.80 |
| `UD-IQ4_XS`, block experts and key-split attention | 110 / 112 (98.2%) | 0.038 / 0.48 |
| `UD-IQ4_XS`, F3 so far | 109 / 112 (97.3%) | 0.036 / 0.45 |
| `UD-IQ4_XS`, F3 before its grouped experts | 111 / 112 (99.1%) | 0.036 / 0.62 |
| `UD-IQ4_XS`, F2 | 108 / 112 (96.4%) | 0.047 / 0.65 |

### Speed

One 2,048-token pass of `UD-Q4_K_XL` (`tools/profile_step.py --kind prefill --chunk 2048`), kernel time:

| Step | ms per pass | Note |
|---|---|---|
| F2 kernels, grouped experts | 3,462 | experts 764, generic 1,325, dense Q8_0 674, attention 314, router 230, DeltaNet 138 |
| + BEAM-tuned generic kernels | 2,888 | generic 1,325 → 781 |
| + router on the matrix cores | 2,702 | |
| + mixer kernel | 2,520 | |
| + fused gate/up | 2,457 | |
| + tiled Q8_0 | 2,406 | dense Q8_0 608 → 517 |

The same pass of `UD-IQ4_XS`:

| Step | ms per pass | Note |
|---|---|---|
| the kernels above, its experts one row per pair | 11,937 | |
| + its expert types grouped | 2,919 | |
| + IQ4_XS vector loads | 2,647 | |
| + Q6_K on the tiled kernel | 2,549 | Q6_K 396 → 268 |

At 128-token chunks the pass was 717 ms for 128 tokens, 11.6 times as long per token. Experts at 2,048 rows against the one-row kernels, one call at the model's shapes (`tools/moe_mm_check.py`): Q4_K gate 5.0 against 83.5 ms, Q5_1 down 7.1 against 110.5 ms.

Wall clock, `UD-Q4_K_XL`, 2,048-token calls:
- `tinyllm bench --chunk 2048 --prefill 10240 --ctx 24576` (positions 0 to 20k): 2,362 ms per call, 867 tok/s, before the grouped attention.
- **16,384 tokens of code** (tinyllm's sources; a scratch script timing each call and checking the last logits are finite): grouped attention and fused mix 795–797 tok/s, calls 2,096 → 2,400 ms. One-row attention: 773 tok/s, calls 2,198 → 2,486 ms.
- **The same with the block expert kernel: 861 tok/s,** calls 1,911 → 2,212 ms, the same last-row top token. With the key-split grouped attention too: **878 tok/s**, calls 1,921 → 2,151 ms. With fp16 expert outputs and the n-gram rows off the critical path, measured with the server's wait mode: **1,016 tok/s**, calls 1,810 → 2,076 ms, 0.02 s outside the calls. `UD-IQ4_XS`, the same prompt: 995 tok/s, calls 1,863 → 2,119 ms.
- **With the DeltaNet kernels** (2026-11-27, the same prompt and wait mode, two timed runs per setting, one process after the other): 1,010–1,013 tok/s before, 1,058–1,061 with the three kernels around the scan, **1,089 tok/s** with the scan's rows on four lanes too. Calls 1,760 → 1,932 ms (before: 1,900 → 2,076).
- **With activations by tile** (2026-11-28, the same prompt, two timed runs per setting): rows as before 1,067–1,078 tok/s; tiles with the rows' splits 1,127; tiles and the new splits **1,166–1,173 tok/s**, calls 1,624 → 1,799 ms.
- **The server with the DeltaNet kernels** (one run each, my own instance): in the agent benchmark a step with about 1,310 new tokens, one call padded to 1,536, waits 1.71–1.72 s for its first token, and a step with about 1,550, padded to 1,792, waits 1.89–1.92 s. Before: 1.89–1.91 s (1,514–1,533 new tokens) and 2.11–2.12 s. The first step's 4,402 tokens: 4.88 → 4.58 s. The SDK check's 6,412-token prompt: 968 → 1,045 tok/s, first token 6.62 → 6.14 s.
- **With the router's kernels** (2026-11-28, the same prompt, two timed runs per setting, one process after the other): as before 1,171–1,175 tok/s (calls of 1,743–1,749 ms on average); the router's product on the tiled kernel 1,187–1,190; with the selection kernel 1,206–1,210; with the tables in chunks 1,229–1,231; with one fp16 copy **1,234–1,235 tok/s** (1,659–1,660 ms, calls from 1,537 to 1,708).
- **The server with activations by tile** (2026-11-28, one run, my own instance): in the agent benchmark a step with about 1,400 new tokens, one call padded to 1,536, waits 1.56–1.65 s for its first token, and a step with about 1,600, padded to 1,792, waits 1.74–1.78 s (the day before 1.71–1.72 and 1.89–1.92 s). The first step's 4,402 tokens: 4.58 → 4.18 s. The SDK check's 6,412-token prompt: 1,045 → 1,141 tok/s, first token 6.14 → 5.62 s. The 27B's Q8_0 file, whose output projection takes tiles in blocks of 128 rows, is unchanged: 372.5 tok/s (`tinyllm bench --chunk 128 --prefill 2048`).
- **With the mixer on fewer bytes** (2026-11-28, the same prompt, two timed runs per setting, one process after the other): as before 1,222–1,231 tok/s (1,663–1,676 ms a call), now **1,263 tok/s** in both runs (1,621 ms, calls from 1,502 to 1,672).
- **The server with the router's kernels** (2026-11-28, one run, my own instance): in the agent benchmark a step with about 1,310 new tokens, one call padded to 1,536, waits 1.49–1.52 s for its first token, and a step with about 1,550, padded to 1,792, waits 1.67–1.69 s (earlier that day 1.56–1.65 and 1.74–1.78 s). The first step's 4,402 tokens: 4.18 → 3.95 s. The SDK check's 6,412-token prompt: 1,141 → 1,199 tok/s, first token 5.62 → 5.35 s. The start that rebuilt the programs was ready after 860 s, the next one after 60 s with its 33 programs loaded. The 27B has no layer these kernels take (its only two-dimensional F32 tensors are the DeltaNet convolutions), and its golden records pass unchanged.
- **The server with the mixer on fewer bytes** (2026-11-28, one run, my own instance): the SDK check's 6,412-token prompt 1,199 → 1,220 tok/s, first token 5.35 → 5.26 s. In the agent benchmark the first step's 4,402 tokens wait 3.88 s instead of 3.95; the steps with one padded call are within the run-to-run spread (1.51 s for about 1,310 new tokens, 1.66–1.68 s for about 1,550). The start that rebuilt the programs was ready after 820 s.
- **The 27B with the DeltaNet kernels** (`tinyllm bench --chunk 128 --prefill 2048`, two runs per setting, `TINYLLM_KERNELS` without and with `delta`): `UD-Q4_K_XL` 355–359 → 372–373 tok/s, Q8_0 364–365 → 373–374. Decode is unchanged (12.44 and 7.94 tok/s): the kernels take prefill calls only.
- The timed text is frozen since 2026-11-26 (a copy of the sources and tools of that day), so that source edits do not change the prompt. Host time varies with the page cache: the n-gram table (28.8 GB) does not stay cached beside the GPU's 111 GB. A profile of real code at positions 2k to 4k: 2,200 → 2,060 ms summed, experts 782 → about 575.

**Expert routing on real code** (a dump of every layer's selections over the 8 calls of those 16,384 tokens). Per layer, about 437 of the 512 experts get rows:

| Rows of an expert | Experts per layer | Rows per layer |
|---|---|---|
| 1–16 | 211 | 1,311 |
| 17–48 | 120 | 3,538 |
| 49–128 | 68 | 5,205 |
| 129–512 | 37 | 8,702 |
| more | 2.6 | 1,724 |

The busiest expert of a layer gets up to 1,425 of the 2,048 tokens. Tiles of 128 rows: 503 per layer; tiles of 64 and a rest: 624. `tools/moe_mm_check.py --routing` replays such a dump layer by layer, and `--skewed` approximates it (shares falling as 1 / rank).

**The block kernel against the per-wave kernels**, layer 60 of the dump at the model's shapes, ms per call (`moe_mm_check.py --routing`):

| | Fused gate/up (Q4_K) | Down (Q5_1) |
|---|---|---|
| per-wave kernels, tiles of 64 and a rest | 10.09 | 7.06 |
| block kernel | 7.59 | 6.19 |

What the block kernel's time is (per-kernel profile, the same layer; diagnostics in `moe_mm.WIDE_DIAG`):

| | Gate + up | Down |
|---|---|---|
| as built | 6.58 | 5.13 |
| every tile reads expert 0's weights (cached) | 5.26 | 3.15 |
| constant activations | 5.29 | 5.22 |
| constant weights (no loads, no decoding) | 3.66 | 2.60 |

The matrix work alone runs near the chip's peak. Weight traffic still does not overlap it: 2 ms of down's 5.1, 1.3 of gate/up's 6.6. Decoding costs 1.6 ms in gate/up.

A first measurement gave the grouped attention 924 tok/s against 757, with calls getting faster as the context grew. That was the NaN bug below: once some rows' hidden states were NaN, their expert routing degenerated onto a few experts, and the pass got cheaper. A kernel bug can make a pass faster. Check the output of every timed run. The two-wave split of the output dimensions was chosen in that run (against 4: 888, and 1: 862) and not re-measured.

`tinyllm bench`'s synthetic prompt (token ids 1,000 to 1,999, repeated) is a poor stand-in for this model, because block selection and expert routing follow the content. Measure Flash-Next on real text.

In use:
- **A 16,384-token prompt in a session:** 20.5 s, 800 tok/s, of which 0.9 s is host time (the n-gram rows).
- **The agent benchmark** (as in section 13): prefill 560–650 tok/s; 26 s waiting for the first token over steps 1–7, against 111 s with F2 and 300 s with F5. Decode is unchanged at 25–27 tok/s.

### Tried, not kept

Measured in the model at 2,048 rows unless noted:
- **Q8_0 per-wave loop:** 128-row token tiles (887–991 ms against 654); activations shared in local memory (930–1,773); no local-memory reservation (752); weights a step ahead (654 against 608 in a later run); other compiler interleaving hints (no gain).
- **Expert kernel:**
  - 4 waves per workgroup: no gain.
  - Gathered activations shared in local memory: 1,021–1,609 against 752.
  - One group per step: 1,093.
  - Fused gate/up with two output tiles per matrix: 1,043. With one, the default, 746.
  - Only 64-row (or 48, 32) tiles: 1,117–1,977.
  - Weights a step ahead: 796.
- **Tiled kernel:** two buffers with the next step held in registers: 20 against 25 TFLOPS. Two blocks per step: 22. 256 × 256 blocks: 24.7. One buffer allocated as two: 20, so local memory limits how many workgroups share a compute unit.
- **4,096-token passes:** 2,305 ms per 2,048 tokens, 6% better, for twice the activation memory.
- **A tiled expert kernel** (as the tiled gemm: a workgroup of 4 waves per tile and 64 outputs, activations and weights staged in local memory). Where the per-wave loop's time goes, at the model's shapes with uniform routing, ms per layer: 16.3 in all; 14.8 with constant activations; 12.6 with every expert reading expert 0's weights from the cache; 9.9 with constant weights; 8.7 with both constant. So the weights' memory traffic (3.7) and conversion (2.8) add to the matrix work instead of overlapping it, at 200–256 VGPRs (6–7 waves per SIMD).
  - fp16 weights staged per 32 inputs: gate/up 13.6 against 9.2 ms. Each step reads 16 bytes from each of 128 weight rows, so the caches thrash. The next step's raw words held in registers: no change.
  - Raw blocks staged per 256 inputs (128 for 32-weight blocks), each wave dequantizing from local memory: gate/up 10.2 against 9.2, down 6.3 against 7.1.
  - In the model, the faster kernel per tile class: 52 ms less in a profile, 12 ms more in wall clock (2,374 against 2,362 ms per call, synthetic prompt). On code it gave 912 against 897 tok/s, but that run had the grouped attention's NaN bug, so it is not evidence either way. Removed.
- **Barriers that fence local memory only.** tinygrad's barrier is a workgroup-scope fence, which in WGP mode waits for every outstanding global load. A barrier fenced to local memory changed neither the tiled expert kernel nor the tiled gemm, pipelined or not (gemm 25–36 TFLOPS either way). The block kernel needs it: it keeps prefetched loads in flight across its barriers.
- **The residual update inside the next sublayer's norm kernel.** That kernel would read the previous streams, the sublayer's output and its gates, and write the new streams, to save one 84 MB read of the streams per sublayer. Only 48 of the 96 updates reached it: elsewhere the streams pass through other operations first. The calls got about 100 ms slower (971 against 1,016 tok/s), and the logits moved by up to 0.75. tinygrad already fuses the update with the sublayer's last operations, and splitting them makes the output be written out. Removed. Since 2026-11-28 the 48 updates inside a block are in the norm kernel after all: what had made the output be written out was a reference my hook kept to it ("The mixer on fewer bytes").
- **Towards the block kernel** (2026-11-26, `moe_mm_check.py` on layer 60 of the routing dump, fused gate/up then down, ms per call; before: 10.09 and 7.06):
  - A gate/up pair per wave in 128-row tiles needs 128 accumulator registers. With tinygrad's local-memory reads, the compiler hoisted every tile's reads ahead of the matrix work and spilled: 15.8. With the reads inside the tile blocks: 10.16 and 7.04. With weights loaded a step ahead and barriers fencing local memory: 9.48 and 6.44. Two or three steps ahead: no change. Replaced by one matrix per wave and block-sized weight loads.
  - Experts of at most 48, 32 or 16 rows kept on the per-wave kernels: gate/up 8.3–9.5 against 7.6. On those experts alone, kernels of their own height (16, 32 or 48 rows): 7.9 against 4.9 on the per-wave kernel.
  - No activation load for rows past a tile's count (a branch per load): gate/up 7.58 → 8.72.
  - Activations two or three steps ahead: within noise (7.47–7.58, 6.12–6.28); kept at two.
  - Down's rows loaded whole (its 20 steps unrolled, 80 registers of weights): 10.5 against 6.3.
  - Workgroups of 2 or 8 waves: slower than 4.
  - The per-wave kernel at 4 groups (128 inputs) per step: small gate/up tiles 4.92 → 4.49 ms, the model 820 → 827 tok/s. It is the default for that kernel, which now runs only with `SMALL_MAX` above 0 or `WIDE_TILES` off.

- **Other layouts of the DeltaNet scan** (2026-11-27, ms per 2,048-token call in the profile; tinygrad's layout 150, a state row on four lanes 101):
  - A row on one lane, so that no sum crosses lanes: 682. The lane's 128 state values and the 128 keys do not fit the wave's registers, and the compiler spills them.
  - A row on two lanes: 104. On eight lanes: 170, slower than tinygrad's 32, for a reason not found (by operation count it should lie between four lanes and 32).
  - tinygrad's layout with its sums across the wave done by lane permutes in place of swizzles: bit-identical and no faster. The swizzles themselves are not what limits the scan.

- **Towards activations by tile** (2026-11-28):
  - A copy from rows into tiles by a generic kernel: 0.7 ms for the output projection's 25 MB and 1.1 ms for the down projection's 42 MB, more than the layout saves (1.6 and 0.7 ms). The producing kernels write tiles instead.
  - Tiles ordered by input block first, then row block: the same speed under equal load (1.697 against 1.693 ms). A first measurement gave it 1.40 against 1.84: the slow copy that preceded it let the GPU cool, and the kernel after it ran faster. Compare kernels with the same kernels around them.
  - Tiles for the layers with many outputs (qkv, 2,560 → 10,240): 2.91 against 2.97 ms, within noise. They keep rows; their input is shared by several layers.

- **Towards the router's kernels** (2026-11-28):
  - The router's product in four splits (128 workgroups instead of 32). Alone the kernel is faster, 0.34 against 0.68 ms in the profile, but the sum of its splits reads 16 MB (0.20 ms), and the unsplit kernel leaves room for the kernels after it: 1,730–1,733 ms a call in four splits, 1,721–1,725 unsplit.
  - Summing the splits inside the selection kernel instead: not built. The same reasoning gives it no more than the unsplit kernel has.
  - Activations by tile for the router: not built. The router shares its input with the experts and the shared expert, which read rows.

- **Towards faster experts** (2026-11-28; nothing kept). A scratch benchmark runs one FFN block's expert chain as the model does, with random weights and the real routing of four layers of the dump: 11.5 ms a layer, of which gate/up 6.7–6.8, down 4.2 and the weighted sum 0.68. The profile's per-layer figures in the model are the same (6.4, 4.2, 0.67).
  - **Time follows bytes.** Per layer the chain moves about 1.9 GB: 1.34 GB of weights (437 experts of 3.07 MB), the gate's fp32 scratch buffer (52 MB written, 52 read), the SwiGLU outputs (26 and 26), the down projection's outputs (105 written, 105 read by the sum) and the sum (21). Each stage's time is its bytes at about 140 to 185 GB/s (gate/up 0.93 GB in 6.7 ms, down 0.67 GB in 4.2, the sum 126 MB in 0.68); the chip reads 241 GB/s at best. The scalar instructions of the loop do not matter, nor does the number of workgroups.
  - Workgroups past the routing's tiles made to read cached data: no change (11.48 against 11.52 ms).
  - The gate's scratch buffer in fp16: gate/up 6.71 → 6.45 ms. It rounds the gate before the SwiGLU, so it was not taken further.
  - The scratch buffer laid out by workgroup, each one's rows contiguous: 7.21 against 6.71, padded between blocks or not. The same bits.
  - Workgroups of 8 or of 2 waves: gate/up 7.13 and 7.08 against 6.71, down 4.28 and 4.33 against 4.16.
  - The tile's row count as one scalar per wave, so that the tests on it are a scalar compare and a branch (they compile to a mask, a select, a compare and a branch): the loop falls from 2,148 to 1,710 instructions and takes the same time.
  - No activation load for the row groups a tile does not have, behind those scalar tests: gate/up 7.19 and down 4.55, slower, as the per-lane version was.
  - **Gate and up in one wave on tiles of at most 64 rows** (which leave half of the accumulator registers free; a class of tiles of their own, about 70% of the tiles and a third of the rows): no scratch buffer for those rows and one staging for both. Gate/up 6.78 → 6.50 ms in the benchmark (6.54 at 48 rows, 6.66 at 32), the same bits for every weight type. In the model: 1,227–1,228 tok/s against 1,225–1,232 without it, the same logits. Not kept. Splitting the tiles into the two classes costs nothing by itself.
  - Two groups of 16 outputs per wave for the down projection on those tiles: 4.23 against 4.14.
  - The down projection's outputs stored with the non-temporal hint: 4.55 against 4.19.
- **Towards the mixer on fewer bytes** (2026-11-28):
  - A norm kernel whose threads take 8 consecutive values of each stream (vector loads, 10 waves a token, a tenth of the memory instructions): 0.75 ms a call alone against 0.82, but 1,696–1,698 ms a prefill call in the model against 1,627–1,631. The update fused into it took 30 ms back; the kernel kept its original layout.
  - The mix written a second time in fp16 by the mix kernel, for the layers that convert it (84 of the 96 conversion kernels go, the same bits): the mix kernel 59 → 71 ms, and 1,648–1,653 ms a call against 1,622–1,623. Writing the copy there costs more than the conversions did.

- **Towards a faster DeltaNet** (2026-11-28; nothing kept). The block takes 157 ms a call, 103 of them the scan, against Gufo's 97 for its one fused kernel.
  - **The scan is bound by its arithmetic.** It is 768 waves that each step through the call's 2,048 tokens, about 250 instructions a token, and together they keep the chip's vector units busy. Per state value and token the exact recurrence needs a product for the key dot, one for the query dot and a multiply and a multiply-add for the update. A benchmark of the scan at the model's sizes (2.72 ms a call; 2.86 in the model): without the query dot 2.03 ms, without the decay multiply 2.61 (both wrong results). The compiler already pairs the update's multiplies two to an instruction and does not pair the dots' multiply-adds.
  - A lane's keys and queries loaded 8 values at a time: 2.74 against 2.72, the same bits. The compiler had merged the scalar loads already.
  - Compiled without the `s_delay_alu` hints (a quarter of the loop's instructions, with the waits): 2.78 against 2.74. The hints are free.
  - Keeping the state divided by the running product of the decays would remove the decay multiply: worth 4% of the scan by the figure above, for a rescaling that depends on the data. Not built.
  - **The output norm and gate in the gate projection's stores** (the tiled kernel forms the block's gated output and the projection's 50 MB are never written; a small kernel gives the 1 / rms): the same logits bit for bit, and 1,663–1,672 ms a call against 1,620–1,627. In the profile the projection with those stores takes 3.12 ms a layer, where the plain projection takes 1.75 and the output kernel 0.63. The tiled kernel has two workgroups per compute unit, and the per-value work at its end (a SiLU, three multiplies, two scattered loads and a store) runs at that low occupancy. The gated residual's mix pays the same price and is still worth it, because it replaces 168 MB of traffic, not 100.

### What limits it, and what is next

Gufo's 2,048-token pass on this machine takes 1,116 ms. Its own breakdown (`docs/internal/models/qwen3.8-flash-next/EXPERIMENTS.md`, 2026-10-24) is in the first column. The others are tinyllm's, from profiles of real code at positions 2k to 4k (`tools/profile_step.py --text --max-context 10240`; kernel time with a sync after each kernel): with the per-wave expert kernels (2,200 ms in all), and with the block kernel (2,060 ms):

| | Gufo, ms | tinyllm, per-wave experts | tinyllm, block experts |
|---|---|---|---|
| routed experts | 388 (its "DRAM floor about 305") | 782 | about 575: down Q5_1 224, up with SwiGLU 148, gate 138, down Q8_0 32, route 29 |
| dense GEMMs | about 350 (F16) + 62 (W8A8) | 621 | 569 (Q8_0, the mix's up projection included) |
| tinygrad's generic kernels | in its rows above | 406 | 437 (residual updates 89, expert combine 61, DeltaNet's conv and norms, router top-k) |
| DeltaNet scan | 97, its whole DeltaNet | 147 | 148, the scan alone |
| attention | 34 (depth 0) | 173 | 171 |
| residual mixer combines | 133 | 70 | 72 (the norm kernel) plus part of the generic row |

The used experts' weights are about 1.34 GB per layer on code (437 experts of 3.07 MB), about 270 ms per pass at 240 GB/s.

`--max-context` must exceed the warm-up's four calls (with `--context 2048 --chunk 2048`, more than 8,192).

`profile_step.py` without `--text` warms up with four calls that advance the position, so its "`--context 2048`" profiles in this section were at positions 8,192 to 10,239. With `--text` it resets after warming up.

Gufo measured the chip's F16 matrix peak at 54.8 TFLOPS. Kernels run power-limited near 1.9 GHz, so their ceiling is about 39 to 48 TFLOPS.

On 16,384 tokens of code a call now takes 1,500 to 1,670 ms, and the host adds almost nothing: 1,263 tok/s (2026-11-28, with the mixer on fewer bytes; 1,234–1,235 with the router's kernels and 1,166–1,173 with activations by tile earlier that day; 1,089 with the DeltaNet kernels the day before; 1,016 before those). 1,500 tok/s needs about 1,370 ms per call.

The profile of 2026-11-28 (real code at positions 2k to 4k) sums to 1,505 ms (1,541 before the mixer's changes, 1,621 before the router's kernels; 1,779 the day before, with the DeltaNet kernels and activations in rows):

| | ms | Kernels |
|---|---|---|
| routed experts | 515 | down Q5_1 180, up with SwiGLU 153, gate 147, down Q8_0 26, the Q5_K layer 7, routing tables 2 |
| dense Q8_0 | 380 | layers with many outputs (qkv, gate, attention query), the output projections and the small layers 287, the mix's up projection 59, the gated residual's down projection 31 |
| DeltaNet | 157 | scan 103, output norm and gate 23, values 18, queries and keys 13 |
| sparse attention | 153 | attention 131, gated output 12, selection and scores 10 |
| tinygrad's generic kernels | 129 | the residual updates at the ends of the blocks 41, expert combine 32, fp16 conversions of the sublayers' inputs 13, the rest under 8 each |
| mixer norm and gates | 104 | with the residual update of the sublayer before 65 (48 calls), without 39 (48 calls) |
| router | 36 | the matrix product, timed together with the shared expert's gate and up, 33; selection 3 |
| other dense kernels | 30 | small F32 layers on tinygrad's kernel 13, BF16 layers 14, a Q8_0 layer on the per-wave loop 3 |

Kernels that do not depend on each other overlap on the GPU, and the profile then puts their time under one of them ("What the profile's kernel times mean", above). The rows are sound as groups; a single kernel's figure can hold a neighbour's time.

The layers with many outputs run at about 40 TFLOPS, the output projections at 39: near what the matrix loop reaches without loads (39–47). What is left in the dense layers is the mix's up projection, whose time is the 84 MB of streams its stores read.

Left in the mixer: 235 ms a call against Gufo's 133 for its combines. The 48 updates at the ends of the blocks cannot move into the next block's norm kernel, since each block is a compiled function that returns the streams. The sublayers' fp32 inputs are still converted to fp16 by a generic kernel, once per sublayer (13 ms).

**The experts against Gufo's, on the same footing** (2026-11-28). Gufo's 388 ms is for its benchmark prompt, on which 66% of the experts of a layer are active and a 2,048-token pass has 408 tiles a layer (its `EXPERIMENTS.md`). On code 85% are active (437 of 512) and a pass has 503 tiles. The kernels' time follows the weights they read ("Towards faster experts", above), so Gufo's kernels would take about 480 to 500 ms on this routing, against 515 here. What separates this pass from Gufo's is then mostly elsewhere: the mixer, the dense layers and the generic kernels.

**Bytes moved per pass**, by the same accounting: the experts' weights 64 GB; the mixer about 42 GB before its changes (per sublayer, the 84 MB of residual streams read by the norm kernel, by the mix and by the update, and written by the update, and the normalised streams written and read once: 440 MB, 96 times) and about 36 GB since.

The notes below are from the 2,060 ms profile, before fp16 expert outputs and the key-split attention, except where dated:
- **Experts, about 575 ms** against Gufo's 388. Weight traffic does not yet overlap the matrix work: 2 ms per layer of down's 5.1. Down's 640 inputs give a tile only 20 steps, and its 40 workgroups each a short life. Decoding is 1.6 ms of gate/up's 6.6 per layer. fp16 outputs since saved about 2 ms per layer of down's stores and the combine's reads. Next idea: more outputs per down workgroup.
- **Dense Q8_0, 569 ms** (427 since 2026-11-28: what held the slow layers back was how their activations lay in memory, see "Activations by tile") at 29–36 TFLOPS per layer. With constant fragments and no loads the loop reaches 39–47, so loads and dequantisation are not overlapped with the matrix work. The block kernel's tools apply here: weights as the A operand decoded once, block-sized loads a block ahead, barriers fencing local memory only.
- **Generic kernels, about 437 ms** (260 since the DeltaNet kernels): the residual updates (89), the expert combine (61, now over fp16 outputs), DeltaNet's conv window and norms (since in kernels of their own), and the router's top-k. Fusing the residual update into the next norm kernel did not pay (see "Tried, not kept"). Next: a census of these kernels with their sources, to fuse the largest into custom kernels.
- **DeltaNet, 155 ms** (2026-11-27; 295 before its own kernels: tinygrad's scan 148 and about as much in generic kernels around it). The scan is 101 ms with a state row on four lanes. Gufo's whole DeltaNet takes 97 ms, its fused kernel 1.05 µs per row and layer, about 76 ms here. Per token and wave of eight rows the scan now issues about 170 vector operations, 64 of them the state update (a multiply by the decay and a multiply-add per value). Keeping the state divided by the running product of the decays would halve the update, but a decay near zero makes that quotient overflow, so it would need a rescaling step that depends on the data. Not built. Gufo removed a chunked scan as lossy (it flipped a greedy decision on a tool prompt).
- **Sparse attention, 171 ms** at positions 2k to 4k before the key-split change, which took about 60 ms off the late calls. Gufo spends 34 ms at depth 0.

## 15. F4, speculative decoding (2026-11-26)

With the MTP block drafting 4 tokens a cycle, `UD-Q4_K_XL` decodes code at 52–55 tok/s and prose at 34–35, against 26–28 plain; six mixed prompts run at 43.7 tok/s against 27.6. The model's DFlash2 drafter also runs, and is slower than the MTP block on this machine. The verify computes what one-token decoding computes up to rounding, but not bit for bit, so a greedy output can leave plain decoding's where two tokens are nearly tied.

### What was built

- **The block.** Flash-Next's MTP block ships in a GGUF of its own (`MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, 2.8 GB, 32 tensors `blk.48.*`). `tinyllm.tg.mtp.load_streams` loads it next to the main model. It is one sparse-attention layer of the main architecture with its own experts, caches and mixers (llama.cpp b12675, `src/models/qwen4exp.cpp`, `graph_mtp`), fed per residual stream by `eh_proj(concat(enorm(embed(token)), hnorm(h)))`, where `h` holds the main model's four streams before its final mixer. Its streams are the next draft's `h`, and its own mixer (`hc_head`) feeds the main model's output head.
- **The cycle** (`UpstreamSession.speculate`), two programs with a host step between them:
  1. Draft. The MTP block runs over the previous verify's K + 1 rows, which writes its attention cache for the accepted ones, and the last accepted row gives the first draft. K − 1 more one-row steps chain the others. Each draft is the largest logit of a Q4_0 copy of the output head (of its first 98,304 rows since 2026-11-29: "The verify's experts in output order", section 15).
  2. The host copies the n-gram rows of the last token and the drafts: a position's rows hash the tokens before it, so they are not known until the drafts are.
  3. Verify. The main model runs the K + 1 rows on decoding's kernels and samples each. The drafts are accepted while they equal the sampled tokens.
- **Rolling back.** The DeltaNet blocks keep the state after each row (`SpecDeltaNetBlock`, as on the 27B), and the n-gram layer keeps its convolution's inputs (`SpecPLELayer`). When a draft is rejected, a restore program puts back the state after the last accepted row. The sparse attention and its indexer are indexed by position and need nothing.
- **Prefill** also runs the MTP block over every row, so its attention cache covers the prompt, in all three prefill programs.
- **Server.** `tinyllm serve` finds an `mtp-*.gguf` of the model's architecture next to the model, in the directory above, or in an `MTP` directory of either (`--mtp` names one), and then drafts 4 tokens a cycle.
- **DFlash2.** `--draft-model` takes the model's DFlash2 drafter instead (below). The 27B's drafter code loads it as it is. The session hands it the mean of the four streams at its target layers and splits the cycle in two programs like the MTP's.

Teacher-forced on 128 positions of code, the block's first draft is the main model's own next token at 93.0% of them.

### Speed

Through the runner (`tools/spec_check.py --chunk 2048 --ctx 16384 --tokens 256`, greedy, thinking on for the train prompt only). Each cell is tok/s, with the tokens produced per cycle in brackets; K is the drafts per cycle:

| Prompt | Plain | MTP, K = 3 | MTP, K = 4 | MTP, K = 5 | DFlash2, K = 4 | DFlash2, K = 7 |
|---|---|---|---|---|---|---|
| Python: an ISO 8601 parser with tests | 28.0 | 54.3 (3.64) | 55.4 (4.40) | 60.0 (5.20) | 56.3 (4.18) | 54.8 (5.31) |
| Rust: 0-1 BFS with a test module | 27.9 | 52.8 (3.59) | 52.4 (4.25) | 51.6 (4.64) | 49.0 (3.75) | 46.3 (4.55) |
| TCP against UDP, a table | 27.7 | 46.4 (3.27) | 45.0 (3.70) | 42.5 (3.92) | 44.9 (3.45) | 38.6 (3.81) |
| A train's travel time, thinking on | 28.0 | 48.3 (3.36) | 50.4 (3.98) | 46.9 (4.11) | 37.0 (2.68) | 33.6 (3.15) |
| How a refrigerator works | 26.3 | 35.9 (2.55) | 34.6 (2.87) | 31.2 (2.90) | 33.3 (2.55) | 25.9 (2.52) |
| A short story | 27.5 | 32.7 (2.30) | 34.3 (2.80) | 30.3 (2.80) | 29.9 (2.28) | 24.8 (2.43) |
| All, 1,530 tokens | 27.6 | 43.5 | 43.7 | 41.1 | 39.7 | 34.4 |

- **Plain** is from the K = 4 run, where the n-gram rows were in the page cache. The first run, with rows read from disk, gave 24.9–27.3.
- **K = 4 is the default** for this model: the fastest overall, within 8% of the best on every prompt, and above plain decoding on prose. Code would take 5 (Python 60.0), prose 2 or 3.
- **Runs differ in their text.** A greedy output leaves plain decoding's at a near tie (below), at another token in each run, so the columns do not decode the same 256 tokens.
- **Others:** Gufo reports about 50–55 tok/s with MTP on the same model, and Strata 52.6.

With sampling (temperature 1, top-k 20, top-p 0.95, the same uniform numbers in both runs), K = 4:

| Prompt | Plain | MTP, K = 4 |
|---|---|---|
| Python | 26.2 | 44.5 (3.64) |
| Rust | 26.7 | 49.4 (3.98) |
| TCP against UDP, a table | 27.3 | 41.5 (3.40) |
| A train's travel time, thinking on | 27.2 | 46.2 (3.75) |
| How a refrigerator works | 25.3 | 35.1 (2.90) |
| A short story | 24.7 | 26.4 (2.16) |

The drafts are the block's most likely tokens, so a sampled token that is not the most likely one ends the cycle. Code keeps most of the gain. A sampled story is the weakest case and stays just above plain decoding.

The cycles by accepted drafts show why longer blocks stop paying. With K = 5, 35 of 49 cycles on the Python prompt accepted all five drafts, but only 12 of 88 on the refrigerator prompt, where 26 accepted none.

One cycle at K = 3 (4 rows) takes 68–72 ms:

| Part | ms |
|---|---|
| Draft program: the MTP over 4 rows, 2 chained steps, 3 head reads | 8.6 |
| N-gram rows of 4 positions | 0.2 when cached, 2–4 with about 40% read from disk |
| Verify program | 59 |
| Restore, on the third of cycles that reject a draft | 1.3 |

The verify reads the dense weights once, about 3.5 GB, and each row's experts, about 1.2 GB a row. A plain step takes 36–38 ms. So a row past the first costs about 7.5 ms in the verify and 2.9 ms in the draft, 9.8 ms measured between K = 3 and K = 5, and pays for itself when it is accepted about half the time.

### The server

`tinyllm serve` on `UD-Q4_K_XL` with a 32,768 context, the MTP block found next to the model, 4 drafts, and the programs for partial prefill calls (below):
- **Start.** The first start took 1,090 s, 1,048 s of it compiling and tuning the new programs: the MTP block in prefill, the draft, verify and restore programs, and three more prefill programs. Later starts read them from tinygrad's cache.
- **`tools/openai_sdk_check.py`.** Streaming, reasoning on and off, stop sequences, seeds, the tool-call round trip and two clients at once pass. Its speed request, a sampled story, decodes at 27–28 tok/s, plain decoding's speed (the sampled table above). Prefill of its 6,412-token prompt runs at 968 tok/s.
- **`tools/agent_bench.py`** (8 steps over Python and Rust files, greedy, thinking on, replies of up to 400 tokens):

  | Step | Prompt tokens | Reused | Run | First token, s | Decode, tok/s |
  |---|---|---|---|---|---|
  | 0 | 4,402 | 0 | 4,402 | 4.88 | 58.9 |
  | 1 | 7,220 | 4,352 | 2,868 | 3.72 | 40.6 |
  | 2 | 10,056 | 7,168 | 2,888 | 3.83 | 43.7 |
  | 3 | 11,563 | 9,984 | 1,579 | 2.44 | 42.6 |
  | 4 | 12,853 | 11,520 | 1,333 | 2.28 | 42.1 |
  | 5 | 14,369 | 12,800 | 1,569 | 2.45 | 41.3 |
  | 6 | 17,189 | 14,336 | 2,853 | 3.88 | 40.3 |
  | 7 | 18,488 | 17,152 | 1,336 | 2.35 | 36.0 |

  Decode was 25–27 tok/s in this benchmark before (section 13). A step that adds 1,300 to 1,600 tokens waits 2.3 to 2.5 s for its first token, 585 to 650 tok/s. Before the partial programs the same sizes took 2.4 to 2.5 s (550 to 620 tok/s), and the 2,868-token step 4.08 s instead of 3.72. Such a step is one call of up to 1,536 tokens to the last multiple of 256, where the checkpoint is taken, and a short call for the rest, which costs about 0.33 s whatever its length.

### DFlash2

A DFlash2 drafter for this model was published on 2026-10-19 (`incoai/Qwen3.8-Flash-Next-DFlash2`, GGUF files in `incoai/Qwen3.8-Flash-Next-DFlash2-GGUF`; `Q4_K_M` is 362 MB). It has 5 layers of width 2,560 and drafts blocks of 8. It was trained on the mean of the four residual streams at the outputs of layers 5, 15, 25, 35 and 45, which the GGUF names as the inputs of layers 6, 16, 26, 36 and 46, the 27B drafter's convention. llama.cpp cannot drive it yet for lack of that mean.

Its publisher measured it at 1.72–1.80 times plain decoding on code against the MTP block's 1.40–1.45 (SGLang, one GB300, 3 drafts a step). On this machine the MTP block is faster at every setting tried (the table above):
- **A long block costs too much here.** An 8-row verify takes about 97 ms, since every row reads its own experts. With 7 drafts prose falls below plain decoding.
- **At 4 drafts** it accepts about as many as the MTP block on Python (4.18 against 4.40 tokens a cycle) and fewer elsewhere.

On the 27B the opposite holds (research findings, section 5.8): a verify row there costs almost nothing next to the dense weights, so seven drafts pay.

### The n-gram rows

The first runs took 190–255 ms a cycle. 161–179 ms of that was the copy of 64 n-gram rows, 2.7 ms a row. The copy went through a mapping of the table (section 14), where a row that is not in the page cache is read by a page fault, one after the other. Plain decoding paid the same: 81.5 ms a token on new text instead of 36. Memory was not short (33 GiB free).

Calls of fewer than 64 positions now read their rows as section 11 describes: a non-blocking pass, then the thread pool for the rows that are not cached. On new text (sampled at temperature 1, about 40% of rows read from disk) that takes 2–4 ms a cycle, against 20.7 ms through the mapping in the same process. A standalone loop over rows that are in no cache gives 0.7 ms for 64 rows through the pool and 9–14 ms through the mapping. The mapping stays for prefill calls, whose rows a thread writes ahead.

This probably explains the 15 tok/s at the start of a chat in the Jan session of 2026-11-26: a decode step's kernels take 38 ms at positions 1,504 and 5,004 alike.

### Correctness

**Each row against a one-token step** (`tools/verify_rows_check.py`, after a 2,300-token prompt):

| Piece, first row of 4 against 1 row | Difference |
|---|---|
| Every linear and expert layer, the feed-forward | none |
| The DeltaNet sublayer, from the same state | none |
| The mixers | 1e-7 |
| The sparse attention sublayer | 2e-7 |

Through the model those differences do not stay small. The streams agree to 9e-7 after block 3, differ by 7e-4 after block 4 and by 1–3% after the last block. Decoding's kernels round activations to 8 bits, and one value that rounds the other way moves a block's output by about that much. At the logits the first row differs by 0.26 and later rows by up to 1.7. Plain decoding itself agrees with llama.cpp on 107 of 112 top tokens (section 14).

**The rollback.** After `restore_from(j)` every state is the one-token run's after row j up to that rounding, where the next row's lies 75–120% away:
- the DeltaNet states within 1–13% on `UD-Q4_K_XL`, and within 4–8% of the distance to the next row on `UD-IQ4_XS`;
- the n-gram layer's convolution state to 1e-7, except row 2 on `UD-IQ4_XS` at 1e-3, where a rounding had already flipped in the block before the layer.

**Greedy output against plain decoding.** On a 240-token continuation of code, fed the same tokens, the plain step picks another token at 5 positions, with top-2 margins of 0.06 to 0.35. On the chat prompts above, three of six outputs at K = 3 are identical through 256 tokens; at K = 4 all six leave plain decoding's between tokens 24 and 93, at margins of 0.04 to 0.27.

F4's "output identical to plain decoding" is not met. It needs the mixers and the sparse attention to round the same for one row and for several: a mixer kernel that serves any row count, and decoding's attention splits for each verify row.

### Copied blocks (2026-11-27)

An agent's reply often repeats text that is already in the conversation: a file with one change, a quoted function, a tool's output. A copied block proposes that text as drafts. On a reply that repeats a 120-line Python file with a class renamed, `UD-Q4_K_XL` decodes at 112 tok/s, against 62 with MTP drafts alone and 28 plain. Ordinary code and prose are unchanged.

- **The search.** Each cycle, on the host: the latest earlier occurrence of the text's last 16 tokens that has 15 tokens after it (numpy over the session's copy of the token ids; among several occurrences the one that matches furthest back, up to 64 tokens). The 15 tokens that followed are the block.
- **The confirmation.** The MTP draft program runs as in every cycle. The block is taken only if the MTP block's 4 drafts are the block's first 4 tokens. Otherwise the cycle verifies the MTP drafts as usual.
- **The verify** (`_verify_copy`) runs 16 rows, the last token and the 15 copied ones:
  - Dense layers take the matrix-core kernels at 16 rows and read their weights once.
  - Expert layers take the grouped kernels, one read per distinct expert (`moe_mm.MIN_TOKENS` is now 16).
  - Rows are sampled and counted as in any verify, and the rollback is the same: snapshots and restore programs for 15 rows.
  - The program also runs the MTP block over its rows with the tokens the main model chose, so the block's cache stays complete, and leaves the last accepted row's streams for the next draft, as a prefill does.
- **Runs.** After a block whose 15 drafts were all accepted, the next block is verified without the confirming draft. After a block of which fewer than half were accepted, no block is tried for 8 cycles.
- **Server.** On by default for this model with its MTP block (`--copy 15`; `--copy 0` turns it off). The request log shows the tokens that came from copied blocks.

Through the runner, greedy, K = 4 with blocks of 15 (`tools/spec_check.py --copy 15 --repeat`):

| Prompt | Plain | MTP drafts | MTP drafts and copied blocks |
|---|---|---|---|
| The file again with a class renamed, 255 tokens | 27.8 | 62.2 | 112.2 (15 blocks, 225 of 225 drafts accepted) |
| Python | 28.0 | 57.5 | 57.4 |
| Rust | 28.0 | 55.6 | 55.6 |
| TCP against UDP, a table | 28.0 | 47.8 | 47.9 |
| A train's travel time, thinking on | 28.0 | 52.2 | 50.2 (1 block, 5 of 15) |
| How a refrigerator works | 28.0 | 37.1 | 37.1 |
| A short story | 28.0 | 36.4 | 36.4 |
| All seven, 1,785 tokens | 28.0 | | 50.2 |

The MTP column is from the run without copied blocks, whose reasoning on the train prompt took another path. With a match of 8 tokens instead of 16 the Python prompt tried two blocks on a repeated test pattern that then took other arguments (4 of 30 drafts accepted, 56.6 tok/s).

In the agent benchmark through the server (the table under "The server", same steps) the replies are mostly reasoning, and 7 to 68 of a reply's 200 to 400 tokens came from copied blocks. Decode per step went from 36.0–43.7 to 37.3–46.0 tok/s (steps 1 to 7). The first start with the block's verify and its restore programs took 1,495 s; later starts read them from the cache.

A copied block's cycle takes 124 ms for 16 tokens (135 with the confirming draft). Its kernel time, with a sync after each kernel:

| Part | ms |
|---|---|
| Expert layers, grouped | 63 |
| Dense layers, 16 rows on the matrix cores | 34 |
| DeltaNet, a row at a time with snapshots | 14 |
| The confirming draft | 12 |
| Attention, mixers, sampling, the MTP block over the rows | 17 |

On the file-repeating reply the output is identical to plain decoding's over 600 tokens, with and without copied blocks. The block's rows run on the matrix-core kernels, with half-precision activations where decoding's are 8-bit, so in general they differ from one-token steps as prefill rows do.

### What is next

- **Longer copied blocks.** Gufo checks up to 64 copied tokens in one pass. Here 32 rows would spread the dense layers' 34 ms over twice the tokens; a second program would run them once a run is going.
- **One read of an expert per verify.** Rows of one verify often pick the same experts (in a 2,048-token prefill call about 40 of a layer's 512 experts take over a third of the rows, section 14), and each row reads its own copy today. Done 2026-11-29: "The verify's experts in output order", below.
- **Draft count by request.** Code would take 5 drafts and prose 2 or 3. That needs a pair of programs per count. Done another way 2026-11-29: a chain continues from 4 to 7 drafts when all 4 are sure, and verifying fewer than 4 was measured not to pay ("Longer chains when the drafts are sure", below).
- **Identical output.** See "Correctness".

### Partial prefill calls

A call shorter than 2,048 tokens used to go through the program for up to 2,048 tokens, whose kernels compute the padded length (calls of up to 256 had their own program). A profile of one session (kernel time with a sync after each kernel) showed about 800 ms of such a call that did not depend on its length: the DeltaNet scan (137 ms either way), the mixers' projection kernels, tinygrad's generic kernels at 2,048 rows, and the experts, whose 128-row tiles are mostly empty when 454 tokens spread over 400 experts.

The session then got programs for calls of up to 256, 512, 1,024 and 1,536 tokens (`PARTIAL_SIZES`), and a call goes to the smallest that takes it. The two largest have since given way to fixed-length programs ("First-token time of an agent step"):

| Call | Before | With the programs |
|---|---|---|
| 2,048 tokens, the full-pass program | about 2,000 ms, 1,016 tok/s | the same |
| 916 tokens at position 2,600 | 1,557 ms, 590 tok/s | 1,239 ms, 740 tok/s (the 1,024 program) |
| 454 tokens from position 0 | 1,136 ms, 400 tok/s | 705 ms, 640 tok/s (the 512 program) |
| 59 tokens at position 1,505 | 325 ms, 180 tok/s | the same (the 256 program) |

Of the 454-token call's 705 ms the experts take 253: the tiles are still 128 rows wide. Narrower tiles for the smaller programs are the next step there.

### First-token time of an agent step (2026-11-27)

A step of the agent benchmark that adds 1,300 to 1,600 tokens waited 2.3 to 2.5 s for its first token. It now waits 1.9 to 2.2 s.

Where the 2,531 ms of a step with 1,587 new tokens went (the runner alone, a wait after each call; `reused 9,984`):

| Part | Before, ms | Now, ms |
|---|---|---|
| N-gram rows of the first call, read before it starts | 166 | not timed apart |
| Main call, 1,536 tokens to the last multiple of 256 | 1,971 | 1,735 |
| Tail call, 51 tokens, after the checkpoint | 369 | 372 |
| Plan and two copies of the state | 20 | 20 |

- **Fixed-length programs.** The main call ran through the program for up to 1,536 tokens, whose token count is symbolic. tinygrad cannot split or tune a generic kernel along a symbolic axis, so those kernels cost about twice as much per token as in the fixed 2,048-token program, and 1,536 tokens cost as much as 2,048. A stretch between two checkpoint positions is a multiple of 256 tokens, so calls of 768, 1,024, 1,280, 1,536 and 1,792 tokens now have fixed-length programs (`STATIC_SIZES`): 1,536 tokens 1,971 to 1,735 ms, 1,280 tokens 1,795 to 1,459 ms, 768 tokens 1,267 to 1,071 ms.
- **N-gram rows.** A step's new text is rarely in the page cache. Its rows are gathered through the mapping by 64 threads instead of 16 (`GATHER_THREADS`), and the read-ahead for the next call now fetches exactly that call's rows (it assumed another split for a prompt's last stretch and read them twice).

Through the server, `tools/agent_bench.py` (the conversation differs from run to run, so steps are matched by size):

| Step adds | First token before, s | Now, s |
|---|---|---|
| about 1,310 tokens | 2.28 | 1.94–1.96 |
| about 1,550–1,570 tokens | 2.44–2.53 | 2.16–2.20 |
| about 2,870 tokens | 3.72 | 3.56–3.66 |
| 4,402 tokens, nothing reused | 4.88–5.13 | 5.01 |

**What a call costs.** With the fixed-length programs a call takes about 430 ms plus 0.81 ms a token: 1,071 ms for 768, 1,459 for 1,280, 1,735 for 1,536, 2,083 for 2,048. The 430 ms are mostly the experts: a call of a few hundred tokens already touches most of the experts that code uses, about 1.3 GB a layer. The tail call pays them a second time, 0.37 to 0.49 s whatever its length. Taking them away needs a single call per step: a fixed-length call padded past the prompt's end, with the state after its last real row kept and the checkpoint taken inside the call. That was the next step for this number, worth about 0.2 to 0.3 s, and was done the same day (below).

**Start-up.** Every prefill program is traced twice by tinygrad at each start, 100 to 140 s a program even with the kernels cached. A start with ten prefill programs took 1,661 s, two of them new. The programs for up to 1,024 and 1,536 tokens were then dropped (about 280 s), since the fixed-length ones cover the calls that used them. `tinyllm serve` logs the seconds by program. `TINYLLM_STATIC_SIZES=0` starts without the fixed-length programs, about 8 minutes sooner. Since the same day the programs are kept between starts, and only the first start after a change pays this (section 16).

### One call for a prompt's last stretch (2026-11-27)

The stretch that ends a prompt ran as two calls: one to the checkpoint's position, the last multiple of 256, and a short one after it. The short call cost 0.37 to 0.49 s whatever its length, because a call of a few dozen tokens already reads most of the experts. It is now one call, and a step waits 0.12 to 0.28 s less for its first token: 1,382 new tokens 1.98 to 1.77 s, 1,587 tokens 2.15 to 2.01 s.

**How.** Where the model drafts with its MTP block, the fixed-length programs take a count of real rows (`_prefill_padded`). A last stretch of more than 256 tokens runs through the program of the next multiple of 256, and the rows past the prompt's end are padding:

- **Padding rows change no state.** In the DeltaNet blocks they are exact no-ops for the recurrent state (beta 0, decay 1), as tinygrad makes the padding of a symbolic chunk. The convolution states of those blocks and of the n-gram layer are taken from the window at the last real row. The logits and the hidden kept for the first draft are that row's.
- **What they write is never read.** Their attention keys, values and indexer keys lie past the prompt's end, are masked out and are overwritten as tokens arrive, like a rejected draft's. The runner records those positions as belonging to no sequence, so no later request reuses them. They read zeroed n-gram rows, so nothing they compute is infinite.
- **The checkpoint is taken inside the call,** 256 rows before its end, where the real rows of the last block begin at the latest. The DeltaNet scan runs as two kernels, rows before that point and rows after, and the first writes the state into a buffer of its own that the second reads (`gated_delta_rows`): the state at that row costs 3 MB a block and one more launch. The convolution states there are a fixed slice of the window. A copy program moves the kept state into the checkpoint's slot after the call.

A new 512-token program serves stretches of 257 to 512 tokens. A last stretch of at most 256 tokens runs as before, as do sessions without an MTP block and the 27B.

**Speed.** The runner alone, a wait after each call, steps resuming from the previous step's checkpoint (ms to the first token):

| Tokens run | Calls before | ms | Call now | ms | Saved |
|---|---|---|---|---|---|
| 558 | 512 + 46 | 1,180 | 558 padded to 768 | 1,051–1,056 | 124–129 |
| 747 | 512 + 235 | 1,358 | 747 padded to 768 | 1,083–1,085 | 273–275 |
| 1,382 | 1,280 + 102 | 1,980 | 1,382 padded to 1,536 | 1,772–1,775 | 205–208 |
| 1,587 | 1,536 + 51 | 2,153 | 1,587 padded to 1,792 | 2,006 | 147 |
| 2,973 | 2,048 + 768 + 157 | 3,694 | 2,048, then 925 padded to 1,024 | 3,410 | 284 |
| 9,990, nothing reused | four of 2,048, then 1,792 + 6 | 10,422 | four of 2,048, then 1,798 padded to 2,048 | 10,246–10,250 | 172–176 |

- A padded call costs what a plain call of its length costs: 1,587 tokens padded to 1,792 took 1,981 ms, a plain 1,792-token call 1,973 ms. The copy of the kept state takes 5.4 ms, as the copy it replaces did.
- The saving is the short call's 0.27 to 0.52 s less about 0.8 to 0.9 ms for each padding row, so it is smallest where the stretch just passes a program's length (1,587: 205 padding rows) and largest just under one (747: 21 rows).

Through the server, `tools/agent_bench.py`:

| Step runs | First token now, s | Earlier runs, s |
|---|---|---|
| 1,514 to 1,533 tokens (padded to 1,536) | 1.89–1.91 | no step of this size |
| 1,542 and 1,543 tokens (padded to 1,792) | 2.11–2.12 | 2.16–2.20 (1,550 to 1,570 tokens) |
| 2,868 tokens | 3.40 | 3.53–3.66 |
| 3,098 tokens | 3.70 | 3.85 (3,091 tokens) |
| 4,402 tokens, nothing reused | 4.88 | 4.88–5.13 |

The benchmark's conversation differs from run to run, so steps are matched by size where an earlier run had one. A step of about 1,310 tokens took 1.94 to 1.96 s before. Decode in this run: 34 to 56 tok/s by step.

**Correctness.** A padded call cannot give the same bits as the calls it replaces: programs of other lengths round differently, as any two ways of cutting a prompt into calls do.

- `tools/padded_call_check.py` runs the same tokens both ways. The state a padded call ends in, and the state it keeps inside, lie within 10% of one row's change from the state plain calls reach there (2 to 10% by kind of state); two ways of cutting the plain calls lie 4 to 7% apart, and a state one row off would lie 100% away. The logits pick the same token; 13 greedy tokens after the call are the same.
- `tools/checkpoint_check.py --mtp find` runs the runner's four requests. Resuming from the state kept inside a call gives the same bits whatever was decoded in between. Against calls that end at the checkpoint the logits differ by up to 1.6 and the top token is the same. On that prompt two plain ways of cutting the calls differ by 1.25, and their greedy outputs part after the same three tokens as the padded call's.
- Checkpoints taken while decoding, and a request that returns after another one ran in between, stay bit for bit.

While checking this the runner's record of overwritten positions became exact: it assumed a verify's rejected rows after every stretch, also where nothing had been decoded, which made a request that returned after a short one run four positions again through other calls.

### The verify's experts in output order (2026-11-29)

**Why.** In the user's agent sessions (the pi coding agent, 2026-11-28 and 29) Gufo decoded 49.0 tok/s over its 14 replies, tinyllm 39.6 over its 43. Both figures weigh each reply by its tokens (all tokens over all decode time, from each request's own decode rate), so one long reply dominates: Gufo's 5,302-token reply, half its tokens, ran 43.1 tok/s. Per request Gufo's median was 55.2 tok/s (four of 14 below 52). One-token decoding is level: Gufo publishes 28.3 tok/s (35.3 ms a step), and tinyllm's step takes 36 to 38 ms. Gufo's notes put its sampled MTP round at about 47 ms: verify 43 ms for 3.2 rows, drafting 3.7 ms. Its dense Q8_0 layers take about 18 ms a pass at any width, and each further row adds about 4 ms of experts.

**The cycle, measured.** One 4-draft cycle at position 16,000 of real code (`tools/profile_step.py --kind speculate4 --context 16000 --text`, DEBUG=2, kernel times summed) takes 78.9 ms: drafting 14.1 ms (6.5 of it the Q4_0 draft head over 248,320 rows) and the verify 64.8 ms. Of the verify, the dense Q8_0 layers take 24.3 ms and the experts 24.4 (`moe_q4_k` 13.8, `moe_q5_1` 9.2, `moe_q8_0` 1.1, `moe_q5_k` 0.3).

**How often a verify's rows share an expert.** Every layer's choices were captured over 4,096 tokens of code and 4,096 of prose. In windows of 5 consecutive tokens, the shape of a 4-draft verify, a layer's 50 choices name 64% distinct experts, on code and prose alike; 36% repeat one. At 2 rows 17% repeat, at 8 rows 44%, at 16 rows 57%.

**A first design, not kept.** The first pair of each expert computed the dot products of every row that chose it, so its weights were loaded once and multiplied by up to five activation rows; the other pairs' waves did nothing. It was slower: Q4_K gate/up at 5 rows 0.192 → 0.336 ms, Q5_1 down 0.267 → 0.711. Each such wave formed all five rows' dot products whether they chose its expert or not, about three times the arithmetic, while the per-pair kernel already read at about 240 GB/s. The float types (Q5_1, Q5_0, Q2_0, IQ4_XS) also lost the per-pair kernels' bits: HIP compiles with `-ffp-contract=fast`, and the compiler fused the multiplies and adds of a kernel holding several rows' sums differently.

**What was built** (`tinyllm.tg.kernels.moe_rows`). Calls of 2 to 15 rows with a fixed count, the verify and the MTP block's rows, run the per-pair kernels themselves (tinygrad's `_moe_decode_kernel` and `moe_small`'s arithmetic) with their grid in another order: output block first, then pair. All the pairs' workgroups for the same output rows run together, so the pairs that chose the same expert read the same weight rows at about the same time and the cache serves the later reads. Every wave computes what it computes in the per-pair kernel with the same code: the outputs were the same bit for bit, for every type (`tools/moe_rows_check.py`: ten types, both layer shapes, 2 to 15 rows), until a wave also summed its row's chunks itself (2026-11-30, `CHUNKS_IN_WAVE`, "Against Gufo on the same requests"), which rounds differently. One row (decoding) keeps the per-pair order, 16 rows or more `moe_mm`. `moe_rows.ENABLED = False` turns it off without changing the program key.

**Why the gain is smaller than the shared share** (inferred from the bandwidth below, not measured with counters). The per-pair order already found most repeats in the 32 MB cache: a repeated expert comes back one token's ten experts (about 9 MB) later. On 512 experts with the cache cold (six copies of a layer run in turn), the per-pair Q4_K gate/up reads at an effective 259 GB/s, above what memory delivers. Output order then takes Q4_K gate/up 0.178 → 0.172 ms, Q5_1 down 0.253 → 0.216 and Q8_0 about 10% off. In the model, where other layers' reads compete for the cache, it does better.

**Result.**
- Profile of the same cycle: the verify's experts 24.4 → 20.0 ms (`moe_rows_q4_k` 11.6, `moe_rows_q5_1` 7.3), the cycle 78.9 → 74.9 ms.
- Decode through the runner (`tools/spec_check.py -k 4 --spec-only --chunk 2048 --ctx 16384`, greedy, `JITBEAM=2`, six prompts of 256 tokens, one run per setting): **44.5 → 48.9 tok/s**, the same tokens per cycle. The wall clock gains more (9.9%) than the profile's kernel sum (5%); why is not established. Python 57.4 → 62.2, Rust 53.2 → 59.0, the refrigerator explanation 34.4 → 37.9, the story 34.2 → 37.8.

**The draft head's first 98,304 rows** (`TINYLLM_DRAFT_HEAD=q4:98304`, as Gufo drafts): 48.9 → **51.4 tok/s** on the same six prompts, tokens per cycle unchanged but for the refrigerator prompt (2.74 → 2.68). The user chose it as Flash-Next's default (2026-11-29; `ARCH_DRAFT_HEAD` in `tinyllm.tg.upstream`, the server's start line says "from the head's first 98,304 tokens"). The cost: research findings section 5.7 found only 44 to 48% of the tokens of Chinese, Japanese and Russian text below that id (82% of French), whose drafts then mostly miss; `TINYLLM_DRAFT_HEAD=q4` drafts from the whole head for such text. The 27B keeps the whole head.

- Drafts per cycle after it: K = 3 47.5 tok/s, K = 4 48.9, K = 5 43.9; 4 stays the default.
- The server at its default 262,144 context, two sampled coding requests of about 320 tokens: cycles of 73.6 and 76.4 ms, 82% and 79% of the drafts accepted (Gufo's log in the user's session: rounds of 63 to 70 ms).

**The server's request line** now gives a request's draft-and-verify cycles, the decode time per cycle and the drafts accepted (`cycles 95 of 76.1 ms, accepted 232 of 380`), as Gufo's log does, so that an agent session separates a cycle's cost from what it yields.

### Longer chains when the drafts are sure (2026-11-29)

**Why.** In the user's second pi session (2026-11-29, the same 8,088-token first prompt on both servers) tinyllm decoded 49.1 tok/s and Gufo 55.1 (tokens over decode time; Gufo's per-request median 57.9). Tokens per round were nearly level (3.77 against 3.89) and the rounds cost 76.8 against 70.6 ms; Gufo drafted 3.66 a round on average, adaptively up to 7, tinyllm always 4. Gufo's notes (EXPERIMENTS.md, "Confidence-gated MTP chains", October 29) end a chain after its first draft below a draft-head probability of 0.85 (0.95 sampled), +11% at one user. pi sets no temperature, so its requests sample at the model file's defaults: temperature 1, top-k 20, top-p 0.95.

**The draft program now returns each draft's probability** under the draft head, at the request's temperature (1 when greedy): the largest logit against the log-sum-exp of the head's rows. On Qwen3.8-Flash-Next's default head that is over the first 98,304 rows only, so for text whose tokens lie above them it overstates the confidence. A chain's drafts by probability, all 4 verified (14 runs of 384 tokens, code and prose, greedy and sampled):

| Draft probability | Accepted, greedy | Accepted, sampled |
|---|---|---|
| below 0.2 | 4% | 5% |
| 0.4–0.6 | 42% | 38% |
| 0.7–0.8 | 58% | 61% |
| 0.9–0.95 | 77% | 77% |
| 0.99 and above (half of all drafts) | 99% | 99% |

**Verifying fewer drafts does not pay here (built, measured, removed).** Verify programs for 1, 2 and 3 drafts beside the 4-draft one, and a host gate that verified the drafts up to the first below a threshold:
- A cycle costs 50.0, 55.1, 61.1 and 67.1 ms verifying 1 to 4 drafts (4 always drafted, short context; 53.8 to 72.0 at 16k): about 5 to 6.6 ms a verify row. An accepted token is worth about 18 to 20 ms, so dropping a draft only pays where it is accepted less than about 30% of the time, which is the bins below 0.4: about 5% of the drafts.
- End to end, alternated in one process at the server's context: no gate 51.8 tok/s greedy and 49.9 sampled, a 0.6/0.7 gate 49.9 and 48.8, Gufo's 0.85/0.95 48.2 and 48.1; `spec_check` 49.1 against 47.2. A simulation from the calibration had predicted +2 to 3%: its cycle costs, measured with a forced count in an earlier and cooler run, sat 3 to 5 ms under the real 4-draft cycles, which flatters any policy that adds cycles.
- The difference from Gufo: by a fit of its 11 requests in the session above (inferred), a further draft costs it about 12 ms a round, and its gate also stops drafting. tinyllm's verify row costs about 6 ms and the drafts are already computed when the gate decides. The three shorter verifies also added 265 s to a cold start.

**Drafting more when the drafts are sure does.** On code, 30 to 40% of the cycles have all 4 drafts at 0.95 or more, and 95 to 98% of those accept all 4.
- A session drafting 7 (verify sizes rotating cycle by cycle within each generation, 7 always drafted) costs 56.2, 61.3, 68.0, 74.7, 81.7, 85.2 and 91.9 ms verifying 1 to 7 drafts: about 6 ms a row past 4 as well. The 13 ms a K = 5 session added over K = 4 in the sweep above does not come from the sixth verify row.
- Always 7 is slower: greedy code 55.4 tok/s against 57.6 with 4 (short code level, the 16k prompt 42.4 against 48.0), prose further behind.
- Verifying 7 when the first 4 are all at 0.9 or more, else 4, on the same 7-draft programs and alternated, gave +3.7% on sampled code and +6% greedy once the 3 drafts a 4-verified cycle does not need were taken off its time (at 2 ms; at 8 ms, 0 and +2%). That decided the build.

**What was built** (`UpstreamSession.extend`, `--extend`, `ARCH_EXTEND`: 3 for Qwen3.8-Flash-Next). The draft program still drafts K = 4 and keeps the MTP block's hidden at the last draft. When the host sees all 4 at `EXTEND_GATE` (0.9) or more, a continuation program (`_draft_more`) drafts 3 more from that hidden at the positions one chain of 7 gives them, and an 8-row verify (`_verify_more`) takes all 7; otherwise the 4-draft verify runs as before. The MTP block reads the previous verify's rows over 8 rows now, the rows past a 4-draft verify standing as a rejected draft's. `tools/verify_rows_check.py` checks that the continued chain's drafts are one chain of 7's from the same state, that the 8-row verify gives its first 5 rows the 4-draft verify's tokens, with logits within the rounding a verify already has against one-token steps (0.41 against up to 1.1 on `UD-IQ4_XS`: decoding's 8-bit activations turn a flipped rounding into tenths of a logit), and the rollback after both sizes. A cold start pays about 60 s more (the "longer chains" stage). The warm-up forces both verify sizes: from its dummy tokens every draft looks sure, so unforced cycles all continued, the 4-draft verify was never captured and not saved, and it was built in the first request instead (18 tok/s, 278 ms a cycle) and again at every start from the saved programs (48 s). The start log now names any program the warm-up did not run, and `tools/program_cache_check.py` forces both sizes in the process that loads the programs.

**Result** (`UD-Q4_K_XL` at 262,144, `JITBEAM=2`, 384 tokens a run, three rounds a policy alternated in one process, the 4-draft runs on the same programs with the continuation off):

| | 4 drafts | Continued when sure | |
|---|---|---|---|
| Sampled, long code (16k of Python, 16k of Rust) | 44.4 tok/s | 50.8 | +14% |
| Sampled, short code (Python, Rust) | 63.1 | 59.3 | −6% |
| Sampled, prose | 40.0 | 39.9 | 0% |
| Greedy, code | 58.6 | 61.2 | +4% |
| Greedy, prose | 44.2 | 46.5 | +5% |

- A continued cycle costs about 23 ms more (3 drafts, the host check, 3 verify rows) and accepts 6.1 of its 7 drafts on code; 27 to 51% of the code cycles continue, 2 to 33% of the prose ones.
- The two policies' texts differ: the 8-row verify rounds differently from the 5-row one, so a sampled run leaves the other at some point (none of the 24 sampled pairs is the same). Per prompt the swings are partly the texts': the short-code loss is one prompt whose continued run made 4.21 tokens a cycle against 4.45. One 4-draft run, the process's first sampled one (14 tok/s), is left out of its mean.
- Every greedy output leaves plain decoding, with or without the continuation, where the plain top-2 margin is 0.000 to 0.13, as K = 4 alone does at this context; at 16,384 the six `spec_check` prompts were identical before this change.

**Drafts that cannot be accepted.** The draft head's rows stop at 98,304, so a token above, Chinese, Japanese or Russian text's often and the chat template's special tokens always (`<|im_end|>`, `<|im_start|>`, `<think>`, `<tool_call>`), is never drafted (the special tokens are, since 2026-11-30: "Cheaper rounds"). A 4-draft cycle that accepts nothing yields one token in about 70 ms, 14 tok/s, half of plain decoding's 28 (not "about plain speed", as said when the head became the default). `spec_check`'s thinking prompt shows the extreme: run past its reply's end it loops on special tokens, 202 of 236 cycles accepted nothing and it decoded 17.1 tok/s. Not handled yet: pausing the drafts after repeated near-zero first drafts, as copied blocks pause, or adding the special tokens' rows to the head.

### Against Gufo on the same requests (2026-11-30)

**The replay** (`tools/pi_replay.py`, `tools/pi_requests.mjs`). Live sessions differ in their texts, so the user's pi session of 2026-11-29 is now a benchmark: pi's own request builder (pi-ai's `streamSimple`, with the tinyllm provider's settings) rebuilds its 30 requests against a recorder, and `run` sends them in order to a server, each with its reply's original length as `max_tokens` and pi's sampling (none: the GGUF's temperature 1, top-k 20, top-p 0.95). Prompts grow from 4.6k to 30.4k tokens. It prints each request's first-token time and decode rate, then the per-request median, mean and range beside the token-weighted rate. With `--seed S` request i samples with seed S + i, so a run repeats its texts exactly (two seeded runs gave the same 14,936 tokens); timing noise is then about 5% on a rate.

| 30 requests | Median tok/s | Range | Token-weighted | Cycle (round) | Tokens a cycle | Drafts verified | Accepted |
|---|---|---|---|---|---|---|---|
| Gufo | 53.7 | 38.9–65.0 | 53.1 | 65.0 ms | 3.44 | 3.11 | 77% |
| tinyllm, unseeded (two runs) | 42.9, 41.3 | 27.8–63.8 | 41.8, 45.2 | 85.4 ms | 3.98 | 5.17 | 58% |
| tinyllm, seed 1000 (two runs) | 42.5, 43.6 | 26.7–66.8 | 44.0, 46.5 | | | | |

Per token Gufo spends 18.9 ms and tinyllm 21.5. tinyllm gets more tokens a cycle from more drafts, but its cycle costs 20 ms more, and it accepts 58% of its drafts against Gufo's 77%.

**One cycle on the GPU's own clock.** A 4-draft cycle of the server's shape at position 24,000 of the session's text, traced with tinygrad's profiler (`PROFILE=1`: each kernel of a graph writes its start and end; no syncs between kernels): drafting 9.0 ms, the host step between the programs 2.6 ms, the verify 65.5 ms of kernels. Of the verify, the experts take 28.1 ms (about 170 GB/s on the distinct experts' bytes), the dense Q8_0 layers 24.4 (about 187 GB/s) and the rest 13.0. Memory delivers about 240 GB/s. The verify's graph is idle for about 1.2 ms in all, and small kernels cost about what they cost alone.
- The DEBUG=2 profiles above (`tools/profile_step.py`) understated the experts by about 40%: the warm-up calls repeated one token, so the timed call found its experts in the 32 MB cache. The tool now varies the tokens; the expert figures in "The verify's experts in output order" are such cache-warm ones.
- Removing kernels does not buy much: taking 1,825 of the verify's kernels off (below) saved about 1 ms.

**Two changes to the verify.**
- Its DeltaNet blocks take all rows together in prefill's fused kernels (`deltafuse.verify`, `SpecDeltaNetBlock.rows_together` for Flash-Next; the 27B keeps its per-row path, which is bit for bit): about 10 kernels a block instead of about 45. A 4-draft cycle 76.8 → 75.8 ms.
- The expert kernels for a few rows sum each row's chunks of 1,024 inputs in one wave (`moe_rows.CHUNKS_IN_WAVE`) instead of writing a partial sum per chunk and adding them after: 75.8 → 74.9 ms, and the 7-draft cycle 101.5 → 98.1. The rows now round differently from decoding's (within 2e-6 of a row's largest output, `tools/moe_rows_check.py`), so `moe_rows` is no longer bit for bit with the per-pair kernels; `tools/verify_rows_check.py` holds the expert layers and the feed-forward to 1e-5.

**A draft-count policy, not built.** A chain-rule model of cycle cost and acceptance predicted +5 to 6.6% for verifying fewer drafts when the first ones are unsure. Checked first against the gates measured on 2026-11-29, it was too optimistic on every one, by 2 to 8 points:

| Gate (verify up to the first draft below) | Model | Measured end to end |
|---|---|---|
| greedy 0.6 | +2.4% | −3.7% |
| greedy 0.85 | +0.9% | −7.0% |
| sampled 0.7 | +3.2% | −2.2% |
| sampled 0.95 | −1.8% | −3.6% |

### Speculative sampling for sampled requests (2026-11-30)

**Why.** pi samples (temperature 1, top-k 20, top-p 0.95), and tinyllm drafted the draft head's most likely token and accepted it when the main model's own sample at that row was that token: a draft then holds with probability p(draft), low wherever the model hesitates between several tokens. That rule was chosen so that a seed gives plain decoding's tokens. Gufo draws its drafts from the draft head at the request's settings and accepts each with probability min(1, p / q), replacing a rejected one from max(0, p − q) (Leviathan et al. 2023, Chen et al. 2023; its notes, EXPERIMENTS.md "Sampled MTP decode", and its code, `mtp_sampling.hpp`). Both are exact: every token is distributed as plain decoding samples it. Speculative sampling accepts Σ min(p, q) on average. A seed still reproduces a run, but no longer gives plain decoding's tokens, and other draft settings give other tokens. The user chose it (2026-11-30).

**What was built.**
- The draft program draws each draft with sampler settings of its own, read from its input (`draft_row` in `tinyllm.tg.sampler`, `sample_row`'s filters): temperature 0 gives the most likely token, as before. One set of programs serves both rules, and `UpstreamSession.draft_temperature` (a host setting) chooses: None the old rule, F drafts at F times the request's temperature. It returns each draft's 32 candidates and how sure the head was of its most likely token.
- The host recomputes both distributions from the candidates as the device computes them (`candidates`), tests each draft and draws the replacement (`speculative_accept`), and writes the tokens produced into the verify's rows. Two more uniform numbers per position come from the request's generator (`Sampler.speculative_rows`).
- Unchanged: greedy requests, copied blocks and the 3 continued drafts. A point mass checked by sample-match is already speculative sampling. While a copied block waits for its confirming drafts, they are the most likely tokens, so that copies are found as before. A chain continues when the head is sure at each of its 4 positions, whichever token was drawn there.
- `tinyllm serve` samples the drafts by default (`DRAFT_TEMPERATURE` in `tinyllm.server.serve`); `--draft-temperature off` gives seed-identical outputs again.

**Correctness.**
- `tests/test_speculative.py` computes the exact distribution of the token a draft leaves at its row: accepted with probability min(1, p / q), else replaced from the residual. It equals the target distribution, within 1e-6, for six pairs of distributions: same tokens ranked otherwise, no token in common, equal, a flatter and a sharper draft head, part overlap. It also checks the thresholds, the replacement draw and the host's copy of the device sampler.
- On the GPU (`tools/draft_rule_check.py`, `spec_check`'s six prompts, 512 tokens, two seeds), every sampled draft was the token the host's copy of its distribution gives for its number (0 of 4,143 differ), and every verify row's own sample the host's draw (0 of 7,976). At each draft position the share accepted matched the mean of Σ min(p, q) within its noise.

**Acceptance on the same rows** (from the runs drafting the most likely tokens: each draft whose prefix the model kept, its first draft, sampled as pi):

| Text | p(draft), sample-match | Σ min(p, q), speculative sampling |
|---|---|---|
| Code | 0.894 | 0.918 |
| Prose | 0.683 | 0.754 |
| Thinking | 0.888 | 0.917 |

Drawing the drafts at 0.7 times the temperature was no better (0.915, 0.745, 0.917).

**Result on the user's pi session** (`tools/pi_replay.py`, 30 requests, server at 262,144, the two rules alternated, two seeds; Gufo from its replay of the same requests):

| | Median tok/s | Range | Token-weighted | Accepted | Tokens a cycle | Cycle | Per token |
|---|---|---|---|---|---|---|---|
| Most likely drafts, seed 1000 | 46.7 | 32.9–67.9 | 48.2 | 58% | 4.08 | 84.4 ms | 20.7 ms |
| Speculative sampling, seed 1000 | 50.0 | 34.1–67.8 | 51.5 | 64% | 4.42 | 85.8 ms | 19.4 ms |
| Most likely drafts, seed 2000 | 42.9 | 30.7–67.8 | 46.5 | 57% | 3.88 | 83.2 ms | 21.4 ms |
| Speculative sampling, seed 2000 | 49.7 | 34.2–62.3 | 50.8 | 63% | 4.35 | 85.4 ms | 19.6 ms |
| Gufo | 53.7 | 38.9–65.0 | 53.1 | 77% | 3.44 | 65.0 ms | 18.9 ms |

+7% and +16% per request (median), +7% and +9% token-weighted. The first run with the most likely drafts reads higher than the seeded runs above (42.5, 43.6), which predate the two verify changes; the texts differ too, so how much of that the changes explain is not established.

**What is left against Gufo** (from its code, branch `gufo-org` of the user's `~/projects/gufo`):
- Its round costs less: by its own table (`mtp_costs.hpp`, the 98,304-row head, sampled) 35 ms with no draft, 43 with 1, 61 with 4 and 81 with 7, nearly the same at 4k and 32k context. tinyllm's does not grow with the context either: one 4-draft cycle with the server's kernels (no `JITBEAM`), traced on the GPU clock, drafts in 8.3 ms at 4k and 9.1 at 24k and verifies in 69.6 and 67.1 ms of kernels, with 6.1 and 3.0 ms of host step between the programs. That is about 80 ms against Gufo's 61: about 20 ms of fixed cost a round.
- The 24k verify's kernels: experts 27.3 ms, dense Q8_0 and the output head 24.5, about 2,070 generic tinygrad kernels (mixers, norms, adds) 8.2, DeltaNet 2.6, sparse attention 1.9, F16 projections 1.4, activation quantizing 0.9, sampling 0.3. Its draft program: the draft head 2.6 ms (4 drafts), the MTP block's dense layers 1.9, its experts 2.0 (1.3 of them for the 8 rows it runs again before the first draft), generic kernels 1.5, sparse attention 0.6. Gufo writes the MTP cache for those rows and computes the rest of the block for the last one only ("final-tile catch-up").
- Its draft vocabulary: the first 98,304 rows and a per-request table of up to 1,024 more, the special tokens (`<tool_call>`, `</think>`, `<|im_end|>` ...) and every token above 98,304 the request has used; the full head when new rare tokens keep coming (`draft_vocab.hpp`). tinyllm drafted none of them; the special tokens since, below ("Cheaper rounds").
- Its draft count: learned per request from the acceptance at each depth and the cost table (`mtp_policy.hpp`), and a sampled chain ends after its first draft whose q is below 0.95.

### Cheaper rounds (2026-11-30)

**Where a verify row goes.** A one-token decode step at 24k, traced the same way, takes 38.6 ms of kernels (Gufo's plain step: 35.3 ms); the 5-row verify 67.1. Each row past the first adds 7.1 ms, Gufo's about 4:

| Kernels | 1 row | 5 rows | Each further row |
|---|---|---|---|
| Experts | 7.57 ms | 27.30 | 4.93 |
| Dense Q8_0 and the output head | 21.52 | 24.50 | 0.74 |
| Generic tinygrad kernels | 5.02 | 8.17 | 0.79 |
| DeltaNet | 1.10 | 2.62 | 0.38 |
| The rest | 3.38 | 4.49 | 0.28 |

**Changes.**
- **Expert selection for small calls** (`moe_select.install`, `SMALL`). Calls under 128 rows chose their experts with tinygrad's `pairwise_topk`, every router logit against every other: in the verify 47 us a block, about 2.4 ms. They now take the selection from tinyllm's selection kernel (a wave a row), which prefill already used, and keep tinygrad's gather and softmax: the same experts in the same order and the same weights bit for bit at 1, 5, 8, 16 and 40 rows (`tools/moe_route_check.py`). The verify's generic kernels 8.2 → 5.0 ms.
- **Embedding a few tokens** (`tl_mtp.embed`). tinygrad's embedding is a masked sum over the vocabulary that its scheduler makes a gather for one token but not for a few: 8 tokens 540 us, eight one-token lookups 97 us, the same values. Calls of 2 to 16 tokens (the MTP block's 8-row catch-up, a verify of 8 or 16 rows) look their tokens up one by one: the draft program's 1 ms embedding is gone.
- **One row of the MTP block where one is read** (`StreamMTPBlock.hidden(..., row)`). The draft program's catch-up over the previous verify's 8 rows, the MTP pass of a prefill call and that of a copied block write the attention cache for every row, but only one row's output is read (none, in the last two). The streams are now cut to that row between the attention and the feed-forward, as Gufo's "final-tile catch-up" does: the catch-up's experts for 8 rows (1.3 ms) become one row's.
- **The special tokens in the draft head** (`_special_rows`). The 33 special tokens, at the end of the vocabulary, follow the head's first 98,304 rows (padded to a multiple of 4 rows with the last one, which the host's q sums over), so `</think>`, `<tool_call>`, `</tool_call>` and `<|im_end|>` can be drafted. In the user's pi replies they are 0.6% of the tokens, about four a reply; the other tokens above 98,304, 0.02%.
- **n-gram rows not in the page cache** (`ngram.WILLNEED`): the kernel is asked for all of them at once (POSIX_FADV_WILLNEED) and they are read in the calling thread, instead of through a pool of 16 threads. Alternated cycle by cycle over 220 cycles at 24k, the cycles that read the NVMe (47%) spent a median 1.88 ms on their rows against 2.33 (all cached: 0.26 ms). A disk-only test at full CPU clock put both near 0.6 ms for 32 rows, so the threads cost most under the GPU's load.

**The cycle at 24k** (GPU clock): drafting 9.05 → 8.01 ms, the verify 67.1 → 64.7. Without the profiler, through `speculate`, a 4-draft cycle takes 70.6 ms (median of 62) and a continued one 94.1.

**The host's share.** Each program launch and wait timed through the runner, 171 generated cycles at 24k: while the GPU had nothing queued, a 4-draft cycle spent 0.71 ms before its draft program, 2.97 ms between drafting and the verify, 0.32 ms after the verify, and 1.03 ms inside the two launches; a continued cycle 8.77 ms between, which also holds the continuation program's own run and a second wait. Between them the host read the n-gram rows of every position of the verify, though the first position's are known before drafting and, in a continued cycle, the first five before the continuation. `_feed_ple` now writes a cycle's rows in parts, each while the GPU has work queued (`offset`): the first position's while the drafts are made, the drafts' once they are known, and in a continued cycle the last three alone after the continuation. Measured again with the parts in order, a 4-draft cycle took 69.7 ms (the host's idle share 0.7 ms, about Gufo's "under 1 ms"), a continued one 95.4. That overstates the change: the two runs were apart, and what it does not touch moved too (the time inside the launches 1.03 → 0.52 ms, before the draft 0.71 → 0.27), so the CPU's clock differed between them. Through the server on the pi replay the cycle went 83.3 → 82.7 and 83.6 → 83.0 ms (seeds 1000 and 2000): about 0.6 ms. `tools/verify_rows_check.py` (the verify's rows against one-token steps) and the saved-programs test pass on it.

**The experts of a verify row, and the GPU's clock.** The 5-row expert kernels took 155 to 200 us a layer in the traced verify but 133 us alone, on the model's own weights, with the synthetic sharing of `tools/moe_rows_check.py` (about 32 distinct experts of 50). Ruled out, one test each: the kernel's place (the first and the second of a pair alike), the weights' placement (fresh copies alike), the address translation (cycling over every layer's gate and up weights, 45 GB, alike), dependencies between the calls, and the clock. Sampled every 2 ms from another process, the GPU runs at a median 2,630 MHz while it decodes, never under 2 GHz at 96% busy, against 2,780 alone (sampled inside the process, a thread ran mostly while the GPU was idle and read 600 MHz half the time: wrong). With each layer's router and the selection kernel choosing the experts of 5 random rows, as the model chooses them (about 48 distinct), gate and up took 198 us. So the kernels read at about 220 GB/s of distinct experts' bytes either way, near the 240 the memory delivers and within Gufo's 165 to 220: a verify row costs the experts it adds. What is left there is how many rows a verify takes (Gufo's about 3.2 a round, tinyllm's about 6.4).

**The cycles of the user's pi session** (`tinyllm serve --spec-trace FILE`: one JSON line a cycle; the replay on both seeds, 7,186 cycles):

| Cycle | Share | Accepted (mean) | Tokens a cycle | Accepted at each position, given the ones before | Cycle (24k) | A token |
|---|---|---|---|---|---|---|
| 4 drafts (the head unsure at one of them) | 57% | 1.85 of 4 | 2.85 | 0.74, 0.70, 0.68, 0.65 | 69.7 ms | 24.4 ms |
| Continued to 7 (all 4 sure) | 42% | 5.66 of 7 | 6.66 | 0.97, 0.96, 0.96, 0.95, 0.90, 0.89, 0.88 | 95.4 ms | 14.3 ms |
| A copied block of 15 | 1.5% | 8.19 of 15 | 9.19 | 0.90 at the first, then 0.84 to 0.97 | | |

A quarter of the 4-draft cycles accept nothing. The first draft's acceptance follows the head's confidence: 0.46 below 0.3, 0.54 at 0.3 to 0.6, 0.70 at 0.8 to 0.9, 0.98 at 0.99 and above (4,083 of the 7,081 cycles of the MTP block). For tinyllm's costs the draft count is near its best: the 4th draft of a 4-draft cycle is reached and accepted 23% of the time, worth about 4 ms of tokens against about 6 ms for its verify row (1 to 2% overall, by an estimate of the kind that has been optimistic before); verifying one draft instead of four in the least sure cycles comes out level (about 35 ms a token either way), since the four drafts are made anyway; and continuing past 7 in sure text is about break-even.

**On the user's pi session, after both** (the same replay, Gufo on the same seeds above): per-request median 53.5 and 51.3 tok/s, token-weighted 54.4 and 54.6, 18.3 and 18.2 ms a token. Request by request, tinyllm's rate over Gufo's has a median of 1.00 and 1.01 (tinyllm faster on 15 and 16 of the 30); token-weighted tinyllm is 4 to 5% ahead.

**Result on the user's pi session** (`tools/pi_replay.py`, 30 requests, speculative sampling, the server at 262,144):

| | Median tok/s | Mean | Range | Token-weighted | Accepted | Tokens a cycle | Cycle | Per token |
|---|---|---|---|---|---|---|---|---|
| Before, seed 1000 | 50.0 | 49.7 | 34.1–67.8 | 51.5 | 64% | 4.42 | 85.8 ms | 19.4 ms |
| After, seed 1000 | 53.6 | 54.0 | 35.9–75.3 | 54.0 | 65% | 4.52 | 83.3 ms | 18.4 ms |
| Before, seed 2000 | 49.7 | 48.7 | 34.2–62.3 | 50.8 | 63% | 4.35 | 85.4 ms | 19.6 ms |
| After, seed 2000 | 50.7 | 51.5 | 39.3–70.8 | 54.2 | 66% | 4.56 | 83.6 ms | 18.4 ms |
| Gufo (one unseeded run) | 53.7 | 54.1 | 38.9–65.0 | 53.1 | 77% | 3.44 | 65.0 ms | 18.9 ms |

Per token tinyllm now spends less than Gufo, and its token-weighted rate is above Gufo's. Gufo replayed on the same seeds (its own random numbers, so other texts):

| | Median tok/s | Mean | Range | Token-weighted | Proposed a round | Accepted | Tokens a round |
|---|---|---|---|---|---|---|---|
| Gufo, seed 1000 | 52.5 | 53.0 | 40.4–66.0 | 51.7 | 2.79 | 74% | 3.07 |
| tinyllm, seed 1000 | 53.6 | 54.0 | 35.9–75.3 | 54.0 | 5.40 | 65% | 4.52 |
| Gufo, seed 2000 | 52.4 | 53.2 | 40.3–76.3 | 52.3 | 2.98 | 75% | 3.25 |
| tinyllm, seed 2000 | 50.7 | 51.5 | 39.3–70.8 | 54.2 | 5.41 | 66% | 4.56 |

Request by request, tinyllm's rate over Gufo's has a median of 1.00 on both seeds (tinyllm faster on 15 and 14 of the 30): level per request, 3 to 5% ahead token-weighted. A request's rate follows its acceptance (correlation 0.97 over both tinyllm runs): the seed decides how predictable each reply's text turns out (request 8, 218 tokens both times: 75.3 tok/s at 93% accepted with seed 1000, 49.6 at 60% with 2000), and with 30 requests the median moves with it (resampled, 90% of medians within 52.3–55.4 and 49.0–54.9 for the two seeds). Gufo's higher share accepted comes from proposing fewer drafts: per round it accepts fewer (2.1 to 2.3 against 3.5). By the reply's length, against Gufo's rate for the same request (median of the ratios, seeds 1000 and 2000): under 200 tokens 1.00 and 1.01, 200 to 600 tokens 0.94 and 0.84, 600 and more 1.03 and 0.99; the replies' texts and lengths differ from run to run. The first start after the change loaded the model in 152 s instead of 43 (the special rows' head, built once), then rebuilt the programs (841 s); the next start loaded in 46 s and was ready 17 s later.

### Against Gufo 0.38.1 (2026-11-30)

The comparisons above ran against the Gufo image the user's llama-swap had, `gufo-runtime:latest` built 2026-11-17: version 0.35.0. Gufo 0.38.1 (2026-11-29) brought decode work (its EXPERIMENTS.md, November 27 to 29): one launch for a DeltaNet decode pass, the router and its top-k in one launch, the indexer in one launch, the expert epilogue inside the next mixer, weight prefetch into the 32 MB cache on a second stream, non-temporal stores of the DeltaNet state, and, for greedy requests only, a 0.75 confidence gate and a two-bit sketch of the draft head. Its plain decode went 30.5 → 31.5 tok/s in its own bench, MTP 70.2 → 75.7 (greedy). The llama-swap entry now names `gufo-runtime:0.38.1`.

On the user's pi replay (same seeds):

| | Median tok/s | Mean | Token-weighted | Proposed a round | Accepted | Tokens a round | Round | A token |
|---|---|---|---|---|---|---|---|---|
| Gufo 0.38.1, seed 1000 | 60.4 | 59.6 | 56.6 | 2.79 | 74% | 3.07 | 54.8 ms | 17.7 ms |
| Gufo 0.38.1, seed 2000 | 59.7 | 59.9 | 59.0 | 2.98 | 75% | 3.25 | 55.9 ms | 16.9 ms |
| tinyllm, seed 1000 | 53.5 | 54.1 | 54.4 | 5.40 | 65% | 4.52 | 82.7 ms | 18.3 ms |
| tinyllm, seed 2000 | 51.3 | 51.7 | 54.6 | 5.41 | 66% | 4.56 | 83.0 ms | 18.2 ms |

Request by request tinyllm's rate over Gufo's has a median of 0.91 and 0.90 (tinyllm faster on 9 and 5 of the 30): Gufo is about 10% ahead per request, 4 to 8% token-weighted. Its drafting is what it was in 0.35.0; its rounds are cheaper (about 59 → 55 ms).

Where: tinyllm's one-token step takes about 38 ms of kernels at 24k against Gufo's 31.7 ms (31.5 tok/s). The dense layers and output head (21.3 against about 20.9 ms) and the experts (about 8 against 7.4) are level; the rest, the norms, mixers, activation quantizing, routing, attention preparation and DeltaNet glue, takes about 8.7 ms in 3,300 to 3,500 kernels against Gufo's about 3 ms in 718 launches. A verify row adds about 6.2 ms against Gufo's 4.3, and the draft program takes 7.8 ms for 4 drafts.

**The drive between reads.** Gufo found (`NgramTable::KeepWarm`) that with the kernel's default NVMe power states a 4 KiB read waits about 1 ms for the drive once it has idled 33 ms. tinyllm's `FileRows` now reads one page of the table directly (O_DIRECT) every 10 ms while a few positions' rows keep being read, until 250 ms after the last (`ngram.KEEP_AWAKE`). In blocks of 30 cycles on and off at 24k (144 cycles each): the rows read after the drafts, median 1.01 against 0.99 ms in the cycles that read the drive, 90th percentile 1.72 against 3.86 ms, slowest 5.3 against 10.5; 4-draft cycles 69.5 against 69.9 ms. It trims the tail, not the median, which is now the host's syscalls (about 33 rows from the drive a cycle).

### Less glue in a pass (2026-11-30)

Against Gufo 0.38.1 the gap is the glue between the big kernels (above). Three changes so far:

- **The routers' fp16 weights, made once** (`hook.keep_f16`). The expert routers are stored in F32 (512 x 2,560), and tinygrad's fp16 matrix-vector kernel, which calls of up to 32 rows use, read an fp16 copy that every call rebuilt from the file's bytes: 19 us a router, about 0.9 ms of every one-token pass, and in every verify and MTP step. The session now makes the copy once at load for every such layer (routers, inject gates, DeltaNet alpha/beta), before programs are built or loaded; the values are the same. One-token step 38.6 -> 38.0 ms of kernels (with the selection kernel above), 192 kernels fewer.
- **The gated residual for 2 to 31 rows** (`hc._few_rows`): the verify's, the MTP block's catch-up's and a copied block's residual mixes run the stream norm, the normalised streams (float32, as tinygrad's path has them), the inject gates and the update of the residual before in prefill's norm kernel, instead of about 13 small tinygrad kernels each. Against tinygrad's path on the model's weights: 1e-7 of the largest value in most calls, up to 4.5e-5 where an 8-bit activation rounding flips. The 24k verify 64.7 -> 63.3 ms. One row (decoding) keeps tinygrad's path: a workgroup a row took 8 us a call there, no faster, and decoding's numerics (the golden records) stay.
- **The verify's DeltaNet in one launch, rolled back by replay** (`deltafuse.verify`, `deltanet.replay_rows`). The verify ran the recurrence one launch a row, each keeping the state after it (3.1 MB) for a rollback: 5 launches and 4 snapshots a layer at 5 rows. Measured alone at Flash-Next's shapes (36 layers, cold): 164 us a layer at 5 rows and 272 at 8, against 40 and 43 for one launch (69 and 72 with a separate copy of the starting state). Now one launch takes all rows with the state in registers, and writes the state it started from and each row's operands (q, k, v, beta, decay, q.k: about 40 KB a row) into buffers made at allocation; a rollback to row n replays rows 0..n from there, as Gufo's "compact recurrent rollback" does. The 15 snapshot buffers of each layer are gone (about 1.7 GB). `tools/delta_replay_check.py`: at 5 and 8 rows the state after `restore_from(n)` is bit for bit that of a verify of the first n + 1 rows, for every n; at every size it agrees with the gated delta rule in float64 to 1e-7 of the largest value. The 24k verify 63.3 -> 59.1 ms: the scan 2.1 -> 1.0 ms, and the experts (27.7 -> 26.1) and dense layers (23.9 -> 22.9) find more in the cache without the 450 MB of snapshot writes. The 27B keeps its snapshots (its verify is bit for bit with decoding).

- **The up projection, three rows a wave** (`linear_rows`). Measured per linear in the 24k verify, the large Q8_0 projections read 207 to 226 GB/s, the small ones less: the gated residual's down projection (320 x 10,240) 178, its up projection (10,240 x 320) 141, the shared expert's 115 to 145. tinygrad's decode kernel gives a wave one row and a lane one group of 32 inputs, so the up projection's 10-group rows left 22 of 32 lanes idle and a wave read 340 bytes. A wave now reads 3 consecutive rows, 1,020 contiguous bytes, with tinygrad's per-group products and row sums: cold and alone 24.7 -> 18.8 us at 5 rows (27.5 -> 20.2 at 8), in the verify 24.6 -> 20.4 us a call, the 24k verify 60.2 -> 59.8 ms. The outputs came out identical to tinygrad's (`tools/linear_rows_check.py`, and `verify_rows_check`'s figures unchanged).

Tried and not kept, each measured: (1) a wave spreading a long row over its lanes (each lane several groups, the row summed in the wave) or short rows over a few lanes each: slower at every shape (the down projection 17.2 -> 22.0 us at 5 rows, the attention query 152.6 -> 166.3): fewer waves in flight, and a load instruction's lanes spread over many rows. (2) The expert routers' kernel with the call's rows in one wave, bit for bit: 41.2 -> 39.2 us at 5 rows cold, slower at 2 and 8, measured on F32 weights. The router's copy that kernel reads (`hook.keep_f16`) is fp16, 2.6 MB, so in the model it reads at about 120 GB/s at one row (21.8 us) and has room; the measurement above does not settle it. (5) The shared expert's gate (`r_5_16_160`, 4.8 us a block at 5 rows) as a 513th row of the router's kernel: the logits stayed the same bit for bit, but a gate row in the copy's fp16 changes the gate's value, and keeping it float32 means two weight arrays a row, which made the router 2.6 us slower: net about 0.1 ms, not kept. (3) The norm kernel writing the down projection's Q8 activations itself: 7.1 -> 30.1 us a call. It runs a workgroup a row, so each thread quantized 40 groups one after another, where the quantizing kernel spreads them over 1,600 waves; the verify was 2.1 ms slower. The down side's partial sums, activation and quantizing in one kernel would save one launch a gated residual, about 0.12 ms. (4) Quantizing each activation once: 157 of the verify's 595 quantizing launches repeat an input, and they are the cheap second ones (0.2 to 0.5 us), worth 0.1 to 0.2 ms.

What is left of the glue is about 5.6 ms of the verify in some 2,500 kernels of 1 to 3 us each, and a fusion removes a launch at a time: 0.1 to 0.5 ms a step.

**The dense Q8_0 weights repacked** (`q8r`, 2026-12-01). A Q8_0 block is 34 bytes, so tinygrad's decode kernel builds each group's weights from 16 halfword loads. At load the dense Q8_0 layers' weights are split into aligned arrays, 32 bytes of int8 weights a group and the fp16 scales apart, and every call that is not a whole 16-row block (decoding, the verify, the MTP block) reads a group as one 32-byte vector, with tinygrad's products and sums: the same outputs bit for bit, 5.2 GB more memory beside the packed weights prefill reads. Alone and cold 6 to 12% faster (the attention's query projection 147.1 -> 136.0 us at one row, 246 GB/s), but in the 24k verify the Q8_0 linears take 22.42 -> 21.77 ms: the largest projections read about 208 GB/s in the model with either kernel.

**The prompt's tokens.** The chat endpoint renders and encodes the whole conversation before every request. pi's prompts of 17,000 to 30,000 tokens took 25 to 44 ms to encode at full CPU clock, about three times that with the CPU clocked down under the GPU's load; `GGUFTokenizer.encode` now keeps the pieces between special tokens (every message is one), the same tokens in 1.2 ms.

**Where a request's time goes, against Gufo 0.38.1** (pi replay, seed 1000; seed 2000's Gufo run found its prompts cached from the first and is left out): per request, the median first-token time is 0.93 s against 0.63 and the decode rate 55.6 against 60.4 tok/s; the request (first token and decode) takes 4.53 s against 4.22, 7% longer. Where the first token's 0.3 s goes is in "The first token against Gufo" below. (A first fit, on new tokens alone, put 0.2 s of it in a fixed cost per request: the rows a padded call adds hid in that constant. Fitted like for like, the fixed part is about 70 ms.) Part of the gap is the 256-token checkpoint grid: tinyllm resumes about 100 tokens earlier than Gufo, which resumes 5 or 6 tokens before the previous prompt's end. A checkpoint off the grid would break the rule that a resumed request makes a fresh one's prefill calls (so its outputs do not depend on what was cached). The user chose on 2026-12-01 to keep the grid.

Against b4 (the code before linear_rows, q8r and the encode cache) on the same tokens (59 of 60 requests the same; seed 2000's long write left the other run after some thousands of tokens and ran to its limit): the decode rate +1.4% and +0.9% per request (median), the first token 27 and 48 ms sooner, a request 1.5% and 1.2% shorter.

On the user's pi replay (seeds 1000 and 2000) the three changes give a per-request median of 55.6 and 51.3 tok/s against 53.5 and 51.3 before, and 51.9 and 49.6 token-weighted against 54.4 and 54.6. The token-weighted rate follows request 2, the 6,000 to 8,000-token file write that holds about 40% of a run's tokens, and that request's speed varies between runs on its own: seed 1000 replayed on the same code gave the same tokens at 55.5 token-weighted, request 2 15% faster than the first time (unexplained; the other requests within 4%).

The share of drafts accepted fell: per request (median) 65.6 -> 63.1% and 64.2 -> 57.6%, overall 65.3 -> 61.5% and 65.7 -> 54.6%, most of it in request 2 (59% and 45% against 66% and 70%; without it 63.2% and 62.0% against 64.9% and 63.3%). A run is almost always deterministic: the same code repeats every request token for token, and saved programs reproduce freshly built ones exactly (but a long reply can part late, see "The first token against Gufo"). Any change in rounding, though, resamples every reply, and request 2 alone, on the code before the changes, accepts between 47% and 70% depending on the seed; on four more seeds 63.3, 47.1, 60.2 and 60.9% before the changes against 64.9, 45.4, 57.0 and 59.5% after. Each of these is within the noise, but they point the same way (over both seeds' 60 requests, paired, -2.9 points, 90% interval -5.3 to -0.6): a loss of 1 to 3 points is not ruled out. It is not the fp16 copies: the code before plus `keep_f16` alone repeats the earlier run's first 10 requests token for token (request 2's 1,445 cycles included), 4.4% faster per request (median, every request 2.6 to 8.7%). The keep-awake reads cannot change a token. What changes the replies is the rounding of the few-row residual mix and of the one-launch scan, a path not bit for bit with decoding before either. Measured without resampling (`pi_replay.py --temperature 0 --texts`, a trace line per cycle, both versions from saved programs): greedy replies part early, 10 to 40 tokens into most requests, because a verify row's logits already differ from one-token decoding's by up to about 1.5 (KL 1e-4 to 1e-3), which flips near-ties. On the 1,059 tokens both versions decoded, the drafts were accepted alike (60.7% of 1,143 before, 61.9% of 1,125 after), and of the cycles that started at the same token and accepted differently (a draft that flipped), 4 favoured the code before and 6 the code after. Whole runs: 66.2% against 66.7% without request 2, per-request medians 65.0% and 65.6%; request 2 again lower (60.7% against 49.5%), its greedy reply after the changes a coherent one that argued the algorithm's correctness in prose for thousands of tokens before the code (to the length limit). `verify_rows_check` now reports what sampling sees: on the same prompt, the verify rows of 5, 8 and 16 rows against one-token steps have KL 1.3e-4, 4.1e-4 and 7.5e-4 (mean) before the changes and 3.6e-5, 6.0e-4 and 8.4e-4 after, the top token's probability at most 0.007, 0.015 and 0.023 apart before and 0.003, 0.025 and 0.021 after, every top token the same. Neither the drafts nor the rows sampled from changed beyond rounding. Request 2 stays lower after the changes in 6 of 7 runs (61.2% against 54.3% on average, t = -1.7): its acceptance follows how much of the reply is prose, and no cause in the computation was found.

### The first token against Gufo (2026-12-01)

**The fits.** Over the pi replay's requests after the first (seed 1000; seed 2000 gives the same within 10 ms):

| | Fixed | A row of the call | A new token | Per 1,000 positions | Error (rms) |
|---|---|---|---|---|---|
| tinyllm | 0.29 s | 0.56 ms (padding included) | 0.19 ms more | 3.3 ms | 14 ms |
| Gufo 0.38.1 | 0.22 s | | 0.60 ms | 3.7 ms | 27 ms |

- **A typical request:** 640 new tokens from the grid, run as one call padded to 768 rows at 23,000 positions. It waits 0.92 s for its first token; Gufo waits 0.62 s for its 517 new tokens.
- **Where the 0.3 s goes:**
  - about 70 ms of fixed cost;
  - about 80 ms for the padding rows;
  - about 70 ms for the roughly 120 tokens the 256-token grid runs again (kept on purpose);
  - the rest is the cost of a row: about 0.75 ms a real row against Gufo's 0.60.
- **The padding rows cost three quarters of a real row.** The dense, attention-free and mixer kernels compute every row of a call. The dense kernels can skip padding only in whole blocks of 256 rows (`wmma.valid_rows`), and a padded call's last block always holds real rows, so turning that on would skip nothing.

**A 768-row call on the GPU clock** (position 24,576, the server's programs; GPU busy time in ms):

| | 513 real rows | 768 real rows | 512-row call, 512 real |
|---|---|---|---|
| Experts | 321 | 365 | 298 |
| Dense layers | 200 | 208 | 144 |
| Sparse attention | 110 | 132 | 94 |
| DeltaNet | 58 | 59 | 40 |
| Generic reductions (`r_`) | 40 | 40 | 20 |
| Mixer norms (`hc_*`) | 39 | 39 | 21 |
| Generic elementwise (`E_`) | 25 | 26 | 17 |

- **Experts** have a floor of about 230 ms: every expert is read once, whatever the row count.
- **512 to 768 rows** costs more than 1.5 times as much in the split-K dense kernels, their sums and the mixer norms. The causes:
  - **Wave quantization:** the 2,560-output layers launch 120 workgroups at 768 rows, two rounds where 512 rows take one.
  - **Cache spill:** the 31 MB copies of the residual streams no longer fit the 32 MB last-level cache.
  - Re-choosing the splits per call size would give back about 12 ms of a 768-row call. Not done.
- **Sparse attention is the largest gap per row:** 0.17 ms a row here against about 0.05 for Gufo at 16,000 positions, from its published numbers. The grouped kernel (`qsa_attention_group`) is 89 ms of it, the scoring 27 and the selection 13. Alone, on lists that overlap like the model's (`attn_bench`), the kernel takes 5.1 ms a layer:
  - with the key and value gathers replaced by constants it is no faster, and with every load in its loop removed, 4.6 ms;
  - with half the local memory, so twice as many workgroups fit a WGP, 5.2 ms;
  - two independent Q·K chains: 5.7 ms;
  - FlashAttention-2's accumulation (probabilities against the running maximum, P·V straight into the output registers): 4.8 ms, but it changes the outputs, and about 4 ms a call did not justify new golden records. Not kept. (Wrong premise: the golden records use 32-token calls, which this kernel does not run. And these probes all ran while the V copy's bank conflicts held the kernel back; see "The prefill attention kernel under a thread trace" below.)
  - So the kernel is bound by the work inside a tile: matrix operations, the online softmax's reductions, local-memory exchanges and four barriers. It reaches about a third of what the matrix units could do. A redesign is the next step there.
  - A scoring kernel that loads a block's key once for 8 rows was slower and changed 1–3% of the scores by one ulp (the compiler fuses the multiply-adds differently). Not kept.

**Host time of a request, in the server** (timers wrapped around the request path, the 30 requests; a 768-row request at 24,000 positions):

| Phase | ms |
|---|---|
| Queueing the call (`_submit`) | 20–27 |
| `begin`: checkpoint matching and the plan; loading the state | 11–15, growing with the prompt; the load is 6–7 of it |
| N-gram rows | 4–7 (21 when cold) |
| Template render and encoding, before the request reaches the engine | 6–10 |
| Saving the checkpoint, the sampler, the first sample | about 4 |

**Queueing a call was tinygrad realizing its tokens.** A call's tokens, and the tokens after them for the MTP block, were slices of a new tensor over the whole context, made contiguous before the program ran. tinygrad scheduled and copied them, and its realize visits every live tensor in the process (about 17,600). The GPU waited the whole time.

**What was built** (`UpstreamSession._call_inputs`, b5a8c84):
- Calls of a fixed length take their tokens in mapped int32 buffers, which the host writes in place and which go into the program as they are.
- Each call of a prefill has its own buffers, since the calls are queued before any is awaited, and `prefill` awaits its last call.
- Calls of a symbolic length (256 tokens or fewer) keep the old path.
- **Speed:** queueing a call takes 0.7–0.9 ms instead of 17–19.
- **A side effect on long prompts:** the last call no longer waits for the earlier calls to finish before it is queued (1.5 s of host waiting in the A/B).
- **Checks:**
  - the logits are the same bit for bit (two 2,048-token calls, a padded 768-row call and a 100-token call);
  - the checkpoint check (a resumed request equals a fresh one, max difference 0);
  - the saved-programs test;
  - the 12 AMD golden records.
- **In the server** (pi replay, seed 1000, against HEAD before it on the same tokens; 29 of 30 requests the same):
  - the first token 21 ms sooner per request (median and mean), though the new run read its n-gram rows from the drive;
  - with the n-gram rows' time taken out, 29 ms sooner;
  - `_submit` takes 0.4–1.2 ms a request where it took 20–27; the decode rate is unchanged (55.9 against 55.6 tok/s per request, median).

**The n-gram rows come from the drive.**
- With the server up, 105 GB of the 123 is in use and the page cache holds 5–7 GB. So most of the 28.8 GB table is not cached.
- A request's rows cost 10–48 ms in a replay of requests the server had not just seen (I/O stalls 3–26 ms, no memory stalls). They cost 4–7 ms when the same requests had just been replayed.
- Read alone, 32,768 cold rows take 193 ms with the 64-thread gather (`ngram_cold`), about what starting all the reads at once with WILLNEED gives. The reader is not slow; the rows are many.
- Open: once, right after a rebuild of the programs, request 3's rows (7,897 tokens) took 36 s, and its first token came after 37 s instead of 6.5. Not seen again; not explained.

**Replays are not always deterministic** (correcting "A run is deterministic" in "Less glue in a pass" above):
- Two fresh server starts on the same code repeated requests 0 to 3 until position 9,945 of request 2's reply. There, after a cycle that accepted no draft, the draft program's third draft came out with a different probability (0.6728 against 0.6497), and the replies parted.
- An earlier instance has the same signature: b4 against the code after it, seed 2000, request 2, parted after thousands of tokens. A change of rounding parts replies within tens of tokens, so that was not `linear_rows`.
- Of about 45 replays on file, such a late divergence shows in 3, always in a long reply. Per-request medians hardly move; a token-weighted total, which request 2 dominates, can.
- The n-gram rows a cycle writes while the GPU drafts are not read by the draft program, by design. The cause is not found.

### The prefill attention kernel under a thread trace (2026-12-01)

**How it was traced.** tinygrad records a thread trace (SQTT) with `SQTT=1 PROFILE=1`: every instruction issued by one SIMD per shader engine, with its cycle. The trace needs the GPU's `profile_standard` power level, which tinygrad sets with `sudo` and restores at exit. A script ran the grouped kernel alone (`attn_bench`'s inputs: 2,048 rows at 16,384 positions, lists that overlap like the model's), outside TinyJit so each kernel is its own dispatch. For each instruction it summed the cycles each wave waited between issuing the previous instruction and issuing it.

**The V copy was a fifth of the kernel.**
- The V tile goes into local memory transposed (dims x keys), so that P·V reads its fragments contiguously. It was written one 16-bit value per store: 47 stores a thread a tile.
- Each store waited about 72 cycles. A wave's 32 lanes wrote rows 8 dims apart, 144 dwords, so every lane of a store fell on the same banks.
- Together with the wait for those stores and the barrier after them, about a quarter of the wave time.

**What was built** (ae1375f): a thread copies 8 dims of two adjacent keys, so its two values of a dim fill one dword. A wave's 16 lanes of a dim chunk take the tile's 16 key pairs (16 consecutive dwords of a row); its other 16 lanes take the next chunk, 8 rows on, which lands on the other 16 banks. The compiler merges each pair into a 32-bit store. The output is the same bit for bit.

**Then the two matrix phases were half the kernel** (P·V 30%, Q·K 23% of the wave time), for two reasons:
- **Registers:** at 248 VGPRs, the compiler reloads fragments into registers that the previous matrix operation is still reading, so each load waits for it (70–240 cycles).
- **One chain:** Q·K was one chain of 16 dependent matrix operations.

**What was built** (5d79242), after Gufo's grouped kernel:
- **Queries in registers:** a pair of waves takes a matrix tile of queries. Each wave holds its 16 queries over half the dims in registers for the whole sweep. It scores both 16-key halves of a key tile with them: two independent chains of 8.
- **The halves are added through local memory:** each wave keeps the 16 keys it owns. One barrier covers the exchange and frees the K tile for V.
- **P·V goes straight into the output registers:** there is no separate accumulator to fold in after each tile.
- **The query tile leaves local memory:** 47 KB becomes 28 KB, and 240 VGPRs instead of 248. About 6 waves fit a SIMD instead of 3.
- **Probabilities against the tile's maximum.** FlashAttention-2 as written takes them against the running maximum. That made the output 41% less accurate against float64: the fp16 rounding of P. They are now taken against the tile's own maximum. The output registers and the sum are kept against the last tile's maximum, rescaled when the next tile comes, which costs nothing. `TILE_REF` (40) bounds how far a tile's reference may sit below the running maximum, so the registers cannot overflow.

| 2,048 rows at 16,384 positions | Before | V copy | Redesign |
|---|---|---|---|
| The kernel alone | 13.48 ms | 10.67 ms | 8.69 ms |
| In the model, a 2,048-row call (13 layers) | 223.4 ms | 171.5 ms | 140.0 ms |
| The whole call, GPU span | 1,735 ms | 1,691 ms | 1,657 ms |
| Local memory, VGPRs | 47 KB, 248 | 47 KB, 248 | 28 KB, 240 |

**Accuracy against float64** (512 of the bench's rows, all heads and dims; the queries rounded to half as the kernel takes them):

| | Mean error | Largest |
|---|---|---|
| Before (and the V copy: same bits) | 3.89e-6 | 2.48e-5 |
| FlashAttention-2 as written, not kept | 5.50e-6 | 3.72e-5 |
| The redesign | 3.89e-6 | 2.46e-5 |
| Before, with scores spread 20 times wider | 1.48e-6 | 3.80e-4 |
| The redesign, the same | 1.00e-6 | 3.92e-4 |

**Checks:** `qsa_check` (its grouped calls match float64 as closely as before, out to 262,144 positions), and the Flash-Next prefill tests: checkpoints past the sparse-attention bound, padded calls, a checkpoint inside a padded call. The golden records cannot move: they are captured with 32-token calls, and the grouped kernel starts at 64 rows.

**What limits it now** (a new trace):
- **Matrix units:** busy about 39% of the time, against 30% after the V copy fix.
- **Where a wave's time goes:**
  - P·V: 20%;
  - Q·K: 14%;
  - the score exchange, masking and the row maximum: 21%;
  - the exponentials, the row sums and the V copy: 35%;
  - the K copy: 8%.
- **Global loads:** the K and V copies wait about 300 cycles each on their own loads.
- **Next candidates:**
  - prefetch the next tile's K and V into registers (Gufo does), which needs registers this kernel does not have yet;
  - the softmax's cross-lane reductions with DPP (1.4% in an earlier probe, the same bits).

### The stream kernels between blocks (2026-12-01)

**What a block's end cost** (a 2,048-row call at 16,384 positions, GPU time):

| Kernel | A call | A block |
|---|---|---|
| `hc_update_norm_inject`: the attention's update and the feed-forward's norm (tinyllm's) | 64.4 ms | 1.34 ms |
| `E_256_40_8_16_4_4`: the feed-forward's update of the streams (tinygrad's) | 46.7 ms | 0.97 ms |
| `hc_norm_inject`: the next block's norm (tinyllm's) | 39.8 ms | 0.81 ms |
| `r_256_40_8_16_4_10`: the 10 experts' weighted sum (tinygrad's) | 33.4 ms | 0.70 ms |

The norm kernel already formed a sublayer's update itself where one sublayer followed another inside a block (`FUSE_UPDATE`). At a block's end it could not: the block's tinygrad `function` returned the updated streams, written by a generic pass of 84 MB that the next block's norm read straight back.

**What was built** (91086ed): a block with gated residuals in a prefill call of a fixed number of rows goes through `hc._block_call`.
- **The parts, not the sum:** the block's function returns the feed-forward's output and its gates instead of their sum with the streams. The block returns that sum unrealized, with its parts remembered.
- **The next block forms the streams:** it passes the parts in, and its first norm kernel adds the update as it normalises.
- **The streams stay in a buffer the caller gives:** a value a tinygrad function returns is stored into the call's own storage. When the streams were returned, that store copied all 84 MB, 1.1 ms a block, more than the pass it replaced (the call went from 1,657 to 1,674 ms). Now the feed-forward's norm kernel writes them into a buffer the caller allocates, as the attention layers write their caches, and the caller reads it after the call.
- **Other readers compute the sum as before:** the head's mix, the MTP block, and the block that adds the n-gram embedding first. That block forgets the parts: read inside its function beside the sum made of them, they made a cycle in tinygrad's ordering of the writes.
- **Result:** the stream kernels of a call take 258.2 ms instead of 272.4.

**Two reductions tinygrad ran on 16 workgroups,** one thread a row of 2,560 values:
- **The n-gram layer's score:** the sum over a stream's dims of its normalised key times its normalised stream, for each of the 8,192 stream rows of a call: 11–12.5 ms, plus 1.4 ms for the first norm. One kernel now takes both norms and the sum in a pass, one workgroup a token (`hc.stream_score`, from `SpecPLELayer`): 0.92 ms. Its third norm stays tinygrad's, which is faster there (0.24 ms against 1.0 for a kernel that needs its input written first).
- **The MTP block's norm of the main model's streams:** about 4 ms. One kernel writes each stream's 1 / rms (`hc.stream_rms_norm`, 0.53 ms), reading the last block's parts directly.

| A 2,048-row call at 16,384 positions, GPU | Before | Cross-block update | Score and norm kernels |
|---|---|---|---|
| The whole call (span) | 1,657 ms | 1,652 ms | 1,632 ms |
| Generic reductions (`r_`) | 80.5 ms | 85.4 ms | 69.0 ms |
| Generic elementwise (`E_`) | 87.7 ms | 44.6 ms | 40.9 ms |
| Mixer kernels (`hc_*`) | 104.2 ms | 128.4 ms | 129.5 ms |

The whole call varies by a few ms between runs; the kernels' own times are steadier. With the attention kernel's two steps, a 2,048-row call went from 1,735 ms to 1,632 ms on the GPU today.

**Correctness:**
- The update in the norm kernel equals tinygrad's sum bit for bit (random inputs; both round once). Writing the experts' sum out before the update gives the same bits too.
- The logits of a long prefill (two 2,048-token calls, a padded 1,792-row call, then a 100-token call, MTP block included) move by rounding. The attention redesign, a pure rounding change, moved the same logits as much:

| The same prefill, against the code before | KL (first / second call) | Largest difference | Top 10 the same |
|---|---|---|---|
| Attention redesign | 6.8e-6 / 1.5e-8 | 0.82 / 1.49 | 10 / 9 |
| Cross-block update | 9.3e-6 / 2.8e-8 | 1.05 / 1.48 | 10 / 9 |
| Score and norm kernels | 1.4e-5 / 7.8e-9 | 1.06 / 1.37 | 10 / 10 |

- Which operation of the cross-block update rounds differently is not found: the update and the experts' sum match tinygrad on their own. Two probes meant to find it were wrong themselves (one read an unwritten buffer, one hung) and are not evidence either way.
- The 12 AMD golden records pass after each step, and so do the Flash-Next prefill tests (checkpoints past the sparse-attention bound, padded calls, a checkpoint inside a padded call).

**In the server** (the pi replay, both seeds, my server on 8011; against c5, 37364ef, the last plain run before the mapped prefill inputs and today's kernels; requests after the first):

| | First token, median | First token, mean | Decode, per-request median | Decode, token-weighted |
|---|---|---|---|---|
| Gufo 0.38.1, seed 1000 | 0.63 s | 0.83 s | 61.2 tok/s | 56.6 |
| c5, seed 1000 | 0.93 s | 1.22 s | 55.4 tok/s | 56.5 |
| Now (4947874), seed 1000 | 0.87 s | 1.15 s | 58.8 tok/s | 56.2 |
| c5, seed 2000 | 0.92 s | 1.21 s | 51.2 tok/s | 50.5 |
| Now, seed 2000 | 0.87 s | 1.15 s | 56.9 tok/s | 54.1 |

- **First token:** 0.05 and 0.04 s sooner per request (median; mean 0.07 and 0.06). About 0.02 s of that is the mapped inputs (b5a8c84), so today's kernels give about 0.03 s on a typical request (about 640 new tokens, a 768-row call), and 0.14–0.21 s on the few long prefills (first token over 1.5 s before).
- **Against Gufo** (seed 1000): the median gap per request is 0.27 s, from 0.32. Gufo's seed-2000 run is not a reference for first tokens: it answered every request in 0.02–0.03 s from its prompt cache, which still held the seed-1000 replay's conversation.
- **Decode** came out faster too (per-request median 58.8 against 55.4, 56.9 against 51.2), but nothing on the decode path changed. The prefill's new rounding changes the sampled replies, and with them what the drafts meet; it is not evidence of a faster decode.
- **The token-weighted totals** are dominated by request 2's long reply: half of Gufo's tokens and 59% of c5's in seed 1000. Gufo slows to 49 tok/s on it while tinyllm keeps about 55, so the totals come out level while c5 decoded a typical request 5–10% slower than Gufo (58.9 against 56.1 tok/s token-weighted without requests 2 and 3; 61.2 against 55.4 per-request median).

**Not done:** the experts' weighted sum (0.70 ms a block) could go into the next block's norm kernel too, which would then read the 10 experts' fp16 rows instead of their sum. By the bytes, about 0.2 ms a block.

### Smaller prefill kernels (2026-12-01 and 02)

**Where a 2,048-row call at 16,384 positions stood** after the attention and stream work: 1,632 ms on the GPU against Gufo's 1,200 (its published pp2048 at 16k, 1,707 tok/s). The gap is spread over every part (estimates of Gufo's parts from its published breakdown): attention about 125 ms, the dense layers about 85, DeltaNet 64, the mixers about 57, the experts 20–35. Each step below was measured in the model (`trace2048`), checked against the logits of a long prefill, the 12 AMD golden records and the Flash-Next prefill tests, and committed alone.

| Step | Commit | Kernel time in a call | Note |
|---|---|---|---|
| The indexer's scores on the matrix cores | daba1f9 | 44.2 -> 12.6 ms | fp16 high and low parts, three products each; 2e-6 of float64 |
| The router on narrow tiles | 45bd8a5 | 32.2 -> 21.7 ms | twice the workgroups, the same sums |
| The attention's queries in one kernel | 0879806 | 27.7 -> 7.7 ms | the norm, the rotary and the layout of the grouped kernel |
| The grouped attention's row sums with DPP | 1c67e0f | 140.8 -> 128.9 ms | the same lanes in the same order: the same bits |
| The indexer's key projection on the matrix cores | 6af63b8 | 15.3 -> 10.7 ms | calls of 64 rows or more |
| The DeltaNet scan two tokens an iteration, DPP sums | 0c00a1a | 107.1 -> 87.9 ms | stretches of 64 tokens or more |

**The whole call:** 1,632 -> 1,544 ms busy on the GPU (1,326 tok/s). With the attention and stream work, from 1,735 ms (1,180 tok/s) on the morning of 2026-12-01.

**Details:**
- **The scores** were a thread a score in fp32, reading a block's 128 keys again for every row from L2: 4.8 GB a layer, 2.8 ms. The new kernel takes 64 rows x 64 blocks a workgroup, the keys in local memory once. Plain fp16 products would have been 1e-3 off, which `qsa_check` (1e-5 of a row's largest score) rejects and which moves near-tie selections; each value is split into an fp16 part and what it misses, and three matrix products (high x high, high x low, low x high) give 2e-6. 65,535 of 65,536 listed blocks are the same. `qsa_check` called the old kernel directly; it now runs the one `select` chooses.
- **The router** (F32, 2,560 -> 512) is never split (a split sums in another order and moves the logits). With 64 outputs a tile instead of 128 it has twice the workgroups and each output sums in the same order. 128-row tiles as well were slower.
- **The indexer's key projection** (BF16, 128 outputs) was below the matrix-core loop's 256-output minimum. Taken in every call, it moved both Flash-Next golden records (near-tie selections on the long-code prompt; a greedy token on UD-Q4_K_XL), so calls under 64 rows keep the decode kernel. The DeltaNet decay and rate (F32, 48 outputs) gain nothing there: tinygrad's matrix-vector kernel already reads an fp16 copy (0.19 ms).
- **The DeltaNet scan**, traced (SQTT): bound by instruction issue, 85% of the traced SIMD's cycles, 218 instructions a token and wave. 32 of them copied the state between registers: the compiler updated it in the registers the next token's loads write. Two tokens an iteration take the copy and the loop's address arithmetic once for both (172 a token); the scan then waits on latency, and DPP sums for a row's four lanes help (167 a token, 4.75M -> 3.84M cycles). DPP alone gave nothing in the model: a first single run of the scan alone had suggested 14%, and back-to-back runs showed it was clock noise.

**Tried, not kept:**
- **The scan's state divided by a running product of the decays**, so an update is one multiply-add a value instead of a multiply and a multiply-add: correct without renormalisation, but the product underflows over long stretches, and renormalising needs a branch that tinygrad's kernels cannot express (gated stores to registers fail its verification; a loop bounded by a value from inside the token loop computed wrong results). Without a branch, the select costs what the trick saves.
- **The scan four tokens an iteration:** 187 instructions a token, the registers run short.
- **The streams' up projection (`gemm_q8_0_mix_tiles`, 61 ms)**, traced: latency-bound, 27% issue; its 320 inputs make ten steps a workgroup, each waiting about 700 cycles for its weights and 1,100 at the barrier. 128-row tiles (twice the workgroups) were slower: 1,155 -> 1,470 us alone.
- **The update-and-norm kernel**: tinygrad's trace decoder fails on one of its instructions ("35 is not a valid InstOp"). It runs at memory speed already (231 MB a call in 1.34 ms).

**Correction:** the plan of 2026-12-01 counted 3 GB for fp16 copies of the dense weights. The Q8_0 dense layers prefill uses hold 3.6 billion weights, so fp16 copies would add about 7 GB beside the Q8_0 ones decoding reads. The main Q8_0 matrix kernel already reaches 36 TFLOPS (11.8 TFLOP in 325 ms), against the 39–48 Gufo reports for fp16: about 35 ms to gain.

**What is left:** none of the remaining items is large by itself, and several need what tinygrad's kernels lack:
- The grouped attention, rebuilt along Gufo's lines (16-key tiles, the next tile's K and V prefetched into registers, two barriers a tile): perhaps 30–60 ms; registers and local memory are near their limits in today's layout.
- The DeltaNet values computed in the scan (about 12 ms): the order of the convolution state's writes changes, padded calls and checkpoints included.
- The experts' weighted sum in the next block's norm kernel (about 12 ms): the experts' output needs a buffer the caller provides, as the streams have.
- The top-512 selection (17.7 ms): a radix select would read the scores half as often, but needs local-memory atomics, which tinygrad's kernels lack.
- fp16 dense weights: about 35 ms for 7 GB.

**Against Gufo, corrected (2026-12-02):** Gufo's 1,707 tok/s at 16k is measured on its own benchmark prompt, where 66% of a layer's experts are active. On code 85% are, and its expert time scales from 388 to 480–500 ms. On code a 2,048-row call would take Gufo about 1,300 ms, so the gap at 1,544 ms is about 16%, not 36%. On the same basis the attention rebuild above is worth perhaps 15–20 ms, not 30–60. The first-token time on the user's requests is the measure that matters, and there the padding rows weigh more than any single kernel (below).

### Fewer padding rows (2026-12-02)

**Why.** A prompt's last stretch runs as one call padded to a program's length ("One call for a prompt's last stretch"), and the programs came every 256 rows. On the pi replay the last call carried 136 padding rows on average. A program's cost follows its length more than its real rows: the dense layers, the mixers and tinygrad's own kernels compute every row, and only the experts and the attention follow the real rows.

**Busy GPU time of a last call at position 24,576** (`sizes_trace`, the server's BEAM 2):

| Program | Fewest real rows | All real rows |
|---|---|---|
| 384 | 447 ms (257 rows) | 477 |
| 512 | 547 (385) | 560 |
| 640 | 629 (513) | 670 |
| 768 | 753 (641) | 781 |
| 896 | 829 (769) | 862 |
| 1,024 | 891 (897) | 932 |
| 1,152 | 980 (1,025) | 1,003 |
| 1,280 | 1,075 (1,153) | 1,132 |

The 384- and 640-row rows are with the split-K change below; before it they were 496/524 and 664/698.

**What was built** (525a213):
- **Programs of 384, 640 and 896 rows** beside the multiples of 256 (`STATIC_SIZES`). The planner (`prefill_call`) takes the shortest program whose checkpoint row is the one the real rows give.
- **The checkpoint stays on the grid.** A padded call keeps its state at the grid's last position before its end (`checkpoint_row`): row 512 of a 640-row call, as of a 768-row one. A resumed request still makes a fresh one's calls.
- **Split-K for calls of 128-row blocks.** Calls that 256 does not divide use 128-row tiles, and the GEMM split them until 320 workgroups, a figure measured on the 27B's 128-row calls. At 384 rows that split the 2,560-output layers in eight, and tinygrad's sums of the splits took 46 ms of the call against 14 at 512 rows. Calls of more than one 128-row block now split until 80 workgroups, as 256-row blocks do: the 384-row call takes 447 ms instead of 496 (160 workgroups: 460), the 640-row one 629 instead of 664.
- **Memory:** each program holds about 0.47 MB a row of its own buffers, 0.94 GB for the three. Building them adds about 130 s to the first start after a change (883 s against 754).
- **Not built:** a 1,152-row program saves 37–71 ms against 1,280 but serves one of the 29 requests, for 520 MB.

**Checks:**
- `tools/padded_call_check.py` at 384 and 896 rows, and at 640 in the GPU test: the states within 3–12% of one row's change, the same greedy tokens.
- The Flash-Next checkpoint tests (`checkpoint_check --mtp find`).
- The logits of a long prefill: the same bits (the 2,048- and 1,792-row programs do not change).
- The 12 AMD golden records.

**On the pi replay** (both seeds, against f6ea38b the same morning, the same prompts and cached lengths):

| | Seed 1000 | Seed 2000 |
|---|---|---|
| The 14 requests whose last call changed program: first token, median change | −76 ms | −63 ms |
| Their median first token | 0.832 → 0.758 s | 0.820 → 0.757 s |
| The other 15: median change | +2 ms | +16 ms |
| All 29 after the first: mean change | −35 ms | −20 ms |
| All 29: median first token | 0.833 → 0.830 s | 0.825 → 0.834 s |

- The run's median request is among those that kept their program, so the median first token did not move; the requests that changed program gained what the table above predicts.
- Request 23 (1,209 rows, the unchanged 1,280-row program) took 45–50 ms longer in both seeds. Not explained; the n-gram rows read from the drive with 0.94 GB less page cache are one candidate.
- **Decode did not slow.** A cycle took 76.0 → 72.2 and 74.1 → 73.4 ms (weighted by cycles). The new programs round differently, so the replies were resampled:
  - per request, the decode rate's median 56.4 → 57.1 and 56.1 → 52.1 tok/s, its token-weighted rate 58.4 → 52.2 and 55.8 → 52.7;
  - the token-weighted drop is request 2's reply: 5,726 → 7,739 tokens at 45.3 tok/s (seed 1000). Without request 2 the rate is 57.2 → 59.2 and 56.0 → 55.9;
  - acceptance per request, paired: +1.9 points on average for the requests that changed program and −3.4 for the others (standard deviation 10–14 points, 30 requests each). The new programs do not draft worse.
- **A second run of the same code** (57086b5, both seeds) gave the same texts. Its first token: median 0.830 and 0.817 s (mean 1.070 and 1.057; baseline 0.833 and 0.825, mean 1.103 and 1.094). Decode, per request: median 57.6 and 52.9 tok/s, token-weighted 58.0 and 52.8. Request 2's same 7,739-token reply took 1,863 cycles (76 copied blocks) at 56.4 tok/s, against 2,471 cycles (36 copied blocks) at 45.3 in the first run. So the same code on the same text varies by 11 tok/s on that reply. Request 23 took 1.282 and 1.201 s against 1.224 and 1.211: the slowdown seen once did not repeat in seed 2000.

**What is left of the padding:**
- Up to 127 rows a call are still padding.
- Skipping them needs kernels that stop at the real rows. The dense kernels can skip only whole row blocks, and tinygrad's generic kernels cannot skip at all.
- The 1,280-row program is slow for its length: its dense layers take 340–365 ms against 290–300 at 1,152 rows. Five 256-row blocks give 100 workgroups of a 2,560-output layer, two rounds of the machine. 128-row blocks there might save about 30 ms.

### A session's first prompt (2026-12-03)

**What was seen.** While YaRN was being checked, a session's first run of a prompt gave other logits than its later runs. The setup: `UD-IQ4_XS`, 128-token calls, a 200-token prompt, then 16 tokens fed after it. Run 2 against run 1: mean KL 1.7e-2 over the 17 rows, largest logit difference 3.9, the same top token at each. Run 3 equalled run 2 bit for bit. The 0.8B showed no difference.

**Where.** First, how a program runs was ruled out. Each program was reset in turn to its uncaptured state ("decode", "prefill", "prefill 128"), and each one's uncaptured call gave the replays' logits bit for bit. In a fresh session, the 128-row program's first call, its capture and its replays all gave run 1's logits. They changed only after the symbolic program (the 72-token rest of the prompt) had run once. Listing the attributes each call sets on the model's objects pointed to one: that call sets `use_custom_quant = False` on the 72 DeltaNet `ssm_alpha` and `ssm_beta` layers. Setting it by hand, with nothing else run, turns run 1's logits into the later runs' bit for bit, and removing it brings run 1's back.

**The cause.** These layers are small float layers: F32 in the file, fp16 in tinygrad, 48 outputs. At the pinned commit, tinygrad's `Linear.__call__` treats them as follows:
- a fixed row count, or a symbolic one of at most 32 rows: its fp16 matrix-vector kernel (on the copy `keep_f16` keeps);
- a symbolic count of more than 32 rows: its generic product, after setting `use_custom_quant = False` on the layer for good. Every later call, decoding included, then takes the generic product too.

The model feeds these layers fp16 activations: in decoding, in the 32-row prefill calls and in symbolic ones. With them the generic product returns fp16. The same activations through both paths, against float64 (the layers of blocks 0 to 2, random fp16 activations of 128 rows):

| Path | Alpha and beta off float64, of the largest value | Output |
|---|---|---|
| tinygrad's fp16 kernel | 1.2e-7 to 1.4e-7 | float32 |
| the generic product | 2.4e-4 to 3.7e-4 | fp16 |

The weights are the same fp16 values on both paths (`_view_back` strips only exact widening casts). So the first run was the accurate one.

**Served requests were all on the rounded product.** The warm-up's first stage feeds a chunk and 3 tokens. The 3 tokens run on the short-call program (symbolic, up to 256 rows) before any program is captured, and the saved programs keep the setting. Both Flash-Next sets in the program cache hold it; neither 27B set does. The golden records (32-row calls) never set it.

**llama.cpp b12675 cannot separate the two runs at this scale.** Both runs have the same top token as llama.cpp at all 17 positions:

| Run | Log-probability difference at llama.cpp's top token, mean | KL over its top 8 | Mean difference over its top 8 |
|---|---|---|---|
| 1 (its first 128 tokens on the kernel, the rest after the switch) | 0.036 | 1.5e-2 | 0.487 |
| 2 to 6 | 0.030 | 8.6e-3 | 0.504 |

**The fix** (`tinyllm.tg.kernels.hook`, 709e81c). The hook routes these layers' calls itself:
- more than 32 rows, fixed or symbolic: the kept fp16 copy times the activations in float32, float32 out (`_small_float`). This is within 7e-6 of float64 at 128 rows; the generic product's longer sums are less exact than the kernel's tree of lanes.
- at most 32 rows: tinygrad's kernel, as before.
- `use_custom_quant` is never set.

What this changes:
- served prefill keeps its kind of kernel, now with float32 output;
- served decode and verify go back to the fp16 kernel `keep_f16` was made for;
- the golden records' calls do not change;
- with `TINYLLM_KERNELS=none` no hook is installed, so tinygrad's switch is still there in that comparison mode.

**Checks:**
- `tools/first_run_check.py` (GPU test): three runs of a prompt at 128-token calls, all 17 rows bit for bit, and no layer with the flag.
- `tools/small_float_check.py` (GPU test `small-float`): calls of 1 to 128 rows, fixed and symbolic, in an order that used to set the flag. Float32 out, each call equal to the same call on a fresh layer. `--baseline` shows the old failure.
- The 11 AMD golden records pass, as do the fixed-length chunk test, the checkpoint test inside a padded call (MTP block), and the kernel list's tools. Two of the list's entries fail before and after this change: the harness passes `--quick` to `linear_rows_check.py` and `q8_repack_check.py`, which do not take it. Run without it, both pass.
- `tools/verify_rows_check.py --copy 15` (the GPU test): one check fails after the change. Block 3's attention sublayer, 1 row against 5 from the state after the 2,300-token prompt, differs by 2.07e-5 of its largest output against a limit of 1e-5. Before the change it was 2.5e-7.
  - Both calls attend to the same keys: row 0's 513 selected blocks are the same list.
  - So the difference is the attention's own rounding (fp16 probabilities, keys split differently for 1 and for 5 rows) on this prompt's state, which the float32 alpha/beta of the prefill changed.
  - With the change and a 2,296-token prompt every check passes, that one at 2.5e-7. Every other check passes at 2,300: rows bit for bit or within rounding, the rollbacks, the continued chains.
  - **Across prompt lengths.** The same check with and without the change (`UD-IQ4_XS` as in the test, without its `--copy 15`, which only adds a rollback after this check; all 76 source files as the text, the test's 40 at its start), block 3's attention sublayer, 1 row against 5 and against 8:

    | Prompt | With the change | Without |
    |---|---|---|
    | 2,100 | 1.55e-7, 2.28e-7 | 2.01e-7, 1.52e-7 |
    | 2,300 | **2.07e-5**, 3.02e-7 | 2.49e-7, 2.02e-7 |
    | 2,600 | 2.32e-7, 1.26e-7 | 1.86e-7, 2.02e-7 |
    | 3,000 | 2.49e-7, 3.01e-7 | 3.11e-7, 2.01e-7 |
    | 4,000 | 2.49e-7, 2.00e-7 | 2.49e-7, 1.99e-7 |
    | 6,000 | 1.87e-7, 4.04e-7 | 1.56e-7, 2.02e-7 |

    Every other check passes in all 12 runs. The 2.07e-5 is one state and one set of random queries: the change does not touch the attention kernel, and the check compares that kernel with itself on 1 and on 5 rows. One text, one seed and six lengths cannot show that such a value never occurs without the change.
  - **The limit.** The attention sublayers' check now allows 1e-4 of the row's largest output; the DeltaNet sublayers, the expert layers, the feed-forward and the mixers keep 1e-5. With it the GPU test passes.
- The other GPU tests, run on the change one part after another: the Flash-Next model tests (checkpoints past the sparse attention's bound, the fused DeltaNet prefill, the padded prefill call, the checkpoint inside a padded call, the first run of a prompt), `tests/test_serve_gpu.py` and `tests/test_programs.py` pass.

**Speed** (a plain session without the MTP block, one run each, in the warm-up's order with the server's BEAM 2; served with the MTP block below):

| | 2,048-token prefill | Decode (no MTP) |
|---|---|---|
| Before | 1,281.5 ms (1,598 tok/s) | 31.52 ms a step |
| After | 1,279.4 ms (1,601 tok/s) | 31.41 ms a step |

**Served, with the MTP block** (`tools/pi_replay.py`, the user's pi session, 30 requests; llama-swap's command: `UD-Q4_K_XL`, `--draft-temperature 1`, 262,144; c18eae9 against the fix, each from its own saved programs, one server start a run, the two alternated):

| | Median tok/s | Mean | Range | Token-weighted | Accepted | Per request (median) | Tokens a cycle | Cycle | Per token |
|---|---|---|---|---|---|---|---|---|---|
| Before, seed 1000 | 56.4 | 56.4 | 43.1–76.3 | 51.9 | 56.9% | 63.1% | 3.78 | 72.6 ms | 19.2 ms |
| After, seed 1000 | 55.8 | 56.2 | 41.9–69.8 | 55.8 | 60.6% | 62.6% | 4.18 | 74.8 ms | 17.9 ms |
| Before, seed 2000 | 52.2 | 53.7 | 38.9–75.5 | 52.2 | 57.4% | 58.3% | 3.83 | 73.2 ms | 19.1 ms |
| After, seed 2000 | 56.1 | 55.5 | 42.2–73.2 | 55.9 | 61.2% | 61.7% | 4.15 | 74.2 ms | 17.9 ms |

- The fix resamples the replies: 10 and 11 of the 30 requests kept their length.
- Paired request by request over both seeds' 60 (after minus before, mean and 90% interval): acceptance +0.2 points (-2.1 to +2.4), the cycle +0.45 ms (-0.6 to +1.5), the decode rate +3.0% (-0.4 to +6.5). Without request 2: -0.2 points, +0.34 ms, +2.5% (-1.0 to +6.0).
- So no difference beyond about 2.5 points of acceptance or 1.5 ms a cycle. The replay cannot show a change of 1 point.
- The token-weighted rate's +7% comes mostly from request 2, the longest reply (7,739 and 4,005 tokens before). Its acceptance rose 11 points in both seeds, but that request alone ranges from 47% to 70% by seed ("Less glue in a pass"), so two seeds do not establish it.
- Greedy (temperature 0, a trace line per cycle): the texts part within a few tokens of most replies' start, 865 of 17,442 tokens shared. On the shared text 69.0% against 68.4% of about 860 drafts; overall 64.7% against 65.2%. Of the 14 cycles that started at the same token and accepted differently, 5 favoured the code before and 7 the fix.

**Not re-captured:** the golden records. Their calls never reach 33 rows, so they were captured on the kernel throughout, the first prompt included, and the fix leaves them as they were.

## 16. Start-up: programs kept between starts (2026-11-27)

A start of the server compiled for 22 minutes with every kernel's binary and every tuning result already in tinygrad's caches. The programs are now saved after that and loaded at the next start: the server is ready 65 s after it is launched, of which 40 s load the model. Nothing about the programs changes, and the outputs are the same bit for bit. It applies to every model the server runs, not only this one.

### Where a start went

One fixed-length prefill program (768 tokens), the first in a fresh process, timed by phase:

| Call | Seconds | Where |
|---|---|---|
| First: tinygrad runs the graph kernel by kernel | 57–58 | building the graph in Python 9; exporting it 26 (the whole graph 21, and about 5 for the 600 small realizes the model's code makes on its first call); scheduling 8; lowering the kernels in worker processes 8; command buffers 6 |
| Second: captures the program | 59 | exporting the graph again 21; lowering the 105 kernels the JIT tunes, one after another in the main process, about 30; memory plan and command buffers 2; the rest is building the graph |
| Third: runs it | 0.7–0.8 | |

- The compiler does not run in any of this: the time is tinygrad's Python (graph rewriting), paid twice per program.
- The second call took 76 s the first time, when the tuning (BEAM) of 66 of those kernels was not cached yet: 46 s of lowering, 16 of them the search.
- The server builds 31 programs. Seconds for both calls, from its log: the 2,048-token program and the one for up to 256 tokens 256 together, up to 512 tokens 143, up to 2,048 tokens 104, each of the five fixed lengths 110 to 112, the two decode programs 67, draft and verify 72, the copied block's verify 131, the fifteen restore programs 5. In all 1,346 s.

### What was built

`tinyllm.tg.programs` saves, in one file after the warm-up:

- **The captured programs** (tinygrad's `CapturedJit`: compiled calls, not yet linked to addresses).
- **What the first calls set on the model's objects:** the kernel chosen for each layer, weights re-viewed as packed bytes, caches and recurrent state (4,538 attributes). A later start must find the objects as the programs left them, for the code outside the programs (state checkpoints) and for a program built later.

The model is not in the file. Each buffer a program or one of those attributes holds is written in one of three ways (the server's session):

| Buffers | Count | Bytes | Written as | At load |
|---|---|---|---|---|
| Existed when the session was constructed (weights, the MTP block, state the constructor makes) | 1,835 | 87.4 GB | their place among the session's objects | bound to the buffer the new process loaded there |
| Made later and written by a program (attention caches, recurrent and convolution state) | 122 | 1.16 GB | their size | made new and zeroed, as the model makes them |
| Made later, only read (a rotation table, a program's constants) | 3 | 12.1 MB | their contents | copied back |

- **Which buffers a program writes** comes from tinygrad's own lowering: it knows each compiled kernel's output arguments before it merges the calls into command buffers, and tinyllm notes them there.
- **Objects that alias buffers from the host** are left alone: the session itself and the n-gram row reader. The reader's host buffer was made by the first write; it is now made when the session is constructed, so a loaded program and the reader hold the same one.
- **The key.** A file is valid for the model files (names, sizes, modification times), the session's settings, the sources of tinygrad and of `tinyllm/tg`, tinygrad's context variables, the environment variables that reach the kernels (`JITBEAM`, `DEV`, `TINYLLM_*`) and the device. Anything else builds the programs again and saves them beside the old ones; the four most recently used sessions are kept.
- **Where.** `tinyllm serve` keeps them under `~/.cache/tinyllm/programs` (`--program-cache DIR` or `TINYLLM_PROGRAM_CACHE`; `0` compiles at every start). The file is a pickle, so it is only read from a directory and a file that no other user can write, and it may only name tinygrad's and tinyllm's own classes.
- **Refusals.** If something a first call left cannot be written (a function, a large buffer no object holds) nothing is saved and the log says why; if a file does not fit the session it is not loaded. Either way the session builds its programs as before.
- **A load that fails for a passing reason rebuilds.** Seen once (2026-11-28): a start right after other GPU jobs had exited reported `programs not loaded: BlockingIOError: [Errno 11] Resource temporarily unavailable` and compiled everything again; the next start, two minutes later, loaded the same 33 programs in 60 s. `restore` treats every error alike and does not try again. Not fixed yet.

### Start-up times

From process start to ready, seconds:

| Session | Programs built | Programs loaded |
|---|---|---|
| Flash-Next `UD-Q4_K_XL`, the server's settings (2,048-token chunks, 4 MTP drafts, copied blocks) | 1,390 | 65 |
| Flash-Next `UD-Q4_K_XL`, 256-token chunks (the check's) | 644 | 47.6 |
| Qwen3.8-27B `UD-Q4_K_XL`, MTP | 150 | 23.8 |
| Qwen3.8-27B `UD-Q4_K_XL`, DFlash2 | 181 | 29.3 |

- **A loaded start of the server:** 40 s to load the model, 2.1 s to load the 31 programs (50 MB), 17 s to run each once. Saving them took 13 s.
- **The server behaves as before.** Started from loaded programs it passes the SDK's functional checks, and the agent benchmark shows the numbers of the built one: 1.94 to 2.20 s to the first token for steps that add 1,300 to 1,570 tokens, 40 to 56 tok/s decoding.
- **Stopping.** A server that built its programs took 57 s to exit after SIGTERM; one that loaded them takes 3.3 s.

With the padded calls of section 15 the server builds 33 programs: a 512-token prefill program (87 s) and the copy of the state a call keeps were added. That build took 1,451 s, ready after 1,495 s, and the file is 53 MB.

### Correctness

`tools/program_cache_check.py` runs a session twice in separate processes, on an empty program directory. The second process must build no program and produce the same numbers bit for bit: the logits after a prompt, plain decoding, the sampler's results of draft-and-verify cycles, a copied block's verify and the cycles after it, decoding sampled on the GPU, and a second prompt that resumes from a state checkpoint. It passes on Flash-Next `UD-Q4_K_XL` with its MTP block, on the 27B with its MTP block and with DFlash2, and on the small model on the CPU. Tests: `tests/test_programs.py` (the CPU run and the mechanism on a one-layer session in the suite, Flash-Next as a GPU test) and `tests/test_serve_gpu.py`, which starts the server twice and wants the SDK checks to pass with programs built and with programs loaded.

### Faster rebuilds (2026-11-27)

The first start after a change compiled for 1,451 s (33 programs). It now compiles for 867 s, and the programs are the same.

| Build | Seconds |
|---|---|
| Before | 1,451 |
| Tuned kernels lowered in worker processes | 1,187 |
| and programs of a function already captured, captured by their first call | 867 |

- **Tuned kernels in worker processes** (`tinyllm.tg.lowering`). tinygrad lowers a batch of kernels in its pool of worker processes unless one of them is to be tuned by BEAM search, which times its candidates on the device; then it lowers the whole batch in the main process, one kernel after another. A JIT with `JITBEAM` marks every generic kernel that way, so each program's 105 tuned kernels took about 30 s although their searches' results were on disk. A search whose result is on disk never touches the device, so those kernels now go to the pool, and tinygrad lowers in the main process only the ones whose search has to run. The capturing call of a 768-token program went from 59 to 37–39 s.
- **Captured by the first call** (`tinyllm.tg.programs.Program`). tinygrad's first call of a program runs the graph as it is, for what a function does once (weights it realizes, caches it makes); captured, those would run at every call. A program whose function another program has already been through, the same function at another length, has nothing left to do once. Its first call captures it: the eight other prefill programs and fourteen of the fifteen restore programs. A 768-token program is built in 50 s instead of 108, the 512-token one in 37 instead of 87, the one for up to 512 tokens in 65 instead of 140.
- **The check on that.** A capture records one linear per realize. If a first call records another number than the other program's capture did, it made something on the way; that is done by then, and the next call captures again. None did in the server's build. The warm-up now finishes the first program of each function before it calls the other lengths; calling every program once before any twice, as before, left nothing captured in time.
- **Where the 867 s go:** the 2,048-token program and the one for up to 256 tokens 211 (two calls each), the two decode programs 63, draft and verify 56, the copied block's verify 110, the restore programs 3, then one call each: up to 512 tokens 65, up to 2,048 tokens 52, and the six fixed lengths 37 to 54.
- **The same programs.** `tools/program_build_check.py` builds the 768-token program by its first call and again in two calls: logits and state are equal bit for bit. A session with 256-token chunks built this way reproduces every output of the build of that morning (prompts, plain and sampled decoding, cycles, a copied block, a resumed prompt) bit for bit.

Tried, not kept:

- **tinygrad's schedule cache on disk** (`SCACHE=2`). A second process finds the schedules of the first, 6 s less per program whose graph has not changed. Each code version adds about 300 MB to tinygrad's cache file, which nothing evicts. It stays off; setting `SCACHE=2` in the environment turns it on.
- **One realize for all the weights at load** instead of one per tensor: 26 s against 30 in the better of two runs and 60 in the other. The load is the disk's.

### What is left

- **The first start after a change still compiles for about 15 minutes.** Any edit under `tinyllm/tg`, another tinygrad, other settings or another model file makes a new key. What remains per program is single-threaded Python: building the graph 9 s, exporting it 22, scheduling it 9, twice for the first program of each function. Past that lies building the programs in several processes at once.
- **The model's load time varies.** It is 40 s when the previous large job has just released its memory, which is the case of a server stopped and started again. Twice it took 146 and 249 s, both right after the CPU test suite had run; I have not established why (tinygrad reads the file directly, so the suspect is the kernel finding 85 GB of memory for the GPU when free memory is fragmented).
- **Loading the model is most of a start:** about 40 s of the 65 for Flash-Next's 85 GB.
- **`tinyllm bench` and the check tools** build their programs at every run; only the server and `tools/program_cache_check.py` use the program directory.

## 17. Past the native context: YaRN (2026-12-03)

`tinyllm serve` takes a `--ctx` above the model's own context (262,144, the file's `context_length`) with `--yarn dynamic` or `--yarn fixed`, as llama.cpp (`--rope-scaling yarn`), Gufo (`--enable-yarn`) and the other engines on this machine do. Without `--yarn` such a `--ctx` is refused with that hint. Code: `tinyllm/tg/yarn.py`; checks: `tools/yarn_check.py`, `tools/yarn_needle.py`, `tests/test_yarn.py`.

### What was built

- **The rotation.** YaRN (Peng et al., 2023) stretches rotary positions by a factor s. For Qwen3.8 (64 rotary dimensions of 256, base 10,000,000, native 262,144):
  - pairs 0–13 keep their frequency, 14–22 blend, 23–31 turn s times slower;
  - cos and sin grow by 0.1 ln s + 1, so q·k grows by its square.

  tinygrad's `precompute_freqs_cis` computes that table from a `YaRNConfig` as Hugging Face does, and llama.cpp and Gufo compute the same. Every rotation of the model reads that one table: attention's queries and keys, the sparse attention's indexer (its queries and block keys) and the MTP block.
- **`fixed`** (llama.cpp's way): one factor, context / 262,144, for every position of every request. Qwen3.8's files carry no `rope.scaling` keys, and tinygrad caps the context at the file's, so `yarn.loading` amends the keys as tinygrad reads them. The original context is pinned to the native one; left alone, tinygrad would take the raised context for it.
- **`dynamic`** (Gufo's way since October 30, 2026):
  - **The factor:** a conversation keeps the native rotation while it fits 262,144 positions, then takes the smallest whole factor that covers it (2 up to 524,288), at most context / 262,144.
  - **When it changes:** the runner sets the reach to the prompt's length before running it, so a long prompt runs at its factor from its first call. Decoding past 262,144 changes the factor in the middle of the answer.
  - **A change** (`yarn.Rotation`) computes the table again and writes it over the old one in place. The compiled programs keep reading the same buffer, so one set of saved programs serves every factor. Then every cached key is rotated again: each attention layer's keys (half), the indexer's block keys (float32) and the MTP block's keys, over the whole cache, because the runner may resume from cache positions past the session's.
  - **What a change leaves:** whatever the old factor computed from those keys stays as it was: values, the later layers' inputs, the DeltaNet state. Gufo does the same. Each change rounds the cached keys to half once more.
  - **Going back:** a conversation back under 262,144 (another request) returns to factor 1, and the native table comes back bit for bit.
- **Programs:** the mode and the native context are part of the saved programs' key. A server at a new context builds its programs once (at 524,288: 1,261 s dynamic, 1,082 s fixed), then loads them (ready in 155 s, 19 s of it the programs).
- **Oracle:** `tinyllm oracle capture --yarn fixed|dynamic`. `oracle reference` gives llama.cpp the same factor for a fixed record. A dynamic record of prompts within 262,144 is compared with llama.cpp at the native rotation; past that there is no llama.cpp counterpart, since llama.cpp keeps one factor for the whole server.

### Correctness

**The mechanism** (`tools/yarn_check.py`, the native context lowered to 1,024 so that short prompts cross it; P is 2,969 tokens of tinyllm's source, A is `fixed` at factor 3, B is `dynamic` at the same context):

| Check | 0.8B `Q8_0` | Flash-Next `UD-IQ4_XS` |
|---|---|---|
| B runs P in one call at factor 3: logits against A's, end of P and 16 steps | bit for bit | bit for bit |
| B runs 896 tokens at factor 1, then the rest: first attention layer's keys against those written at factor 3 | 1.00 last place | 1.00 last place |
| the same: the indexer's block keys | (no indexer) | 1.4e-7 of the largest |
| the same: mean KL against A, keys rotated again / left as they were | 1.13e-3 / 4.99e-3 | 9.93e-3 / 1.41e-2 |
| a 200-token prompt again after six factor changes | bit for bit, factor 1 | bit for bit, factor 1 |
| time per factor change (context 3,072) | 38 ms | 271 ms |

The rotation of the cached keys is exact. The logits after a factor change stay away from A's by what the first 896 tokens computed at factor 1 apart from the keys' rotation. That residue is larger on Flash-Next; its DeltaNet layers (three in four) carrying state computed at factor 1 is the likely reason, not measured.

**Against llama.cpp b12675 on the CPU** (golden prompts, 16 greedy steps each; `fixed`; llama.cpp with `--rope-scaling yarn --rope-scale s --yarn-orig-ctx` the native context):

| Record | Positions | Same top token, llama.cpp with YaRN | Mean / max log-prob difference | Same top token, llama.cpp without | Mean / max |
|---|---|---|---|---|---|
| 0.8B `Q8_0`, factor 4 (context 1,048,576) | 96 | 96 | 0.015 / 0.14 | 95 | 0.042 / 1.08 |
| 0.8B, factor 4 over a native context lowered to 1,024 | 112 | 111 | 0.014 / 0.10 | 109 | 0.054 / 1.12 |
| Flash-Next `UD-IQ4_XS`, factor 2 (524,288) | 112 | 109 | 0.034 / 0.41 | 110 | 0.034 / 0.21 |
| Flash-Next, factor 4 (1,048,576) | 112 | 111 | 0.045 / 0.47 | 109 | 0.038 / 0.41 |
| Flash-Next, factor 4 over 1,024 | 112 | 110 | 0.035 / 0.39 | 111 | 0.039 / 0.37 |

The native records agree at 96 / 96, 0.014 (0.8B) and 108–110 / 112, about 0.04 (Flash-Next).

- **The 0.8B:** its YaRN agrees with llama.cpp's as its native records do, and clearly better than with llama.cpp's native rotation. Position by position, what YaRN changes in the two engines matches: YaRN shifts each token's log-probability by 0.035–0.044 on average in each, those shifts correlate at 0.96, and they differ by 0.015–0.017.
- **Flash-Next:** on these prompts the comparison cannot see YaRN. It moves Flash-Next's log-probabilities by 0.03–0.05 in either engine, even with the native context lowered to 1,024. That is the size of the two engines' own difference on this model. Position by position the shifts do not correlate (0.07–0.22).
  - **Not the context:** changing the context alone (4,096 or 8,192 against 1,048,576, native rotation) changes no number in either engine.
  - **Probably the router:** it picks 10 of 512 experts, and small differences change that pick, so a small change lands differently in each engine. A session's first run of a prompt differed from its later runs by KL 1.7e-2 before the fix in "A session's first prompt" (below).
  - **Unexplained:** llama.cpp's shift is about 1.5 times tinyllm's in all three Flash-Next runs (0.040 against 0.028, 0.038 against 0.025, 0.047 against 0.030), while on the 0.8B the two are level.
  - **What that leaves:** Flash-Next uses the same table as the 0.8B, and its kernels take it as any other input. That rests on reading the code: the keys and block keys are checked against keys rotated directly (above), but the query kernel's rotation with a stretched table has no check of its own. With YaRN its records agree with llama.cpp's at the level of its native records (109–111 / 112). A mismatch could hide only below the two engines' own difference on this model.
  - **Still to do:** a comparison at depth, where YaRN matters: a prompt past 262,144 against llama.cpp with and without it. On the CPU each of those prefills takes about 35–50 minutes.

**Needles past the native context** (`tools/yarn_needle.py`; source code of llama.cpp with passphrases planted in comments; greedy, thinking off; Flash-Next `UD-IQ4_XS`):

| Server | Turn 1 (two passphrases) | Turn 2 (adds a third; reuses turn 1) |
|---|---|---|
| `--ctx 524288 --yarn dynamic`, programs built | 162,771 tokens, factor 1: both, in order | 341,139 tokens (162,560 reused), factor 1 → 2: all three, in order |
| the same, programs loaded | the same answer | the same answer, the same cycles |
| `--ctx 524288 --yarn fixed`, programs built | the same, factor 2 | the same, factor 2 |

**Decoding across 262,144** (a 262,048-token prompt, 247,296 of it reused, then 700 greedy tokens with MTP drafts). On the dynamic server the factor changed after about 96 tokens of the answer, and the 13 layers' keys, the MTP block's among them, were rotated again in 1.75 s. The fixed server runs the same request at factor 2 throughout, so it shows what the text alone does to the drafts. Both answers walk through the same file and stay on topic to the end. MTP drafts accepted:

| Window (positions past 262,144) | Dynamic: accepted | Fixed, factor 2 throughout |
|---|---|---|
| −94 to −19 | 62 / 75 (83%) | 62 / 78 (79%) |
| −3 to +48 | 25 / 55 (45%) | 23 / 66 (35%) |
| +55 to +315 | 183 / 279 (66%) | 199 / 320 (62%) |
| +323 to +618 | 160 / 215 (74%) | 203 / 275 (74%) |
| tokens a cycle, before / after | 5.13 / 5.09 | 5.13 / 4.42 |

The dip after 262,144 comes with the text, a stretch the server without a factor change drafts worse still. Dynamic drafting after the change is level with or above fixed drafting in every window.

**With `--yarn` off,** nothing changes: `tinyllm oracle check` of the stored AMD records of the 0.8B (`Q8_0`, `UD-Q4_K_XL`) and of `UD-IQ4_XS` reports a largest logit difference of 0.0000. A dynamic capture at 1,048,576 positions, factor 1, reproduced the stored `UD-IQ4_XS` record (captured at a 4,096 context) at every one of its 112 positions.

**The GPU tests on this branch** (`pytest -m gpu`, 64 tests, run in parts one after another): 62 pass, the 11 stored AMD records among them, and the Flash-Next model tests, the saved-programs tests and the server's check. The kernel list's `linear-rows` and `q8-repack` fail as they do on main: the harness passes `--quick` to `linear_rows_check.py` and `q8_repack_check.py`, which do not take it, so neither check ran. Run directly with `--no-timing`, both pass (`linear_rows` within 0 of the largest output at 2 to 15 rows, `q8_repack` bit for bit).

**A session's first run differs** (found here, YaRN aside). On Flash-Next, a session's first run of a prompt differs from its later runs of the same prompt: mean KL 1.7e-2 over 17 positions, largest logit difference 3.9, factor 1 throughout. The later runs are equal bit for bit, and on the 0.8B the first run is too. The cause, found after this section was written, is in "A session's first prompt" (section 15): tinygrad turned the fp16 kernel of the DeltaNet alpha/beta layers off at the first symbolic call above 32 rows, the first run was the accurate one, and served requests ran on the rounded product until the fix.

### Speed and memory

| Flash-Next `UD-IQ4_XS`, programs loaded | GPU memory (GTT) | Memory left of 123 GB |
|---|---|---|
| native 262,144 (section 4) | 82.5 GiB | 32.5 GiB |
| `--ctx 524288 --yarn dynamic` | 93.4 GiB | 20.7 GiB (19.7 lowest, serving the needles) |
| `--ctx 524288 --yarn fixed`, programs built | 93.4 GiB | 16.1 GiB (dynamic, programs built: 16.5) |

- **Per position:** 43.6 KiB of GPU memory. The caches take about 30.5 KiB: K/V of 13 layers (the MTP block's included) 26 KiB, the indexer's raw keys 3 KiB, its block keys 1.5 KiB. The rest is probably the buffers the programs size by the context, such as each prefill program's indexer scores (rows × context / 4 floats: 1 GiB for the 2,048-row program at 524,288). That is an estimate, not measured. Gufo measured 27.5 KiB.
- **What fits:** `UD-IQ4_XS` serves 524,288 (factor 2). At 786,432 it would leave about 10 GiB with its programs loaded and under 6 while building them, below the 10 GiB floor its first starts are guarded with. `UD-Q4_K_XL`, with 11.7 GiB left at 262,144 after its build, has no room past the native context. Neither was tried.
- **Prefill:** turn 1 of the needles, 162,771 tokens from position 0, at 1,153–1,165 tok/s (dynamic at factor 1, fixed at 2). Turn 2, 178,579 tokens from position 162,560 to 341,139, at 882–894 tok/s, the dynamic server's factor change included. Gufo: 1,137 tok/s over a 309,326-token prompt (dynamic, `UD-Q4_K_XL`); 493 tok/s over 585,454 tokens at a fixed 2.5.
- **Decode:** over the 700 tokens across 262,144, 48.0 tok/s on the dynamic server and 50.6 on the fixed one. One run each, on answers that are alike but not identical. The needles' answers (18 and 27 tokens) are too short to compare.
- **A factor change:** 0.7–1.9 s at 524,288, once for each conversation that crosses 262,144 and once each time the session goes back under it.

### Limits

- **One factor at a time.** The server holds one conversation, so it has one factor. A short side request between the turns of a conversation past 262,144 turns it back to 1 and the next turn to 2, each change taking the time above and rounding the cached keys once more. Gufo runs sessions at different factors side by side.
- **Tables past about 1,046,528 positions.** Their table is more than the 256 MiB the program file keeps a buffer's contents for, so such a server would build its programs at every start. Not tried; Flash-Next does not fit there.
- **A DFlash2 drafter** (the 27B) builds its own rotary table, long enough for a raised context but native: past 262,144 it drafts at the native rotation while the model verifies at the stretched one. The output is the model's either way. What that does to its acceptance was not measured.
- **Not run:** the 27B with `--yarn` (it takes tinygrad's attention, as the 0.8B does); Flash-Next `UD-Q4_K_XL` with `--yarn`; a short side request between two turns of a conversation past 262,144, through the server; the comparison with llama.cpp at depth.
