# Qwen4-35B-A3B on code of its own

Status: 2026-12-05. Qwen4-35B-A3B's support (docs/05, steps Q0–Q7) rebuilt on a new branch from main, so that no
code another model runs was changed for it.

Branch `qwen4`, the first port, was deleted on 2026-12-05 (last commit `411fff8`, never pushed): the commits this
document and docs/05 cite from it are on no branch any more and go when git prunes unreachable commits.

## 1. Why

The first port (branch `qwen4`) changed files that every model runs, and Qwen3.8-Flash-Next's output moved. Its golden
records did not show it, because they do not run those paths. Two of the changes reached paths Flash-Next runs:

- **BF16 and F16 layers on the tiled prefill kernel (`0ad395d`).** Only Qwen4's layers were meant to take it.
- **The sparse attention's two-level selection (`78da2f6`).** Calls of a few rows (decode, drafts, the verify) took it
  whenever the block-key buffer held more than 8,192 blocks. That buffer is sized by the configured context, so
  Flash-Next at 262,144 positions took it too.

The agent bench's greedy requests on Flash-Next differed from main's (docs/05 section 16). The draft head's special
rows and the MTP settings had changed too, and which change moved the output was not narrowed to one commit.

The rule since: each model is separate. Code that works is reused but never changed. Where Qwen4 needs something
else, it gets its own copy under its own path.

## 2. Layout

Everything Qwen4 needs is in `src/tinyllm/qwen4/`. The one change to an existing file is the dispatch in
`tinyllm.server.serve.main`:

```python
    from tinyllm import qwen4

    if qwen4.handles(path):  # Qwen4-35B-A3B runs on code of its own (tinyllm.qwen4); every other model on this
        return qwen4.run(args, path)
```

`handles` reads the GGUF header and accepts architecture `qwen4exp` at width 2,048. Qwen3.8-Flash-Next is the same
architecture at 2,560. Of the 46 GGUFs on this machine it accepts the two Qwen4 first shards only. It imports no
tinygrad and none of the package's other modules. For every other model it costs one more header read before
`architecture(path)` reads it again: 0.13 s a file on average over the 46.

| Module | What it is |
|---|---|
| `qwen4/__init__.py` | `handles`, `run` |
| `qwen4/serve.py` | `tinyllm serve` for Qwen4: main's flow, with its runner, tokenizer and settings (chunk 2,048, BEAM 2, 2 MTP drafts, copied blocks of 15, chains continued by 3, native context 1,048,576), no GC during load and warm-up, programs in `<programs dir>-qwen4` |
| `qwen4/runner.py` | `Qwen4Runner(UpstreamRunner)`: `__init__` with `Qwen4Session`; `warmup` links loaded programs of the other prefill lengths instead of running them |
| `qwen4/oracle.py` | `python -m tinyllm.qwen4.oracle capture / check`: tinyllm's records and comparison on `Qwen4Session` |
| `qwen4/chat.py` | the official chat encoder (was `frontend/qwen4.py`) |
| `qwen4/tg/session.py` | `Qwen4Session(UpstreamSession)`: loading (fused weights, tensors realized together, the in-file MTP block, `adopt`), the rotary table, checkpoint slots, speculative set-up (98,304-row Q4 draft head, the verify's reach), forced verifies without copied blocks |
| `qwen4/tg/mtp.py`, `speculative.py`, `fused.py`, `shard.py`, `tokenizer.py` | the MTP stream block and draft head, `SpecDelta` and buffer allocation, the fused-weight split, one-call realization, the `qwen4` pre-tokenizer and the encoder's prompts as the server's template |
| `qwen4/tg/kernels/gemm.py`, `moe_mm.py` | copies of main's, with BF16/F16 tiles and Q6_K experts |
| `qwen4/tg/kernels/qsa.py`, `hc.py`, `deltafuse.py` | the functions of main's modules that call the changed gemm or select (`_attention`, `select`, `mix`, the gated residual's prefill, `prefill`), the rest imported from main |
| `qwen4/tg/kernels/hook.py` | how Qwen4's modules reach the copies |

**How the copies are reached.** At load, `adopt` gives the model's and the MTP block's modules Qwen4 subclasses:
`TransformerBlock` → `Attention`, `GatedDeltaNetBlock` → `Delta`, `GatedResidual`, `ExpertWeights` → `Experts`. Each
override takes Qwen4's path where main's hook would take its own, and otherwise calls `super()`, which reaches main's
hook unchanged. BF16 and F16 linear layers get the kernel name `qwen4_dense`, registered in main's hook table at
load. The speculative blocks are `SpecDelta(SpecDeltaNetBlock, Delta)` and `StreamMTP(StreamMTPBlock, Attention)`.

**What Qwen4 shares with main at run time.** Main's hook table (one entry added at Qwen4's load) and the state main's
hc module keeps between calls. A server holds one model, so this crosses nothing. Qwen4's GPU tests run in their
own pytest invocation for the same reason.

**The program sets.** A set's key hashes `src/tinyllm/tg`, so other models' saved sets keep their keys. Qwen4's key
also hashes `src/tinyllm/qwen4`, so a Qwen4 edit rebuilds only Qwen4's sets. They are kept in
`<programs dir>-qwen4`, because main's directory keeps four sets and Qwen4's two would evict other models'.

## 3. Not carried over

These were on branch `qwen4` and changed code other models run. Each would need the user's approval:

- **Start-up speedups for every model:**
  - GC off during load and warm-up;
  - tensors realized together;
  - loaded programs linked instead of run;
  - the rotary table made in the constructor.
  Qwen4 has them in its own copies.
- **`KEPT = 6`.** Qwen4 uses its own directory instead.
- **The qwen4exp memory layout in `tinyllm.models.spec` (`tinyllm inspect`).**
- **`{% generation %}` in the GGUF template engine.** Qwen4 serves through its encoder, not the GGUF template.
- **The `--qwen4` options in tools.** Qwen4 has its own copies: `tools/qwen4_prefill_kernel_check.py`,
  `qwen4_qsa_check.py` and `qwen4_moe_mm_check.py`.
- **`tinyllm bench`, `tinyllm inspect`, `profile_step`, `context_bench`, `spec_check` and `verify_rows_check`.** These
  run main's session. On a Qwen4 file they do not run Qwen4's code: measure Qwen4 through its server.
- **DFlash2 and an MTP file of its own for Qwen4.** Qwen4 drafts with the block in its own file.

## 4. Proof

**The diff.** Against main, the only existing file changed is `src/tinyllm/server/serve.py`, with the 4 lines above.
Every other file is new: the package, `tools/qwen4_*.py`, `tests/test_qwen4_*.py`, `tests/golden/qwen4/` and this
document. Main's golden test collects `tests/golden/*.amd.json` only, so it never runs Qwen4's records on main's
session.

**Other models, served from this branch and from main.** Each was served with the quick SDK check and the agent bench
(`tools/agent_bench.py`: 8 greedy requests, prompts of 4.4k–18.7k tokens). Their request lines match main's in every
logged count: prompt, cached, output and copied tokens, cycles and accepted drafts.

| Model | Programs on this branch | Request lines | Decode, per-request median |
|---|---|---|---|
| Qwen3.8-Flash-Next UD-Q4_K_XL | main's saved set loaded (ready 18.2 s) | identical to main's | 57.4 tok/s (main 57.0) |
| Qwen3.8-27B UD-Q8_K_XL | the set main built just before, loaded (5.4 s) | identical | 19.55 tok/s (main 19.55) |
| Qwen3.8-27B UD-Q4_K_XL | the set main built just before, loaded (4.6 s) | identical | 29.8 tok/s (main 29.85) |

A saved set loads only when its key matches, so other models' program keys are unchanged.

**Qwen4 runs its own code, never the originals.** `tools/qwen4_route_check.py` ran both files at 1,048,576 positions:

- the warm-up, which builds every program: prefill chunks, partial and fixed-length calls, decode, draft-and-verify,
  longer chains, the copied block, restores and padded calls;
- then a 6,963-token prompt, 8 decoded tokens, 8 cycles and a copied block.

Main's originals of what Qwen4 copied were made to raise if called, and none was reached. Every copy was called
(UD-Q4_K_XL; UD-Q8_K_XL the same but `hook._dense` 7,517 and `gemm.blocked_linear` 1,342):

| Copy | Calls |
|---|---|
| `hook._dense` | 604 |
| `gemm.tiled_type` | 2,786 |
| `gemm.blocked_linear` | 1,320 |
| `qsa._attention`, `qsa.select` | 277 each |
| `hc.call`, `hc.mix` | 1,219 each |
| `deltafuse.prefill` | 330 |
| `moe_mm.grouped_linear` | 848 |
| `moe_mm.moe_forward` | 684 |

No module was left on a class Qwen4 replaces, and no BF16 or F16 layer on main's "dense" kernel. `adopt` gave:

- 10 `Attention`;
- 30 `Delta` (then `SpecDelta`);
- 84 `GatedResidual`;
- 123 `Experts`;
- 24 BF16/F16 layers (368 in UD-Q8_K_XL).

**Qwen4 as before.** Both files through the server, a first start (builds its programs, about 13 minutes) and a
second (loads them, serves 25 s after launch). All four runs give request lines identical to the old branch's:
`13d22c5` for UD-Q4_K_XL, the new start code for UD-Q8_K_XL. Second starts, per-request medians:

| File | Prefill | Decode | Old branch |
|---|---|---|---|
| UD-Q4_K_XL | 2,164 tok/s | 83.0 tok/s | 2,191 / 83.1 |
| UD-Q8_K_XL | 1,939 tok/s | 55.6 tok/s | 1,928 / 55.1 |

On UD-Q4_K_XL the full SDK check (`tools/openai_sdk_check.py`: stream, reasoning, stop, seed, tools, concurrent,
speed) passes as on the old branch: the chat prompts reach the engine as the encoder's tokens (`Prompt`).

Qwen4's golden records pass on its own session (`python -m tinyllm.qwen4.oracle check`). So do its kernel checks:

- BF16 and F16 prefill at full size, which runs the tiled kernel;
- the sparse attention selection, with two levels past 1,000 blocks too;
- Q6_K and Q4_K grouped experts.

The CPU tests pass, with Qwen4's own:

- the chat encoder's official goldens;
- the fused-weight split;
- one-call realization;
- the draft head;
- the dispatch over synthetic headers and the local files;
- `tinyllm serve` → `qwen4.run` → `tinyllm.qwen4.serve.main`.
