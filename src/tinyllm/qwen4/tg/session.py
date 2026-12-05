"""Qwen4-35B-A3B's session: `tinyllm.tg.upstream.UpstreamSession` with Qwen4's loading, kernel paths and MTP block.

The session's methods are `UpstreamSession`'s, reused as they are, but for those Qwen4 needs otherwise; each is a
copy of that method with Qwen4's changes, so no other model's session changes:

  __init__            the file's fused weights split as tinygrad reads them (`tinyllm.qwen4.tg.fused`), its tensors
                      realized together (`tinyllm.qwen4.tg.shard`), the MTP block from the model's own file
                      (`tinyllm.qwen4.tg.mtp`), Qwen4's kernel paths given to its modules before any call
                      (`tinyllm.qwen4.tg.kernels.hook.adopt`), the rotary table made before the programs are saved or
                      restored (`_rope_table`), the weights made once realized together, and Qwen4's sources in
                      the programs' key (a session's saved programs hold kernels of this package)
  _init_speculative   Qwen4's DeltaNet blocks and draft head, its verify buffers made together, and a refusal of
                      verifies shorter than the convolution's reach
  _slot               the checkpoint slots realized together
  _checkpointable     Qwen4's block classes among the attention blocks whose state needs no copy
  speculate           a forced verify count verifies the MTP block's drafts, never a copied block (`_copy_source`)
  tokenizer           tinygrad's tokenizer for Qwen4's pre-tokenizer (`tinyllm.qwen4.tg.tokenizer`)

A DFlash2 drafter and an MTP block in a file of its own are not Qwen4's: the session refuses them.
"""

from __future__ import annotations

import functools
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from tinygrad import Tensor, UOp, dtypes
from tinygrad.llm.gguf import GGUFPackedTable
from tinygrad.llm.model import GatedDeltaNetBlock, Transformer, TransformerBlock, precompute_freqs_cis

import tinyllm.qwen4
from tinyllm.qwen4.tg import fused as q4_fused
from tinyllm.qwen4.tg import mtp as q4_mtp
from tinyllm.qwen4.tg import shard as q4_shard
from tinyllm.qwen4.tg import speculative as q4_spec
from tinyllm.qwen4.tg import tokenizer as q4_tokenizer
from tinyllm.qwen4.tg.kernels import hook as q4_hook
from tinyllm.tg import default_device, set_polling_wait
from tinyllm.tg import kernels as tl_kernels
from tinyllm.tg import lowering as tl_lowering
from tinyllm.tg import ngram as tl_ngram
from tinyllm.tg import programs as tl_programs
from tinyllm.tg import speculative as spec
from tinyllm.tg import yarn as tl_yarn
from tinyllm.tg.sampler import OUTPUT, PARAMS
from tinyllm.tg.upstream import (
    DRAFT_HEAD_ENV,
    DRAFT_TEMPERATURE,
    EXTEND_GATE,
    PARTIAL_SIZES,
    SMALL_CHUNK,
    STATIC_CHUNKS_ENV,
    STATIC_SIZES,
    STATIC_SIZES_ENV,
    UpstreamSession,
    _LogitsTransformer,
    _mapped,
)

# Qwen4 drafts with the first 98,304 rows of its head, as Gufo does (TINYLLM_DRAFT_HEAD overrides it)
DRAFT_HEAD = "q4:98304"


def _sources_hash() -> str:
    """A hash of this package's sources: the saved programs' key covers `tinyllm/tg` (`tinyllm.tg.programs`), and
    Qwen4's sessions build kernels from here too."""
    return tl_programs._tree_hash(Path(tinyllm.qwen4.__file__).parent)


class Qwen4Session(UpstreamSession):
    def __init__(
        self,
        model_path: str | Path,
        max_context: int = 4096,
        rows: int = 1,
        chunk: int = 32,
        logits: bool = False,
        realize: bool | None = None,
        polling_wait: bool = True,
        kernels: bool | None = None,
        static_chunks: bool | None = None,
        speculative: int = 0,
        drafter: str | Path | None = None,
        checkpoints: int = 0,
        small_chunk: int | None = None,
        mtp_path: str | Path | None = None,
        copy: int = 0,
        programs: str | Path | None = None,
        extend: int = 0,
        yarn: tl_yarn.Scaling | None = None,
    ) -> None:
        if drafter is not None:
            raise ValueError("Qwen4-35B-A3B has no DFlash2 drafter in tinyllm: it drafts with its MTP block")
        if mtp_path is not None:
            raise ValueError("Qwen4-35B-A3B's MTP block is in the model's own file")
        self.rows, self.chunk, self.logits = rows, chunk, logits
        # positions past the model's native context (tinyllm.tg.yarn): None holds at most the native context
        self.yarn = yarn
        # the compiled programs, kept in the directory `programs` between starts (tinyllm.tg.programs); None
        # builds them at every start. The session itself and the n-gram row reader alias buffers from the host:
        # they create those here, in the constructor, and their attributes are not saved
        self.programs = tl_programs.Programs(
            self,
            Path(programs).expanduser() if programs else None,
            (UpstreamSession, tl_ngram.FileRows, GGUFPackedTable),
        )
        jit = self.programs.jit
        tl_lowering.install()  # a program's tuned kernels are lowered in worker processes
        # drafts of a block copied from earlier text (0: none): its verify runs copy + 1 rows on the matrix cores
        if copy and (copy + 1) % 16:
            raise ValueError(f"a copied block's verify needs a multiple of 16 rows, not {copy + 1}")
        self._copy_request = copy
        self._extend_request = extend  # drafts a confident chain continues by (MTP block, two programs a cycle)
        self._forced_verify = False  # `speculate` was given a verify count (`_copy_source`)
        set_polling_wait(polling_wait)
        # tinyllm's own kernels (tinyllm.tg.kernels); TINYLLM_KERNELS selects them, "none" keeps tinygrad's paths
        if kernels is None or kernels:
            tl_kernels.install(tl_kernels.requested() if kernels is None else tl_kernels.KERNELS)
        self.kernels = tl_kernels.installed()
        start = time.perf_counter()
        # off the AMD kernel path upstream re-decodes the packed weights on every call unless they are realized
        if realize is None:
            realize = not default_device().startswith("AMD")
        self.mtp: Any = None  # the MTP block, when it drafts
        self.dflash: Any = None
        # the file's keys amended for YaRN, its fused weights split, and its tensors realized together, as tinygrad
        # reads them
        with tl_yarn.loading(yarn, max_context), q4_fused.loading(), q4_shard.loading():
            if speculative:
                if not logits or rows != 1:
                    raise ValueError("speculative decoding needs a one-row session in logits mode")
                self.model, self.kv, self.mtp = q4_mtp.load(str(model_path), max_context, realize)
                if self.mtp is None:
                    raise ValueError(f"{model_path} has no MTP block to draft with")
            else:
                self.model, self.kv = Transformer.from_gguf(str(model_path), max_context, realize=realize)
        # before any call: the hook chooses a layer's kernel at its first call, and the blocks' classes route them
        self.adopted = q4_hook.adopt(self.model, self.mtp)
        drafting = self.mtp is not None
        self.speculative = speculative if drafting else 0  # K, the drafts per cycle
        forward = self._prefill_mtp if self.mtp is not None else None
        if logits:
            self.model.__class__ = _LogitsTransformer
            self.model.prefill_jit = jit("prefill", forward or self.model.forward)
            self.model.rollout_jit = jit("decode", self.model.forward)
            self._sample_jit = jit("decode sampled", self._sampled_forward)  # decode with the sampler in the program
        # full prefill chunks through a program compiled for exactly `chunk` tokens: with a symbolic token count
        # tinygrad gives elementwise kernels no workgroup, which makes the FFN gate several times slower
        if static_chunks is None:  # on by default where tinyllm's kernels run; the CPU only serves tests
            setting = os.environ.get(STATIC_CHUNKS_ENV)
            static_chunks = default_device().startswith("AMD") if setting is None else setting not in ("", "0")
        static = static_chunks and chunk > 1
        # with an MTP block, fixed-length programs take a count of real rows and may be padded (`_prefill_padded`)
        self.pads = self.mtp is not None and bool(static) and chunk > 2 * SMALL_CHUNK
        self.pad_last = True  # False: plan a prompt's last stretch as two calls all the same (to compare the two)
        fixed = self._prefill_padded if self.pads else forward or self.model.forward
        self._static_jit = jit(f"prefill {chunk}", fixed) if static else None
        self.static_chunks = self._static_jit is not None
        # fixed-length programs for the shorter calls on the checkpoint grid, by length (the full chunk's among them)
        lengths: tuple[int, ...] = ()
        if self._static_jit is not None and chunk > 2 * SMALL_CHUNK:
            setting = os.environ.get(STATIC_SIZES_ENV)
            if setting is None:
                lengths = tuple(n for n in STATIC_SIZES if n < chunk)
            else:
                lengths = tuple(int(n) for n in setting.split(",") if n.strip() and 0 < int(n) < chunk)
        self.static_sizes = lengths
        # the same function at other lengths: once the full chunk's program is captured, each of these is captured
        # by its first call (tinyllm.tg.programs.Program), as are the later partial and restore programs below
        self._static: dict[int, Any] = {n: jit(f"prefill {n}", fixed, self._static_jit) for n in lengths}
        if self._static_jit is not None:
            self._static[chunk] = self._static_jit
        # with large chunks, calls shorter than a chunk (the rest of a prompt) go to programs compiled for at most
        # 256 and 512 tokens (`small_chunk` names the only such program instead; 0: none)
        if small_chunk is None:
            sizes = tuple(n for n in PARTIAL_SIZES if n < chunk) if chunk > 2 * SMALL_CHUNK else ()
        else:
            sizes = (small_chunk,) if 0 < small_chunk < chunk else ()
        self.partial_sizes = sizes
        # the smallest: also the grid of the checkpoints taken before a prompt's last call (`prefill`)
        self.small_chunk = sizes[0] if sizes else 0
        self._partial: list[tuple[int, Any, Any]] = []
        for i, n in enumerate(sizes):
            program = jit(f"prefill up to {n}", forward or self.model.forward, self._partial[0][1] if i else None)
            self._partial.append((n, program, UOp.variable("toks_small" if i == 0 else f"toks_{n}", 1, n)))
        if logits and self._partial:  # the program for up to a whole chunk: that function too
            self.model.prefill_jit.like = self._partial[0][1]
        self.load_seconds = time.perf_counter() - start
        self.max_context = int(self.model.max_context)
        self.vocab_size = int(self.model.config.vocab_size)
        self._v_pos = UOp.variable("start_pos", 0, self.max_context - 1)
        self._v_toks = UOp.variable("toks", 1, chunk)
        self._temp = Tensor([0.0])
        self._sampled: Any = None  # device tensor holding the ids sampled by the last call (sample mode)
        self._decode_in: Any = None  # logits mode: realized (rows, 1) input that each decode step overwrites
        self._logits_host: dict[int, Any] = {}  # logits mode: per output size, the host array outputs are copied into
        # per fixed call length, the mapped input buffers of a prefill's calls (`_call_inputs`), the i-th call's i-th
        self._inputs: dict[int, list[tuple[Any, Any, Any, Any]]] = {}
        self._input_ids: set[int] = set()  # the tensors among them, which go into a program as they are
        self._io: Any = None  # logits mode: `decode_sampled`'s mapped input and output (tensor, host view) pairs
        self._sampled_host: Any = None
        # logits mode: hand out that array itself, overwritten by the next call (for a caller that is done with the
        # logits by then, such as the engine); otherwise each call returns its own copy
        self.reuse_logits = False
        self.pos = 0
        self.trace: list[Any] = []
        # `dynamic` YaRN: the factor follows the positions held (tinyllm.tg.yarn.Rotation); `yarn_reach` is where the
        # prompt being run ends, which the runner sets before running it (0: the positions of each call)
        cfg = self.model.config
        self._rotation = (
            tl_yarn.Rotation(yarn, self.max_context, cfg.rope_dim, cfg.rope_theta, self._attention_blocks)
            if yarn is not None and yarn.mode == "dynamic"
            else None
        )
        self.yarn_reach = 0
        # the n-gram embedding (tinygrad's PLELayer): each position's rows are copied out of the table on the host
        # before the call that reads them, from the ids fed up to there (`_feed_ple`)
        ple = self.model.config.ple
        self._ple: Any = self.model.blk[ple.layer].ple if ple is not None else None
        if self._ple is not None:
            # rows read by tinyllm, not through tinygrad's huge-page mapping, into a buffer made here
            tl_ngram.install(self._ple, self._ple.max_context + self.chunk)
        self._history: list[int] = []  # with an n-gram embedding: the ids at positions 0..pos
        self._prefetcher: Any = None  # a thread reading the next prefill call's n-gram rows (`_prefetch_ple`)
        self._ple_ahead: Any = None  # (first position, ids up to its end, job) of the rows written ahead
        self._sampled_ids: Any = None  # sample mode: the ids the last call sampled, on the host
        # one past the last position the padding rows of the last `prefill` wrote cache entries to (0: none)
        self.padded_end = 0
        if self._ple is not None and rows != 1:
            raise ValueError("a model with an n-gram embedding runs one row")
        if self.speculative:
            self._init_speculative()
        # copies of the recurrent state at chosen positions (`save_state`, `load_state`); 0 where the model keeps
        # state that is neither indexed by position nor in DeltaNet blocks
        self.checkpoints = checkpoints if checkpoints > 0 and self._checkpointable() else 0
        self._slots: list[list[Any]] = []  # per checkpoint, one buffer per tensor of `_state_tensors`
        self._save_jit, self._load_jit = jit("state out", self._copy_state), jit("state in", self._paste_state)
        self._save_mid_jit = jit("state out of a call", self._copy_mid)
        if self.pads:
            q4_spec.realize_all([t for b in self._rollback for t in q4_spec.allocate_mid(b, default_device())])
        files = [*tl_programs.model_files(Path(model_path).expanduser())]
        settings = {
            "max_context": max_context,
            "rows": rows,
            "chunk": chunk,
            "logits": logits,
            "realize": realize,
            "polling_wait": polling_wait,
            "kernels": list(self.kernels),
            "static": sorted(self._static),
            "partial": list(self.partial_sizes),
            "speculative": self.speculative,
            "copy": self.copy if self.speculative else 0,
            "extend": self.extend if self.speculative else 0,
            "mtp": self.mtp is not None,
            "dflash": False,
            "checkpoints": self.checkpoints,
            "qwen4": _sources_hash(),
        }
        if yarn is not None:
            settings["yarn"] = [yarn.mode, yarn.native]
        if self.kernels:  # weights made once: the small float layers' fp16 copies, the Q8_0 layers' repacked arrays
            q4_hook.keep_f16(self.model, self.mtp)
            q4_hook.keep_q8r(self.model, self.mtp)
        self._rope = self._rope_table()  # before the programs are restored or saved
        self.programs.identify(Path(model_path).name.removesuffix(".gguf"), files, settings)
        self.programs.restore()

    def tokenizer(self) -> Any:
        return q4_tokenizer.simple_tokenizer(self.kv)

    def _rope_table(self) -> Any:
        """The rotary table of the model's attention blocks, made as tinygrad makes it at their first call, a prefill
        call of up to `chunk` tokens (`TransformerBlock._init_state`, pinned commit): with the same arguments, so that
        tinygrad's cache of `precompute_freqs_cis` hands that call this tensor. Made here, the saved programs find it
        among the session's objects, and a start that loads them computes it again instead of reading it from the
        file: at Qwen4's 1,048,576 positions it is 269 MB, over what a saved file takes by value
        (tinyllm.tg.programs.MAX_VALUE_BYTES), so nothing was saved and every start compiled again (26 minutes).
        None where the attention makes its table another way (latent, sliding window) or has none."""
        cfg = self.model.config
        if not cfg.rope_dim or cfg.kv_lora_rank or cfg.sliding_window:
            return None
        end = cfg.max_context + self.chunk - 1
        return precompute_freqs_cis(cfg.rope_dim, end, cfg.rope_theta, device=default_device(), yarn=cfg.yarn).realize()

    def _checkpointable(self) -> bool:
        """`UpstreamSession._checkpointable` with Qwen4's attention blocks (`tinyllm.qwen4.tg.kernels.hook`)."""
        ssm = self.model.config.ssm
        for b in self.model.blk:
            if hasattr(b, "ple") and b.ple is not self._ple:
                return False
            if isinstance(b, GatedDeltaNetBlock):
                if ssm is None or ssm.kda:
                    return False
            elif type(b) not in (TransformerBlock, spec.SpecAttentionBlock, q4_hook.Attention):
                return False
        return True

    def _slot(self, slot: int) -> list[Any]:
        """Checkpoint `slot`'s buffers; those of every slot are allocated on first use (`checkpoint_bytes` each),
        realized together."""
        if not 0 <= slot < self.checkpoints:
            raise ValueError(f"checkpoint slot {slot} outside the session's {self.checkpoints}")
        if not self._slots:
            states = self._state_tensors()
            self._slots = [
                [Tensor.zeros(*t.shape, dtype=t.dtype, device=t.device).contiguous() for t in states]
                for _ in range(self.checkpoints)
            ]
            q4_spec.realize_all([t for buffers in self._slots for t in buffers])
        return self._slots[slot]

    def _init_speculative(self) -> None:
        cfg, k, jit = self.model.config, self.speculative, self.programs.jit
        streams = cfg.hc is not None
        if cfg.attn_res_block_size or not streams or not cfg.hc.low_rank:
            raise ValueError("Qwen4-35B-A3B's speculative decoding runs on its low-rank residual streams")
        setting = os.environ.get(DRAFT_HEAD_ENV, DRAFT_HEAD).strip().lower()
        self.draft_head_rows: int | None = None  # the head's first rows the drafts come from; None: all of them
        self._draft_ids: tuple[int, Any] | None = None  # (rows, the special tokens' ids after them): `_special_rows`
        if setting == "output":
            self._draft_head = self.model.output
        elif setting == "q4" or setting.startswith("q4:"):
            self.draft_head_rows = rows = int(setting[3:]) if setting.startswith("q4:") else None
            extra = self._special_rows(rows)
            self._draft_head = q4_mtp.draft_head(self.model.output, rows, extra)
            if extra and rows is not None:  # the head's row rows + i is token extra[i]
                self._draft_ids = (rows, Tensor(list(extra), dtype=dtypes.int32).realize())
        else:
            raise ValueError(f"{DRAFT_HEAD_ENV}: expected output, q4 or q4:<rows>, got {setting!r}")
        self._recurrent = q4_spec.recurrent_blocks(self.model)
        # the verify is not bit for bit with decoding (the mixers and sparse attention round differently for several
        # rows), so the DeltaNet blocks take all rows of a verify together, in the fused kernels of a prefill call
        for b in self._recurrent:
            b.rows_together = streams
        # the fused kernels take a verify from the convolution's reach up (`deltafuse.serves_verify`); a shorter one
        # would take the one-row-at-a-time path, whose per-row states these blocks do not keep
        reach = min((b.ssm_conv_kernel - 1 for b in self._recurrent if b.rows_together), default=0)
        if k + 1 < reach:
            raise ValueError(f"{k} draft(s) a cycle: this model takes {reach - 1} or more (a verify of {reach} rows)")
        # what a partly rejected verify puts back: the DeltaNet blocks' states and the n-gram layer's convolution
        self._rollback: list[Any] = [*self._recurrent]
        if self._ple is not None:
            self._rollback.append(spec.ple_layer(self._ple))
        # sparse attention layers attend each verify row with decoding's kernel as they are
        full_attention = [] if cfg.indexer is not None else spec.attention_blocks(self.model)
        self._verify_blocks = [*self._rollback, *full_attention]
        # blocks copied from earlier text, and chains continued past K drafts: with the MTP block and the two-program
        # cycle (the host step between them)
        two_programs = self.mtp is not None and self._ple is not None
        self.copy = self._copy_request if two_programs else 0
        self.extend = self._extend_request if two_programs else 0
        r = self._chain_rows = k + self.extend  # the most drafts of the MTP block a verify takes
        most = max(r, self.copy)  # the most drafts a verify takes
        self.speculative_rows = most + 1  # rows of sampler settings `speculate` wants
        self.copied = [0, 0, 0]  # copied blocks, their drafts, the drafts accepted
        self.last_drafted = k  # drafts of the last cycle's verify: K, K + extend, or a copied block's
        self.last_copied = False  # whether they were a copied block
        self._copy_pause = 0  # cycles left without copied blocks
        q4_spec.realize_all([t for b in self._rollback for t in q4_spec.allocate(b, most + 1, default_device())])
        # what the MTP block reads of the main model at each row of the last verify (after a prefill: its last row):
        # the streams before the final mixer (the rows of the longest verify, K + extend + 1)
        shape = (1, r + 1, cfg.hc.count, cfg.dim)
        self._vh = Tensor.zeros(*shape).contiguous().realize()
        # in: the MTP's tokens, the last token, the verify rows' sampler settings, the K drafts' own settings
        self._spec_io = (_mapped(r + 2 + (r + 1 + k) * PARAMS), _mapped((k + 1) * OUTPUT + 1))
        self._mtp_tokens = np.zeros(r + 1, dtype=np.float32)  # the tokens the main model chose at those rows
        self._cycle_jit = jit("cycle", self._cycle)
        self._draft_jit, self._verify_jit = jit("draft", self._draft), jit("verify", self._verify)
        if self.extend:  # the continuation of a sure chain, from the MTP block's hidden at its last draft
            self._g_more = Tensor.zeros(1, 1, *shape[2:]).contiguous().realize()
            self._more_io, self._more_out = _mapped(self.extend), _mapped((r + 1) * OUTPUT + 1)
            self._more_jit = jit("more drafts", self._draft_more)
            self._verify_more_jit = jit("verify more", self._verify_more)
        # with an n-gram embedding the drafts come back to the host, which copies their rows of the table before
        # the verify reads them: two programs a cycle (`_draft_jit`, `_verify_jit`) instead of one (`_cycle_jit`).
        # The host also sees each draft's row (`draft_row`: its candidates under the draft head and how sure the
        # head was), continues a chain whose K drafts are all sure (`extend_gate`) by `extend` more (`_more_jit`)
        # before a longer verify (`_verify_more_jit`), and with sampled drafts decides which are accepted
        self._drafts_io, self._draft_rows_io = _mapped(k), _mapped(k * OUTPUT)
        self.verify_counts = (k, r) if self.extend else (k,)  # the drafts a cycle of the MTP block may verify
        self.extend_gate: float | None = EXTEND_GATE  # a host setting, it changes no program; None: never continue
        self.draft_temperature = DRAFT_TEMPERATURE  # a host setting too (the drafts' settings are program inputs)
        self.takes_draws = two_programs  # `speculate` can sample its drafts (`draws`)
        self.last_sampled = False  # whether the last cycle's drafts were sampled and accepted by speculative sampling
        self._restore_jits: list[Any] = []
        for n in range(most):
            first = self._restore_jits[0] if n else None
            self._restore_jits.append(jit(f"restore {n}", functools.partial(self._restore, n), first))
        if self.copy:
            c = self.copy
            self._copy_io = (_mapped(1 + c + (c + 1) * PARAMS), _mapped((c + 1) * OUTPUT + 1))
            self._copy_jit = jit("copied block", self._verify_copy)
            self._text = np.zeros(self.max_context + c + 1, dtype=np.int32)  # the ids at positions 0..pos - 1
        self._v_prev = UOp.variable("spec_prev", 0, self.max_context - 1)
        self._v_row = UOp.variable("spec_row", 0, r)
        self._v_verify = UOp.variable("spec_pos", 1, self.max_context - 1)
        self._restore_row, self._spec_prev = None, None

    def speculate(
        self, token: int, params: Any, copy: Any = None, verify: int | None = None, draws: Any = None
    ) -> tuple[Any, int]:
        """`UpstreamSession.speculate`, where a forced count (`verify`) verifies the MTP block's drafts, never a
        copied block: the warm-up's text (all one token) would otherwise turn each of its cycles into a copied
        block, and leave the verify programs to the first request."""
        self._forced_verify = verify is not None
        try:
            return super().speculate(token, params, copy, verify, draws)
        finally:
            self._forced_verify = False

    def _copy_source(self, token: int) -> Any:
        return None if self._forced_verify else super()._copy_source(token)
