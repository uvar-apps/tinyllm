"""Qwen4-35B-A3B's sessions (`tinyllm.sessions`): what a session holds of its own, and a runner per session.

On the device, a session's own are the attention caches and the indexer's keys (the model's blocks and the MTP
block's), the DeltaNet blocks' recurrent and convolution state, the n-gram layer's convolution state, and what the
MTP block reads of the last verify (`_vh`): 95 tensors, about 26 GiB at the native 1,048,576 positions. Its
checkpoint slots are its own too, made on first use. What else the programs hold is shared, and `check` refuses
a start where anything is neither a session's nor known to be shared:

  weights and tables   read only
  rollback buffers     written by a verify, read by the restore that follows (`base`, `keep`, `conv_window`,
                       `replay_core`); the switch runs a deferred restore first (`before`)
  a padded call's      written by a padded prefill call, read by the checkpoint copy that follows it inside the
  state (`mid_*`)      same `prefill`
  `_g_more`            the MTP block's hidden at the last draft, read by the continuation of the same cycle
  the n-gram rows      a host slot per position, written before the call that reads them; the switch waits for
                       rows written ahead and drops them (`before`), so the next call writes its own
  a program's output   held by that program alone, read before the next call; the restore and state programs
                       return a tensor they write, which no caller reads (`IGNORED`)

On the host, the session object's attributes that change between calls (`HOST`) are a session's own; its other
attributes are settings, or scratch written before each call and read before the next (the mapped inputs and
outputs, the logits array).
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from tinyllm import sessions
from tinyllm.qwen4.runner import Qwen4Runner
from tinyllm.runner.checkpoints import Checkpoints, Ownership

# the attributes of a session's own tensors, wherever they are in the model
OWN = ("cache_kv", "cache_kg", "cache_blk", "recurrent_state", "conv_state", "_vh")
# the places of the buffers the programs share, with block numbers folded (`_fold`)
SHARED = re.compile(
    r"(weight|bias|_tinyllm_\w+|\.scale|\.packed|freqs_cis|_rope|\.ssm_a|\.table\b|\.rows|_draft_ids|_draft_head"
    r"|\.output|embd"  # read only
    r"|\.(base|keep\[N\]|conv_window|replay_core|mid_state|mid_conv)$|^session\._g_more$)"  # scratch
)
# programs the warm-up leaves uncaptured because they never run: with an n-gram embedding a cycle is two programs
UNUSED = ("cycle",)
# programs whose result the session never reads (a program must return a tensor: these return one they write, the
# first session's in each copy)
IGNORED = re.compile(r"^(restore \d+|state in|state out|state out of a call)$")
# the session object's attributes that are a session's own on the host
HOST = (
    "pos",
    "yarn_reach",
    "padded_end",
    "trace",
    "_sampled",
    "_sampled_ids",
    "_history",
    "_ple_ahead",
    "_slots",
    "_restore_row",
    "_spec_prev",
    "_copy_pause",
    "_copy_prev",
    "copied",
    "last_drafted",
    "last_copied",
    "last_sampled",
    "_text",
    "_mtp_tokens",
)
# a runner's attributes: shared settings, and the host state of the sequence it holds (`UpstreamRunner.__init__`)
RUNNER_SHARED = (
    "spec_trace",
    "session",
    "checkpoint_every",
    "speculative",
    "speculative_rows",
    "copy",
    "device_sampling",
    "chunk",
    "max_context",
    "vocab_size",
    "kv",
    "warmup_seconds",
    "warmup_stages",
)
RUNNER_OWN = (
    "checkpoints",
    "_prompt_end",
    "tokens",
    "reused",
    "_prompt",
    "_fed",
    "_jumps",
    "_owned",
    "_live",
    "_epoch",
    "_last_checkpoint",
    "_written_end",
)


def _fold(shown: str) -> str:
    return re.sub(r"\[\d+\]", "[N]", shown)


def places(session: Any) -> tuple[list[sessions.Place], list[str]]:
    """The places of a session's own tensors, and the problems `check` found: buffers the programs hold that are
    neither a session's nor known to be shared, and programs that return a session's tensor."""
    from tinyllm.tg import programs as tl_programs

    snapshot = tl_programs._Snapshot.of(session)
    found: list[sessions.Place] = []
    for path, tensor, _, owner in snapshot.tensors.values():
        kind, name = path[-1]
        if kind == "a" and name in OWN and getattr(owner, name, None) is tensor:
            shown = tl_programs._show(path)
            found.append(sessions.Place(owner, name, shown, sessions.buffers(tensor)))
    found.sort(key=lambda p: p.shown)
    own = {u for p in found for u in p.buffers}
    problems: list[str] = []
    jits = {name: p.captured for name, p in session.programs.jits.items() if p.captured is not None}
    # a program captured later would hold the buffers of the session that ran it, for every session
    for name, p in session.programs.jits.items():
        if p.captured is None and not (name in UNUSED and session._ple is not None):
            problems.append(f"program {name} was not captured while warming up")
    for u, names in sessions.held(jits.items()).items():
        if u in own:
            continue
        if u not in snapshot.buffers:  # a program's own buffer (its output): one program holds it
            if len(names) > 1:
                problems.append(f"a buffer no attribute holds, in {len(names)} programs: {sorted(names)[:4]}")
            continue
        shown = _fold(tl_programs._show(snapshot.buffers[u][0]))
        if not SHARED.search(shown):
            problems.append(f"{shown}: in {sorted(names)[:4]}")
    from tinygrad.nn.state import get_parameters

    for name, captured in jits.items():
        if IGNORED.match(name):
            continue
        for t in get_parameters(captured.ret):
            if any(u in own for u in sessions.buffers(t)):
                problems.append(f"program {name} returns a session's tensor")
    for p in found:
        if len(p.buffers) != 1:
            problems.append(f"{p.shown}: {len(p.buffers)} buffers")
    if session.speculative and getattr(session, "_forced_verify", False):
        problems.append("a forced verify count is set")
    if getattr(session, "_rotation", None) is not None:
        problems.append("dynamic YaRN keeps a factor of the held positions (tinyllm.tg.yarn.Rotation)")
    for name in HOST:
        if not hasattr(session, name) and name not in ("_text",):
            problems.append(f"the session has no attribute {name}")
    return found, problems


def fresh(session: Any) -> Any:
    """The host state of a new session, by attribute, from the first session's value (`HOST`)."""

    def value(name: str, first: Any) -> Any:
        if name in ("pos", "yarn_reach", "padded_end", "_copy_pause"):
            return 0
        if name in ("trace", "_history", "_slots"):
            return []
        if name in ("_sampled", "_sampled_ids", "_ple_ahead", "_restore_row", "_spec_prev"):
            return None
        if name == "_copy_prev":
            return (False, False)
        if name == "copied":
            return [0] * len(first)
        if name == "last_drafted":
            return session.speculative
        if name in ("last_copied", "last_sampled"):
            return False
        if isinstance(first, np.ndarray):  # `_text`, `_mtp_tokens`
            return np.zeros_like(first)
        raise ValueError(f"no fresh value for the session's {name}")

    return value


def before(session: Any) -> Any:
    """What the session object finishes before it leaves a session: the restore a partly rejected verify deferred,
    and the n-gram rows written ahead for the session's next call (the next session writes its own there)."""
    from tinyllm.tg import synchronize

    def finish() -> None:
        session._settle()
        ahead = session._ple_ahead
        if ahead is not None:
            ahead[2].result()
            session._ple_ahead = None
        synchronize()  # nothing of this session's is still to read its host inputs

    return finish


class SessionRunner(Qwen4Runner):
    """`Qwen4Runner` over one session of a shared session object: its own sequence, checkpoints and record of the
    caches, with the session object made to hold this session before each call (`Contexts.activate`)."""

    def __init__(self, base: Qwen4Runner, contexts: sessions.Contexts, index: int) -> None:
        attributes = set(vars(base))
        if attributes != set(RUNNER_SHARED) | set(RUNNER_OWN):
            raise ValueError(
                f"the runner's attributes changed: {sorted(attributes ^ (set(RUNNER_SHARED) | set(RUNNER_OWN)))}"
            )
        for name in RUNNER_SHARED:
            setattr(self, name, getattr(base, name))
        self.contexts, self.index = contexts, index
        self.checkpoints = Checkpoints(self.session.checkpoints)
        self._prompt_end = 0
        self.tokens: list[int] = []
        self.reused = 0
        self._prompt: list[int] | None = None
        self._fed = 0
        self._jumps = []
        self._owned = Ownership()
        self._live: list[list[int]] = []
        self._epoch = 0
        self._last_checkpoint = 0
        self._written_end = 0

    def _hold(self) -> None:
        self.contexts.activate(self.index)

    @property
    def trace(self) -> Any:
        return self.contexts.host(self.index, "trace")

    def begin(self, tokens: Any) -> int:
        self._hold()
        return super().begin(tokens)

    def forget(self) -> None:
        self._hold()
        super().forget()

    def feed(self, tokens: Any, following: int | None = None) -> np.ndarray:
        self._hold()
        return super().feed(tokens, following)

    def feed_sampled(self, token: int, params: Any) -> np.ndarray:
        self._hold()
        return super().feed_sampled(token, params)

    def feed_speculative(
        self, token: int, params: Any, copy: Any = None, verify: int | None = None, draws: Any = None
    ) -> tuple[np.ndarray, int]:
        self._hold()
        return super().feed_speculative(token, params, copy, verify, draws)

    @property
    def last_drafted(self) -> int:
        return int(self.contexts.host(self.index, "last_drafted"))

    @property
    def last_copied(self) -> bool:
        return bool(self.contexts.host(self.index, "last_copied"))

    def warmup(self) -> None:
        raise RuntimeError("the sessions' runners are made after the model's runner has warmed up")


def build(runner: Qwen4Runner, count: int) -> tuple[sessions.Contexts, list[SessionRunner]]:
    """`count` sessions over a warmed-up runner's session object, and a runner for each; the first session is the
    one the runner held (its tensors, its checkpoint slots)."""
    session = runner.session
    found, problems = places(session)
    if problems:
        raise ValueError("the sessions cannot share this model's programs:\n  " + "\n  ".join(problems))
    host = tuple(n for n in HOST if hasattr(session, n))
    from tinygrad import Device

    from tinyllm.tg import default_device

    allocator = Device[default_device()].allocator
    contexts = sessions.Contexts(
        session, session.programs.jits, found, host, fresh(session), before(session), count, allocator.free_cache
    )
    return contexts, [SessionRunner(runner, contexts, i) for i in range(count)]
