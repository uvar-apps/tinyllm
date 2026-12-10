"""`ugollm serve` ends its process even when a stop sent to the whole process group killed tinygrad's compile workers
(ugollm.server.shutdown): with tinygrad's own pool, on the CPU."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from ugollm import cli
from ugollm.server import serve as serve_module
from ugollm.server import shutdown

# Make tinygrad's compile pool, let its workers start and wait for work, kill them as a SIGTERM to the process group
# does, wait for the pool to replace them, print the new workers' ids, then leave as `ugollm serve` does (or exit).
_CHILD = r"""
import os, signal, sys, time
from tinygrad.engine import worker
pool = worker.get_worker_pool()
assert pool is not None
pool.map(abs, range(8))
first = {p.pid for p in pool._pool}
for pid in first:
    os.kill(pid, signal.SIGTERM)
deadline = time.monotonic() + 30
new = set()
while time.monotonic() < deadline and len(new) < len(first):
    time.sleep(0.05)
    new = {p.pid for p in pool._pool if p.is_alive()} - first
print("workers", *sorted(new), flush=True)
if sys.argv[1] == "leave":
    from ugollm.server.shutdown import leave
    leave(3)
sys.exit(3)
"""


def _alive(pid: int) -> bool:
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (FileNotFoundError, ProcessLookupError):
        return False
    return state != "Z"


def _workers(out: str | bytes | None) -> list[int]:
    text = out.decode() if isinstance(out, bytes) else out or ""
    return [int(x) for line in text.splitlines() if line.startswith("workers") for x in line.split()[1:]]


def _run(how: str, timeout: float) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PARALLEL": "2", "DEV": "CPU"}
    return subprocess.run(
        [sys.executable, "-c", _CHILD, how], env=env, capture_output=True, text=True, timeout=timeout, check=False
    )


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads process states from /proc")
def test_leave_ends_the_process_after_the_compile_workers_were_killed() -> None:
    r = _run("leave", timeout=120)
    assert r.returncode == 3, r.stderr[-2000:]
    assert "leaked semaphore" not in r.stderr  # the pool's semaphores were removed, as Python's exit would
    pids = _workers(r.stdout)
    assert len(pids) == 2, r.stdout  # the pool replaced both killed workers
    deadline = time.monotonic() + 10
    while any(_alive(p) for p in pids) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not [p for p in pids if _alive(p)]  # killed before the process left, none left behind


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="reads process states from /proc")
def test_a_plain_exit_waits_forever_after_the_compile_workers_were_killed() -> None:
    """What `leave` avoids: Python's exit handler for the pool waits on the lock a killed worker held."""
    pids: list[int] = []
    try:
        with pytest.raises(subprocess.TimeoutExpired) as hung:
            _run("exit", timeout=30)
        pids = _workers(hung.value.stdout)
        assert len(pids) == 2
    finally:
        for p in pids:
            if _alive(p):
                os.kill(p, signal.SIGKILL)


class _Left(Exception):
    def __init__(self, code: int) -> None:
        self.code = code


def _leave(code: int) -> None:
    raise _Left(code)


def test_serve_always_ends_through_leave(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(shutdown, "leave", _leave)
    monkeypatch.setattr(serve_module, "main", lambda args: 7)
    with pytest.raises(_Left) as left:
        cli.main(["serve", "model.gguf"])
    assert left.value.code == 7

    def broken(args: object) -> int:
        raise OSError("port in use")

    monkeypatch.setattr(serve_module, "main", broken)
    with pytest.raises(_Left) as left:
        cli.main(["serve", "model.gguf"])
    assert left.value.code == 1
    assert "OSError: port in use" in capsys.readouterr().err

    def missing(args: object) -> int:
        raise FileNotFoundError("model.gguf")

    monkeypatch.setattr(serve_module, "main", missing)
    with pytest.raises(_Left) as left:
        cli.main(["serve", "model.gguf"])
    assert left.value.code == 1
    assert "ugollm: model.gguf" in capsys.readouterr().err


def test_other_commands_return_normally() -> None:
    assert cli.main(["device", "--device", "cpu"]) == 0
