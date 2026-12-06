"""`tinyllm.kfd_retry`: KFD calls that fail with EAGAIN or EINTR are made again; nothing else changes."""

from __future__ import annotations

import errno
import logging
import os
import subprocess
import sys
from typing import Any

import pytest
from conftest import REPO

from tinyllm import kfd_retry


def _file_class() -> type:
    """A stand-in for tinygrad's FileIOInterface, a new class each time (`wrap` changes the class)."""

    class File:
        def __init__(self, path: str, failures: int, code: int = errno.EAGAIN) -> None:
            self.path, self.failures, self.code, self.calls = path, failures, code, 0

        def ioctl(self, request: int, arg: Any) -> Any:
            self.calls += 1
            if self.calls <= self.failures:
                raise OSError(self.code, os.strerror(self.code))
            return arg

    return File


@pytest.mark.parametrize("code", [errno.EAGAIN, errno.EINTR])
def test_a_kfd_call_is_made_again(code: int, caplog: pytest.LogCaptureFixture) -> None:
    cls = _file_class()
    kfd_retry.wrap(cls)
    f = cls(kfd_retry.KFD, failures=2, code=code)
    before = kfd_retry.retried
    with caplog.at_level(logging.INFO, logger="tinyllm.kfd"):
        assert f.ioctl(0xC0284B16, "arg") == "arg"
    assert f.calls == 3 and kfd_retry.retried == before + 1
    assert f"{errno.errorcode[code]}, made again 2 times" in caplog.text


def test_other_files_and_errors_raise_at_once() -> None:
    cls = _file_class()
    kfd_retry.wrap(cls)
    other = cls("/dev/dri/renderD128", failures=1)
    with pytest.raises(BlockingIOError):
        other.ioctl(1, None)
    assert other.calls == 1
    nomem = cls(kfd_retry.KFD, failures=1, code=errno.ENOMEM)
    with pytest.raises(OSError, match="Cannot allocate memory"):
        nomem.ioctl(1, None)
    assert nomem.calls == 1


def test_it_gives_up_and_raises_as_before(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kfd_retry, "RETRY_SECONDS", 0.02)
    cls = _file_class()
    kfd_retry.wrap(cls)
    f = cls(kfd_retry.KFD, failures=10**9)
    with pytest.raises(BlockingIOError):
        f.ioctl(1, None)
    assert f.calls > 2


def test_wrapping_twice_wraps_once() -> None:
    cls = _file_class()
    kfd_retry.wrap(cls)
    once = cls.ioctl
    kfd_retry.wrap(cls)
    assert cls.ioctl is once


_CHECK = "import tinygrad.runtime.support.system as s; print(getattr(s.FileIOInterface.ioctl, '_tinyllm_retries', 0))"


@pytest.mark.parametrize(
    "code",
    [
        "import tinyllm.tg\n" + _CHECK,  # tinyllm's own way in: the device is configured, then tinygrad imported
        _CHECK.replace("; print", "\nfrom tinyllm import kfd_retry; kfd_retry.install(); print"),  # already loaded
    ],
)
def test_tinygrad_is_wrapped_when_imported(code: str) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src"), "TINYLLM_DEVICE": "cpu", "DEV": "CPU"}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "True"
