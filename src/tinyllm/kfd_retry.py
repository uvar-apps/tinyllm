"""Calls to the AMD kernel driver (KFD) made again when the driver asks for it.

tinygrad reaches /dev/kfd through `FileIOInterface.ioctl`, a bare `fcntl.ioctl`. The driver answers some calls with
EAGAIN or EINTR, which mean "make the call again". On kernel 7.2, `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` for host memory
(a user pointer: how tinygrad maps a host buffer for the GPU) returns EAGAIN when the pages changed while the driver
faulted them in (`amdgpu_hmm_range_get_pages`), and the failed call leaves nothing allocated. ROCm's own library
makes every KFD call again on these two errors (`hsakmt_ioctl`); tinygrad raises. A server's saved programs then
fail to load ("programs not loaded: BlockingIOError: [Errno 11] Resource temporarily unavailable", from mapping the
host buffer `tinyllm.tg.programs` zero-fills buffers from) and are built again, for 15 minutes.

`install` wraps `FileIOInterface.ioctl`: a call on /dev/kfd that fails with EAGAIN or EINTR is made again, after a
pause of 1 ms that doubles up to 50 ms, for up to `RETRY_SECONDS`; then the last error is raised as before. Calls on
other files and other errors are left as they were.

This module does not import tinygrad and is not in `tinyllm.tg`: the saved programs' key covers that package's
sources and tinygrad's (`tinyllm.tg.programs.session_key`), so this code leaves every saved set valid.
`tinyllm.device.configure` installs it before tinygrad is imported, and the wrap is made when tinygrad's module is.
"""

from __future__ import annotations

import errno
import importlib.abc
import logging
import sys
import time
from collections.abc import Sequence
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any

MODULE = "tinygrad.runtime.support.system"  # where FileIOInterface lives
KFD = "/dev/kfd"
RETRIED = (errno.EAGAIN, errno.EINTR)
RETRY_SECONDS = 2.0
FIRST_PAUSE, LONGEST_PAUSE = 0.001, 0.05

log = logging.getLogger("tinyllm.kfd")
retried = 0  # calls that succeeded when made again, in this process


def _name(request: int) -> str:
    """The KFD call's name, from tinygrad's table of them once it is loaded."""
    table = sys.modules.get("tinygrad.runtime.autogen.kfd")
    for name, value in vars(table).items() if table is not None else ():
        args = getattr(value, "args", ())
        if name.startswith("AMDKFD_IOC_") and isinstance(args, tuple) and len(args) >= 3 and args[2] == request & 0xFF:
            return name
    return hex(request)


def wrap(cls: Any) -> None:
    """Make `cls.ioctl` (tinygrad's `FileIOInterface`'s) make a KFD call again as described above. Once is enough:
    wrapping it again does nothing."""
    original = cls.ioctl
    if getattr(original, "_tinyllm_retries", False):
        return

    def ioctl(self: Any, request: int, arg: Any) -> Any:
        global retried
        try:
            return original(self, request, arg)
        except OSError as e:
            if e.errno not in RETRIED or getattr(self, "path", None) != KFD:
                raise
            code = e.errno
        start, pause, attempts = time.monotonic(), FIRST_PAUSE, 0
        while True:
            time.sleep(pause)
            attempts += 1
            try:
                out = original(self, request, arg)
            except OSError as e:
                if e.errno not in RETRIED or time.monotonic() - start >= RETRY_SECONDS:
                    log.warning("%s: %s, still %s after %d more calls", _name(request), errno.errorcode[code],
                                errno.errorcode.get(e.errno or 0, e.errno), attempts)  # fmt: skip
                    raise
                pause = min(2 * pause, LONGEST_PAUSE)
                continue
            retried += 1
            log.info("%s: %s, made again %d times over %.3f s", _name(request), errno.errorcode[code], attempts,
                     time.monotonic() - start)  # fmt: skip
            return out

    ioctl._tinyllm_retries = True  # type: ignore[attr-defined]
    cls.ioctl = ioctl


class _Loader(importlib.abc.Loader):
    """tinygrad's module's own loader, with `wrap` applied once the module has run."""

    def __init__(self, loader: importlib.abc.Loader) -> None:
        self.loader = loader

    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        return self.loader.create_module(spec)

    def exec_module(self, module: ModuleType) -> None:
        self.loader.exec_module(module)
        wrap(module.FileIOInterface)

    def __getattr__(self, name: str) -> Any:  # get_source, get_code, ... for tracebacks and tools
        return getattr(self.loader, name)


class _Finder(importlib.abc.MetaPathFinder):
    """Finds nothing itself: for tinygrad's module, the other finders find it, and its loader is wrapped."""

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        if fullname != MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            if (spec := finder.find_spec(fullname, path, target)) is not None:
                if spec.loader is not None:
                    spec.loader = _Loader(spec.loader)
                return spec
        return None


def install() -> None:
    """Wrap tinygrad's `FileIOInterface.ioctl` now if its module is loaded, or else when it is."""
    if (module := sys.modules.get(MODULE)) is not None:
        wrap(module.FileIOInterface)
    elif not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
