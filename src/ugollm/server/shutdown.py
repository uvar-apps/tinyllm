"""Leave the server process at once when it has stopped serving.

tinygrad compiles kernels in a pool of worker processes (`tinygrad.engine.worker`, made about a second after start),
and they share the server's process group. A service manager that stops the server by signalling the whole group
(llama-swap does) kills those workers too, and one of them always holds the pool's task-queue lock while it waits
for work: a lock a dead process never gives back. The pool then starts new workers, which wait on that lock, and at
exit Python's own handler for the pool (`multiprocessing.util._exit_function`, through `Pool._terminate_pool`) takes
it first and waits forever: the server stops serving but its process never ends.

So `ugollm serve`, once its engine and HTTP thread have stopped, closes the pool, kills the processes it started,
removes the pool's named semaphores and leaves with `os._exit`, past Python's exit handlers. Nothing else is left to
do there: the logs are flushed first, and the kernel driver frees the GPU's memory and queues when the process ends.
"""

from __future__ import annotations

import contextlib
import logging
import multiprocessing
import os
import sys
import time
from typing import NoReturn

log = logging.getLogger("ugollm.serve")


def end_children(wait: float = 2.0) -> int:
    """Close tinygrad's compile pool if one was made and kill every process `multiprocessing` started from here.

    The pool replaces workers that end until it is closed, so this kills what is left until none remain (at most
    `wait` seconds). Returns how many were killed."""
    worker = sys.modules.get("tinygrad.engine.worker")
    pool = getattr(worker, "worker_pool", None)
    if pool is not None:
        pool.close()  # takes no lock; from here the pool starts no new workers
    killed = 0
    deadline = time.monotonic() + wait
    while children := multiprocessing.active_children():
        for p in children:
            p.kill()
        for p in children:
            p.join(timeout=1.0)
        killed += len(children)
        if time.monotonic() > deadline:
            break
    _remove_semaphores()
    return killed


def _remove_semaphores() -> None:
    """Remove the named semaphores the pool's queues made, as Python's exit would (`SemLock._cleanup`), so that
    multiprocessing's resource tracker finds none left and prints no warning about them."""
    from multiprocessing import synchronize, util

    cleanup = getattr(synchronize.SemLock, "_cleanup", None)
    for finalizer in list(getattr(util, "_finalizer_registry", {}).values()):
        if cleanup is not None and getattr(finalizer, "_callback", None) is cleanup:
            with contextlib.suppress(Exception):
                finalizer()  # runs once and leaves the registry


def leave(code: int) -> NoReturn:
    """End the server process with exit status `code`, without Python's exit handlers (see the module's text)."""
    try:
        killed = end_children()
        log.info("stopped%s", f"; {killed} compile worker processes ended" if killed else "")
        logging.shutdown()
    finally:
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):  # a closed stream: nothing to flush
                stream.flush()
        os._exit(code)
