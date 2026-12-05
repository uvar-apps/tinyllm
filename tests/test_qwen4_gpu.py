"""Qwen4-35B-A3B on the GPU: its kernel paths (tinyllm.qwen4.tg.kernels), that its modules run them and never the
originals, and its golden records (tests/golden/qwen4, checked on its own session by `tinyllm.qwen4.oracle`).

Each runs in a subprocess: this test process is fixed to the CPU. Run these in a pytest invocation of their own:
Qwen4's session registers its kernel with the hook (`tinyllm.qwen4.tg.kernels.hook.adopt`), as a server does for
its one model."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from conftest import GOLDEN_DIR, REPO

QWEN4_GOLDEN_DIR = GOLDEN_DIR / "qwen4"


def _gpu_env() -> dict[str, str]:
    import os

    return {k: v for k, v in os.environ.items() if k not in ("TINYLLM_DEVICE", "DEV")}


@pytest.mark.gpu
@pytest.mark.parametrize(
    "check",
    [
        ["tools/qwen4_prefill_kernel_check.py", "--type", "bf16", "--rows", "1,8,16,32,64,128,256"],
        ["tools/qwen4_prefill_kernel_check.py", "--type", "f16", "--rows", "1,8,16,32,64,128,256"],
        ["tools/qwen4_qsa_check.py"],
        ["tools/qwen4_qsa_check.py", "--set", "SPLIT_BLOCKS=1000"],
        [
            "tools/qwen4_moe_mm_check.py",
            "--quick",
            "--qwen4",
            "--skewed",
            "--types",
            "q6_k,q4_k",
            "--tokens",
            "64,2048",
        ],
    ],
    ids=["bf16-prefill", "f16-prefill", "qsa", "qsa-two-levels", "moe-mm"],
)
def test_qwen4_kernel_on_the_gpu(check: list[str]) -> None:
    """The prefill checks at full size: the tiled kernel takes whole blocks of large layers only."""
    cmd = [sys.executable, *check]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, timeout=600, env=_gpu_env())
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    assert "tinyllm" in proc.stdout and "FAIL" not in proc.stdout


@pytest.mark.gpu
def test_qwen4_runs_its_own_paths() -> None:
    """Every program a server builds, then a prompt, decoding and draft-and-verify cycles: never the originals of
    what Qwen4 copied, every copy called, no module left on the original classes (tools/qwen4_route_check.py)."""
    cmd = [sys.executable, "tools/qwen4_route_check.py"]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, timeout=3600, env=_gpu_env())
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-2000:]
    assert "all ok" in proc.stdout


@pytest.mark.gpu
@pytest.mark.parametrize("golden", sorted(QWEN4_GOLDEN_DIR.glob("*.amd.json")), ids=lambda p: p.name)
def test_qwen4_amd_golden(golden: Path) -> None:
    cmd = [sys.executable, "-m", "tinyllm.qwen4.oracle", "check", str(golden), "--device", "amd"]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, timeout=900, env=_gpu_env())
    assert proc.returncode == 0, proc.stdout + proc.stderr[-2000:]
