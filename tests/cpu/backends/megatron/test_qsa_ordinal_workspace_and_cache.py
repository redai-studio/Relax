# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Host-side regressions for QSA ordinal workspace sizing and native
compilation."""

import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.parametrize("blocks", [32767, 32768, 32769, 1 << 18])
def test_long_document_batches_bound_score_and_overflow_workspace(blocks):
    pytest.importorskip("triton")
    from relax.models.qwen3_8.ops.qsa_cute.cp_ordinal import _batches

    # CP0's last zigzag segment sees the full document. Both buffers live
    # together: one FP32 score and four int32 overflow entries per matrix cell.
    cp = 32 if blocks == 1 << 18 else 4
    rows = 4 * blocks // cp
    rows -= rows % 2
    batches = _batches(rows, blocks, cp_rank=0, cp_size=cp)
    assert batches[-1].end == rows
    assert all(
        b.rows > 0 and b.rows * b.padded_blocks * 20 <= 5 * (1 << 30) and 4 * b.rows * b.padded_blocks < (1 << 31)
        for b in batches
    )
    if blocks == 1 << 18:
        assert all(b.rows == 1024 for b in batches)


def test_ordinal_shared_library_respects_build_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("triton")
    nvcc = Path(os.environ.get("CUDA_HOME") or "/usr/local/cuda") / "bin/nvcc"
    if not os.access(nvcc, os.X_OK):
        pytest.skip("nvcc is required to build the ordinal ranker")
    targets = subprocess.run([str(nvcc), "--list-gpu-code"], capture_output=True, text=True)
    if targets.returncode or "sm_103" not in targets.stdout.split():
        pytest.skip("the installed CUDA toolkit cannot compile for SM103")

    from relax.distributed.ray.kernel_cache import compute_build_fingerprint
    from relax.models.qwen3_8.ops.qsa_cute.ordinal_rank import _rank_library

    real_run = subprocess.run
    builds = []

    def record_build(command, *args, **kwargs):
        if command[0] == str(nvcc) and "--shared" in command:
            builds.append(command)
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", record_build)
    # Bypass the in-process handle cache to exercise the on-disk cache.
    load = _rank_library.__wrapped__
    monkeypatch.setenv("RELAX_KERNEL_CACHE_DIR", str(tmp_path))
    monkeypatch.delenv("RELAX_KERNEL_CACHE_BUILD_FINGERPRINT", raising=False)
    monkeypatch.setenv("RELAX_KERNEL_CACHE_BUILD_KEY", "image-a")
    load()
    assert len(builds) == 1

    monkeypatch.setenv("RELAX_KERNEL_CACHE_BUILD_FINGERPRINT", compute_build_fingerprint())
    load()
    assert len(builds) == 1

    monkeypatch.delenv("RELAX_KERNEL_CACHE_BUILD_FINGERPRINT")
    monkeypatch.setenv("RELAX_KERNEL_CACHE_BUILD_KEY", "image-b")
    load()
    assert len(builds) == 2
