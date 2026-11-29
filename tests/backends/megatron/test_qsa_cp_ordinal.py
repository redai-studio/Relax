# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Exact CP selection on SM103 and native ranker compilation."""

import os
import subprocess
from pathlib import Path

import pytest
import torch


requires_sm103 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="The ordinal-full QSA fast path requires one SM103 GPU",
)


@requires_sm103
@pytest.mark.parametrize(
    ("cp_size", "rank", "rows"),
    [(4, 1, 1024), (8, 0, 2048), (16, 7, 2048), (32, 15, 514), (4, 0, 8194)],
)
def test_cp_ordinal_matches_ordered_radix(cp_size: int, rank: int, rows: int) -> None:
    from relax.models.qwen3_8.ops.qsa_cute.cp_ordinal import select_cp_ordinal
    from relax.models.qwen3_8.ops.qsa_cute.selector import select_ids

    generator = torch.Generator(device="cuda").manual_seed(42)
    query = torch.randn((rows, 4, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
    keys = torch.randn((rows * cp_size // 4, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
    query[::97] = 0  # More equal scores at the cutoff than the 544 proposed candidates.
    keys[1::2] = keys[0 : len(keys) - 1 : 2]  # Ties at nonzero scores.
    half = rows // 2
    segments = torch.arange(rows * cp_size, device="cuda").view(2 * cp_size, half)
    positions = torch.cat((segments[rank], segments[-1 - rank]))
    result = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
    select_cp_ordinal(query, keys, positions, result, rank, cp_size)
    for start in range(0, rows, 256):
        part = slice(start, start + 256)
        expected = select_ids(query[part], keys, positions[part], 512, impl="triton")
        torch.testing.assert_close(result[part], expected, rtol=0, atol=0)


@requires_sm103
def test_ordinal_rank_preserves_18_bit_ids_and_refills_ties() -> None:
    from relax.models.qwen3_8.ops.qsa_cute.ordinal_rank import OrdinalOrder

    rows, blocks = 256, 1 << 18
    scores = torch.zeros((rows, blocks), device="cuda")
    # Include a score above the cutoff at the largest supported block ID and
    # over 544 identical scores spanning the old 16- and 17-bit ID limits.
    scores[:, 65532:65536] = 3
    scores[:, 131070:132000] = 3
    scores[:, -1] = 4
    lengths = torch.tensor([0, 511, 131073, blocks], device="cuda", dtype=torch.int32).repeat(rows // 4)
    result = torch.empty((rows, 512), device="cuda", dtype=torch.int32)
    OrdinalOrder(scores.device, rows, scores.numel()).select(scores, lengths, torch.zeros_like(lengths), result)
    ids = torch.arange(blocks, device="cuda")
    for i, length in enumerate((0, 511, 131073, blocks)):
        ids_in_order = torch.argsort(scores[i, :length], descending=True, stable=True)[:512]
        expected = torch.full((512,), -1, device="cuda", dtype=torch.int32)
        expected[: len(ids_in_order)] = ids[ids_in_order].int()
        torch.testing.assert_close(result[i::4], expected.expand(rows // 4, -1), rtol=0, atol=0)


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
    assert all(b.rows > 0 and b.rows * b.padded_blocks * 20 <= 5 * (1 << 29) for b in batches)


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
