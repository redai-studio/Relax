# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""GPU tests for Triton masked copy kernel, InstalledWeightVerifier, and CUDA
snapshots."""

from __future__ import annotations

import pytest
import torch

from relax.backends.sglang.delta_weight_sync.masked_copy_kernel import copy_present, warmup_copy_present
from relax.backends.sglang.delta_weight_sync.verify import InstalledWeightVerifier
from relax.distributed.delta_weight_sync.snapshot import CudaShardInputs, ShardBackup, shard_bank_layout


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for GPU delta kernel tests")


def test_triton_masked_copy_contiguous_and_strided_tp_slices():
    device = torch.device("cuda")
    # 1. Contiguous BF16 copy preserving NaN placeholders and -0.0 bit pattern.
    dst = torch.full((64, 64), 3.0, dtype=torch.bfloat16, device=device)
    src = torch.full_like(dst, float("nan"))
    src[0, 0] = -0.0
    src[17, 23] = -42.5
    warmup_copy_present(dst)
    assert copy_present(dst, src) is True
    assert dst[0, 0].view(torch.int16).item() == torch.tensor(-0.0, dtype=torch.bfloat16).view(torch.int16).item()
    assert dst[17, 23].item() == -42.5
    assert dst[1, 1].item() == 3.0

    # 2. Strided 2D TP column slice (non-contiguous row stride).
    full_dst = torch.full((32, 64), 2.0, dtype=torch.bfloat16, device=device)
    full_src = torch.full((32, 64), float("nan"), dtype=torch.bfloat16, device=device)
    full_src[5, 35] = 9.25
    dst_slice = full_dst[:, 32:]
    src_slice = full_src[:, 32:]
    assert not dst_slice.is_contiguous()
    assert copy_present(dst_slice, src_slice) is True
    assert full_dst[5, 35].item() == 9.25
    assert full_dst[5, 34].item() == 2.0
    assert full_dst[5, 0].item() == 2.0


def test_gpu_installed_weight_verifier_detects_single_byte_diff():
    device = torch.device("cuda")
    model = torch.nn.Linear(16, 16, bias=True, device=device, dtype=torch.bfloat16)
    verifier = InstalledWeightVerifier(model, chunk_bytes=256)
    assert verifier.finish(model) == sum(p.nbytes for p in model.parameters())

    verifier2 = InstalledWeightVerifier(model, chunk_bytes=256)
    with torch.no_grad():
        model.weight[3, 4] += 1.0
    with pytest.raises(ValueError, match="differs from native FULL"):
        verifier2.finish(model)


def test_cuda_shard_backup_and_double_buffered_prefetch():
    device = torch.device("cuda")
    t1 = torch.randn((128, 64), dtype=torch.bfloat16, device=device)
    t2 = torch.randn((64, 64), dtype=torch.float32, device=device)
    slabs, charged = shard_bank_layout([("w1", t1), ("w2", t2)], bucket_bytes=16 << 20)
    backup = ShardBackup(slabs, charged, None, 64 << 20, 16 << 20)
    backup.finish()

    inputs = CudaShardInputs(backup.targets, device, slot_bytes=4 << 20, bank=backup.storage)
    bucket = [
        type("Info", (), {"name": "w1", "src_rank": 0})(),
        type("Info", (), {"name": "w2", "src_rank": 0})(),
    ]
    fetched = {}
    for group in inputs.prefetch([bucket], {"w1": "w1", "w2": "w2"}, rank=0):
        for info in group:
            fetched[info.name] = inputs[info.name].clone()
    inputs.join_prefetch(torch.cuda.current_stream(device))
    assert torch.equal(fetched["w1"], t1)
    assert torch.equal(fetched["w2"], t2)
