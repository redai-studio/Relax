# Copyright (c) 2026 Relax Authors. All Rights Reserved.

import warnings
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path
from time import monotonic

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.models.deepseekv41.test_attention_gpu import _check_packed_attention, supports_e4m3


def _check_vision_dp(rank: int) -> None:
    from relax.models.deepseekv41.vision import FrozenVisionInput, VisionConfig, VisionInput

    torch.manual_seed(337)
    config = VisionConfig(16, 2, 20, 1, 2, 10000.0, 3)
    tower = VisionInput(config, language_width=16).cuda().bfloat16().eval().requires_grad_(False)
    for i, marker in enumerate((tower.image_start, tower.image_end, tower.image_newline), start=1):
        marker.fill_(i)
    frozen = FrozenVisionInput("", asdict(config), language_width=16)
    frozen.module = tower

    # Both images are centered on rank 1. The small image is reassigned,
    # the large image crosses into rank 2 and rank 3 has no traffic.
    grids, spans = [(1, 1), (4, 4)], [(17, 4), (27, 8)]
    patches = torch.randn(17, 3, 2, 2, device="cuda", dtype=torch.bfloat16)
    text = torch.randn(64, 1, 16, device="cuda", dtype=torch.bfloat16)
    upstream = torch.randn_like(text)
    expected, expected_grad = text.clone(), upstream.clone()
    expected[17:21, 0] = tower(patches[:1], 1, 1)
    expected[27:35, 0] = tower(patches[1:], 4, 4)
    expected_grad[17:21] = 0
    expected_grad[27:35] = 0

    encoded = []
    tower.register_forward_pre_hook(lambda _, inputs: encoded.append(len(inputs[0])))
    shard = slice(rank * 16, (rank + 1) * 16)
    local = text[shard].requires_grad_()
    actual = frozen.merge(local, patches, grids, spans, shard.start, group=dist.group.WORLD)
    actual.backward(upstream[shard])
    assert encoded == ([1], [16], [], [])[rank], f"rank {rank} encoded patch counts {encoded}"
    torch.testing.assert_close(actual, expected[shard], atol=0, rtol=0)
    torch.testing.assert_close(local.grad, expected_grad[shard], atol=0, rtol=0)


def _worker(rank: int, init_method: str, run_attention: bool) -> None:
    torch.cuda.set_device(rank)
    vision_timeout = timedelta(seconds=90)
    timeout = timedelta(seconds=180) if run_attention else vision_timeout
    dist.init_process_group("nccl", init_method=init_method, rank=rank, world_size=4, timeout=timeout)
    try:
        if run_attention:
            # Full gather: each rank has fewer rows than the 127-row halo.
            _check_packed_attention(rank, 4, (37, 158), 256)
            # With 128 rows per rank, rank 3 has only padding but must still
            # participate in every backward collective.
            _check_packed_attention(rank, 4, (37, 290), 512)
            # Older PyTorch versions keep the timeout set when WORLD was created.
            if hasattr(dist, "set_timeout"):
                dist.set_timeout(vision_timeout, group=dist.group.WORLD)
        # Run rank-local vision assertions last so a failure cannot strand peers in CP collectives.
        _check_vision_dp(rank)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 4 or torch.cuda.get_device_capability()[0] < 8,
    reason="Vision DP regression requires four BF16-capable GPUs",
)
def test_vision_dp_and_packed_attention_cp(tmp_path: Path) -> None:
    # Keep vision coverage on BF16 GPUs without E4M3. All ranks follow the same branch.
    init_method = (tmp_path / "rendezvous").as_uri()
    ctx = mp.spawn(_worker, args=(init_method, supports_e4m3), nprocs=4, join=False)
    try:
        deadline = monotonic() + 300
        while not ctx.join(timeout=1):
            if monotonic() >= deadline:
                pytest.fail("DeepSeek V4.1 vision DP and CP workers timed out after 300s")
    finally:
        for process in ctx.processes:
            if process.is_alive():
                process.terminate()
        for process in ctx.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.kill()
                process.join(timeout=5)
    if not supports_e4m3:
        warnings.warn(
            "Vision DP passed. Skipped both packed attention CP cases because Triton E4M3 conversion requires SM89+.",
            stacklevel=1,
        )
