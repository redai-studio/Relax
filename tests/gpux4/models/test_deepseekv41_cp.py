# Copyright (c) 2026 Relax Authors. All Rights Reserved.

from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from tests.models.deepseekv41.test_attention_gpu import _check_packed_attention, requires_e4m3


@requires_e4m3
@pytest.mark.skipif(torch.cuda.device_count() < 4, reason="DeepSeek V4.1 CP regression requires four GPUs")
@pytest.mark.parametrize(
    "lengths,total",
    [
        pytest.param((37, 158), 256, id="full-gather"),
        # 128 rows per rank exceed the 127-row halo. Rank 3 has only padding
        # and must still participate in every backward collective.
        pytest.param((37, 290), 512, id="halo-empty-rank"),
    ],
)
def test_packed_attention_cp_gradients(tmp_path: Path, lengths: tuple[int, int], total: int) -> None:
    init_method = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_check_packed_attention, args=(4, init_method, lengths, total), nprocs=4, join=True)


def _check_vision_dp(rank: int, init_method: str) -> None:
    from relax.models.deepseekv41.vision import FrozenVisionInput, VisionConfig, VisionInput

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=init_method, rank=rank, world_size=4, timeout=timedelta(seconds=90))
    try:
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
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    torch.cuda.device_count() < 4 or torch.cuda.get_device_capability()[0] < 8,
    reason="Vision DP regression requires four BF16-capable GPUs",
)
def test_vision_dp_encodes_each_image_once_and_preserves_text_gradients(tmp_path: Path) -> None:
    mp.spawn(_check_vision_dp, args=((tmp_path / "rendezvous").as_uri(),), nprocs=4, join=True)
