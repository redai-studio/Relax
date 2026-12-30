# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Compare Kimi's 96-head AscendC DSA across two CP ranks and one full sequence."""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _check_dsa(rank: int, rendezvous: str) -> None:
    from fsdp_turbo.models.kimi.kimi_k31_pro.configuration_kimi_k31_pro import KimiLinearConfig
    from fsdp_turbo.models.kimi.kimi_k31_pro.dsa import KimiDSAAttention
    from fsdp_turbo.ops.registry import set_ops_backend_config
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(torch.npu)
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=180))
    try:
        set_ops_backend_config({"lightning_indexer": "ascendc", "sparse_flash_attention": "ascendc"})
        # Initialize on CPU with the same seed on both ranks. Keep the kernel dimensions
        # and shrink only the input width and query projection rank.
        torch.manual_seed(63)
        config = KimiLinearConfig(
            hidden_size=256,
            num_hidden_layers=1,
            num_attention_heads=96,
            num_key_value_heads=96,
            q_lora_rank=128,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            mla_use_nope=True,
            mla_use_output_gate=True,
            dsa_config={"index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048, "implementation": "ascendc"},
        )
        attention = KimiDSAAttention(config, 0).requires_grad_(False).bfloat16().to("npu")
        # More keys than top-k so the suffix also exercises sparse selection.
        inputs = torch.randn(1, 2304, config.hidden_size).bfloat16().to("npu")
        upstream = torch.randn(inputs.shape).bfloat16().to("npu")
        upstream.chunk(2, dim=1)[0].zero_()
        full = inputs.detach().requires_grad_()
        expected = attention(full)
        (expected_grad,) = torch.autograd.grad(expected, full, upstream)

        attention.ulysses_group = dist.group.WORLD
        local = inputs.chunk(2, dim=1)[rank].clone().requires_grad_()
        actual = attention(local)
        (actual_grad,) = torch.autograd.grad(actual, local, upstream.chunk(2, dim=1)[rank])

        # Rank 0 has zero direct loss. Its input gradient must come from rank 1's KV prefix.
        for name, result, reference in (("output", actual, expected), ("input gradient", actual_grad, expected_grad)):
            target = reference.chunk(2, dim=1)[rank].float()
            norm = target.norm()
            assert norm > 0, f"Missing reference {name} on rank {rank}"
            relative_error = (result.float() - target).norm() / norm
            assert relative_error < 0.02, f"Rank {rank} {name} relative L2 error {relative_error.item()}"
    finally:
        dist.destroy_process_group()


@pytest.mark.xdist_group("npu")
@pytest.mark.skipif(not hasattr(torch, "npu") or torch.npu.device_count() < 2, reason="Requires two Ascend NPUs")
def test_kimi_dsa_cp_matches_full_sequence(tmp_path: Path) -> None:
    mp.spawn(_check_dsa, args=((tmp_path / "hccl").as_uri(),), nprocs=2)
