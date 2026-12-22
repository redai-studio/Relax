# Copyright (c) 2026 Relax Authors. All Rights Reserved.
"""Compare LPT dummy slots with real-only Megatron router gradients on Gloo."""

from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist


def _router(local, world, per_token):
    from megatron.core.transformer.moe.router import TopKRouter
    from megatron.core.transformer.transformer_config import TransformerConfig

    # Keep the dataclass defaults without constructing unrelated GPU layer specs.
    config = TransformerConfig.__new__(TransformerConfig)
    vars(config).update(
        num_layers=1,
        hidden_size=8,
        num_attention_heads=1,
        num_moe_experts=4,
        perform_initialization=False,
        params_dtype=torch.float32,
        calculate_per_token_loss=per_token,
        moe_router_topk=2,
        moe_router_score_function="sigmoid",
        moe_router_enable_expert_bias=True,
        moe_router_load_balancing_type=["aux_loss", "seq_aux_loss", "global_aux_loss"],
        moe_aux_loss_coeff=[0.1, 0.1, 0.1],
        moe_z_loss_coeff=0.01,
    )
    groups = SimpleNamespace(tp=local, expt_tp=local, cp=local, tp_cp=local, tp_dp_cp=world)
    with patch.object(torch.cuda, "current_device", return_value="cpu"):
        return TopKRouter(config=config, pg_collection=groups, layer_number=1)


def _gradient(router, dummy, length):
    logits = torch.tensor([2.0, 1.0, 0.0, -1.0]).repeat(length, 1, 1).requires_grad_()
    packed = SimpleNamespace(local_cp_size=None)
    if dummy is not None:
        packed.relax_moe_dummy = dummy
    probs, routes = router.routing(logits, packed_seq_params=packed)
    assert routes.sum() == 2 * length
    # Cancel the main path so only the independently injected gradients remain.
    (probs.sum() * 0).backward()
    return logits.grad


def _run_router(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=60))
    try:
        local = [dist.new_group([i]) for i in range(2)][rank]
        for per_token in (False, True):
            router = _router(local, dist.group.WORLD, per_token)
            reference = _router(local, local, per_token)
            expected = _gradient(reference, None, 3)
            assert expected.norm() > 0
            actual = _gradient(router, rank == 1, 3 if rank == 0 else 2)
            if rank == 0:
                torch.testing.assert_close(actual, expected)
                torch.testing.assert_close(router.local_tokens_per_expert, reference.local_tokens_per_expert)
            else:
                assert torch.count_nonzero(actual) == 0
                assert router.local_tokens_per_expert.sum() == 0
            # A VPP alignment slot can be empty on every rank.
            before = router.local_tokens_per_expert.clone()
            assert torch.count_nonzero(_gradient(router, True, 2)) == 0
            torch.testing.assert_close(router.local_tokens_per_expert, before)
            torch.testing.assert_close(router.global_tokens_per_expert, reference.global_tokens_per_expert)
            assert router.ga_steps == 1
    finally:
        dist.destroy_process_group()


def test_lpt_moe_dummy_excludes_aux_gradients_and_router_counts(tmp_path, monkeypatch):
    pytest.importorskip("megatron.core.transformer.moe.router")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    torch.multiprocessing.spawn(_run_router, args=((tmp_path / "gloo").as_uri(),), nprocs=2)
