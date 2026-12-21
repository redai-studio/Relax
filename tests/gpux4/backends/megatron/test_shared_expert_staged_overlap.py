# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Two-rank TE/DeepEP equivalence for the optional shared-expert schedule.

Run in the patched Relax CUDA image on two NVLink-connected GPUs:
    pytest -q tests/gpux4/backends/megatron/test_shared_expert_staged_overlap.py

One forward/backward compares the actual legacy and staged schedules. This is
a scheduling-equivalence test, not a performance measurement.
"""

from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="Shared-expert equivalence requires two CUDA devices and TE/DeepEP",
)


def _worker(rank: int, init_method: str) -> None:
    from megatron.core import parallel_state
    from megatron.core.process_groups_config import ProcessGroupCollection
    from megatron.core.transformer.moe import fused_a2a

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, init_method=init_method, timeout=timedelta(seconds=180))
    try:
        parallel_state.initialize_model_parallel(
            tensor_model_parallel_size=2,
            pipeline_model_parallel_size=1,
            expert_model_parallel_size=2,
            expert_tensor_parallel_size=1,
        )
        _check_output_and_gradients(ProcessGroupCollection.use_mpu_process_groups())
    finally:
        try:
            torch.cuda.synchronize()
        finally:
            fused_a2a._buffer = None
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()


def _config(staged: bool | None = None):
    from megatron.core.transformer.transformer_config import TransformerConfig

    options = {} if staged is None else {"moe_shared_expert_staged_overlap": staged}
    return TransformerConfig(
        num_layers=1,
        hidden_size=256,
        num_attention_heads=8,
        ffn_hidden_size=512,
        params_dtype=torch.bfloat16,
        pipeline_dtype=torch.bfloat16,
        bf16=True,
        tensor_model_parallel_size=2,
        expert_model_parallel_size=2,
        expert_tensor_parallel_size=1,
        sequence_parallel=True,
        num_moe_experts=8,
        moe_ffn_hidden_size=512,
        moe_shared_expert_intermediate_size=512,
        moe_shared_expert_gate=True,
        moe_shared_expert_overlap=True,
        moe_token_dispatcher_type="flex",
        moe_flex_dispatcher_backend="deepep",
        moe_flex_dispatcher_num_sms=24,
        moe_grouped_gemm=True,
        moe_permute_fusion=True,
        moe_router_topk=2,
        moe_router_dtype="fp32",
        moe_router_load_balancing_type="global_aux_loss",
        moe_aux_loss_coeff=0.001,
        activation_func=torch.nn.functional.silu,
        gated_linear_unit=True,
        add_bias_linear=False,
        bias_activation_fusion=True,
        gradient_accumulation_fusion=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        **options,
    )


def _assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, msg=label)
    actual_bytes = actual.detach().contiguous().reshape(-1).view(torch.uint8)
    expected_bytes = expected.detach().contiguous().reshape(-1).view(torch.uint8)
    assert torch.equal(actual_bytes, expected_bytes), f"{label}: different bit patterns"


def _check_output_and_gradients(groups):
    from megatron.core.models.gpt.moe_module_specs import get_moe_module_spec
    from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed

    model_parallel_cuda_manual_seed(1234)
    builder = get_moe_module_spec(use_te=True, num_experts=8, moe_grouped_gemm=True)
    legacy = builder(config=_config(), layer_number=1, pg_collection=groups).cuda().train()
    staged = builder(config=_config(True), layer_number=1, pg_collection=groups).cuda().train()
    staged.load_state_dict(legacy.state_dict())
    generator = torch.Generator(device="cuda").manual_seed(20261124 + dist.get_rank())
    x = torch.randn((32, 1, 256), dtype=torch.bfloat16, device="cuda", generator=generator, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    weight = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator)
    # A callback attached to the phase boundary would fire before dispatch backward.
    dispatcher = staged.token_dispatcher
    dispatch = dispatcher._comm_manager.dispatch
    token_dispatch = dispatcher.token_dispatch
    events = []

    def observe_dispatch(*args, **kwargs):
        output = dispatch(*args, **kwargs)
        output.grad_fn.register_hook(lambda *_: events.append("dispatch_backward"))
        return output

    def observe_token_dispatch(*args, **kwargs):
        return token_dispatch(*args, **kwargs, dispatch_backward_callback=lambda: events.append("callback"))

    # Observe path selection while executing the real scheduling and collectives.
    with (
        patch.object(dispatcher._comm_manager, "dispatch", observe_dispatch),
        patch.object(dispatcher, "token_dispatch", observe_token_dispatch),
        patch.object(legacy.shared_experts, "staged_start", wraps=legacy.shared_experts.staged_start) as legacy_start,
        patch.object(staged.shared_experts, "staged_start", wraps=staged.shared_experts.staged_start) as staged_start,
    ):
        expected, _ = legacy(x)
        (expected.float() * weight.float()).sum().backward()
        torch.cuda.synchronize()
        actual, _ = staged(y)
        (actual.float() * weight.float()).sum().backward()
        torch.cuda.synchronize()
        legacy_start.assert_not_called()
        staged_start.assert_called_once()
        assert events == ["dispatch_backward", "callback"]
    _assert_bitwise_equal(actual, expected, "output")
    _assert_bitwise_equal(y.grad, x.grad, "input gradient")
    expected_params = dict(legacy.named_parameters())
    actual_params = dict(staged.named_parameters())
    assert actual_params.keys() == expected_params.keys()
    for name, expected_param in expected_params.items():
        actual_param = actual_params[name]
        if expected_param.grad is None:
            assert actual_param.grad is None, name
        else:
            assert actual_param.grad is not None, name
            _assert_bitwise_equal(actual_param.grad, expected_param.grad, name)


def test_shared_expert_staged_overlap_preserves_output_and_gradients(tmp_path, monkeypatch):
    pytest.importorskip("transformer_engine.pytorch", reason="Requires the Relax CUDA image's TE")
    pytest.importorskip("_relax_hybrid_ep", reason="Requires the isolated legacy DeepEP backend")
    # Isolate scheduling from changes in collective floating-point accumulation.
    monkeypatch.setenv("NCCL_NVLS_ENABLE", "0")
    mp.spawn(_worker, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2, join=True)
