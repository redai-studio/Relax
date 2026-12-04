# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""Two-GPU CustomFSDP validation of mixed whole-layer replay and TE offload.

The eager linear reference checks keyword-input gradients, every parameter
shard and updates across variable microbatches. This exercises FSDP's actual
gather/release hooks; it does not substitute for full Qwen3.8 CP/EP validation.
"""

from datetime import timedelta
from importlib.metadata import version
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F


def _worker(rank: int, rendezvous: str) -> None:
    from megatron.core import parallel_state, tensor_parallel
    from megatron.core.distributed.distributed_data_parallel_config import DistributedDataParallelConfig
    from megatron.core.distributed.fsdp.mcore_fsdp_adapter import FullyShardedDataParallel
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear
    from megatron.core.transformer.transformer_config import TransformerConfig

    from relax.models.qwen3_8.activation_offload import _DecoderOffload

    class Unit(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            kwargs = dict(config=config, init_method=lambda weight: weight, bias=False, skip_bias_add=True)
            self.first = ColumnParallelLinear(512, 512, **kwargs)
            self.second = ColumnParallelLinear(512, 512, **kwargs)

        def forward(self, *, hidden_states, context):
            hidden = self.second(F.silu(self.first(hidden_states)[0]))[0]
            return hidden_states + hidden + context * 0.01, context

    class Model(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.config = config
            self.layers = torch.nn.ModuleList([Unit(config) for _ in range(4)])

        def forward(self, hidden, context):
            for layer in self.layers:
                hidden, context = layer(hidden_states=hidden, context=context)
            return hidden

    def compare(actual, expected, label):
        actual, expected = actual.detach().float(), expected.detach().float()
        assert torch.isfinite(actual).all() and torch.isfinite(expected).all(), label
        relative_error = (actual - expected).norm() / expected.norm().clamp_min(1e-10)
        assert relative_error < 0.01, label
        torch.testing.assert_close(actual, expected, rtol=0.025, atol=0.002, msg=lambda msg: f"{label}: {msg}")

    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(minutes=3))
    parallel_state.initialize_model_parallel()
    try:
        tensor_parallel.model_parallel_cuda_manual_seed(123)
        config = TransformerConfig(
            num_layers=4,
            hidden_size=512,
            num_attention_heads=8,
            params_dtype=torch.bfloat16,
            bf16=True,
            gradient_accumulation_fusion=False,
            perform_initialization=False,
            calculate_per_token_loss=True,
        )
        ddp = DistributedDataParallelConfig(
            use_megatron_fsdp=True,
            data_parallel_sharding_strategy="optim_grads_params",
            overlap_param_gather=True,
            overlap_grad_reduce=True,
            megatron_fsdp_main_params_dtype=torch.float32,
            megatron_fsdp_main_grads_dtype=torch.float32,
        )
        model = Model(config).cuda()
        master = {}
        with torch.no_grad():
            for index, (name, parameter) in enumerate(model.named_parameters()):
                generator = torch.Generator(device="cuda").manual_seed(931 + index)
                parameter.copy_(torch.randn(parameter.shape, device="cuda", generator=generator) * 0.02)
                master[name] = parameter.detach().float().clone()
        wrapped = FullyShardedDataParallel(config, ddp, model, fsdp_unit_modules=[Unit])
        owner = wrapped.module
        adapter = _DecoderOffload(list(model.layers), offload_layers={1, 3}, checkpoint_layers={0, 2})
        for step in range(2):
            owner.zero_grad_buffer()
            owner.start_param_sync()
            reference = {name: value.detach().clone().requires_grad_() for name, value in master.items()}
            for microbatch, rows in enumerate((1024, 1280)):
                generator = torch.Generator(device="cuda").manual_seed(411 + step * 10 + microbatch * 2 + rank)
                hidden = torch.randn(
                    rows, 1, 512, device="cuda", dtype=torch.bfloat16, generator=generator, requires_grad=True
                )
                context = torch.randn(
                    hidden.shape, device="cuda", dtype=torch.bfloat16, generator=generator, requires_grad=True
                )
                reference_hidden = hidden.detach().clone().requires_grad_()
                reference_context = context.detach().clone().requires_grad_()
                expected = reference_hidden
                for index in range(4):
                    projected = F.linear(expected, reference[f"layers.{index}.first.weight"].bfloat16())
                    projected = F.linear(F.silu(projected), reference[f"layers.{index}.second.weight"].bfloat16())
                    expected = expected + projected + reference_context * 0.01
                actual = wrapped(hidden, context)
                assert adapter.synchronizer.get_offloaded_total_size_mb() > 0
                for index in (0, 2):
                    assert not adapter.synchronizer.layer_states[index].cpu_tensor_group.tensor_list
                compare(actual, expected, "output")
                gradient = torch.randn(actual.shape, device="cuda", dtype=torch.bfloat16, generator=generator) * 0.01
                owner.is_last_microbatch = microbatch == 1
                (expected * gradient).sum().backward()
                (actual * gradient).sum().backward()
                compare(hidden.grad, reference_hidden.grad, "keyword hidden gradient")
                compare(context.grad, reference_context.grad, "keyword context gradient")
                assert not adapter.pending_backward and adapter.next_layer == 0
                assert adapter.synchronizer.get_offloaded_total_size_mb() == 0
            owner.finish_grad_sync()
            with torch.no_grad():
                for name, parameter in owner.param_and_grad_buffer.optimizer_named_parameters:
                    raw = parameter.orig_param
                    expected_gradient = reference[name].grad.clone()
                    dist.all_reduce(expected_gradient, group=raw._gbuf.data_parallel_group)
                    start, end = raw._gbuf._get_item_slice_in_shard(raw._item_id)
                    master[name].add_(expected_gradient, alpha=-0.01)
                    if start == end:
                        continue
                    actual_gradient = parameter.grad.to_local().flatten()
                    compare(actual_gradient, expected_gradient.flatten()[start:end], name + " gradient")
                    parameter.to_local().flatten().add_(actual_gradient, alpha=-0.01)
                    compare(parameter.to_local().flatten(), master[name].flatten()[start:end], name + " update")
            owner.install_optimized_model_weights()
        owner.synchronize_param_gather()
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Requires two CUDA GPUs, CustomFSDP and TE 2.18")
def test_activation_offload_fsdp_mixed_checkpoints_preserve_gradients_and_updates(tmp_path: Path, monkeypatch) -> None:
    te = pytest.importorskip("transformer_engine.pytorch.cpu_offload")
    pytest.importorskip("megatron.core.distributed.fsdp.mcore_fsdp_adapter")
    if version("transformer-engine").split(".")[:2] != ["2", "18"] or te.NVTE_CPU_OFFLOAD_V1:
        pytest.skip("Adapter requires the TE 2.18 v2 offload engine")
    monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "32")
    mp.spawn(_worker, args=(f"file://{tmp_path / 'rendezvous'}",), nprocs=2, join=True)
